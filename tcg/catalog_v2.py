"""Versioned v2 multi-cue feature cache & incremental builder for CardMatch.

Extends (without modifying) the legacy catalog snapshot in STORE/<catalog_fp>:
- Reads audited catalog rows from the verified legacy snapshot.
- Extracts 922-dim 12-group features (tcg.features_v2) from the local raw dataset images
  (never from compressed thumbnails) with bounded ThreadPoolExecutor + incremental checkpoints.
- Stores versioned artifact under STORE/<catalog_fp>/v2_features/<v2_fp>/ with strict
  fingerprint validation (catalog_fp, illumination_mode, feature_v2_version, code hashes, row_ids).
"""
from __future__ import annotations

import io
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .common import digest, file_hash, read_json, write_json
from .features_v2 import CARD_H, CARD_W, FEATURE_V2_VERSION, TOTAL_DIM_V2, extract_v2, feature_v2_metadata
from .preprocess import normalize_illumination


def v2_feature_signature(catalog_fp: str, illumination_mode: str) -> dict[str, Any]:
    pkg = Path(__file__).parent
    code = {
        n: file_hash(pkg / n)
        for n in ("features_v2.py", "preprocess.py", "catalog_v2.py")
    }
    return {
        "schema": "cardmatch_v2_features",
        "feature_v2_version": FEATURE_V2_VERSION,
        "catalog_fingerprint": catalog_fp,
        "illumination_mode": illumination_mode,
        "card_size": [CARD_W, CARD_H],
        "opencv": cv2.__version__,
        "code": code,
        "feature_spec": feature_v2_metadata(),
    }


def v2_feature_fingerprint(sig: dict[str, Any]) -> str:
    return digest(json.dumps(sig, sort_keys=True).encode())[:24]


def _decode_rgb_fast(path: Path) -> np.ndarray:
    """Decode image with EXIF orientation respected; fast SIMD cv2 path when no EXIF block exists."""
    raw = path.read_bytes()
    if b"Exif" in raw[:65536]:
        with Image.open(io.BytesIO(raw)) as im:
            exif = im.getexif()
            orient = exif.get(274, 1) if exif else 1
            if orient != 1:
                arr = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
                return np.ascontiguousarray(arr)
    buf = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        with Image.open(io.BytesIO(raw)) as im:
            return np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8))
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _init_worker() -> None:
    cv2.setNumThreads(1)


def _extract_one_task(task: tuple[str, str]) -> np.ndarray:
    img_path, illumination_mode = task
    rgb = _decode_rgb_fast(Path(img_path))
    resized = cv2.resize(rgb, (CARD_W, CARD_H), interpolation=cv2.INTER_AREA)
    norm = normalize_illumination(resized, mode=illumination_mode)
    return extract_v2(norm)


def extract_catalog_features_v2(
    catalog_dir: Path,
    catalog_meta: dict[str, Any],
    catalog_rows: list[dict[str, Any]],
    raw_roots: dict[str, Path],
    work_dir: Path,
    illumination_mode: str = "none",
    max_workers: int = 2,
    checkpoint_every: int = 4096,
) -> tuple[Path, dict[str, Any], np.ndarray]:
    """Load compatible cached v2 features or build incrementally with resume checkpoints."""
    sig = v2_feature_signature(catalog_meta["fingerprint"], illumination_mode)
    fp = v2_feature_fingerprint(sig)
    dest_dir = catalog_dir / "v2_features" / fp
    final_npz = dest_dir / "features_v2.npz"
    meta_json = dest_dir / "meta_v2.json"

    if final_npz.is_file() and meta_json.is_file():
        saved_meta = read_json(meta_json)
        if (
            saved_meta.get("signature") == sig
            and file_hash(final_npz) == saved_meta.get("npz_sha256")
        ):
            with np.load(final_npz, allow_pickle=False) as data:
                ids = data["row_ids"].tolist()
                if ids == [r["row_id"] for r in catalog_rows]:
                    return dest_dir, saved_meta, data["x"]
            raise ValueError("Cached v2 features row_ids mismatch with catalog.csv.")
        raise ValueError("Cached v2 features signature/checksum mismatch (incompatible cache).")

    # Incremental local staging with resume support
    local_stage = work_dir / "v2_stage" / fp
    local_stage.mkdir(parents=True, exist_ok=True)
    ckpt_npy = local_stage / "x_partial.npy"
    ckpt_meta = local_stage / "progress.json"

    n_total = len(catalog_rows)
    start_idx = 0
    if ckpt_npy.is_file() and ckpt_meta.is_file():
        prog = read_json(ckpt_meta)
        if prog.get("fingerprint") == fp and prog.get("n_total") == n_total:
            x_mat = np.load(ckpt_npy)
            if x_mat.shape == (n_total, TOTAL_DIM_V2):
                start_idx = int(prog.get("done", 0))
                print(f"[v2 features] Resuming from checkpoint: {start_idx}/{n_total}", flush=True)
            else:
                x_mat = np.zeros((n_total, TOTAL_DIM_V2), dtype=np.float32)
        else:
            x_mat = np.zeros((n_total, TOTAL_DIM_V2), dtype=np.float32)
    else:
        x_mat = np.zeros((n_total, TOTAL_DIM_V2), dtype=np.float32)

    tasks = [
        (str(raw_roots[r["game"]] / r["source_path"]), illumination_mode)
        for r in catalog_rows
    ]

    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as pool:
        batch_size = 512
        for i in range(start_idx, n_total, batch_size):
            end = min(n_total, i + batch_size)
            vecs = list(pool.map(_extract_one_task, tasks[i:end], chunksize=32))
            x_mat[i:end] = np.stack(vecs, axis=0)
            if end % checkpoint_every < batch_size or end == n_total:
                elapsed = perf_counter() - t0
                done_new = max(1, end - start_idx)
                rate = done_new / max(1e-3, elapsed)
                eta = (n_total - end) / max(1e-3, rate)
                print(
                    f"[v2 features | {illumination_mode}] {end}/{n_total} "
                    f"({rate:.1f} img/s, ETA {eta:.0f}s)",
                    flush=True,
                )
                np.save(ckpt_npy, x_mat)
                write_json(ckpt_meta, {"fingerprint": fp, "n_total": n_total, "done": end})

    total_sec = perf_counter() - t0
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_npz = local_stage / "features_v2.npz"
    np.savez_compressed(
        local_npz,
        x=x_mat,
        row_ids=np.array([r["row_id"] for r in catalog_rows]),
        labels=np.array([r["label"] for r in catalog_rows]),
        games=np.array([r["game"] for r in catalog_rows]),
    )
    npz_sha = file_hash(local_npz)
    part_dest = dest_dir / "features_v2.npz.part"
    shutil.copyfile(local_npz, part_dest)
    if file_hash(part_dest) != npz_sha:
        part_dest.unlink(missing_ok=True)
        raise IOError("Drive copy verification failed for features_v2.npz")
    part_dest.replace(final_npz)

    saved_meta = {
        "fingerprint": fp,
        "signature": sig,
        "n_rows": n_total,
        "dim": TOTAL_DIM_V2,
        "illumination_mode": illumination_mode,
        "npz_sha256": npz_sha,
        "extraction_seconds": round(total_sec, 2),
        "images_per_second": round((n_total - start_idx) / max(1e-3, total_sec), 2),
    }
    tmp_meta = dest_dir / "meta_v2.json.part"
    write_json(tmp_meta, saved_meta)
    tmp_meta.replace(meta_json)
    shutil.rmtree(local_stage, ignore_errors=True)
    print(f"[v2 features] Saved verified cache -> {dest_dir} ({total_sec:.1f}s)", flush=True)
    return dest_dir, saved_meta, x_mat


def load_catalog_features_v2(
    catalog_dir: Path,
    catalog_meta: dict[str, Any],
    catalog_rows: list[dict[str, Any]],
    illumination_mode: str = "clahe_l",
) -> tuple[Path, dict[str, Any], np.ndarray]:
    """Strictly load and verify an existing cached v2 feature matrix (no extraction)."""
    sig = v2_feature_signature(catalog_meta["fingerprint"], illumination_mode)
    fp = v2_feature_fingerprint(sig)
    dest_dir = catalog_dir / "v2_features" / fp
    final_npz = dest_dir / "features_v2.npz"
    meta_json = dest_dir / "meta_v2.json"
    if not final_npz.is_file() or not meta_json.is_file():
        raise FileNotFoundError(f"v2 feature cache not found for mode='{illumination_mode}' ({dest_dir})")
    saved_meta = read_json(meta_json)
    if saved_meta.get("signature") != sig:
        raise ValueError("Incompatible v2 feature cache: code/version/illumination signature mismatch.")
    if file_hash(final_npz) != saved_meta.get("npz_sha256"):
        raise ValueError("Corrupt v2 feature cache: SHA-256 mismatch.")
    with np.load(final_npz, allow_pickle=False) as data:
        if data["row_ids"].tolist() != [r["row_id"] for r in catalog_rows]:
            raise ValueError("Incompatible v2 feature cache: row_ids do not match catalog.csv.")
        return dest_dir, saved_meta, data["x"]
