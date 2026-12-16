"""Pengelola Cache Fitur Evaluasi Persisten dan Terverifikasi Integritasnya (CardMatch v2.2).

Menyimpan cache fitur hasil lokalisasi `preprocess_v2_1` untuk validasi dan benchmark historis
dari disk sementara `/content/tcg-work/` ke folder berversi di Google Drive:
    `HOME_DIR/artifacts/v2_2_sga/eval_caches/<cache_fingerprint>/`

Sebelum cache dipercaya saat resume runtime baru, modul ini memverifikasi 5 hal:
1. Integritas file (SHA-256 dan ukuran byte untuk semua `.npz` dan `.json`).
2. Integritas array (nama key, shape, dtype, 0 NaN/Inf, dan norm L2 fitur 922d).
3. Compatibility fingerprint (snapshot katalog, fitur v2, dan spesifikasi random seed).
4. Kompatibilitas preprocessing (SHA-256 `preprocess_v2_1.py`, `features_v2.py`, `synthetic.py`,
   `localization_engine="preprocess_v2_1"`, `illumination_mode="none"`).
   Catatan: karena ketiga modul tersebut di-hash di sini, ketiganya dijaga utuh byte-demi-byte.
5. Kompatibilitas protokol (`protocol_manifest.csv`, manifest open-set, dan invarian anti-leakage).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image

from .common import SPLIT_SEED, read_csv, read_json, write_json
from .features_v2 import TOTAL_DIM_V2, extract_v2
from .preprocess import normalize_illumination, to_rgb_array
from .preprocess_v2_1 import localize_card_v2_1
from .synthetic import simulate_photo

EVAL_CACHE_SCHEMA = "cardmatch_v2_2_eval_cache_v1"

SEED_SPEC: dict[str, Any] = {
    "val_unknown_moderate": 55000,
    "val_unknown_hard": 58000,
    "val_known_moderate": 51000,
    "val_known_hard": 53000,
    "hist_test_known_moderate": 65000,
    "hist_test_known_mild": 61000,
    "hist_test_known_hard": 69000,
    "hist_test_known_rot90": 73000,
    "hist_hard_pairs_moderate": 79000,
    "hist_test_unknown_moderate": 67000,
    "hard_pairs_selection_seed": SPLIT_SEED + 888,
    "per_query_seed_stride": 13,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    write_json(tmp, obj)
    tmp.replace(path)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def compute_hard_pairs_indices(
    catalog_rows: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
) -> list[int]:
    """Deterministically reproduce the 100 visually-similar near-duplicate dHash hard-pair indices."""
    id_catalog_idx = [int(m["catalog_idx"]) for m in manifest if m["in_identity_catalog"] == "1"]
    val_known_set = {int(m["catalog_idx"]) for m in manifest if m["identity_eval_role"] == "val_known"}
    candidates = [
        ci for ci in id_catalog_idx
        if catalog_rows[ci].get("near_review") and ci not in val_known_set
    ]
    rng_hp = Random(int(SEED_SPEC["hard_pairs_selection_seed"]))
    rng_hp.shuffle(candidates)
    return candidates[:100]


def compute_split_indices(
    catalog_rows: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
) -> dict[str, list[int]]:
    """Derive deterministic validation and historical-benchmark index lists from protocol_manifest."""
    all_games = [r["game"] for r in catalog_rows]
    fr_train_idx = [int(m["catalog_idx"]) for m in manifest if m["franchise_split"] == "train"]
    fr_val_idx = [int(m["catalog_idx"]) for m in manifest if m["franchise_split"] == "val"]
    fr_test_idx = [int(m["catalog_idx"]) for m in manifest if m["franchise_split"] == "test"]
    id_catalog_idx = [int(m["catalog_idx"]) for m in manifest if m["in_identity_catalog"] == "1"]
    val_known_idx = [int(m["catalog_idx"]) for m in manifest if m["identity_eval_role"] == "val_known"]
    test_known_idx = [int(m["catalog_idx"]) for m in manifest if m["identity_eval_role"] == "test_known"]
    val_unknown_idx = [int(m["catalog_idx"]) for m in manifest if m["identity_eval_role"] == "val_unknown_excluded"]
    test_unknown_idx = [int(m["catalog_idx"]) for m in manifest if m["identity_eval_role"] == "test_unknown_excluded"]

    vu_pkm = [i for i in val_unknown_idx if all_games[i] == "pokemon"]
    vu_ygo = [i for i in val_unknown_idx if all_games[i] == "yugioh"]
    vu_all = vu_pkm + vu_ygo
    vu_hard_idx = vu_pkm[:60] + vu_ygo[:60]

    vk_pkm = [i for i in val_known_idx if all_games[i] == "pokemon"]
    vk_ygo = [i for i in val_known_idx if all_games[i] == "yugioh"]
    vk_hard_idx = vk_pkm[:75] + vk_ygo[:75]

    rot_idx = (
        [i for i in test_known_idx if all_games[i] == "pokemon"][:60]
        + [i for i in test_known_idx if all_games[i] == "yugioh"][:60]
    )
    hp_idx = compute_hard_pairs_indices(catalog_rows, manifest)

    return {
        "fr_train_idx": fr_train_idx,
        "fr_val_idx": fr_val_idx,
        "fr_test_idx": fr_test_idx,
        "id_catalog_idx": id_catalog_idx,
        "val_known_idx": val_known_idx,
        "test_known_idx": test_known_idx,
        "val_unknown_idx": val_unknown_idx,
        "test_unknown_idx": test_unknown_idx,
        "vu_all": vu_all,
        "vu_hard_idx": vu_hard_idx,
        "vk_hard_idx": vk_hard_idx,
        "rot_idx": rot_idx,
        "hp_idx": hp_idx,
    }


def compute_eval_cache_compatibility(
    store_dir: Path,
    open_set_dir: Path,
    catalog_fingerprint: str,
    v2_feature_fingerprint: str,
    catalog_rows: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
    illumination_mode: str = "none",
    source_pkg_dir: Path | None = None,
) -> dict[str, Any]:
    """Menghitung catatan kompatibilitas lengkap (konfigurasi, praproses, protokol) dan cache_fingerprint."""
    pkg_dir = Path(source_pkg_dir) if source_pkg_dir is not None else Path(__file__).resolve().parent
    proto_manifest_path = Path(store_dir) / "protocols" / "protocol_manifest.csv"
    proto_summary_path = Path(store_dir) / "protocols" / "protocol_summary.json"

    mtg_path = Path(open_set_dir) / "unsupported_mtg_manifest.csv"
    nc_path = Path(open_set_dir) / "noncard_real_manifest.csv"
    deg_path = Path(open_set_dir) / "degenerate_synthetic_manifest.csv"

    mtg_rows = read_csv(mtg_path)
    nc_rows = read_csv(nc_path)
    deg_rows = read_csv(deg_path)
    mtg_val = [r for r in mtg_rows if r["split"] == "val"]
    mtg_test = [r for r in mtg_rows if r["split"] == "test"]
    nc_val = [r for r in nc_rows if r["split"] == "val"]
    nc_test = [r for r in nc_rows if r["split"] == "test"]

    splits = compute_split_indices(catalog_rows, manifest)
    s_fr_tr = set(splits["fr_train_idx"])
    s_id_cat = set(splits["id_catalog_idx"])
    s_vk = set(splits["val_known_idx"])
    s_tk = set(splits["test_known_idx"])
    s_vu = set(splits["val_unknown_idx"])
    s_tu = set(splits["test_unknown_idx"])

    invariants = {
        "val_test_known_disjoint": len(s_vk & s_tk) == 0,
        "val_test_unknown_disjoint": len(s_vu & s_tu) == 0,
        "unknowns_excluded_from_id_catalog": len((s_vu | s_tu) & s_id_cat) == 0,
        "unknowns_excluded_from_franchise_train": len((s_vu | s_tu) & s_fr_tr) == 0,
        "mtg_val_test_disjoint": len({r["image_path"] for r in mtg_val} & {r["image_path"] for r in mtg_test}) == 0,
        "noncard_val_test_disjoint": len({r["image_path"] for r in nc_val} & {r["image_path"] for r in nc_test}) == 0,
        "hard_pairs_disjoint_from_val_known": len(set(splits["hp_idx"]) & s_vk) == 0,
    }

    split_counts = {
        "vu_clean": len(splits["vu_all"]),
        "vu_mod": len(splits["vu_all"]),
        "vu_hard": len(splits["vu_hard_idx"]),
        "mtg_val": len(mtg_val),
        "nc_val": len(nc_val),
        "vk_mod": len(splits["val_known_idx"]),
        "vk_hard": len(splits["vk_hard_idx"]),
        "tk_mod": len(splits["test_known_idx"]),
        "tk_mild": len(splits["test_known_idx"]),
        "tk_hard": len(splits["test_known_idx"]),
        "tk_rot": len(splits["rot_idx"]),
        "hp": len(splits["hp_idx"]),
        "tu_photo": min(120, len(splits["test_unknown_idx"])),
        "mtg_test": len(mtg_test),
        "nc_test": len(nc_test),
        "deg_test": len(deg_rows),
    }

    preprocessing = {
        "localization_engine": "preprocess_v2_1",
        "enable_localization": True,
        "illumination_mode": illumination_mode,
        "feature_dim": TOTAL_DIM_V2,
        "preprocess_v2_1_sha256": sha256_file(pkg_dir / "preprocess_v2_1.py"),
        "features_v2_sha256": sha256_file(pkg_dir / "features_v2.py"),
        "synthetic_sha256": sha256_file(pkg_dir / "synthetic.py"),
    }

    protocol = {
        "protocol_manifest_sha256": sha256_file(proto_manifest_path),
        "protocol_summary_sha256": sha256_file(proto_summary_path) if proto_summary_path.is_file() else "",
        "open_set_manifests_sha256": {
            "unsupported_mtg_manifest.csv": sha256_file(mtg_path),
            "noncard_real_manifest.csv": sha256_file(nc_path),
            "degenerate_synthetic_manifest.csv": sha256_file(deg_path),
        },
        "split_counts": split_counts,
        "invariants": invariants,
    }

    fp_payload = {
        "schema": EVAL_CACHE_SCHEMA,
        "catalog_fingerprint": catalog_fingerprint,
        "v2_feature_fingerprint": v2_feature_fingerprint,
        "preprocessing": preprocessing,
        "protocol": protocol,
        "seeds": SEED_SPEC,
    }
    cache_fp = hashlib.sha256(
        json.dumps(fp_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]

    return {
        **fp_payload,
        "cache_fingerprint": cache_fp,
    }


def _expected_array_specs(split_counts: dict[str, int]) -> dict[str, dict[str, tuple[tuple[int, ...], str]]]:
    d = TOTAL_DIM_V2
    c = split_counts
    return {
        "val_openset_v21_cache.npz": {
            "vu_clean_x": ((c["vu_clean"], d), "float32"),
            "vu_mod_x": ((c["vu_mod"], d), "float32"),
            "vu_hard_x": ((c["vu_hard"], d), "float32"),
            "mtg_val_x": ((c["mtg_val"], d), "float32"),
            "nc_val_x": ((c["nc_val"], d), "float32"),
        },
        "val_known_v21_cache.npz": {
            "vk_mod_x": ((c["vk_mod"], d), "float32"),
            "vk_hard_x": ((c["vk_hard"], d), "float32"),
        },
        "historical_benchmark_v21_cache.npz": {
            "tk_mod_x": ((c["tk_mod"], d), "float32"),
            "tk_mod_u": ((c["tk_mod"],), "bool"),
            "tk_mild_x": ((c["tk_mild"], d), "float32"),
            "tk_hard_x": ((c["tk_hard"], d), "float32"),
            "tk_rot_x": ((c["tk_rot"], d), "float32"),
            "hp_x": ((c["hp"], d), "float32"),
            "tu_photo_x": ((c["tu_photo"], d), "float32"),
            "tu_photo_u": ((c["tu_photo"],), "bool"),
            "mtg_test_x": ((c["mtg_test"], d), "float32"),
            "mtg_test_u": ((c["mtg_test"],), "bool"),
            "nc_test_x": ((c["nc_test"], d), "float32"),
            "nc_test_u": ((c["nc_test"],), "bool"),
            "deg_test_x": ((c["deg_test"], d), "float32"),
            "deg_test_u": ((c["deg_test"],), "bool"),
        },
    }


def _verify_npz_arrays(
    npz_path: Path,
    expected_arrays: dict[str, tuple[tuple[int, ...], str]],
) -> tuple[bool, list[str], dict[str, Any]]:
    errors: list[str] = []
    stats: dict[str, Any] = {}
    try:
        with np.load(npz_path) as data:
            keys = set(data.files)
            for k, (exp_shape, exp_dtype) in expected_arrays.items():
                if k not in keys:
                    errors.append(f"{npz_path.name}: missing array '{k}'")
                    continue
                arr = data[k]
                if tuple(arr.shape) != tuple(exp_shape):
                    errors.append(f"{npz_path.name}[{k}]: shape {arr.shape} != expected {exp_shape}")
                if str(arr.dtype) != exp_dtype:
                    errors.append(f"{npz_path.name}[{k}]: dtype {arr.dtype} != expected {exp_dtype}")
                if exp_dtype == "float32":
                    if not np.all(np.isfinite(arr)):
                        errors.append(f"{npz_path.name}[{k}]: contains NaN or Inf values")
                    norms = np.linalg.norm(arr, axis=1) if arr.ndim == 2 and len(arr) > 0 else np.array([0.0])
                    if arr.ndim == 2 and len(arr) > 0 and float(np.max(norms)) <= 0.0:
                        errors.append(f"{npz_path.name}[{k}]: all-zero feature matrix")
                    stats[k] = {
                        "shape": list(arr.shape),
                        "dtype": str(arr.dtype),
                        "mean_l2_norm": round(float(np.mean(norms)), 5),
                    }
                else:
                    stats[k] = {
                        "shape": list(arr.shape),
                        "dtype": str(arr.dtype),
                        "true_count": int(np.sum(arr)),
                    }
    except Exception as exc:
        errors.append(f"{npz_path.name}: failed to load ({type(exc).__name__}: {exc})")
    return len(errors) == 0, errors, stats


def verify_eval_cache_dir(
    cache_dir: Path,
    expected_compat: dict[str, Any],
    verify_sha256: bool = True,
    verify_arrays: bool = True,
    require_completed_status: bool = True,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify integrity, config fingerprint, preprocessing compatibility, and protocol compatibility."""
    cache_dir = Path(cache_dir)
    errors: list[str] = []
    manifest_path = cache_dir / "cache_manifest.json"
    if not manifest_path.is_file():
        return False, [f"Missing cache_manifest.json in {cache_dir}"], {}

    try:
        m = read_json(manifest_path)
    except Exception as exc:
        return False, [f"Unreadable cache_manifest.json: {exc}"], {}

    if m.get("schema") != EVAL_CACHE_SCHEMA:
        errors.append(f"Schema mismatch: got {m.get('schema')}, expected {EVAL_CACHE_SCHEMA}")
    if require_completed_status and m.get("status") != "verified_complete":
        errors.append(f"Cache status is '{m.get('status')}', expected 'verified_complete'")
    if m.get("cache_fingerprint") != expected_compat["cache_fingerprint"]:
        errors.append(
            f"cache_fingerprint mismatch: got {m.get('cache_fingerprint')}, "
            f"expected {expected_compat['cache_fingerprint']}"
        )
    if m.get("catalog_fingerprint") != expected_compat["catalog_fingerprint"]:
        errors.append("catalog_fingerprint mismatch")
    if m.get("v2_feature_fingerprint") != expected_compat["v2_feature_fingerprint"]:
        errors.append("v2_feature_fingerprint mismatch")
    if m.get("preprocessing") != expected_compat["preprocessing"]:
        errors.append("preprocessing compatibility mismatch (localize/features/synthetic/illumination)")
    if m.get("protocol") != expected_compat["protocol"]:
        errors.append("protocol compatibility mismatch (protocol_manifest/open_set/split_counts/invariants)")
    if m.get("seeds") != expected_compat["seeds"]:
        errors.append("seed specification mismatch")
    if not all(expected_compat["protocol"]["invariants"].values()):
        errors.append(f"protocol leakage invariants failed: {expected_compat['protocol']['invariants']}")

    files_meta = m.get("files", {})
    exp_specs = _expected_array_specs(expected_compat["protocol"]["split_counts"])
    required_files = list(exp_specs.keys()) + ["hard_pairs_indices.json"]
    array_stats: dict[str, Any] = {}

    for fname in required_files:
        fpath = cache_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing cache file: {fname}")
            continue
        fmeta = files_meta.get(fname)
        if not isinstance(fmeta, dict):
            errors.append(f"Missing file manifest entry for {fname}")
            continue
        actual_size = fpath.stat().st_size
        if actual_size != int(fmeta.get("size_bytes", -1)):
            errors.append(f"{fname}: size {actual_size} != manifest {fmeta.get('size_bytes')}")
        if verify_sha256:
            actual_sha = sha256_file(fpath)
            if actual_sha != fmeta.get("sha256"):
                errors.append(f"{fname}: sha256 mismatch ({actual_sha[:12]} != {str(fmeta.get('sha256'))[:12]})")
        if verify_arrays and fname in exp_specs:
            ok_a, errs_a, st_a = _verify_npz_arrays(fpath, exp_specs[fname])
            if not ok_a:
                errors.extend(errs_a)
            array_stats[fname] = st_a

    hp_path = cache_dir / "hard_pairs_indices.json"
    if hp_path.is_file():
        try:
            hp_obj = read_json(hp_path)
            if len(hp_obj.get("hard_pairs", [])) != expected_compat["protocol"]["split_counts"]["hp"]:
                errors.append("hard_pairs_indices.json length mismatch")
        except Exception as exc:
            errors.append(f"hard_pairs_indices.json unreadable: {exc}")

    return len(errors) == 0, errors, {"manifest": m, "array_stats": array_stats}


def _stage_needed_raw_images(
    raw_cache_dir: Path,
    eval_raw_dir: Path,
    catalog_rows: list[dict[str, Any]],
    needed_indices: set[int],
) -> dict[str, int]:
    """Extract ONLY the ~1,300 raw catalog images required for eval cache generation from Drive ZIPs."""
    by_game: dict[str, set[str]] = {"pokemon": set(), "yugioh": set()}
    for ci in needed_indices:
        r = catalog_rows[ci]
        by_game[r["game"]].add(r["source_path"])

    extracted_counts = {"pokemon": 0, "yugioh": 0}
    for game, ver in (("pokemon", "v9"), ("yugioh", "v2")):
        needed_paths = by_game[game]
        if not needed_paths:
            continue
        missing = [sp for sp in needed_paths if not (eval_raw_dir / game / sp).is_file()]
        if not missing:
            continue
        zips = sorted((raw_cache_dir / game / ver).glob("*.zip"))
        if not zips:
            raise FileNotFoundError(f"Persistent raw archive not found under {raw_cache_dir / game / ver}")
        zpath = zips[0]
        with zipfile.ZipFile(zpath, "r") as zf:
            for sp in missing:
                dst = eval_raw_dir / game / sp
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(sp, "r") as src_f, dst.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                extracted_counts[game] += 1
    return extracted_counts


def _extract_sim_v21_batch(
    eval_raw_dir: Path,
    catalog_rows: list[dict[str, Any]],
    indices: list[int],
    seed_base: int,
    severity: str,
    illumination_mode: str = "none",
    extra_rotate_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    feats: list[np.ndarray] = []
    usables: list[bool] = []
    stride = int(SEED_SPEC["per_query_seed_stride"])
    for qi, ci in enumerate(indices):
        r = catalog_rows[ci]
        rgb = to_rgb_array(Image.open(eval_raw_dir / r["game"] / r["source_path"]))
        sim = simulate_photo(
            rgb,
            seed=seed_base + qi * stride,
            severity=severity,
            include_background=True,
            extra_rotate_deg=extra_rotate_deg,
        )
        loc = localize_card_v2_1(sim.rgb, enable_localization=True)
        rgb_norm = loc.normalized_rgb if illumination_mode == "none" else normalize_illumination(loc.normalized_rgb, mode=illumination_mode)
        feats.append(extract_v2(rgb_norm).astype(np.float32))
        usables.append(bool(loc.quality.usable))
    return np.stack(feats, axis=0).astype(np.float32), np.asarray(usables, dtype=bool)


def _extract_open_set_v21_batch(
    open_set_dir: Path,
    rows: list[dict[str, Any]],
    illumination_mode: str = "none",
) -> tuple[np.ndarray, np.ndarray]:
    feats: list[np.ndarray] = []
    usables: list[bool] = []
    for r in rows:
        rgb = to_rgb_array(Image.open(open_set_dir / r["image_path"]))
        loc = localize_card_v2_1(rgb, enable_localization=True)
        rgb_norm = loc.normalized_rgb if illumination_mode == "none" else normalize_illumination(loc.normalized_rgb, mode=illumination_mode)
        feats.append(extract_v2(rgb_norm).astype(np.float32))
        usables.append(bool(loc.quality.usable))
    return np.stack(feats, axis=0).astype(np.float32), np.asarray(usables, dtype=bool)


def ensure_eval_caches(
    store_dir: Path,
    raw_cache_dir: Path,
    open_set_dir: Path,
    work_dir: Path,
    catalog_fingerprint: str,
    v2_feature_fingerprint: str,
    catalog_rows: list[dict[str, Any]],
    x_v2: np.ndarray,
    manifest: list[dict[str, Any]],
    illumination_mode: str = "none",
    mirror_to_work: bool = True,
) -> dict[str, Any]:
    """Load verified versioned eval caches from Google Drive, or build in work_dir & persist atomically."""
    store_dir = Path(store_dir)
    work_dir = Path(work_dir)
    open_set_dir = Path(open_set_dir)
    raw_cache_dir = Path(raw_cache_dir)

    compat = compute_eval_cache_compatibility(
        store_dir=store_dir,
        open_set_dir=open_set_dir,
        catalog_fingerprint=catalog_fingerprint,
        v2_feature_fingerprint=v2_feature_fingerprint,
        catalog_rows=catalog_rows,
        manifest=manifest,
        illumination_mode=illumination_mode,
    )
    cache_fp = compat["cache_fingerprint"]
    eval_caches_root = store_dir / "v2_2_sga" / "eval_caches"
    drive_cache_dir = eval_caches_root / cache_fp
    pointer_path = eval_caches_root / "current_eval_cache.json"

    # 1. Fast path: verified compatible cache ALREADY persisted on Google Drive!
    ok_drive, errs_drive, info_drive = verify_eval_cache_dir(
        drive_cache_dir, compat, verify_sha256=True, verify_arrays=True, require_completed_status=True
    )
    if ok_drive:
        if mirror_to_work:
            work_dir.mkdir(parents=True, exist_ok=True)
            for drive_name, work_name in (
                ("val_openset_v21_cache.npz", "val_openset_v21_cache.npz"),
                ("val_known_v21_cache.npz", "val_known_v21_cache.npz"),
                ("historical_benchmark_v21_cache.npz", "test_v21_eval_cache.npz"),
            ):
                wpath = work_dir / work_name
                if not wpath.is_file() or sha256_file(wpath) != info_drive["manifest"]["files"][drive_name]["sha256"]:
                    _atomic_copy_file(drive_cache_dir / drive_name, wpath)
            hp_work = work_dir / "eval_raw" / "pilot1_indices.json"
            if not hp_work.is_file():
                _atomic_copy_file(drive_cache_dir / "hard_pairs_indices.json", hp_work)
        return {
            "source": "drive_verified_cache_hit",
            "cache_fingerprint": cache_fp,
            "drive_cache_dir": str(drive_cache_dir),
            "manifest": info_drive["manifest"],
            "val_openset_path": drive_cache_dir / "val_openset_v21_cache.npz",
            "val_known_path": drive_cache_dir / "val_known_v21_cache.npz",
            "historical_benchmark_path": drive_cache_dir / "historical_benchmark_v21_cache.npz",
            "hard_pairs_indices": read_json(drive_cache_dir / "hard_pairs_indices.json")["hard_pairs"],
        }

    # 2. Build missing arrays locally in /content/tcg-work/ (reusing any valid local .npz first!)
    t0 = perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    eval_raw_dir = work_dir / "eval_raw"
    splits = compute_split_indices(catalog_rows, manifest)
    exp_specs = _expected_array_specs(compat["protocol"]["split_counts"])

    local_val_os = work_dir / "val_openset_v21_cache.npz"
    local_val_k = work_dir / "val_known_v21_cache.npz"
    local_hist = work_dir / "test_v21_eval_cache.npz"

    need_val_os = not (local_val_os.is_file() and _verify_npz_arrays(local_val_os, exp_specs["val_openset_v21_cache.npz"])[0])
    need_val_k = not (local_val_k.is_file() and _verify_npz_arrays(local_val_k, exp_specs["val_known_v21_cache.npz"])[0])
    need_hist = not (local_hist.is_file() and _verify_npz_arrays(local_hist, exp_specs["historical_benchmark_v21_cache.npz"])[0])

    needed_idx: set[int] = set()
    if need_val_os:
        needed_idx.update(splits["vu_all"])
        needed_idx.update(splits["vu_hard_idx"])
    if need_val_k:
        needed_idx.update(splits["val_known_idx"])
        needed_idx.update(splits["vk_hard_idx"])
    if need_hist:
        needed_idx.update(splits["test_known_idx"])
        needed_idx.update(splits["rot_idx"])
        needed_idx.update(splits["hp_idx"])
        needed_idx.update(splits["test_unknown_idx"][:120])

    if needed_idx:
        print(f"[EvalCache] Staging {len(needed_idx)} raw images from Drive raw_cache into {eval_raw_dir}...", flush=True)
        staged = _stage_needed_raw_images(raw_cache_dir, eval_raw_dir, catalog_rows, needed_idx)
        print(f"[EvalCache] Staged raw images: {staged}", flush=True)

    mtg_rows = read_csv(open_set_dir / "unsupported_mtg_manifest.csv")
    nc_rows = read_csv(open_set_dir / "noncard_real_manifest.csv")
    deg_rows = read_csv(open_set_dir / "degenerate_synthetic_manifest.csv")

    if need_val_os:
        print("[EvalCache] Building val_openset_v21_cache.npz...", flush=True)
        vu_clean_x = np.asarray(x_v2[splits["vu_all"]], dtype=np.float32)
        vu_mod_x, _ = _extract_sim_v21_batch(eval_raw_dir, catalog_rows, splits["vu_all"], SEED_SPEC["val_unknown_moderate"], "moderate", illumination_mode)
        vu_hard_x, _ = _extract_sim_v21_batch(eval_raw_dir, catalog_rows, splits["vu_hard_idx"], SEED_SPEC["val_unknown_hard"], "hard", illumination_mode)
        mtg_val_x, _ = _extract_open_set_v21_batch(open_set_dir, [r for r in mtg_rows if r["split"] == "val"], illumination_mode)
        nc_val_x, _ = _extract_open_set_v21_batch(open_set_dir, [r for r in nc_rows if r["split"] == "val"], illumination_mode)
        np.savez_compressed(
            local_val_os,
            vu_clean_x=vu_clean_x,
            vu_mod_x=vu_mod_x,
            vu_hard_x=vu_hard_x,
            mtg_val_x=mtg_val_x,
            nc_val_x=nc_val_x,
        )

    if need_val_k:
        print("[EvalCache] Building val_known_v21_cache.npz...", flush=True)
        vk_mod_x, _ = _extract_sim_v21_batch(eval_raw_dir, catalog_rows, splits["val_known_idx"], SEED_SPEC["val_known_moderate"], "moderate", illumination_mode)
        vk_hard_x, _ = _extract_sim_v21_batch(eval_raw_dir, catalog_rows, splits["vk_hard_idx"], SEED_SPEC["val_known_hard"], "hard", illumination_mode)
        np.savez_compressed(local_val_k, vk_mod_x=vk_mod_x, vk_hard_x=vk_hard_x)

    if need_hist:
        print("[EvalCache] Building historical_benchmark_v21_cache.npz (local test_v21_eval_cache.npz)...", flush=True)
        tk_mod_x, tk_mod_u = _extract_sim_v21_batch(eval_raw_dir, catalog_rows, splits["test_known_idx"], SEED_SPEC["hist_test_known_moderate"], "moderate", illumination_mode)
        tk_mild_x, _ = _extract_sim_v21_batch(eval_raw_dir, catalog_rows, splits["test_known_idx"], SEED_SPEC["hist_test_known_mild"], "mild", illumination_mode)
        tk_hard_x, _ = _extract_sim_v21_batch(eval_raw_dir, catalog_rows, splits["test_known_idx"], SEED_SPEC["hist_test_known_hard"], "hard", illumination_mode)
        tk_rot_x, _ = _extract_sim_v21_batch(eval_raw_dir, catalog_rows, splits["rot_idx"], SEED_SPEC["hist_test_known_rot90"], "moderate", illumination_mode, extra_rotate_deg=90.0)
        hp_x, _ = _extract_sim_v21_batch(eval_raw_dir, catalog_rows, splits["hp_idx"], SEED_SPEC["hist_hard_pairs_moderate"], "moderate", illumination_mode)
        tu_photo_x, tu_photo_u = _extract_sim_v21_batch(eval_raw_dir, catalog_rows, splits["test_unknown_idx"][:120], SEED_SPEC["hist_test_unknown_moderate"], "moderate", illumination_mode)
        mtg_test_x, mtg_test_u = _extract_open_set_v21_batch(open_set_dir, [r for r in mtg_rows if r["split"] == "test"], illumination_mode)
        nc_test_x, nc_test_u = _extract_open_set_v21_batch(open_set_dir, [r for r in nc_rows if r["split"] == "test"], illumination_mode)
        deg_test_x, deg_test_u = _extract_open_set_v21_batch(open_set_dir, deg_rows, illumination_mode)
        np.savez_compressed(
            local_hist,
            tk_mod_x=tk_mod_x, tk_mod_u=tk_mod_u,
            tk_mild_x=tk_mild_x, tk_hard_x=tk_hard_x, tk_rot_x=tk_rot_x, hp_x=hp_x,
            tu_photo_x=tu_photo_x, tu_photo_u=tu_photo_u,
            mtg_test_x=mtg_test_x, mtg_test_u=mtg_test_u,
            nc_test_x=nc_test_x, nc_test_u=nc_test_u,
            deg_test_x=deg_test_x, deg_test_u=deg_test_u,
        )

    hp_payload = {
        "hard_pairs": splits["hp_idx"],
        "seed": int(SEED_SPEC["hard_pairs_selection_seed"]),
        "n": len(splits["hp_idx"]),
    }
    _atomic_write_json(work_dir / "eval_raw" / "pilot1_indices.json", hp_payload)

    # 3. Persist atomically from /content/tcg-work/ into versioned Google Drive artifact directory
    drive_cache_dir.mkdir(parents=True, exist_ok=True)
    _atomic_copy_file(local_val_os, drive_cache_dir / "val_openset_v21_cache.npz")
    _atomic_copy_file(local_val_k, drive_cache_dir / "val_known_v21_cache.npz")
    _atomic_copy_file(local_hist, drive_cache_dir / "historical_benchmark_v21_cache.npz")
    _atomic_write_json(drive_cache_dir / "hard_pairs_indices.json", hp_payload)

    files_manifest: dict[str, Any] = {}
    for fname in (
        "val_openset_v21_cache.npz",
        "val_known_v21_cache.npz",
        "historical_benchmark_v21_cache.npz",
        "hard_pairs_indices.json",
    ):
        fpath = drive_cache_dir / fname
        files_manifest[fname] = {
            "size_bytes": int(fpath.stat().st_size),
            "sha256": sha256_file(fpath),
        }

    # Write provisional manifest, then strictly verify BEFORE marking complete!
    manifest_obj = {
        **compat,
        "status": "verifying",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "build_seconds": round(perf_counter() - t0, 2),
        "files": files_manifest,
    }
    _atomic_write_json(drive_cache_dir / "cache_manifest.json", manifest_obj)

    ok_v, errs_v, info_v = verify_eval_cache_dir(
        drive_cache_dir, compat, verify_sha256=True, verify_arrays=True, require_completed_status=False
    )
    if not ok_v:
        raise RuntimeError(f"Persisted Drive eval cache verification FAILED: {errs_v}")

    # Mark complete ONLY AFTER full integrity, fingerprint, preprocessing, and protocol checks pass!
    manifest_obj["status"] = "verified_complete"
    manifest_obj["array_stats"] = info_v["array_stats"]
    _atomic_write_json(drive_cache_dir / "cache_manifest.json", manifest_obj)

    # Re-verify with require_completed_status=True
    ok_final, errs_final, info_final = verify_eval_cache_dir(
        drive_cache_dir, compat, verify_sha256=True, verify_arrays=True, require_completed_status=True
    )
    if not ok_final:
        raise RuntimeError(f"Final Drive eval cache verification FAILED: {errs_final}")

    _atomic_write_json(pointer_path, {
        "schema": EVAL_CACHE_SCHEMA,
        "cache_fingerprint": cache_fp,
        "relative_dir": f"artifacts/v2_2_sga/eval_caches/{cache_fp}",
        "status": "verified_complete",
        "updated_utc": manifest_obj["created_utc"],
        "files": files_manifest,
    })
    print(f"[EvalCache] Persisted & VERIFIED versioned Drive cache: {drive_cache_dir} ({manifest_obj['build_seconds']}s)", flush=True)

    return {
        "source": "built_and_persisted_verified",
        "cache_fingerprint": cache_fp,
        "drive_cache_dir": str(drive_cache_dir),
        "manifest": info_final["manifest"],
        "val_openset_path": drive_cache_dir / "val_openset_v21_cache.npz",
        "val_known_path": drive_cache_dir / "val_known_v21_cache.npz",
        "historical_benchmark_path": drive_cache_dir / "historical_benchmark_v21_cache.npz",
        "hard_pairs_indices": splits["hp_idx"],
    }
