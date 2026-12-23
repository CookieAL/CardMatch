"""Unit test terisolasi untuk persistensi dan verifikasi integritas eval cache di Google Drive."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tcg.common import write_csv, write_json
from tcg.eval_cache import (
    EVAL_CACHE_SCHEMA,
    compute_eval_cache_compatibility,
    sha256_file,
    verify_eval_cache_dir,
)
from tcg.features_v2 import TOTAL_DIM_V2


def _make_fake_env(tmp_path: Path) -> tuple[Path, Path, list[dict], list[dict], dict]:
    store = tmp_path / "store"
    (store / "protocols").mkdir(parents=True, exist_ok=True)
    open_set = tmp_path / "open_set"
    open_set.mkdir(parents=True, exist_ok=True)

    # Create tiny deterministic catalog & protocol manifest
    cat_rows = []
    manifest = []
    roles = (
        [("train", "1", "catalog_only")] * 4
        + [("val", "1", "val_known")] * 2
        + [("test", "1", "test_known")] * 2
        + [("val", "0", "val_unknown_excluded")] * 2
        + [("test", "0", "test_unknown_excluded")] * 2
    )
    for idx, (fsplit, in_cat, role) in enumerate(roles):
        game = "pokemon" if idx % 2 == 0 else "yugioh"
        cat_rows.append({
            "catalog_idx": str(idx),
            "game": game,
            "label": f"{game}::card_{idx}",
            "source_path": f"img_{idx}.jpg",
            "near_review": "near" if role == "test_known" else "",
        })
        manifest.append({
            "catalog_idx": str(idx),
            "franchise_split": fsplit,
            "in_identity_catalog": in_cat,
            "identity_eval_role": role,
        })

    write_csv(store / "protocols" / "protocol_manifest.csv", manifest, list(manifest[0].keys()))
    write_json(store / "protocols" / "protocol_summary.json", {"seed": 2026})
    write_csv(
        open_set / "unsupported_mtg_manifest.csv",
        [{"split": "val", "image_path": "mtg_v.jpg"}, {"split": "test", "image_path": "mtg_t.jpg"}],
        ["split", "image_path"],
    )
    write_csv(
        open_set / "noncard_real_manifest.csv",
        [{"split": "val", "image_path": "nc_v.jpg"}, {"split": "test", "image_path": "nc_t.jpg"}],
        ["split", "image_path"],
    )
    write_csv(
        open_set / "degenerate_synthetic_manifest.csv",
        [{"split": "test", "image_path": "deg_0.jpg"}],
        ["split", "image_path"],
    )

    compat = compute_eval_cache_compatibility(
        store_dir=store,
        open_set_dir=open_set,
        catalog_fingerprint="cat_fp_test",
        v2_feature_fingerprint="feat_fp_test",
        catalog_rows=cat_rows,
        manifest=manifest,
        illumination_mode="none",
    )
    return store, open_set, cat_rows, manifest, compat


def _write_valid_cache(cache_dir: Path, compat: dict) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    c = compat["protocol"]["split_counts"]
    d = TOTAL_DIM_V2
    rng = np.random.default_rng(7)

    def _mat(n: int) -> np.ndarray:
        return rng.normal(size=(n, d)).astype(np.float32)

    np.savez_compressed(
        cache_dir / "val_openset_v21_cache.npz",
        vu_clean_x=_mat(c["vu_clean"]),
        vu_mod_x=_mat(c["vu_mod"]),
        vu_hard_x=_mat(c["vu_hard"]),
        mtg_val_x=_mat(c["mtg_val"]),
        nc_val_x=_mat(c["nc_val"]),
    )
    np.savez_compressed(
        cache_dir / "val_known_v21_cache.npz",
        vk_mod_x=_mat(c["vk_mod"]),
        vk_hard_x=_mat(c["vk_hard"]),
    )
    np.savez_compressed(
        cache_dir / "historical_benchmark_v21_cache.npz",
        tk_mod_x=_mat(c["tk_mod"]),
        tk_mod_u=np.ones((c["tk_mod"],), dtype=bool),
        tk_mild_x=_mat(c["tk_mild"]),
        tk_hard_x=_mat(c["tk_hard"]),
        tk_rot_x=_mat(c["tk_rot"]),
        hp_x=_mat(c["hp"]),
        tu_photo_x=_mat(c["tu_photo"]),
        tu_photo_u=np.ones((c["tu_photo"],), dtype=bool),
        mtg_test_x=_mat(c["mtg_test"]),
        mtg_test_u=np.ones((c["mtg_test"],), dtype=bool),
        nc_test_x=_mat(c["nc_test"]),
        nc_test_u=np.ones((c["nc_test"],), dtype=bool),
        deg_test_x=_mat(c["deg_test"]),
        deg_test_u=np.zeros((c["deg_test"],), dtype=bool),
    )
    write_json(cache_dir / "hard_pairs_indices.json", {"hard_pairs": list(range(c["hp"])), "n": c["hp"]})

    files = {}
    for fn in (
        "val_openset_v21_cache.npz",
        "val_known_v21_cache.npz",
        "historical_benchmark_v21_cache.npz",
        "hard_pairs_indices.json",
    ):
        fp = cache_dir / fn
        files[fn] = {"size_bytes": fp.stat().st_size, "sha256": sha256_file(fp)}

    write_json(cache_dir / "cache_manifest.json", {
        **compat,
        "schema": EVAL_CACHE_SCHEMA,
        "status": "verified_complete",
        "files": files,
    })


def test_eval_cache_verification_passes_and_detects_incompatibilities(tmp_path: Path) -> None:
    store, open_set, cat_rows, manifest, compat = _make_fake_env(tmp_path)
    cache_dir = tmp_path / "eval_cache"
    _write_valid_cache(cache_dir, compat)

    ok, errs, info = verify_eval_cache_dir(cache_dir, compat, verify_sha256=True, verify_arrays=True)
    assert ok, f"Expected valid cache, got errors: {errs}"
    assert info["manifest"]["cache_fingerprint"] == compat["cache_fingerprint"]

    # 1. Preprocessing compatibility mismatch must fail
    compat_bad_preproc = compute_eval_cache_compatibility(
        store_dir=store, open_set_dir=open_set,
        catalog_fingerprint="cat_fp_test", v2_feature_fingerprint="feat_fp_test",
        catalog_rows=cat_rows, manifest=manifest, illumination_mode="clahe_l",
    )
    ok_p, errs_p, _ = verify_eval_cache_dir(cache_dir, compat_bad_preproc)
    assert not ok_p
    assert any("preprocessing" in e or "cache_fingerprint" in e for e in errs_p)

    # 2. Protocol compatibility mismatch must fail
    compat_bad_proto = json.loads(json.dumps(compat))
    compat_bad_proto["protocol"]["protocol_manifest_sha256"] = "0" * 64
    ok_pr, errs_pr, _ = verify_eval_cache_dir(cache_dir, compat_bad_proto)
    assert not ok_pr
    assert any("protocol" in e for e in errs_pr)

    # 3. Corrupted / NaN array + SHA-256 tamper must fail
    bad_dir = tmp_path / "eval_cache_bad_nan"
    _write_valid_cache(bad_dir, compat)
    c = compat["protocol"]["split_counts"]
    bad_mat = np.full((c["vk_mod"], TOTAL_DIM_V2), np.nan, dtype=np.float32)
    np.savez_compressed(
        bad_dir / "val_known_v21_cache.npz",
        vk_mod_x=bad_mat,
        vk_hard_x=np.ones((c["vk_hard"], TOTAL_DIM_V2), dtype=np.float32),
    )
    ok_nan, errs_nan, _ = verify_eval_cache_dir(bad_dir, compat, verify_sha256=True, verify_arrays=True)
    assert not ok_nan
    assert any("sha256 mismatch" in e or "size" in e for e in errs_nan)
    assert any("NaN or Inf" in e for e in errs_nan)
