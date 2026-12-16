"""Clean locked-model loader for CardMatch v2 (shared by evaluation, acceptance tests, and Colab Demo)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import catalog
from .catalog_v2 import load_catalog_features_v2
from .common import file_hash, read_csv, read_json
from .knn_v2 import WeightedKNNIndex
from .pipeline import CardMatchPipeline
from .rejection import FranchiseRejectionConfig, IdentityRejectionConfig


def load_catalog_snapshot_compat(
    store_dir: Path,
    allow_pillow_drift: bool = True,
) -> tuple[Path, dict[str, Any], list[dict[str, Any]], np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Load verified legacy catalog snapshot with strict integrity checks and safe Pillow-drift compatibility.

    Legacy `tcg.catalog.load()` embeds `PIL.__version__` in its signature, which breaks fresh-runtime
    recovery whenever Colab updates Pillow (e.g. 11.3.0 -> 13.0.0) even though OpenCV, all code hashes
    (`catalog.py`, `sources.py`, `features.py`), feature specs, and all artifact SHA-256 hashes remain
    100% identical. This wrapper preserves strict validation on every code hash, OpenCV version, feature
    spec, artifact SHA-256, and row alignment without modifying the untouched legacy `catalog.py`.
    """
    store_dir = Path(store_dir)
    try:
        return catalog.load(store_dir)
    except ValueError as exc:
        if not allow_pillow_drift or "Ekstraktor/parser berubah" not in str(exc):
            raise

    directory = store_dir / (store_dir / "current").read_text(encoding="ascii").strip()
    info = read_json(directory / "run_info.json")
    cur_sig = catalog.signature()
    saved_sig = info.get("signature", {})

    cur_no_pil = {k: v for k, v in cur_sig.items() if k != "pillow"}
    saved_no_pil = {k: v for k, v in saved_sig.items() if k != "pillow"}
    if cur_no_pil != saved_no_pil:
        raise ValueError(
            "Ekstraktor/parser berubah selain versi Pillow "
            f"(diff keys: {[k for k in set(cur_no_pil) | set(saved_no_pil) if cur_no_pil.get(k) != saved_no_pil.get(k)]})."
        )

    for name in catalog.FILES:
        if file_hash(directory / name) != info["hashes"][name]:
            raise ValueError(f"Artefak berubah: {name}")

    rows = read_csv(directory / "catalog.csv")
    with np.load(directory / "features.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"], [r["row_id"] for r in rows])
        np.testing.assert_array_equal(data["labels"], [r["label"] for r in rows])
        print(
            f"[CardMatch] Loaded verified catalog snapshot with runtime Pillow drift "
            f"(saved={saved_sig.get('pillow')}, runtime={cur_sig.get('pillow')}; "
            f"OpenCV={cur_sig.get('opencv')}, code & artifact SHA-256 hashes verified identical).",
            flush=True,
        )
        return directory, info, rows, data["x"], (data["mean"], data["scale"])


def load_locked_pipelines(
    store_dir: Path,
    device: str | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Load verified catalog snapshot, v2 features, protocol manifest, and BOTH locked pipelines (KNN-Only & GA-KNN).

    Guarantees that the interactive Demo runs the exact same locked configurations, feature space,
    reference pools, routing policy, and validation-calibrated rejection thresholds evaluated on test.
    """
    store_dir = Path(store_dir)
    cfg_file = config_path or (store_dir / "locked_models" / "locked_config.json")
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Locked model config not found: {cfg_file}. Run experiments first.")
    cfg = read_json(cfg_file)

    catalog_dir, catalog_meta, catalog_rows, x_legacy, legacy_scaler = load_catalog_snapshot_compat(store_dir)
    if catalog_meta["fingerprint"] != cfg["catalog_fingerprint"]:
        raise ValueError(
            f"Catalog snapshot mismatch: loaded {catalog_meta['fingerprint']}, "
            f"locked config expects {cfg['catalog_fingerprint']}."
        )

    v2_dir, v2_meta, x_v2 = load_catalog_features_v2(
        catalog_dir, catalog_meta, catalog_rows, illumination_mode=cfg["illumination_mode"]
    )
    if v2_meta["fingerprint"] != cfg["v2_feature_fingerprint"]:
        raise ValueError("v2 feature cache fingerprint mismatch against locked_config.json.")

    manifest = read_csv(store_dir / "protocols" / "protocol_manifest.csv")
    if len(manifest) != len(catalog_rows):
        raise ValueError("Protocol manifest length mismatch against catalog.csv.")

    fr_train_idx = [int(m["catalog_idx"]) for m in manifest if m["franchise_split"] == "train"]
    id_catalog_idx = [int(m["catalog_idx"]) for m in manifest if m["in_identity_catalog"] == "1"]

    x_fr = x_v2[fr_train_idx]
    y_fr = [catalog_rows[i]["game"] for i in fr_train_idx]

    x_id = x_v2[id_catalog_idx]
    y_id = [catalog_rows[i]["label"] for i in id_catalog_idx]
    rows_id = [catalog_rows[i] for i in id_catalog_idx]

    def _build(spec: dict[str, Any], tag: str) -> CardMatchPipeline:
        f_spec = spec["franchise"]
        i_spec = spec["identity"]
        f_idx = WeightedKNNIndex(
            x_fr, y_fr,
            metric="group_weighted_l2",
            group_weights=f_spec["weights"],
            k=int(f_spec["k"]),
            voting=str(f_spec["voting"]),
            class_balanced=bool(f_spec.get("class_balanced", True)),
            device=device,
        )
        i_idx = WeightedKNNIndex(
            x_id, y_id,
            metric="group_weighted_l2",
            group_weights=i_spec["weights"],
            k=int(i_spec["k"]),
            voting=str(i_spec["voting"]),
            device=device,
            meta_rows=rows_id,
        )
        return CardMatchPipeline(
            franchise_index=f_idx,
            identity_index=i_idx,
            franchise_rejection=FranchiseRejectionConfig.from_dict(spec["franchise_rejection"]),
            identity_rejection=IdentityRejectionConfig.from_dict(spec["identity_rejection"]),
            illumination_mode=cfg["illumination_mode"],
            enable_localization=bool(cfg.get("enable_localization", True)),
            routing_mode=str(cfg.get("routing_mode", "confidence_fallback")),
            model_tag=tag,
        )

    knn_pipe = _build(cfg["knn_only"], "CardMatch-v2-KNN-Only (Locked)")
    ga_pipe = _build(cfg["ga_knn"], "CardMatch-v2-GA-KNN (Locked)")
    return {
        "config": cfg,
        "catalog_dir": catalog_dir,
        "catalog_meta": catalog_meta,
        "catalog_rows": catalog_rows,
        "v2_meta": v2_meta,
        "x_v2": x_v2,
        "manifest": manifest,
        "knn_pipeline": knn_pipe,
        "ga_pipeline": ga_pipe,
    }
