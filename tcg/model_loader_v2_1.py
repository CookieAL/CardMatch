"""Pemuat Konfigurasi Historis CardMatch v2.1 (Baseline Pembanding Advanced GA + Lokalisasi v2.1).

Memuat pipeline v2.1 dari `artifacts/v2_1/locked_config_v2_1.json` sambil menjaga arsip
CardMatch v2 (`model_loader.py` dan `artifacts/locked_models/locked_config.json`) tetap utuh.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .catalog_v2 import load_catalog_features_v2
from .common import read_csv, read_json
from .knn_v2 import WeightedKNNIndex
from .model_loader import load_catalog_snapshot_compat, load_locked_pipelines
from .pipeline_v2_1 import CardMatchPipelineV21
from .rejection import IdentityRejectionConfig
from .rejection_v2_1 import FranchiseRejectionConfigV21


def load_locked_pipelines_v2_1(
    store_dir: Path,
    device: str | None = None,
    config_path: Path | None = None,
    include_v2_baseline: bool = False,
) -> dict[str, Any]:
    """Load verified catalog snapshot, v2 features, protocol manifest, and BOTH locked v2.1 pipelines."""
    store_dir = Path(store_dir)
    cfg_file = config_path or (store_dir / "v2_1" / "locked_config_v2_1.json")
    if not cfg_file.is_file():
        raise FileNotFoundError(
            f"Locked CardMatch v2.1 config not found: {cfg_file}. Run v2.1 calibration/experiments first."
        )
    cfg = read_json(cfg_file)
    if cfg.get("schema") != "cardmatch_locked_v2_1":
        raise ValueError(f"Unexpected v2.1 schema: {cfg.get('schema')}")

    catalog_dir, catalog_meta, catalog_rows, _, _ = load_catalog_snapshot_compat(store_dir)
    if catalog_meta["fingerprint"] != cfg["catalog_fingerprint"]:
        raise ValueError(
            f"Catalog snapshot mismatch: loaded {catalog_meta['fingerprint']}, "
            f"v2.1 config expects {cfg['catalog_fingerprint']}."
        )

    _, v2_meta, x_v2 = load_catalog_features_v2(
        catalog_dir, catalog_meta, catalog_rows, illumination_mode=cfg["illumination_mode"]
    )
    if v2_meta["fingerprint"] != cfg["v2_feature_fingerprint"]:
        raise ValueError("v2 feature cache fingerprint mismatch against locked_config_v2_1.json.")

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

    def _build_v2_1(spec: dict[str, Any], tag: str) -> CardMatchPipelineV21:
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
        return CardMatchPipelineV21(
            franchise_index=f_idx,
            identity_index=i_idx,
            franchise_rejection=FranchiseRejectionConfigV21.from_dict(spec["franchise_rejection"]),
            identity_rejection=IdentityRejectionConfig.from_dict(spec["identity_rejection"]),
            illumination_mode=cfg["illumination_mode"],
            enable_localization=bool(cfg.get("enable_localization", True)),
            routing_mode=str(cfg.get("routing_mode", "franchise_first")),
            compute_diagnostic_top5_on_reject=bool(cfg.get("compute_diagnostic_top5_on_reject", True)),
            model_tag=tag,
        )

    out: dict[str, Any] = {
        "config": cfg,
        "catalog_dir": catalog_dir,
        "catalog_meta": catalog_meta,
        "catalog_rows": catalog_rows,
        "v2_meta": v2_meta,
        "x_v2": x_v2,
        "manifest": manifest,
        "knn_pipeline": _build_v2_1(cfg["knn_only"], "CardMatch-v2.1-KNN-Only (Locked)"),
        "ga_pipeline": _build_v2_1(cfg["ga_knn"], "CardMatch-v2.1-GA-KNN (Locked)"),
    }
    if include_v2_baseline:
        v2_bundle = load_locked_pipelines(store_dir, device=device)
        out["v2_knn_pipeline"] = v2_bundle["knn_pipeline"]
        out["v2_ga_pipeline"] = v2_bundle["ga_pipeline"]
        out["v2_config"] = v2_bundle["config"]
    return out
