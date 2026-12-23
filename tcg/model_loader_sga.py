"""Pemuat Locked Configuration CardMatch v2.2 (Simple Genetic Algorithm).

Modul ini memuat pipeline terkunci utama dari `artifacts/v2_2_sga/locked_config_v2_2_sga.json`
sambil memverifikasi fingerprint snapshot katalog, fingerprint cache fitur v2 (922 dimensi),
kecocokan manifest protokol anti-leakage, dan mencatat SHA-256 file locked configuration.
Modul pemuat historis v2 (`model_loader.py`) dan v2.1 (`model_loader_v2_1.py`) tetap dijaga utuh.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .catalog_v2 import load_catalog_features_v2
from .common import file_hash, read_csv, read_json
from .knn_v2 import WeightedKNNIndex
from .model_loader import load_catalog_snapshot_compat, load_locked_pipelines
from .model_loader_v2_1 import load_locked_pipelines_v2_1
from .pipeline_v2_1 import CardMatchPipelineV21
from .rejection import IdentityRejectionConfig
from .rejection_v2_1 import FranchiseRejectionConfigV21

SGA_LOCKED_SCHEMA = "cardmatch_locked_v2_2_sga"


def load_locked_pipelines_v2_2_sga(
    store_dir: Path,
    device: str | None = None,
    config_path: Path | None = None,
    include_v2_1_baseline: bool = False,
    include_v2_baseline: bool = False,
) -> dict[str, Any]:
    """Memuat snapshot katalog, cache fitur v2, protokol, dan pasangan pipeline terkunci CardMatch v2.2.

    Input:
      - store_dir: path ke direktori `HOME_DIR/artifacts`.
      - device: target perangkat PyTorch ("cuda", "cpu", atau None untuk deteksi otomatis).
      - config_path: path opsional ke JSON locked configuration (default `locked_config_v2_2_sga.json`).
      - include_v2_1_baseline / include_v2_baseline: muat juga pipeline historis bila diminta.

    Output:
      Dictionary berisi `knn_pipeline` (922d seragam), `sga_pipeline` (Franchise K=5 699d &
      Identity K=1 287d), alias `ga_pipeline`, metadata konfigurasi, `config_sha256`,
      katalog terverifikasi, serta manifest protokol.

    Jaminan integritas:
      - Memastikan 480 kartu holdout Protokol D (`in_identity_catalog != "1"`) tidak pernah masuk
        ke indeks identitas 35.007 kartu.
      - Dipakai identik oleh evaluasi formal Bab 9 (`tcg-19`) dan demo interaktif Bab 10 (`tcg-21`).
    """
    store_dir = Path(store_dir)
    cfg_file = config_path or (store_dir / "v2_2_sga" / "locked_config_v2_2_sga.json")
    if not cfg_file.is_file():
        raise FileNotFoundError(
            f"Locked CardMatch v2.2 SGA config not found: {cfg_file}. Run tcg.run_experiments_sga first."
        )
    cfg_resolved = cfg_file.resolve()
    cfg = read_json(cfg_resolved)
    # Hitung SHA-256 locked configuration agar evaluasi formal test dapat memastikan config tidak berubah.
    cfg_sha256 = file_hash(cfg_resolved)
    if cfg.get("schema") != SGA_LOCKED_SCHEMA:
        raise ValueError(f"Unexpected v2.2 SGA schema: {cfg.get('schema')}")

    # Verifikasi kecocokan fingerprint snapshot katalog dan cache fitur 922 dimensi.
    catalog_dir, catalog_meta, catalog_rows, _, _ = load_catalog_snapshot_compat(store_dir)
    if catalog_meta["fingerprint"] != cfg["catalog_fingerprint"]:
        raise ValueError(
            f"Catalog snapshot mismatch: loaded {catalog_meta['fingerprint']}, "
            f"v2.2 SGA config expects {cfg['catalog_fingerprint']}."
        )

    _, v2_meta, x_v2 = load_catalog_features_v2(
        catalog_dir, catalog_meta, catalog_rows, illumination_mode=cfg["illumination_mode"]
    )
    if v2_meta["fingerprint"] != cfg["v2_feature_fingerprint"]:
        raise ValueError("v2 feature cache fingerprint mismatch against locked_config_v2_2_sga.json.")

    manifest = read_csv(store_dir / "protocols" / "protocol_manifest.csv")
    if len(manifest) != len(catalog_rows):
        raise ValueError("Protocol manifest length mismatch against catalog.csv.")

    # Pisahkan indeks pelatihan Franchise (23.058 kartu) dan indeks katalog Identitas (35.007 kartu,
    # mengecualikan 480 kartu holdout untuk pengujian open-set unknown identity).
    fr_train_idx = [int(m["catalog_idx"]) for m in manifest if m["franchise_split"] == "train"]
    id_catalog_idx = [int(m["catalog_idx"]) for m in manifest if m["in_identity_catalog"] == "1"]

    x_fr = x_v2[fr_train_idx]
    y_fr = [catalog_rows[i]["game"] for i in fr_train_idx]

    x_id = x_v2[id_catalog_idx]
    y_id = [catalog_rows[i]["label"] for i in id_catalog_idx]
    rows_id = [catalog_rows[i] for i in id_catalog_idx]

    def _build(spec: dict[str, Any], tag: str) -> CardMatchPipelineV21:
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

    primary_rep = cfg.get("primary_sga_variant", "sga_knn")
    knn_pipe = _build(cfg["knn_only"], "CardMatch-v2.2-KNN-Only (Locked)")
    sga_pipe = _build(cfg["sga_knn"], f"CardMatch-v2.2-SGA-KNN ({primary_rep})")

    out: dict[str, Any] = {
        "config": cfg,
        "config_path": cfg_resolved,
        "config_sha256": cfg_sha256,
        "catalog_dir": catalog_dir,
        "catalog_meta": catalog_meta,
        "catalog_rows": catalog_rows,
        "v2_meta": v2_meta,
        "x_v2": x_v2,
        "manifest": manifest,
        "knn_pipeline": knn_pipe,
        "sga_pipeline": sga_pipe,
        "ga_pipeline": sga_pipe,  # Compatibility alias for notebooks/evaluators
    }
    if "sga_candA_12bit" in cfg:
        out["sga_candA_pipeline"] = _build(
            cfg["sga_candA_12bit"], "CardMatch-v2.2-SGA-12bit (Candidate A)"
        )
    if "sga_candB_48bit" in cfg:
        out["sga_candB_pipeline"] = _build(
            cfg["sga_candB_48bit"], "CardMatch-v2.2-SGA-48bit (Candidate B)"
        )
    if include_v2_1_baseline:
        v21 = load_locked_pipelines_v2_1(store_dir, device=device)
        out["v2_1_knn_pipeline"] = v21["knn_pipeline"]
        out["v2_1_ga_pipeline"] = v21["ga_pipeline"]
        out["v2_1_config"] = v21["config"]
    if include_v2_baseline:
        v2 = load_locked_pipelines(store_dir, device=device)
        out["v2_knn_pipeline"] = v2["knn_pipeline"]
        out["v2_ga_pipeline"] = v2["ga_pipeline"]
        out["v2_config"] = v2["config"]
    return out
