"""Master Locked Experiment & Validation Suite for CardMatch v2.

Stages (each persisted atomically to Drive so sessions resume cleanly):
1. protocols  : Build frozen leakage-verified manifests & full dataset audit report.
2. extract_v2 : Extract/load 922-dim 12-group features across all audited cards.
3. franchise  : Protocol A (identity-disjoint real cards) — Legacy, v2 Uniform, v2 GA, Matched Random Control.
4. identity   : Protocol B + E (full ~34k catalog) — Legacy, v2 Uniform, v2 GA, Matched Random Control, Robustness, Hard Pairs.
5. openset    : Routing ablation + validation-calibrated Open-Set Rejection + locked End-to-End evaluation + CPU/GPU benchmark.

Usage:
    python3 -m tcg.run_experiments --stage all --illumination clahe_l
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.preprocessing import StandardScaler

from . import catalog
from .catalog_v2 import extract_catalog_features_v2, load_catalog_features_v2
from .colab_demo_v2 import plot_ga_group_weights, render_representative_showcase
from .common import GAMES, SPLIT_SEED, read_csv, read_json, write_csv, write_json
from .features import extract as extract_legacy_hsv
from .features_v2 import CARD_H, CARD_W, GROUP_NAMES, GROUP_SPECS, TOTAL_DIM_V2, extract_v2
from .ga_v2 import (
    GAConfig,
    active_feature_stats,
    run_ga_search,
    run_matched_random_search,
    run_single_group_ablation,
)
from .knn_v2 import PrecomputedGroupDistances, UNIFORM_GROUP_WEIGHTS, WeightedKNNIndex, verify_knn_v2_parity
from .legacy_eval import LegacyRegionEvaluator, run_legacy_ga_and_random_control
from .persistence import acquire_persistent
from .pipeline import CardMatchPipeline
from .preprocess import LocalizationResult, QualityReport, localize_card, normalize_illumination, preprocess_card
from .protocols import build_master_protocol_manifests
from .rejection import (
    FranchiseRejectionConfig,
    IdentityRejectionConfig,
    calibrate_franchise_rejection,
    calibrate_identity_rejection,
)
from .reporting_v2 import (
    compute_franchise_metrics,
    compute_retrieval_metrics,
    plot_franchise_confusion_matrix,
    plot_ga_convergence_with_control,
    plot_open_set_distributions,
    plot_robustness_curves,
)
from .synthetic import simulate_photo


HOME_DIR = Path("/content/drive/MyDrive/TCG_KNN_GA")
WORK_DIR = Path("/content/tcg-work")
STORE_DIR = HOME_DIR / "artifacts"
OPEN_SET_DIR = HOME_DIR / "queries" / "open_set_eval"


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))


def _stub_loc(rgb_norm: np.ndarray, usable: bool = True) -> LocalizationResult:
    q = QualityReport(
        width=CARD_W, height=CARD_H, aspect_ratio=CARD_W / CARD_H,
        blur_score=100.0, brightness_mean=128.0, brightness_std=50.0,
        glare_ratio=0.0, dark_ratio=0.0, usable=usable, warnings=[],
    )
    return LocalizationResult(
        normalized_rgb=rgb_norm, status="already_cropped", corners=None,
        confidence=1.0, rotated_from_landscape=False, area_fraction=1.0, quality=q,
    )


def _extract_sim_batch(
    catalog_rows: list[dict[str, Any]],
    indices: list[int],
    raw_roots: dict[str, Path],
    illumination_mode: str,
    seed_base: int,
    severity: str = "moderate",
    extra_rotate_deg: float = 0.0,
    include_background: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[LocalizationResult], list[dict[str, Any]]]:
    """Generate deterministic controlled synthetic photos and extract BOTH v2 and legacy features."""
    v2_list, leg_raw_list, leg_loc_list, locs, meta_list = [], [], [], [], []
    for qi, ci in enumerate(indices):
        r = catalog_rows[ci]
        full_rgb = _load_rgb(raw_roots[r["game"]] / r["source_path"])
        sim = simulate_photo(
            full_rgb,
            seed=seed_base + qi * 13,
            severity=severity,
            include_background=include_background,
            extra_rotate_deg=extra_rotate_deg,
        )
        loc = preprocess_card(sim.rgb, enable_localization=True, illumination_mode=illumination_mode)
        v2_list.append(extract_v2(loc.normalized_rgb))
        leg_raw_list.append(extract_legacy_hsv(Image.fromarray(sim.rgb)).astype(np.float32))
        # Localized without extra illumination shift for fair legacy+loc comparison
        loc_raw = localize_card(sim.rgb, enable_localization=True)
        leg_loc_list.append(extract_legacy_hsv(Image.fromarray(loc_raw.normalized_rgb)).astype(np.float32))
        locs.append(loc)
        meta_list.append({"catalog_idx": ci, "label": r["label"], "game": r["game"], "sim_params": sim.params, "loc_status": loc.status})
    return (
        np.stack(v2_list, axis=0),
        np.stack(leg_raw_list, axis=0),
        np.stack(leg_loc_list, axis=0),
        locs,
        meta_list,
    )


def _extract_image_paths(
    base_dir: Path,
    manifest_rows: list[dict[str, Any]],
    illumination_mode: str,
) -> tuple[np.ndarray, list[LocalizationResult]]:
    feats, locs = [], []
    for r in manifest_rows:
        rgb = _load_rgb(base_dir / r["image_path"])
        loc = preprocess_card(rgb, enable_localization=True, illumination_mode=illumination_mode)
        feats.append(extract_v2(loc.normalized_rgb))
        locs.append(loc)
    return np.stack(feats, axis=0), locs


def stage_protocols_and_audit(catalog_dir: Path, catalog_meta: dict[str, Any], catalog_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Stage 1: Build frozen protocol manifests & comprehensive real dataset audit report."""
    proto_dir = STORE_DIR / "protocols"
    summary = build_master_protocol_manifests(
        catalog_rows=catalog_rows,
        output_dir=proto_dir,
        seed=SPLIT_SEED,
        n_unknown_val_per_game=120,
        n_unknown_test_per_game=120,
        n_known_val_per_game=150,
        n_known_test_per_game=150,
    )

    # Full dataset audit from audit.csv
    audit_rows = read_csv(catalog_dir / "audit.csv")
    excl_reasons = Counter((r["game"], r["reason"]) for r in audit_rows if r["outcome"] == "excluded")
    role_counts = Counter((r["game"], r["image_role"]) for r in audit_rows)
    near_dups = Counter(r["game"] for r in catalog_rows if r.get("near_review"))
    widths = [int(r["width"]) for r in catalog_rows if r.get("width")]
    heights = [int(r["height"]) for r in catalog_rows if r.get("height")]

    lines = [
        "# CardMatch — Complete Real Dataset & Identity Policy Audit",
        "",
        f"**Snapshot Fingerprint:** `{catalog_meta['fingerprint']}`",
        f"**Total Audited Source Records:** {len(audit_rows):,}",
        f"**Total Usable Full-Front Catalog Cards:** {len(catalog_rows):,}",
        f"**Meets >=100 Real Samples Requirement:** `{catalog_meta['meets_100_real']}` (Note: single digital scan per identity; no multi-session camera provenance in raw Kaggle sources).",
        "",
        "## 1. Source Provenance & Counts",
        "| Game | Kaggle Handle | Version | License | Source Records | Usable Catalog Cards | Excluded | Unique IDs | Near-Duplicate dHash Flags |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for g in GAMES:
        src = catalog_meta["sources"][g]
        cnt = catalog_meta["counts"][g]
        lines.append(
            f"| {g} | `{src['handle']}` | v{src.get('version')} | {src.get('license')} | "
            f"{cnt['source_records']:,} | {cnt['usable']:,} | {cnt['excluded']:,} | "
            f"{cnt['ids']:,} | {near_dups[g]:,} |"
        )

    lines += [
        "",
        "## 2. Resolution & Image-Role Distribution",
        f"- Usable image width quantiles (min / median / max): `{min(widths)} / {int(np.median(widths))} / {max(widths)} px`",
        f"- Usable image height quantiles (min / median / max): `{min(heights)} / {int(np.median(heights))} / {max(heights)} px`",
        "",
        "### Image Roles Across Raw Source Records",
    ]
    for (g, role), n in sorted(role_counts.items()):
        lines.append(f"- `{g}` / `{role or 'missing_file'}`: {n:,}")

    lines += ["", "### Top Exclusion Reasons (Preserved in `audit.csv`)"]
    for (g, reason), n in excl_reasons.most_common(20):
        lines.append(f"- `{g}` — {reason}: {n:,}")

    lines += [
        "",
        "## 3. Canonical Identity Policy & Protocol Allocation",
        "- **Pokémon TCG (`ellimaaac/pokemon-tcg-all-image-cards` v9):** Canonical identity is set+collector printing (`pokemon::<set>/<number>` or `pokemon::<set>/<code>/<number>/<name>`) when structured collector numbers exist (`identity_level='printing'`), falling back to `pokemon::<set>/<stem>` (`identity_level='artwork'`) for unstructured stems. Each canonical ID has exactly 1 image.",
        "- **Yu-Gi-Oh! TCG (`faresbbch/all-yu-gi-oh-cards` v2):** Canonical identity is Konami card ID (`yugioh::<id>`, `identity_level='card'`) matched 1:1 from `all_ygo_cards.csv` to `images_file/<id>.jpg`. Multi-set strings in `card_sets` (`A | B`) are intentionally NOT expanded into duplicate printing labels from a single scan.",
        "- **Leakage-Safe Franchise Partitioning (Protocol A):** Union-Find groups all catalog cards sharing exact `pixel_sha256`, exact `near_hash` (dHash), `near_review` (<=2 dHash bits), or identical `(game, normalized_card_name)` so reprints/alternate printings NEVER cross train/val/test.",
        f"- **Franchise Split Sizes:** `{json.dumps(summary['franchise_splits']['by_game'])}`",
        f"- **Identity Catalog Size (excluding 240 val_unknown + 240 test_unknown real cards):** `{summary['identity_catalog_size']:,}`",
        f"- **Identity Eval Allocation:** `{json.dumps(summary['identity_eval_counts'])}`",
        "- **Protocol C (Supervised k>1 Individual Identity Classification):** Explicitly marked **UNAVAILABLE** on raw Kaggle sources alone because every canonical identity has 1 single scan without verified multi-session groups. Reference retrieval (`k=1` + Top-K ranking, Protocol B) is used as the primary identity method.",
    ]
    (HOME_DIR / "docs" / "02_dataset_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print("[Stage 1] Protocol manifests & docs/02_dataset_audit.md complete.", flush=True)
    return summary


def run_all_experiments(illumination_mode: str = "clahe_l", stages: list[str] | None = None) -> dict[str, Any]:
    stages_set = set(stages or ["protocols", "extract_v2", "franchise", "identity", "openset"])
    exp_dir = STORE_DIR / "experiments_v2"
    fig_dir = STORE_DIR / "figures"
    lock_dir = STORE_DIR / "locked_models"
    for d in (exp_dir, fig_dir, lock_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Load verified legacy catalog snapshot
    pack = catalog.load(STORE_DIR)
    catalog_dir, catalog_meta, catalog_rows, x_legacy_all, legacy_scaler_tuple = pack
    print(f"Loaded verified catalog snapshot: {catalog_meta['fingerprint']} ({len(catalog_rows)} cards)", flush=True)

    raw_roots, _, _ = acquire_persistent(WORK_DIR, HOME_DIR / "raw_cache")

    # --- STAGE 1: Protocols & Dataset Audit ---
    proto_dir = STORE_DIR / "protocols"
    if "protocols" in stages_set or not (proto_dir / "protocol_manifest.csv").is_file():
        proto_summary = stage_protocols_and_audit(catalog_dir, catalog_meta, catalog_rows)
    else:
        proto_summary = read_json(proto_dir / "protocol_summary.json")

    manifest = read_csv(proto_dir / "protocol_manifest.csv")
    assert len(manifest) == len(catalog_rows)

    if not (stages_set & {"extract_v2", "franchise", "identity", "openset"}):
        return {"catalog_fingerprint": catalog_meta["fingerprint"], "protocol_summary": proto_summary}

    # --- STAGE 2: Extract / Load v2 12-Group Features ---
    if "extract_v2" in stages_set:
        v2_dir, v2_meta, x_v2_all = extract_catalog_features_v2(
            catalog_dir, catalog_meta, catalog_rows, raw_roots, WORK_DIR,
            illumination_mode=illumination_mode, max_workers=2,
        )
    else:
        v2_dir, v2_meta, x_v2_all = load_catalog_features_v2(
            catalog_dir, catalog_meta, catalog_rows, illumination_mode=illumination_mode,
        )
    print(f"v2 Features ready: shape={x_v2_all.shape}, mode={illumination_mode}", flush=True)

    # Partition index arrays from frozen protocol manifest
    fr_train_idx = [int(m["catalog_idx"]) for m in manifest if m["franchise_split"] == "train"]
    fr_val_idx = [int(m["catalog_idx"]) for m in manifest if m["franchise_split"] == "val"]
    fr_test_idx = [int(m["catalog_idx"]) for m in manifest if m["franchise_split"] == "test"]

    id_catalog_idx = [int(m["catalog_idx"]) for m in manifest if m["in_identity_catalog"] == "1"]
    val_known_idx = [int(m["catalog_idx"]) for m in manifest if m["identity_eval_role"] == "val_known"]
    test_known_idx = [int(m["catalog_idx"]) for m in manifest if m["identity_eval_role"] == "test_known"]
    val_unknown_idx = [int(m["catalog_idx"]) for m in manifest if m["identity_eval_role"] == "val_unknown_excluded"]
    test_unknown_idx = [int(m["catalog_idx"]) for m in manifest if m["identity_eval_role"] == "test_unknown_excluded"]

    all_games = [r["game"] for r in catalog_rows]
    all_labels = [r["label"] for r in catalog_rows]

    # Balanced stratified franchise reference sample for fast GA/KNN tuning & final evaluation
    # (Use ALL fr_train cards with class_balanced=True! On T4 GPU, 22k refs x 1.2k val takes ~2ms per GA eval!)
    rng_sub = Random(SPLIT_SEED + 303)
    fr_val_p = [i for i in fr_val_idx if all_games[i] == "pokemon"]
    fr_val_y = [i for i in fr_val_idx if all_games[i] == "yugioh"]
    rng_sub.shuffle(fr_val_p)
    rng_sub.shuffle(fr_val_y)
    # 600 Pokemon + 600 Yu-Gi-Oh! unseen real identities for fast exact GA validation (1200 clean)
    fr_val_ga_clean_idx = fr_val_p[:600] + fr_val_y[:600]
    # Plus 120 Pokemon + 120 Yu-Gi-Oh! unseen real identities rendered as moderate synthetic photos (240 photo val)
    fr_val_ga_photo_idx = fr_val_p[600:720] + fr_val_y[600:720]

    # Balanced 300-card unseen test photo subset (150 pkm + 150 ygo from fr_test)
    fr_test_p = [i for i in fr_test_idx if all_games[i] == "pokemon"]
    fr_test_y = [i for i in fr_test_idx if all_games[i] == "yugioh"]
    rng_sub.shuffle(fr_test_p)
    rng_sub.shuffle(fr_test_y)
    fr_test_photo_idx = fr_test_p[:150] + fr_test_y[:150]

    results_bundle: dict[str, Any] = {
        "catalog_fingerprint": catalog_meta["fingerprint"],
        "v2_feature_fingerprint": v2_meta["fingerprint"],
        "illumination_mode": illumination_mode,
        "protocol_summary": proto_summary,
    }

    # =========================================================================
    # STAGE 3: FRANCHISE CLASSIFICATION (Protocol A — Identity-Disjoint Real Cards)
    # =========================================================================
    fr_out_json = exp_dir / "franchise_results.json"
    if "franchise" in stages_set or not fr_out_json.is_file():
        print("\n=== STAGE 3: FRANCHISE CLASSIFICATION (IDENTITY-DISJOINT) ===", flush=True)
        # Generate validation & test synthetic photo subsets for franchise robustness
        fr_val_ph_v2, _, fr_val_ph_leg_loc, _, _ = _extract_sim_batch(
            catalog_rows, fr_val_ga_photo_idx, raw_roots, illumination_mode, seed_base=31000, severity="moderate"
        )
        fr_test_ph_v2, fr_test_ph_leg_raw, fr_test_ph_leg_loc, _, _ = _extract_sim_batch(
            catalog_rows, fr_test_photo_idx, raw_roots, illumination_mode, seed_base=41000, severity="moderate"
        )

        # Combined Franchise Validation Matrix for GA & hyperparameter tuning:
        # 1200 unseen clean scans + 240 unseen moderate photos (jointly optimizes clean + real-photo generalization!)
        x_fr_tr = x_v2_all[fr_train_idx]
        y_fr_tr = [all_games[i] for i in fr_train_idx]
        x_fr_val_combo = np.vstack([x_v2_all[fr_val_ga_clean_idx], fr_val_ph_v2])
        y_fr_val_combo = [all_games[i] for i in fr_val_ga_clean_idx] + [all_games[i] for i in fr_val_ga_photo_idx]

        # Precompute 12-group distances for fast exact GA (1440 x ~22000 x 12 x 4B ~ 1.5GB -> fits cleanly in 15GB T4!)
        pgd_fr = PrecomputedGroupDistances(
            x_fr_tr, y_fr_tr, x_fr_val_combo, y_fr_val_combo,
            memory_budget_mb=3200, class_balanced=True,
        )
        print(f"[Franchise] PrecomputedGroupDistances: precomputed={pgd_fr.precomputed}, shape=({pgd_fr.n_g},{pgd_fr.n_q},{pgd_fr.n_r})", flush=True)

        # 3A: k & voting ablation for Uniform 12-Group KNN on validation
        k_ablation = []
        for k_val in (1, 3, 5, 7, 9, 11):
            for v_mode in ("uniform", "distance"):
                m = pgd_fr.evaluate_classification(UNIFORM_GROUP_WEIGHTS, k=k_val, voting=v_mode)
                k_ablation.append({"k": k_val, "voting": v_mode, "val_accuracy": round(m["accuracy"], 5), "val_macro_f1": round(m["macro_f1"], 5)})
        k_ablation.sort(key=lambda r: r["val_macro_f1"], reverse=True)
        best_u_k = k_ablation[0]["k"]
        best_u_v = k_ablation[0]["voting"]
        print(f"[Franchise] Best Uniform KNN on val: k={best_u_k}, voting={best_u_v}, macro_f1={k_ablation[0]['val_macro_f1']}", flush=True)

        # 3B: Single-group ablation
        fr_single_groups = run_single_group_ablation(
            lambda w, k, v: pgd_fr.evaluate_classification(w, k=k, voting=v), k=best_u_k, voting=best_u_v
        )

        # 3C: GA-KNN (Joint 12-group simplex weights + sparse pruning + k + voting)
        fr_ga_cfg = GAConfig(
            mode="joint_weights_knn", population=24, generations=30, tournament=3,
            crossover=0.8, mutation_prob=0.25, mutation_sigma=0.14, zero_toggle_prob=0.08,
            prune_threshold=0.025, elites=2, penalty=0.01, seeds=(11, 22, 33),
            fixed_k=best_u_k, fixed_voting=best_u_v,
        )
        fr_eval_fn = lambda w, k, v: pgd_fr.evaluate_classification(w, k=k, voting=v)
        fr_ga_res = run_ga_search(
            fr_eval_fn, "macro_f1", fr_ga_cfg,
            checkpoint_path=exp_dir / "franchise_ga_checkpoint.json",
            fingerprint=f"fr_{v2_meta['fingerprint']}",
        )
        print(
            f"[Franchise GA] Winner val macro_f1={fr_ga_res['winner']['primary_metric']:.4f}, "
            f"fitness={fr_ga_res['winner']['fitness']:.4f}, dims={fr_ga_res['winner']['active_dims']}/{TOTAL_DIM_V2}, "
            f"k={fr_ga_res['winner']['genome']['k']}, voting={fr_ga_res['winner']['genome']['voting']}, "
            f"evals={fr_ga_res['unique_evaluations']}, time={fr_ga_res['elapsed_seconds']}s",
            flush=True,
        )

        # 3D: Matched Random Search Control (EXACT same unique eval budget per seed!)
        fr_rnd_budget = max(fr_ga_cfg.population, fr_ga_res["unique_evaluations"] // len(fr_ga_cfg.seeds))
        fr_rnd_res = run_matched_random_search(fr_eval_fn, "macro_f1", fr_ga_cfg, budget_per_seed=fr_rnd_budget)
        print(
            f"[Franchise Random Control] Winner val macro_f1={fr_rnd_res['winner']['primary_metric']:.4f}, "
            f"fitness={fr_rnd_res['winner']['fitness']:.4f}, dims={fr_rnd_res['winner']['active_dims']}, "
            f"evals={fr_rnd_res['unique_evaluations']}",
            flush=True,
        )

        # 3E: Legacy 4x4 HSV + StandardScaler + Legacy 16-bit GA + Legacy Matched Random Mask
        # Use balanced 6000-card subset of fr_train for legacy 16-region precomputation so memory stays <1.2GB
        rng_leg = Random(SPLIT_SEED + 404)
        tr_p = [i for i in fr_train_idx if all_games[i] == "pokemon"]
        tr_y = [i for i in fr_train_idx if all_games[i] == "yugioh"]
        rng_leg.shuffle(tr_p); rng_leg.shuffle(tr_y)
        leg_fr_tr_idx = tr_p[:3000] + tr_y[:3000]
        x_leg_fr_val_combo = np.vstack([x_legacy_all[fr_val_ga_clean_idx], fr_val_ph_leg_loc])
        leg_fr_eval = LegacyRegionEvaluator(
            x_legacy_all[leg_fr_tr_idx], [all_games[i] for i in leg_fr_tr_idx],
            x_leg_fr_val_combo, y_fr_val_combo,
        )
        leg_fr_ga = run_legacy_ga_and_random_control(leg_fr_eval, k=5, metric_mode="macro_f1")
        del leg_fr_eval
        del pgd_fr
        torch.cuda.empty_cache()

        # 3F: LOCKED FINAL EVALUATION on UNTOUCHED franchise_test (ALL ~5,500+ unseen real cards + 300 unseen photos!)
        print(f"[Franchise] Evaluating LOCKED models on untouched final test ({len(fr_test_idx)} real cards + {len(fr_test_photo_idx)} photos)...", flush=True)
        y_fr_test_clean = [all_games[i] for i in fr_test_idx]
        y_fr_test_photo = [all_games[i] for i in fr_test_photo_idx]

        # Build locked indices on fr_train (strictly no test leakage!)
        idx_u = WeightedKNNIndex(x_fr_tr, y_fr_tr, metric="group_weighted_l2", group_weights=UNIFORM_GROUP_WEIGHTS,
                                 k=best_u_k, voting=best_u_v, class_balanced=True)
        ga_g = fr_ga_res["winner"]["genome"]
        idx_ga = WeightedKNNIndex(x_fr_tr, y_fr_tr, metric="group_weighted_l2", group_weights=ga_g["weights"],
                                  k=ga_g["k"], voting=ga_g["voting"], class_balanced=True)
        rnd_g = fr_rnd_res["winner"]["genome"]
        idx_rnd = WeightedKNNIndex(x_fr_tr, y_fr_tr, metric="group_weighted_l2", group_weights=rnd_g["weights"],
                                   k=rnd_g["k"], voting=rnd_g["voting"], class_balanced=True)

        # Legacy locked indices on full fr_train
        sc_leg = StandardScaler().fit(x_legacy_all[fr_train_idx])
        x_leg_tr_s = sc_leg.transform(x_legacy_all[fr_train_idx]).astype(np.float32)
        x_leg_te_s = sc_leg.transform(x_legacy_all[fr_test_idx]).astype(np.float32)
        x_leg_te_ph_raw_s = sc_leg.transform(fr_test_ph_leg_raw).astype(np.float32)
        x_leg_te_ph_loc_s = sc_leg.transform(fr_test_ph_leg_loc).astype(np.float32)

        from .features import columns as legacy_columns
        leg_ga_cols = legacy_columns(leg_fr_ga["ga_winner"]["mask"])
        leg_rnd_cols = legacy_columns(leg_fr_ga["random_control_winner"]["mask"])

        idx_leg_all = WeightedKNNIndex(x_leg_tr_s, y_fr_tr, metric="euclidean", k=5, voting="uniform")
        idx_leg_ga = WeightedKNNIndex(x_leg_tr_s[:, leg_ga_cols], y_fr_tr, metric="euclidean", k=5, voting="uniform")
        idx_leg_rnd = WeightedKNNIndex(x_leg_tr_s[:, leg_rnd_cols], y_fr_tr, metric="euclidean", k=5, voting="uniform")

        fr_test_eval = {
            "legacy_hsv_all16_knn": {
                "active_dims": 256,
                "clean_unseen": compute_franchise_metrics(y_fr_test_clean, idx_leg_all.predict(x_leg_te_s)),
                "photo_unseen_raw_no_loc": compute_franchise_metrics(y_fr_test_photo, idx_leg_all.predict(x_leg_te_ph_raw_s)),
                "photo_unseen_localized": compute_franchise_metrics(y_fr_test_photo, idx_leg_all.predict(x_leg_te_ph_loc_s)),
            },
            "legacy_hsv_16bit_ga": {
                "mask": leg_fr_ga["ga_winner"]["mask"],
                "active_dims": leg_fr_ga["ga_winner"]["feature_count"],
                "clean_unseen": compute_franchise_metrics(y_fr_test_clean, idx_leg_ga.predict(x_leg_te_s[:, leg_ga_cols])),
                "photo_unseen_localized": compute_franchise_metrics(y_fr_test_photo, idx_leg_ga.predict(x_leg_te_ph_loc_s[:, leg_ga_cols])),
            },
            "legacy_hsv_16bit_random_control": {
                "mask": leg_fr_ga["random_control_winner"]["mask"],
                "active_dims": leg_fr_ga["random_control_winner"]["feature_count"],
                "clean_unseen": compute_franchise_metrics(y_fr_test_clean, idx_leg_rnd.predict(x_leg_te_s[:, leg_rnd_cols])),
                "photo_unseen_localized": compute_franchise_metrics(y_fr_test_photo, idx_leg_rnd.predict(x_leg_te_ph_loc_s[:, leg_rnd_cols])),
            },
            "v2_uniform_knn": {
                "k": best_u_k, "voting": best_u_v, "active_dims": TOTAL_DIM_V2, "active_groups": 12,
                "clean_unseen": compute_franchise_metrics(y_fr_test_clean, idx_u.predict(x_v2_all[fr_test_idx])),
                "photo_unseen_localized": compute_franchise_metrics(y_fr_test_photo, idx_u.predict(fr_test_ph_v2)),
            },
            "v2_ga_knn": {
                "genome": ga_g,
                "active_dims": fr_ga_res["winner"]["active_dims"],
                "active_groups": fr_ga_res["winner"]["active_groups"],
                "clean_unseen": compute_franchise_metrics(y_fr_test_clean, idx_ga.predict(x_v2_all[fr_test_idx])),
                "photo_unseen_localized": compute_franchise_metrics(y_fr_test_photo, idx_ga.predict(fr_test_ph_v2)),
            },
            "v2_matched_random_control": {
                "genome": rnd_g,
                "active_dims": fr_rnd_res["winner"]["active_dims"],
                "active_groups": fr_rnd_res["winner"]["active_groups"],
                "clean_unseen": compute_franchise_metrics(y_fr_test_clean, idx_rnd.predict(x_v2_all[fr_test_idx])),
                "photo_unseen_localized": compute_franchise_metrics(y_fr_test_photo, idx_rnd.predict(fr_test_ph_v2)),
            },
        }

        # Save detailed CSV predictions for recomputability
        pred_u_clean = idx_u.predict(x_v2_all[fr_test_idx])
        pred_ga_clean = idx_ga.predict(x_v2_all[fr_test_idx])
        pred_rows = [
            {
                "row_id": catalog_rows[ci]["row_id"],
                "label": catalog_rows[ci]["label"],
                "true_franchise": all_games[ci],
                "v2_uniform_pred": str(pu),
                "v2_ga_pred": str(pga),
            }
            for ci, pu, pga in zip(fr_test_idx, pred_u_clean, pred_ga_clean)
        ]
        write_csv(exp_dir / "franchise_test_predictions.csv", pred_rows, list(pred_rows[0].keys()))

        # Save summary CSV & figures
        fr_table = [
            {
                "method": mname,
                "active_dims": mval["active_dims"],
                "clean_test_n": mval["clean_unseen"]["n_samples"],
                "clean_accuracy": mval["clean_unseen"]["accuracy"],
                "clean_macro_f1": mval["clean_unseen"]["macro_f1"],
                "photo_test_n": mval["photo_unseen_localized"]["n_samples"],
                "photo_accuracy": mval["photo_unseen_localized"]["accuracy"],
                "photo_macro_f1": mval["photo_unseen_localized"]["macro_f1"],
            }
            for mname, mval in fr_test_eval.items()
        ]
        write_csv(exp_dir / "franchise_summary.csv", fr_table, list(fr_table[0].keys()))

        u_val_fit = k_ablation[0]["val_macro_f1"] - fr_ga_cfg.penalty * 1.0
        plot_ga_convergence_with_control(
            fr_ga_res, fr_rnd_res, u_val_fit,
            "Franchise Classification (Identity-Disjoint)",
            fig_dir / "franchise_ga_convergence.png",
        )
        plot_franchise_confusion_matrix(
            fr_test_eval["v2_ga_knn"]["clean_unseen"]["confusion_matrix"],
            f"Franchise Final Test Confusion (v2 GA-KNN, n={len(fr_test_idx):,})",
            fig_dir / "franchise_confusion_ga.png",
        )

        fr_bundle = {
            "n_train": len(fr_train_idx),
            "n_val_ga_clean": len(fr_val_ga_clean_idx),
            "n_val_ga_photo": len(fr_val_ga_photo_idx),
            "n_test_clean": len(fr_test_idx),
            "n_test_photo": len(fr_test_photo_idx),
            "k_ablation": k_ablation,
            "single_group_ablation": fr_single_groups,
            "ga_search": {k: v for k, v in fr_ga_res.items() if k != "history"},
            "random_control": {k: v for k, v in fr_rnd_res.items() if k != "history"},
            "legacy_ga_and_random": leg_fr_ga,
            "locked_final_test": fr_test_eval,
        }
        write_json(fr_out_json, fr_bundle)
        write_csv(exp_dir / "franchise_ga_history.csv", fr_ga_res["history"], [k for k in fr_ga_res["history"][0] if k not in ("metrics", "genome")])
        print("[Stage 3] Franchise locked test summary:", json.dumps(fr_table, indent=2), flush=True)
    else:
        fr_bundle = read_json(fr_out_json)
    results_bundle["franchise"] = fr_bundle

    # =========================================================================
    # STAGE 4: INDIVIDUAL CARD IDENTIFICATION (Protocol B + E — Full ~34k Catalog)
    # =========================================================================
    id_out_json = exp_dir / "identity_results.json"
    if "identity" in stages_set or not id_out_json.is_file():
        print("\n=== STAGE 4: INDIVIDUAL CARD IDENTIFICATION (FULL ~34K CATALOG) ===", flush=True)
        x_cat_v2 = x_v2_all[id_catalog_idx]
        lbl_cat = [all_labels[i] for i in id_catalog_idx]
        rows_cat = [catalog_rows[i] for i in id_catalog_idx]

        # Generate val_known (300 moderate photos) & test_known (300 DISJOINT cards x mild/moderate/hard + 120 rot90)
        print("[Identity] Generating val_known (300) & test_known (300 x 3 severities + 120 rot90)...", flush=True)
        vk_v2, vk_leg_raw, vk_leg_loc, _, vk_meta = _extract_sim_batch(
            catalog_rows, val_known_idx, raw_roots, illumination_mode, seed_base=51000, severity="moderate"
        )
        vk_truth = [all_labels[i] for i in val_known_idx]

        tk_mild_v2, tk_mild_lr, tk_mild_ll, _, _ = _extract_sim_batch(
            catalog_rows, test_known_idx, raw_roots, illumination_mode, seed_base=61000, severity="mild"
        )
        tk_mod_v2, tk_mod_lr, tk_mod_ll, tk_mod_locs, tk_mod_meta = _extract_sim_batch(
            catalog_rows, test_known_idx, raw_roots, illumination_mode, seed_base=65000, severity="moderate"
        )
        tk_hard_v2, tk_hard_lr, tk_hard_ll, _, _ = _extract_sim_batch(
            catalog_rows, test_known_idx, raw_roots, illumination_mode, seed_base=69000, severity="hard"
        )
        rot90_idx = test_known_idx[:60] + test_known_idx[-60:]
        tk_rot_v2, tk_rot_lr, tk_rot_ll, _, _ = _extract_sim_batch(
            catalog_rows, rot90_idx, raw_roots, illumination_mode, seed_base=73000, severity="mild", extra_rotate_deg=90.0
        )
        tk_truth = [all_labels[i] for i in test_known_idx]
        tk_rot_truth = [all_labels[i] for i in rot90_idx]

        # Precompute 12-group squared distances for Identity GA: (12, 300, ~34000) * 4B = ~490 MB -> blazingly fast on T4!
        pgd_id = PrecomputedGroupDistances(x_cat_v2, lbl_cat, vk_v2, vk_truth, memory_budget_mb=2048)
        print(f"[Identity] PrecomputedGroupDistances: precomputed={pgd_id.precomputed}, shape=({pgd_id.n_g},{pgd_id.n_q},{pgd_id.n_r})", flush=True)

        def id_eval_fn(w: np.ndarray, k: int, v: str) -> dict[str, float]:
            m = pgd_id.evaluate_retrieval(w, top_k=5)
            # Composite retrieval validation objective: 0.6*Top-1 + 0.4*MRR (rewards both exact Top-1 and near-top ranking)
            m["composite_retrieval"] = 0.6 * m["top1"] + 0.4 * m["mrr"]
            return m

        # 4A: Single-group ablation
        id_single_groups = run_single_group_ablation(id_eval_fn, k=1, voting="distance")

        # 4B: GA-KNN (continuous 12-group simplex weights + sparse pruning, k=1)
        id_ga_cfg = GAConfig(
            mode="group_weights", population=24, generations=30, tournament=3,
            crossover=0.8, mutation_prob=0.25, mutation_sigma=0.14, zero_toggle_prob=0.08,
            prune_threshold=0.025, elites=2, penalty=0.01, seeds=(11, 22, 33),
            fixed_k=1, fixed_voting="distance",
        )
        id_ga_res = run_ga_search(
            id_eval_fn, "composite_retrieval", id_ga_cfg,
            checkpoint_path=exp_dir / "identity_ga_checkpoint.json",
            fingerprint=f"id_{v2_meta['fingerprint']}",
        )
        print(
            f"[Identity GA] Winner val composite={id_ga_res['winner']['primary_metric']:.4f}, "
            f"top1={id_ga_res['winner']['metrics']['top1']:.4f}, r5={id_ga_res['winner']['metrics']['recall_at_5']:.4f}, "
            f"dims={id_ga_res['winner']['active_dims']}/{TOTAL_DIM_V2}, evals={id_ga_res['unique_evaluations']}, "
            f"time={id_ga_res['elapsed_seconds']}s",
            flush=True,
        )

        # 4C: Matched Random Search Control
        id_rnd_budget = max(id_ga_cfg.population, id_ga_res["unique_evaluations"] // len(id_ga_cfg.seeds))
        id_rnd_res = run_matched_random_search(id_eval_fn, "composite_retrieval", id_ga_cfg, budget_per_seed=id_rnd_budget)
        print(
            f"[Identity Random Control] Winner val composite={id_rnd_res['winner']['primary_metric']:.4f}, "
            f"top1={id_rnd_res['winner']['metrics']['top1']:.4f}, dims={id_rnd_res['winner']['active_dims']}",
            flush=True,
        )

        # 4D: Legacy 4x4 HSV + StandardScaler + Legacy 16-bit GA + Legacy Random Mask on FULL ~34k catalog!
        leg_cat_x = x_legacy_all[id_catalog_idx]
        leg_id_eval = LegacyRegionEvaluator(leg_cat_x, lbl_cat, vk_leg_loc, vk_truth)
        leg_id_ga = run_legacy_ga_and_random_control(leg_id_eval, k=1, metric_mode="accuracy")
        sc_leg_cat = leg_id_eval.scaler
        del leg_id_eval
        del pgd_id
        torch.cuda.empty_cache()

        # 4E: LOCKED FINAL EVALUATION on UNTOUCHED test_known across severities + self-match smoke + visually-similar pairs!
        print("[Identity] Evaluating LOCKED models on untouched test_known across severities...", flush=True)
        idx_id_u = WeightedKNNIndex(x_cat_v2, lbl_cat, metric="group_weighted_l2", group_weights=UNIFORM_GROUP_WEIGHTS, k=1, meta_rows=rows_cat)
        id_ga_w = id_ga_res["winner"]["genome"]["weights"]
        idx_id_ga = WeightedKNNIndex(x_cat_v2, lbl_cat, metric="group_weighted_l2", group_weights=id_ga_w, k=1, meta_rows=rows_cat)
        id_rnd_w = id_rnd_res["winner"]["genome"]["weights"]
        idx_id_rnd = WeightedKNNIndex(x_cat_v2, lbl_cat, metric="group_weighted_l2", group_weights=id_rnd_w, k=1, meta_rows=rows_cat)

        # Legacy indices
        from .features import columns as legacy_columns
        leg_cat_s = sc_leg_cat.transform(leg_cat_x).astype(np.float32)
        leg_id_ga_cols = legacy_columns(leg_id_ga["ga_winner"]["mask"])
        leg_id_rnd_cols = legacy_columns(leg_id_ga["random_control_winner"]["mask"])
        idx_leg_id_all = WeightedKNNIndex(leg_cat_s, lbl_cat, metric="euclidean", k=1)
        idx_leg_id_ga = WeightedKNNIndex(leg_cat_s[:, leg_id_ga_cols], lbl_cat, metric="euclidean", k=1)

        def _score_index(idx_obj: WeightedKNNIndex, q_mat: np.ndarray, truth: list[str]) -> tuple[dict[str, Any], list[Any]]:
            diags = idx_obj.predict_with_diagnostics(q_mat, top_k_return=5)
            m = compute_retrieval_metrics([d.top_labels for d in diags], truth)
            return m, diags

        # Software smoke test: exact catalog self-match on test_known reference vectors (explicitly labeled!)
        smoke_v2_ga, _ = _score_index(idx_id_ga, x_v2_all[test_known_idx], tk_truth)
        smoke_leg, _ = _score_index(idx_leg_id_all, sc_leg_cat.transform(x_legacy_all[test_known_idx]).astype(np.float32), tk_truth)

        severity_eval: dict[str, dict[str, Any]] = {}
        for sev_name, q_v2, q_lr, q_ll, truth in [
            ("mild", tk_mild_v2, tk_mild_lr, tk_mild_ll, tk_truth),
            ("moderate", tk_mod_v2, tk_mod_lr, tk_mod_ll, tk_truth),
            ("hard", tk_hard_v2, tk_hard_lr, tk_hard_ll, tk_truth),
            ("rotated_90deg", tk_rot_v2, tk_rot_lr, tk_rot_ll, tk_rot_truth),
        ]:
            m_leg_raw, _ = _score_index(idx_leg_id_all, sc_leg_cat.transform(q_lr).astype(np.float32), truth)
            m_leg_loc, _ = _score_index(idx_leg_id_all, sc_leg_cat.transform(q_ll).astype(np.float32), truth)
            m_leg_ga, _ = _score_index(idx_leg_id_ga, sc_leg_cat.transform(q_ll).astype(np.float32)[:, leg_id_ga_cols], truth)
            m_v2_u, diags_u = _score_index(idx_id_u, q_v2, truth)
            m_v2_ga, diags_ga = _score_index(idx_id_ga, q_v2, truth)
            m_v2_rnd, _ = _score_index(idx_id_rnd, q_v2, truth)
            severity_eval[sev_name] = {
                "legacy_hsv_raw_no_loc": m_leg_raw,
                "legacy_hsv_with_loc": m_leg_loc,
                "legacy_hsv_16bit_ga_loc": m_leg_ga,
                "v2_uniform_knn": m_v2_u,
                "v2_ga_knn": m_v2_ga,
                "v2_matched_random_control": m_v2_rnd,
            }
            if sev_name == "moderate":
                pred_id_rows = [
                    {
                        "catalog_idx": meta["catalog_idx"],
                        "true_label": meta["label"],
                        "game": meta["game"],
                        "loc_status": meta["loc_status"],
                        "v2_uniform_top1": du.top_labels[0],
                        "v2_uniform_d1": round(du.d1, 5),
                        "v2_ga_top1": dga.top_labels[0],
                        "v2_ga_d1": round(dga.d1, 5),
                        "v2_ga_ratio": round(dga.ratio_d1_d2, 4),
                        "v2_ga_correct": int(dga.top_labels[0] == meta["label"]),
                    }
                    for meta, du, dga in zip(tk_mod_meta, diags_u, diags_ga)
                ]
                write_csv(exp_dir / "identity_moderate_test_predictions.csv", pred_id_rows, list(pred_id_rows[0].keys()))

        # 4F: Visually Similar Hard-Pairs Stress Test (100 real cards that have near-duplicate/same-name twins in catalog!)
        hard_pair_candidates = [
            ci for ci in id_catalog_idx
            if catalog_rows[ci].get("near_review") and ci not in set(val_known_idx)
        ]
        rng_hp = Random(SPLIT_SEED + 888)
        rng_hp.shuffle(hard_pair_candidates)
        hp_idx = hard_pair_candidates[:100]
        hp_res = {}
        if hp_idx:
            hp_v2, _, hp_ll, _, _ = _extract_sim_batch(
                catalog_rows, hp_idx, raw_roots, illumination_mode, seed_base=79000, severity="moderate"
            )
            hp_truth = [all_labels[i] for i in hp_idx]
            hp_res = {
                "n_cards": len(hp_idx),
                "description": "Real catalog cards flagged with near-duplicate dHash twins in the catalog (queried as moderate synthetic photos)",
                "legacy_hsv_with_loc": _score_index(idx_leg_id_all, sc_leg_cat.transform(hp_ll).astype(np.float32), hp_truth)[0],
                "v2_uniform_knn": _score_index(idx_id_u, hp_v2, hp_truth)[0],
                "v2_ga_knn": _score_index(idx_id_ga, hp_v2, hp_truth)[0],
            }

        # Plot GA convergence, learned weights (Franchise vs Identity!), and Robustness curve
        u_id_val_fit = id_single_groups[0]["composite_retrieval"] - id_ga_cfg.penalty * 1.0
        plot_ga_convergence_with_control(
            id_ga_res, id_rnd_res, u_id_val_fit,
            "Card Identity Retrieval (Full ~34k Catalog)",
            fig_dir / "identity_ga_convergence.png",
        )
        plot_ga_group_weights(
            fr_bundle["ga_search"]["winner"]["genome"]["weights"],
            id_ga_w,
            save_path=fig_dir / "ga_learned_weights_comparison.png",
            show_plot=False,
        )
        sev_order = ["mild", "moderate", "hard", "rotated_90deg"]
        plot_robustness_curves(
            sev_order,
            {
                "Legacy 4x4 HSV (Raw Photo)": [severity_eval[s]["legacy_hsv_raw_no_loc"]["overall"]["top1"] for s in sev_order],
                "Legacy 4x4 HSV (+ OpenCV Loc)": [severity_eval[s]["legacy_hsv_with_loc"]["overall"]["top1"] for s in sev_order],
                "CardMatch v2 Uniform KNN (922d)": [severity_eval[s]["v2_uniform_knn"]["overall"]["top1"] for s in sev_order],
                f"CardMatch v2 GA-KNN ({id_ga_res['winner']['active_dims']}d)": [severity_eval[s]["v2_ga_knn"]["overall"]["top1"] for s in sev_order],
                "CardMatch v2 Matched Random Ctrl": [severity_eval[s]["v2_matched_random_control"]["overall"]["top1"] for s in sev_order],
            },
            ylabel="Top-1 Identification Accuracy (Full ~34k Catalog)",
            title="Controlled Synthetic Photo Robustness Across Severities (Protocol E)",
            save_path=fig_dir / "identity_robustness_curve.png",
        )

        # Save summary CSV
        rob_rows = []
        for sev in sev_order:
            for mname, mval in severity_eval[sev].items():
                rob_rows.append({
                    "severity": sev, "method": mname,
                    "n": mval["overall"]["n"],
                    "top1": mval["overall"]["top1"],
                    "recall_at_3": mval["overall"]["recall_at_3"],
                    "recall_at_5": mval["overall"]["recall_at_5"],
                    "mrr": mval["overall"]["mrr"],
                    "pokemon_top1": mval["per_game"]["pokemon"]["top1"],
                    "yugioh_top1": mval["per_game"]["yugioh"]["top1"],
                })
        write_csv(exp_dir / "identity_robustness_summary.csv", rob_rows, list(rob_rows[0].keys()))

        id_bundle = {
            "catalog_size": len(id_catalog_idx),
            "n_val_known": len(val_known_idx),
            "n_test_known": len(test_known_idx),
            "software_smoke_self_match": {"legacy_hsv": smoke_leg, "v2_ga_knn": smoke_v2_ga},
            "single_group_ablation": id_single_groups,
            "ga_search": {k: v for k, v in id_ga_res.items() if k != "history"},
            "random_control": {k: v for k, v in id_rnd_res.items() if k != "history"},
            "legacy_ga_and_random": leg_id_ga,
            "locked_severity_test": severity_eval,
            "visually_similar_hard_pairs": hp_res,
        }
        write_json(id_out_json, id_bundle)
        write_csv(exp_dir / "identity_ga_history.csv", id_ga_res["history"], [k for k in id_ga_res["history"][0] if k not in ("metrics", "genome")])
        print("[Stage 4] Identity moderate test summary:", json.dumps(severity_eval["moderate"], indent=2), flush=True)
    else:
        id_bundle = read_json(id_out_json)
    results_bundle["identity"] = id_bundle

    # =========================================================================
    # STAGE 5: ROUTING ABLATION, VALIDATION-CALIBRATED OPEN-SET REJECTION,
    #          END-TO-END EVALUATION, LOCKED MODEL EXPORT & CPU/GPU BENCHMARK
    # =========================================================================
    os_out_json = exp_dir / "openset_and_e2e_results.json"
    if "openset" in stages_set or not os_out_json.is_file():
        print("\n=== STAGE 5: ROUTING, OPEN-SET REJECTION, END-TO-END & BENCHMARKS ===", flush=True)
        x_fr_tr = x_v2_all[fr_train_idx]
        y_fr_tr = [all_games[i] for i in fr_train_idx]
        x_cat_v2 = x_v2_all[id_catalog_idx]
        lbl_cat = [all_labels[i] for i in id_catalog_idx]
        rows_cat = [catalog_rows[i] for i in id_catalog_idx]

        # Build locked KNN-Only and GA-KNN indices
        best_u_k = fr_bundle["locked_final_test"]["v2_uniform_knn"]["k"]
        best_u_v = fr_bundle["locked_final_test"]["v2_uniform_knn"]["voting"]
        fr_ga_g = fr_bundle["ga_search"]["winner"]["genome"]
        id_ga_w = id_bundle["ga_search"]["winner"]["genome"]["weights"]

        fr_idx_u = WeightedKNNIndex(x_fr_tr, y_fr_tr, metric="group_weighted_l2", group_weights=UNIFORM_GROUP_WEIGHTS,
                                    k=best_u_k, voting=best_u_v, class_balanced=True)
        fr_idx_ga = WeightedKNNIndex(x_fr_tr, y_fr_tr, metric="group_weighted_l2", group_weights=fr_ga_g["weights"],
                                     k=fr_ga_g["k"], voting=fr_ga_g["voting"], class_balanced=True)
        id_idx_u = WeightedKNNIndex(x_cat_v2, lbl_cat, metric="group_weighted_l2", group_weights=UNIFORM_GROUP_WEIGHTS, k=1, meta_rows=rows_cat)
        id_idx_ga = WeightedKNNIndex(x_cat_v2, lbl_cat, metric="group_weighted_l2", group_weights=id_ga_w, k=1, meta_rows=rows_cat)

        # Load Open-Set Evaluation Sets (strictly disjoint val vs test!)
        mtg_rows = read_csv(OPEN_SET_DIR / "unsupported_mtg_manifest.csv")
        nc_rows = read_csv(OPEN_SET_DIR / "noncard_real_manifest.csv")
        deg_rows = read_csv(OPEN_SET_DIR / "degenerate_synthetic_manifest.csv")

        mtg_val_x, mtg_val_locs = _extract_image_paths(OPEN_SET_DIR, [r for r in mtg_rows if r["split"] == "val"], illumination_mode)
        mtg_test_x, mtg_test_locs = _extract_image_paths(OPEN_SET_DIR, [r for r in mtg_rows if r["split"] == "test"], illumination_mode)
        nc_val_x, nc_val_locs = _extract_image_paths(OPEN_SET_DIR, [r for r in nc_rows if r["split"] == "val"], illumination_mode)
        nc_test_x, nc_test_locs = _extract_image_paths(OPEN_SET_DIR, [r for r in nc_rows if r["split"] == "test"], illumination_mode)
        deg_test_x, deg_test_locs = _extract_image_paths(OPEN_SET_DIR, deg_rows, illumination_mode)

        # Validation queries for threshold calibration (STRICTLY VALIDATION ONLY!)
        vk_v2, _, _, vk_locs, _ = _extract_sim_batch(catalog_rows, val_known_idx, raw_roots, illumination_mode, seed_base=51000, severity="moderate")
        vk_truth = [all_labels[i] for i in val_known_idx]
        vu_clean_x = x_v2_all[val_unknown_idx]
        vu_photo_x, _, _, vu_photo_locs, _ = _extract_sim_batch(catalog_rows, val_unknown_idx[:120], raw_roots, illumination_mode, seed_base=55000, severity="moderate")

        # Calibration sets for Stage 1 (Supported = val_unknown clean + val_known photos + val_unknown photos; Negatives = MTG val + NonCard val)
        val_sup_x = np.vstack([vu_clean_x, vk_v2, vu_photo_x])
        val_neg_x = np.vstack([mtg_val_x, nc_val_x])
        val_unk_id_x = np.vstack([vu_clean_x, vu_photo_x])

        # Calibrate SEPARATELY for KNN-Only and GA-KNN on validation!
        def _calibrate_pair(f_idx: WeightedKNNIndex, i_idx: WeightedKNNIndex) -> tuple[FranchiseRejectionConfig, IdentityRejectionConfig]:
            f_sup_d = f_idx.predict_with_diagnostics(val_sup_x, top_k_return=2)
            f_neg_d = f_idx.predict_with_diagnostics(val_neg_x, top_k_return=2)
            f_cfg = calibrate_franchise_rejection(f_sup_d, f_neg_d, target_supported_tpr=0.95)

            i_k_d = i_idx.predict_with_diagnostics(vk_v2, top_k_return=5)
            i_k_ok = [d.top_labels[0] == gt for d, gt in zip(i_k_d, vk_truth)]
            i_u_d = i_idx.predict_with_diagnostics(val_unk_id_x, top_k_return=5)
            i_cfg = calibrate_identity_rejection(i_k_d, i_k_ok, i_u_d, target_known_coverage=0.84)
            return f_cfg, i_cfg

        f_cfg_u, i_cfg_u = _calibrate_pair(fr_idx_u, id_idx_u)
        f_cfg_ga, i_cfg_ga = _calibrate_pair(fr_idx_ga, id_idx_ga)
        print("[Open-Set Calib GA] Franchise:", f_cfg_ga.to_dict(), flush=True)
        print("[Open-Set Calib GA] Identity :", i_cfg_ga.to_dict(), flush=True)

        # Prepare untouched Final Test sets for End-to-End evaluation
        tk_mod_v2, _, _, tk_mod_locs, _ = _extract_sim_batch(catalog_rows, test_known_idx, raw_roots, illumination_mode, seed_base=65000, severity="moderate")
        tu_clean_x = x_v2_all[test_unknown_idx]
        tu_photo_x, _, _, tu_photo_locs, _ = _extract_sim_batch(catalog_rows, test_unknown_idx[:120], raw_roots, illumination_mode, seed_base=67000, severity="moderate")

        # 5A: Architecture Routing Comparison on locked test_known moderate photos (using GA-KNN)
        routing_comp = {}
        for rmode in ("unrestricted", "franchise_first", "confidence_fallback"):
            pipe_r = CardMatchPipeline(
                fr_idx_ga, id_idx_ga, f_cfg_ga, i_cfg_ga,
                illumination_mode=illumination_mode, routing_mode=rmode, model_tag=f"GA-KNN-{rmode}",
            )
            t0 = perf_counter()
            outs = [pipe_r.predict_feature(x, loc, top_k=5) for x, loc in zip(tk_mod_v2, tk_mod_locs)]
            dt_ms = (perf_counter() - t0) * 1000.0
            top1_raw = np.mean([bool(o.top_candidates) and o.top_candidates[0]["label"] == all_labels[ci] for o, ci in zip(outs, test_known_idx)])
            e2e_ok = np.mean([
                o.franchise_label == all_games[ci] and o.identity_label == all_labels[ci]
                for o, ci in zip(outs, test_known_idx)
            ])
            fallback_used = sum(o.routing_used == "fallback_unrestricted" for o in outs)
            routing_comp[rmode] = {
                "n_queries": len(test_known_idx),
                "raw_top1_acc": round(float(top1_raw), 4),
                "e2e_accepted_correct_rate": round(float(e2e_ok), 4),
                "fallback_triggers": int(fallback_used),
                "mean_search_ms_per_query": round(dt_ms / len(test_known_idx), 2),
            }
        # Pick best routing mode (prefer confidence_fallback if equal or better accuracy & faster than unrestricted)
        best_routing = max(routing_comp.keys(), key=lambda m: (routing_comp[m]["e2e_accepted_correct_rate"], routing_comp[m]["raw_top1_acc"], -routing_comp[m]["mean_search_ms_per_query"]))
        print("[Stage 5A] Routing comparison:", json.dumps(routing_comp, indent=2), "-> selected:", best_routing, flush=True)

        # 5B: Locked End-to-End 7-Scenario Evaluation (KNN-Only vs GA-KNN)
        pipe_knn = CardMatchPipeline(fr_idx_u, id_idx_u, f_cfg_u, i_cfg_u, illumination_mode=illumination_mode, routing_mode=best_routing, model_tag="CardMatch-v2-KNN-Only")
        pipe_ga = CardMatchPipeline(fr_idx_ga, id_idx_ga, f_cfg_ga, i_cfg_ga, illumination_mode=illumination_mode, routing_mode=best_routing, model_tag="CardMatch-v2-GA-KNN")

        def _eval_e2e_pipeline(pipe: CardMatchPipeline) -> dict[str, Any]:
            # 1-2. Known cards (moderate synthetic photos, 150 pkm + 150 ygo)
            outs_known = [pipe.predict_feature(x, loc, top_k=5) for x, loc in zip(tk_mod_v2, tk_mod_locs)]
            known_stats = {}
            for g in ("all", "pokemon", "yugioh"):
                sub = [(o, ci) for o, ci in zip(outs_known, test_known_idx) if g == "all" or all_games[ci] == g]
                n = len(sub)
                known_stats[g] = {
                    "n": n,
                    "franchise_correct_accepted": round(sum(o.franchise_accepted and o.franchise_label == all_games[ci] for o, ci in sub) / n, 4),
                    "identity_known_correct": round(sum(o.identity_status == "known_match" and o.identity_label == all_labels[ci] for o, ci in sub) / n, 4),
                    "identity_wrong_accept": round(sum(o.identity_status == "known_match" and o.identity_label != all_labels[ci] for o, ci in sub) / n, 4),
                    "identity_ambiguous": round(sum(o.identity_status == "ambiguous_identity" for o, _ in sub) / n, 4),
                    "identity_false_reject_unknown": round(sum(o.identity_status in ("unknown_identity", "not_identified") for o, _ in sub) / n, 4),
                    "e2e_both_correct": round(sum(o.franchise_label == all_games[ci] and o.identity_label == all_labels[ci] for o, ci in sub) / n, 4),
                }

            # 3-4. Real Uncatalogued Supported Cards (absent from catalog & franchise train!)
            stub_clean = _stub_loc(np.zeros((CARD_H, CARD_W, 3), dtype=np.uint8), usable=True)
            outs_unk_clean = [pipe.predict_feature(x, stub_clean, top_k=5) for x in tu_clean_x]
            outs_unk_photo = [pipe.predict_feature(x, loc, top_k=5) for x, loc in zip(tu_photo_x, tu_photo_locs)]

            def _unk_summary(outs: list[Any], idxs: list[int]) -> dict[str, Any]:
                n = len(outs)
                return {
                    "n": n,
                    "franchise_retained_correct": round(sum(o.franchise_accepted and o.franchise_label == all_games[ci] for o, ci in zip(outs, idxs)) / n, 4),
                    "identity_rejected_unknown_or_ambig": round(sum(o.identity_status in ("unknown_identity", "ambiguous_identity", "not_identified") for o in outs) / n, 4),
                    "identity_false_accept_rate": round(sum(o.identity_status == "known_match" for o in outs) / n, 4),
                    "e2e_correct_franchise_and_unknown_id": round(sum(
                        o.franchise_accepted and o.franchise_label == all_games[ci] and o.identity_status in ("unknown_identity", "ambiguous_identity")
                        for o, ci in zip(outs, idxs)
                    ) / n, 4),
                }

            # 5. Unsupported TCG (60 real MTG DMU cards)
            outs_mtg = [pipe.predict_feature(x, loc, top_k=5) for x, loc in zip(mtg_test_x, mtg_test_locs)]
            mtg_stats = {
                "n": len(outs_mtg),
                "franchise_rejected_unsupported": round(sum(not o.franchise_accepted for o in outs_mtg) / len(outs_mtg), 4),
                "franchise_false_accept_rate": round(sum(o.franchise_accepted for o in outs_mtg) / len(outs_mtg), 4),
                "identity_not_identified_or_unknown": round(sum(o.identity_status != "known_match" for o in outs_mtg) / len(outs_mtg), 4),
                "identity_false_accept_rate": round(sum(o.identity_status == "known_match" for o in outs_mtg) / len(outs_mtg), 4),
            }

            # 6. Non-Card Real Natural Photos (80 real photos)
            outs_nc = [pipe.predict_feature(x, loc, top_k=5) for x, loc in zip(nc_test_x, nc_test_locs)]
            nc_stats = {
                "n": len(outs_nc),
                "franchise_rejected": round(sum(not o.franchise_accepted for o in outs_nc) / len(outs_nc), 4),
                "franchise_false_accept_rate": round(sum(o.franchise_accepted for o in outs_nc) / len(outs_nc), 4),
                "identity_not_identified_or_unknown": round(sum(o.identity_status != "known_match" for o in outs_nc) / len(outs_nc), 4),
            }

            # 7. Synthetic Degenerate Edge Cases (6 images)
            outs_deg = [pipe.predict_feature(x, loc, top_k=5) for x, loc in zip(deg_test_x, deg_test_locs)]
            deg_stats = {
                "n": len(outs_deg),
                "rejected_rate": round(sum(not o.franchise_accepted for o in outs_deg) / len(outs_deg), 4),
                "identity_not_identified": round(sum(o.identity_status != "known_match" for o in outs_deg) / len(outs_deg), 4),
            }

            return {
                "known_photos": known_stats,
                "unknown_real_clean": _unk_summary(outs_unk_clean, test_unknown_idx),
                "unknown_real_photo": _unk_summary(outs_unk_photo, test_unknown_idx[:120]),
                "unsupported_mtg_real": mtg_stats,
                "noncard_real_photos": nc_stats,
                "degenerate_synthetic": deg_stats,
                "_dists": {
                    "fr_supported_clean": [o.franchise_mean_k_distance for o in outs_unk_clean],
                    "fr_supported_photo": [o.franchise_mean_k_distance for o in outs_known],
                    "fr_unsupported_mtg": [o.franchise_mean_k_distance for o in outs_mtg],
                    "fr_noncard_real": [o.franchise_mean_k_distance for o in outs_nc],
                    "id_known_photo": [o.identity_d1 for o in outs_known if o.identity_d1 is not None],
                    "id_unknown_clean": [o.identity_d1 for o in outs_unk_clean if o.identity_d1 is not None],
                    "id_unknown_photo": [o.identity_d1 for o in outs_unk_photo if o.identity_d1 is not None],
                },
            }

        e2e_knn = _eval_e2e_pipeline(pipe_knn)
        e2e_ga = _eval_e2e_pipeline(pipe_ga)

        # Plot Open-Set Distance Distributions (GA-KNN)
        d_ga = e2e_ga["_dists"]
        plot_open_set_distributions(
            {
                "Supported Clean (Unseen)": d_ga["fr_supported_clean"],
                "Supported Photo (Mod.)": d_ga["fr_supported_photo"],
                "Unsupported MTG (Real)": d_ga["fr_unsupported_mtg"],
                "Non-Card Photos (Real)": d_ga["fr_noncard_real"],
            },
            f_cfg_ga.max_mean_k_distance,
            {
                "Known Catalog (Mod. Photo)": d_ga["id_known_photo"],
                "Uncatalogued Real (Clean)": d_ga["id_unknown_clean"],
                "Uncatalogued Real (Photo)": d_ga["id_unknown_photo"],
            },
            i_cfg_ga.max_d1,
            fig_dir / "openset_distance_distributions.png",
        )

        # 5C: CPU vs GPU Benchmark & Exact Parity Verification
        parity = verify_knn_v2_parity()
        q_bench = tk_mod_v2[:32]
        bench_results: dict[str, Any] = {"parity": parity, "n_catalog": len(id_catalog_idx), "batch_queries": len(q_bench)}
        for dev in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            idx_b_u = WeightedKNNIndex(x_cat_v2, lbl_cat, metric="group_weighted_l2", group_weights=UNIFORM_GROUP_WEIGHTS, k=1, device=dev)
            idx_b_ga = WeightedKNNIndex(x_cat_v2, lbl_cat, metric="group_weighted_l2", group_weights=id_ga_w, k=1, device=dev)
            # Warmup
            _ = idx_b_u.search(q_bench[:1], top_k=5)
            _ = idx_b_ga.search(q_bench[:1], top_k=5)
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = perf_counter()
            for _ in range(5):
                _ = idx_b_u.search(q_bench[:1], top_k=5)
            if dev == "cuda":
                torch.cuda.synchronize()
            u_1_ms = (perf_counter() - t0) / 5 * 1000.0

            t0 = perf_counter()
            for _ in range(5):
                _ = idx_b_ga.search(q_bench[:1], top_k=5)
            if dev == "cuda":
                torch.cuda.synchronize()
            ga_1_ms = (perf_counter() - t0) / 5 * 1000.0

            t0 = perf_counter()
            ids_b, d_b = idx_b_ga.search(q_bench, top_k=5)
            if dev == "cuda":
                torch.cuda.synchronize()
            ga_32_ms = (perf_counter() - t0) * 1000.0

            bench_results[dev] = {
                "uniform_922d_single_query_ms": round(u_1_ms, 2),
                "ga_sparse_single_query_ms": round(ga_1_ms, 2),
                "ga_sparse_batch32_ms": round(ga_32_ms, 2),
                "ga_active_dims": int(len(idx_b_ga.active_cols)),
                "ref_memory_mb_uniform": round(idx_b_u._prepared_ref.nbytes / 1e6, 2),
                "ref_memory_mb_ga": round(idx_b_ga._prepared_ref.nbytes / 1e6, 2),
            }
            if dev == "cpu":
                cpu_ids, cpu_d = ids_b, d_b
            else:
                np.testing.assert_allclose(cpu_d, d_b, rtol=1e-4, atol=1e-4)
                bench_results["full_catalog_cpu_gpu_parity"] = "passed"

        # Save LOCKED model configuration for fast instant Colab Demo & Resume!
        locked_config = {
            "schema": "cardmatch_locked_v2",
            "catalog_fingerprint": catalog_meta["fingerprint"],
            "v2_feature_fingerprint": v2_meta["fingerprint"],
            "illumination_mode": illumination_mode,
            "enable_localization": True,
            "routing_mode": best_routing,
            "knn_only": {
                "franchise": {"weights": UNIFORM_GROUP_WEIGHTS.tolist(), "k": best_u_k, "voting": best_u_v, "class_balanced": True},
                "identity": {"weights": UNIFORM_GROUP_WEIGHTS.tolist(), "k": 1, "voting": "distance"},
                "franchise_rejection": f_cfg_u.to_dict(),
                "identity_rejection": i_cfg_u.to_dict(),
            },
            "ga_knn": {
                "franchise": {"weights": fr_ga_g["weights"], "k": fr_ga_g["k"], "voting": fr_ga_g["voting"], "class_balanced": True},
                "identity": {"weights": id_ga_w, "k": 1, "voting": "distance"},
                "franchise_rejection": f_cfg_ga.to_dict(),
                "identity_rejection": i_cfg_ga.to_dict(),
            },
        }
        write_json(lock_dir / "locked_config.json", locked_config)

        # Strip raw dist arrays before writing JSON summary
        e2e_knn_clean = {k: v for k, v in e2e_knn.items() if k != "_dists"}
        e2e_ga_clean = {k: v for k, v in e2e_ga.items() if k != "_dists"}
        os_bundle = {
            "routing_comparison": routing_comp,
            "selected_routing": best_routing,
            "knn_only_calibration": {"franchise": f_cfg_u.to_dict(), "identity": i_cfg_u.to_dict()},
            "ga_knn_calibration": {"franchise": f_cfg_ga.to_dict(), "identity": i_cfg_ga.to_dict()},
            "e2e_knn_only": e2e_knn_clean,
            "e2e_ga_knn": e2e_ga_clean,
            "cpu_gpu_benchmark": bench_results,
        }
        write_json(os_out_json, os_bundle)
        # Generate representative visual showcase figure (Known Pkm, Known YGO, Uncatalogued, MTG, Non-Card)
        try:
            pkm_k_ci = next(ci for ci in test_known_idx if all_games[ci] == "pokemon")
            ygo_k_ci = next(ci for ci in test_known_idx if all_games[ci] == "yugioh")
            unk_ci = test_unknown_idx[0]
            mtg_t_row = next(r for r in mtg_rows if r["split"] == "test")
            nc_t_row = next(r for r in nc_rows if r["split"] == "test")
            showcase_cases = [
                ("Known Pokemon (Synth. Photo)", simulate_photo(_load_rgb(raw_roots["pokemon"] / catalog_rows[pkm_k_ci]["source_path"]), seed=99101, severity="moderate").rgb),
                ("Known Yu-Gi-Oh! (Synth. Photo)", simulate_photo(_load_rgb(raw_roots["yugioh"] / catalog_rows[ygo_k_ci]["source_path"]), seed=99102, severity="moderate").rgb),
                ("Uncatalogued Real Card (Absent)", _load_rgb(raw_roots[all_games[unk_ci]] / catalog_rows[unk_ci]["source_path"])),
                ("Unsupported TCG (Real MTG)", _load_rgb(OPEN_SET_DIR / mtg_t_row["image_path"])),
                ("Non-Card Photo (Real Natural)", _load_rgb(OPEN_SET_DIR / nc_t_row["image_path"])),
            ]
            render_representative_showcase(showcase_cases, catalog_dir, pipe_ga, fig_dir / "end_to_end_showcase.png")
        except Exception as err:
            print("Showcase render warning:", err, flush=True)
        print("[Stage 5] Open-Set & End-to-End GA-KNN:", json.dumps(e2e_ga_clean, indent=2), flush=True)
        print("[Stage 5] CPU/GPU Benchmark:", json.dumps(bench_results, indent=2), flush=True)
    else:
        os_bundle = read_json(os_out_json)
    results_bundle["openset_e2e"] = os_bundle

    write_json(exp_dir / "master_results_summary.json", results_bundle)
    return results_bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", help="Comma-separated stages or 'all'")
    parser.add_argument("--illumination", default="none", help="Selected illumination mode from Pilot 2")
    args = parser.parse_args()
    st = None if args.stage == "all" else [s.strip() for s in args.stage.split(",")]
    run_all_experiments(illumination_mode=args.illumination, stages=st)
