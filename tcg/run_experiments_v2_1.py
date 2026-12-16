"""CardMatch v2.1 Versioned Experimental Validation, GA Reassessment & Locked Evaluation Suite.

Preserves ALL CardMatch v2 artifacts (`artifacts/locked_models/locked_config.json`,
`artifacts/experiments_v2/*`, `backups/cardmatch_v2/*`) 100% untouched, writing every v2.1
checkpoint, experiment JSON, locked config, and diagnostic figure strictly under
`HOME_DIR/artifacts/v2_1/`.

Stages:
1. section10_ga_reassessment:
   - Reassess Franchise GA (Uniform vs v2 GA k=5 vs v2.1 Open-Set-Aware GA + Matched Random Control)
     strictly on unseen-identity validation splits (clean + moderate + hard + val MTG + val NonCard).
   - Reassess Identity GA (Uniform vs v2 GA vs v2.1 Multi-Condition [moderate+hard] GA + Matched Random Control)
     strictly on `val_known` moderate + hard splits.
2. section11_rerank_ablation:
   - Identity error decomposition + bounded validation ablation of optional OpenCV SIFT+RANSAC Top-5
     reranking (keeping KNN as primary retriever; honest reporting of accuracy vs latency trade-off).
3. section12_lock_and_final_test:
   - Calibrate Stage-1 (`FranchiseRejectionConfigV21`) and Stage-2 (`IdentityRejectionConfig`) strictly
     on validation for BOTH v2.1 KNN-Only and v2.1 GA-KNN.
   - Persist `artifacts/v2_1/locked_config_v2_1.json`.
   - Execute single-pass locked evaluation on ALL untouched final test partitions (Protocol A, Protocol B/E,
     7-Scenario End-to-End Open-Set) comparing CardMatch v2 vs CardMatch v2.1.
   - Separately run development regression check on the 5 genuine diagnostic photos (explicitly labeled
     as development regression, NOT unbiased independent test evidence).
"""
from __future__ import annotations

import json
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
from sklearn.metrics import f1_score, roc_auc_score

from .catalog import thumbnail
from .common import GAMES, SPLIT_SEED, read_csv, read_json, write_json
from .features_v2 import CARD_H, CARD_W, GROUP_NAMES, GROUP_SPECS, extract_v2
from .ga_v2 import GAConfig, active_feature_stats, run_ga_search, run_matched_random_search
from .knn_v2 import PrecomputedGroupDistances, UNIFORM_GROUP_WEIGHTS, WeightedKNNIndex
from .model_loader import load_locked_pipelines
from .pipeline_v2_1 import CardMatchPipelineV21
from .preprocess import LocalizationResult, QualityReport, to_rgb_array
from .preprocess_v2_1 import localize_card_v2_1, quad_iou
from .rejection import IdentityRejectionConfig, calibrate_identity_rejection
from .rejection_v2_1 import (
    FranchiseRejectionConfigV21,
    calibrate_franchise_rejection_v2_1,
    query_franchise_diagnostics_v2_1,
)
from .reporting_v2 import compute_franchise_metrics, compute_retrieval_metrics
from .synthetic import simulate_photo

HOME_DIR = Path("/content/drive/MyDrive/TCG_KNN_GA")
STORE_DIR = HOME_DIR / "artifacts"
V21_DIR = STORE_DIR / "v2_1"
EXP_DIR = V21_DIR / "experiments"
FIG_DIR = V21_DIR / "figures"
EVAL_RAW = Path("/content/tcg-work/eval_raw")
OPEN_SET_LOCAL = Path("/content/tcg-work/open_set_eval")
PHOTOS_DIR = HOME_DIR / "queries" / "photos"

DIAG5_CASES = [
    ("Case1_Chimecho_JP", "WhatsApp Image 2026-12-14 at 10.35.21 PM (2).jpeg", [[25, 110], [1085, 8], [1085, 1585], [8, 1555]], False, {"pokemon::twilight-masquerade/179"}),
    ("Case2_Togekiss_JP", "WhatsApp Image 2026-12-14 at 10.35.21 PM (1).jpeg", [[18, 4], [1105, 22], [1082, 1582], [10, 1552]], False, {"pokemon::ascended-heroes/235"}),
    ("Case3_Magikarp_EN", "WhatsApp Image 2026-12-14 at 10.35.21 PM.jpeg", [[2, 2], [1095, 14], [1112, 1588], [2, 1592]], True, {"pokemon::base-set/35", "pokemon::base-set-2/50", "pokemon::legendary-collection/52", "pokemon::evolutions/XY12/033/magikarp"}),
    ("Case4_Psyduck_JP", "WhatsApp Image 2026-12-14 at 10.35.20 PM (1).jpeg", [[168, 130], [1198, 76], [1198, 1532], [195, 1405]], False, {"pokemon::ascended-heroes/226"}),
    ("Case5_Pikachu_JP_McD", "WhatsApp Image 2026-12-14 at 10.35.20 PM.jpeg", [[20, 15], [1190, 22], [1195, 1592], [75, 1588]], False, set()),
]


def _stub_loc(usable: bool = True) -> LocalizationResult:
    q = QualityReport(
        width=CARD_W, height=CARD_H, aspect_ratio=CARD_W / CARD_H,
        blur_score=100.0, brightness_mean=128.0, brightness_std=50.0,
        glare_ratio=0.0, dark_ratio=0.0, usable=usable, warnings=[],
    )
    return LocalizationResult(
        normalized_rgb=np.zeros((CARD_H, CARD_W, 3), dtype=np.uint8),
        status="already_cropped", corners=None, confidence=1.0,
        rotated_from_landscape=False, area_fraction=1.0, quality=q,
    )


def _extract_sim_v21(
    cat_rows: list[dict[str, Any]],
    indices: list[int],
    seed_base: int,
    severity: str,
    extra_rotate_deg: float = 0.0,
) -> tuple[np.ndarray, list[LocalizationResult], list[np.ndarray]]:
    feats, locs, crops = [], [], []
    for qi, ci in enumerate(indices):
        r = cat_rows[ci]
        rgb = to_rgb_array(Image.open(EVAL_RAW / r["game"] / r["source_path"]))
        sim = simulate_photo(
            rgb, seed=seed_base + qi * 13, severity=severity,
            include_background=True, extra_rotate_deg=extra_rotate_deg,
        )
        loc = localize_card_v2_1(sim.rgb, enable_localization=True)
        feats.append(extract_v2(loc.normalized_rgb))
        locs.append(loc)
        crops.append(loc.normalized_rgb)
    return np.stack(feats, axis=0), locs, crops


def _extract_open_set_v21(rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[LocalizationResult]]:
    base = OPEN_SET_LOCAL if OPEN_SET_LOCAL.is_dir() else (HOME_DIR / "queries" / "open_set_eval")
    feats, locs = [], []
    for r in rows:
        rgb = to_rgb_array(Image.open(base / r["image_path"]))
        loc = localize_card_v2_1(rgb, enable_localization=True)
        feats.append(extract_v2(loc.normalized_rgb))
        locs.append(loc)
    return np.stack(feats, axis=0), locs


def _sift_inlier_score(query_rgb: np.ndarray, ref_rgb: np.ndarray, sift: cv2.SIFT) -> tuple[int, int]:
    """Count Lowe-ratio good SIFT matches and RANSAC homography inliers between 160x224 normalized cards."""
    q_gray = cv2.cvtColor(query_rgb, cv2.COLOR_RGB2GRAY)
    r_gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    kp1, des1 = sift.detectAndCompute(q_gray, None)
    kp2, des2 = sift.detectAndCompute(r_gray, None)
    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        return 0, 0
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)
    good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.78 * n.distance]
    if len(good) < 4:
        return len(good), 0
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    inliers = int(mask.sum()) if mask is not None else 0
    return len(good), inliers


def run_v2_1_suite() -> dict[str, Any]:
    """Run Sections 10, 11, and 12 (GA reassessment, SIFT ablation, locked v2.1 test eval)."""
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    loaded_v2 = load_locked_pipelines(STORE_DIR)
    v2_cfg = loaded_v2["config"]
    cat_dir = loaded_v2["catalog_dir"]
    cat_meta = loaded_v2["catalog_meta"]
    v2_meta = loaded_v2["v2_meta"]
    cat_rows = loaded_v2["catalog_rows"]
    x_v2 = loaded_v2["x_v2"]
    manifest = loaded_v2["manifest"]
    v2_knn = loaded_v2["knn_pipeline"]
    v2_ga = loaded_v2["ga_pipeline"]

    all_games = [r["game"] for r in cat_rows]
    all_labels = [r["label"] for r in cat_rows]

    fr_train_idx = [int(m["catalog_idx"]) for m in manifest if m["franchise_split"] == "train"]
    fr_val_idx = [int(m["catalog_idx"]) for m in manifest if m["franchise_split"] == "val"]
    fr_test_idx = [int(m["catalog_idx"]) for m in manifest if m["franchise_split"] == "test"]
    id_catalog_idx = [int(m["catalog_idx"]) for m in manifest if m["in_identity_catalog"] == "1"]

    val_known_idx = [int(m["catalog_idx"]) for m in manifest if m["identity_eval_role"] == "val_known"]
    test_known_idx = [int(m["catalog_idx"]) for m in manifest if m["identity_eval_role"] == "test_known"]
    val_unknown_idx = [int(m["catalog_idx"]) for m in manifest if m["identity_eval_role"] == "val_unknown_excluded"]
    test_unknown_idx = [int(m["catalog_idx"]) for m in manifest if m["identity_eval_role"] == "test_unknown_excluded"]

    x_fr_tr = x_v2[fr_train_idx]
    y_fr_tr = np.asarray([all_games[i] for i in fr_train_idx], dtype=object)
    x_cat = x_v2[id_catalog_idx]
    y_cat = np.asarray([all_labels[i] for i in id_catalog_idx], dtype=object)
    rows_cat = [cat_rows[i] for i in id_catalog_idx]
    pkm_fr_ref = np.flatnonzero(y_fr_tr == "pokemon")
    ygo_fr_ref = np.flatnonzero(y_fr_tr == "yugioh")

    # =========================================================================
    # LOAD / BUILD VALIDATION FEATURE CACHES (v2.1 LOCALIZATION)
    # =========================================================================
    print("\n=== LOADING / BUILDING VALIDATION FEATURE CACHES (v2.1 LOC) ===", flush=True)
    os_cache = Path("/content/tcg-work/val_openset_v21_cache.npz")
    vu_pkm = [i for i in val_unknown_idx if all_games[i] == "pokemon"]
    vu_ygo = [i for i in val_unknown_idx if all_games[i] == "yugioh"]
    vu_all = vu_pkm + vu_ygo
    vu_hard_idx = vu_pkm[:60] + vu_ygo[:60]

    if os_cache.is_file():
        d_os = np.load(os_cache)
        vu_clean_x = d_os["vu_clean_x"]
        vu_mod_x = d_os["vu_mod_x"]
        vu_hard_x = d_os["vu_hard_x"]
        mtg_val_x = d_os["mtg_val_x"]
        nc_val_x = d_os["nc_val_x"]
    else:
        vu_clean_x = x_v2[vu_all]
        vu_mod_x, _, _ = _extract_sim_v21(cat_rows, vu_all, seed_base=55000, severity="moderate")
        vu_hard_x, _, _ = _extract_sim_v21(cat_rows, vu_hard_idx, seed_base=58000, severity="hard")
        base_os = OPEN_SET_LOCAL if OPEN_SET_LOCAL.is_dir() else (HOME_DIR / "queries" / "open_set_eval")
        mtg_val_x, _ = _extract_open_set_v21([r for r in read_csv(base_os / "unsupported_mtg_manifest.csv") if r["split"] == "val"])
        nc_val_x, _ = _extract_open_set_v21([r for r in read_csv(base_os / "noncard_real_manifest.csv") if r["split"] == "val"])
        np.savez_compressed(os_cache, vu_clean_x=vu_clean_x, vu_mod_x=vu_mod_x, vu_hard_x=vu_hard_x, mtg_val_x=mtg_val_x, nc_val_x=nc_val_x)

    val_sup_x = np.vstack([vu_clean_x, vu_mod_x, vu_hard_x])
    val_sup_g = [all_games[i] for i in vu_all] + [all_games[i] for i in vu_all] + [all_games[i] for i in vu_hard_idx]
    val_neg_x = np.vstack([mtg_val_x, nc_val_x])
    val_neg_t = ["mtg"] * len(mtg_val_x) + ["noncard"] * len(nc_val_x)

    # Validation known (moderate 300 + hard 150) for Identity GA reassessment & Stage-2 calibration
    vk_pkm = [i for i in val_known_idx if all_games[i] == "pokemon"]
    vk_ygo = [i for i in val_known_idx if all_games[i] == "yugioh"]
    vk_hard_idx = vk_pkm[:75] + vk_ygo[:75]
    vk_cache = Path("/content/tcg-work/val_known_v21_cache.npz")
    if vk_cache.is_file():
        d_vk = np.load(vk_cache)
        vk_mod_x = d_vk["vk_mod_x"]
        vk_hard_x = d_vk["vk_hard_x"]
        vk_mod_crops = d_vk["vk_mod_crops"]
    else:
        print("  Extracting val_known moderate (300) + hard (150) with v2.1 loc...", flush=True)
        vk_mod_x, _, vk_mod_crops_l = _extract_sim_v21(cat_rows, val_known_idx, seed_base=51000, severity="moderate")
        vk_hard_x, _, _ = _extract_sim_v21(cat_rows, vk_hard_idx, seed_base=53000, severity="hard")
        vk_mod_crops = np.stack(vk_mod_crops_l, axis=0)
        np.savez_compressed(vk_cache, vk_mod_x=vk_mod_x, vk_hard_x=vk_hard_x, vk_mod_crops=vk_mod_crops)

    vk_mod_truth = [all_labels[i] for i in val_known_idx]
    vk_hard_truth = [all_labels[i] for i in vk_hard_idx]

    # =========================================================================
    # STAGE 10A: FRANCHISE GA REASSESSMENT (OPEN-SET + MULTI-NEIGHBOR k>=3)
    # =========================================================================
    print("\n=== STAGE 10A: FRANCHISE GA REASSESSMENT (OPEN-SET + k>=3) ===", flush=True)
    fr_v21_json = EXP_DIR / "section10a_franchise_ga_reassessment.json"
    if not fr_v21_json.is_file():
        val_fr_all_x = np.vstack([val_sup_x, val_neg_x])
        n_sup = len(val_sup_x)
        sup_is_pkm = np.array([g == "pokemon" for g in val_sup_g], dtype=bool)
        sup_y_int = np.array([0 if g == "pokemon" else 1 for g in val_sup_g], dtype=np.int64)
        os_y_bin = np.concatenate([np.ones(n_sup, dtype=np.int64), np.zeros(len(val_neg_x), dtype=np.int64)])

        t0 = perf_counter()
        # Precompute exact per-group squared distances on GPU for blazing-fast exact evaluation
        val_fr_labels_dummy = val_sup_g + ["negative"] * len(val_neg_x)
        pg_fr = PrecomputedGroupDistances(
            x_fr_tr, y_fr_tr, val_fr_all_x, val_fr_labels_dummy,
            device="cuda" if torch.cuda.is_available() else "cpu",
            memory_budget_mb=3072, class_balanced=True,
        )
        assert pg_fr.precomputed and pg_fr.group_d2 is not None
        ref_is_pkm = torch.from_numpy(y_fr_tr == "pokemon").to(pg_fr.device)
        pkm_t = torch.from_numpy(pkm_fr_ref).to(pg_fr.device)
        ygo_t = torch.from_numpy(ygo_fr_ref).to(pg_fr.device)
        w_pkm = len(y_fr_tr) / (2.0 * len(pkm_fr_ref))
        w_ygo = len(y_fr_tr) / (2.0 * len(ygo_fr_ref))
        print(f"  Precomputed Franchise 12-group dists ({val_fr_all_x.shape[0]}x{x_fr_tr.shape[0]}) in {perf_counter()-t0:.1f}s", flush=True)

        @torch.inference_mode()
        def eval_franchise_genome(weights: np.ndarray, k: int, voting: str) -> dict[str, float]:
            w = np.asarray(weights, dtype=np.float64)
            w = w / float(w.sum())
            wt = torch.from_numpy(w.astype(np.float32)).to(pg_fr.device).view(-1, 1, 1)
            d_mat = torch.sqrt(torch.clamp(torch.sum(pg_fr.group_d2 * wt, dim=0), min=0.0))

            vals_all, idx_all = torch.topk(d_mat, k=int(k), dim=1, largest=False, sorted=True)
            is_pkm_k = ref_is_pkm[idx_all]
            vw = (1.0 / (vals_all + 1e-6)) if voting == "distance" else torch.ones_like(vals_all)
            s_pkm = (vw * is_pkm_k.float() * w_pkm).sum(dim=1)
            s_ygo = (vw * (~is_pkm_k).float() * w_ygo).sum(dim=1)
            pred_is_pkm = (s_pkm >= s_ygo).cpu().numpy()

            d_pkm_k = torch.topk(d_mat[:, pkm_t], k=int(k), dim=1, largest=False).values.mean(dim=1).cpu().numpy()
            d_ygo_k = torch.topk(d_mat[:, ygo_t], k=int(k), dim=1, largest=False).values.mean(dim=1).cpu().numpy()

            pred_sup_int = np.where(pred_is_pkm[:n_sup], 0, 1)
            macro_f1 = float(f1_score(sup_y_int, pred_sup_int, average="macro"))

            q90_pkm = float(np.quantile(d_pkm_k[:n_sup][sup_is_pkm], 0.90)) + 1e-6
            q90_ygo = float(np.quantile(d_ygo_k[:n_sup][~sup_is_pkm], 0.90)) + 1e-6
            norm_d_win = np.where(pred_is_pkm, d_pkm_k / q90_pkm, d_ygo_k / q90_ygo)
            comp_ratio = np.where(pred_is_pkm, d_pkm_k / (d_ygo_k + 1e-6), d_ygo_k / (d_pkm_k + 1e-6))
            os_score = -(0.65 * norm_d_win + 0.35 * comp_ratio)
            os_auc = float(roc_auc_score(os_y_bin, os_score))
            pkm_margin = float(np.mean(1.0 - (d_pkm_k[:n_sup][sup_is_pkm] / (d_ygo_k[:n_sup][sup_is_pkm] + 1e-6))))
            primary = 0.45 * macro_f1 + 0.55 * os_auc
            return {
                "val_unseen_macro_f1": round(macro_f1, 4),
                "val_openset_auroc": round(os_auc, 4),
                "val_pkm_competing_margin": round(pkm_margin, 4),
                "primary": round(primary, 5),
            }

        def _fit_of(w_arr, k_v, v_v):
            m = eval_franchise_genome(np.asarray(w_arr, dtype=np.float64), int(k_v), str(v_v))
            _, _, af = active_feature_stats(tuple(float(x) for x in w_arr))
            return m["primary"] - 0.01 * af, m

        u_k5_fit, u_k5_m = _fit_of(UNIFORM_GROUP_WEIGHTS, 5, "distance")
        v2ga_k1_fit, v2ga_k1_m = _fit_of(v2_cfg["ga_knn"]["franchise"]["weights"], 1, "distance")
        v2ga_k5_fit, v2ga_k5_m = _fit_of(v2_cfg["ga_knn"]["franchise"]["weights"], 5, "distance")
        print(f"  Uniform k=5   : fit={u_k5_fit:.4f} | {u_k5_m}", flush=True)
        print(f"  v2 GA   k=1   : fit={v2ga_k1_fit:.4f} | {v2ga_k1_m}", flush=True)
        print(f"  v2 GA   k=5   : fit={v2ga_k5_fit:.4f} | {v2ga_k5_m}", flush=True)

        fr_ga_cfg = GAConfig(
            mode="group_weights", population=24, generations=25,
            fixed_k=5, fixed_voting="distance", penalty=0.01, seeds=(11, 22, 33),
        )
        fr_ga_res = run_ga_search(
            eval_franchise_genome, "primary", fr_ga_cfg,
            checkpoint_path=EXP_DIR / "franchise_v2_1_ga_checkpoint.json",
            fingerprint="v2_1_fr_openset_k5",
        )
        fr_rnd_res = run_matched_random_search(
            eval_franchise_genome, "primary", fr_ga_cfg,
            budget_per_seed=max(1, fr_ga_res["unique_evaluations"] // len(fr_ga_cfg.seeds)),
        )
        w_fr_v21 = fr_ga_res["winner"]["genome"]["weights"]
        print(f"  v2.1 GA k=5   : fit={fr_ga_res['winner']['fitness']:.4f} ({fr_ga_res['winner']['active_dims']}d) | {fr_ga_res['winner']['metrics']}", flush=True)
        print(f"  v2.1 Rnd Ctrl : fit={fr_rnd_res['winner']['fitness']:.4f} ({fr_rnd_res['winner']['active_dims']}d) | {fr_rnd_res['winner']['metrics']}", flush=True)
        print("  v2.1 Franchise GA Weights:", {n: round(float(v), 3) for n, v in zip(GROUP_NAMES, w_fr_v21) if v > 0}, flush=True)

        del pg_fr
        torch.cuda.empty_cache()

        fr_reassess = {
            "uniform_k5": {"fitness": round(u_k5_fit, 5), "metrics": u_k5_m},
            "v2_ga_k1": {"fitness": round(v2ga_k1_fit, 5), "metrics": v2ga_k1_m, "weights": v2_cfg["ga_knn"]["franchise"]["weights"]},
            "v2_ga_k5": {"fitness": round(v2ga_k5_fit, 5), "metrics": v2ga_k5_m, "weights": v2_cfg["ga_knn"]["franchise"]["weights"]},
            "v2_1_ga_k5": {k: v for k, v in fr_ga_res.items() if k != "history"},
            "v2_1_random_control": {k: v for k, v in fr_rnd_res.items() if k != "history"},
            "selected_by_validation": "v2_1_ga_k5" if fr_ga_res["winner"]["fitness"] > v2ga_k5_fit else "v2_ga_k5",
        }
        write_json(fr_v21_json, fr_reassess)
    else:
        fr_reassess = read_json(fr_v21_json)

    # =========================================================================
    # STAGE 10B: IDENTITY GA REASSESSMENT (MULTI-CONDITION MODERATE + HARD!)
    # =========================================================================
    print("\n=== STAGE 10B: IDENTITY GA REASSESSMENT (MODERATE + HARD VALIDATION) ===", flush=True)
    id_v21_json = EXP_DIR / "section10b_identity_ga_reassessment.json"
    if not id_v21_json.is_file():
        vk_all_x = np.vstack([vk_mod_x, vk_hard_x])
        n_mod = len(vk_mod_x)
        lbl_to_cat_pos = {lbl: idx for idx, lbl in enumerate(y_cat.tolist())}
        true_mod_pos = np.array([lbl_to_cat_pos[lbl] for lbl in vk_mod_truth], dtype=np.int64)
        true_hard_pos = np.array([lbl_to_cat_pos[lbl] for lbl in vk_hard_truth], dtype=np.int64)

        t0 = perf_counter()
        pg_id = PrecomputedGroupDistances(
            x_cat, y_cat, vk_all_x, vk_mod_truth + vk_hard_truth,
            device="cuda" if torch.cuda.is_available() else "cpu",
            memory_budget_mb=3072,
        )
        assert pg_id.precomputed and pg_id.group_d2 is not None
        t_mod_gpu = torch.from_numpy(true_mod_pos).to(pg_id.device)
        t_hard_gpu = torch.from_numpy(true_hard_pos).to(pg_id.device)
        print(f"  Precomputed Identity 12-group dists ({vk_all_x.shape[0]}x{x_cat.shape[0]}) in {perf_counter()-t0:.1f}s", flush=True)

        @torch.inference_mode()
        def _retrieval_stats(d_sub: torch.Tensor, truth_pos: torch.Tensor) -> tuple[float, float, float]:
            top5_idx = torch.topk(d_sub, k=5, dim=1, largest=False, sorted=True).indices
            eq = (top5_idx == truth_pos[:, None])
            top1 = float(eq[:, 0].float().mean().item())
            r5 = float(eq.any(dim=1).float().mean().item())
            ranks = torch.arange(1, 6, device=d_sub.device, dtype=torch.float32)[None, :]
            rr = (eq.float() / ranks).sum(dim=1)
            mrr = float(rr.mean().item())
            return top1, r5, mrr

        @torch.inference_mode()
        def eval_identity_genome(weights: np.ndarray, k: int, voting: str) -> dict[str, float]:
            w = np.asarray(weights, dtype=np.float64)
            w = w / float(w.sum())
            wt = torch.from_numpy(w.astype(np.float32)).to(pg_id.device).view(-1, 1, 1)
            d_mat = torch.sum(pg_id.group_d2 * wt, dim=0)
            t1_m, r5_m, mrr_m = _retrieval_stats(d_mat[:n_mod], t_mod_gpu)
            t1_h, r5_h, mrr_h = _retrieval_stats(d_mat[n_mod:], t_hard_gpu)
            comp_m = 0.6 * t1_m + 0.4 * mrr_m
            comp_h = 0.6 * t1_h + 0.4 * mrr_h
            primary = 0.55 * comp_m + 0.45 * comp_h
            return {
                "val_mod_top1": round(t1_m, 4), "val_mod_r5": round(r5_m, 4), "val_mod_mrr": round(mrr_m, 4),
                "val_hard_top1": round(t1_h, 4), "val_hard_r5": round(r5_h, 4), "val_hard_mrr": round(mrr_h, 4),
                "primary": round(primary, 5),
            }

        def _id_fit(w_arr):
            m = eval_identity_genome(np.asarray(w_arr, dtype=np.float64), 1, "distance")
            _, _, af = active_feature_stats(tuple(float(x) for x in w_arr))
            return m["primary"] - 0.01 * af, m

        u_id_fit, u_id_m = _id_fit(UNIFORM_GROUP_WEIGHTS)
        v2_id_fit, v2_id_m = _id_fit(v2_cfg["ga_knn"]["identity"]["weights"])
        print(f"  Uniform 922d  : fit={u_id_fit:.4f} | {u_id_m}", flush=True)
        print(f"  v2 ID GA 435d : fit={v2_id_fit:.4f} | {v2_id_m}", flush=True)

        id_ga_cfg = GAConfig(
            mode="group_weights", population=24, generations=30,
            fixed_k=1, fixed_voting="distance", penalty=0.01, seeds=(11, 22, 33),
        )
        id_ga_res = run_ga_search(
            eval_identity_genome, "primary", id_ga_cfg,
            checkpoint_path=EXP_DIR / "identity_v2_1_ga_checkpoint.json",
            fingerprint="v2_1_id_mod_hard",
        )
        id_rnd_res = run_matched_random_search(
            eval_identity_genome, "primary", id_ga_cfg,
            budget_per_seed=max(1, id_ga_res["unique_evaluations"] // len(id_ga_cfg.seeds)),
        )
        w_id_v21 = id_ga_res["winner"]["genome"]["weights"]
        print(f"  v2.1 ID GA    : fit={id_ga_res['winner']['fitness']:.4f} ({id_ga_res['winner']['active_dims']}d) | {id_ga_res['winner']['metrics']}", flush=True)
        print(f"  v2.1 Rnd Ctrl : fit={id_rnd_res['winner']['fitness']:.4f} ({id_rnd_res['winner']['active_dims']}d) | {id_rnd_res['winner']['metrics']}", flush=True)
        print("  v2.1 Identity GA Weights:", {n: round(float(v), 3) for n, v in zip(GROUP_NAMES, w_id_v21) if v > 0}, flush=True)

        del pg_id
        torch.cuda.empty_cache()

        id_reassess = {
            "uniform_922d": {"fitness": round(u_id_fit, 5), "metrics": u_id_m},
            "v2_id_ga": {"fitness": round(v2_id_fit, 5), "metrics": v2_id_m, "weights": v2_cfg["ga_knn"]["identity"]["weights"]},
            "v2_1_id_ga": {k: v for k, v in id_ga_res.items() if k != "history"},
            "v2_1_random_control": {k: v for k, v in id_rnd_res.items() if k != "history"},
            "selected_by_validation": "v2_1_id_ga" if id_ga_res["winner"]["fitness"] > v2_id_fit else "v2_id_ga",
        }
        write_json(id_v21_json, id_reassess)
    else:
        id_reassess = read_json(id_v21_json)

    # Pick winning identity weights strictly by validation fitness!
    sel_id_w = (
        id_reassess["v2_1_id_ga"]["winner"]["genome"]["weights"]
        if id_reassess["selected_by_validation"] == "v2_1_id_ga"
        else v2_cfg["ga_knn"]["identity"]["weights"]
    )

    # =========================================================================
    # STAGE 11: OPTIONAL TOP-5 SIFT LOCAL RERANKING ABLATION (ON VALIDATION!)
    # =========================================================================
    print("\n=== STAGE 11: OPTIONAL TOP-5 SIFT LOCAL RERANKING ABLATION (VALIDATION) ===", flush=True)
    sift_json = EXP_DIR / "section11_sift_rerank_validation.json"
    if not sift_json.is_file():
        import io, zipfile
        id_idx_val = WeightedKNNIndex(x_cat, y_cat, metric="group_weighted_l2", group_weights=sel_id_w, k=1, meta_rows=rows_cat)
        sub_i = list(range(0, 50)) + list(range(150, 200))
        q_diags = id_idx_val.predict_with_diagnostics(vk_mod_x[sub_i], top_k_return=5)
        sift = cv2.SIFT_create(nfeatures=250)
        base_top1 = 0
        rerank_top1 = 0
        rescued = 0
        broken = 0
        t0 = perf_counter()
        with zipfile.ZipFile(cat_dir / "thumbnails.zip", "r") as zf_thumb:
            for local_i, diag in zip(sub_i, q_diags):
                gt = vk_mod_truth[local_i]
                base_hit = (diag.top_labels[0] == gt)
                base_top1 += int(base_hit)
                q_crop = vk_mod_crops[local_i]
                scores = []
                for ridx, lbl, dist in zip(diag.top_indices, diag.top_labels, diag.top_distances):
                    raw_bytes = zf_thumb.read(rows_cat[ridx]["pixel_sha256"] + ".jpg")
                    ref_thumb = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB").resize((CARD_W, CARD_H)))
                    good_m, inliers = _sift_inlier_score(q_crop, ref_thumb, sift)
                    scores.append((inliers, good_m, -dist, lbl))
                best_sift = max(scores, key=lambda t: (t[0] if t[0] >= 8 else 0, t[2]))
                rr_lbl = best_sift[3] if best_sift[0] >= 8 else diag.top_labels[0]
                rr_hit = (rr_lbl == gt)
                rerank_top1 += int(rr_hit)
                if rr_hit and not base_hit:
                    rescued += 1
                elif base_hit and not rr_hit:
                    broken += 1
        dt_sift_ms = (perf_counter() - t0) * 1000.0 / len(sub_i)
        sift_res = {
            "n_val_queries": len(sub_i),
            "knn_top1": round(base_top1 / len(sub_i), 4),
            "sift_reranked_top1": round(rerank_top1 / len(sub_i), 4),
            "delta_top1": round((rerank_top1 - base_top1) / len(sub_i), 4),
            "rescued_from_top2_5": rescued,
            "broken_from_top1": broken,
            "added_latency_ms_per_query": round(dt_sift_ms, 2),
            "decision": "adopted_optional_verified" if (rerank_top1 - base_top1) >= 2 else "not_adopted_in_default_pipeline",
        }
        write_json(sift_json, sift_res)
        print("  SIFT Top-5 Reranking Ablation:", sift_res, flush=True)
    else:
        sift_res = read_json(sift_json)

    # =========================================================================
    # STAGE 12A: VALIDATION-ONLY FRANCHISE CANDIDATE SELECTION & CALIBRATION
    # Compare v2 layout-only GA (307d, k=5) vs v2.1 surrogate-AUC GA (403d, k=5)
    # under the EXACT Stage-1 hybrid_margin rule on validation (ZERO test/dev peeking!)
    # =========================================================================
    print("\n=== STAGE 12A: CALIBRATING LOCKED CARDMATCH v2.1 (VALIDATION ONLY) ===", flush=True)
    fr_idx_u = WeightedKNNIndex(x_fr_tr, y_fr_tr, metric="group_weighted_l2", group_weights=UNIFORM_GROUP_WEIGHTS, k=5, voting="distance", class_balanced=True)
    id_idx_u = WeightedKNNIndex(x_cat, y_cat, metric="group_weighted_l2", group_weights=UNIFORM_GROUP_WEIGHTS, k=1, voting="distance", meta_rows=rows_cat)
    id_idx_ga = WeightedKNNIndex(x_cat, y_cat, metric="group_weighted_l2", group_weights=sel_id_w, k=1, voting="distance", meta_rows=rows_cat)

    val_unk_id_x = np.vstack([vu_clean_x, vu_mod_x])

    def _calib_franchise(f_idx: WeightedKNNIndex) -> FranchiseRejectionConfigV21:
        f_sup_d = query_franchise_diagnostics_v2_1(f_idx, val_sup_x, k_override=5)
        f_neg_d = query_franchise_diagnostics_v2_1(f_idx, val_neg_x, k_override=5)
        return calibrate_franchise_rejection_v2_1(
            f_sup_d, val_sup_g, f_neg_d, val_neg_t,
            k_neighbors=5, voting="distance", class_balanced=True,
            mode="hybrid_margin", target_supported_tpr=0.92, enable_unconfirmed_tier=True,
        )

    def _calib_identity(i_idx: WeightedKNNIndex) -> IdentityRejectionConfig:
        i_k_d = i_idx.predict_with_diagnostics(vk_mod_x, top_k_return=5)
        i_k_ok = [d.top_labels[0] == gt for d, gt in zip(i_k_d, vk_mod_truth)]
        i_u_d = i_idx.predict_with_diagnostics(val_unk_id_x, top_k_return=5)
        return calibrate_identity_rejection(i_k_d, i_k_ok, i_u_d, target_known_coverage=0.84)

    # Evaluate BOTH GA franchise weight candidates under exact Stage-1 hybrid_margin calibration on validation
    fr_candidates_val = {}
    for cname, cw in (
        ("v2_layout_ga_k5_307d", v2_cfg["ga_knn"]["franchise"]["weights"]),
        ("v2_1_surrogate_auc_ga_k5_403d", fr_reassess["v2_1_ga_k5"]["winner"]["genome"]["weights"]),
    ):
        idx_c = WeightedKNNIndex(x_fr_tr, y_fr_tr, metric="group_weighted_l2", group_weights=cw, k=5, voting="distance", class_balanced=True)
        cfg_c = _calib_franchise(idx_c)
        fr_candidates_val[cname] = {
            "weights": cw, "active_dims": int(len(idx_c.active_cols)),
            "config": cfg_c, "val_metrics": cfg_c.calibration_metrics,
        }
        print(
            f"  [Val hybrid_margin] {cname:<30} ({len(idx_c.active_cols)}d): "
            f"BalAcc={cfg_c.calibration_metrics['balanced_open_set_acc']:.4f} | "
            f"Sup={cfg_c.calibration_metrics['supported_correct_accept_rate']:.4f} | "
            f"MTG_Rej={cfg_c.calibration_metrics['negatives_by_type']['mtg']['reject_rate']:.4f} | "
            f"NC_Rej={cfg_c.calibration_metrics['negatives_by_type']['noncard']['reject_rate']:.4f}",
            flush=True,
        )

    # Strictly pick higher validation hybrid_margin balanced_open_set_acc (tie-break: fewer dims)
    best_fr_name = max(
        fr_candidates_val.keys(),
        key=lambda k: (fr_candidates_val[k]["val_metrics"]["balanced_open_set_acc"], -fr_candidates_val[k]["active_dims"]),
    )
    sel_fr_w = fr_candidates_val[best_fr_name]["weights"]
    f_cfg_ga = fr_candidates_val[best_fr_name]["config"]
    fr_idx_ga = WeightedKNNIndex(x_fr_tr, y_fr_tr, metric="group_weighted_l2", group_weights=sel_fr_w, k=5, voting="distance", class_balanced=True)
    print(f"  -> Selected Franchise GA strictly on validation hybrid_margin: {best_fr_name}", flush=True)

    f_cfg_u = _calib_franchise(fr_idx_u)
    i_cfg_u = _calib_identity(id_idx_u)
    i_cfg_ga = _calib_identity(id_idx_ga)
    print("  [v2.1 Calib KNN] Franchise:", f_cfg_u.calibration_metrics, flush=True)
    print("  [v2.1 Calib GA ] Franchise:", f_cfg_ga.calibration_metrics, flush=True)
    print("  [v2.1 Calib GA ] core/shift/ratio:", f_cfg_ga.per_franchise_core_max_dist, f_cfg_ga.per_franchise_shift_max_dist, f_cfg_ga.per_franchise_shift_max_ratio, flush=True)
    print("  [v2.1 Calib GA ] Identity :", i_cfg_ga.to_dict(), flush=True)

    # Save versioned locked_config_v2_1.json (NEVER modifies v2 locked_config.json!)
    locked_v21 = {
        "schema": "cardmatch_locked_v2_1",
        "version": "2.1.0",
        "catalog_fingerprint": cat_meta["fingerprint"],
        "v2_feature_fingerprint": v2_meta["fingerprint"],
        "illumination_mode": "none",
        "enable_localization": True,
        "localization_engine": "preprocess_v2_1",
        "routing_mode": "franchise_first",
        "compute_diagnostic_top5_on_reject": True,
        "knn_only": {
            "franchise": {"weights": UNIFORM_GROUP_WEIGHTS.tolist(), "k": 5, "voting": "distance", "class_balanced": True},
            "identity": {"weights": UNIFORM_GROUP_WEIGHTS.tolist(), "k": 1, "voting": "distance"},
            "franchise_rejection": f_cfg_u.to_dict(),
            "identity_rejection": i_cfg_u.to_dict(),
        },
        "ga_knn": {
            "franchise": {"weights": [float(w) for w in sel_fr_w], "k": 5, "voting": "distance", "class_balanced": True},
            "identity": {"weights": [float(w) for w in sel_id_w], "k": 1, "voting": "distance"},
            "franchise_rejection": f_cfg_ga.to_dict(),
            "identity_rejection": i_cfg_ga.to_dict(),
        },
        "provenance": {
            "franchise_ga_selected": best_fr_name,
            "franchise_ga_val_hybrid_comparison": {
                k: {"active_dims": v["active_dims"], "val_metrics": v["val_metrics"]}
                for k, v in fr_candidates_val.items()
            },
            "identity_ga_selected": id_reassess["selected_by_validation"],
            "sift_rerank_decision": sift_res["decision"],
            "calibration_note": "Selected & calibrated strictly on unseen-identity validation splits (240 clean + 240 moderate + 120 hard + 60 MTG M21 + 80 NonCard val); zero test or 5-dev-photo leakage.",
        },
    }
    write_json(V21_DIR / "locked_config_v2_1.json", locked_v21)

    # =========================================================================
    # STAGE 12B: SINGLE-PASS LOCKED EVALUATION ON UNTOUCHED FINAL TEST SETS
    # =========================================================================
    print("\n=== STAGE 12B: SINGLE-PASS LOCKED FINAL TEST EVALUATION (v2.1) ===", flush=True)
    pipe_knn_v21 = CardMatchPipelineV21(fr_idx_u, id_idx_u, f_cfg_u, i_cfg_u, illumination_mode="none", routing_mode="franchise_first", model_tag="CardMatch-v2.1-KNN-Only")
    pipe_ga_v21 = CardMatchPipelineV21(fr_idx_ga, id_idx_ga, f_cfg_ga, i_cfg_ga, illumination_mode="none", routing_mode="franchise_first", model_tag="CardMatch-v2.1-GA-KNN")

    # 1. Protocol A — Franchise Classification (n=6,220 unseen clean + n=120 unseen moderate photos)
    x_fr_te_clean = x_v2[fr_test_idx]
    y_fr_te_clean = [all_games[i] for i in fr_test_idx]

    rot_idx = [i for i in test_known_idx if all_games[i] == "pokemon"][:60] + [i for i in test_known_idx if all_games[i] == "yugioh"][:60]
    with open(EVAL_RAW / "pilot1_indices.json") as f:
        hp_idx = json.load(f)["hard_pairs"]

    test_cache = Path("/content/tcg-work/test_v21_eval_cache.npz")
    if test_cache.is_file():
        tc = np.load(test_cache)
        tk_mod_x, tk_mod_u = tc["tk_mod_x"], tc["tk_mod_u"]
        tk_mild_x = tc["tk_mild_x"]
        tk_hard_x = tc["tk_hard_x"]
        tk_rot_x = tc["tk_rot_x"]
        hp_x = tc["hp_x"]
        tu_photo_x, tu_photo_u = tc["tu_photo_x"], tc["tu_photo_u"]
        mtg_test_x, mtg_test_u = tc["mtg_test_x"], tc["mtg_test_u"]
        nc_test_x, nc_test_u = tc["nc_test_x"], tc["nc_test_u"]
        deg_test_x, deg_test_u = tc["deg_test_x"], tc["deg_test_u"]
        tk_mod_locs = [_stub_loc(bool(u)) for u in tk_mod_u]
        tu_photo_locs = [_stub_loc(bool(u)) for u in tu_photo_u]
        mtg_test_locs = [_stub_loc(bool(u)) for u in mtg_test_u]
        nc_test_locs = [_stub_loc(bool(u)) for u in nc_test_u]
        deg_test_locs = [_stub_loc(bool(u)) for u in deg_test_u]
    else:
        tk_mod_x, tk_mod_locs, _ = _extract_sim_v21(cat_rows, test_known_idx, seed_base=65000, severity="moderate")
        tk_mild_x, _, _ = _extract_sim_v21(cat_rows, test_known_idx, seed_base=61000, severity="mild")
        tk_hard_x, _, _ = _extract_sim_v21(cat_rows, test_known_idx, seed_base=69000, severity="hard")
        tk_rot_x, _, _ = _extract_sim_v21(cat_rows, rot_idx, seed_base=73000, severity="moderate", extra_rotate_deg=90.0)
        hp_x, _, _ = _extract_sim_v21(cat_rows, hp_idx, seed_base=79000, severity="moderate")
        tu_photo_x, tu_photo_locs, _ = _extract_sim_v21(cat_rows, test_unknown_idx[:120], seed_base=67000, severity="moderate")

        base_os = OPEN_SET_LOCAL if OPEN_SET_LOCAL.is_dir() else (HOME_DIR / "queries" / "open_set_eval")
        mtg_test_x, mtg_test_locs = _extract_open_set_v21([r for r in read_csv(base_os / "unsupported_mtg_manifest.csv") if r["split"] == "test"])
        nc_test_x, nc_test_locs = _extract_open_set_v21([r for r in read_csv(base_os / "noncard_real_manifest.csv") if r["split"] == "test"])
        deg_test_x, deg_test_locs = _extract_open_set_v21(read_csv(base_os / "degenerate_synthetic_manifest.csv"))
        np.savez_compressed(
            test_cache,
            tk_mod_x=tk_mod_x, tk_mod_u=np.array([loc.quality.usable for loc in tk_mod_locs], dtype=bool),
            tk_mild_x=tk_mild_x, tk_hard_x=tk_hard_x, tk_rot_x=tk_rot_x, hp_x=hp_x,
            tu_photo_x=tu_photo_x, tu_photo_u=np.array([loc.quality.usable for loc in tu_photo_locs], dtype=bool),
            mtg_test_x=mtg_test_x, mtg_test_u=np.array([loc.quality.usable for loc in mtg_test_locs], dtype=bool),
            nc_test_x=nc_test_x, nc_test_u=np.array([loc.quality.usable for loc in nc_test_locs], dtype=bool),
            deg_test_x=deg_test_x, deg_test_u=np.array([loc.quality.usable for loc in deg_test_locs], dtype=bool),
        )
    tu_clean_x = x_v2[test_unknown_idx]

    # Protocol A raw franchise metrics (clean 6,220 + unseen photo 120)
    proto_a = {}
    for mname, f_idx in (("v2_1_knn_only", fr_idx_u), ("v2_1_ga_knn", fr_idx_ga)):
        d_cl = query_franchise_diagnostics_v2_1(f_idx, x_fr_te_clean, k_override=5)
        d_ph = query_franchise_diagnostics_v2_1(f_idx, tu_photo_x, k_override=5)
        proto_a[mname] = {
            "active_dims": int(len(f_idx.active_cols)),
            "clean_6220": compute_franchise_metrics(y_fr_te_clean, [d.predicted_label for d in d_cl]),
            "unseen_photo_120": compute_franchise_metrics([all_games[i] for i in test_unknown_idx[:120]], [d.predicted_label for d in d_ph]),
        }
    print("  Protocol A Clean 6,220:", {k: v["clean_6220"]["macro_f1"] for k, v in proto_a.items()}, flush=True)

    # Protocol B/E raw identity retrieval across all severities + hard pairs
    proto_be = {}
    for sname, qx, idxs in (
        ("mild", tk_mild_x, test_known_idx),
        ("moderate", tk_mod_x, test_known_idx),
        ("hard", tk_hard_x, test_known_idx),
        ("rotated_90deg", tk_rot_x, rot_idx),
        ("hard_pairs", hp_x, hp_idx),
    ):
        truth = [all_labels[i] for i in idxs]
        proto_be[sname] = {}
        for mname, i_idx in (("v2_1_knn_only", id_idx_u), ("v2_1_ga_knn", id_idx_ga), ("v2_ga_on_v21_loc", v2_ga.identity_index)):
            diags = i_idx.predict_with_diagnostics(qx, top_k_return=5)
            proto_be[sname][mname] = compute_retrieval_metrics([d.top_labels for d in diags], truth)
        print(
            f"  Protocol B/E [{sname:<13}]: KNN={proto_be[sname]['v2_1_knn_only']['overall']['top1']:.4f} | "
            f"v2GA(v21loc)={proto_be[sname]['v2_ga_on_v21_loc']['overall']['top1']:.4f} | "
            f"v2.1GA={proto_be[sname]['v2_1_ga_knn']['overall']['top1']:.4f} (R@5={proto_be[sname]['v2_1_ga_knn']['overall']['recall_at_5']:.4f})",
            flush=True,
        )

    # 7-Scenario End-to-End Open-Set Test Evaluation (exact mirror of v2 Stage 5B!)
    def _eval_e2e_v21(pipe: CardMatchPipelineV21) -> dict[str, Any]:
        outs_known = [pipe.predict_feature(x, loc, top_k=5) for x, loc in zip(tk_mod_x, tk_mod_locs)]
        known_stats = {}
        for g in ("all", "pokemon", "yugioh"):
            sub = [(o, ci) for o, ci in zip(outs_known, test_known_idx) if g == "all" or all_games[ci] == g]
            n = len(sub)
            known_stats[g] = {
                "n": n,
                "franchise_correct_accepted": round(sum(o.franchise_accepted and o.franchise_label == all_games[ci] for o, ci in sub) / n, 4),
                "franchise_unconfirmed_correct": round(sum(o.franchise_status == "unconfirmed_franchise_candidate" and o.diagnostic_franchise_candidate == all_games[ci] for o, ci in sub) / n, 4),
                "identity_known_correct": round(sum(o.identity_status == "known_match" and o.identity_label == all_labels[ci] for o, ci in sub) / n, 4),
                "identity_wrong_accept": round(sum(o.identity_status == "known_match" and o.identity_label != all_labels[ci] for o, ci in sub) / n, 4),
                "identity_ambiguous": round(sum(o.identity_status == "ambiguous_identity" for o, _ in sub) / n, 4),
                "identity_false_reject_unknown": round(sum(o.identity_status in ("unknown_identity", "not_identified") for o, _ in sub) / n, 4),
                "e2e_both_correct": round(sum(o.franchise_accepted and o.franchise_label == all_games[ci] and o.identity_label == all_labels[ci] for o, ci in sub) / n, 4),
            }

        stub_clean = _stub_loc(usable=True)
        outs_unk_clean = [pipe.predict_feature(x, stub_clean, top_k=5) for x in tu_clean_x]
        outs_unk_photo = [pipe.predict_feature(x, loc, top_k=5) for x, loc in zip(tu_photo_x, tu_photo_locs)]

        def _unk_sum(outs: list[Any], idxs: list[int]) -> dict[str, Any]:
            n = len(outs)
            return {
                "n": n,
                "franchise_retained_correct": round(sum(o.franchise_accepted and o.franchise_label == all_games[ci] for o, ci in zip(outs, idxs)) / n, 4),
                "franchise_unconfirmed_correct": round(sum(o.franchise_status == "unconfirmed_franchise_candidate" and o.diagnostic_franchise_candidate == all_games[ci] for o, ci in zip(outs, idxs)) / n, 4),
                "identity_rejected_unknown_or_ambig": round(sum(o.identity_status in ("unknown_identity", "ambiguous_identity", "not_identified") for o in outs) / n, 4),
                "identity_false_accept_rate": round(sum(o.identity_status == "known_match" for o in outs) / n, 4),
                "e2e_correct_franchise_and_unknown_id": round(sum(
                    o.franchise_accepted and o.franchise_label == all_games[ci] and o.identity_status in ("unknown_identity", "ambiguous_identity")
                    for o, ci in zip(outs, idxs)
                ) / n, 4),
            }

        outs_mtg = [pipe.predict_feature(x, loc, top_k=5) for x, loc in zip(mtg_test_x, mtg_test_locs)]
        outs_nc = [pipe.predict_feature(x, loc, top_k=5) for x, loc in zip(nc_test_x, nc_test_locs)]
        outs_deg = [pipe.predict_feature(x, loc, top_k=5) for x, loc in zip(deg_test_x, deg_test_locs)]

        return {
            "known_photos": known_stats,
            "unknown_real_clean": _unk_sum(outs_unk_clean, test_unknown_idx),
            "unknown_real_photo": _unk_sum(outs_unk_photo, test_unknown_idx[:120]),
            "unsupported_mtg_real": {
                "n": len(outs_mtg),
                "franchise_rejected_not_accepted": round(sum(not o.franchise_accepted for o in outs_mtg) / len(outs_mtg), 4),
                "franchise_definitive_unsupported": round(sum(o.franchise_status == "rejected_unsupported_or_noncard" for o in outs_mtg) / len(outs_mtg), 4),
                "franchise_unconfirmed": round(sum(o.franchise_status == "unconfirmed_franchise_candidate" for o in outs_mtg) / len(outs_mtg), 4),
                "franchise_false_accept_rate": round(sum(o.franchise_accepted for o in outs_mtg) / len(outs_mtg), 4),
                "identity_not_identified_or_unknown": round(sum(o.identity_status != "known_match" for o in outs_mtg) / len(outs_mtg), 4),
                "identity_false_accept_rate": round(sum(o.identity_status == "known_match" for o in outs_mtg) / len(outs_mtg), 4),
            },
            "noncard_real_photos": {
                "n": len(outs_nc),
                "franchise_rejected": round(sum(not o.franchise_accepted for o in outs_nc) / len(outs_nc), 4),
                "franchise_definitive_unsupported": round(sum(o.franchise_status == "rejected_unsupported_or_noncard" for o in outs_nc) / len(outs_nc), 4),
                "franchise_unconfirmed": round(sum(o.franchise_status == "unconfirmed_franchise_candidate" for o in outs_nc) / len(outs_nc), 4),
                "franchise_false_accept_rate": round(sum(o.franchise_accepted for o in outs_nc) / len(outs_nc), 4),
                "identity_not_identified_or_unknown": round(sum(o.identity_status != "known_match" for o in outs_nc) / len(outs_nc), 4),
            },
            "degenerate_synthetic": {
                "n": len(outs_deg),
                "rejected_rate": round(sum(not o.franchise_accepted for o in outs_deg) / len(outs_deg), 4),
                "identity_not_identified": round(sum(o.identity_status != "known_match" for o in outs_deg) / len(outs_deg), 4),
            },
        }

    e2e_knn_v21 = _eval_e2e_v21(pipe_knn_v21)
    e2e_ga_v21 = _eval_e2e_v21(pipe_ga_v21)

    print("\n--- 7-Scenario Untouched Final Test (v2.1 GA-KNN) ---", flush=True)
    print(json.dumps(e2e_ga_v21, indent=2), flush=True)
    print("\n--- 7-Scenario Untouched Final Test (v2.1 KNN-Only) ---", flush=True)
    print(json.dumps(e2e_knn_v21, indent=2), flush=True)

    # =========================================================================
    # STAGE 12C: DEVELOPMENT REGRESSION CHECK ON 5 GENUINE PHOTOS (v2 vs v2.1)
    # Explicitly separated & labeled DEVELOPMENT REGRESSION ONLY (not final test!)
    # =========================================================================
    print("\n=== STAGE 12C: DEVELOPMENT REGRESSION ON 5 DIAGNOSTIC PHOTOS (v2 vs v2.1) ===", flush=True)
    diag5_reg = []
    for cname, fn, gt_pts, exact_in, art_set in DIAG5_CASES:
        rgb = to_rgb_array(Image.open(PHOTOS_DIR / fn))
        h, w = rgb.shape[:2]
        gt = np.array(gt_pts, dtype=np.float32)
        full_q = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)

        o_v2_k = v2_knn.predict_image(rgb, top_k=5)
        o_v2_g = v2_ga.predict_image(rgb, top_k=5)
        o_v21_k = pipe_knn_v21.predict_image(rgb, top_k=5, localization_mode="auto_v2_1")
        o_v21_g = pipe_ga_v21.predict_image(rgb, top_k=5, localization_mode="auto_v2_1")

        def _pack_v21(o: Any) -> dict[str, Any]:
            cands = o.top_candidates or o.diagnostic_top_candidates
            top1_lbl = cands[0]["label"] if cands else None
            art_rk = next((i + 1 for i, c in enumerate(cands) if c["label"] in art_set), None)
            return {
                "loc_status": o.localization.status,
                "iou": round(quad_iou(o.localization.corners if o.localization.corners is not None else full_q, gt, h, w), 4),
                "fr_accepted": bool(o.franchise_accepted),
                "fr_label": o.franchise_label,
                "fr_status": o.franchise_status,
                "fr_tier": o.franchise_acceptance_tier,
                "fr_raw": o.franchise_raw_prediction,
                "fr_d_win": o.franchise_winner_mean_k_distance,
                "fr_ratio": o.franchise_competing_ratio,
                "fr_votes": o.franchise_neighbor_counts,
                "id_status": o.identity_status,
                "id_accepted_label": o.identity_label,
                "id_d1": o.identity_d1 if o.identity_d1 is not None else o.diagnostic_id_d1,
                "id_ratio": o.identity_ratio if o.identity_ratio is not None else o.diagnostic_id_ratio,
                "diag_top1": top1_lbl,
                "art_rank_in_top5": art_rk,
                "total_ms": o.timing_ms["total_ms"],
            }

        def _pack_v2(o: Any) -> dict[str, Any]:
            return {
                "loc_status": o.localization.status,
                "iou": round(quad_iou(o.localization.corners if o.localization.corners is not None else full_q, gt, h, w), 4),
                "fr_accepted": bool(o.franchise_accepted),
                "fr_label": o.franchise_label,
                "fr_raw": o.franchise_raw_prediction,
                "fr_d1": round(float(o.franchise_mean_k_distance), 4),
                "id_status": o.identity_status,
                "id_accepted_label": o.identity_label,
            }

        rec = {
            "case": cname, "exact_printing_in_idx": exact_in,
            "v2_knn": _pack_v2(o_v2_k), "v2_ga": _pack_v2(o_v2_g),
            "v2_1_knn": _pack_v21(o_v21_k), "v2_1_ga": _pack_v21(o_v21_g),
        }
        diag5_reg.append(rec)
        print(
            f"  {cname:<21} | v2_GA: fr={rec['v2_ga']['fr_label']:<19} id={rec['v2_ga']['id_status']:<16} | "
            f"v2.1_GA: fr={rec['v2_1_ga']['fr_label']:<10}({rec['v2_1_ga']['fr_tier']:<21} d={rec['v2_1_ga']['fr_d_win']:.3f} r={rec['v2_1_ga']['fr_ratio']:.3f}) "
            f"id={rec['v2_1_ga']['id_status']:<17} top1={str(rec['v2_1_ga']['diag_top1'])[:26]} art_rk={rec['v2_1_ga']['art_rank_in_top5']}",
            flush=True,
        )
        print(
            f"  {'':<21} | v2_KN: fr={rec['v2_knn']['fr_label']:<19} id={rec['v2_knn']['id_status']:<16} | "
            f"v2.1_KN: fr={rec['v2_1_knn']['fr_label']:<10}({rec['v2_1_knn']['fr_tier']:<21} d={rec['v2_1_knn']['fr_d_win']:.3f} r={rec['v2_1_knn']['fr_ratio']:.3f}) "
            f"id={rec['v2_1_knn']['id_status']:<17} top1={str(rec['v2_1_knn']['diag_top1'])[:26]} art_rk={rec['v2_1_knn']['art_rank_in_top5']}",
            flush=True,
        )

    master = {
        "schema": "cardmatch_v2_1_master_results",
        "section10a_franchise_ga": fr_reassess,
        "section10b_identity_ga": id_reassess,
        "section11_sift_ablation": sift_res,
        "locked_config_v2_1": locked_v21,
        "untouched_final_test": {
            "protocol_a_franchise": proto_a,
            "protocol_be_identity": proto_be,
            "e2e_v2_1_knn_only": e2e_knn_v21,
            "e2e_v2_1_ga_knn": e2e_ga_v21,
        },
        "development_regression_5_photos_NOT_FINAL_TEST": diag5_reg,
    }
    write_json(V21_DIR / "master_results_v2_1.json", master)

    # Render comparative GA Weights Figure (v2 vs v2.1 Franchise & Identity!)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), layout="constrained")
    x = np.arange(len(GROUP_NAMES))
    w_bar = 0.38
    axes[0].bar(x - w_bar / 2, v2_cfg["ga_knn"]["franchise"]["weights"], width=w_bar, label="v2 Franchise GA (k=1, 307d)", color="#9aa0a6")
    axes[0].bar(x + w_bar / 2, sel_fr_w, width=w_bar, label=f"v2.1 Franchise GA (k=5, {len(fr_idx_ga.active_cols)}d)", color="#1a73e8")
    axes[0].set_xticks(x); axes[0].set_xticklabels(GROUP_NAMES, rotation=45, ha="right", fontsize=8)
    axes[0].set_title("Franchise GA Feature-Group Weights (v2 vs v2.1)"); axes[0].set_ylabel("Simplex Weight"); axes[0].legend()

    axes[1].bar(x - w_bar / 2, v2_cfg["ga_knn"]["identity"]["weights"], width=w_bar, label="v2 Identity GA (mod-only, 435d)", color="#9aa0a6")
    axes[1].bar(x + w_bar / 2, sel_id_w, width=w_bar, label=f"v2.1 Identity GA (mod+hard, {len(id_idx_ga.active_cols)}d)", color="#0b8043")
    axes[1].set_xticks(x); axes[1].set_xticklabels(GROUP_NAMES, rotation=45, ha="right", fontsize=8)
    axes[1].set_title("Identity GA Feature-Group Weights (v2 vs v2.1)"); axes[1].set_ylabel("Simplex Weight"); axes[1].legend()

    fig.savefig(FIG_DIR / "ga_weights_v2_vs_v2_1.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("\n[CardMatch v2.1] Master experiment suite complete -> artifacts/v2_1/master_results_v2_1.json!", flush=True)
    return master


if __name__ == "__main__":
    run_v2_1_suite()
