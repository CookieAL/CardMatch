"""Orkestrator Eksperimen Classroom-Aligned Simple Genetic Algorithm (CardMatch v2.2).

Menjaga seluruh artefak historis v1, v2, dan v2.1 tetap utuh 100%, serta menulis semua
checkpoint SGA, JSON hasil eksperimen, locked configuration, recorded SGA trace Generasi-1,
dan grafik secara terpisah di `HOME_DIR/artifacts/v2_2_sga/`.

Tahapan utama:
1. Pilot terbatas (`pilot_sga_comparison.json`): membandingkan mode fitness `inverse_error`
   (Slide 31) vs `direct_nonnegative` (Slide 29) pada Kandidat A (12-bit) & Kandidat B (48-bit).
2. Optimasi SGA multi-seed penuh + Matched Binary Random Controls:
   `population=24, P_c=0.85, P_m=0.01, generations=30, seeds=(11, 22, 33)` dengan checkpoint
   atomik per generasi beserta penyimpanan status RNG.
3. Kalibrasi open-set rejection & pemilihan model murni pada validation set (`locked_config_v2_2_sga.json`).
4. Benchmark historis v2/v2.1 (dilabeli jujur sebagai `historical_benchmark_evaluation`, bukan
   untouched final test) pada 5 model v2.2 dalam kondisi setara (`KNN-Only`, `SGA 12-bit`,
   `SGA 48-bit`, `Rnd 12-bit`, `Rnd 48-bit`), ditambah benchmark speedup CPU/GPU dan diagnostik
   terpisah pada 5 foto pengembangan.
5. Pembuatan grafik dan recorded SGA trace Generasi-1 untuk verifikasi manual.
"""
from __future__ import annotations

import json
from pathlib import Path
from random import Random
from time import perf_counter
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score

from .colab_demo_sga import render_demo_comparison_sga
from .common import SPLIT_SEED, read_csv, read_json, write_json
from .eval_cache import ensure_eval_caches
from .features_v2 import CARD_H, CARD_W, GROUP_NAMES, GROUP_SPECS, TOTAL_DIM_V2
from .knn_v2 import PrecomputedGroupDistances, UNIFORM_GROUP_WEIGHTS, WeightedKNNIndex
from .model_loader import load_locked_pipelines
from .model_loader_sga import SGA_LOCKED_SCHEMA
from .model_loader_v2_1 import load_locked_pipelines_v2_1
from .pipeline_v2_1 import CardMatchPipelineV21
from .preprocess import LocalizationResult, QualityReport, to_rgb_array
from .preprocess_v2_1 import quad_iou
from .rejection import IdentityRejectionConfig, calibrate_identity_rejection
from .rejection_v2_1 import (
    FranchiseRejectionConfigV21,
    calibrate_franchise_rejection_v2_1,
    query_franchise_diagnostics_v2_1,
)
from .reporting_v2 import compute_franchise_metrics, compute_retrieval_metrics
from .run_experiments_v2_1 import DIAG5_CASES
from .sga import (
    SGAConfig,
    compute_sga_fitness,
    format_sga_generation_trace_markdown,
    run_binary_random_control,
    run_sga_search,
)

HOME_DIR = Path("/content/drive/MyDrive/TCG_KNN_GA")
STORE_DIR = HOME_DIR / "artifacts"
V22_DIR = STORE_DIR / "v2_2_sga"
CKPT_DIR = V22_DIR / "checkpoints"
FIG_DIR = V22_DIR / "figures"
WORK_DIR = Path("/content/tcg-work")
PHOTOS_DIR = HOME_DIR / "queries" / "photos"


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


def _active_dims_from_weights(weights: list[float] | np.ndarray) -> tuple[int, int, float]:
    n_g = 0
    n_d = 0
    for wg, spec in zip(weights, GROUP_SPECS):
        if float(wg) > 0.0:
            n_g += 1
            n_d += spec.dim
    return n_g, n_d, n_d / float(TOTAL_DIM_V2)


def _strip_history_for_summary(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k not in ("history", "generation_1_traces")}


def _plot_roulette_wheel_gen1(trace: dict[str, Any], save_path: Path, title_prefix: str) -> None:
    """Plot actual Generation-1 Roulette Wheel & cumulative number line matching TEL-U Sesi 1 Slides 35 & 37."""
    pop = trace["generation_1_population"]
    sel = trace["selection"]
    probs = sel["selection_probabilities"]
    cums = sel["cumulative_probabilities"]
    spins = sel["spin_random_numbers"]
    labels = [r["label"] for r in pop]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), layout="constrained")

    # Left: Roulette Wheel pie (matching TEL-U Slide 35)
    colors = plt.cm.tab20(np.linspace(0, 1, len(labels)))
    pie_labels = [f"{lbl} ({p:.3f})" if p >= 0.035 else "" for lbl, p in zip(labels, probs)]
    axes[0].pie(probs, labels=pie_labels, colors=colors, startangle=90, textprops={"fontsize": 7.5})
    axes[0].set_title(
        f"{title_prefix} — Gen-1 Roulette Wheel\n"
        f"(N={len(pop)}, Total Fitness={sel['total_fitness']:.3f}, {trace['representation']})",
        fontsize=10,
    )

    # Right: Cumulative probability bar & first 8 random spins (matching TEL-U Slide 37-38)
    y_pos = np.arange(len(labels))
    axes[1].barh(y_pos, probs, color=colors, edgecolor="#333", linewidth=0.4)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([f"{lbl} (f={r['fitness']:.2f}, {r['active_dims']}d)" for lbl, r in zip(labels, pop)], fontsize=7.5)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Selection Probability P_i = f_i / sum(f)")
    axes[1].set_title(
        f"Selection Probabilities & First 6 Spins\n"
        + ", ".join(f"r={r:.3f}->{k}" for r, k in zip(spins[:6], sel["selected_parent_labels"][:6])),
        fontsize=9,
    )
    axes[1].grid(axis="x", alpha=0.3)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _plot_convergence(
    fr_a: dict[str, Any], fr_b: dict[str, Any], fr_ra: dict[str, Any], fr_rb: dict[str, Any],
    id_a: dict[str, Any], id_b: dict[str, Any], id_ra: dict[str, Any], id_rb: dict[str, Any],
    save_path: Path,
) -> None:
    """Plot 30-generation best-ever validation convergence for Candidate A vs B vs Binary Random Controls."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), layout="constrained")

    for ax, title, res_a, res_b, rnd_a, rnd_b in (
        (axes[0], "Stage 1: Franchise SGA (k=5, Open-Set Val)", fr_a, fr_b, fr_ra, fr_rb),
        (axes[1], "Stage 2: Identity SGA (k=1, Mod+Hard Val)", id_a, id_b, id_ra, id_rb),
    ):
        for label, res, color, ls in (
            ("Cand A: 12-bit Selection SGA", res_a, "#1a73e8", "-"),
            ("Cand B: 48-bit Weighting SGA", res_b, "#0b8043", "-"),
        ):
            gens = sorted({h["generation"] for h in res["history"]})
            means = [float(np.mean([h["best_ever_fitness"] for h in res["history"] if h["generation"] == g])) for g in gens]
            maxs = [float(np.max([h["best_ever_fitness"] for h in res["history"] if h["generation"] == g])) for g in gens]
            ax.plot(gens, means, label=f"{label} (mean 3 seeds)", color=color, linestyle=ls, linewidth=2.0)
            ax.plot(gens, maxs, color=color, linestyle=":", linewidth=1.2, alpha=0.7)

        ax.axhline(rnd_a["winner"]["fitness"], color="#1a73e8", linestyle="--", alpha=0.6, label=f"12-bit Random Best ({rnd_a['winner']['fitness']:.3f})")
        ax.axhline(rnd_b["winner"]["fitness"], color="#0b8043", linestyle="--", alpha=0.6, label=f"48-bit Random Best ({rnd_b['winner']['fitness']:.3f})")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Best-Ever SGA Fitness")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.8, loc="lower right")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _plot_weights_comparison(
    v21_fr_w: list[float], fr_a_w: list[float], fr_b_w: list[float],
    v21_id_w: list[float], id_a_w: list[float], id_b_w: list[float],
    save_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), layout="constrained")
    x = np.arange(len(GROUP_NAMES))
    w = 0.26

    axes[0].bar(x - w, v21_fr_w, width=w, label=f"v2.1 Advanced GA (hist., {_active_dims_from_weights(v21_fr_w)[1]}d)", color="#9aa0a6")
    axes[0].bar(x, fr_a_w, width=w, label=f"v2.2 SGA Cand A 12-bit ({_active_dims_from_weights(fr_a_w)[1]}d)", color="#1a73e8")
    axes[0].bar(x + w, fr_b_w, width=w, label=f"v2.2 SGA Cand B 48-bit ({_active_dims_from_weights(fr_b_w)[1]}d)", color="#0b8043")
    axes[0].set_xticks(x); axes[0].set_xticklabels(GROUP_NAMES, rotation=45, ha="right", fontsize=8)
    axes[0].set_title("Stage 1 Franchise Weights: Historical v2.1 vs Classroom SGA"); axes[0].set_ylabel("Normalized Weight"); axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - w, v21_id_w, width=w, label=f"v2.1 Advanced GA (hist., {_active_dims_from_weights(v21_id_w)[1]}d)", color="#9aa0a6")
    axes[1].bar(x, id_a_w, width=w, label=f"v2.2 SGA Cand A 12-bit ({_active_dims_from_weights(id_a_w)[1]}d)", color="#1a73e8")
    axes[1].bar(x + w, id_b_w, width=w, label=f"v2.2 SGA Cand B 48-bit ({_active_dims_from_weights(id_b_w)[1]}d)", color="#0b8043")
    axes[1].set_xticks(x); axes[1].set_xticklabels(GROUP_NAMES, rotation=45, ha="right", fontsize=8)
    axes[1].set_title("Stage 2 Identity Weights: Historical v2.1 vs Classroom SGA"); axes[1].set_ylabel("Normalized Weight"); axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def run_sga_suite() -> dict[str, Any]:
    """Execute complete CardMatch v2.2 Classroom-Aligned SGA experimental & validation pipeline."""
    V22_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Load verified v2.1 & v2 baselines (read-only!)
    loaded_v21 = load_locked_pipelines_v2_1(STORE_DIR, include_v2_baseline=True)
    cat_dir = loaded_v21["catalog_dir"]
    cat_meta = loaded_v21["catalog_meta"]
    v2_meta = loaded_v21["v2_meta"]
    cat_rows = loaded_v21["catalog_rows"]
    x_v2 = loaded_v21["x_v2"]
    manifest = loaded_v21["manifest"]
    v21_cfg = loaded_v21["config"]
    v2_knn = loaded_v21["v2_knn_pipeline"]
    v2_ga = loaded_v21["v2_ga_pipeline"]

    cat_fp = cat_meta["fingerprint"]
    feat_fp = v2_meta["fingerprint"]
    all_games = [r["game"] for r in cat_rows]
    all_labels = [r["label"] for r in cat_rows]

    fr_train_idx = [int(m["catalog_idx"]) for m in manifest if m["franchise_split"] == "train"]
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

    # Load or persist verified versioned v2.1-localized validation & historical-benchmark feature caches on Drive
    eval_cache_info = ensure_eval_caches(
        store_dir=STORE_DIR,
        raw_cache_dir=HOME_DIR / "raw_cache",
        open_set_dir=HOME_DIR / "queries" / "open_set_eval",
        work_dir=WORK_DIR,
        catalog_fingerprint=cat_fp,
        v2_feature_fingerprint=feat_fp,
        catalog_rows=cat_rows,
        x_v2=x_v2,
        manifest=manifest,
        illumination_mode="none",
        mirror_to_work=True,
    )
    print(
        f"[CardMatch v2.2 SGA] EvalCache={eval_cache_info['source']} | "
        f"fp={eval_cache_info['cache_fingerprint']}",
        flush=True,
    )
    os_cache = np.load(eval_cache_info["val_openset_path"])
    vu_clean_x = os_cache["vu_clean_x"]
    vu_mod_x = os_cache["vu_mod_x"]
    vu_hard_x = os_cache["vu_hard_x"]
    mtg_val_x = os_cache["mtg_val_x"]
    nc_val_x = os_cache["nc_val_x"]

    vu_pkm = [i for i in val_unknown_idx if all_games[i] == "pokemon"]
    vu_ygo = [i for i in val_unknown_idx if all_games[i] == "yugioh"]
    vu_all = vu_pkm + vu_ygo
    vu_hard_idx = vu_pkm[:60] + vu_ygo[:60]

    val_sup_x = np.vstack([vu_clean_x, vu_mod_x, vu_hard_x])
    val_sup_g = [all_games[i] for i in vu_all] + [all_games[i] for i in vu_all] + [all_games[i] for i in vu_hard_idx]
    val_neg_x = np.vstack([mtg_val_x, nc_val_x])
    val_neg_t = ["mtg"] * len(mtg_val_x) + ["noncard"] * len(nc_val_x)

    vk_cache = np.load(eval_cache_info["val_known_path"])
    vk_mod_x = vk_cache["vk_mod_x"]
    vk_hard_x = vk_cache["vk_hard_x"]
    vk_pkm = [i for i in val_known_idx if all_games[i] == "pokemon"]
    vk_ygo = [i for i in val_known_idx if all_games[i] == "yugioh"]
    vk_hard_idx = vk_pkm[:75] + vk_ygo[:75]
    vk_mod_truth = [all_labels[i] for i in val_known_idx]
    vk_hard_truth = [all_labels[i] for i in vk_hard_idx]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[CardMatch v2.2 SGA] Device={device} | Catalog={len(cat_rows)} | FeatureFP={feat_fp}", flush=True)

    # =========================================================================
    # PRECOMPUTE 12-GROUP VALIDATION DISTANCE MATRICES ON GPU (EXACT KNN)
    # =========================================================================
    t0 = perf_counter()
    val_fr_all_x = np.vstack([val_sup_x, val_neg_x])
    n_sup = len(val_sup_x)
    sup_is_pkm = np.array([g == "pokemon" for g in val_sup_g], dtype=bool)
    sup_y_int = np.array([0 if g == "pokemon" else 1 for g in val_sup_g], dtype=np.int64)
    os_y_bin = np.concatenate([np.ones(n_sup, dtype=np.int64), np.zeros(len(val_neg_x), dtype=np.int64)])

    pg_fr = PrecomputedGroupDistances(
        x_fr_tr, y_fr_tr, val_fr_all_x, val_sup_g + ["negative"] * len(val_neg_x),
        device=device, memory_budget_mb=3072, class_balanced=True,
    )
    assert pg_fr.precomputed and pg_fr.group_d2 is not None
    ref_is_pkm = torch.from_numpy(y_fr_tr == "pokemon").to(pg_fr.device)
    pkm_t = torch.from_numpy(pkm_fr_ref).to(pg_fr.device)
    ygo_t = torch.from_numpy(ygo_fr_ref).to(pg_fr.device)
    w_pkm = len(y_fr_tr) / (2.0 * len(pkm_fr_ref))
    w_ygo = len(y_fr_tr) / (2.0 * len(ygo_fr_ref))
    print(f"  Precomputed Franchise 12-group dists ({val_fr_all_x.shape[0]}x{x_fr_tr.shape[0]}) in {perf_counter()-t0:.1f}s", flush=True)

    @torch.inference_mode()
    def eval_franchise_sga(weights: np.ndarray, k: int, voting: str) -> dict[str, float]:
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
        # Balanced 2D open-set separation score (rewards both tight distance AND low competing ratio!)
        os_score = -(0.50 * norm_d_win + 0.50 * comp_ratio)
        os_auc = float(roc_auc_score(os_y_bin, os_score))
        pkm_margin = float(np.mean(1.0 - (d_pkm_k[:n_sup][sup_is_pkm] / (d_ygo_k[:n_sup][sup_is_pkm] + 1e-6))))
        primary = 0.40 * macro_f1 + 0.60 * os_auc
        return {
            "val_unseen_macro_f1": round(macro_f1, 5),
            "val_openset_auroc_2d": round(os_auc, 5),
            "val_pkm_competing_margin": round(pkm_margin, 5),
            "primary": round(primary, 6),
        }

    # =========================================================================
    # STAGE 1A: BOUNDED PILOT — FRANCHISE (FITNESS MODE & REPRESENTATION SCREEN)
    # =========================================================================
    pilot_path = V22_DIR / "pilot_sga_comparison.json"
    print("\n=== STAGE 1: BOUNDED SGA PILOT (FITNESS MODE & CANDIDATE A vs B) ===", flush=True)
    pilot_fr: dict[str, Any] = {}
    if not pilot_path.is_file():
        for fmode in ("inverse_error", "direct_nonnegative"):
            for rep in ("binary_selection", "binary_weighting"):
                key = f"{rep}__{fmode}"
                pcfg = SGAConfig(
                    representation=rep,
                    bits_per_group=1 if rep == "binary_selection" else 4,
                    population=16, generations=10,
                    crossover_prob=0.85, mutation_prob=0.01,
                    fitness_mode=fmode, fitness_eps=0.05, penalty=0.01,
                    seeds=(11,), fixed_k=5, fixed_voting="distance", record_gen1_trace=False,
                )
                pres = run_sga_search(eval_franchise_sga, "primary", pcfg, fingerprint=f"pilot_fr_{key}")
                w = pres["winner"]
                # Selection pressure metric: ratio of max/min valid fitness in Gen 1
                pilot_fr[key] = {
                    "representation": rep,
                    "fitness_mode": fmode,
                    "best_primary": w["primary_metric"],
                    "best_fitness": w["fitness"],
                    "active_dims": w["active_dims"],
                    "active_groups": w["active_groups"],
                    "unique_evals": pres["unique_weight_evaluations"],
                    "elapsed_s": pres["elapsed_seconds"],
                    "gen1_best_primary": pres["history"][0]["best_ever_primary_metric"],
                    "gen10_best_primary": pres["history"][-1]["best_ever_primary_metric"],
                    "improvement_primary": round(pres["history"][-1]["best_ever_primary_metric"] - pres["history"][0]["best_ever_primary_metric"], 6),
                }
                print(
                    f"  [Pilot FR] {key:<38} | primary={w['primary_metric']:.4f} "
                    f"(+{pilot_fr[key]['improvement_primary']:.4f}) | dims={w['active_dims']}d | {pres['elapsed_seconds']:.2f}s",
                    flush=True,
                )
    else:
        pilot_existing = read_json(pilot_path)
        pilot_fr = pilot_existing["franchise_pilot"]

    # =========================================================================
    # STAGE 2A: FULL MULTI-SEED CLASSROOM SGA — FRANCHISE (CAND A vs CAND B)
    # =========================================================================
    # Select fitness_mode strictly from pilot evidence (inverse_error vs direct_nonnegative)
    inv_avg_fr = np.mean([pilot_fr[f"{r}__inverse_error"]["best_primary"] for r in ("binary_selection", "binary_weighting")])
    dir_avg_fr = np.mean([pilot_fr[f"{r}__direct_nonnegative"]["best_primary"] for r in ("binary_selection", "binary_weighting")])
    chosen_fr_fmode = "inverse_error" if inv_avg_fr >= dir_avg_fr else "direct_nonnegative"
    print(f"  -> Pilot Franchise fitness_mode check: inverse_error={inv_avg_fr:.5f} vs direct={dir_avg_fr:.5f} -> selected={chosen_fr_fmode}", flush=True)

    print("\n=== STAGE 2A: FULL CLASSROOM SGA — FRANCHISE (POP=24, GEN=30, SEEDS 11,22,33) ===", flush=True)
    fr_val_json = V22_DIR / "sga_franchise_validation.json"
    if not fr_val_json.is_file():
        u_fr_m = eval_franchise_sga(UNIFORM_GROUP_WEIGHTS, 5, "distance")
        u_fr_fit, _ = compute_sga_fitness(u_fr_m["primary"], 1.0, True, chosen_fr_fmode, 0.01, 0.05)

        v21_fr_w = np.asarray(v21_cfg["ga_knn"]["franchise"]["weights"], dtype=np.float64)
        _, v21_fr_d, v21_fr_frac = _active_dims_from_weights(v21_fr_w)
        v21_fr_m = eval_franchise_sga(v21_fr_w, 5, "distance")
        v21_fr_fit, _ = compute_sga_fitness(v21_fr_m["primary"], v21_fr_frac, True, chosen_fr_fmode, 0.01, 0.05)

        fr_cfg_a = SGAConfig(
            representation="binary_selection", bits_per_group=1,
            population=24, generations=30, crossover_prob=0.85, mutation_prob=0.01,
            fitness_mode=chosen_fr_fmode, fitness_eps=0.05, penalty=0.01,
            seeds=(11, 22, 33), fixed_k=5, fixed_voting="distance", record_gen1_trace=True,
        )
        fr_cfg_b = SGAConfig(
            representation="binary_weighting", bits_per_group=4,
            population=24, generations=30, crossover_prob=0.85, mutation_prob=0.01,
            fitness_mode=chosen_fr_fmode, fitness_eps=0.05, penalty=0.01,
            seeds=(11, 22, 33), fixed_k=5, fixed_voting="distance", record_gen1_trace=True,
        )
        fr_sga_a = run_sga_search(
            eval_franchise_sga, "primary", fr_cfg_a,
            checkpoint_path=CKPT_DIR / "sga_franchise_candA_12bit_ckpt.json",
            fingerprint=f"v2_2_fr_candA_12bit_{chosen_fr_fmode}",
            dataset_fingerprint=cat_fp, feature_fingerprint=feat_fp,
        )
        fr_sga_b = run_sga_search(
            eval_franchise_sga, "primary", fr_cfg_b,
            checkpoint_path=CKPT_DIR / "sga_franchise_candB_48bit_ckpt.json",
            fingerprint=f"v2_2_fr_candB_48bit_{chosen_fr_fmode}",
            dataset_fingerprint=cat_fp, feature_fingerprint=feat_fp,
        )
        fr_rnd_a = run_binary_random_control(
            eval_franchise_sga, "primary", fr_cfg_a,
            budget_per_seed=max(1, fr_sga_a["unique_weight_evaluations"] // len(fr_cfg_a.seeds)),
            checkpoint_path=CKPT_DIR / "sga_franchise_rndA_12bit_ckpt.json",
            fingerprint=f"v2_2_fr_rndA_12bit_{chosen_fr_fmode}",
            dataset_fingerprint=cat_fp, feature_fingerprint=feat_fp,
        )
        fr_rnd_b = run_binary_random_control(
            eval_franchise_sga, "primary", fr_cfg_b,
            budget_per_seed=max(1, fr_sga_b["unique_weight_evaluations"] // len(fr_cfg_b.seeds)),
            checkpoint_path=CKPT_DIR / "sga_franchise_rndB_48bit_ckpt.json",
            fingerprint=f"v2_2_fr_rndB_48bit_{chosen_fr_fmode}",
            dataset_fingerprint=cat_fp, feature_fingerprint=feat_fp,
        )
        print(f"  Uniform 922d       : primary={u_fr_m['primary']:.5f}, fit={u_fr_fit:.4f}", flush=True)
        print(f"  v2.1 Adv GA (hist) : primary={v21_fr_m['primary']:.5f}, fit={v21_fr_fit:.4f} ({v21_fr_d}d)", flush=True)
        print(f"  SGA Cand A (12-bit): primary={fr_sga_a['winner']['primary_metric']:.5f}, fit={fr_sga_a['winner']['fitness']:.4f} ({fr_sga_a['winner']['active_dims']}d, evals={fr_sga_a['unique_weight_evaluations']}, {fr_sga_a['elapsed_seconds']}s)", flush=True)
        print(f"  SGA Cand B (48-bit): primary={fr_sga_b['winner']['primary_metric']:.5f}, fit={fr_sga_b['winner']['fitness']:.4f} ({fr_sga_b['winner']['active_dims']}d, evals={fr_sga_b['unique_weight_evaluations']}, {fr_sga_b['elapsed_seconds']}s)", flush=True)
        print(f"  Rnd Ctrl A (12-bit): primary={fr_rnd_a['winner']['primary_metric']:.5f}, fit={fr_rnd_a['winner']['fitness']:.4f} ({fr_rnd_a['winner']['active_dims']}d)", flush=True)
        print(f"  Rnd Ctrl B (48-bit): primary={fr_rnd_b['winner']['primary_metric']:.5f}, fit={fr_rnd_b['winner']['fitness']:.4f} ({fr_rnd_b['winner']['active_dims']}d)", flush=True)

        fr_val_summary = {
            "fitness_mode": chosen_fr_fmode,
            "uniform_922d": {"fitness": round(u_fr_fit, 6), "metrics": u_fr_m, "active_dims": TOTAL_DIM_V2},
            "v2_1_adv_ga_historical": {"fitness": round(v21_fr_fit, 6), "metrics": v21_fr_m, "active_dims": v21_fr_d, "weights": v21_fr_w.tolist()},
            "sga_candA_12bit": _strip_history_for_summary(fr_sga_a),
            "sga_candB_48bit": _strip_history_for_summary(fr_sga_b),
            "random_control_12bit": _strip_history_for_summary(fr_rnd_a),
            "random_control_48bit": _strip_history_for_summary(fr_rnd_b),
        }
        write_json(fr_val_json, fr_val_summary)
        write_json(V22_DIR / "sga_franchise_history.json", {
            "candA_12bit": fr_sga_a["history"], "candB_48bit": fr_sga_b["history"],
            "rndA_12bit": fr_rnd_a["history"], "rndB_48bit": fr_rnd_b["history"],
        })
        fr_gen1_traces = {
            "candA_12bit_seed11": fr_sga_a["generation_1_traces"].get("11"),
            "candB_48bit_seed11": fr_sga_b["generation_1_traces"].get("11"),
        }
        write_json(V22_DIR / "sga_franchise_gen1_traces.json", fr_gen1_traces)
    else:
        fr_val_summary = read_json(fr_val_json)
        fr_hist = read_json(V22_DIR / "sga_franchise_history.json")
        fr_sga_a = {**fr_val_summary["sga_candA_12bit"], "history": fr_hist["candA_12bit"]}
        fr_sga_b = {**fr_val_summary["sga_candB_48bit"], "history": fr_hist["candB_48bit"]}
        fr_rnd_a = {**fr_val_summary["random_control_12bit"], "history": fr_hist["rndA_12bit"]}
        fr_rnd_b = {**fr_val_summary["random_control_48bit"], "history": fr_hist["rndB_48bit"]}
        fr_gen1_traces = read_json(V22_DIR / "sga_franchise_gen1_traces.json")

    # Release Franchise GPU precompute before Identity GPU precompute
    del pg_fr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # =========================================================================
    # PRECOMPUTE IDENTITY 12-GROUP DISTANCES ON GPU (MOD 300 + HARD 150)
    # =========================================================================
    t1 = perf_counter()
    vk_all_x = np.vstack([vk_mod_x, vk_hard_x])
    n_mod = len(vk_mod_x)
    lbl_to_cat_pos = {lbl: idx for idx, lbl in enumerate(y_cat.tolist())}
    true_mod_pos = np.array([lbl_to_cat_pos[lbl] for lbl in vk_mod_truth], dtype=np.int64)
    true_hard_pos = np.array([lbl_to_cat_pos[lbl] for lbl in vk_hard_truth], dtype=np.int64)

    pg_id = PrecomputedGroupDistances(
        x_cat, y_cat, vk_all_x, vk_mod_truth + vk_hard_truth,
        device=device, memory_budget_mb=3072,
    )
    assert pg_id.precomputed and pg_id.group_d2 is not None
    t_mod_gpu = torch.from_numpy(true_mod_pos).to(pg_id.device)
    t_hard_gpu = torch.from_numpy(true_hard_pos).to(pg_id.device)
    print(f"\n  Precomputed Identity 12-group dists ({vk_all_x.shape[0]}x{x_cat.shape[0]}) in {perf_counter()-t1:.1f}s", flush=True)

    @torch.inference_mode()
    def _retrieval_stats(d_sub: torch.Tensor, truth_pos: torch.Tensor) -> tuple[float, float, float]:
        top5_idx = torch.topk(d_sub, k=5, dim=1, largest=False, sorted=True).indices
        eq = (top5_idx == truth_pos[:, None])
        top1 = float(eq[:, 0].float().mean().item())
        r5 = float(eq.any(dim=1).float().mean().item())
        ranks = torch.arange(1, 6, device=d_sub.device, dtype=torch.float32)[None, :]
        mrr = float((eq.float() / ranks).sum(dim=1).mean().item())
        return top1, r5, mrr

    @torch.inference_mode()
    def eval_identity_sga(weights: np.ndarray, k: int, voting: str) -> dict[str, float]:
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
            "val_mod_top1": round(t1_m, 5), "val_mod_r5": round(r5_m, 5), "val_mod_mrr": round(mrr_m, 5),
            "val_hard_top1": round(t1_h, 5), "val_hard_r5": round(r5_h, 5), "val_hard_mrr": round(mrr_h, 5),
            "primary": round(primary, 6),
        }

    # =========================================================================
    # STAGE 1B: BOUNDED PILOT — IDENTITY
    # =========================================================================
    pilot_id: dict[str, Any] = {}
    if not pilot_path.is_file():
        for fmode in ("inverse_error", "direct_nonnegative"):
            for rep in ("binary_selection", "binary_weighting"):
                key = f"{rep}__{fmode}"
                pcfg = SGAConfig(
                    representation=rep,
                    bits_per_group=1 if rep == "binary_selection" else 4,
                    population=16, generations=10,
                    crossover_prob=0.85, mutation_prob=0.01,
                    fitness_mode=fmode, fitness_eps=0.05, penalty=0.01,
                    seeds=(11,), fixed_k=1, fixed_voting="distance", record_gen1_trace=False,
                )
                pres = run_sga_search(eval_identity_sga, "primary", pcfg, fingerprint=f"pilot_id_{key}")
                w = pres["winner"]
                pilot_id[key] = {
                    "representation": rep,
                    "fitness_mode": fmode,
                    "best_primary": w["primary_metric"],
                    "best_fitness": w["fitness"],
                    "active_dims": w["active_dims"],
                    "active_groups": w["active_groups"],
                    "unique_evals": pres["unique_weight_evaluations"],
                    "elapsed_s": pres["elapsed_seconds"],
                    "gen1_best_primary": pres["history"][0]["best_ever_primary_metric"],
                    "gen10_best_primary": pres["history"][-1]["best_ever_primary_metric"],
                    "improvement_primary": round(pres["history"][-1]["best_ever_primary_metric"] - pres["history"][0]["best_ever_primary_metric"], 6),
                }
                print(
                    f"  [Pilot ID] {key:<38} | primary={w['primary_metric']:.4f} "
                    f"(+{pilot_id[key]['improvement_primary']:.4f}) | dims={w['active_dims']}d | {pres['elapsed_seconds']:.2f}s",
                    flush=True,
                )
        inv_avg_id = np.mean([pilot_id[f"{r}__inverse_error"]["best_primary"] for r in ("binary_selection", "binary_weighting")])
        dir_avg_id = np.mean([pilot_id[f"{r}__direct_nonnegative"]["best_primary"] for r in ("binary_selection", "binary_weighting")])
        chosen_id_fmode = "inverse_error" if inv_avg_id >= dir_avg_id else "direct_nonnegative"
        write_json(pilot_path, {
            "franchise_pilot": pilot_fr,
            "identity_pilot": pilot_id,
            "selected_franchise_fitness_mode": chosen_fr_fmode,
            "selected_identity_fitness_mode": chosen_id_fmode,
            "rationale": (
                "Compared TEL-U Sesi 1 Slide 31 inverse-error minimization fitness 1/((1-M)+lambda*frac+eps) "
                "against direct nonnegative fitness max(0, M-lambda*frac) in bounded pilot (pop=16, gen=10)."
            ),
        })
    else:
        pilot_existing = read_json(pilot_path)
        pilot_id = pilot_existing["identity_pilot"]
        chosen_id_fmode = pilot_existing["selected_identity_fitness_mode"]

    print(f"  -> Pilot Identity selected fitness_mode={chosen_id_fmode}", flush=True)

    # =========================================================================
    # STAGE 2B: FULL MULTI-SEED CLASSROOM SGA — IDENTITY (CAND A vs CAND B)
    # =========================================================================
    print("\n=== STAGE 2B: FULL CLASSROOM SGA — IDENTITY (POP=24, GEN=30, SEEDS 11,22,33) ===", flush=True)
    id_val_json = V22_DIR / "sga_identity_validation.json"
    if not id_val_json.is_file():
        u_id_m = eval_identity_sga(UNIFORM_GROUP_WEIGHTS, 1, "distance")
        u_id_fit, _ = compute_sga_fitness(u_id_m["primary"], 1.0, True, chosen_id_fmode, 0.01, 0.05)

        v21_id_w = np.asarray(v21_cfg["ga_knn"]["identity"]["weights"], dtype=np.float64)
        _, v21_id_d, v21_id_frac = _active_dims_from_weights(v21_id_w)
        v21_id_m = eval_identity_sga(v21_id_w, 1, "distance")
        v21_id_fit, _ = compute_sga_fitness(v21_id_m["primary"], v21_id_frac, True, chosen_id_fmode, 0.01, 0.05)

        id_cfg_a = SGAConfig(
            representation="binary_selection", bits_per_group=1,
            population=24, generations=30, crossover_prob=0.85, mutation_prob=0.01,
            fitness_mode=chosen_id_fmode, fitness_eps=0.05, penalty=0.01,
            seeds=(11, 22, 33), fixed_k=1, fixed_voting="distance", record_gen1_trace=True,
        )
        id_cfg_b = SGAConfig(
            representation="binary_weighting", bits_per_group=4,
            population=24, generations=30, crossover_prob=0.85, mutation_prob=0.01,
            fitness_mode=chosen_id_fmode, fitness_eps=0.05, penalty=0.01,
            seeds=(11, 22, 33), fixed_k=1, fixed_voting="distance", record_gen1_trace=True,
        )
        id_sga_a = run_sga_search(
            eval_identity_sga, "primary", id_cfg_a,
            checkpoint_path=CKPT_DIR / "sga_identity_candA_12bit_ckpt.json",
            fingerprint=f"v2_2_id_candA_12bit_{chosen_id_fmode}",
            dataset_fingerprint=cat_fp, feature_fingerprint=feat_fp,
        )
        id_sga_b = run_sga_search(
            eval_identity_sga, "primary", id_cfg_b,
            checkpoint_path=CKPT_DIR / "sga_identity_candB_48bit_ckpt.json",
            fingerprint=f"v2_2_id_candB_48bit_{chosen_id_fmode}",
            dataset_fingerprint=cat_fp, feature_fingerprint=feat_fp,
        )
        id_rnd_a = run_binary_random_control(
            eval_identity_sga, "primary", id_cfg_a,
            budget_per_seed=max(1, id_sga_a["unique_weight_evaluations"] // len(id_cfg_a.seeds)),
            checkpoint_path=CKPT_DIR / "sga_identity_rndA_12bit_ckpt.json",
            fingerprint=f"v2_2_id_rndA_12bit_{chosen_id_fmode}",
            dataset_fingerprint=cat_fp, feature_fingerprint=feat_fp,
        )
        id_rnd_b = run_binary_random_control(
            eval_identity_sga, "primary", id_cfg_b,
            budget_per_seed=max(1, id_sga_b["unique_weight_evaluations"] // len(id_cfg_b.seeds)),
            checkpoint_path=CKPT_DIR / "sga_identity_rndB_48bit_ckpt.json",
            fingerprint=f"v2_2_id_rndB_48bit_{chosen_id_fmode}",
            dataset_fingerprint=cat_fp, feature_fingerprint=feat_fp,
        )
        print(f"  Uniform 922d       : primary={u_id_m['primary']:.5f}, fit={u_id_fit:.4f}", flush=True)
        print(f"  v2.1 Adv GA (hist) : primary={v21_id_m['primary']:.5f}, fit={v21_id_fit:.4f} ({v21_id_d}d)", flush=True)
        print(f"  SGA Cand A (12-bit): primary={id_sga_a['winner']['primary_metric']:.5f}, fit={id_sga_a['winner']['fitness']:.4f} ({id_sga_a['winner']['active_dims']}d, evals={id_sga_a['unique_weight_evaluations']}, {id_sga_a['elapsed_seconds']}s)", flush=True)
        print(f"  SGA Cand B (48-bit): primary={id_sga_b['winner']['primary_metric']:.5f}, fit={id_sga_b['winner']['fitness']:.4f} ({id_sga_b['winner']['active_dims']}d, evals={id_sga_b['unique_weight_evaluations']}, {id_sga_b['elapsed_seconds']}s)", flush=True)
        print(f"  Rnd Ctrl A (12-bit): primary={id_rnd_a['winner']['primary_metric']:.5f}, fit={id_rnd_a['winner']['fitness']:.4f} ({id_rnd_a['winner']['active_dims']}d)", flush=True)
        print(f"  Rnd Ctrl B (48-bit): primary={id_rnd_b['winner']['primary_metric']:.5f}, fit={id_rnd_b['winner']['fitness']:.4f} ({id_rnd_b['winner']['active_dims']}d)", flush=True)

        id_val_summary = {
            "fitness_mode": chosen_id_fmode,
            "uniform_922d": {"fitness": round(u_id_fit, 6), "metrics": u_id_m, "active_dims": TOTAL_DIM_V2},
            "v2_1_adv_ga_historical": {"fitness": round(v21_id_fit, 6), "metrics": v21_id_m, "active_dims": v21_id_d, "weights": v21_id_w.tolist()},
            "sga_candA_12bit": _strip_history_for_summary(id_sga_a),
            "sga_candB_48bit": _strip_history_for_summary(id_sga_b),
            "random_control_12bit": _strip_history_for_summary(id_rnd_a),
            "random_control_48bit": _strip_history_for_summary(id_rnd_b),
        }
        write_json(id_val_json, id_val_summary)
        write_json(V22_DIR / "sga_identity_history.json", {
            "candA_12bit": id_sga_a["history"], "candB_48bit": id_sga_b["history"],
            "rndA_12bit": id_rnd_a["history"], "rndB_48bit": id_rnd_b["history"],
        })
        id_gen1_traces = {
            "candA_12bit_seed11": id_sga_a["generation_1_traces"].get("11"),
            "candB_48bit_seed11": id_sga_b["generation_1_traces"].get("11"),
        }
        write_json(V22_DIR / "sga_identity_gen1_traces.json", id_gen1_traces)
    else:
        id_val_summary = read_json(id_val_json)
        id_hist = read_json(V22_DIR / "sga_identity_history.json")
        id_sga_a = {**id_val_summary["sga_candA_12bit"], "history": id_hist["candA_12bit"]}
        id_sga_b = {**id_val_summary["sga_candB_48bit"], "history": id_hist["candB_48bit"]}
        id_rnd_a = {**id_val_summary["random_control_12bit"], "history": id_hist["rndA_12bit"]}
        id_rnd_b = {**id_val_summary["random_control_48bit"], "history": id_hist["rndB_48bit"]}
        id_gen1_traces = read_json(V22_DIR / "sga_identity_gen1_traces.json")

    del pg_id
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3: VALIDATION-ONLY COMPATIBLE REJECTION CALIBRATION & MODEL LOCK
    # =========================================================================
    print("\n=== STAGE 3: VALIDATION-ONLY REJECTION CALIBRATION (KNN-ONLY, CAND A 12-BIT, CAND B 48-BIT) ===", flush=True)
    val_unk_id_x = np.vstack([vu_clean_x, vu_mod_x])

    def _calib_fr_all_modes(weights: list[float] | np.ndarray) -> tuple[WeightedKNNIndex, FranchiseRejectionConfigV21, dict[str, Any]]:
        idx = WeightedKNNIndex(
            x_fr_tr, y_fr_tr, metric="group_weighted_l2", group_weights=weights,
            k=5, voting="distance", class_balanced=True,
        )
        sup_d = query_franchise_diagnostics_v2_1(idx, val_sup_x, k_override=5)
        neg_d = query_franchise_diagnostics_v2_1(idx, val_neg_x, k_override=5)
        mode_summary: dict[str, Any] = {}
        cfg_hm = None
        for rmode in ("global", "class_conditional", "hybrid_margin"):
            cfg_m = calibrate_franchise_rejection_v2_1(
                sup_d, val_sup_g, neg_d, val_neg_t,
                k_neighbors=5, voting="distance", class_balanced=True,
                mode=rmode, target_supported_tpr=0.92, enable_unconfirmed_tier=True,
            )
            mode_summary[rmode] = cfg_m.calibration_metrics
            if rmode == "hybrid_margin":
                cfg_hm = cfg_m
        assert cfg_hm is not None
        return idx, cfg_hm, mode_summary

    def _calib_id(weights: list[float] | np.ndarray) -> tuple[WeightedKNNIndex, IdentityRejectionConfig]:
        idx = WeightedKNNIndex(
            x_cat, y_cat, metric="group_weighted_l2", group_weights=weights,
            k=1, voting="distance", meta_rows=rows_cat,
        )
        kd = idx.predict_with_diagnostics(vk_mod_x, top_k_return=5)
        kok = [d.top_labels[0] == gt for d, gt in zip(kd, vk_mod_truth)]
        ud = idx.predict_with_diagnostics(val_unk_id_x, top_k_return=5)
        cfg = calibrate_identity_rejection(kd, kok, ud, target_known_coverage=0.84)
        return idx, cfg

    fr_idx_u, f_cfg_u, f_modes_u = _calib_fr_all_modes(UNIFORM_GROUP_WEIGHTS)
    id_idx_u, i_cfg_u = _calib_id(UNIFORM_GROUP_WEIGHTS)

    fr_win_a = fr_val_summary["sga_candA_12bit"]["winner"]
    fr_win_b = fr_val_summary["sga_candB_48bit"]["winner"]
    fr_win_ra = fr_val_summary["random_control_12bit"]["winner"]
    fr_win_rb = fr_val_summary["random_control_48bit"]["winner"]
    id_win_a = id_val_summary["sga_candA_12bit"]["winner"]
    id_win_b = id_val_summary["sga_candB_48bit"]["winner"]
    id_win_ra = id_val_summary["random_control_12bit"]["winner"]
    id_win_rb = id_val_summary["random_control_48bit"]["winner"]

    fr_idx_a, f_cfg_a, f_modes_a = _calib_fr_all_modes(fr_win_a["weights"])
    fr_idx_b, f_cfg_b, f_modes_b = _calib_fr_all_modes(fr_win_b["weights"])
    fr_idx_ra, f_cfg_ra, f_modes_ra = _calib_fr_all_modes(fr_win_ra["weights"])
    fr_idx_rb, f_cfg_rb, f_modes_rb = _calib_fr_all_modes(fr_win_rb["weights"])
    id_idx_a, i_cfg_a = _calib_id(id_win_a["weights"])
    id_idx_b, i_cfg_b = _calib_id(id_win_b["weights"])
    id_idx_ra, i_cfg_ra = _calib_id(id_win_ra["weights"])
    id_idx_rb, i_cfg_rb = _calib_id(id_win_rb["weights"])

    for tag, fcfg, icfg, fa, ia in (
        ("KNN-Only (922d)", f_cfg_u, i_cfg_u, TOTAL_DIM_V2, TOTAL_DIM_V2),
        ("SGA Cand A (12-bit)", f_cfg_a, i_cfg_a, fr_win_a["active_dims"], id_win_a["active_dims"]),
        ("SGA Cand B (48-bit)", f_cfg_b, i_cfg_b, fr_win_b["active_dims"], id_win_b["active_dims"]),
        ("Rnd Ctrl A (12-bit)", f_cfg_ra, i_cfg_ra, fr_win_ra["active_dims"], id_win_ra["active_dims"]),
        ("Rnd Ctrl B (48-bit)", f_cfg_rb, i_cfg_rb, fr_win_rb["active_dims"], id_win_rb["active_dims"]),
    ):
        fm = fcfg.calibration_metrics
        im = icfg.calibration_metrics
        print(
            f"  [Val Calib] {tag:<20} | Fr({fa:3d}d): BalAcc={fm['balanced_open_set_acc']:.4f} "
            f"(Sup={fm['supported_correct_accept_rate']:.4f}, MTG={fm['negatives_by_type']['mtg']['reject_rate']:.4f}, NC={fm['negatives_by_type']['noncard']['reject_rate']:.4f}) | "
            f"ID({ia:3d}d): KnownAcc={im['val_known_correct_accept_rate']:.4f}, UnkRej={im['val_unknown_reject_rate']:.4f}",
            flush=True,
        )

    # Validation-driven selection strictly between classroom SGA candidates (Candidate A 12-bit vs Candidate B 48-bit)
    # Uses VALIDATION EVIDENCE ONLY (zero benchmark/test or 5-dev-photo leakage).
    fr_val_score_a = (f_cfg_a.calibration_metrics["balanced_open_set_acc"], fr_win_a["primary_metric"], -fr_win_a["active_dims"])
    fr_val_score_b = (f_cfg_b.calibration_metrics["balanced_open_set_acc"], fr_win_b["primary_metric"], -fr_win_b["active_dims"])
    best_fr_cand = "candB_48bit" if fr_val_score_b >= fr_val_score_a else "candA_12bit"

    id_val_score_a = (id_win_a["fitness"], i_cfg_a.calibration_metrics["val_known_correct_accept_rate"], -id_win_a["active_dims"])
    id_val_score_b = (id_win_b["fitness"], i_cfg_b.calibration_metrics["val_known_correct_accept_rate"], -id_win_b["active_dims"])
    best_id_cand = "candB_48bit" if id_val_score_b >= id_val_score_a else "candA_12bit"

    # Build specs for Cand A, Cand B, and validation-selected Primary SGA
    def _make_sga_spec(fr_w_rec: dict[str, Any], f_cfg: FranchiseRejectionConfigV21, id_w_rec: dict[str, Any], i_cfg: IdentityRejectionConfig) -> dict[str, Any]:
        return {
            "franchise": {
                "representation": fr_w_rec["representation"],
                "bits_per_group": fr_w_rec["bits_per_group"],
                "bits": fr_w_rec["bits"],
                "raw_integers": fr_w_rec["raw_integers"],
                "weights": [float(w) for w in fr_w_rec["weights"]],
                "active_groups": int(fr_w_rec["active_groups"]),
                "active_dims": int(fr_w_rec["active_dims"]),
                "active_group_names": fr_w_rec["active_group_names"],
                "k": 5, "voting": "distance", "class_balanced": True,
                "seed": int(fr_w_rec["seed"]), "found_at_generation": int(fr_w_rec.get("found_at_generation", fr_w_rec.get("found_at_eval", 0))),
            },
            "identity": {
                "representation": id_w_rec["representation"],
                "bits_per_group": id_w_rec["bits_per_group"],
                "bits": id_w_rec["bits"],
                "raw_integers": id_w_rec["raw_integers"],
                "weights": [float(w) for w in id_w_rec["weights"]],
                "active_groups": int(id_w_rec["active_groups"]),
                "active_dims": int(id_w_rec["active_dims"]),
                "active_group_names": id_w_rec["active_group_names"],
                "k": 1, "voting": "distance",
                "seed": int(id_w_rec["seed"]), "found_at_generation": int(id_w_rec.get("found_at_generation", id_w_rec.get("found_at_eval", 0))),
            },
            "franchise_rejection": f_cfg.to_dict(),
            "identity_rejection": i_cfg.to_dict(),
        }

    spec_cand_a = _make_sga_spec(fr_win_a, f_cfg_a, id_win_a, i_cfg_a)
    spec_cand_b = _make_sga_spec(fr_win_b, f_cfg_b, id_win_b, i_cfg_b)
    spec_rnd_a = _make_sga_spec(fr_win_ra, f_cfg_ra, id_win_ra, i_cfg_ra)
    spec_rnd_b = _make_sga_spec(fr_win_rb, f_cfg_rb, id_win_rb, i_cfg_rb)

    # Primary SGA picks the validation-winning representation per stage (or unified if same!)
    prim_fr_w, prim_f_cfg, prim_fr_idx = (fr_win_b, f_cfg_b, fr_idx_b) if best_fr_cand == "candB_48bit" else (fr_win_a, f_cfg_a, fr_idx_a)
    prim_id_w, prim_i_cfg, prim_id_idx = (id_win_b, i_cfg_b, id_idx_b) if best_id_cand == "candB_48bit" else (id_win_a, i_cfg_a, id_idx_a)
    spec_primary = _make_sga_spec(prim_fr_w, prim_f_cfg, prim_id_w, prim_i_cfg)
    primary_variant_name = (
        f"unified_{best_fr_cand}" if best_fr_cand == best_id_cand else f"fr_{best_fr_cand}__id_{best_id_cand}"
    )
    print(f"  -> Validation-Selected Primary Classroom SGA: {primary_variant_name} (Fr={best_fr_cand}, ID={best_id_cand})", flush=True)

    partition_provenance_audit = {
        "schema": "cardmatch_partition_provenance_audit_v1",
        "untouched_final_test_available": False,
        "untouched_final_test_status": "BLOCKED_PENDING_INDEPENDENT_PHYSICAL_PHOTOS_AT13",
        "summary": (
            "All CardMatch v2.2 SGA chromosomes, model selection (Cand A 12-bit over Cand B 48-bit), "
            "and Stage-1/Stage-2 rejection thresholds were fitted and selected strictly on validation splits "
            "with zero v2.2 test or 5-photo leakage. However, the historical v2/v2.1 evaluation partitions "
            "were previously evaluated across v2 and v2.1 (and test_known_idx directly influenced v2 Stage 5A "
            "routing selection in tcg/run_experiments.py). Therefore, reusing those historical v2/v2.1 partitions "
            "in v2.2 is strictly labeled as Historical Benchmarking / Regression Evaluation rather than an "
            "untouched final test set. The 5 genuine physical Pokemon photographs in queries/photos/ remain "
            "strictly development diagnostics only."
        ),
        "partitions": {
            "validation_splits": {
                "role": "model_fitting_sga_search_threshold_calibration_and_model_selection",
                "contents": "val_unknown (240 clean + 240 mod + 120 hard), val_known (300 mod + 150 hard), MTG M21 (60), NonCard val (80)",
                "used_for_v2_2_selection": True,
            },
            "historical_v2_v21_test_partitions": {
                "honest_label": "historical_benchmark_and_regression_evaluation",
                "is_untouched_final_test_set": False,
                "used_in_v2_2_fitting_or_selection": False,
                "previously_evaluated_in_v2_and_v2_1": True,
                "influenced_prior_development": True,
                "evidence": [
                    "test_known_idx (n=300) directly selected routing_mode='franchise_first' in CardMatch v2 Stage 5A (tcg/run_experiments.py:826-851).",
                    "fr_test_idx (n=6,220), test_known_idx (mild/mod/hard/rot90), hard_pairs (n=100), test_unknown_idx (240 clean / 120 photo), MTG DMU (n=60), NonCard test (n=80), and degenerate (n=6) were observed across v2 and v2.1 before v2.2 development."
                ],
            },
            "five_genuine_pokemon_photos": {
                "path": "queries/photos/WhatsApp Image 2026-12-14...",
                "honest_label": "development_diagnostics_ONLY",
                "is_untouched_final_test_set": False,
                "influenced_v2_1_localization_and_rejection_design": True,
                "used_in_v2_2_fitting_or_selection": False,
            },
            "independent_physical_user_photos_AT13": {
                "honest_label": "untouched_final_test_PENDING_COLLECTION",
                "status": "BLOCKED",
                "requirement": "Collect disjoint smartphone val and untouched test capture sessions (excluding the 5 dev photos) and evaluate once via tcg/eval_user_queries.py.",
            },
        },
    }

    validation_model_selection_audit = {
        "selection_policy": "VALIDATION_EVIDENCE_ONLY",
        "selected_primary_sga_variant": primary_variant_name,
        "franchise_comparison_val": {
            "knn_only": {
                "active_dims": TOTAL_DIM_V2,
                "val_primary": fr_val_summary["uniform_922d"]["metrics"]["primary"],
                "val_fitness": fr_val_summary["uniform_922d"]["fitness"],
                "val_hybrid_margin_bal_acc": f_cfg_u.calibration_metrics["balanced_open_set_acc"],
            },
            "sga_candA_12bit": {
                "active_dims": fr_win_a["active_dims"],
                "val_primary": fr_win_a["primary_metric"],
                "val_fitness": fr_win_a["fitness"],
                "val_hybrid_margin_bal_acc": f_cfg_a.calibration_metrics["balanced_open_set_acc"],
                "unique_evals": fr_val_summary["sga_candA_12bit"]["unique_weight_evaluations"],
            },
            "sga_candB_48bit": {
                "active_dims": fr_win_b["active_dims"],
                "val_primary": fr_win_b["primary_metric"],
                "val_fitness": fr_win_b["fitness"],
                "val_hybrid_margin_bal_acc": f_cfg_b.calibration_metrics["balanced_open_set_acc"],
                "unique_evals": fr_val_summary["sga_candB_48bit"]["unique_weight_evaluations"],
            },
            "random_control_12bit": {
                "active_dims": fr_win_ra["active_dims"],
                "val_primary": fr_win_ra["primary_metric"],
                "val_fitness": fr_win_ra["fitness"],
                "val_hybrid_margin_bal_acc": f_cfg_ra.calibration_metrics["balanced_open_set_acc"],
                "unique_evals": fr_val_summary["random_control_12bit"]["unique_weight_evaluations"],
            },
            "random_control_48bit": {
                "active_dims": fr_win_rb["active_dims"],
                "val_primary": fr_win_rb["primary_metric"],
                "val_fitness": fr_win_rb["fitness"],
                "val_hybrid_margin_bal_acc": f_cfg_rb.calibration_metrics["balanced_open_set_acc"],
                "unique_evals": fr_val_summary["random_control_48bit"]["unique_weight_evaluations"],
            },
        },
        "identity_comparison_val": {
            "knn_only": {
                "active_dims": TOTAL_DIM_V2,
                "val_primary": id_val_summary["uniform_922d"]["metrics"]["primary"],
                "val_fitness": id_val_summary["uniform_922d"]["fitness"],
                "val_stage2_known_accept": i_cfg_u.calibration_metrics["val_known_correct_accept_rate"],
                "val_stage2_unknown_reject": i_cfg_u.calibration_metrics["val_unknown_reject_rate"],
            },
            "sga_candA_12bit": {
                "active_dims": id_win_a["active_dims"],
                "val_primary": id_win_a["primary_metric"],
                "val_fitness": id_win_a["fitness"],
                "val_stage2_known_accept": i_cfg_a.calibration_metrics["val_known_correct_accept_rate"],
                "val_stage2_unknown_reject": i_cfg_a.calibration_metrics["val_unknown_reject_rate"],
                "unique_evals": id_val_summary["sga_candA_12bit"]["unique_weight_evaluations"],
            },
            "sga_candB_48bit": {
                "active_dims": id_win_b["active_dims"],
                "val_primary": id_win_b["primary_metric"],
                "val_fitness": id_win_b["fitness"],
                "val_stage2_known_accept": i_cfg_b.calibration_metrics["val_known_correct_accept_rate"],
                "val_stage2_unknown_reject": i_cfg_b.calibration_metrics["val_unknown_reject_rate"],
                "unique_evals": id_val_summary["sga_candB_48bit"]["unique_weight_evaluations"],
            },
            "random_control_12bit": {
                "active_dims": id_win_ra["active_dims"],
                "val_primary": id_win_ra["primary_metric"],
                "val_fitness": id_win_ra["fitness"],
                "val_stage2_known_accept": i_cfg_ra.calibration_metrics["val_known_correct_accept_rate"],
                "val_stage2_unknown_reject": i_cfg_ra.calibration_metrics["val_unknown_reject_rate"],
                "unique_evals": id_val_summary["random_control_12bit"]["unique_weight_evaluations"],
            },
            "random_control_48bit": {
                "active_dims": id_win_rb["active_dims"],
                "val_primary": id_win_rb["primary_metric"],
                "val_fitness": id_win_rb["fitness"],
                "val_stage2_known_accept": i_cfg_rb.calibration_metrics["val_known_correct_accept_rate"],
                "val_stage2_unknown_reject": i_cfg_rb.calibration_metrics["val_unknown_reject_rate"],
                "unique_evals": id_val_summary["random_control_48bit"]["unique_weight_evaluations"],
            },
        },
    }

    locked_v22 = {
        "schema": SGA_LOCKED_SCHEMA,
        "version": "2.2.0",
        "academic_methodology": "TEL-U Classroom Simple Genetic Algorithm (Binary Chromosome, Roulette Wheel, 1-Point Crossover, Per-Bit Mutation, Generational Replacement, Best-Ever Tracking)",
        "primary_sga_variant": primary_variant_name,
        "catalog_fingerprint": cat_fp,
        "v2_feature_fingerprint": feat_fp,
        "eval_cache_fingerprint": eval_cache_info["cache_fingerprint"],
        "eval_cache_dir": f"artifacts/v2_2_sga/eval_caches/{eval_cache_info['cache_fingerprint']}",
        "illumination_mode": "none",
        "enable_localization": True,
        "localization_engine": "preprocess_v2_1",
        "routing_mode": "franchise_first",
        "compute_diagnostic_top5_on_reject": True,
        "sga_hyperparameters": {
            "population": 24,
            "generations": 30,
            "crossover_prob": 0.85,
            "mutation_prob": 0.01,
            "seeds": [11, 22, 33],
            "penalty": 0.01,
            "fitness_eps": 0.05,
            "franchise_fitness_mode": fr_val_summary["fitness_mode"],
            "identity_fitness_mode": id_val_summary["fitness_mode"],
        },
        "knn_only": {
            "franchise": {"weights": UNIFORM_GROUP_WEIGHTS.tolist(), "active_dims": TOTAL_DIM_V2, "k": 5, "voting": "distance", "class_balanced": True},
            "identity": {"weights": UNIFORM_GROUP_WEIGHTS.tolist(), "active_dims": TOTAL_DIM_V2, "k": 1, "voting": "distance"},
            "franchise_rejection": f_cfg_u.to_dict(),
            "identity_rejection": i_cfg_u.to_dict(),
        },
        "sga_knn": spec_primary,
        "sga_candA_12bit": spec_cand_a,
        "sga_candB_48bit": spec_cand_b,
        "random_control_12bit": spec_rnd_a,
        "random_control_48bit": spec_rnd_b,
        "validation_rejection_mode_ablation": {
            "knn_only": f_modes_u,
            "sga_candA_12bit": f_modes_a,
            "sga_candB_48bit": f_modes_b,
            "random_control_12bit": f_modes_ra,
            "random_control_48bit": f_modes_rb,
        },
        "validation_model_selection_audit": validation_model_selection_audit,
        "partition_provenance_audit": partition_provenance_audit,
        "provenance": {
            "franchise_selected_on_validation": best_fr_cand,
            "identity_selected_on_validation": best_id_cand,
            "calibration_note": "Strictly validation-calibrated on unseen-identity validation splits (240 clean + 240 moderate + 120 hard + 60 MTG M21 + 80 NonCard val); zero test or 5-dev-photo leakage.",
            "lecture_references_verified": [
                "references/12_Optimasi_AG_part1_2025-TELU.pdf",
                "references/13_Optimasi_AG_case 1_2025-TELU.pdf",
                "references/13_Optimasi_AG_case 2_2025-TELU.pdf",
                "references/14_Optimasi_part3_2025-TELU.pdf",
            ],
        },
    }
    write_json(V22_DIR / "locked_config_v2_2_sga.json", locked_v22)

    # =========================================================================
    # STAGE 4: HISTORICAL v2/v2.1 BENCHMARK / REGRESSION EVALUATION (ALL 5 MODELS)
    # =========================================================================
    print("\n=== STAGE 4: HISTORICAL v2/v2.1 BENCHMARK EVALUATION (ALL 5 EQUIVALENT-CONDITION MODELS) ===", flush=True)
    pipe_knn = CardMatchPipelineV21(fr_idx_u, id_idx_u, f_cfg_u, i_cfg_u, illumination_mode="none", routing_mode="franchise_first", model_tag="CardMatch-v2.2-KNN-Only")
    pipe_a = CardMatchPipelineV21(fr_idx_a, id_idx_a, f_cfg_a, i_cfg_a, illumination_mode="none", routing_mode="franchise_first", model_tag="CardMatch-v2.2-SGA-12bit")
    pipe_b = CardMatchPipelineV21(fr_idx_b, id_idx_b, f_cfg_b, i_cfg_b, illumination_mode="none", routing_mode="franchise_first", model_tag="CardMatch-v2.2-SGA-48bit")
    pipe_prim = CardMatchPipelineV21(prim_fr_idx, prim_id_idx, prim_f_cfg, prim_i_cfg, illumination_mode="none", routing_mode="franchise_first", model_tag=f"CardMatch-v2.2-SGA-Primary ({primary_variant_name})")
    pipe_ra = CardMatchPipelineV21(fr_idx_ra, id_idx_ra, f_cfg_ra, i_cfg_ra, illumination_mode="none", routing_mode="franchise_first", model_tag="CardMatch-v2.2-Random-Control-12bit")
    pipe_rb = CardMatchPipelineV21(fr_idx_rb, id_idx_rb, f_cfg_rb, i_cfg_rb, illumination_mode="none", routing_mode="franchise_first", model_tag="CardMatch-v2.2-Random-Control-48bit")

    tc = np.load(eval_cache_info["historical_benchmark_path"])
    tk_mod_x, tk_mod_u = tc["tk_mod_x"], tc["tk_mod_u"]
    tk_mild_x, tk_hard_x, tk_rot_x, hp_x = tc["tk_mild_x"], tc["tk_hard_x"], tc["tk_rot_x"], tc["hp_x"]
    tu_photo_x, tu_photo_u = tc["tu_photo_x"], tc["tu_photo_u"]
    mtg_test_x, mtg_test_u = tc["mtg_test_x"], tc["mtg_test_u"]
    nc_test_x, nc_test_u = tc["nc_test_x"], tc["nc_test_u"]
    deg_test_x, deg_test_u = tc["deg_test_x"], tc["deg_test_u"]
    tu_clean_x = x_v2[test_unknown_idx]

    tk_mod_locs = [_stub_loc(bool(u)) for u in tk_mod_u]
    tu_photo_locs = [_stub_loc(bool(u)) for u in tu_photo_u]
    mtg_test_locs = [_stub_loc(bool(u)) for u in mtg_test_u]
    nc_test_locs = [_stub_loc(bool(u)) for u in nc_test_u]
    deg_test_locs = [_stub_loc(bool(u)) for u in deg_test_u]

    rot_idx = [i for i in test_known_idx if all_games[i] == "pokemon"][:60] + [i for i in test_known_idx if all_games[i] == "yugioh"][:60]
    hp_idx = eval_cache_info["hard_pairs_indices"]
    x_fr_te_clean = x_v2[fr_test_idx]
    y_fr_te_clean = [all_games[i] for i in fr_test_idx]

    # Protocol A Franchise raw classification (equivalent conditions across all 5 models)
    proto_a = {}
    for mname, f_idx in (
        ("v2_2_knn_only", fr_idx_u),
        ("v2_2_sga_candA_12bit", fr_idx_a),
        ("v2_2_sga_candB_48bit", fr_idx_b),
        ("v2_2_sga_primary", prim_fr_idx),
        ("v2_2_random_control_12bit", fr_idx_ra),
        ("v2_2_random_control_48bit", fr_idx_rb),
    ):
        d_cl = query_franchise_diagnostics_v2_1(f_idx, x_fr_te_clean, k_override=5)
        d_ph = query_franchise_diagnostics_v2_1(f_idx, tu_photo_x, k_override=5)
        proto_a[mname] = {
            "active_dims": int(len(f_idx.active_cols)),
            "dim_reduction_pct": round(100.0 * (1.0 - len(f_idx.active_cols) / float(TOTAL_DIM_V2)), 2),
            "clean_6220": compute_franchise_metrics(y_fr_te_clean, [d.predicted_label for d in d_cl]),
            "unseen_photo_120": compute_franchise_metrics([all_games[i] for i in test_unknown_idx[:120]], [d.predicted_label for d in d_ph]),
        }
    proto_a["v2_2_binary_random_control"] = proto_a["v2_2_random_control_12bit"]
    print("  Protocol A Clean 6,220 Macro-F1:", {k: v["clean_6220"]["macro_f1"] for k, v in proto_a.items() if k != "v2_2_binary_random_control"}, flush=True)

    # Protocol B/E Identity raw retrieval (equivalent conditions across all 5 models)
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
        for mname, i_idx in (
            ("v2_2_knn_only", id_idx_u),
            ("v2_2_sga_candA_12bit", id_idx_a),
            ("v2_2_sga_candB_48bit", id_idx_b),
            ("v2_2_sga_primary", prim_id_idx),
            ("v2_2_random_control_12bit", id_idx_ra),
            ("v2_2_random_control_48bit", id_idx_rb),
        ):
            diags = i_idx.predict_with_diagnostics(qx, top_k_return=5)
            proto_be[sname][mname] = compute_retrieval_metrics([d.top_labels for d in diags], truth)
        proto_be[sname]["v2_2_binary_random_control"] = proto_be[sname]["v2_2_random_control_12bit"]
        print(
            f"  Protocol B/E [{sname:<13}]: KNN={proto_be[sname]['v2_2_knn_only']['overall']['top1']:.4f} | "
            f"SGA-12b={proto_be[sname]['v2_2_sga_candA_12bit']['overall']['top1']:.4f} | "
            f"SGA-48b={proto_be[sname]['v2_2_sga_candB_48bit']['overall']['top1']:.4f} | "
            f"Rnd-12b={proto_be[sname]['v2_2_random_control_12bit']['overall']['top1']:.4f} | "
            f"Rnd-48b={proto_be[sname]['v2_2_random_control_48bit']['overall']['top1']:.4f}",
            flush=True,
        )

    # 7-Scenario End-to-End Open-Set Evaluation (Historical Benchmark Partitions)
    def _eval_e2e(pipe: CardMatchPipelineV21) -> dict[str, Any]:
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

    e2e_results = {
        "v2_2_knn_only": _eval_e2e(pipe_knn),
        "v2_2_sga_candA_12bit": _eval_e2e(pipe_a),
        "v2_2_sga_candB_48bit": _eval_e2e(pipe_b),
        "v2_2_sga_primary": _eval_e2e(pipe_prim),
        "v2_2_random_control_12bit": _eval_e2e(pipe_ra),
        "v2_2_random_control_48bit": _eval_e2e(pipe_rb),
    }
    e2e_results["v2_2_binary_random_control"] = e2e_results["v2_2_random_control_12bit"]
    for mname in ("v2_2_knn_only", "v2_2_sga_candA_12bit", "v2_2_sga_candB_48bit", "v2_2_random_control_12bit", "v2_2_random_control_48bit"):
        er = e2e_results[mname]
        print(
            f"  [E2E HistBench] {mname:<27} | Known={er['known_photos']['all']['e2e_both_correct']:.1%} "
            f"(WrongID={er['known_photos']['all']['identity_wrong_accept']:.1%}) | "
            f"UnkClean={er['unknown_real_clean']['e2e_correct_franchise_and_unknown_id']:.1%} | "
            f"UnkPhoto={er['unknown_real_photo']['e2e_correct_franchise_and_unknown_id']:.1%} | "
            f"MTG_Rej={er['unsupported_mtg_real']['franchise_rejected_not_accepted']:.1%} | "
            f"NC_Rej={er['noncard_real_photos']['franchise_rejected']:.1%}",
            flush=True,
        )

    # =========================================================================
    # CPU & GPU NEAREST-NEIGHBOR SPEEDUP BENCHMARK (ALL 5 MODELS)
    # =========================================================================
    print("\n=== CPU & GPU NEAREST-NEIGHBOR SPEEDUP BENCHMARK ===", flush=True)
    bench_q = tk_mod_x[:64]
    speed_bench: dict[str, Any] = {}
    for dev in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        speed_bench[dev] = {}
        for task_name, x_ref, y_ref, w_knn, w_a, w_b, w_p, w_ra, w_rb, k_use in (
            ("franchise_23k", x_fr_tr, y_fr_tr, UNIFORM_GROUP_WEIGHTS, fr_win_a["weights"], fr_win_b["weights"], prim_fr_w["weights"], fr_win_ra["weights"], fr_win_rb["weights"], 5),
            ("identity_35k", x_cat, y_cat, UNIFORM_GROUP_WEIGHTS, id_win_a["weights"], id_win_b["weights"], prim_id_w["weights"], id_win_ra["weights"], id_win_rb["weights"], 1),
        ):
            t_map: dict[str, Any] = {}
            for mlabel, w_vec in (
                ("knn_922d", w_knn), ("sga_12bit", w_a), ("sga_48bit", w_b),
                ("sga_primary", w_p), ("rnd_12bit", w_ra), ("rnd_48bit", w_rb),
            ):
                idx_b = WeightedKNNIndex(x_ref, y_ref, metric="group_weighted_l2", group_weights=w_vec, k=k_use, voting="distance", device=dev)
                idx_b.search(bench_q[:4], top_k=5)
                if dev == "cuda":
                    torch.cuda.synchronize()
                ts = perf_counter()
                idx_b.search(bench_q, top_k=5)
                if dev == "cuda":
                    torch.cuda.synchronize()
                ms_per_q = (perf_counter() - ts) * 1000.0 / len(bench_q)
                t_map[mlabel] = {"active_dims": int(len(idx_b.active_cols)), "ms_per_query": round(ms_per_q, 3)}
            base_ms = t_map["knn_922d"]["ms_per_query"]
            for mlabel in ("sga_12bit", "sga_48bit", "sga_primary", "rnd_12bit", "rnd_48bit"):
                t_map[mlabel]["speedup_vs_922d"] = round(base_ms / max(1e-6, t_map[mlabel]["ms_per_query"]), 2)
            speed_bench[dev][task_name] = t_map
            print(f"  [{dev.upper()}] {task_name}: {t_map}", flush=True)

    # =========================================================================
    # SEPARATED 5-PHOTO DEVELOPMENT DIAGNOSTICS (STRICTLY NOT FINAL TEST!)
    # =========================================================================
    print("\n=== SEPARATED 5-PHOTO DEVELOPMENT DIAGNOSTICS (4 PREPROC MODES, NOT FINAL TEST!) ===", flush=True)
    diag5_reg = []
    for cname, fn, gt_pts, exact_in, art_set in DIAG5_CASES:
        rgb = to_rgb_array(Image.open(PHOTOS_DIR / fn))
        h, w = rgb.shape[:2]
        gt = np.array(gt_pts, dtype=np.float32)
        full_q = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)

        def _pack(o: Any) -> dict[str, Any]:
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

        rec_modes: dict[str, Any] = {}
        for mode_label, loc_m, mc in (
            ("auto_v2", "auto_v2", None),
            ("full_image", "full_image", None),
            ("manual_gt", "manual_corners", gt_pts),
            ("auto_v2_1", "auto_v2_1", None),
        ):
            rec_modes[mode_label] = {
                "knn_only": _pack(pipe_knn.predict_image(rgb, top_k=5, manual_corners=mc, localization_mode=loc_m)),
                "sga_primary": _pack(pipe_prim.predict_image(rgb, top_k=5, manual_corners=mc, localization_mode=loc_m)),
                "sga_12bit": _pack(pipe_a.predict_image(rgb, top_k=5, manual_corners=mc, localization_mode=loc_m)),
                "sga_48bit": _pack(pipe_b.predict_image(rgb, top_k=5, manual_corners=mc, localization_mode=loc_m)),
                "rnd_12bit": _pack(pipe_ra.predict_image(rgb, top_k=5, manual_corners=mc, localization_mode=loc_m)),
                "rnd_48bit": _pack(pipe_rb.predict_image(rgb, top_k=5, manual_corners=mc, localization_mode=loc_m)),
            }

        diag5_reg.append({"case": cname, "exact_printing_in_idx": exact_in, "modes": rec_modes})
        sp = rec_modes["auto_v2_1"]["sga_primary"]
        kp = rec_modes["auto_v2_1"]["knn_only"]
        print(
            f"  {cname:<21} | IoU={sp['iou']:.3f} | "
            f"SGA: fr={sp['fr_label']:<11}({sp['fr_tier']:<21} d={sp['fr_d_win']:.3f} r={sp['fr_ratio']:.3f}) "
            f"id={sp['id_status']:<16} top1={str(sp['diag_top1'])[:25]} art_rk={sp['art_rank_in_top5']} | "
            f"KNN: fr={kp['fr_label']:<11} art_rk={kp['art_rank_in_top5']}",
            flush=True,
        )

        # Render updated side-by-side interactive demo PNG for each diagnostic photo
        slug = cname.split("_", 1)[1].lower().split("_")[0]
        render_demo_comparison_sga(
            rgb, cat_dir, pipe_knn, pipe_prim, sga_config_spec=spec_primary,
            title=f"CardMatch v2.2 SGA (Dev Diagnostic) — {cname}", localization_mode="auto_v2_1",
            save_path=FIG_DIR / f"demo_v2_2_sga_{slug}.png", show_plot=False,
        )

    # =========================================================================
    # STAGE 5: GENERATE FIGURES, TEACHING TRACES & SAVE MASTER RESULTS
    # =========================================================================
    _plot_convergence(
        fr_sga_a, fr_sga_b, fr_rnd_a, fr_rnd_b,
        id_sga_a, id_sga_b, id_rnd_a, id_rnd_b,
        FIG_DIR / "sga_convergence_franchise_and_identity.png",
    )
    _plot_weights_comparison(
        v21_cfg["ga_knn"]["franchise"]["weights"], fr_win_a["weights"], fr_win_b["weights"],
        v21_cfg["ga_knn"]["identity"]["weights"], id_win_a["weights"], id_win_b["weights"],
        FIG_DIR / "sga_decoded_weights_comparison.png",
    )

    # Reproducibly synchronize real Generation-1 teaching traces directly from completed checkpoints!
    ck_fr_a = read_json(CKPT_DIR / "sga_franchise_candA_12bit_ckpt.json")
    ck_fr_b = read_json(CKPT_DIR / "sga_franchise_candB_48bit_ckpt.json")
    ck_id_a = read_json(CKPT_DIR / "sga_identity_candA_12bit_ckpt.json")
    teaching_traces = {
        "franchise_candA_12bit_seed33": ck_fr_a["generation_1_traces"]["33"],
        "identity_candA_12bit_seed33": ck_id_a["generation_1_traces"]["33"],
        "franchise_candB_48bit_seed11": ck_fr_b["generation_1_traces"]["11"],
    }
    write_json(V22_DIR / "sga_teaching_traces.json", teaching_traces)
    _plot_roulette_wheel_gen1(teaching_traces["franchise_candA_12bit_seed33"], FIG_DIR / "sga_roulette_wheel_gen1_franchise.png", "Franchise SGA (seed=33)")
    _plot_roulette_wheel_gen1(teaching_traces["identity_candA_12bit_seed33"], FIG_DIR / "sga_roulette_wheel_gen1_identity.png", "Identity SGA (seed=33)")

    # Summary comparative bar chart across Historical v2/v2.1 Benchmark Partitions (all 5 equivalent v2.2 models!)
    fig, ax = plt.subplots(figsize=(13.0, 5.4), layout="constrained")
    v21_master = read_json(STORE_DIR / "v2_1" / "master_results_v2_1.json")
    v2_master = read_json(STORE_DIR / "experiments_v2" / "master_results_summary.json")
    metrics_labels = [
        "Proto A\nClean F1",
        "ID Mod\nTop-1",
        "E2E Known\nMod Photo",
        "E2E Uncat\nPhoto",
        "MTG DMU\nReject",
        "Non-Card\nReject",
    ]
    series = {
        "v2.1 Adv GA (hist.)": [
            v21_master["untouched_final_test"]["protocol_a_franchise"]["v2_1_ga_knn"]["clean_6220"]["macro_f1"],
            v21_master["untouched_final_test"]["protocol_be_identity"]["moderate"]["v2_1_ga_knn"]["overall"]["top1"],
            v21_master["untouched_final_test"]["e2e_v2_1_ga_knn"]["known_photos"]["all"]["e2e_both_correct"],
            v21_master["untouched_final_test"]["e2e_v2_1_ga_knn"]["unknown_real_photo"]["e2e_correct_franchise_and_unknown_id"],
            v21_master["untouched_final_test"]["e2e_v2_1_ga_knn"]["unsupported_mtg_real"]["franchise_rejected_not_accepted"],
            v21_master["untouched_final_test"]["e2e_v2_1_ga_knn"]["noncard_real_photos"]["franchise_rejected"],
        ],
        "v2.2 KNN-Only (922d)": [
            proto_a["v2_2_knn_only"]["clean_6220"]["macro_f1"],
            proto_be["moderate"]["v2_2_knn_only"]["overall"]["top1"],
            e2e_results["v2_2_knn_only"]["known_photos"]["all"]["e2e_both_correct"],
            e2e_results["v2_2_knn_only"]["unknown_real_photo"]["e2e_correct_franchise_and_unknown_id"],
            e2e_results["v2_2_knn_only"]["unsupported_mtg_real"]["franchise_rejected_not_accepted"],
            e2e_results["v2_2_knn_only"]["noncard_real_photos"]["franchise_rejected"],
        ],
        "v2.2 SGA 12-bit (PRIMARY)": [
            proto_a["v2_2_sga_candA_12bit"]["clean_6220"]["macro_f1"],
            proto_be["moderate"]["v2_2_sga_candA_12bit"]["overall"]["top1"],
            e2e_results["v2_2_sga_candA_12bit"]["known_photos"]["all"]["e2e_both_correct"],
            e2e_results["v2_2_sga_candA_12bit"]["unknown_real_photo"]["e2e_correct_franchise_and_unknown_id"],
            e2e_results["v2_2_sga_candA_12bit"]["unsupported_mtg_real"]["franchise_rejected_not_accepted"],
            e2e_results["v2_2_sga_candA_12bit"]["noncard_real_photos"]["franchise_rejected"],
        ],
        "v2.2 SGA 48-bit (Cand B)": [
            proto_a["v2_2_sga_candB_48bit"]["clean_6220"]["macro_f1"],
            proto_be["moderate"]["v2_2_sga_candB_48bit"]["overall"]["top1"],
            e2e_results["v2_2_sga_candB_48bit"]["known_photos"]["all"]["e2e_both_correct"],
            e2e_results["v2_2_sga_candB_48bit"]["unknown_real_photo"]["e2e_correct_franchise_and_unknown_id"],
            e2e_results["v2_2_sga_candB_48bit"]["unsupported_mtg_real"]["franchise_rejected_not_accepted"],
            e2e_results["v2_2_sga_candB_48bit"]["noncard_real_photos"]["franchise_rejected"],
        ],
        "v2.2 Rnd Ctrl 12-bit": [
            proto_a["v2_2_random_control_12bit"]["clean_6220"]["macro_f1"],
            proto_be["moderate"]["v2_2_random_control_12bit"]["overall"]["top1"],
            e2e_results["v2_2_random_control_12bit"]["known_photos"]["all"]["e2e_both_correct"],
            e2e_results["v2_2_random_control_12bit"]["unknown_real_photo"]["e2e_correct_franchise_and_unknown_id"],
            e2e_results["v2_2_random_control_12bit"]["unsupported_mtg_real"]["franchise_rejected_not_accepted"],
            e2e_results["v2_2_random_control_12bit"]["noncard_real_photos"]["franchise_rejected"],
        ],
        "v2.2 Rnd Ctrl 48-bit": [
            proto_a["v2_2_random_control_48bit"]["clean_6220"]["macro_f1"],
            proto_be["moderate"]["v2_2_random_control_48bit"]["overall"]["top1"],
            e2e_results["v2_2_random_control_48bit"]["known_photos"]["all"]["e2e_both_correct"],
            e2e_results["v2_2_random_control_48bit"]["unknown_real_photo"]["e2e_correct_franchise_and_unknown_id"],
            e2e_results["v2_2_random_control_48bit"]["unsupported_mtg_real"]["franchise_rejected_not_accepted"],
            e2e_results["v2_2_random_control_48bit"]["noncard_real_photos"]["franchise_rejected"],
        ],
    }
    x = np.arange(len(metrics_labels))
    bw = 0.13
    colors = ["#78909c", "#f4b400", "#1a73e8", "#0b8043", "#7b1fa2", "#e65100"]
    n_s = len(series)
    for idx_s, ((sname, vals), col) in enumerate(zip(series.items(), colors)):
        ax.bar(x + (idx_s - (n_s - 1) / 2.0) * bw, vals, width=bw, label=sname, color=col)
    ax.set_xticks(x); ax.set_xticklabels(metrics_labels, fontsize=9)
    ax.set_ylim(0.55, 1.05)
    ax.set_ylabel("Historical Benchmark Score")
    ax.set_title("CardMatch v2.2 Historical v2/v2.1 Benchmark Comparison (Equivalent Conditions; Not Untouched Final Test)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3, loc="lower right")
    fig.savefig(FIG_DIR / "sga_historical_benchmark_comparison.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Remove old misleadingly named figure if present
    old_fig = FIG_DIR / "sga_untouched_test_comparison.png"
    if old_fig.is_file():
        old_fig.unlink()

    # Save readable Markdown Generation-1 Trace summary (matching sga_teaching_traces.json seed=33)
    trace_md_parts = [
        format_sga_generation_trace_markdown(teaching_traces["franchise_candA_12bit_seed33"], max_rows=None),
        "\n---\n" + format_sga_generation_trace_markdown(teaching_traces["identity_candA_12bit_seed33"], max_rows=None),
    ]
    (V22_DIR / "sga_recorded_gen1_trace.md").write_text("\n\n".join(trace_md_parts), encoding="utf-8")

    master_v22 = {
        "schema": "cardmatch_v2_2_sga_master_results",
        "version": "2.2.0",
        "eval_cache_verification": {
            "source": eval_cache_info["source"],
            "cache_fingerprint": eval_cache_info["cache_fingerprint"],
            "drive_cache_dir": f"artifacts/v2_2_sga/eval_caches/{eval_cache_info['cache_fingerprint']}",
            "status": eval_cache_info["manifest"]["status"],
            "files": eval_cache_info["manifest"]["files"],
        },
        "partition_provenance_audit": partition_provenance_audit,
        "validation_model_selection_audit": validation_model_selection_audit,
        "pilot_comparison": read_json(pilot_path),
        "franchise_sga_validation": fr_val_summary,
        "identity_sga_validation": id_val_summary,
        "locked_config_v2_2_sga": locked_v22,
        "historical_benchmark_evaluation": {
            "label": "Historical v2/v2.1 Benchmark & Regression Evaluation (NOT an untouched final test set)",
            "protocol_a_franchise": proto_a,
            "protocol_be_identity": proto_be,
            "e2e_open_set": e2e_results,
        },
        "latency_and_speedup_benchmark": speed_bench,
        "development_regression_5_photos_NOT_FINAL_TEST": diag5_reg,
    }
    write_json(V22_DIR / "master_results_v2_2_sga.json", master_v22)
    print("\n[CardMatch v2.2 SGA] COMPLETE -> artifacts/v2_2_sga/master_results_v2_2_sga.json!", flush=True)
    return master_v22


if __name__ == "__main__":
    run_sga_suite()
