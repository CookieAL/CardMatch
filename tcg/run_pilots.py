"""Bounded real-card pilot studies for CardMatch (Pilots 1 & 2).

Pilot 1: Card localization & tight-scan preservation on real Pokemon & Yu-Gi-Oh! cards.
Pilot 2: Controlled reproduction of legacy 4x4 HSV failure + illumination normalization ablation +
         distance metric ablation + 12-group single-feature screening (both Franchise & Identity).

Runs in ~2 minutes on 2,000 real cards directly from local raw datasets so optimal preprocessing
and representation choices are empirically locked BEFORE full 35k feature extraction.
"""
from __future__ import annotations

import csv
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
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from .common import write_csv, write_json
from .features import extract as extract_legacy_hsv
from .features_v2 import CARD_H, CARD_W, GROUP_NAMES, GROUP_SPECS, extract_v2
from .knn_v2 import PrecomputedGroupDistances, UNIFORM_GROUP_WEIGHTS, WeightedKNNIndex
from .preprocess import draw_localization_debug, localize_card, normalize_illumination, preprocess_card
from .sources import IMAGES, pokemon_records
from .synthetic import polygon_iou, simulate_photo


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))


def sample_real_pilot_cards(raw_roots: dict[str, Path], n_per_game: int = 1000, seed: int = 2026) -> list[dict[str, Any]]:
    """Deterministically sample valid full-front real cards from both datasets (zero duplicates)."""
    rng = Random(seed)
    items: list[dict[str, Any]] = []

    # Pokemon
    p_root = raw_roots["pokemon"]
    p_files = sorted(p for p in p_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGES)
    p_recs = list(pokemon_records(p_root, p_files))
    rng.shuffle(p_recs)
    p_kept = 0
    for r in p_recs:
        if p_kept >= n_per_game:
            break
        p = p_root / r["source_path"]
        try:
            with Image.open(p) as im:
                w, h = im.size
            if w >= 120 and h >= 160 and 0.64 <= w / h <= 0.78:
                items.append({
                    "game": "pokemon",
                    "label": r["label"],
                    "card_name": r.get("card_name", ""),
                    "path": str(p),
                })
                p_kept += 1
        except Exception:
            continue

    # Yu-Gi-Oh!
    y_root = raw_roots["yugioh"]
    y_imgs = {p.stem: p for p in y_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGES}
    with (y_root / "all_ygo_cards.csv").open(encoding="utf-8-sig", newline="") as f:
        y_rows = list(csv.DictReader(f))
    rng.shuffle(y_rows)
    y_kept = 0
    for r in y_rows:
        if y_kept >= n_per_game:
            break
        cid = r["id"].strip()
        p = y_imgs.get(cid)
        if p is None:
            continue
        try:
            with Image.open(p) as im:
                w, h = im.size
            if w >= 120 and h >= 160 and 0.64 <= w / h <= 0.78:
                items.append({
                    "game": "yugioh",
                    "label": f"yugioh::{cid}",
                    "card_name": r.get("name", ""),
                    "path": str(p),
                })
                y_kept += 1
        except Exception:
            continue

    return items


def run_pilot1_localization(pilot_cards: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    """Pilot 1: Measure tight-scan preservation & photo localization IoU across severities."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pkm = [c for c in pilot_cards if c["game"] == "pokemon"]
    ygo = [c for c in pilot_cards if c["game"] == "yugioh"]
    sample_200 = pkm[:100] + ygo[:100]

    # 1A: Tightly cropped catalog scans (must NOT falsely crop inner artwork box!)
    tight_statuses: dict[str, int] = {}
    for c in sample_200:
        res = localize_card(_load_rgb(Path(c["path"])))
        tight_statuses[res.status] = tight_statuses.get(res.status, 0) + 1

    # 1B: Controlled synthetic photographed cards across mild / moderate / hard / rotated90
    sub_60 = pkm[:30] + ygo[:30]
    sev_reports: dict[str, Any] = {}
    vis_examples: list[tuple[str, np.ndarray, Any, float]] = []

    for sev_name, sev_key, extra_rot in [
        ("mild", "mild", 0.0),
        ("moderate", "moderate", 0.0),
        ("hard", "hard", 0.0),
        ("rotated_90deg", "mild", 90.0),
    ]:
        ious: list[float] = []
        statuses: dict[str, int] = {}
        rot_hits = 0
        for idx, c in enumerate(sub_60):
            rgb = _load_rgb(Path(c["path"]))
            sim = simulate_photo(rgb, seed=5000 + idx * 17 + len(sev_name), severity=sev_key, extra_rotate_deg=extra_rot)
            res = localize_card(sim.rgb)
            statuses[res.status] = statuses.get(res.status, 0) + 1
            if res.rotated_from_landscape:
                rot_hits += 1
            if res.corners is not None:
                iou = polygon_iou(res.corners, sim.gt_corners, sim.rgb.shape[:2])
            else:
                iou = 0.0
            ious.append(iou)
            if idx in (0, 30) and len(vis_examples) < 8:
                vis_examples.append((f"{sev_name} ({c['game']})", sim.rgb, res, iou))

        iou_arr = np.asarray(ious, dtype=np.float64)
        sev_reports[sev_name] = {
            "n_samples": len(sub_60),
            "statuses": statuses,
            "detected_rate": round(float(np.mean(iou_arr > 0.0)), 4),
            "iou_ge_070_rate": round(float(np.mean(iou_arr >= 0.70)), 4),
            "iou_ge_085_rate": round(float(np.mean(iou_arr >= 0.85)), 4),
            "mean_iou": round(float(np.mean(iou_arr)), 4),
            "median_iou": round(float(np.median(iou_arr)), 4),
            "landscape_rotated_count": rot_hits,
        }

    # Save diagnostic figure (input + corners vs normalized output)
    n_vis = len(vis_examples)
    fig, axes = plt.subplots(2, n_vis, figsize=(2.6 * n_vis, 6.2), layout="constrained")
    for col, (lbl, raw_sim, res, iou) in enumerate(vis_examples):
        axes[0, col].imshow(draw_localization_debug(raw_sim, res))
        axes[0, col].set_title(f"{lbl}\n{res.status}\nIoU={iou:.2f}", fontsize=8)
        axes[0, col].axis("off")
        axes[1, col].imshow(res.normalized_rgb)
        axes[1, col].set_title(f"Warped 160x224\nrot90={res.rotated_from_landscape}", fontsize=8)
        axes[1, col].axis("off")
    fig.savefig(out_dir / "pilot1_localization_diagnostics.png", dpi=130)
    plt.close(fig)

    report = {
        "tight_scan_200": {
            "statuses": tight_statuses,
            "preserved_rate": round(tight_statuses.get("already_cropped", 0) / len(sample_200), 4),
        },
        "synthetic_photo_localization": sev_reports,
    }
    write_json(out_dir / "pilot1_localization.json", report)
    return report


def run_pilot2_ablation(pilot_cards: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    """Pilot 2: Legacy failure reproduction + illumination, metric, and 12-group feature ablation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    pkm = [c for c in pilot_cards if c["game"] == "pokemon"]
    ygo = [c for c in pilot_cards if c["game"] == "yugioh"]

    # Split cleanly:
    # - Franchise train: 600 pkm + 600 ygo (1200 cards)
    # - Franchise val (unseen identities): 250 pkm + 250 ygo (500 cards)
    # - Identity retrieval catalog: ALL 2,000 cards (1000 pkm + 1000 ygo)
    # - Identity retrieval queries (Protocol E synthetic moderate photos): 100 pkm + 100 ygo (200 queries from catalog!)
    #   AND 200 cropped+lighting-only queries (to isolate lighting vs background failures!)
    n_p = len(pkm)
    n_fr_tr = min(600, int(n_p * 0.6))
    n_fr_val = min(250, n_p - n_fr_tr)
    n_id_q = min(100, n_fr_tr)
    fr_train_idx = list(range(0, n_fr_tr)) + list(range(n_p, n_p + n_fr_tr))
    fr_val_idx = list(range(n_fr_tr, n_fr_tr + n_fr_val)) + list(range(n_p + n_fr_tr, n_p + n_fr_tr + n_fr_val))
    id_query_idx = list(range(0, n_id_q)) + list(range(n_p, n_p + n_id_q))

    all_cards = pkm + ygo
    all_labels = [c["label"] for c in all_cards]
    all_games = [c["game"] for c in all_cards]

    print(f"[Pilot 2] Loading {len(all_cards)} real pilot cards...", flush=True)
    all_resized = [cv2.resize(_load_rgb(Path(c["path"])), (CARD_W, CARD_H), interpolation=cv2.INTER_AREA) for c in all_cards]

    # Generate deterministic synthetic moderate photo queries (with background+perspective+lighting+glare)
    # AND lighting-only cropped queries (no background, just camera white-balance/shadow/glare/JPEG!)
    print("[Pilot 2] Generating 200 controlled synthetic photo queries & 200 lighting-only queries...", flush=True)
    sim_photos = []
    sim_cropped_light = []
    for qi, ci in enumerate(id_query_idx):
        full_rgb = _load_rgb(Path(all_cards[ci]["path"]))
        sim_photos.append(simulate_photo(full_rgb, seed=9000 + qi, severity="moderate", include_background=True))
        sim_cropped_light.append(simulate_photo(full_rgb, seed=9500 + qi, severity="moderate", include_background=False))

    # Pre-localize all 200 simulated photos once (fair shared input for localization-enabled comparisons)
    loc_photos = [localize_card(sp.rgb) for sp in sim_photos]
    q_truth_labels = [all_labels[ci] for ci in id_query_idx]
    q_truth_games = [all_games[ci] for ci in id_query_idx]

    # Also build synthetic moderate photos of unseen franchise-val cards (tests franchise robustness to real photos!)
    n_fr_ph = min(100, n_fr_val)
    fr_val_photo_idx = list(range(n_fr_tr, n_fr_tr + n_fr_ph)) + list(range(n_p + n_fr_tr, n_p + n_fr_tr + n_fr_ph))
    fr_val_photos = [
        localize_card(simulate_photo(_load_rgb(Path(all_cards[ci]["path"])), seed=12000 + qi, severity="moderate", include_background=True).rgb)
        for qi, ci in enumerate(fr_val_photo_idx)
    ]
    fr_val_photo_games = [all_games[ci] for ci in fr_val_photo_idx]

    # --- PART A: Controlled Reproduction of Legacy 4x4 HSV Failure ---
    print("[Pilot 2A] Evaluating Legacy 4x4 HSV baseline variants...", flush=True)
    x_leg_ref = np.stack([extract_legacy_hsv(Image.fromarray(img)).astype(np.float32) for img in all_resized])
    scaler_leg = StandardScaler().fit(x_leg_ref)
    x_leg_ref_std = scaler_leg.transform(x_leg_ref).astype(np.float32)

    # Also Root-L2 (Hellinger) version of legacy 256-dim HSV (without StandardScaler noise explosion!)
    x_leg_ref_hell = np.sqrt(np.maximum(x_leg_ref, 0.0))
    x_leg_ref_hell /= (np.linalg.norm(x_leg_ref_hell, axis=1, keepdims=True) + 1e-8)

    def _eval_id_retrieval(ref_x: np.ndarray, q_x: np.ndarray, metric: str = "euclidean") -> dict[str, float]:
        idx = WeightedKNNIndex(ref_x, all_labels, metric=metric, k=1)
        diags = idx.predict_with_diagnostics(q_x, top_k_return=5)
        top1 = np.mean([d.top_labels[0] == t for d, t in zip(diags, q_truth_labels)])
        r5 = np.mean([t in d.top_labels[:5] for d, t in zip(diags, q_truth_labels)])
        mrr = np.mean([1.0 / (d.top_labels[:5].index(t) + 1) if t in d.top_labels[:5] else 0.0 for d, t in zip(diags, q_truth_labels)])
        fr_from_id = np.mean([d.top_labels[0].split("::")[0] == g for d, g in zip(diags, q_truth_games)])
        return {
            "top1": round(float(top1), 4),
            "recall_at_5": round(float(r5), 4),
            "mrr": round(float(mrr), 4),
            "implied_franchise_acc": round(float(fr_from_id), 4),
        }

    q_leg_raw_photo = np.stack([extract_legacy_hsv(Image.fromarray(sp.rgb)).astype(np.float32) for sp in sim_photos])
    q_leg_loc_photo = np.stack([extract_legacy_hsv(Image.fromarray(lp.normalized_rgb)).astype(np.float32) for lp in loc_photos])
    q_leg_crop_light = np.stack([extract_legacy_hsv(Image.fromarray(sc.rgb)).astype(np.float32) for sc in sim_cropped_light])
    q_leg_self = x_leg_ref[id_query_idx]

    q_leg_loc_hell = np.sqrt(np.maximum(q_leg_loc_photo, 0.0))
    q_leg_loc_hell /= (np.linalg.norm(q_leg_loc_hell, axis=1, keepdims=True) + 1e-8)

    legacy_repro = {
        "legacy_self_match_smoke_test": _eval_id_retrieval(x_leg_ref_std, scaler_leg.transform(q_leg_self)),
        "legacy_hsv_std_raw_photo_no_loc": _eval_id_retrieval(x_leg_ref_std, scaler_leg.transform(q_leg_raw_photo)),
        "legacy_hsv_std_cropped_lighting_only": _eval_id_retrieval(x_leg_ref_std, scaler_leg.transform(q_leg_crop_light)),
        "legacy_hsv_std_with_localization": _eval_id_retrieval(x_leg_ref_std, scaler_leg.transform(q_leg_loc_photo)),
        "legacy_hsv_hellinger_no_std_with_loc": _eval_id_retrieval(x_leg_ref_hell, q_leg_loc_hell),
    }

    # Legacy franchise generalization on unseen clean identities (k=5 uniform)
    leg_fr_idx = WeightedKNNIndex(x_leg_ref_std[fr_train_idx], [all_games[i] for i in fr_train_idx], metric="euclidean", k=5, voting="uniform")
    leg_fr_preds = leg_fr_idx.predict(x_leg_ref_std[fr_val_idx])
    fr_val_truth = [all_games[i] for i in fr_val_idx]
    legacy_repro["legacy_franchise_unseen_clean_macro_f1"] = round(float(f1_score(fr_val_truth, leg_fr_preds, average="macro")), 4)
    q_fr_leg_photo = scaler_leg.transform(np.stack([extract_legacy_hsv(Image.fromarray(lp.normalized_rgb)).astype(np.float32) for lp in fr_val_photos]))
    leg_fr_photo_preds = leg_fr_idx.predict(q_fr_leg_photo)
    legacy_repro["legacy_franchise_unseen_photo_macro_f1"] = round(float(f1_score(fr_val_photo_games, leg_fr_photo_preds, average="macro")), 4)

    # --- PART B: CardMatch v2 Illumination Normalization Ablation ---
    print("[Pilot 2B] Ablating illumination normalization modes on CardMatch v2...", flush=True)
    illum_rows = []
    cached_v2_by_mode: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for mode in ("none", "gray_world", "clahe_l", "wb_clahe", "gray_world_clahe"):
        x_ref = np.stack([extract_v2(normalize_illumination(img, mode)) for img in all_resized])
        q_photo = np.stack([extract_v2(normalize_illumination(lp.normalized_rgb, mode)) for lp in loc_photos])
        q_crop = np.stack([extract_v2(normalize_illumination(cv2.resize(sc.rgb, (CARD_W, CARD_H)), mode)) for sc in sim_cropped_light])
        q_fr_ph = np.stack([extract_v2(normalize_illumination(lp.normalized_rgb, mode)) for lp in fr_val_photos])
        cached_v2_by_mode[mode] = (x_ref, q_photo, q_crop, q_fr_ph)

        id_ph = _eval_id_retrieval(x_ref, q_photo, metric="group_weighted_l2")
        id_cr = _eval_id_retrieval(x_ref, q_crop, metric="group_weighted_l2")

        fr_idx = WeightedKNNIndex(x_ref[fr_train_idx], [all_games[i] for i in fr_train_idx], metric="group_weighted_l2", k=5, voting="distance")
        fr_clean_f1 = float(f1_score(fr_val_truth, fr_idx.predict(x_ref[fr_val_idx]), average="macro"))
        fr_photo_f1 = float(f1_score(fr_val_photo_games, fr_idx.predict(q_fr_ph), average="macro"))

        illum_rows.append({
            "illumination_mode": mode,
            "id_photo_top1": id_ph["top1"],
            "id_photo_r5": id_ph["recall_at_5"],
            "id_photo_mrr": id_ph["mrr"],
            "id_cropped_light_top1": id_cr["top1"],
            "franchise_unseen_clean_f1": round(fr_clean_f1, 4),
            "franchise_unseen_photo_f1": round(fr_photo_f1, 4),
            "composite_pilot_score": round(0.45 * id_ph["top1"] + 0.20 * id_ph["mrr"] + 0.15 * fr_clean_f1 + 0.20 * fr_photo_f1, 4),
        })

    illum_rows.sort(key=lambda r: r["composite_pilot_score"], reverse=True)
    best_mode = illum_rows[0]["illumination_mode"]
    x_best, q_ph_best, q_cr_best, q_fr_ph_best = cached_v2_by_mode[best_mode]
    print(f"[Pilot 2B] Best illumination mode on pilot: {best_mode}", flush=True)

    # --- PART C: Distance Metric & k Ablation on Best Illumination Mode ---
    metric_rows = []
    for metric in ("group_weighted_l2", "euclidean", "cosine", "manhattan"):
        id_m = _eval_id_retrieval(x_best, q_ph_best, metric=metric)
        fr_idx = WeightedKNNIndex(x_best[fr_train_idx], [all_games[i] for i in fr_train_idx], metric=metric, k=5, voting="distance")
        fr_c = float(f1_score(fr_val_truth, fr_idx.predict(x_best[fr_val_idx]), average="macro"))
        fr_p = float(f1_score(fr_val_photo_games, fr_idx.predict(q_fr_ph_best), average="macro"))
        metric_rows.append({
            "metric": metric,
            "id_photo_top1": id_m["top1"],
            "id_photo_r5": id_m["recall_at_5"],
            "id_photo_mrr": id_m["mrr"],
            "franchise_unseen_clean_f1": round(fr_c, 4),
            "franchise_unseen_photo_f1": round(fr_p, 4),
        })

    # --- PART D: Single-Group Visual Feature Screening (All 12 Groups) ---
    print("[Pilot 2D] Screening all 12 individual visual feature groups...", flush=True)
    pgd_id = PrecomputedGroupDistances(x_best, all_labels, q_ph_best, q_truth_labels)
    pgd_fr_clean = PrecomputedGroupDistances(x_best[fr_train_idx], [all_games[i] for i in fr_train_idx], x_best[fr_val_idx], fr_val_truth)
    pgd_fr_photo = PrecomputedGroupDistances(x_best[fr_train_idx], [all_games[i] for i in fr_train_idx], q_fr_ph_best, fr_val_photo_games)

    group_rows = []
    # Uniform all-12 row first
    g_id_u = pgd_id.evaluate_retrieval(UNIFORM_GROUP_WEIGHTS)
    g_fc_u = pgd_fr_clean.evaluate_classification(UNIFORM_GROUP_WEIGHTS, k=5, voting="distance")
    g_fp_u = pgd_fr_photo.evaluate_classification(UNIFORM_GROUP_WEIGHTS, k=5, voting="distance")
    group_rows.append({
        "group": "ALL_12_UNIFORM", "zone": "all", "cue": "all", "dim": x_best.shape[1],
        "id_photo_top1": round(g_id_u["top1"], 4), "id_photo_r5": round(g_id_u["recall_at_5"], 4),
        "id_photo_mrr": round(g_id_u["mrr"], 4),
        "franchise_clean_f1": round(g_fc_u["macro_f1"], 4),
        "franchise_photo_f1": round(g_fp_u["macro_f1"], 4),
    })
    for gi, spec in enumerate(GROUP_SPECS):
        w = np.zeros(len(GROUP_SPECS), dtype=np.float64)
        w[gi] = 1.0
        g_id = pgd_id.evaluate_retrieval(w)
        g_fc = pgd_fr_clean.evaluate_classification(w, k=5, voting="distance")
        g_fp = pgd_fr_photo.evaluate_classification(w, k=5, voting="distance")
        group_rows.append({
            "group": spec.name, "zone": spec.zone, "cue": spec.cue, "dim": spec.dim,
            "id_photo_top1": round(g_id["top1"], 4), "id_photo_r5": round(g_id["recall_at_5"], 4),
            "id_photo_mrr": round(g_id["mrr"], 4),
            "franchise_clean_f1": round(g_fc["macro_f1"], 4),
            "franchise_photo_f1": round(g_fp["macro_f1"], 4),
        })

    # Plot Pilot 2 Legacy Failure Reproduction & Redesign Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    bars_lbl = [
        "Legacy HSV+Std\n(Self-Match Smoke)",
        "Legacy HSV+Std\n(Raw Photo, No Loc)",
        "Legacy HSV+Std\n(Cropped + Lighting)",
        "Legacy HSV+Std\n(+ OpenCV Loc)",
        "Legacy HSV Hellinger\n(No Std + Loc)",
        f"CardMatch v2 (12-Grp)\n({best_mode} + Loc)",
    ]
    bars_top1 = [
        legacy_repro["legacy_self_match_smoke_test"]["top1"],
        legacy_repro["legacy_hsv_std_raw_photo_no_loc"]["top1"],
        legacy_repro["legacy_hsv_std_cropped_lighting_only"]["top1"],
        legacy_repro["legacy_hsv_std_with_localization"]["top1"],
        legacy_repro["legacy_hsv_hellinger_no_std_with_loc"]["top1"],
        illum_rows[0]["id_photo_top1"],
    ]
    colors = ["#888888", "#d62728", "#e377c2", "#ff7f0e", "#bcbd22", "#2ca02c"]
    ax1.barh(range(len(bars_lbl)), bars_top1, color=colors)
    ax1.set_yticks(range(len(bars_lbl)), bars_lbl, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.08)
    ax1.set_xlabel("Top-1 Identification Accuracy (200 Moderate Synthetic Photo Queries / 2000 Catalog)")
    ax1.set_title("Controlled Reproduction of Legacy Failure & Redesign Gains")
    for i, v in enumerate(bars_top1):
        ax1.text(v + 0.015, i, f"{v:.1%}", va="center", fontsize=8.5, fontweight="bold")
    ax1.grid(axis="x", alpha=0.25)

    # Right plot: 12 single groups comparing Franchise Photo F1 vs Identity Photo Top-1
    sg = group_rows[1:]
    y_pos = np.arange(len(sg))
    ax2.barh(y_pos - 0.18, [r["franchise_photo_f1"] for r in sg], height=0.36, label="Franchise (Unseen Photo F1)", color="#1f77b4")
    ax2.barh(y_pos + 0.18, [r["id_photo_top1"] for r in sg], height=0.36, label="Identity (Known Photo Top-1)", color="#ff7f0e")
    ax2.set_yticks(y_pos, [r["group"] for r in sg], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.08)
    ax2.set_xlabel("Validation Score")
    ax2.set_title("Single-Group Visual Cue Diagnostic (Franchise vs Identity)")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(axis="x", alpha=0.25)
    fig.savefig(out_dir / "pilot2_failure_repro_and_groups.png", dpi=135)
    plt.close(fig)

    write_csv(out_dir / "pilot2_illumination_ablation.csv", illum_rows, list(illum_rows[0].keys()))
    write_csv(out_dir / "pilot2_metric_ablation.csv", metric_rows, list(metric_rows[0].keys()))
    write_csv(out_dir / "pilot2_single_group_ablation.csv", group_rows, list(group_rows[0].keys()))

    summary = {
        "n_catalog_cards": len(all_cards),
        "n_id_queries_synthetic_moderate": len(id_query_idx),
        "n_franchise_train": len(fr_train_idx),
        "n_franchise_val_clean": len(fr_val_idx),
        "n_franchise_val_photo": len(fr_val_photo_idx),
        "selected_illumination_mode": best_mode,
        "legacy_failure_reproduction": legacy_repro,
        "illumination_ablation": illum_rows,
        "metric_ablation": metric_rows,
        "single_group_ablation": group_rows,
        "elapsed_seconds": round(perf_counter() - t0, 2),
    }
    write_json(out_dir / "pilot2_summary.json", summary)
    return summary


if __name__ == "__main__":
    raw_roots = {
        "pokemon": Path("/content/tcg-work/raw/pokemon/v9"),
        "yugioh": Path("/content/tcg-work/raw/yugioh/v2"),
    }
    out = Path("/content/drive/MyDrive/TCG_KNN_GA/artifacts/pilots")
    cards = sample_real_pilot_cards(raw_roots, n_per_game=600, seed=2026)
    print(f"Sampled {len(cards)} real pilot cards.")
    p1 = run_pilot1_localization(cards, out)
    print("PILOT 1:", json.dumps(p1, indent=2))
    p2 = run_pilot2_ablation(cards, out)
    print("PILOT 2 LEGACY REPRO:", json.dumps(p2["legacy_failure_reproduction"], indent=2))
    print("PILOT 2 ILLUM:", json.dumps(p2["illumination_ablation"], indent=2))
    print("PILOT 2 METRICS:", json.dumps(p2["metric_ablation"], indent=2))
