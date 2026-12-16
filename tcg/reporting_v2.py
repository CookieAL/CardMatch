"""Perhitungan metrik evaluasi (Accuracy, Precision, Recall, F1, Top-1, Recall@K, MRR) dan confusion matrix."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .common import GAMES, write_csv, write_json
from .features_v2 import GROUP_NAMES, GROUP_SPECS


def compute_franchise_metrics(y_true: list[str] | np.ndarray, y_pred: list[str] | np.ndarray) -> dict[str, Any]:
    """Menghitung metrik klasifikasi Franchise (accuracy, macro & per-class precision/recall/F1, confusion matrix).

    Input:
      - y_true: daftar label ground truth ("pokemon" atau "yugioh").
      - y_pred: daftar label hasil prediksi model.

    Output:
      Dictionary berisi jumlah sampel, akurasi, macro precision/recall/F1, rincian per game,
      dan matriks kebingungan (confusion matrix) dengan urutan label konsisten dari `GAMES`.
    """
    yt = np.asarray(y_true, dtype=object)
    yp = np.asarray(y_pred, dtype=object)
    labels = list(GAMES)
    acc = float(np.mean(yt == yp))
    p, r, f1, sup = precision_recall_fscore_support(yt, yp, labels=labels, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=labels)
    per_game = {
        lbl: {
            "precision": round(float(p[i]), 5),
            "recall": round(float(r[i]), 5),
            "f1": round(float(f1[i]), 5),
            "support": int(sup[i]),
        }
        for i, lbl in enumerate(labels)
    }
    return {
        "n_samples": int(len(yt)),
        "accuracy": round(acc, 5),
        "macro_precision": round(float(np.mean(p)), 5),
        "macro_recall": round(float(np.mean(r)), 5),
        "macro_f1": round(float(np.mean(f1)), 5),
        "per_game": per_game,
        "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
    }


def compute_retrieval_metrics(
    ranked_top_labels: list[list[str]],
    truth_labels: list[str],
) -> dict[str, Any]:
    """Menghitung metrik identity retrieval (Top-1, Recall@3, Recall@5, dan Mean Reciprocal Rank / MRR).

    Makna metrik:
      - Top-1: proporsi kartu yang jawaban benarnya langsung berada di peringkat #1.
      - Recall@K (K=3, 5): proporsi kartu yang jawaban benarnya muncul di dalam K kandidat teratas.
      - MRR: rata-rata dari 1/rank (1.0 bila #1, 0.5 bila #2, 0.33 bila #3, dst. hingga Top-5).
    """
    def _agg(sub_ranked: list[list[str]], sub_truth: list[str]) -> dict[str, Any]:
        n = len(sub_truth)
        if n == 0:
            return {"n": 0, "top1": 0.0, "recall_at_3": 0.0, "recall_at_5": 0.0, "mrr": 0.0}
        t1 = r3 = r5 = 0
        mrr = 0.0
        for preds, gt in zip(sub_ranked, sub_truth):
            if preds and preds[0] == gt:
                t1 += 1
            if gt in preds[:3]:
                r3 += 1
            if gt in preds[:5]:
                r5 += 1
                mrr += 1.0 / (preds[:5].index(gt) + 1)
        return {
            "n": n,
            "top1": round(t1 / n, 5),
            "recall_at_3": round(r3 / n, 5),
            "recall_at_5": round(r5 / n, 5),
            "mrr": round(mrr / n, 5),
        }

    overall = _agg(ranked_top_labels, truth_labels)
    per_game = {}
    for g in GAMES:
        idx = [i for i, t in enumerate(truth_labels) if t.startswith(g + "::")]
        per_game[g] = _agg([ranked_top_labels[i] for i in idx], [truth_labels[i] for i in idx])
    return {"overall": overall, "per_game": per_game}


def plot_ga_convergence_with_control(
    ga_result: dict[str, Any],
    random_result: dict[str, Any],
    uniform_fitness: float,
    title: str,
    save_path: Path,
) -> None:
    """Plot multi-seed GA convergence curve vs uniform baseline and matched random-search control."""
    history = ga_result["history"]
    seeds = sorted({int(r["seed"]) for r in history})
    gens = sorted({int(r["generation"]) for r in history})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), layout="constrained")
    mat = np.zeros((len(seeds), len(gens)), dtype=np.float64)
    for si, sd in enumerate(seeds):
        h = [r for r in history if int(r["seed"]) == sd]
        ys = [float(r["fitness"]) for r in h]
        mat[si, :len(ys)] = ys
        ax1.plot(gens[:len(ys)], ys, alpha=0.55, linewidth=1.3, label=f"GA seed {sd}")

    mean_y = mat.mean(axis=0)
    std_y = mat.std(axis=0)
    ax1.plot(gens, mean_y, color="#111111", linewidth=2.4, label="GA Mean (best-so-far)")
    ax1.fill_between(gens, mean_y - std_y, mean_y + std_y, color="#1f77b4", alpha=0.14)
    ax1.axhline(uniform_fitness, color="#d62728", linestyle="--", linewidth=1.5, label=f"Uniform KNN ({uniform_fitness:.4f})")
    rnd_best = float(random_result["winner"]["fitness"])
    rnd_mean = float(np.mean([r["fitness"] for r in random_result["finalists"]]))
    ax1.axhline(rnd_mean, color="#2ca02c", linestyle=":", linewidth=1.8, label=f"Matched Random Mean ({rnd_mean:.4f})")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Validation Fitness")
    ax1.set_title("GA Convergence vs. Controls", fontsize=10.5)
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(alpha=0.25)

    # Active feature dimensions over generations
    dim_mat = np.zeros((len(seeds), len(gens)), dtype=np.float64)
    for si, sd in enumerate(seeds):
        h = [r for r in history if int(r["seed"]) == sd]
        ds = [int(r["active_dims"]) for r in h]
        dim_mat[si, :len(ds)] = ds
        ax2.plot(gens[:len(ds)], ds, alpha=0.5, linewidth=1.2, label=f"Seed {sd}")
    ax2.plot(gens, dim_mat.mean(axis=0), color="#ff7f0e", linewidth=2.3, label="Mean Active Dims")
    ax2.axhline(922, color="#777777", linestyle="--", linewidth=1.2, label="Full 12-Group Dim (922)")
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Active Feature Dimensions")
    ax2.set_title("Active Feature Dimensions Evolution", fontsize=10.5)
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.25)
    fig.suptitle(title, fontsize=12, fontweight="bold")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_franchise_confusion_matrix(cm_dict: dict[str, Any], title: str, save_path: Path) -> None:
    """Membuat gambar confusion matrix 2x2 (Pokemon vs Yu-Gi-Oh!) lengkap dengan jumlah dan persentase per baris."""
    labels = cm_dict["labels"]
    mat = np.asarray(cm_dict["matrix"], dtype=int)
    fig, ax = plt.subplots(figsize=(5.0, 4.4), layout="constrained")
    im = ax.imshow(mat, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(labels)), [l.upper() for l in labels])
    ax.set_yticks(range(len(labels)), [l.upper() for l in labels])
    for (i, j), v in np.ndenumerate(mat):
        pct = 100.0 * v / max(1, mat[i].sum())
        ax.text(j, i, f"{v}\n({pct:.1f}%)", ha="center", va="center",
                color="white" if v > mat.max() * 0.5 else "black", fontweight="bold")
    ax.set_xlabel("Predicted Franchise")
    ax.set_ylabel("True Franchise")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_robustness_curves(
    severity_order: list[str],
    series: dict[str, list[float]],
    ylabel: str,
    title: str,
    save_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    markers = ["o", "s", "^", "D", "v", "P"]
    x = np.arange(len(severity_order))
    for i, (name, vals) in enumerate(series.items()):
        ax.plot(x, vals, marker=markers[i % len(markers)], linewidth=2.0, markersize=7, label=name)
        # Annotate distinct reference curves cleanly without overlapping text
        if i in (0, 1, 3):
            dy = 8 if i == 3 else (7 if i == 1 else 6)
            ax.annotate(f"{vals[0]:.1%}" if False else "", (0, 0))
            for xi, v in zip(x, vals):
                ax.annotate(f"{v:.1%}", (xi, v), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8.5, fontweight="bold" if i == 3 else "normal")
    ax.set_xticks(x, severity_order)
    ax.set_ylim(-0.02, 1.09)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(alpha=0.25)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_open_set_distributions(
    franchise_dists: dict[str, list[float]],
    franchise_thr: float,
    identity_d1: dict[str, list[float]],
    identity_thr: float,
    save_path: Path,
) -> None:
    """Plot Stage 1 (Franchise) and Stage 2 (Identity) open-set distance separation & thresholds."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), layout="constrained")
    for lbl, vals in franchise_dists.items():
        if vals:
            ax1.hist(vals, bins=28, alpha=0.55, density=True, label=f"{lbl} (n={len(vals)})")
    ax1.axvline(franchise_thr, color="#111111", linestyle="--", linewidth=2.0, label=f"Calibrated Thr={franchise_thr:.3f}")
    ax1.set_xlabel("Franchise Mean-k Distance")
    ax1.set_ylabel("Density")
    ax1.set_title("Stage 1 Open-Set Gate: Supported vs Unsupported & Non-Card")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.22)

    for lbl, vals in identity_d1.items():
        if vals:
            ax2.hist(vals, bins=28, alpha=0.55, density=True, label=f"{lbl} (n={len(vals)})")
    ax2.axvline(identity_thr, color="#111111", linestyle="--", linewidth=2.0, label=f"Calibrated Thr={identity_thr:.3f}")
    ax2.set_xlabel("Nearest Catalog Identity Distance (d1)")
    ax2.set_ylabel("Density")
    ax2.set_title("Stage 2 Open-Set Gate: Known Catalog vs Uncatalogued Cards")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.22)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=140)
    plt.close(fig)
