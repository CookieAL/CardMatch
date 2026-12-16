"""Gerbang Open-Set Rejection Tahap 1 Berbasis Validasi (2D hybrid_margin pada K=5).

Modul aditif yang menjaga `tcg/rejection.py` (CardMatch v2) tetap utuh secara checksum.

Perbaikan utama terhadap gerbang jarak 1D (K=1) pada CardMatch v2:
1. Ambang jarak per-franchise (class-conditional) yang dikalibrasi murni pada kartu validasi
   unseen-identity untuk mengatasi perbedaan kerapatan manifold Pokemon vs Yu-Gi-Oh!.
2. Konsensus multi-tetangga (K=5) berupa `vote_confidence` dan rasio franchise pesaing
   `competing_ratio = d_winner / d_runnerup` yang dihitung dari rata-rata jarak K tetangga
   terdekat pada masing-masing franchise.
3. Penerimaan 2 tingkat (`hybrid_margin`):
   - `core_manifold`: d_winner <= core_max_dist[pred] DAN vote_confidence >= min_vote_confidence.
   - `margin_verified_shift`: menerima foto kamera dengan pergeseran pencahayaan
     (core_max_dist < d_winner <= shift_max_dist) HANYA jika konsensus tetangga tinggi
     DAN `competing_ratio` rendah, sehingga kartu game lain seperti MTG (rasio ~0.90-1.02) tetap ditolak.
4. Status diagnostik non-terima `unconfirmed_franchise_candidate` (`accepted=False`) untuk kasus
   ambang tipis agar tetap transparan tanpa meloloskan identifikasi resmi Stage 2.

Catatan: jarak, rasio, dan fraksi suara di sini adalah metrik geometris KNN, bukan probabilitas terkalibrasi.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .knn_v2 import QueryDiagnostics, WeightedKNNIndex
from .preprocess import QualityReport
from .rejection import IdentityRejectionConfig, decide_identity


@dataclass
class FranchiseQueryDiagnosticsV21:
    predicted_label: str
    runner_up_label: str
    k_used: int
    mean_k_distance: float           # mean distance across top-k overall neighbors
    winner_mean_k_distance: float    # mean distance across top-k neighbors of predicted franchise
    runner_up_mean_k_distance: float # mean distance across top-k neighbors of competing franchise
    competing_ratio: float           # winner_mean_k_distance / runner_up_mean_k_distance
    competing_margin: float          # runner_up_mean_k_distance - winner_mean_k_distance
    vote_confidence: float           # fraction of (weighted) top-k votes for winner (NOT a probability)
    neighbor_counts: dict[str, int]
    class_scores: dict[str, float]


@dataclass
class FranchiseRejectionConfigV21:
    mode: str  # "global" | "class_conditional" | "hybrid_margin"
    k_neighbors: int
    voting: str
    class_balanced: bool
    global_max_dist: float
    per_franchise_core_max_dist: dict[str, float]
    per_franchise_shift_max_dist: dict[str, float]
    per_franchise_shift_max_ratio: dict[str, float]
    per_franchise_borderline_max_dist: dict[str, float]
    min_vote_confidence: float
    shift_min_vote_confidence: float
    borderline_max_ratio: float
    enable_unconfirmed_tier: bool = True
    calibration_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FranchiseRejectionConfigV21":
        return cls(**d)


def query_franchise_diagnostics_v2_1(
    franchise_index: WeightedKNNIndex,
    queries: np.ndarray,
    k_override: int | None = None,
    class_indices: dict[str, np.ndarray] | None = None,
) -> list[FranchiseQueryDiagnosticsV21]:
    """Menghitung prediksi franchise K-tetangga serta competing_ratio dan margin antar-franchise.

    Cara kerja:
      1. Cari K tetangga terdekat secara global (K=5) untuk menjalankan distance-weighted
         class-balanced voting dan memperoleh prediksi pemenang (`winner`) serta `vote_confidence`.
      2. Cari K tetangga terdekat secara terpisah di dalam referensi Pokemon dan Yu-Gi-Oh!
         untuk memperoleh rata-rata jarak ke franchise pemenang (`d_win`) dan pesaing (`d_run`).
      3. Hitung `competing_ratio = d_win / (d_run + 1e-8)`. Kartu yang memang Pokemon/Yu-Gi-Oh!
         punya rasio kecil (< 0.86), sedangkan kartu MTG atau non-kartu mendekati 1.0.
    """
    q_arr = np.atleast_2d(queries)
    k_use = int(k_override or franchise_index.k)

    if class_indices is None:
        games = sorted({str(x) for x in franchise_index.labels.tolist()})
        class_indices = {g: np.flatnonzero(franchise_index.labels == g) for g in games}
    else:
        games = sorted(class_indices.keys())

    # Pencarian top-K global untuk voting franchise dan rata-rata jarak keseluruhan.
    ids_all, dist_all = franchise_index.search(q_arr, top_k=k_use)

    # Pencarian top-K per franchise untuk menghitung jarak ke kelas pemenang vs kelas pesaing.
    per_game_mean_k: dict[str, np.ndarray] = {}
    for g in games:
        _, dg = franchise_index.search(q_arr, top_k=k_use, candidate_indices=class_indices[g])
        per_game_mean_k[g] = dg.mean(axis=1)

    results: list[FranchiseQueryDiagnosticsV21] = []
    for qi in range(len(q_arr)):
        row_ids = ids_all[qi]
        row_dists = dist_all[qi]
        winner, conf, class_scores = franchise_index._vote_single(row_ids, row_dists, len(row_ids))
        counts: dict[str, int] = {}
        for idx in row_ids:
            lbl = str(franchise_index.labels[idx])
            counts[lbl] = counts.get(lbl, 0) + 1

        other_games = [g for g in games if g != winner]
        if other_games:
            runner_up = min(other_games, key=lambda g: float(per_game_mean_k[g][qi]))
            d_run = float(per_game_mean_k[runner_up][qi])
        else:
            runner_up = ""
            d_run = float("inf")

        d_win = float(per_game_mean_k[winner][qi])
        ratio = d_win / (d_run + 1e-8) if np.isfinite(d_run) else 1.0
        margin = (d_run - d_win) if np.isfinite(d_run) else 0.0

        results.append(
            FranchiseQueryDiagnosticsV21(
                predicted_label=winner,
                runner_up_label=runner_up,
                k_used=k_use,
                mean_k_distance=float(np.mean(row_dists)),
                winner_mean_k_distance=d_win,
                runner_up_mean_k_distance=d_run,
                competing_ratio=float(ratio),
                competing_margin=float(margin),
                vote_confidence=float(conf),
                neighbor_counts=counts,
                class_scores={str(k): round(float(v), 5) for k, v in class_scores.items()},
            )
        )
    return results


def decide_franchise_v2_1(
    diag: FranchiseQueryDiagnosticsV21,
    quality: QualityReport | None,
    cfg: FranchiseRejectionConfigV21,
) -> dict[str, Any]:
    """Menerapkan Stage-0 quality gate dan gerbang open-set 2D Tahap 1 untuk satu query.

    Urutan pemeriksaan keputusan:
      0. Quality gate: gambar kosong, terlalu gelap/buram, atau terlalu kecil langsung ditolak.
      1. Tier core_manifold: jarak dekat (<= core_thr) dan kesepakatan suara >= min_vote_confidence.
      2. Tier margin_verified_shift: jarak sedikit bergeser (<= shift_thr) tetapi rasio pesaing
         tegas (<= shift_ratio_thr) dan konsensus suara kuat (>= shift_min_vote_confidence).
      3. Tier unconfirmed_franchise_candidate: di luar batas terima namun masih dalam batas
         borderline (tetap `accepted=False` sehingga Stage 2 resmi tidak dijalankan).
      4. Penolakan definitif (`rejected_unsupported_or_noncard`).
    """
    pred = diag.predicted_label
    d_val = diag.winner_mean_k_distance if cfg.mode in ("class_conditional", "hybrid_margin") else diag.mean_k_distance
    core_thr = cfg.per_franchise_core_max_dist.get(pred, cfg.global_max_dist) if cfg.mode != "global" else cfg.global_max_dist
    shift_thr = cfg.per_franchise_shift_max_dist.get(pred, core_thr)
    shift_ratio_thr = cfg.per_franchise_shift_max_ratio.get(pred, 0.88)
    border_thr = cfg.per_franchise_borderline_max_dist.get(pred, shift_thr)

    base_info = {
        "raw_prediction": pred,
        "runner_up_franchise": diag.runner_up_label,
        "mean_k_distance": round(float(diag.mean_k_distance), 5),
        "winner_mean_k_distance": round(float(diag.winner_mean_k_distance), 5),
        "runner_up_mean_k_distance": round(float(diag.runner_up_mean_k_distance), 5),
        "competing_ratio": round(float(diag.competing_ratio), 4),
        "competing_margin": round(float(diag.competing_margin), 5),
        "vote_confidence": round(float(diag.vote_confidence), 4),
        "neighbor_counts": dict(diag.neighbor_counts),
        "effective_core_threshold": round(float(core_thr), 5),
        "effective_shift_threshold": round(float(shift_thr), 5),
        "effective_shift_ratio_threshold": round(float(shift_ratio_thr), 4),
        "effective_borderline_threshold": round(float(border_thr), 5),
        "acceptance_tier": "rejected",
        "diagnostic_franchise_candidate": None,
    }

    if quality is not None and not quality.usable:
        return {
            **base_info,
            "accepted": False,
            "franchise": "unknown_unusable",
            "status": "rejected_unusable_image",
            "reasons": list(quality.warnings) or ["unusable_image"],
        }

    # 1. Core manifold acceptance
    if d_val <= core_thr:
        if diag.vote_confidence >= cfg.min_vote_confidence:
            return {
                **base_info,
                "accepted": True,
                "franchise": pred,
                "status": "supported_franchise",
                "acceptance_tier": "core_manifold",
                "reasons": [],
            }
        return {
            **base_info,
            "accepted": False,
            "franchise": "ambiguous_franchise",
            "status": "ambiguous_franchise",
            "acceptance_tier": "ambiguous",
            "diagnostic_franchise_candidate": pred,
            "reasons": [f"low_franchise_agreement ({diag.vote_confidence:.2f} < {cfg.min_vote_confidence:.2f})"],
        }

    # 2. Hybrid domain-shift margin-verified acceptance (strong multi-neighbor consensus + low competing ratio)
    if cfg.mode == "hybrid_margin" and d_val <= shift_thr:
        if diag.vote_confidence >= cfg.shift_min_vote_confidence and diag.competing_ratio <= shift_ratio_thr:
            return {
                **base_info,
                "accepted": True,
                "franchise": pred,
                "status": "supported_franchise",
                "acceptance_tier": "margin_verified_shift",
                "reasons": [
                    f"accepted_via_margin_verified_shift (d={d_val:.3f}<={shift_thr:.3f}, "
                    f"ratio={diag.competing_ratio:.3f}<={shift_ratio_thr:.3f}, vote={diag.vote_confidence:.2f})"
                ],
            }

    # 3. Borderline unconfirmed diagnostic candidate (does NOT accept as confirmed, avoids definitive unsupported mislabel)
    if (
        cfg.enable_unconfirmed_tier
        and d_val <= border_thr
        and diag.vote_confidence >= max(0.65, cfg.min_vote_confidence)
        and diag.competing_ratio <= cfg.borderline_max_ratio
    ):
        return {
            **base_info,
            "accepted": False,
            "franchise": "unconfirmed_franchise_candidate",
            "status": "unconfirmed_franchise_candidate",
            "acceptance_tier": "unconfirmed_diagnostic",
            "diagnostic_franchise_candidate": pred,
            "reasons": [
                f"borderline_manifold_distance ({d_val:.3f} > core {core_thr:.3f}, <= borderline {border_thr:.3f}; "
                f"diagnostic candidate={pred}, ratio={diag.competing_ratio:.3f})"
            ],
        }

    # 4. Clear out-of-manifold unsupported TCG / non-card
    return {
        **base_info,
        "accepted": False,
        "franchise": "unknown_unsupported",
        "status": "rejected_unsupported_or_noncard",
        "acceptance_tier": "rejected",
        "reasons": [
            f"distance_exceeds_supported_manifold ({d_val:.3f} > core {core_thr:.3f}, "
            f"ratio={diag.competing_ratio:.3f})"
        ],
    }


def calibrate_franchise_rejection_v2_1(
    supported_diags: list[FranchiseQueryDiagnosticsV21],
    supported_truth: list[str],
    negative_diags: list[FranchiseQueryDiagnosticsV21],
    negative_types: list[str],  # e.g. "mtg" | "noncard"
    k_neighbors: int,
    voting: str = "distance",
    class_balanced: bool = True,
    mode: str = "hybrid_margin",
    target_supported_tpr: float = 0.94,
    enable_unconfirmed_tier: bool = True,
) -> FranchiseRejectionConfigV21:
    """Mengkalibrasi ambang penolakan Tahap 1 murni pada validation set (tanpa menyentuh test set).

    Melakukan grid search per-franchise atas (core_thr, shift_thr, ratio_thr) untuk memaksimalkan
    keseimbangan antara penerimaan kartu Pokemon/Yu-Gi-Oh! unseen-identity dan penolakan kartu
    game lain (MTG M21) serta foto non-kartu validasi.
    """
    games = sorted(set(supported_truth))
    sup_d = np.array([d.mean_k_distance for d in supported_diags], dtype=np.float64)
    sup_wd = np.array([d.winner_mean_k_distance for d in supported_diags], dtype=np.float64)
    sup_r = np.array([d.competing_ratio for d in supported_diags], dtype=np.float64)
    sup_c = np.array([d.vote_confidence for d in supported_diags], dtype=np.float64)
    sup_pred = np.array([d.predicted_label for d in supported_diags], dtype=object)
    sup_gt = np.array(supported_truth, dtype=object)

    neg_d = np.array([d.mean_k_distance for d in negative_diags], dtype=np.float64)
    neg_wd = np.array([d.winner_mean_k_distance for d in negative_diags], dtype=np.float64)
    neg_r = np.array([d.competing_ratio for d in negative_diags], dtype=np.float64)
    neg_c = np.array([d.vote_confidence for d in negative_diags], dtype=np.float64)
    neg_pred = np.array([d.predicted_label for d in negative_diags], dtype=object)
    neg_typ = np.array(negative_types, dtype=object)

    min_vote_conf = 0.60 if k_neighbors >= 3 else 0.60
    shift_min_vote = 0.80 if k_neighbors >= 5 else (0.66 if k_neighbors == 3 else 0.99)

    # 1. Global threshold sweep (reference baseline)
    g_grid = np.unique(np.concatenate([
        np.quantile(sup_d, np.linspace(0.70, 0.99, 45)),
        np.quantile(neg_d, np.linspace(0.02, 0.55, 45)),
    ]))
    best_g_thr = float(np.quantile(sup_d, 0.94))
    best_g_obj = -1e9
    for thr in g_grid:
        tpr = float(np.mean((sup_d <= thr) & (sup_c >= min_vote_conf) & (sup_pred == sup_gt)))
        tnr = float(np.mean(~((neg_d <= thr) & (neg_c >= min_vote_conf))))
        pen = max(0.0, target_supported_tpr - tpr) * 1.4
        obj = 0.5 * (tpr + tnr) - pen
        if obj > best_g_obj:
            best_g_obj = obj
            best_g_thr = float(thr)

    # 2. Per-franchise core threshold calibration (handles Pokemon vs Yu-Gi-Oh! manifold asymmetry!)
    core_per_game: dict[str, float] = {}
    shift_per_game: dict[str, float] = {}
    ratio_per_game: dict[str, float] = {}
    border_per_game: dict[str, float] = {}

    for g in games:
        g_sup_mask = (sup_gt == g) & (sup_pred == g)
        g_neg_mask = (neg_pred == g)
        g_sup_wd = sup_wd[g_sup_mask]
        g_sup_c = sup_c[g_sup_mask]
        g_sup_r = sup_r[g_sup_mask]
        g_neg_wd = neg_wd[g_neg_mask] if np.any(g_neg_mask) else neg_wd
        g_neg_c = neg_c[g_neg_mask] if np.any(g_neg_mask) else neg_c
        g_neg_r = neg_r[g_neg_mask] if np.any(g_neg_mask) else neg_r

        # Core threshold maximizes per-game balanced open-set accuracy (for class_conditional baseline)
        c_grid = np.unique(np.concatenate([
            np.quantile(g_sup_wd, np.linspace(0.55, 0.97, 36)),
            np.quantile(g_neg_wd, np.linspace(0.01, 0.45, 36)),
        ]))
        b_core = float(np.quantile(g_sup_wd, 0.90))
        b_obj = -1e9
        for thr in c_grid:
            tpr = float(np.mean((g_sup_wd <= thr) & (g_sup_c >= min_vote_conf)))
            tnr = float(np.mean(~((g_neg_wd <= thr) & (g_neg_c >= min_vote_conf))))
            pen = max(0.0, (target_supported_tpr - 0.06) - tpr) * 0.9
            obj = 0.5 * (tpr + tnr) - pen
            if obj > b_obj:
                b_obj = obj
                b_core = float(thr)

        if mode == "hybrid_margin":
            # Joint 2D optimization over (core_thr, shift_thr, ratio_thr) on validation:
            # Keeps core_thr tight BEFORE the MTG cluster while using competing_ratio <= ratio_thr
            # in the shift zone (core_thr < d <= shift_thr) to cleanly slice beneath MTG & left of NonCard!
            c_sub = np.unique(np.quantile(g_sup_wd, np.linspace(0.45, 0.92, 16)))
            s_sub = np.unique(np.concatenate([
                np.quantile(g_sup_wd, np.linspace(0.78, 0.995, 18)),
                np.quantile(g_neg_wd, np.linspace(0.05, 0.50, 12)),
            ]))
            r_sub = np.linspace(0.76, 0.93, 18)

            # Weight MTG & NonCard rejections explicitly within per-class negative pool
            g_neg_typ = neg_typ[g_neg_mask] if np.any(g_neg_mask) else neg_typ
            is_mtg = (g_neg_typ == "mtg")
            is_nc = (g_neg_typ == "noncard")

            best_h_core = b_core
            b_shift = b_core
            b_ratio = 0.85
            b_hobj = -1e9
            for cthr in c_sub:
                core_sup = (g_sup_wd <= cthr) & (g_sup_c >= min_vote_conf)
                core_neg = (g_neg_wd <= cthr) & (g_neg_c >= min_vote_conf)
                for sthr in s_sub:
                    if sthr < cthr:
                        continue
                    in_shift_sup = (g_sup_wd <= sthr) & (g_sup_c >= shift_min_vote)
                    in_shift_neg = (g_neg_wd <= sthr) & (g_neg_c >= shift_min_vote)
                    for rthr in r_sub:
                        sup_acc = core_sup | (in_shift_sup & (g_sup_r <= rthr))
                        neg_acc = core_neg | (in_shift_neg & (g_neg_r <= rthr))
                        tpr = float(np.mean(sup_acc))
                        tnr_all = float(np.mean(~neg_acc))
                        tnr_mtg = float(np.mean(~neg_acc[is_mtg])) if np.any(is_mtg) else tnr_all
                        tnr_nc = float(np.mean(~neg_acc[is_nc])) if np.any(is_nc) else tnr_all
                        # Balanced open-set objective rewarding high supported recall AND both MTG & NonCard rejection
                        tnr_bal = 0.5 * tnr_mtg + 0.5 * tnr_nc
                        pen = max(0.0, 0.86 - tpr) * 0.8 + max(0.0, 0.92 - tnr_nc) * 1.2
                        obj = 0.50 * tpr + 0.50 * tnr_bal - pen
                        if obj > b_hobj:
                            b_hobj = obj
                            best_h_core = float(cthr)
                            b_shift = float(sthr)
                            b_ratio = float(rthr)
            core_per_game[g] = round(best_h_core, 5)
            shift_per_game[g] = round(b_shift, 5)
            ratio_per_game[g] = round(b_ratio, 4)
            # Borderline unconfirmed ceiling: bounded slightly past shift zone with tight competing ratio
            b_lim = max(b_shift * 1.15, float(np.quantile(g_sup_wd, 0.99)))
            border_per_game[g] = round(float(b_lim), 5)
        else:
            core_per_game[g] = round(b_core, 5)
            shift_per_game[g] = round(b_core, 5)
            ratio_per_game[g] = 0.85
            b_lim = max(b_core * 1.18, float(np.quantile(g_sup_wd, 0.985)))
            border_per_game[g] = round(float(b_lim), 5)

    cfg = FranchiseRejectionConfigV21(
        mode=mode,
        k_neighbors=int(k_neighbors),
        voting=str(voting),
        class_balanced=bool(class_balanced),
        global_max_dist=round(best_g_thr, 5),
        per_franchise_core_max_dist=core_per_game,
        per_franchise_shift_max_dist=shift_per_game,
        per_franchise_shift_max_ratio=ratio_per_game,
        per_franchise_borderline_max_dist=border_per_game,
        min_vote_confidence=round(min_vote_conf, 4),
        shift_min_vote_confidence=round(shift_min_vote, 4),
        borderline_max_ratio=0.89,
        enable_unconfirmed_tier=enable_unconfirmed_tier,
        calibration_metrics={},
    )
    cfg.calibration_metrics = evaluate_franchise_config_v2_1(
        cfg, supported_diags, supported_truth, negative_diags, negative_types
    )
    return cfg


def evaluate_franchise_config_v2_1(
    cfg: FranchiseRejectionConfigV21,
    supported_diags: list[FranchiseQueryDiagnosticsV21],
    supported_truth: list[str],
    negative_diags: list[FranchiseQueryDiagnosticsV21],
    negative_types: list[str],
) -> dict[str, Any]:
    """Menghitung metrik open-set lengkap (accept rate, false reject, MTG/non-card reject, balanced acc)."""
    sup_decs = [decide_franchise_v2_1(d, None, cfg) for d in supported_diags]
    neg_decs = [decide_franchise_v2_1(d, None, cfg) for d in negative_diags]

    n_sup = max(1, len(sup_decs))
    correct_acc = sum(dec["accepted"] and dec["franchise"] == gt for dec, gt in zip(sup_decs, supported_truth))
    wrong_acc = sum(dec["accepted"] and dec["franchise"] != gt for dec, gt in zip(sup_decs, supported_truth))
    unconf_correct = sum(
        dec["status"] == "unconfirmed_franchise_candidate" and dec["diagnostic_franchise_candidate"] == gt
        for dec, gt in zip(sup_decs, supported_truth)
    )
    false_rej = sum(not dec["accepted"] for dec in sup_decs)

    per_game: dict[str, Any] = {}
    for g in sorted(set(supported_truth)):
        sub = [(dec, gt) for dec, gt in zip(sup_decs, supported_truth) if gt == g]
        ng = max(1, len(sub))
        per_game[g] = {
            "n": len(sub),
            "correct_accept_rate": round(sum(d["accepted"] and d["franchise"] == gt for d, gt in sub) / ng, 4),
            "wrong_accept_rate": round(sum(d["accepted"] and d["franchise"] != gt for d, gt in sub) / ng, 4),
            "unconfirmed_correct_rate": round(
                sum(d["status"] == "unconfirmed_franchise_candidate" and d["diagnostic_franchise_candidate"] == gt for d, gt in sub) / ng, 4
            ),
            "false_reject_rate": round(sum(not d["accepted"] for d, _ in sub) / ng, 4),
        }

    neg_by_type: dict[str, Any] = {}
    for nt in sorted(set(negative_types)):
        sub = [dec for dec, t in zip(neg_decs, negative_types) if t == nt]
        nn = max(1, len(sub))
        neg_by_type[nt] = {
            "n": len(sub),
            "reject_rate": round(sum(not d["accepted"] for d in sub) / nn, 4),
            "definitive_unsupported_rate": round(sum(d["status"] == "rejected_unsupported_or_noncard" for d in sub) / nn, 4),
            "unconfirmed_rate": round(sum(d["status"] == "unconfirmed_franchise_candidate" for d in sub) / nn, 4),
            "false_accept_rate": round(sum(d["accepted"] for d in sub) / nn, 4),
        }

    sup_tpr = correct_acc / n_sup
    neg_tnr = sum(not d["accepted"] for d in neg_decs) / max(1, len(neg_decs))
    bal_acc = 0.5 * (sup_tpr + neg_tnr)

    return {
        "n_supported": len(sup_decs),
        "n_negative": len(neg_decs),
        "supported_correct_accept_rate": round(sup_tpr, 4),
        "supported_wrong_accept_rate": round(wrong_acc / n_sup, 4),
        "supported_false_reject_rate": round(false_rej / n_sup, 4),
        "supported_unconfirmed_correct_rate": round(unconf_correct / n_sup, 4),
        "negative_reject_rate": round(neg_tnr, 4),
        "negative_false_accept_rate": round(1.0 - neg_tnr, 4),
        "balanced_open_set_acc": round(bal_acc, 4),
        "per_franchise": per_game,
        "negatives_by_type": neg_by_type,
    }
