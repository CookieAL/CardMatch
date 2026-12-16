"""Validation-calibrated open-set rejection & ambiguity gating for CardMatch.

Separates three distinct rejection concerns cleanly:
1. Stage 0 (Image Quality Gate): reject unreadable/degenerate/extreme low-res inputs.
2. Stage 1 (Franchise Acceptance Gate): decide whether input belongs to a supported
   franchise (Pokemon / Yu-Gi-Oh!) or should be rejected as Unsupported / Non-Card.
   Uses class-normalized nearest-manifold distance (mean_k_distance) and franchise
   vote agreement/margin calibrated strictly on validation supported + negative examples.
3. Stage 2 (Identity Acceptance & Ambiguity Gate): for accepted supported-franchise
   cards, decide among:
   - 'known_match': low nearest distance d1 AND clear margin/ratio against best competing identity
   - 'ambiguous': d1 acceptable, but d1 / d2_competing is close to 1.0 (multiple visually close cards)
   - 'unknown_identity': d1 exceeds calibrated identity acceptance threshold (retain franchise!)

All thresholds are calibrated strictly on validation partitions and serialized with provenance.
Raw KNN distances and vote fractions are NOT misrepresented as calibrated probabilities.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .knn_v2 import QueryDiagnostics
from .preprocess import QualityReport


@dataclass
class FranchiseRejectionConfig:
    max_mean_k_distance: float  # reject as unsupported/non-card if mean_k_distance > threshold
    min_vote_confidence: float  # flag low franchise agreement if vote_confidence < threshold
    per_franchise_max_dist: dict[str, float]  # optional class-conditional upper distance bound
    calibration_metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FranchiseRejectionConfig":
        return cls(**d)


@dataclass
class IdentityRejectionConfig:
    max_d1: float               # above this -> unknown / not in catalog
    max_ratio_confident: float  # d1 / d2 <= max_ratio_confident -> confident known_match
    max_ratio_ambiguous: float  # between confident and ambiguous -> ambiguous candidates; above -> unknown/ambiguous
    calibration_metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "IdentityRejectionConfig":
        return cls(**d)


def calibrate_franchise_rejection(
    supported_diags: list[QueryDiagnostics],
    negative_diags: list[QueryDiagnostics],
    target_supported_tpr: float = 0.95,
) -> FranchiseRejectionConfig:
    """Tune franchise open-set distance threshold on validation supported cards vs non-card/unsupported negatives.

    Selects threshold maximizing balanced accuracy (0.5 * supported_accept_rate + 0.5 * negative_reject_rate)
    subject to keeping supported false-rejection reasonable (>= target_supported_tpr when feasible).
    """
    sup_d = np.array([d.mean_k_distance for d in supported_diags], dtype=np.float64)
    neg_d = np.array([d.mean_k_distance for d in negative_diags], dtype=np.float64)
    sup_c = np.array([d.vote_confidence for d in supported_diags], dtype=np.float64)

    if len(sup_d) == 0:
        raise ValueError("Need supported validation examples for franchise rejection calibration.")

    # Candidate distance thresholds spanning validation quantiles
    if len(neg_d) > 0:
        grid = np.unique(np.concatenate([
            np.quantile(sup_d, np.linspace(0.80, 0.995, 40)),
            np.quantile(neg_d, np.linspace(0.01, 0.50, 40)),
        ]))
    else:
        grid = np.array([float(np.quantile(sup_d, 0.98))])

    best_thr = float(np.quantile(sup_d, 0.97))
    best_score = -1.0
    best_stats: dict[str, Any] = {}

    for thr in grid:
        tpr = float(np.mean(sup_d <= thr))
        tnr = float(np.mean(neg_d > thr)) if len(neg_d) > 0 else 1.0
        # Balanced score with slight penalty if supported acceptance drops below target
        penalty = max(0.0, target_supported_tpr - tpr) * 1.5
        score = 0.5 * (tpr + tnr) - penalty
        if score > best_score:
            best_score = score
            best_thr = float(thr)
            best_stats = {
                "val_supported_accept_rate": round(tpr, 4),
                "val_supported_false_reject_rate": round(1.0 - tpr, 4),
                "val_negative_reject_rate": round(tnr, 4),
                "val_negative_false_accept_rate": round(1.0 - tnr, 4),
                "val_balanced_open_set_acc": round(0.5 * (tpr + tnr), 4),
                "n_val_supported": int(len(sup_d)),
                "n_val_negative": int(len(neg_d)),
            }

    # Per-franchise upper bound (99th percentile + 5% safety cushion, capped by global threshold * 1.15)
    per_game: dict[str, float] = {}
    for game in sorted({d.predicted_label for d in supported_diags}):
        vals = [d.mean_k_distance for d in supported_diags if d.predicted_label == game]
        if vals:
            per_game[game] = round(float(max(best_thr, np.quantile(vals, 0.99) * 1.05)), 5)

    min_conf = float(min(0.60, max(0.51, np.quantile(sup_c, 0.03))))
    return FranchiseRejectionConfig(
        max_mean_k_distance=round(best_thr, 5),
        min_vote_confidence=round(min_conf, 4),
        per_franchise_max_dist=per_game,
        calibration_metrics=best_stats,
    )


def calibrate_identity_rejection(
    known_diags: list[QueryDiagnostics],
    known_correct: list[bool],
    unknown_diags: list[QueryDiagnostics],
    target_known_coverage: float = 0.85,
) -> IdentityRejectionConfig:
    """Tune identity open-set threshold (max_d1) and ratio ambiguity rule on validation known vs unknown cards.

    Known queries = perturbed/independent queries whose true identity IS in the catalog.
    Unknown queries = real supported-franchise cards whose true identity is ABSENT from the catalog.
    """
    k_d1 = np.array([d.d1 for d in known_diags], dtype=np.float64)
    k_ratio = np.array([d.ratio_d1_d2 for d in known_diags], dtype=np.float64)
    k_ok = np.asarray(known_correct, dtype=bool)
    u_d1 = np.array([d.d1 for d in unknown_diags], dtype=np.float64)
    u_ratio = np.array([d.ratio_d1_d2 for d in unknown_diags], dtype=np.float64)

    if len(k_d1) == 0:
        raise ValueError("Need known validation queries for identity rejection calibration.")

    # Grid search over (max_d1, max_ratio_confident) maximizing balanced known-correct acceptance & unknown rejection
    d1_grid = np.unique(np.concatenate([
        np.quantile(k_d1, np.linspace(0.50, 0.98, 25)),
        np.quantile(u_d1, np.linspace(0.02, 0.60, 25)) if len(u_d1) > 0 else np.array([]),
    ]))
    ratio_grid = np.linspace(0.74, 0.98, 13)

    best_score = -1.0
    best_d1 = float(np.quantile(k_d1, 0.92))
    best_ratio = 0.92
    best_stats: dict[str, Any] = {}

    for d_thr in d1_grid:
        for r_thr in ratio_grid:
            known_acc_mask = (k_d1 <= d_thr) & (k_ratio <= r_thr)
            known_correct_accept = float(np.mean(known_acc_mask & k_ok))
            known_accept_rate = float(np.mean(known_acc_mask))
            if len(u_d1) > 0:
                unk_reject_rate = float(np.mean(~((u_d1 <= d_thr) & (u_ratio <= r_thr))))
            else:
                unk_reject_rate = 1.0
            # Objective: balance genuine known-correct identification with unknown rejection
            cov_pen = max(0.0, target_known_coverage - known_accept_rate) * 0.4
            score = 0.5 * known_correct_accept + 0.5 * unk_reject_rate - cov_pen
            if score > best_score:
                best_score = score
                best_d1 = float(d_thr)
                best_ratio = float(r_thr)
                best_stats = {
                    "val_known_accept_rate": round(known_accept_rate, 4),
                    "val_known_correct_accept_rate": round(known_correct_accept, 4),
                    "val_known_false_reject_rate": round(1.0 - known_accept_rate, 4),
                    "val_unknown_reject_rate": round(unk_reject_rate, 4),
                    "val_unknown_false_accept_rate": round(1.0 - unk_reject_rate, 4),
                    "val_precision_among_accepted_known": round(
                        float(np.sum(known_acc_mask & k_ok) / max(1, np.sum(known_acc_mask))), 4
                    ),
                    "n_val_known": int(len(k_d1)),
                    "n_val_unknown": int(len(u_d1)),
                }

    ambig_ratio = min(0.995, best_ratio + 0.05)
    return IdentityRejectionConfig(
        max_d1=round(best_d1, 5),
        max_ratio_confident=round(best_ratio, 4),
        max_ratio_ambiguous=round(ambig_ratio, 4),
        calibration_metrics=best_stats,
    )


def decide_franchise(
    diag: QueryDiagnostics,
    quality: QualityReport | None,
    cfg: FranchiseRejectionConfig,
) -> dict[str, Any]:
    """Apply Stage 0 quality gate + Stage 1 franchise acceptance rule."""
    reasons: list[str] = []
    if quality is not None and not quality.usable:
        return {
            "accepted": False,
            "franchise": "unknown_unusable",
            "status": "rejected_unusable_image",
            "reasons": list(quality.warnings) or ["unusable_image"],
            "raw_prediction": diag.predicted_label,
            "mean_k_distance": diag.mean_k_distance,
            "vote_confidence": diag.vote_confidence,
        }

    # Apply the exact validation-calibrated open-set threshold (no arbitrary post-hoc inflation)
    effective_limit = cfg.max_mean_k_distance
    if diag.mean_k_distance > effective_limit:
        reasons.append(f"distance_exceeds_supported_manifold ({diag.mean_k_distance:.3f} > {effective_limit:.3f})")
    if diag.vote_confidence < cfg.min_vote_confidence:
        reasons.append(f"low_franchise_agreement ({diag.vote_confidence:.2f} < {cfg.min_vote_confidence:.2f})")

    if reasons:
        # Distinguish low-agreement ambiguity from clear out-of-manifold unsupported/non-card
        is_far = diag.mean_k_distance > effective_limit
        return {
            "accepted": False,
            "franchise": "unknown_unsupported" if is_far else "ambiguous_franchise",
            "status": "rejected_unsupported_or_noncard" if is_far else "ambiguous_franchise",
            "reasons": reasons,
            "raw_prediction": diag.predicted_label,
            "mean_k_distance": diag.mean_k_distance,
            "vote_confidence": diag.vote_confidence,
        }

    return {
        "accepted": True,
        "franchise": diag.predicted_label,
        "status": "supported_franchise",
        "reasons": [],
        "raw_prediction": diag.predicted_label,
        "mean_k_distance": diag.mean_k_distance,
        "vote_confidence": diag.vote_confidence,
    }


def decide_identity(
    diag: QueryDiagnostics,
    cfg: IdentityRejectionConfig,
) -> dict[str, Any]:
    """Apply Stage 2 identity acceptance/ambiguity rule for a supported-franchise card."""
    reasons: list[str] = []
    if diag.d1 > cfg.max_d1:
        reasons.append(f"nearest_distance_above_threshold ({diag.d1:.3f} > {cfg.max_d1:.3f})")
        return {
            "status": "unknown_identity",
            "identified_label": None,
            "reasons": reasons,
            "d1": diag.d1,
            "d2": diag.d2_competing,
            "ratio": diag.ratio_d1_d2,
            "margin": diag.margin_d2_d1,
        }

    if diag.ratio_d1_d2 <= cfg.max_ratio_confident:
        return {
            "status": "known_match",
            "identified_label": diag.top_labels[0] if diag.top_labels else diag.predicted_label,
            "reasons": [],
            "d1": diag.d1,
            "d2": diag.d2_competing,
            "ratio": diag.ratio_d1_d2,
            "margin": diag.margin_d2_d1,
        }

    if diag.ratio_d1_d2 <= cfg.max_ratio_ambiguous:
        reasons.append(f"close_competing_candidate (d1/d2={diag.ratio_d1_d2:.3f} > {cfg.max_ratio_confident:.3f})")
        return {
            "status": "ambiguous_identity",
            "identified_label": None,
            "reasons": reasons,
            "d1": diag.d1,
            "d2": diag.d2_competing,
            "ratio": diag.ratio_d1_d2,
            "margin": diag.margin_d2_d1,
        }

    reasons.append(f"indistinguishable_neighborhood (d1/d2={diag.ratio_d1_d2:.3f} > {cfg.max_ratio_ambiguous:.3f})")
    return {
        "status": "unknown_identity",
        "identified_label": None,
        "reasons": reasons,
        "d1": diag.d1,
        "d2": diag.d2_competing,
        "ratio": diag.ratio_d1_d2,
        "margin": diag.margin_d2_d1,
    }
