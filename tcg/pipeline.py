"""Unified CardMatch Inference Pipeline (shared identically by evaluation & Colab Demo).

Guarantees zero model/task/preprocessing mismatch between offline locked evaluation and
the interactive single-image Colab demonstration.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image

from .features_v2 import GROUP_NAMES, extract_v2
from .knn_v2 import QueryDiagnostics, WeightedKNNIndex
from .preprocess import LocalizationResult, preprocess_card
from .rejection import (
    FranchiseRejectionConfig,
    IdentityRejectionConfig,
    decide_franchise,
    decide_identity,
)


@dataclass
class CardMatchOutput:
    # Stage 0 / Preprocessing
    localization: LocalizationResult
    # Stage 1 / Franchise
    franchise_accepted: bool
    franchise_label: str       # "pokemon" | "yugioh" | "unknown_unsupported" | "ambiguous_franchise" | "unknown_unusable"
    franchise_status: str
    franchise_raw_prediction: str
    franchise_mean_k_distance: float
    franchise_vote_confidence: float
    franchise_reasons: list[str]
    # Stage 2 / Identity
    identity_status: str       # "known_match" | "ambiguous_identity" | "unknown_identity" | "not_identified"
    identity_label: str | None
    identity_card_name: str | None
    identity_level: str | None
    identity_d1: float | None
    identity_d2: float | None
    identity_ratio: float | None
    identity_margin: float | None
    identity_reasons: list[str]
    routing_used: str          # "unrestricted" | "franchise_routed" | "fallback_unrestricted" | "skipped"
    top_candidates: list[dict[str, Any]]
    # Timing
    timing_ms: dict[str, float]
    model_tag: str


class CardMatchPipeline:
    """End-to-end two-stage CardMatch recognizer with locked KNN/GA configurations."""

    def __init__(
        self,
        franchise_index: WeightedKNNIndex,
        identity_index: WeightedKNNIndex,
        franchise_rejection: FranchiseRejectionConfig,
        identity_rejection: IdentityRejectionConfig,
        illumination_mode: str = "clahe_l",
        enable_localization: bool = True,
        routing_mode: str = "confidence_fallback",  # "unrestricted" | "franchise_first" | "confidence_fallback"
        routing_confidence_floor: float = 0.78,
        model_tag: str = "CardMatch",
    ):
        self.franchise_index = franchise_index
        self.identity_index = identity_index
        self.franchise_rejection = franchise_rejection
        self.identity_rejection = identity_rejection
        self.illumination_mode = illumination_mode
        self.enable_localization = enable_localization
        self.routing_mode = routing_mode
        self.routing_confidence_floor = routing_confidence_floor
        self.model_tag = model_tag

        # Pre-index identity candidate subsets per franchise for O(1) routing
        self._game_to_indices: dict[str, np.ndarray] = {}
        for idx, lbl in enumerate(identity_index.labels):
            g = str(lbl).split("::", 1)[0]
            self._game_to_indices.setdefault(g, []).append(idx)
        self._game_to_indices = {g: np.asarray(v, dtype=np.int64) for g, v in self._game_to_indices.items()}

    def _identify_from_feature(
        self,
        feat: np.ndarray,
        loc: LocalizationResult,
        top_k: int = 5,
        t_pre_ms: float = 0.0,
        t_feat_ms: float = 0.0,
    ) -> CardMatchOutput:
        q = feat[None, :]

        # Stage 1: Independent Franchise Classification + Open-Set Gate
        t0 = perf_counter()
        f_diag = self.franchise_index.predict_with_diagnostics(q, top_k_return=2)[0]
        f_dec = decide_franchise(f_diag, loc.quality, self.franchise_rejection)
        t_fr_ms = (perf_counter() - t0) * 1000.0

        # If rejected as unusable or unsupported/non-card -> do not force an identity
        if not f_dec["accepted"] and f_dec["status"] in ("rejected_unusable_image", "rejected_unsupported_or_noncard"):
            return CardMatchOutput(
                localization=loc,
                franchise_accepted=False,
                franchise_label=f_dec["franchise"],
                franchise_status=f_dec["status"],
                franchise_raw_prediction=f_dec["raw_prediction"],
                franchise_mean_k_distance=f_dec["mean_k_distance"],
                franchise_vote_confidence=f_dec["vote_confidence"],
                franchise_reasons=f_dec["reasons"],
                identity_status="not_identified",
                identity_label=None,
                identity_card_name=None,
                identity_level=None,
                identity_d1=None,
                identity_d2=None,
                identity_ratio=None,
                identity_margin=None,
                identity_reasons=["skipped_due_to_franchise_or_quality_rejection"],
                routing_used="skipped",
                top_candidates=[],
                timing_ms={
                    "preprocess_ms": round(t_pre_ms, 2),
                    "feature_ms": round(t_feat_ms, 2),
                    "franchise_ms": round(t_fr_ms, 2),
                    "identity_ms": 0.0,
                    "total_ms": round(t_pre_ms + t_feat_ms + t_fr_ms, 2),
                },
                model_tag=self.model_tag,
            )

        # Stage 2: Individual Card Identification with configured routing
        t1 = perf_counter()
        cand_indices = None
        routing_used = "unrestricted"
        if self.routing_mode == "franchise_first" and f_dec["accepted"]:
            cand_indices = self._game_to_indices.get(f_dec["franchise"])
            routing_used = "franchise_routed" if cand_indices is not None else "unrestricted"
        elif self.routing_mode == "confidence_fallback" and f_dec["accepted"]:
            if f_dec["vote_confidence"] >= self.routing_confidence_floor:
                cand_indices = self._game_to_indices.get(f_dec["franchise"])
                routing_used = "franchise_routed" if cand_indices is not None else "unrestricted"
            else:
                routing_used = "fallback_unrestricted"

        id_diag = self.identity_index.predict_with_diagnostics(q, top_k_return=top_k, candidate_indices=cand_indices)[0]

        # In confidence_fallback mode, if routed match is rejected as unknown/ambiguous, double-check unrestricted
        if (
            self.routing_mode == "confidence_fallback"
            and routing_used == "franchise_routed"
            and id_diag.d1 > self.identity_rejection.max_d1 * 0.90
        ):
            unr_diag = self.identity_index.predict_with_diagnostics(q, top_k_return=top_k, candidate_indices=None)[0]
            if unr_diag.d1 < id_diag.d1 * 0.92:
                id_diag = unr_diag
                routing_used = "fallback_unrestricted"

        id_dec = decide_identity(id_diag, self.identity_rejection)
        t_id_ms = (perf_counter() - t1) * 1000.0

        meta_rows = self.identity_index.meta_rows
        top_cands: list[dict[str, Any]] = []
        for rank, (ridx, lbl, dist) in enumerate(zip(id_diag.top_indices, id_diag.top_labels, id_diag.top_distances), 1):
            row_meta = meta_rows[ridx] if meta_rows is not None else {}
            top_cands.append({
                "rank": rank,
                "catalog_index": int(ridx),
                "label": lbl,
                "game": lbl.split("::", 1)[0],
                "card_name": row_meta.get("card_name", "") or "Nama tidak tersedia",
                "identity_level": row_meta.get("identity_level", "unknown"),
                "set_code": row_meta.get("set_code", ""),
                "distance": round(float(dist), 5),
                "row": row_meta,
            })

        matched_name = top_cands[0]["card_name"] if (id_dec["status"] == "known_match" and top_cands) else None
        matched_level = top_cands[0]["identity_level"] if (id_dec["status"] == "known_match" and top_cands) else None

        return CardMatchOutput(
            localization=loc,
            franchise_accepted=bool(f_dec["accepted"]),
            franchise_label=f_dec["franchise"],
            franchise_status=f_dec["status"],
            franchise_raw_prediction=f_dec["raw_prediction"],
            franchise_mean_k_distance=f_dec["mean_k_distance"],
            franchise_vote_confidence=f_dec["vote_confidence"],
            franchise_reasons=f_dec["reasons"],
            identity_status=id_dec["status"],
            identity_label=id_dec["identified_label"],
            identity_card_name=matched_name,
            identity_level=matched_level,
            identity_d1=id_dec["d1"],
            identity_d2=id_dec["d2"],
            identity_ratio=id_dec["ratio"],
            identity_margin=id_dec["margin"],
            identity_reasons=id_dec["reasons"],
            routing_used=routing_used,
            top_candidates=top_cands,
            timing_ms={
                "preprocess_ms": round(t_pre_ms, 2),
                "feature_ms": round(t_feat_ms, 2),
                "franchise_ms": round(t_fr_ms, 2),
                "identity_ms": round(t_id_ms, 2),
                "total_ms": round(t_pre_ms + t_feat_ms + t_fr_ms + t_id_ms, 2),
            },
            model_tag=self.model_tag,
        )

    def predict_image(
        self,
        image: Image.Image | np.ndarray,
        top_k: int = 5,
        manual_corners: np.ndarray | list[list[float]] | None = None,
    ) -> CardMatchOutput:
        t0 = perf_counter()
        loc = preprocess_card(
            image=image,
            enable_localization=self.enable_localization,
            illumination_mode=self.illumination_mode,
            manual_corners=manual_corners,
        )
        t_pre_ms = (perf_counter() - t0) * 1000.0

        t1 = perf_counter()
        feat = extract_v2(loc.normalized_rgb)
        t_feat_ms = (perf_counter() - t1) * 1000.0
        return self._identify_from_feature(feat, loc, top_k=top_k, t_pre_ms=t_pre_ms, t_feat_ms=t_feat_ms)

    def predict_feature(
        self,
        feat: np.ndarray,
        loc_stub: LocalizationResult,
        top_k: int = 5,
    ) -> CardMatchOutput:
        return self._identify_from_feature(feat, loc_stub, top_k=top_k)

    def explain_weights(self) -> dict[str, dict[str, float]]:
        fw = self.franchise_index.group_weights
        iw = self.identity_index.group_weights
        return {
            "franchise_weights": {n: round(float(w), 4) for n, w in zip(GROUP_NAMES, fw)} if fw is not None else {},
            "identity_weights": {n: round(float(w), 4) for n, w in zip(GROUP_NAMES, iw)} if iw is not None else {},
        }
