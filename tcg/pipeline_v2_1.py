"""Pipeline Inferensi Dua Tahap CardMatch v2.1/v2.2 Lengkap dengan Jejak Diagnostik.

Modul aditif yang menjaga `tcg/pipeline.py` (baseline historis v2) tetap utuh 100%.

Alur inferensi end-to-end untuk satu foto input:
1. Stage 0 (Image Preprocessing & Card Localization): cek kualitas gambar + deteksi 4 sudut
   kartu dan transformasi homografi ke 160x224 (`preprocess_card_v2_1`), lalu ekstraksi
   12 feature group 922 dimensi (`extract_v2`).
2. Stage 1 (Franchise Classification + Open-Set Gate): KNN K=5 dengan distance-weighted
   class-balanced voting + gerbang 2D `hybrid_margin` (`rejection_v2_1`).
3. Stage 2 (Franchise-Routed Identity Retrieval + Rejection): jika Stage 1 lolos, pencarian
   KNN K=1 diarahkan (`franchise_first`) hanya ke kartu dalam franchise pemenang pada katalog
   35.007 kartu, lalu divalidasi dengan ambang jarak d1 dan rasio pesaing d1/d2 (`decide_identity`).
4. Diagnostic Raw Identity Top-5: bila Stage 1 menolak, kandidat Top-5 mentah tetap bisa dihitung
   secara terpisah (`is_diagnostic_only=True`) agar penyebab kegagalan mudah dianalisis tanpa
   pernah tertukar dengan identifikasi resmi yang diterima.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image

from .features_v2 import GROUP_NAMES, extract_v2
from .knn_v2 import WeightedKNNIndex
from .preprocess import LocalizationResult, preprocess_card
from .preprocess_v2_1 import preprocess_card_v2_1
from .rejection import IdentityRejectionConfig, decide_identity
from .rejection_v2_1 import (
    FranchiseRejectionConfigV21,
    decide_franchise_v2_1,
    query_franchise_diagnostics_v2_1,
)


def format_card_display_name(label: str, row_meta: dict[str, Any] | None) -> str:
    """Mengembalikan nama kartu yang terbaca, dengan fallback '[Catalog ID] ...' bila card_name kosong.

    Diperlukan karena 5.098 baris Pokemon era modern di dataset Kaggle tidak memiliki metadata
    `card_name`, sehingga menampilkan ID set/nomor tetap informatif saat demo.
    """
    meta = row_meta or {}
    name = str(meta.get("card_name", "") or "").strip()
    if name:
        return name
    # Clean fallback: e.g. pokemon::twilight-masquerade/179 -> [Uncaptioned] twilight-masquerade #179
    short = label.split("::", 1)[1] if "::" in label else label
    return f"[Catalog ID] {short}"


@dataclass
class CardMatchOutputV21:
    # Stage 0 / Preprocessing & Localization
    localization: LocalizationResult
    localization_mode: str
    # Stage 1 / Franchise
    franchise_accepted: bool
    franchise_label: str       # "pokemon" | "yugioh" | "unconfirmed_franchise_candidate" | "ambiguous_franchise" | "unknown_unsupported" | "unknown_unusable"
    franchise_status: str
    franchise_acceptance_tier: str
    franchise_raw_prediction: str
    franchise_runner_up: str
    diagnostic_franchise_candidate: str | None
    franchise_mean_k_distance: float
    franchise_winner_mean_k_distance: float
    franchise_runner_up_mean_k_distance: float
    franchise_competing_ratio: float
    franchise_competing_margin: float
    franchise_vote_confidence: float
    franchise_neighbor_counts: dict[str, int]
    franchise_thresholds: dict[str, float]
    franchise_reasons: list[str]
    # Stage 2 / Identity (Accepted / Routed)
    identity_status: str       # "known_match" | "ambiguous_identity" | "unknown_identity" | "not_identified"
    identity_label: str | None
    identity_card_name: str | None
    identity_level: str | None
    identity_d1: float | None
    identity_d2: float | None
    identity_ratio: float | None
    identity_margin: float | None
    identity_reasons: list[str]
    identity_thresholds: dict[str, float]
    routing_used: str          # "franchise_routed" | "unrestricted" | "fallback_unrestricted" | "skipped"
    top_candidates: list[dict[str, Any]]
    # Always-available Diagnostic Raw Identity Top-5 (clearly marked diagnostic-only, NEVER accepted!)
    diagnostic_top_candidates: list[dict[str, Any]]
    diagnostic_id_d1: float | None
    diagnostic_id_d2: float | None
    diagnostic_id_ratio: float | None
    # Explicit Stage-by-Stage Trace & Timing
    decision_trace: list[str]
    timing_ms: dict[str, float]
    model_tag: str


class CardMatchPipelineV21:
    """Pipeline pengenalan dua tahap utama CardMatch v2.2 (dipakai bersama oleh evaluasi formal dan demo)."""

    def __init__(
        self,
        franchise_index: WeightedKNNIndex,
        identity_index: WeightedKNNIndex,
        franchise_rejection: FranchiseRejectionConfigV21,
        identity_rejection: IdentityRejectionConfig,
        illumination_mode: str = "none",
        enable_localization: bool = True,
        routing_mode: str = "franchise_first",
        routing_confidence_floor: float = 0.78,
        compute_diagnostic_top5_on_reject: bool = True,
        model_tag: str = "CardMatch-v2.1",
    ):
        self.franchise_index = franchise_index
        self.identity_index = identity_index
        self.franchise_rejection = franchise_rejection
        self.identity_rejection = identity_rejection
        self.illumination_mode = illumination_mode
        self.enable_localization = enable_localization
        self.routing_mode = routing_mode
        self.routing_confidence_floor = routing_confidence_floor
        self.compute_diagnostic_top5_on_reject = compute_diagnostic_top5_on_reject
        self.model_tag = model_tag

        # Indeks awal baris per franchise agar pencarian competing-ratio Stage 1 dan
        # franchise routing Stage 2 langsung memotong kandidat dalam waktu O(1).
        fr_games = sorted({str(x) for x in franchise_index.labels.tolist()})
        self._fr_class_indices = {g: np.flatnonzero(franchise_index.labels == g) for g in fr_games}

        self._id_game_to_indices: dict[str, np.ndarray] = {}
        for idx, lbl in enumerate(identity_index.labels):
            g = str(lbl).split("::", 1)[0]
            self._id_game_to_indices.setdefault(g, []).append(idx)
        self._id_game_to_indices = {g: np.asarray(v, dtype=np.int64) for g, v in self._id_game_to_indices.items()}

    def _format_candidates(
        self,
        top_indices: list[int],
        top_labels: list[str],
        top_distances: list[float],
        is_diagnostic_only: bool,
    ) -> list[dict[str, Any]]:
        meta_rows = self.identity_index.meta_rows
        out: list[dict[str, Any]] = []
        for rank, (ridx, lbl, dist) in enumerate(zip(top_indices, top_labels, top_distances), 1):
            row_meta = meta_rows[ridx] if meta_rows is not None else {}
            out.append({
                "rank": rank,
                "catalog_index": int(ridx),
                "label": lbl,
                "game": lbl.split("::", 1)[0],
                "card_name": format_card_display_name(lbl, row_meta),
                "raw_card_name": str(row_meta.get("card_name", "") or ""),
                "identity_level": row_meta.get("identity_level", "unknown"),
                "set_code": row_meta.get("set_code", ""),
                "distance": round(float(dist), 5),
                "is_diagnostic_only": bool(is_diagnostic_only),
                "row": row_meta,
            })
        return out

    def _identify_from_feature(
        self,
        feat: np.ndarray,
        loc: LocalizationResult,
        loc_mode: str = "auto_v2_1",
        top_k: int = 5,
        t_pre_ms: float = 0.0,
        t_feat_ms: float = 0.0,
    ) -> CardMatchOutputV21:
        q = feat[None, :]
        trace: list[str] = [
            f"Stage0: loc={loc.status}(conf={loc.confidence:.2f}, area={loc.area_fraction:.2f}, rot={loc.rotated_from_landscape}, usable={loc.quality.usable})"
        ]

        # Stage 1: Klasifikasi Franchise K=5 + gerbang open-set 2D (d_winner, competing_ratio).
        t0 = perf_counter()
        f_diag = query_franchise_diagnostics_v2_1(
            self.franchise_index,
            q,
            k_override=self.franchise_rejection.k_neighbors,
            class_indices=self._fr_class_indices,
        )[0]
        f_dec = decide_franchise_v2_1(f_diag, loc.quality, self.franchise_rejection)
        t_fr_ms = (perf_counter() - t0) * 1000.0

        fr_thresholds = {
            "core_max_dist": f_dec["effective_core_threshold"],
            "shift_max_dist": f_dec["effective_shift_threshold"],
            "shift_max_ratio": f_dec["effective_shift_ratio_threshold"],
            "borderline_max_dist": f_dec["effective_borderline_threshold"],
            "min_vote_confidence": self.franchise_rejection.min_vote_confidence,
        }
        id_thresholds = {
            "max_d1": self.identity_rejection.max_d1,
            "max_ratio_confident": self.identity_rejection.max_ratio_confident,
            "max_ratio_ambiguous": self.identity_rejection.max_ratio_ambiguous,
        }
        trace.append(
            f"Stage1: status={f_dec['status']}(tier={f_dec['acceptance_tier']}, raw={f_dec['raw_prediction']}, "
            f"d_win={f_dec['winner_mean_k_distance']:.3f}, d_run={f_dec['runner_up_mean_k_distance']:.3f}, "
            f"ratio={f_dec['competing_ratio']:.3f}, vote={f_dec['vote_confidence']:.2f})"
        )

        # Jika Stage 1 menolak franchise, lewati identifikasi resmi Stage 2.
        # Kandidat Top-5 mentah tetap bisa dihitung khusus sebagai info diagnostik (is_diagnostic_only=True).
        if not f_dec["accepted"]:
            t_diag0 = perf_counter()
            diag_cands: list[dict[str, Any]] = []
            diag_d1 = diag_d2 = diag_ratio = None
            if self.compute_diagnostic_top5_on_reject and f_dec["status"] != "rejected_unusable_image":
                raw_id = self.identity_index.predict_with_diagnostics(q, top_k_return=top_k, candidate_indices=None)[0]
                diag_cands = self._format_candidates(
                    raw_id.top_indices, raw_id.top_labels, raw_id.top_distances, is_diagnostic_only=True
                )
                diag_d1 = round(float(raw_id.d1), 5)
                diag_d2 = round(float(raw_id.d2_competing), 5)
                diag_ratio = round(float(raw_id.ratio_d1_d2), 4)
            t_diag_ms = (perf_counter() - t_diag0) * 1000.0
            trace.append("Stage2: skipped_official_id(stage1_not_accepted); diagnostic_raw_top5_computed" if diag_cands else "Stage2: skipped_official_id(stage0_or_stage1_rejected)")

            return CardMatchOutputV21(
                localization=loc,
                localization_mode=loc_mode,
                franchise_accepted=False,
                franchise_label=f_dec["franchise"],
                franchise_status=f_dec["status"],
                franchise_acceptance_tier=f_dec["acceptance_tier"],
                franchise_raw_prediction=f_dec["raw_prediction"],
                franchise_runner_up=f_dec["runner_up_franchise"],
                diagnostic_franchise_candidate=f_dec["diagnostic_franchise_candidate"],
                franchise_mean_k_distance=f_dec["mean_k_distance"],
                franchise_winner_mean_k_distance=f_dec["winner_mean_k_distance"],
                franchise_runner_up_mean_k_distance=f_dec["runner_up_mean_k_distance"],
                franchise_competing_ratio=f_dec["competing_ratio"],
                franchise_competing_margin=f_dec["competing_margin"],
                franchise_vote_confidence=f_dec["vote_confidence"],
                franchise_neighbor_counts=f_dec["neighbor_counts"],
                franchise_thresholds=fr_thresholds,
                franchise_reasons=f_dec["reasons"],
                identity_status="not_identified",
                identity_label=None,
                identity_card_name=None,
                identity_level=None,
                identity_d1=None,
                identity_d2=None,
                identity_ratio=None,
                identity_margin=None,
                identity_reasons=[f"skipped_due_to_{f_dec['status']}"],
                identity_thresholds=id_thresholds,
                routing_used="skipped",
                top_candidates=[],
                diagnostic_top_candidates=diag_cands,
                diagnostic_id_d1=diag_d1,
                diagnostic_id_d2=diag_d2,
                diagnostic_id_ratio=diag_ratio,
                decision_trace=trace,
                timing_ms={
                    "preprocess_ms": round(t_pre_ms, 2),
                    "feature_ms": round(t_feat_ms, 2),
                    "franchise_ms": round(t_fr_ms, 2),
                    "identity_ms": 0.0,
                    "diagnostic_top5_ms": round(t_diag_ms, 2),
                    "total_ms": round(t_pre_ms + t_feat_ms + t_fr_ms, 2),
                },
                model_tag=self.model_tag,
            )

        # Stage 2: Franchise lolos -> arahkan pencarian identitas ke subset franchise terkait (franchise routing)
        # lalu terapkan gerbang jarak d1 dan rasio pesaing d1/d2 (`decide_identity`).
        t1 = perf_counter()
        cand_indices = None
        routing_used = "unrestricted"
        if self.routing_mode == "franchise_first":
            cand_indices = self._id_game_to_indices.get(f_dec["franchise"])
            routing_used = "franchise_routed" if cand_indices is not None else "unrestricted"
        elif self.routing_mode == "confidence_fallback":
            if f_dec["vote_confidence"] >= self.routing_confidence_floor:
                cand_indices = self._id_game_to_indices.get(f_dec["franchise"])
                routing_used = "franchise_routed" if cand_indices is not None else "unrestricted"
            else:
                routing_used = "fallback_unrestricted"

        id_diag = self.identity_index.predict_with_diagnostics(q, top_k_return=top_k, candidate_indices=cand_indices)[0]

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

        top_cands = self._format_candidates(
            id_diag.top_indices, id_diag.top_labels, id_diag.top_distances,
            is_diagnostic_only=(id_dec["status"] != "known_match"),
        )
        matched_name = top_cands[0]["card_name"] if (id_dec["status"] == "known_match" and top_cands) else None
        matched_level = top_cands[0]["identity_level"] if (id_dec["status"] == "known_match" and top_cands) else None

        trace.append(
            f"Stage2: routing={routing_used}, status={id_dec['status']}, "
            f"top1={top_cands[0]['label'] if top_cands else 'none'}(d1={id_dec['d1']:.3f}, r={id_dec['ratio']:.3f})"
        )

        return CardMatchOutputV21(
            localization=loc,
            localization_mode=loc_mode,
            franchise_accepted=True,
            franchise_label=f_dec["franchise"],
            franchise_status=f_dec["status"],
            franchise_acceptance_tier=f_dec["acceptance_tier"],
            franchise_raw_prediction=f_dec["raw_prediction"],
            franchise_runner_up=f_dec["runner_up_franchise"],
            diagnostic_franchise_candidate=None,
            franchise_mean_k_distance=f_dec["mean_k_distance"],
            franchise_winner_mean_k_distance=f_dec["winner_mean_k_distance"],
            franchise_runner_up_mean_k_distance=f_dec["runner_up_mean_k_distance"],
            franchise_competing_ratio=f_dec["competing_ratio"],
            franchise_competing_margin=f_dec["competing_margin"],
            franchise_vote_confidence=f_dec["vote_confidence"],
            franchise_neighbor_counts=f_dec["neighbor_counts"],
            franchise_thresholds=fr_thresholds,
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
            identity_thresholds=id_thresholds,
            routing_used=routing_used,
            top_candidates=top_cands,
            diagnostic_top_candidates=top_cands,
            diagnostic_id_d1=id_dec["d1"],
            diagnostic_id_d2=id_dec["d2"],
            diagnostic_id_ratio=id_dec["ratio"],
            decision_trace=trace,
            timing_ms={
                "preprocess_ms": round(t_pre_ms, 2),
                "feature_ms": round(t_feat_ms, 2),
                "franchise_ms": round(t_fr_ms, 2),
                "identity_ms": round(t_id_ms, 2),
                "diagnostic_top5_ms": 0.0,
                "total_ms": round(t_pre_ms + t_feat_ms + t_fr_ms + t_id_ms, 2),
            },
            model_tag=self.model_tag,
        )

    def predict_image(
        self,
        image: Image.Image | np.ndarray,
        top_k: int = 5,
        manual_corners: np.ndarray | list[list[float]] | None = None,
        localization_mode: str = "auto_v2_1",  # "auto_v2_1" | "full_image" | "manual_corners" | "auto_v2"
    ) -> CardMatchOutputV21:
        """Menjalankan inferensi penuh dari gambar mentah (lokalisasi -> ekstraksi fitur -> Stage 1 & Stage 2)."""
        t0 = perf_counter()
        if manual_corners is not None or localization_mode == "manual_corners":
            loc_mode = "manual_corners"
            loc = preprocess_card_v2_1(
                image=image,
                enable_localization=True,
                illumination_mode=self.illumination_mode,
                manual_corners=manual_corners,
            )
        elif localization_mode == "full_image" or not self.enable_localization:
            loc_mode = "full_image"
            loc = preprocess_card_v2_1(
                image=image,
                enable_localization=False,
                illumination_mode=self.illumination_mode,
            )
        elif localization_mode == "auto_v2":
            loc_mode = "auto_v2"
            loc = preprocess_card(
                image=image,
                enable_localization=True,
                illumination_mode=self.illumination_mode,
            )
        else:
            loc_mode = "auto_v2_1"
            loc = preprocess_card_v2_1(
                image=image,
                enable_localization=True,
                illumination_mode=self.illumination_mode,
            )
        t_pre_ms = (perf_counter() - t0) * 1000.0

        t1 = perf_counter()
        feat = extract_v2(loc.normalized_rgb)
        t_feat_ms = (perf_counter() - t1) * 1000.0
        return self._identify_from_feature(
            feat, loc, loc_mode=loc_mode, top_k=top_k, t_pre_ms=t_pre_ms, t_feat_ms=t_feat_ms
        )

    def predict_feature(
        self,
        feat: np.ndarray,
        loc_stub: LocalizationResult,
        top_k: int = 5,
        loc_mode: str = "precomputed",
    ) -> CardMatchOutputV21:
        return self._identify_from_feature(feat, loc_stub, loc_mode=loc_mode, top_k=top_k)

    def explain_weights(self) -> dict[str, dict[str, float]]:
        """Mengembalikan ringkasan bobot aktif tiap feature group pada Stage 1 (Franchise) dan Stage 2 (Identity)."""
        fw = self.franchise_index.group_weights
        iw = self.identity_index.group_weights
        return {
            "franchise_weights": {n: round(float(w), 4) for n, w in zip(GROUP_NAMES, fw)} if fw is not None else {},
            "identity_weights": {n: round(float(w), 4) for n, w in zip(GROUP_NAMES, iw)} if iw is not None else {},
        }
