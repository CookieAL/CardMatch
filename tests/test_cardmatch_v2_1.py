"""Unit test & uji regresi terisolasi untuk modul CardMatch v2.1 (lokalisasi & gerbang open-set 2D).

Mencakup pengujian:
1. Pengurutan sudut aman mendekati rotasi 45 derajat serta penolakan segiempat cekung/rusak.
2. Penolakan sub-kotak ilustrasi/teks lanskap di dalam kartu tegak.
3. Deteksi kartu pada binder gelap yang menempel tepi foto (`dark_bg_fg`).
4. Pelestarian kartu yang memang difoto tidur 90 derajat di atas meja.
5. Gerbang open-set 2D multi-tetangga (`hybrid_margin`, `competing_ratio`, dan tier `unconfirmed`).
6. Ketersediaan kandidat Top-5 diagnostik saat Stage 1 menolak tanpa pernah ditandai diterima.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from tcg.features_v2 import TOTAL_DIM_V2, extract_v2
from tcg.knn_v2 import UNIFORM_GROUP_WEIGHTS, WeightedKNNIndex
from tcg.pipeline_v2_1 import CardMatchPipelineV21, format_card_display_name
from tcg.preprocess import QualityReport
from tcg.preprocess_v2_1 import (
    localize_card_v2_1,
    order_corners_robust,
    quad_iou,
    warp_card_v2_1,
)
from tcg.rejection import IdentityRejectionConfig
from tcg.rejection_v2_1 import (
    FranchiseQueryDiagnosticsV21,
    FranchiseRejectionConfigV21,
    decide_franchise_v2_1,
)


def _make_synthetic_upright_card(w: int = 360, h: int = 504) -> np.ndarray:
    """Create a realistic structured synthetic trading card (yellow border, landscape art box, text lines)."""
    img = np.full((h, w, 3), (235, 200, 60), dtype=np.uint8)  # Yellow border
    # Inner body
    cv2.rectangle(img, (18, 18), (w - 19, h - 19), (225, 228, 215), -1)
    # Header title bar
    cv2.putText(img, "PIKACHU", (28, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2)
    cv2.putText(img, "HP 70", (w - 115, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180, 30, 30), 2)
    # High-contrast landscape artwork box in upper half (ratio ~ 0.68 like Pokemon TCG!)
    ax0, ay0, ax1, ay1 = 26, 68, w - 26, int(h * 0.54)
    cv2.rectangle(img, (ax0, ay0), (ax1, ay1), (20, 20, 20), 4)
    cv2.rectangle(img, (ax0 + 3, ay0 + 3), (ax1 - 3, ay1 - 3), (70, 145, 210), -1)
    cv2.circle(img, ((ax0 + ax1) // 2, (ay0 + ay1) // 2), 48, (245, 215, 40), -1)
    # High-contrast attack text lines in lower half
    for i, yy in enumerate(range(int(h * 0.62), int(h * 0.90), 28)):
        cv2.putText(img, f"Attack Move {i+1}  30x", (32, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2)
    return img


def test_order_corners_robust_45deg_and_degenerate():
    # 45-degree rotated diamond where naive sum/diff can suffer ties
    pts = np.array([[100.0, 20.0], [180.0, 100.0], [100.0, 180.0], [20.0, 100.0]], dtype=np.float32)
    perm = pts[[2, 0, 3, 1]]
    ordered = order_corners_robust(perm)
    assert ordered is not None
    assert ordered.shape == (4, 2)
    # All 4 vertices strictly preserved and convex
    assert len({tuple(p.tolist()) for p in ordered}) == 4
    assert cv2.isContourConvex(ordered)

    # Non-convex chevron must be rejected
    concave = np.array([[10, 10], [200, 10], [80, 80], [10, 200]], dtype=np.float32)
    assert order_corners_robust(concave) is None

    # Duplicate vertices must be rejected
    dup = np.array([[10, 10], [10, 10], [100, 100], [10, 100]], dtype=np.float32)
    assert order_corners_robust(dup) is None


def test_rejects_interior_landscape_artwork_box():
    card = _make_synthetic_upright_card(420, 560)  # aspect 0.75 (3:4 close-up portrait!)
    res = localize_card_v2_1(card)
    assert not res.rotated_from_landscape, "Must NEVER rotate an internal landscape artwork box!"
    assert res.area_fraction >= 0.70 or res.status in ("already_cropped", "fallback_full")
    # If any landscape artwork candidate was proposed, verify it was explicitly rejected
    for c in res.debug_info.get("candidates", []):
        if c["is_landscape"] and c["area_frac"] < 0.60:
            assert c["disposition"] != "selected"


def test_detects_card_on_dark_binder_touching_right_edge():
    # Bright card positioned inside dark 9-pocket binder touching right edge (x_right ~ 0.985)
    canvas = np.full((640, 480, 3), (24, 26, 30), dtype=np.uint8)
    card = _make_synthetic_upright_card(390, 546)
    x0, y0 = 82, 46
    canvas[y0:y0 + card.shape[0], x0:x0 + card.shape[1]] = card
    gt = np.array([
        [x0, y0],
        [x0 + card.shape[1] - 1, y0],
        [x0 + card.shape[1] - 1, y0 + card.shape[0] - 1],
        [x0, y0 + card.shape[0] - 1],
    ], dtype=np.float32)

    res = localize_card_v2_1(canvas)
    assert res.status in ("detected_homography", "detected_minrect")
    assert not res.rotated_from_landscape
    assert res.corners is not None
    iou = quad_iou(res.corners, gt, canvas.shape[0], canvas.shape[1])
    assert iou >= 0.85, f"Expected dark-binder card IoU >= 0.85, got {iou:.3f}"


def test_preserves_rotated_90deg_card_on_desk():
    # Genuine trading card lying sideways (90 deg) on a clean desk surface
    canvas = np.full((640, 480, 3), (135, 105, 78), dtype=np.uint8)
    card = _make_synthetic_upright_card(224, 314)
    card_rot = cv2.rotate(card, cv2.ROTATE_90_CLOCKWISE)  # 314w x 224h
    x0, y0 = (480 - card_rot.shape[1]) // 2, (640 - card_rot.shape[0]) // 2
    canvas[y0:y0 + card_rot.shape[0], x0:x0 + card_rot.shape[1]] = card_rot
    gt = np.array([
        [x0, y0],
        [x0 + card_rot.shape[1] - 1, y0],
        [x0 + card_rot.shape[1] - 1, y0 + card_rot.shape[0] - 1],
        [x0, y0 + card_rot.shape[0] - 1],
    ], dtype=np.float32)

    res = localize_card_v2_1(canvas)
    assert res.status in ("detected_homography", "detected_minrect")
    assert res.rotated_from_landscape is True, "Must still detect & rectify genuinely rotated 90 deg card!"
    assert res.corners is not None
    assert quad_iou(res.corners, gt, 640, 480) >= 0.85


def test_rejection_v2_1_modes_and_unconfirmed_tier():
    cfg = FranchiseRejectionConfigV21(
        mode="hybrid_margin",
        k_neighbors=5,
        voting="distance",
        class_balanced=True,
        global_max_dist=0.40,
        per_franchise_core_max_dist={"pokemon": 0.42, "yugioh": 0.32},
        per_franchise_shift_max_dist={"pokemon": 0.52, "yugioh": 0.38},
        per_franchise_shift_max_ratio={"pokemon": 0.86, "yugioh": 0.86},
        per_franchise_borderline_max_dist={"pokemon": 0.58, "yugioh": 0.44},
        min_vote_confidence=0.60,
        shift_min_vote_confidence=0.80,
        borderline_max_ratio=0.92,
        enable_unconfirmed_tier=True,
    )
    q_ok = QualityReport(160, 224, 0.714, 120.0, 128.0, 45.0, 0.0, 0.0, True, [])
    q_bad = QualityReport(20, 20, 1.0, 0.5, 10.0, 1.0, 0.0, 1.0, False, ["resolution_too_low"])

    # 1. Core manifold acceptance
    d_core = FranchiseQueryDiagnosticsV21("pokemon", "yugioh", 5, 0.36, 0.36, 0.48, 0.75, 0.12, 1.0, {"pokemon": 5}, {"pokemon": 10.0})
    r1 = decide_franchise_v2_1(d_core, q_ok, cfg)
    assert r1["accepted"] is True and r1["acceptance_tier"] == "core_manifold"

    # 2. Shift-zone margin-verified acceptance (above core 0.42, <= shift 0.52, strong ratio 0.82 <= 0.86, vote 1.0 >= 0.80)
    d_shift = FranchiseQueryDiagnosticsV21("pokemon", "yugioh", 5, 0.47, 0.47, 0.57, 0.825, 0.10, 1.0, {"pokemon": 5}, {"pokemon": 8.0})
    r2 = decide_franchise_v2_1(d_shift, q_ok, cfg)
    assert r2["accepted"] is True and r2["acceptance_tier"] == "margin_verified_shift"

    # 3. Shift-zone REJECTED when ratio is weak (like MTG/non-card!) -> falls to unconfirmed or unsupported, NEVER accepted!
    d_mtg = FranchiseQueryDiagnosticsV21("pokemon", "yugioh", 5, 0.47, 0.47, 0.49, 0.959, 0.02, 0.82, {"pokemon": 4, "yugioh": 1}, {"pokemon": 6.0})
    r3 = decide_franchise_v2_1(d_mtg, q_ok, cfg)
    assert r3["accepted"] is False and r3["status"] == "rejected_unsupported_or_noncard"

    # 4. Borderline unconfirmed diagnostic candidate (above shift 0.52, <= borderline 0.58, strong ratio 0.85)
    d_border = FranchiseQueryDiagnosticsV21("pokemon", "yugioh", 5, 0.55, 0.55, 0.65, 0.846, 0.10, 1.0, {"pokemon": 5}, {"pokemon": 7.0})
    r4 = decide_franchise_v2_1(d_border, q_ok, cfg)
    assert r4["accepted"] is False and r4["status"] == "unconfirmed_franchise_candidate"
    assert r4["diagnostic_franchise_candidate"] == "pokemon"

    # 5. Stage-0 unusable image rejected immediately
    r5 = decide_franchise_v2_1(d_core, q_bad, cfg)
    assert r5["accepted"] is False and r5["status"] == "rejected_unusable_image"


def test_pipeline_v2_1_diagnostic_top5_on_stage1_reject():
    rng = np.random.default_rng(42)
    # Build tiny synthetic 2-franchise reference space
    pkm_refs = rng.normal(0.0, 0.02, size=(12, TOTAL_DIM_V2)).astype(np.float32)
    ygo_refs = rng.normal(0.5, 0.02, size=(12, TOTAL_DIM_V2)).astype(np.float32)
    x_ref = np.vstack([pkm_refs, ygo_refs])
    y_fr = ["pokemon"] * 12 + ["yugioh"] * 12
    y_id = [f"pokemon::set/{i}" for i in range(12)] + [f"yugioh::{1000+i}" for i in range(12)]
    meta = [{"card_name": "" if i % 2 == 0 else f"Card {i}", "identity_level": "exact_printing", "set_code": "set"} for i in range(24)]

    fr_idx = WeightedKNNIndex(x_ref, y_fr, metric="group_weighted_l2", group_weights=UNIFORM_GROUP_WEIGHTS, k=5, device="cpu")
    id_idx = WeightedKNNIndex(x_ref, y_id, metric="group_weighted_l2", group_weights=UNIFORM_GROUP_WEIGHTS, k=1, device="cpu", meta_rows=meta)

    f_cfg = FranchiseRejectionConfigV21(
        mode="hybrid_margin", k_neighbors=5, voting="distance", class_balanced=True,
        global_max_dist=0.5,
        per_franchise_core_max_dist={"pokemon": 0.5, "yugioh": 0.5},
        per_franchise_shift_max_dist={"pokemon": 0.6, "yugioh": 0.6},
        per_franchise_shift_max_ratio={"pokemon": 0.85, "yugioh": 0.85},
        per_franchise_borderline_max_dist={"pokemon": 0.7, "yugioh": 0.7},
        min_vote_confidence=0.60, shift_min_vote_confidence=0.80, borderline_max_ratio=0.90,
        enable_unconfirmed_tier=True,
    )
    i_cfg = IdentityRejectionConfig(max_d1=0.5, max_ratio_confident=0.88, max_ratio_ambiguous=0.93, calibration_metrics={})
    pipe = CardMatchPipelineV21(fr_idx, id_idx, f_cfg, i_cfg, illumination_mode="none", compute_diagnostic_top5_on_reject=True)

    # Far out-of-manifold query -> rejected by Stage 1, yet diagnostic_top_candidates MUST be populated & marked diagnostic!
    far_q = np.full(TOTAL_DIM_V2, 2.5, dtype=np.float32)
    q_ok = QualityReport(160, 224, 0.714, 100.0, 128.0, 45.0, 0.0, 0.0, True, [])
    from tcg.preprocess import LocalizationResult
    loc_stub = LocalizationResult(np.zeros((224, 160, 3), dtype=np.uint8), "already_cropped", None, 0.9, False, 1.0, q_ok)
    out = pipe.predict_feature(far_q, loc_stub, top_k=5)

    assert out.franchise_accepted is False
    assert out.identity_status == "not_identified"
    assert out.identity_label is None
    assert out.top_candidates == []
    assert len(out.diagnostic_top_candidates) == 5
    assert all(c["is_diagnostic_only"] is True for c in out.diagnostic_top_candidates)
    assert len(out.decision_trace) == 3

    # Also verify readable fallback display name when card_name is blank
    assert format_card_display_name("pokemon::twilight-masquerade/179", {"card_name": ""}) == "[Catalog ID] twilight-masquerade/179"
    assert format_card_display_name("pokemon::base-set/35", {"card_name": "Magikarp"}) == "Magikarp"
