"""CardMatch v2.1 Context-Aware Card Localization & Multi-Candidate Diagnostics.

Additive module preserving CardMatch v2 (`tcg/preprocess.py`) untouched so that all
v2 feature-cache SHA-256 fingerprints (`meta_v2.json`) remain 100% valid.

Key improvements over CardMatch v2 localization:
1. Robust centroid-angle corner ordering (`order_corners_robust`) avoiding vertex
   collisions near 45-degree rotations and explicitly rejecting non-convex/degenerate quads.
2. Context-aware interior landscape sub-box rejection: detects and rejects horizontal
   artwork windows (e.g., Pokemon illustration box) and lower text/attack boxes inside
   upright portrait photographs instead of rotating a partial fragment 90 degrees.
3. Outer-boundary preference & containment suppression: outer card boundaries enclosing
   smaller internal rectangles suppress the enclosed inner candidates.
4. Majority-side consistent background + dark-binder padded segmentation: allows outer
   card contours to close cleanly even when one edge touches the image frame (e.g., card
   inside a dark 9-pocket binder page or close-up crop).
5. Dominant-line outer border proposal (`HoughLinesP`): recovers clean perspective corners
   even when one corner is partially occluded (e.g., finger tip) or softly blurred.
6. Direct 4-side Lab+gray gradient edge-support validation on every candidate quad.
7. Bounded multi-candidate output & rich visual diagnostic rendering showing rejected
   internal boxes, runner-up candidates, selected quad, scores, and explicit reasons.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .preprocess import (
    CARD_ASPECT_MAX,
    CARD_ASPECT_MIN,
    DEFAULT_SIZE,
    LocalizationResult,
    QualityReport,
    TIGHT_SCAN_ASPECT_MAX,
    TIGHT_SCAN_ASPECT_MIN,
    assess_quality,
    normalize_illumination,
    to_rgb_array,
)

PREPROCESS_V2_1_VERSION = "2.1.0"


@dataclass
class CandidateQuad:
    corners: np.ndarray  # (4, 2) float32 in ORIGINAL image coordinates [TL, TR, BR, BL]
    source: str
    status: str  # detected_homography | detected_minrect | full_image
    score: float
    area_frac: float
    ratio: float
    rectangularity: float
    edge_support: float
    min_side_support: float
    max_tilt_deg: float
    is_landscape: bool
    disposition: str = "valid"  # selected | runner_up | suppressed_interior | rejected_interior_landscape | rejected_low_score | rejected_guard
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in self.corners],
            "source": self.source,
            "status": self.status,
            "score": round(float(self.score), 4),
            "area_frac": round(float(self.area_frac), 4),
            "ratio": round(float(self.ratio), 4),
            "rectangularity": round(float(self.rectangularity), 4),
            "edge_support": round(float(self.edge_support), 4),
            "min_side_support": round(float(self.min_side_support), 4),
            "max_tilt_deg": round(float(self.max_tilt_deg), 2),
            "is_landscape": bool(self.is_landscape),
            "disposition": self.disposition,
            "reason": self.reason,
        }


def order_corners_robust(pts: np.ndarray) -> np.ndarray | None:
    """Order 4 corner coordinates deterministically as clockwise [TL, TR, BR, BL].

    Uses centroid-angle sorting (eliminating vertex collisions near 45 deg) and verifies
    4 distinct points forming a strictly convex, non-degenerate quadrilateral.
    Returns None if the 4 points are degenerate or non-convex.
    """
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    if not np.all(np.isfinite(arr)):
        return None
    # Verify all 4 points are pairwise distinct (> 2 px apart)
    for i in range(4):
        for j in range(i + 1, 4):
            if float(np.linalg.norm(arr[i] - arr[j])) < 2.0:
                return None

    centroid = arr.mean(axis=0)
    # In image coords (+x right, +y down), increasing atan2(y - cy, x - cx) orders points clockwise!
    angles = np.arctan2(arr[:, 1] - centroid[1], arr[:, 0] - centroid[0])
    ordered = arr[np.argsort(angles)]

    # Verify strict convexity via consistent cross-product signs (all > 0 for clockwise in +y-down coords)
    crosses = []
    for i in range(4):
        p0, p1, p2 = ordered[i], ordered[(i + 1) % 4], ordered[(i + 2) % 4]
        v1 = p1 - p0
        v2 = p2 - p1
        crosses.append(float(v1[0] * v2[1] - v1[1] * v2[0]))
    if not (all(c > 1e-2 for c in crosses) or all(c < -1e-2 for c in crosses)):
        return None
    if crosses[0] < 0:
        ordered = ordered[::-1].copy()

    # Rotate cyclic order so TL (minimum x + y, breaking ties by y) is index 0
    sums = ordered[:, 0] + ordered[:, 1]
    tl_idx = int(min(range(4), key=lambda k: (round(float(sums[k]), 3), float(ordered[k, 1]))))
    rect = np.roll(ordered, -tl_idx, axis=0).astype(np.float32)
    return rect


def _quad_dimensions(rect: np.ndarray) -> tuple[float, float]:
    tl, tr, br, bl = rect
    w_top = float(np.linalg.norm(tr - tl))
    w_bot = float(np.linalg.norm(br - bl))
    h_left = float(np.linalg.norm(bl - tl))
    h_right = float(np.linalg.norm(br - tr))
    return 0.5 * (w_top + w_bot), 0.5 * (h_left + h_right)


def _quad_max_tilt_deg(rect: np.ndarray) -> float:
    tl, tr, br, bl = rect
    ang_top = abs(np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0])))
    ang_bot = abs(np.degrees(np.arctan2(br[1] - bl[1], br[0] - bl[0])))
    ang_left = abs(90.0 - abs(np.degrees(np.arctan2(bl[1] - tl[1], bl[0] - tl[0]))))
    ang_right = abs(90.0 - abs(np.degrees(np.arctan2(br[1] - tr[1], br[0] - tr[0]))))
    return float(max(ang_top, ang_bot, ang_left, ang_right))


def warp_card_v2_1(
    rgb: np.ndarray,
    corners: np.ndarray,
    target_size: tuple[int, int] = DEFAULT_SIZE,
) -> tuple[np.ndarray, bool]:
    """Apply homography perspective warp from robustly ordered 4 corners to canonical upright size."""
    rect = order_corners_robust(corners)
    if rect is None:
        raise ValueError("Cannot warp degenerate or non-convex quadrilateral corners.")
    est_w, est_h = _quad_dimensions(rect)
    rotated = False
    if est_w > est_h * 1.08:
        rotated = True
        rect = np.array([rect[1], rect[2], rect[3], rect[0]], dtype=np.float32)
    tw, th = target_size
    dst = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(rgb, M, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(warped, dtype=np.uint8), rotated


def _bbox_iou(q1: np.ndarray, q2: np.ndarray) -> float:
    x0 = max(float(q1[:, 0].min()), float(q2[:, 0].min()))
    y0 = max(float(q1[:, 1].min()), float(q2[:, 1].min()))
    x1 = min(float(q1[:, 0].max()), float(q2[:, 0].max()))
    y1 = min(float(q1[:, 1].max()), float(q2[:, 1].max()))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    a1 = max(1e-6, (float(q1[:, 0].max()) - float(q1[:, 0].min())) * (float(q1[:, 1].max()) - float(q1[:, 1].min())))
    a2 = max(1e-6, (float(q2[:, 0].max()) - float(q2[:, 0].min())) * (float(q2[:, 1].max()) - float(q2[:, 1].min())))
    return float(inter / max(1e-6, a1 + a2 - inter))


def quad_iou(q1: np.ndarray, q2: np.ndarray, img_h: int, img_w: int, eval_dim: int = 128) -> float:
    """Compute rasterized IoU between two quads (in original image coords) with fast bbox precheck."""
    if _bbox_iou(q1, q2) <= 0.0:
        return 0.0
    scale = min(1.0, float(eval_dim) / max(1, max(img_h, img_w)))
    mh = max(16, int(round(img_h * scale)))
    mw = max(16, int(round(img_w * scale)))
    m1 = np.zeros((mh, mw), dtype=np.uint8)
    m2 = np.zeros((mh, mw), dtype=np.uint8)
    cv2.fillPoly(m1, [np.round(np.asarray(q1, dtype=np.float32) * scale).astype(np.int32)], 255)
    cv2.fillPoly(m2, [np.round(np.asarray(q2, dtype=np.float32) * scale).astype(np.int32)], 255)
    inter = int(np.count_nonzero(m1 & m2))
    union = int(np.count_nonzero(m1 | m2))
    return float(inter / union) if union > 0 else 0.0


def _quad_containment(inner_q: np.ndarray, outer_q: np.ndarray, h: int, w: int) -> float:
    """Fraction of inner_q area lying inside outer_q (at working resolution)."""
    if _bbox_iou(inner_q, outer_q) <= 0.0:
        return 0.0
    scale = min(1.0, 96.0 / max(1, max(h, w)))
    mh = max(16, int(round(h * scale)))
    mw = max(16, int(round(w * scale)))
    m_in = np.zeros((mh, mw), dtype=np.uint8)
    m_out = np.zeros((mh, mw), dtype=np.uint8)
    cv2.fillPoly(m_in, [np.round(inner_q * scale).astype(np.int32)], 255)
    cv2.fillPoly(m_out, [np.round(outer_q * scale).astype(np.int32)], 255)
    area_in = int(np.count_nonzero(m_in))
    if area_in == 0:
        return 0.0
    inter = int(np.count_nonzero(m_in & m_out))
    return float(inter / area_in)


def _compute_lab_gradient_map(work_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute combined CIE Lab + grayscale gradient magnitude map (uint8), binary edges, and dilated edge support."""
    lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_sm = cv2.GaussianBlur(lab[:, :, 0], (5, 5), 0)
    a_sm = cv2.GaussianBlur(lab[:, :, 1], (5, 5), 0)
    b_sm = cv2.GaussianBlur(lab[:, :, 2], (5, 5), 0)

    def _sobel_mag(ch: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
        return np.hypot(gx, gy)

    mag_l = _sobel_mag(l_sm)
    mag_a = _sobel_mag(a_sm) * 1.65
    mag_b = _sobel_mag(b_sm) * 1.65
    mag = np.maximum(mag_l, np.maximum(mag_a, mag_b))
    p99 = float(np.percentile(mag, 99.0)) + 1e-5
    mag_u8 = np.clip((mag / p99) * 255.0, 0, 255).astype(np.uint8)
    thr = max(24.0, float(np.percentile(mag_u8, 82.0)))
    strong_edges = (mag_u8 >= thr).astype(np.uint8) * 255
    thr_sup = max(28.0, float(np.percentile(mag_u8, 78.0)))
    edge_bin = (mag_u8 >= thr_sup).astype(np.uint8)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    edge_dil = cv2.dilate(edge_bin, k7, iterations=1)
    return mag_u8, strong_edges, edge_dil


def _quad_edge_support(rect: np.ndarray, edge_dil: np.ndarray, h: int, w: int) -> tuple[float, float, list[float]]:
    """Measure direct gradient edge support along all 4 sides using precomputed dilated edge map."""
    side_scores: list[float] = []
    ts = np.linspace(0.08, 0.92, 24)
    for i in range(4):
        p0 = rect[i]
        p1 = rect[(i + 1) % 4]
        pts = p0[None, :] * (1.0 - ts[:, None]) + p1[None, :] * ts[:, None]
        xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        near_border = (
            (xs <= 4).mean() > 0.75
            or (xs >= w - 5).mean() > 0.75
            or (ys <= 4).mean() > 0.75
            or (ys >= h - 5).mean() > 0.75
        )
        grad_hit = float(edge_dil[ys, xs].mean())
        side_sc = max(grad_hit, 0.58) if near_border else grad_hit
        side_scores.append(side_sc)
    return float(np.mean(side_scores)), float(np.min(side_scores)), side_scores


def _padded_majority_bg_masks(work_rgb: np.ndarray) -> list[tuple[str, np.ndarray, int]]:
    """Build foreground masks resilient to cards touching 1-2 image borders and dark binders/sleeves.

    Returns list of (tag, binary_mask_padded, pad_px).
    """
    h, w = work_rgb.shape[:2]
    lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    bw = max(3, int(round(min(h, w) * 0.035)))

    strips = {
        "top": lab[:bw, :, :].reshape(-1, 3),
        "bot": lab[-bw:, :, :].reshape(-1, 3),
        "left": lab[bw:-bw, :bw, :].reshape(-1, 3),
        "right": lab[bw:-bw, -bw:, :].reshape(-1, 3),
    }
    meds = {k: np.median(v, axis=0) for k, v in strips.items()}

    # Find largest mutually consistent subset of border sides (Lab dist <= 30)
    names = list(strips.keys())
    best_group = names
    best_size = 0
    for anchor in names:
        grp = [n for n in names if float(np.linalg.norm(meds[n] - meds[anchor])) <= 30.0]
        if len(grp) > best_size:
            best_size = len(grp)
            best_group = grp

    masks: list[tuple[str, np.ndarray, int]] = []
    pad = 14
    k7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    # Mask 1: Majority-side Lab distance foreground mask (padded with estimated bg color)
    if best_size >= 2:
        bg_pixels = np.concatenate([strips[n] for n in best_group], axis=0)
        bg_med = np.median(bg_pixels, axis=0)
        bg_mad = np.median(np.abs(bg_pixels - bg_med), axis=0) + 1.0
        dist = np.linalg.norm((lab - bg_med) / np.maximum(bg_mad, 4.5), axis=2)
        dist_u8 = np.clip(dist * 22.0, 0, 255).astype(np.uint8)
        dist_blur = cv2.GaussianBlur(dist_u8, (5, 5), 0)
        _, fg = cv2.threshold(dist_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg_frac = float(np.mean(fg > 0))
        if 0.05 <= fg_frac <= 0.96:
            # Verify majority background sides are mostly background (not inverted)
            bg_side_fg = float(np.mean([
                np.mean(fg[:bw, :] > 0) if n == "top" else
                np.mean(fg[-bw:, :] > 0) if n == "bot" else
                np.mean(fg[:, :bw] > 0) if n == "left" else
                np.mean(fg[:, -bw:] > 0)
                for n in best_group
            ]))
            if bg_side_fg < 0.55:
                fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k7, iterations=2)
                fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k7, iterations=1)
                fg_pad = cv2.copyMakeBorder(fg, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
                masks.append(("lab_fg_padded", fg_pad, pad))

    # Mask 2: Dark-surface / black-binder / dark-playmat foreground mask (padded)
    # Specifically handles dark textured 9-pocket binder pages where >= 2 sides have low luminance.
    side_l = {n: float(meds[n][0]) for n in names}
    dark_sides = [n for n in names if side_l[n] < 85.0]
    center_l = float(np.median(lab[int(h * 0.25):int(h * 0.75), int(w * 0.25):int(w * 0.75), 0]))
    if len(dark_sides) >= 2:
        dark_l = float(np.median([side_l[n] for n in dark_sides]))
        if center_l - dark_l >= 28.0:
            l_blur = cv2.GaussianBlur(lab[:, :, 0], (5, 5), 0)
            # Also combine colorfulness (distance from neutral gray in a*, b*) so dark card artwork
            # with saturated colors stays foreground even if luminance dips locally.
            chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
            l_thr = dark_l + 0.30 * (center_l - dark_l)
            fg_dark = ((l_blur > l_thr) | ((l_blur > dark_l + 10.0) & (chroma > 16.0))).astype(np.uint8) * 255
            fg_frac = float(np.mean(fg_dark > 0))
            if 0.08 <= fg_frac <= 0.96:
                fg_dark = cv2.morphologyEx(fg_dark, cv2.MORPH_CLOSE, k7, iterations=2)
                fg_dark = cv2.morphologyEx(fg_dark, cv2.MORPH_OPEN, k7, iterations=1)
                # Fill interior holes of the largest bright card region
                fg_pad = cv2.copyMakeBorder(fg_dark, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
                masks.append(("dark_bg_fg", fg_pad, pad))

    return masks


def _intersect_lines(line1: tuple[float, float, float, float], line2: tuple[float, float, float, float]) -> np.ndarray | None:
    """Intersect two lines given as (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = line1
    x3, y3, x4, y4 = line2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-4:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return np.array([px, py], dtype=np.float32)


def _dominant_line_quad_proposals(edges_u8: np.ndarray, h: int, w: int) -> list[tuple[np.ndarray, str]]:
    """Propose outer card quadrilaterals by intersecting dominant near-border line segments.

    Handles cards filling 55%-98% of the frame even when a corner is partially occluded
    (e.g., thumb/finger tip) or touches an image border.
    """
    # Skip dense cluttered texture carpets (e.g. brick/grass/foliage non-cards) where HoughLinesP is noisy & slow
    if float(np.mean(edges_u8 > 0)) > 0.28:
        return []
    min_len = max(24, int(round(min(h, w) * 0.16)))
    raw_lines = cv2.HoughLinesP(
        edges_u8,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=48,
        minLineLength=min_len,
        maxLineGap=max(10, int(round(min(h, w) * 0.04))),
    )
    if raw_lines is None or len(raw_lines) < 4:
        return []
    segs = raw_lines.reshape(-1, 4)
    if len(segs) > 400:
        lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
        segs = segs[np.argsort(lens)[-400:]]

    top_lines: list[tuple[float, tuple[float, float, float, float]]] = []
    bot_lines: list[tuple[float, tuple[float, float, float, float]]] = []
    left_lines: list[tuple[float, tuple[float, float, float, float]]] = []
    right_lines: list[tuple[float, tuple[float, float, float, float]]] = []

    for seg in segs:
        x1, y1, x2, y2 = [float(v) for v in seg]
        length = float(np.hypot(x2 - x1, y2 - y1))
        ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        ang = min(ang, 180.0 - ang)  # [0..90]
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        if ang <= 20.0:
            # Near-horizontal: strongly prefer outermost long segments in top 26% / bottom 26%
            if my < 0.26 * h:
                outer_weight = length * (1.0 + 1.45 * (1.0 - my / (0.26 * h)))
                top_lines.append((outer_weight, (x1, y1, x2, y2)))
            elif my > 0.74 * h:
                outer_weight = length * (1.0 + 1.45 * ((my - 0.74 * h) / (0.26 * h)))
                bot_lines.append((outer_weight, (x1, y1, x2, y2)))
        elif ang >= 70.0:
            # Near-vertical: strongly prefer outermost long segments in left 26% / right 26%
            if mx < 0.26 * w:
                outer_weight = length * (1.0 + 1.45 * (1.0 - mx / (0.26 * w)))
                left_lines.append((outer_weight, (x1, y1, x2, y2)))
            elif mx > 0.74 * w:
                outer_weight = length * (1.0 + 1.45 * ((mx - 0.74 * w) / (0.26 * w)))
                right_lines.append((outer_weight, (x1, y1, x2, y2)))

    if not (top_lines and bot_lines and left_lines and right_lines):
        return []

    def _top_distinct(lines_list: list[tuple[float, tuple[float, float, float, float]]], axis: int, sep: float) -> list[tuple[float, float, float, float]]:
        lines_list.sort(key=lambda t: t[0], reverse=True)
        picked: list[tuple[float, float, float, float]] = []
        picked_pos: list[float] = []
        for _, seg in lines_list:
            pos = 0.5 * (seg[axis] + seg[axis + 2])
            if all(abs(pos - pp) >= sep for pp in picked_pos):
                picked.append(seg)
                picked_pos.append(pos)
                if len(picked) >= 2:
                    break
        return picked

    tops = _top_distinct(top_lines, axis=1, sep=0.05 * h)
    bots = _top_distinct(bot_lines, axis=1, sep=0.05 * h)
    lefts = _top_distinct(left_lines, axis=0, sep=0.05 * w)
    rights = _top_distinct(right_lines, axis=0, sep=0.05 * w)

    proposals: list[tuple[np.ndarray, str]] = []
    for tl_line in tops:
        for bl_line in bots:
            for l_line in lefts:
                for r_line in rights:
                    p_tl = _intersect_lines(tl_line, l_line)
                    p_tr = _intersect_lines(tl_line, r_line)
                    p_br = _intersect_lines(bl_line, r_line)
                    p_bl = _intersect_lines(bl_line, l_line)
                    if any(p is None for p in (p_tl, p_tr, p_br, p_bl)):
                        continue
                    quad = np.stack([p_tl, p_tr, p_br, p_bl], axis=0)
                    # Reject wildly out-of-frame intersections
                    if (
                        np.min(quad[:, 0]) < -0.06 * w
                        or np.max(quad[:, 0]) > 1.06 * w
                        or np.min(quad[:, 1]) < -0.06 * h
                        or np.max(quad[:, 1]) > 1.06 * h
                    ):
                        continue
                    quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
                    quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
                    proposals.append((quad, "dominant_lines"))
                    if len(proposals) >= 8:
                        return proposals
    return proposals


def _is_interior_landscape_subbox(
    rect: np.ndarray,
    work_rgb: np.ndarray,
    grad_u8: np.ndarray,
    area_frac: float,
    max_tilt_deg: float,
) -> tuple[bool, str]:
    """Context-aware rejection of internal landscape artwork/text boxes inside upright portrait cards.

    Distinguishes:
    - FALSE POSITIVE: Horizontal artwork window (upper half) or text/attack box (lower half)
      spanning most of the width of a close-up upright portrait card, where structured card
      content (text/artwork/vertical outer border edges) continues outside the box.
    - TRUE POSITIVE: A genuine trading card lying horizontally (rotated 90 deg) on a desk/table,
      where the exterior above & below is uniform/background surface rather than the rest of the card.
    """
    h, w = work_rgb.shape[:2]
    img_ar = w / max(1, h)
    ew, eh = _quad_dimensions(rect)
    is_landscape = ew > eh * 1.08

    if not is_landscape:
        return False, ""
    if not (0.52 <= img_ar <= 0.88):
        return False, ""
    if max_tilt_deg > 34.0 or area_frac > 0.64:
        return False, ""

    xs = rect[:, 0] / max(1, w)
    ys = rect[:, 1] / max(1, h)
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    x_span = x_max - x_min
    y_center = 0.5 * (y_min + y_max)

    # Interior artwork/text boxes of close-up upright cards span >= 64% of image width
    if x_span < 0.64:
        return False, ""

    # Determine whether candidate sits in upper half (artwork box) or lower half (text box)
    is_upper_box = (y_center < 0.43) or (y_min < 0.14 and y_max < 0.72)
    is_lower_box = (y_center > 0.57) or (y_max > 0.86 and y_min > 0.28)
    if not (is_upper_box or is_lower_box):
        return False, ""

    # Inspect the opposite exterior half inside the candidate's horizontal span [x0, x1]
    x0 = max(0, int(round(x_min * w)))
    x1 = min(w, int(round(x_max * w)))
    if x1 - x0 < 16:
        return False, ""

    if is_upper_box:
        ey0 = min(h - 1, int(round((y_max + 0.03) * h)))
        ey1 = max(ey0 + 1, int(round(0.97 * h)))
        zone_name = "below_upper_box"
    else:
        ey0 = int(round(0.03 * h))
        ey1 = max(ey0 + 1, int(round((y_min - 0.03) * h)))
        zone_name = "above_lower_box"

    if ey1 - ey0 < int(0.16 * h):
        return False, ""

    ext_rgb = work_rgb[ey0:ey1, x0:x1]
    ext_grad = grad_u8[ey0:ey1, x0:x1]
    ext_gray = cv2.cvtColor(ext_rgb, cv2.COLOR_RGB2GRAY)

    # Measure structured card-content signal in the opposite exterior half
    ext_edges = cv2.Canny(ext_gray, 35, 110)
    ext_edge_density = float(np.mean(ext_edges > 0))
    ext_grad_high = float(np.mean(ext_grad >= 42))
    ext_std = float(ext_gray.std())

    # Check if the candidate touches or nearly touches BOTH left and right sides of the image
    # (which makes a genuinely rotated horizontal card have almost zero side margin while an
    # upright close-up card naturally fills the width!)
    tight_horizontal_fit = (x_span >= 0.78)

    # Check if outer left/right vertical borders continue into the opposite exterior half
    lab_ext = cv2.cvtColor(ext_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    cand_y0 = max(0, int(round(y_min * h)))
    cand_y1 = min(h, int(round(y_max * h)))
    cand_rgb = work_rgb[cand_y0:cand_y1, x0:x1]
    # Check color/brightness consistency between side rim of candidate and side rim of exterior
    rim_w = max(4, int(round(0.06 * w)))
    left_rim_cand = work_rgb[cand_y0:cand_y1, max(0, x0 - rim_w):min(w, x0 + rim_w)]
    left_rim_ext = work_rgb[ey0:ey1, max(0, x0 - rim_w):min(w, x0 + rim_w)]
    rim_similar = False
    if left_rim_cand.size > 0 and left_rim_ext.size > 0:
        lc = cv2.cvtColor(left_rim_cand, cv2.COLOR_RGB2LAB).reshape(-1, 3)
        le = cv2.cvtColor(left_rim_ext, cv2.COLOR_RGB2LAB).reshape(-1, 3)
        rim_dist = float(np.linalg.norm(np.median(lc, axis=0) - np.median(le, axis=0)))
        rim_similar = rim_dist < 28.0

    # High confidence interior sub-box if structured card graphics/text occupy the opposite half
    has_structured_exterior = (
        (ext_edge_density >= 0.025 and ext_std >= 16.0)
        or (ext_grad_high >= 0.16 and ext_std >= 16.0)
    )
    if has_structured_exterior and (tight_horizontal_fit or rim_similar or abs(y_center - 0.5) >= 0.16):
        return (
            True,
            f"interior_landscape_subbox({zone_name}, x_span={x_span:.2f}, y_c={y_center:.2f}, "
            f"ext_edge={ext_edge_density:.3f}, ext_grad={ext_grad_high:.2f})",
        )
    return False, ""


def _border_looks_like_card_frame_v2_1(work_rgb: np.ndarray, grad_u8: np.ndarray) -> bool:
    """Robust tight-scan / close-up card frame check tolerant to moderate phone blur."""
    h, w = work_rgb.shape[:2]
    aspect = w / max(1, h)
    if not (TIGHT_SCAN_ASPECT_MIN <= aspect <= TIGHT_SCAN_ASPECT_MAX):
        return False
    # Use both Canny and Lab gradient so soft-focus close-ups (like Magikarp) still register card text/art
    gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    top_e = float(np.mean(edges[int(h * 0.04):int(h * 0.15), int(w * 0.08):int(w * 0.92)] > 0))
    bot_e = float(np.mean(edges[int(h * 0.83):int(h * 0.96), int(w * 0.08):int(w * 0.92)] > 0))
    top_g = float(np.mean(grad_u8[int(h * 0.04):int(h * 0.15), int(w * 0.08):int(w * 0.92)] >= 36))
    bot_g = float(np.mean(grad_u8[int(h * 0.83):int(h * 0.96), int(w * 0.08):int(w * 0.92)] >= 36))
    outer_rim = float(np.mean(np.concatenate([
        edges[:max(2, int(h * 0.02)), :].ravel(),
        edges[-max(2, int(h * 0.02)):, :].ravel(),
    ]) > 0))
    return ((top_e > 0.028 and bot_e > 0.028) or (top_g > 0.12 and bot_g > 0.12)) and outer_rim < 0.25


def _full_image_looks_like_closeup_card(work_rgb: np.ndarray, grad_u8: np.ndarray) -> bool:
    """Detect whether an image with aspect in [0.64, 0.78] is already a close-up card filling the frame."""
    h, w = work_rgb.shape[:2]
    aspect = w / max(1, h)
    if not (0.64 <= aspect <= 0.78):
        return False
    # Check that structured card content exists near top, bottom, left, and right interior bands
    # (whereas a card sitting small on a desk has uniform/empty bands near the outer 6-16% border)
    top_g = float(np.mean(grad_u8[int(h * 0.05):int(h * 0.16), int(w * 0.10):int(w * 0.90)] >= 32))
    bot_g = float(np.mean(grad_u8[int(h * 0.82):int(h * 0.95), int(w * 0.10):int(w * 0.90)] >= 32))
    mid_g = float(np.mean(grad_u8[int(h * 0.20):int(h * 0.80), int(w * 0.10):int(w * 0.90)] >= 32))
    # Also check that left/right outer 8% strips aren't drastically darker than center (e.g. black binder!)
    lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_left = float(np.median(lab[:, :max(4, int(0.08 * w)), 0]))
    l_right = float(np.median(lab[:, -max(4, int(0.08 * w)):, 0]))
    l_center = float(np.median(lab[int(0.25 * h):int(0.75 * h), int(0.25 * w):int(0.75 * w), 0]))
    if min(l_left, l_right) < 65.0 and (l_center - min(l_left, l_right)) > 45.0:
        return False
    return (top_g >= 0.09 and bot_g >= 0.09 and mid_g >= 0.12)


def _quad_looks_like_printed_inner_frame(rect: np.ndarray, img_w: int, img_h: int) -> bool:
    if not (TIGHT_SCAN_ASPECT_MIN <= img_w / max(1, img_h) <= TIGHT_SCAN_ASPECT_MAX):
        return False
    if _quad_max_tilt_deg(rect) > 4.2:
        return False
    xs = rect[:, 0] / max(1, img_w)
    ys = rect[:, 1] / max(1, img_h)
    left_m = float(min(xs[0], xs[3]))
    right_m = float(1.0 - max(xs[1], xs[2]))
    top_m = float(min(ys[0], ys[1]))
    bot_m = float(1.0 - max(ys[2], ys[3]))
    return (max(left_m, right_m, top_m, bot_m) <= 0.14) and (abs(left_m - right_m) <= 0.06) and (abs(top_m - bot_m) <= 0.06)


def _evaluate_candidate(
    quad_work: np.ndarray,
    contour_area: float,
    source_tag: str,
    status_tag: str,
    work_rgb: np.ndarray,
    grad_u8: np.ndarray,
    edge_dil: np.ndarray,
    scale: float,
    orig_h: int,
    orig_w: int,
) -> CandidateQuad | None:
    """Validate geometric sanity, edge support, and context rules for a candidate quad."""
    h, w = work_rgb.shape[:2]
    rect = order_corners_robust(quad_work)
    if rect is None:
        return None
    quad_area = float(cv2.contourArea(rect))
    total_area = float(h * w)
    area_frac = quad_area / max(1.0, total_area)
    if area_frac < 0.055 or area_frac > 0.992:
        return None

    ew, eh = _quad_dimensions(rect)
    if min(ew, eh) < 24.0:
        return None
    ratio = min(ew, eh) / max(ew, eh)
    if not (CARD_ASPECT_MIN <= ratio <= CARD_ASPECT_MAX):
        return None

    rectangularity = min(contour_area, quad_area) / max(contour_area, quad_area, 1.0)
    if rectangularity < 0.72:
        return None

    # Interior angle sanity (58 deg .. 122 deg)
    for i in range(4):
        p0, p1, p2 = rect[(i - 1) % 4], rect[i], rect[(i + 1) % 4]
        v1, v2 = p0 - p1, p2 - p1
        cos_a = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))
        if abs(cos_a) > 0.53:
            return None

    edge_support, min_side_support, _ = _quad_edge_support(rect, edge_dil, h, w)
    if min_side_support < 0.16 or edge_support < 0.28:
        return None

    max_tilt = _quad_max_tilt_deg(rect)
    is_landscape = bool(ew > eh * 1.08)

    aspect_err = abs(ratio - 0.701)
    aspect_score = max(0.0, 1.0 - aspect_err / 0.18)
    area_score = min(1.0, area_frac / 0.65)
    score = 0.34 * aspect_score + 0.28 * rectangularity + 0.22 * area_score + 0.16 * edge_support

    if source_tag in ("lab_fg_padded", "dark_bg_fg") and edge_support >= 0.45:
        score += 0.04
    if status_tag == "detected_minrect":
        score -= 0.06

    # Context-aware interior landscape sub-box rejection
    is_subbox, sub_reason = _is_interior_landscape_subbox(rect, work_rgb, grad_u8, area_frac, max_tilt)

    orig_corners = (rect / scale).astype(np.float32)
    orig_corners[:, 0] = np.clip(orig_corners[:, 0], 0, orig_w - 1)
    orig_corners[:, 1] = np.clip(orig_corners[:, 1], 0, orig_h - 1)

    return CandidateQuad(
        corners=orig_corners,
        source=source_tag,
        status=status_tag,
        score=float(min(1.0, max(0.0, score))),
        area_frac=float(area_frac),
        ratio=float(ratio),
        rectangularity=float(rectangularity),
        edge_support=float(edge_support),
        min_side_support=float(min_side_support),
        max_tilt_deg=float(max_tilt),
        is_landscape=is_landscape,
        disposition="rejected_interior_landscape" if is_subbox else "valid",
        reason=sub_reason,
    )


def _find_card_candidates_v2_1(
    work_rgb: np.ndarray,
    grad_u8: np.ndarray,
    strong_edges: np.ndarray,
    edge_dil: np.ndarray,
    scale: float,
    orig_h: int,
    orig_w: int,
    allow_line_fallback: bool = True,
) -> list[CandidateQuad]:
    """Generate and validate multi-strategy candidate quads with outer-boundary preference.

    Tier 1 (Primary): Angle-invariant contour & foreground detectors (Canny auto/low, Lab gradient,
                      adaptive threshold, padded majority-side Lab foreground, dark-binder mask).
    Tier 2 (Fallback): Dominant-line outer-border quad intersection — invoked ONLY when no valid
                       Tier-1 contour reaches score >= 0.62 (e.g., partial corner occlusion or
                       shadow-broken close-up outer borders), preventing hallucinated axis-aligned
                       rectangles over tilted tabletop cards.
    """
    h, w = work_rgb.shape[:2]
    gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.bilateralFilter(gray, 7, 50, 50)
    med = float(np.median(blur))

    edge_maps: list[tuple[str, np.ndarray, int, bool]] = [
        ("canny_auto", cv2.Canny(blur, max(15, int(0.55 * med)), min(240, max(60, int(1.35 * med)))), 0, False),
        ("canny_low", cv2.Canny(blur, 25, 95), 0, False),
        ("adaptive", cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 19, 5), 0, False),
    ]

    for tag, fg_pad, pad in _padded_majority_bg_masks(work_rgb):
        edge_maps.append((tag, fg_pad, pad, True))

    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    raw_cands: list[CandidateQuad] = []

    for tag, bmap, pad, is_fg in edge_maps:
        if not is_fg:
            closed = cv2.morphologyEx(cv2.dilate(bmap, k3, iterations=1), cv2.MORPH_CLOSE, k5, iterations=1)
        else:
            closed = bmap

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 0.055 * h * w:
                continue
            hull = cv2.convexHull(cnt)
            hull_peri = cv2.arcLength(hull, True)
            found_poly = False
            for eps in (0.02, 0.03, 0.045, 0.06):
                approx = cv2.approxPolyDP(hull, eps * hull_peri, True)
                if len(approx) == 4:
                    quad = approx.reshape(4, 2).astype(np.float32)
                    if pad > 0:
                        quad = quad - float(pad)
                        quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
                        quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
                    cand = _evaluate_candidate(
                        quad, area, tag, "detected_homography", work_rgb, grad_u8, edge_dil, scale, orig_h, orig_w
                    )
                    if cand is not None:
                        raw_cands.append(cand)
                        found_poly = True
                        break
            if not found_poly:
                box = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
                if pad > 0:
                    box = box - float(pad)
                    box[:, 0] = np.clip(box[:, 0], 0, w - 1)
                    box[:, 1] = np.clip(box[:, 1], 0, h - 1)
                cand = _evaluate_candidate(
                    box, area, tag + "_minrect", "detected_minrect", work_rgb, grad_u8, edge_dil, scale, orig_h, orig_w
                )
                if cand is not None:
                    raw_cands.append(cand)

    # Check best Tier-1 valid contour score before invoking Tier-2 dominant-line fallback
    best_tier1 = max((c.score for c in raw_cands if c.disposition == "valid"), default=0.0)
    if allow_line_fallback and best_tier1 < 0.62:
        combined_edges = cv2.bitwise_or(edge_maps[0][1], strong_edges)
        for line_quad, ltag in _dominant_line_quad_proposals(combined_edges, h, w):
            q_area = float(cv2.contourArea(line_quad.astype(np.float32)))
            # Use calibrated baseline rectangularity (0.85 * q_area) instead of artificial 1.0
            cand = _evaluate_candidate(
                line_quad, q_area * 0.85, ltag, "detected_homography", work_rgb, grad_u8, edge_dil, scale, orig_h, orig_w
            )
            if cand is not None and cand.disposition == "valid":
                # Strict quality gate for line-intersection proposals (prevents desk-grain hallucinations)
                if cand.area_frac >= 0.58 and cand.edge_support >= 0.64 and cand.min_side_support >= 0.45:
                    raw_cands.append(cand)

    # Deduplicate near-identical quads (IoU >= 0.88), keeping highest-scoring per disposition class
    raw_cands.sort(key=lambda c: (c.disposition == "valid", c.score), reverse=True)
    deduped: list[CandidateQuad] = []
    for c in raw_cands:
        dup = False
        for kept in deduped:
            if kept.disposition == c.disposition and _bbox_iou(c.corners, kept.corners) >= 0.78:
                if quad_iou(c.corners, kept.corners, orig_h, orig_w, eval_dim=96) >= 0.88:
                    dup = True
                    break
        if not dup:
            deduped.append(c)

    # Outer-boundary containment preference: if a HIGH-QUALITY outer quad A encloses quad B,
    # suppress B as an internal contour! Never allow a weaker/low-edge/minrect background blob
    # to suppress a sharper, higher-scoring card contour.
    valid_cands = [c for c in deduped if c.disposition == "valid"]
    for i, c_in in enumerate(valid_cands):
        q_in_w = c_in.corners * scale
        for j, c_out in enumerate(valid_cands):
            if i == j:
                continue
            if (
                c_out.status == "detected_homography"
                and c_out.area_frac >= 1.22 * c_in.area_frac
                and c_out.rectangularity >= 0.80
                and c_out.edge_support >= max(0.55, c_in.edge_support - 0.10)
                and c_out.score >= c_in.score - 0.04
            ):
                q_out_w = c_out.corners * scale
                cont = _quad_containment(q_in_w, q_out_w, h, w)
                if cont >= 0.78:
                    c_in.disposition = "suppressed_interior"
                    c_in.reason = (
                        f"enclosed_by_outer_quad(src={c_out.source}, outer_area={c_out.area_frac:.2f}, "
                        f"containment={cont:.2f})"
                    )
                    break

    return deduped


def localize_card_v2_1(
    image: Image.Image | np.ndarray,
    target_size: tuple[int, int] = DEFAULT_SIZE,
    manual_corners: np.ndarray | list[list[float]] | None = None,
    enable_localization: bool = True,
) -> LocalizationResult:
    """CardMatch v2.1 context-aware card localization with bounded multi-candidate diagnostics."""
    rgb = to_rgb_array(image)
    quality = assess_quality(rgb)
    h, w = rgb.shape[:2]
    tw, th = target_size
    img_ar = w / max(1, h)

    if manual_corners is not None:
        corners = order_corners_robust(np.asarray(manual_corners, dtype=np.float32))
        if corners is None:
            raise ValueError("Supplied manual_corners are degenerate or non-convex.")
        warped, rotated = warp_card_v2_1(rgb, corners, target_size)
        area_frac = float(cv2.contourArea(corners)) / max(1.0, float(h * w))
        return LocalizationResult(
            normalized_rgb=warped,
            status="manual_crop",
            corners=corners,
            confidence=1.0,
            rotated_from_landscape=rotated,
            area_fraction=area_frac,
            quality=quality,
            debug_info={
                "version": PREPROCESS_V2_1_VERSION,
                "mode": "manual_corners",
                "selection_reason": "user_manual_corners",
                "candidates": [],
            },
        )

    if not enable_localization:
        resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA if (w > tw or h > th) else cv2.INTER_LINEAR)
        status = "already_cropped" if TIGHT_SCAN_ASPECT_MIN <= img_ar <= TIGHT_SCAN_ASPECT_MAX else "fallback_full"
        return LocalizationResult(
            normalized_rgb=np.ascontiguousarray(resized, dtype=np.uint8),
            status=status,
            corners=None,
            confidence=0.85 if status == "already_cropped" else 0.25,
            rotated_from_landscape=False,
            area_fraction=1.0,
            quality=quality,
            debug_info={
                "version": PREPROCESS_V2_1_VERSION,
                "mode": "localization_disabled",
                "selection_reason": "localization_disabled_full_image",
                "candidates": [],
            },
        )

    # Work at bounded resolution for fast, deterministic detection
    max_dim = 640
    scale = min(1.0, max_dim / max(1, max(h, w)))
    work_rgb = (
        cv2.resize(rgb, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else rgb
    )
    grad_u8, strong_edges, edge_dil = _compute_lab_gradient_map(work_rgb)
    looks_tight = _border_looks_like_card_frame_v2_1(work_rgb, grad_u8)

    all_cands = _find_card_candidates_v2_1(
        work_rgb, grad_u8, strong_edges, edge_dil, scale, h, w,
        allow_line_fallback=(not looks_tight),
    )
    valid_cands = sorted([c for c in all_cands if c.disposition == "valid"], key=lambda c: c.score, reverse=True)
    rejected_cands = [c for c in all_cands if c.disposition != "valid"]

    def _pack_cands(selected: CandidateQuad | None) -> list[dict[str, Any]]:
        out: list[CandidateQuad] = []
        for c in valid_cands[:4]:
            if selected is not None and c is selected:
                c.disposition = "selected"
            elif c.disposition == "valid":
                c.disposition = "runner_up"
            out.append(c)
        for c in rejected_cands[:3]:
            out.append(c)
        return [c.to_dict() for c in out]

    if valid_cands:
        best = valid_cands[0]
        best_work = best.corners * scale

        # Guard 1: Printed inner border/frame of an already tightly cropped upright card scan
        if _quad_looks_like_printed_inner_frame(best_work, work_rgb.shape[1], work_rgb.shape[0]):
            best.disposition = "rejected_guard"
            best.reason = "printed_inner_frame_of_tight_scan"
            resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA if (w > tw or h > th) else cv2.INTER_LINEAR)
            return LocalizationResult(
                normalized_rgb=np.ascontiguousarray(resized, dtype=np.uint8),
                status="already_cropped",
                corners=None,
                confidence=0.95,
                rotated_from_landscape=False,
                area_fraction=1.0,
                quality=quality,
                debug_info={
                    "version": PREPROCESS_V2_1_VERSION,
                    "selection_reason": "preserved_printed_inner_frame",
                    "looks_tight": looks_tight,
                    "candidates": _pack_cands(None),
                },
            )

        # Guard 2: Axis-aligned inner sub-box inside an already tightly cropped upright card scan
        if looks_tight and best.max_tilt_deg <= 3.5:
            best.disposition = "rejected_guard"
            best.reason = "inner_box_inside_tight_scan"
            resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA if (w > tw or h > th) else cv2.INTER_LINEAR)
            return LocalizationResult(
                normalized_rgb=np.ascontiguousarray(resized, dtype=np.uint8),
                status="already_cropped",
                corners=None,
                confidence=0.95,
                rotated_from_landscape=False,
                area_fraction=1.0,
                quality=quality,
                debug_info={
                    "version": PREPROCESS_V2_1_VERSION,
                    "selection_reason": "preserved_tight_scan",
                    "looks_tight": looks_tight,
                    "candidates": _pack_cands(None),
                },
            )

        if best.score >= 0.56:
            warped, rotated = warp_card_v2_1(rgb, best.corners, target_size)
            best.reason = f"selected_highest_valid_score(src={best.source}, edge={best.edge_support:.2f})"
            return LocalizationResult(
                normalized_rgb=warped,
                status=best.status,
                corners=best.corners.copy(),
                confidence=float(min(1.0, best.score)),
                rotated_from_landscape=rotated,
                area_fraction=best.area_frac,
                quality=quality,
                debug_info={
                    "version": PREPROCESS_V2_1_VERSION,
                    "source": best.source,
                    "area_frac": round(best.area_frac, 4),
                    "ratio": round(best.ratio, 4),
                    "rectangularity": round(best.rectangularity, 4),
                    "edge_support": round(best.edge_support, 4),
                    "score": round(best.score, 4),
                    "selection_reason": best.reason,
                    "looks_tight": looks_tight,
                    "candidates": _pack_cands(best),
                },
            )
        else:
            best.disposition = "rejected_low_score"
            best.reason = f"below_min_score({best.score:.3f}<0.560)"

    # No reliable outer quad found: preserve tight scans cleanly or report fallback_full honestly
    rotated = False
    src = rgb
    eff_ar = img_ar
    if 1.0 / TIGHT_SCAN_ASPECT_MAX <= eff_ar <= 1.0 / TIGHT_SCAN_ASPECT_MIN:
        src = cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
        rotated = True
        eff_ar = src.shape[1] / max(1, src.shape[0])

    resized = cv2.resize(
        src, (tw, th), interpolation=cv2.INTER_AREA if (src.shape[1] > tw or src.shape[0] > th) else cv2.INTER_LINEAR
    )
    if TIGHT_SCAN_ASPECT_MIN <= eff_ar <= TIGHT_SCAN_ASPECT_MAX:
        status = "already_cropped"
        conf = 0.85
        sel_reason = "tight_card_aspect_no_outer_quad"
    else:
        status = "fallback_full"
        conf = 0.25
        sel_reason = "fallback_full_no_valid_card_quad"

    return LocalizationResult(
        normalized_rgb=np.ascontiguousarray(resized, dtype=np.uint8),
        status=status,
        corners=None,
        confidence=conf,
        rotated_from_landscape=rotated,
        area_fraction=1.0,
        quality=quality,
        debug_info={
            "version": PREPROCESS_V2_1_VERSION,
            "selection_reason": sel_reason,
            "looks_tight": looks_tight,
            "num_valid_candidates": len(valid_cands),
            "num_rejected_candidates": len(rejected_cands),
            "candidates": _pack_cands(None),
        },
    )


def preprocess_card_v2_1(
    image: Image.Image | np.ndarray,
    target_size: tuple[int, int] = DEFAULT_SIZE,
    enable_localization: bool = True,
    illumination_mode: str = "none",
    manual_corners: np.ndarray | list[list[float]] | None = None,
) -> LocalizationResult:
    """Full v2.1 preprocessing: quality assessment -> context-aware localization -> lighting normalization."""
    res = localize_card_v2_1(
        image=image,
        target_size=target_size,
        manual_corners=manual_corners,
        enable_localization=enable_localization,
    )
    res.normalized_rgb = normalize_illumination(res.normalized_rgb, mode=illumination_mode)
    return res


def draw_localization_debug_v2_1(
    image: Image.Image | np.ndarray,
    result: LocalizationResult,
    show_rejected: bool = True,
) -> np.ndarray:
    """Overlay selected quad (green), runner-ups (cyan), and rejected interior quads (red dashed-like)."""
    vis = to_rgb_array(image).copy()
    thickness = max(2, min(vis.shape[:2]) // 130)

    cands = result.debug_info.get("candidates", []) if isinstance(result.debug_info, dict) else []
    if show_rejected:
        for c in cands:
            disp = c.get("disposition", "")
            if disp == "selected":
                continue
            pts = np.asarray(c["corners"], dtype=np.int32).reshape(-1, 1, 2)
            if disp.startswith("rejected"):
                color = (235, 64, 52)  # Red for rejected internal sub-boxes / guard rejects
                cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=max(1, thickness - 1))
            elif disp == "suppressed_interior":
                color = (255, 165, 0)  # Orange for enclosed inner contours
                cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=max(1, thickness - 1))
            elif disp == "runner_up":
                color = (0, 188, 212)  # Cyan for runner-up valid quads
                cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=max(1, thickness - 1))

    if result.corners is not None:
        pts = result.corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 230, 118), thickness=thickness + 1)
        for idx, (x, y) in enumerate(result.corners.astype(np.int32)):
            cv2.circle(vis, (int(x), int(y)), thickness * 2 + 2, (255, 64, 64), -1)
            cv2.putText(
                vis,
                ["TL", "TR", "BR", "BL"][idx],
                (int(x) + 4, int(y) - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.45, thickness / 5.0),
                (255, 255, 0),
                max(1, thickness // 2),
            )
    return vis
