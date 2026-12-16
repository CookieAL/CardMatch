"""Explainable OpenCV card localization, perspective normalization, quality checks & lighting normalization.

Supports both:
- Tightly cropped digital card scans (preserved without false cropping of inner artwork boxes), and
- Real-world photographs on table/desk backgrounds with rotation, tilt, shadows, glare, or margins.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

# Standard TCG aspect ratios (width / height):
# Pokemon TCG: 63 x 88 mm -> 0.7159 (scans typically 0.68 - 0.74)
# Yu-Gi-Oh! TCG: 59 x 86 mm -> 0.6860 (scans typically 0.67 - 0.70)
# Note: 3:4 portrait phone photos are 0.7500, so tight-scan aspect cap stays below 0.745!
CARD_ASPECT_MIN = 0.58
CARD_ASPECT_MAX = 0.84
TIGHT_SCAN_ASPECT_MIN = 0.65
TIGHT_SCAN_ASPECT_MAX = 0.742
DEFAULT_SIZE = (160, 224)  # width x height -> ratio 0.7143


@dataclass
class QualityReport:
    width: int
    height: int
    aspect_ratio: float
    blur_score: float
    brightness_mean: float
    brightness_std: float
    glare_ratio: float
    dark_ratio: float
    usable: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "aspect_ratio": round(self.aspect_ratio, 4),
            "blur_score": round(self.blur_score, 2),
            "brightness_mean": round(self.brightness_mean, 2),
            "brightness_std": round(self.brightness_std, 2),
            "glare_ratio": round(self.glare_ratio, 4),
            "dark_ratio": round(self.dark_ratio, 4),
            "usable": self.usable,
            "warnings": list(self.warnings),
        }


@dataclass
class LocalizationResult:
    normalized_rgb: np.ndarray
    status: str  # manual_crop | detected_homography | detected_minrect | already_cropped | fallback_full
    corners: np.ndarray | None  # (4, 2) float32 in original image coords (TL, TR, BR, BL)
    confidence: float
    rotated_from_landscape: bool
    area_fraction: float
    quality: QualityReport
    debug_info: dict[str, Any] = field(default_factory=dict)


def to_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert PIL Image (with EXIF transpose if needed) or RGB ndarray to contiguous uint8 RGB."""
    if isinstance(image, Image.Image):
        img = ImageOps.exif_transpose(image).convert("RGB")
        return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def assess_quality(rgb: np.ndarray) -> QualityReport:
    """Evaluate image resolution, focus/blur, exposure, glare, and degeneracy."""
    h, w = rgb.shape[:2]
    aspect = w / max(1, h)
    # Resize to standard width for scale-consistent Laplacian blur score
    scale = 320.0 / max(1, max(h, w))
    small = cv2.resize(rgb, (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    v = hsv[:, :, 2].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    brightness_mean = float(v.mean())
    brightness_std = float(v.std())
    glare_ratio = float(np.mean((v > 248.0) & (s < 28.0)))
    dark_ratio = float(np.mean(v < 14.0))

    warnings: list[str] = []
    usable = True
    if w < 48 or h < 48:
        usable = False
        warnings.append("resolution_too_low")
    if brightness_std < 5.0 and blur_score < 2.0:
        usable = False
        warnings.append("degenerate_uniform_image")
    if blur_score < 12.0:
        warnings.append("severe_blur")
    elif blur_score < 35.0:
        warnings.append("moderate_blur")
    if glare_ratio > 0.25:
        warnings.append("heavy_glare")
    if brightness_mean < 30.0 or dark_ratio > 0.65:
        warnings.append("underexposed_dark")
    elif brightness_mean > 238.0:
        warnings.append("overexposed_bright")

    return QualityReport(
        width=w, height=h, aspect_ratio=aspect, blur_score=blur_score,
        brightness_mean=brightness_mean, brightness_std=brightness_std,
        glare_ratio=glare_ratio, dark_ratio=dark_ratio, usable=usable, warnings=warnings,
    )


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner coordinates deterministically as [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    rect = np.zeros((4, 2), dtype=np.float32)
    rect[0] = pts[np.argmin(s)]  # TL: smallest x+y
    rect[2] = pts[np.argmax(s)]  # BR: largest x+y
    rect[1] = pts[np.argmin(d)]  # TR: smallest y-x
    rect[3] = pts[np.argmax(d)]  # BL: largest y-x
    return rect


def _quad_dimensions(rect: np.ndarray) -> tuple[float, float]:
    tl, tr, br, bl = rect
    w_top = float(np.linalg.norm(tr - tl))
    w_bot = float(np.linalg.norm(br - bl))
    h_left = float(np.linalg.norm(bl - tl))
    h_right = float(np.linalg.norm(br - tr))
    return 0.5 * (w_top + w_bot), 0.5 * (h_left + h_right)


def warp_card(rgb: np.ndarray, corners: np.ndarray, target_size: tuple[int, int] = DEFAULT_SIZE) -> tuple[np.ndarray, bool]:
    """Apply homography perspective warp from ordered 4 corners to canonical upright size."""
    rect = order_corners(corners)
    est_w, est_h = _quad_dimensions(rect)
    rotated = False
    # If card is lying in landscape orientation, rotate target corners 90 deg CCW so output is upright
    if est_w > est_h * 1.08:
        rotated = True
        # Map rect [TL, TR, BR, BL] -> upright [BL, TL, TR, BR]
        rect = np.array([rect[1], rect[2], rect[3], rect[0]], dtype=np.float32)
    tw, th = target_size
    dst = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(rgb, M, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(warped, dtype=np.uint8), rotated


def _border_background_mask(work_rgb: np.ndarray) -> np.ndarray:
    """Segment foreground object using Lab color distance from the image's outer border strips."""
    h, w = work_rgb.shape[:2]
    lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    bw = max(3, int(round(min(h, w) * 0.035)))
    border_pixels = np.concatenate([
        lab[:bw, :, :].reshape(-1, 3),
        lab[-bw:, :, :].reshape(-1, 3),
        lab[bw:-bw, :bw, :].reshape(-1, 3),
        lab[bw:-bw, -bw:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border_pixels, axis=0)
    bg_mad = np.median(np.abs(border_pixels - bg_med), axis=0) + 1.0
    # Color-distance map from background border median
    dist = np.linalg.norm((lab - bg_med) / np.maximum(bg_mad, 4.0), axis=2)
    dist_u8 = np.clip(dist * 22.0, 0, 255).astype(np.uint8)
    dist_blur = cv2.GaussianBlur(dist_u8, (5, 5), 0)
    _, fg = cv2.threshold(dist_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Reject degenerate all-foreground or all-background masks
    fg_frac = float(np.mean(fg > 0))
    if fg_frac < 0.045 or fg_frac > 0.94:
        return np.zeros((h, w), dtype=np.uint8)
    # Ensure center is mostly foreground (if inverted, flip only if border is mostly foreground)
    border_fg = float(np.mean(np.concatenate([fg[:bw, :].ravel(), fg[-bw:, :].ravel()]) > 0))
    if border_fg > 0.60:
        return np.zeros((h, w), dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)
    return fg


def _border_looks_like_card_frame(work_rgb: np.ndarray) -> bool:
    """Heuristic check: distinguish tightly cropped card scans from cards photographed on a desk.

    A tightly cropped card scan already has aspect ratio near 0.68-0.72 AND contains structured
    card content (title/text/stats) extending close to the top and bottom edges (within 8-18% band),
    with a thin uniform card frame rather than wide empty background.
    """
    h, w = work_rgb.shape[:2]
    aspect = w / max(1, h)
    if not (TIGHT_SCAN_ASPECT_MIN <= aspect <= TIGHT_SCAN_ASPECT_MAX):
        return False
    gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    # Check edge density in the outer card header/footer zone (4%..14% from top/bottom)
    top_band = float(np.mean(edges[int(h * 0.04):int(h * 0.14), int(w * 0.08):int(w * 0.92)] > 0))
    bot_band = float(np.mean(edges[int(h * 0.84):int(h * 0.96), int(w * 0.08):int(w * 0.92)] > 0))
    # Check edge density in very outer 2% rim vs 4%-14% interior
    outer_rim = float(np.mean(np.concatenate([
        edges[:max(2, int(h * 0.02)), :].ravel(),
        edges[-max(2, int(h * 0.02)):, :].ravel(),
    ]) > 0))
    return (top_band > 0.035 and bot_band > 0.035 and outer_rim < 0.25)


def _score_quad(quad: np.ndarray, img_h: int, img_w: int, contour_area: float, source_tag: str) -> tuple[float, dict[str, Any]] | None:
    """Score a candidate 4-corner quadrilateral for card likelihood."""
    rect = order_corners(quad)
    if not cv2.isContourConvex(rect.astype(np.float32)):
        return None
    quad_area = float(cv2.contourArea(rect))
    total_area = float(img_h * img_w)
    area_frac = quad_area / max(1.0, total_area)
    if area_frac < 0.055 or area_frac > 0.985:
        return None
    ew, eh = _quad_dimensions(rect)
    if min(ew, eh) < 24.0:
        return None
    ratio = min(ew, eh) / max(ew, eh)
    if not (CARD_ASPECT_MIN <= ratio <= CARD_ASPECT_MAX):
        return None
    # Rectangularity: contour area vs quad area
    rectangularity = min(contour_area, quad_area) / max(contour_area, quad_area, 1.0)
    if rectangularity < 0.72:
        return None
    # Aspect closeness to ideal TCG ratio (~0.701 midpoint of Pokemon 0.716 and YGO 0.686)
    aspect_err = abs(ratio - 0.701)
    aspect_score = max(0.0, 1.0 - aspect_err / 0.18)
    # Check angle sanity (not wildly collapsed trapezoid)
    angles_ok = True
    for i in range(4):
        p0, p1, p2 = rect[(i - 1) % 4], rect[i], rect[(i + 1) % 4]
        v1, v2 = p0 - p1, p2 - p1
        cos_a = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))
        if abs(cos_a) > 0.52:  # angle deviates > ~31 deg from 90 deg
            angles_ok = False
            break
    if not angles_ok:
        return None
    # Prefer larger well-formed quads over small interior boxes
    area_score = min(1.0, area_frac / 0.65)
    score = 0.42 * aspect_score + 0.33 * rectangularity + 0.25 * area_score
    return score, {
        "source": source_tag,
        "area_frac": round(area_frac, 4),
        "ratio": round(ratio, 4),
        "rectangularity": round(rectangularity, 4),
        "score": round(score, 4),
    }


def _find_card_candidates(work_rgb: np.ndarray) -> list[tuple[float, np.ndarray, str, dict[str, Any]]]:
    """Run multi-strategy OpenCV contour & foreground-segmentation detection."""
    h, w = work_rgb.shape[:2]
    gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.bilateralFilter(gray, 7, 50, 50)
    candidates: list[tuple[float, np.ndarray, str, dict[str, Any]]] = []

    # Strategy 1A: Multi-threshold Canny edge contours
    med = float(np.median(blur))
    canny_maps = [
        ("canny_auto", cv2.Canny(blur, max(15, int(0.55 * med)), min(240, max(60, int(1.35 * med))))),
        ("canny_low", cv2.Canny(blur, 25, 95)),
    ]
    # Strategy 1B: Adaptive threshold
    adapt = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 19, 5)
    canny_maps.append(("adaptive", adapt))

    # Strategy 2: Border-color Lab foreground mask
    fg_mask = _border_background_mask(work_rgb)
    if fg_mask.any():
        canny_maps.append(("lab_fg", fg_mask))

    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    for tag, bmap in canny_maps:
        if tag != "lab_fg":
            closed = cv2.morphologyEx(cv2.dilate(bmap, k3, iterations=1), cv2.MORPH_CLOSE, k5, iterations=1)
        else:
            closed = bmap
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 0.055 * h * w:
                continue
            peri = cv2.arcLength(cnt, True)
            hull = cv2.convexHull(cnt)
            hull_peri = cv2.arcLength(hull, True)
            found_poly = False
            for eps in (0.02, 0.03, 0.045, 0.06):
                approx = cv2.approxPolyDP(hull, eps * hull_peri, True)
                if len(approx) == 4:
                    scored = _score_quad(approx.reshape(4, 2), h, w, area, tag)
                    if scored is not None:
                        sc, info = scored
                        # Small preference for foreground segmentation when background contrast is clear
                        if tag == "lab_fg":
                            sc += 0.04
                        candidates.append((sc, order_corners(approx.reshape(4, 2)), "detected_homography", info))
                        found_poly = True
                        break
            if not found_poly:
                # Fallback to minAreaRect for rounded corners / slight edge breaks
                box = cv2.boxPoints(cv2.minAreaRect(hull))
                scored = _score_quad(box, h, w, area, tag + "_minrect")
                if scored is not None:
                    sc, info = scored
                    candidates.append((sc - 0.06, order_corners(box), "detected_minrect", info))
    return candidates


def _quad_max_tilt_deg(rect: np.ndarray) -> float:
    """Maximum deviation (in degrees) of top/bottom edges from horizontal and left/right from vertical."""
    tl, tr, br, bl = rect
    ang_top = abs(np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0])))
    ang_bot = abs(np.degrees(np.arctan2(br[1] - bl[1], br[0] - bl[0])))
    ang_left = abs(90.0 - abs(np.degrees(np.arctan2(bl[1] - tl[1], bl[0] - tl[0]))))
    ang_right = abs(90.0 - abs(np.degrees(np.arctan2(br[1] - tr[1], br[0] - tr[0]))))
    return float(max(ang_top, ang_bot, ang_left, ang_right))


def _quad_looks_like_printed_inner_frame(rect: np.ndarray, img_w: int, img_h: int) -> bool:
    """Detect whether a quad is just the printed inner frame of an already tightly cropped card scan."""
    if not (TIGHT_SCAN_ASPECT_MIN <= img_w / max(1, img_h) <= TIGHT_SCAN_ASPECT_MAX):
        return False
    if _quad_max_tilt_deg(rect) > 3.0:
        return False
    xs = rect[:, 0] / max(1, img_w)
    ys = rect[:, 1] / max(1, img_h)
    left_m = float(min(xs[0], xs[3]))
    right_m = float(1.0 - max(xs[1], xs[2]))
    top_m = float(min(ys[0], ys[1]))
    bot_m = float(1.0 - max(ys[2], ys[3]))
    # Printed card borders are thin & roughly symmetric (0%-14% on all four sides)
    return (max(left_m, right_m, top_m, bot_m) <= 0.14) and (abs(left_m - right_m) <= 0.06) and (abs(top_m - bot_m) <= 0.06)


def localize_card(
    image: Image.Image | np.ndarray,
    target_size: tuple[int, int] = DEFAULT_SIZE,
    manual_corners: np.ndarray | list[list[float]] | None = None,
    enable_localization: bool = True,
) -> LocalizationResult:
    """Detect, perspective-correct, and resize a single front card image with explicit status reporting."""
    rgb = to_rgb_array(image)
    quality = assess_quality(rgb)
    h, w = rgb.shape[:2]
    tw, th = target_size

    if manual_corners is not None:
        corners = order_corners(np.asarray(manual_corners, dtype=np.float32))
        warped, rotated = warp_card(rgb, corners, target_size)
        area_frac = float(cv2.contourArea(corners)) / max(1.0, float(h * w))
        return LocalizationResult(
            normalized_rgb=warped, status="manual_crop", corners=corners, confidence=1.0,
            rotated_from_landscape=rotated, area_fraction=area_frac, quality=quality,
            debug_info={"mode": "manual_corners"},
        )

    if not enable_localization:
        resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
        return LocalizationResult(
            normalized_rgb=np.ascontiguousarray(resized, dtype=np.uint8),
            status="already_cropped" if TIGHT_SCAN_ASPECT_MIN <= w / max(1, h) <= TIGHT_SCAN_ASPECT_MAX else "fallback_full",
            corners=None, confidence=0.0, rotated_from_landscape=False,
            area_fraction=1.0, quality=quality, debug_info={"mode": "localization_disabled"},
        )

    # Work at bounded resolution for fast, deterministic detection
    max_dim = 640
    scale = min(1.0, max_dim / max(1, max(h, w)))
    work_rgb = cv2.resize(rgb, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
                          interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb

    looks_tight = _border_looks_like_card_frame(work_rgb)
    candidates = _find_card_candidates(work_rgb)

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best_quad, status, info = candidates[0]
        area_frac = float(info["area_frac"])

        # Guard 1: Printed inner border/frame of an already tightly cropped upright card scan
        if _quad_looks_like_printed_inner_frame(best_quad, work_rgb.shape[1], work_rgb.shape[0]):
            resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA if (w > tw or h > th) else cv2.INTER_LINEAR)
            return LocalizationResult(
                normalized_rgb=np.ascontiguousarray(resized, dtype=np.uint8),
                status="already_cropped", corners=None, confidence=0.95,
                rotated_from_landscape=False, area_fraction=1.0, quality=quality,
                debug_info={"guard": "preserved_printed_inner_frame", "rejected_candidate": info},
            )

        # Guard 2: Axis-aligned inner artwork box inside an already tightly cropped upright card scan
        if looks_tight and _quad_max_tilt_deg(best_quad) <= 3.0 and (area_frac < 0.75 or best_score < 0.85 or area_frac > 0.88):
            resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA if (w > tw or h > th) else cv2.INTER_LINEAR)
            return LocalizationResult(
                normalized_rgb=np.ascontiguousarray(resized, dtype=np.uint8),
                status="already_cropped", corners=None, confidence=0.95,
                rotated_from_landscape=False, area_fraction=1.0, quality=quality,
                debug_info={"guard": "preserved_tight_scan", "rejected_candidate": info},
            )

        if best_score >= 0.56:
            orig_corners = (best_quad / scale).astype(np.float32)
            # Clip strictly within original image bounds
            orig_corners[:, 0] = np.clip(orig_corners[:, 0], 0, w - 1)
            orig_corners[:, 1] = np.clip(orig_corners[:, 1], 0, h - 1)
            warped, rotated = warp_card(rgb, orig_corners, target_size)
            return LocalizationResult(
                normalized_rgb=warped, status=status, corners=orig_corners,
                confidence=float(min(1.0, best_score)), rotated_from_landscape=rotated,
                area_fraction=area_frac, quality=quality, debug_info=info,
            )

    # No reliable quad found: distinguish tightly cropped scan vs uncertain fallback
    aspect = w / max(1, h)
    rotated = False
    src = rgb
    if 1.0 / TIGHT_SCAN_ASPECT_MAX <= aspect <= 1.0 / TIGHT_SCAN_ASPECT_MIN:
        # Landscape tight scan: rotate 90 deg CCW
        src = cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
        rotated = True
        aspect = src.shape[1] / max(1, src.shape[0])
    resized = cv2.resize(src, (tw, th), interpolation=cv2.INTER_AREA if (src.shape[1] > tw or src.shape[0] > th) else cv2.INTER_LINEAR)
    status = "already_cropped" if (TIGHT_SCAN_ASPECT_MIN <= aspect <= TIGHT_SCAN_ASPECT_MAX) else "fallback_full"
    return LocalizationResult(
        normalized_rgb=np.ascontiguousarray(resized, dtype=np.uint8),
        status=status, corners=None, confidence=0.85 if status == "already_cropped" else 0.25,
        rotated_from_landscape=rotated, area_fraction=1.0, quality=quality,
        debug_info={"looks_tight": looks_tight, "num_candidates": len(candidates)},
    )


def normalize_illumination(rgb: np.ndarray, mode: str = "clahe_l") -> np.ndarray:
    """Apply controlled, explainable illumination/white-balance normalization.

    Modes:
    - 'none': no color/illumination adjustment
    - 'gray_world': clamped Gray-World white balance (gains in [0.78, 1.28])
    - 'clahe_l': gentle CLAHE on CIE Lab L* channel only (preserves a*, b* chromaticity)
    - 'wb_clahe': 50%-blended clamped Gray-World + gentle Lab L* CLAHE
    - 'gray_world_clahe': full clamped Gray-World + gentle Lab L* CLAHE
    """
    if mode == "none":
        return rgb
    out = rgb
    if mode in ("gray_world", "wb_clahe", "gray_world_clahe"):
        f = out.astype(np.float32)
        means = f.mean(axis=(0, 1)) + 1e-5
        gray_mean = float(means.mean())
        gains = np.clip(gray_mean / means, 0.78, 1.28)
        wb = np.clip(f * gains[None, None, :], 0, 255)
        if mode == "wb_clahe":
            wb = 0.5 * f + 0.5 * wb
        out = wb.astype(np.uint8)
    if mode in ("clahe_l", "wb_clahe", "gray_world_clahe"):
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.ascontiguousarray(out, dtype=np.uint8)


def preprocess_card(
    image: Image.Image | np.ndarray,
    target_size: tuple[int, int] = DEFAULT_SIZE,
    enable_localization: bool = True,
    illumination_mode: str = "clahe_l",
    manual_corners: np.ndarray | list[list[float]] | None = None,
) -> LocalizationResult:
    """Full end-to-end preprocessing: quality assessment -> localization/warp -> illumination normalization."""
    res = localize_card(
        image=image,
        target_size=target_size,
        manual_corners=manual_corners,
        enable_localization=enable_localization,
    )
    res.normalized_rgb = normalize_illumination(res.normalized_rgb, mode=illumination_mode)
    return res


def draw_localization_debug(image: Image.Image | np.ndarray, result: LocalizationResult) -> np.ndarray:
    """Overlay detected corners & polygon on original RGB image for visual inspection."""
    vis = to_rgb_array(image).copy()
    if result.corners is not None:
        pts = result.corners.astype(np.int32).reshape(-1, 1, 2)
        thickness = max(2, min(vis.shape[:2]) // 120)
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 230, 118), thickness=thickness)
        for idx, (x, y) in enumerate(result.corners.astype(np.int32)):
            cv2.circle(vis, (int(x), int(y)), thickness * 2 + 2, (255, 64, 64), -1)
            cv2.putText(vis, ["TL", "TR", "BR", "BL"][idx], (int(x) + 4, int(y) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.45, thickness / 5.0), (255, 255, 0), max(1, thickness // 2))
    return vis
