"""Multi-cue, zone-aware classical visual feature extractor for CardMatch (v2).

Design principles:
- Preserve legacy 4x4 HSV (tcg.features.extract) untouched as a reproducible baseline.
- Decompose a normalized 160x224 upright front card into 12 interpretable, fixed-length,
  independently L2-normalized feature groups spanning semantic card zones (outer border,
  top header, artwork box, lower text/stats box, full layout) and complementary visual cues:
    * Root-normalized CIE Lab & HSV histograms (Hellinger geometry under L2 distance)
    * Spatial luminance 2D-DCT (DC dropped -> additive brightness invariance)
    * Spatial Lab chromaticity layout (preserves spatial color geometry in artwork)
    * Oriented gradient histograms (HOG -> layout/shape/frame invariance)
    * Uniform Local Binary Patterns (uLBP -> monotonic illumination-invariant texture)
    * Full-card edge-density layout + global 2D-DCT
- Because each group vector is L2-normalized (||f_g||_2 = 1), squared Euclidean distance
  within every group lies in [0, 4], enabling fair unweighted combination AND interpretable
  Genetic Algorithm group weighting:
      D_w^2(q, r) = sum_{g=1}^{G} w_g * ||f_g(q) - f_g(r)||_2^2,   w_g >= 0, sum(w_g) = 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

FEATURE_V2_VERSION = 2
CARD_W, CARD_H = 160, 224  # width x height


@dataclass(frozen=True)
class GroupSpec:
    name: str
    zone: str
    cue: str
    dim: int
    start: int
    end: int


def _build_uniform_lbp_lut() -> np.ndarray:
    """Map 8-bit LBP code (0..255) to 10 rotation-invariant uniform bins (0..8 uniform + 9 non-uniform)."""
    lut = np.full(256, 9, dtype=np.uint8)
    for code in range(256):
        bits = [(code >> b) & 1 for b in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transitions <= 2:
            lut[code] = sum(bits)
    return lut


_ULBP_LUT = _build_uniform_lbp_lut()


def _l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(v))
    if norm < eps or not np.isfinite(norm):
        return np.zeros_like(v, dtype=np.float32)
    return (v / norm).astype(np.float32)


def _root_hist_3ch(patch: np.ndarray, bins: tuple[int, int, int], uppers: tuple[int, int, int]) -> np.ndarray:
    """Compute per-channel normalized histogram with square-root (Hellinger) transform."""
    out = []
    n_pix = max(1, patch.shape[0] * patch.shape[1])
    for ch, (b, u) in enumerate(zip(bins, uppers)):
        # Vectorized uniform binning matching [0, u)
        vals = patch[:, :, ch].astype(np.int32)
        idx = np.clip((vals * b) // u, 0, b - 1).ravel()
        counts = np.bincount(idx, minlength=b).astype(np.float32) / float(n_pix)
        out.append(np.sqrt(np.maximum(counts, 0.0)))
    return np.concatenate(out, axis=0)


def _grid_root_hist(patch: np.ndarray, rows: int, cols: int, bins: tuple[int, int, int], uppers: tuple[int, int, int]) -> np.ndarray:
    h, w = patch.shape[:2]
    ys = np.linspace(0, h, rows + 1, dtype=int)
    xs = np.linspace(0, w, cols + 1, dtype=int)
    parts = []
    for r in range(rows):
        for c in range(cols):
            cell = patch[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            parts.append(_root_hist_3ch(cell, bins, uppers))
    return _l2_normalize(np.concatenate(parts, axis=0))


def _hog_from_precomputed(mag: np.ndarray, bin_idx: np.ndarray, rows: int, cols: int, n_bins: int = 8) -> np.ndarray:
    """Fast oriented gradient histogram over precomputed gradient magnitude & orientation bins."""
    h, w = mag.shape
    ys = np.linspace(0, h, rows + 1, dtype=int)
    xs = np.linspace(0, w, cols + 1, dtype=int)
    parts = []
    for r in range(rows):
        for c in range(cols):
            m_cell = mag[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].ravel()
            b_cell = bin_idx[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].ravel()
            hist = np.bincount(b_cell, weights=m_cell, minlength=n_bins).astype(np.float32)
            hist = hist / (float(np.linalg.norm(hist)) + 1e-5)
            hist = np.minimum(hist, 0.45)
            parts.append(hist)
    return _l2_normalize(np.concatenate(parts, axis=0))


def _hog_grid(gray: np.ndarray, rows: int, cols: int, n_bins: int = 8) -> np.ndarray:
    """Fast unsigned oriented gradient histogram over a rows x cols cell grid with L2-Hys-style norm."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    bin_idx = np.clip((ang * (n_bins / np.pi)).astype(np.int32), 0, n_bins - 1)
    return _hog_from_precomputed(mag, bin_idx, rows, cols, n_bins)


def _ulbp_grid(gray: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Vectorized 8-neighbor rotation-invariant uniform LBP (10 bins/cell) with root-L2 norm."""
    g = gray.astype(np.int16)
    center = g[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    code = np.zeros_like(center, dtype=np.uint8)
    h, w = center.shape
    for bit, (dy, dx) in enumerate(offsets):
        nbr = g[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        code |= ((nbr >= center).astype(np.uint8) << bit)
    bins_map = _ULBP_LUT[code]

    ys = np.linspace(0, h, rows + 1, dtype=int)
    xs = np.linspace(0, w, cols + 1, dtype=int)
    parts = []
    for r in range(rows):
        for c in range(cols):
            cell = bins_map[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].ravel()
            hist = np.bincount(cell, minlength=10).astype(np.float32)
            hist /= max(1.0, float(cell.size))
            parts.append(np.sqrt(np.maximum(hist, 0.0)))
    return _l2_normalize(np.concatenate(parts, axis=0))


def _dct_lowfreq(gray: np.ndarray, grid: int = 8) -> np.ndarray:
    """Compute low-frequency 2D DCT signature (grid x grid minus DC component), L2-normalized."""
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    block = dct[:grid, :grid].ravel()[1:]  # Drop DC [0,0] for additive brightness invariance
    return _l2_normalize(block)


def _spatial_chroma_grid(lab_patch: np.ndarray, size: int = 8) -> np.ndarray:
    """Pooled spatial Lab a* and b* maps, zero-centered per channel (color-cast robust) & L2-normed."""
    small = cv2.resize(lab_patch[:, :, 1:3], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    a = small[:, :, 0] - float(small[:, :, 0].mean())
    b = small[:, :, 1] - float(small[:, :, 1].mean())
    return _l2_normalize(np.concatenate([a.ravel(), b.ravel()], axis=0))


def _edge_density_map(gray: np.ndarray, rows: int = 8, cols: int = 6) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    pooled = cv2.resize(mag, (cols, rows), interpolation=cv2.INTER_AREA).astype(np.float32)
    return _l2_normalize(pooled.ravel())


_GROUP_DEFS: list[tuple[str, str, str, int]] = [
    ("border_color_lab",     "border",   "color_lab",    64),
    ("header_hog",           "header",   "structure_hog", 96),
    ("header_color_lab",     "header",   "color_lab",    32),
    ("artwork_color_lab",    "artwork",  "color_lab",    64),
    ("artwork_color_hsv",    "artwork",  "color_hsv",    64),
    ("artwork_dct_lum",      "artwork",  "spatial_dct",  63),
    ("artwork_spatial_ab",   "artwork",  "spatial_color", 128),
    ("artwork_hog",          "artwork",  "structure_hog", 128),
    ("artwork_lbp",          "artwork",  "texture_lbp",  40),
    ("text_hog",             "text_box", "structure_hog", 96),
    ("text_color_lab",       "text_box", "color_lab",    64),
    ("full_layout_edge_dct", "full",     "layout_edge",  83),
]


def build_group_specs() -> list[GroupSpec]:
    specs: list[GroupSpec] = []
    offset = 0
    for name, zone, cue, dim in _GROUP_DEFS:
        specs.append(GroupSpec(name=name, zone=zone, cue=cue, dim=dim, start=offset, end=offset + dim))
        offset += dim
    return specs


GROUP_SPECS: list[GroupSpec] = build_group_specs()
GROUP_NAMES: list[str] = [g.name for g in GROUP_SPECS]
TOTAL_DIM_V2: int = GROUP_SPECS[-1].end  # 922


def extract_v2_groups(rgb_160x224: np.ndarray) -> dict[str, np.ndarray]:
    """Extract all 12 independently L2-normalized feature groups from an upright 160x224 RGB card."""
    if rgb_160x224.shape[:2] != (CARD_H, CARD_W):
        rgb = cv2.resize(rgb_160x224, (CARD_W, CARD_H), interpolation=cv2.INTER_AREA)
    else:
        rgb = rgb_160x224
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Compute Sobel gradient magnitude & unsigned orientation ONCE for all HOG & edge groups
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    bin_idx = np.clip((ang * (8.0 / np.pi)).astype(np.int32), 0, 7)

    # 0. Outer border strips (top, bottom, left, right ~8% margin)
    b_top = lab[:18, :, :]
    b_bot = lab[-18:, :, :]
    b_left = lab[18:-18, :13, :]
    b_right = lab[18:-18, -13:, :]
    border_lab = _l2_normalize(np.concatenate([
        _root_hist_3ch(strip, (4, 6, 6), (256, 256, 256))
        for strip in (b_top, b_bot, b_left, b_right)
    ], axis=0))

    # 1-2. Top header / title zone (y: 0..48)
    hdr_lab = lab[:48, :, :]
    header_hog = _hog_from_precomputed(mag[:48, :], bin_idx[:48, :], rows=2, cols=6, n_bins=8)  # 96
    header_color_lab = _grid_root_hist(hdr_lab, rows=1, cols=2, bins=(4, 6, 6), uppers=(256, 256, 256))  # 32

    # 3-8. Core artwork zone (y: 28..132, x: 12..148 -> 104x136)
    art_lab = lab[28:132, 12:148, :]
    art_hsv = hsv[28:132, 12:148, :]
    art_gray = gray[28:132, 12:148]
    artwork_color_lab = _grid_root_hist(art_lab, rows=2, cols=2, bins=(4, 6, 6), uppers=(256, 256, 256))  # 64
    artwork_color_hsv = _grid_root_hist(art_hsv, rows=2, cols=2, bins=(8, 4, 4), uppers=(180, 256, 256))  # 64
    artwork_dct_lum = _dct_lowfreq(art_gray, grid=8)  # 63
    artwork_spatial_ab = _spatial_chroma_grid(art_lab, size=8)  # 128
    artwork_hog = _hog_from_precomputed(mag[28:132, 12:148], bin_idx[28:132, 12:148], rows=4, cols=4, n_bins=8)  # 128
    artwork_lbp = _ulbp_grid(art_gray, rows=2, cols=2)  # 40

    # 9-10. Lower text / stats box (y: 128..224, x: 8..152)
    txt_lab = lab[128:224, 8:152, :]
    text_hog = _hog_from_precomputed(mag[128:224, 8:152], bin_idx[128:224, 8:152], rows=3, cols=4, n_bins=8)  # 96
    text_color_lab = _grid_root_hist(txt_lab, rows=2, cols=2, bins=(4, 6, 6), uppers=(256, 256, 256))  # 64

    # 11. Global layout: edge density map (8x6=48) + full-card 6x6 DCT minus DC (35) = 83
    edge_map = _l2_normalize(cv2.resize(mag, (6, 8), interpolation=cv2.INTER_AREA).astype(np.float32).ravel())  # 48
    full_dct = _dct_lowfreq(gray, grid=6)  # 35
    full_layout_edge_dct = _l2_normalize(np.concatenate([edge_map, full_dct], axis=0))

    groups = {
        "border_color_lab": border_lab,
        "header_hog": header_hog,
        "header_color_lab": header_color_lab,
        "artwork_color_lab": artwork_color_lab,
        "artwork_color_hsv": artwork_color_hsv,
        "artwork_dct_lum": artwork_dct_lum,
        "artwork_spatial_ab": artwork_spatial_ab,
        "artwork_hog": artwork_hog,
        "artwork_lbp": artwork_lbp,
        "text_hog": text_hog,
        "text_color_lab": text_color_lab,
        "full_layout_edge_dct": full_layout_edge_dct,
    }
    return groups


def extract_v2(rgb_160x224: np.ndarray) -> np.ndarray:
    """Return concatenated 922-dim float32 feature vector following GROUP_SPECS order."""
    groups = extract_v2_groups(rgb_160x224)
    return np.concatenate([groups[g.name] for g in GROUP_SPECS], axis=0).astype(np.float32)


def group_weights_to_col_scale(weights: np.ndarray | list[float]) -> np.ndarray:
    """Convert non-negative group weights w (len G) to per-column sqrt(w_g) scaling factors.

    With scaled vectors x' = x * col_scale, squared Euclidean distance equals:
        ||q' - r'||_2^2 = sum_g w_g * ||q_g - r_g||_2^2.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (len(GROUP_SPECS),):
        raise ValueError(f"Expected {len(GROUP_SPECS)} group weights, got shape {w.shape}")
    if np.any(w < 0) or float(w.sum()) <= 0:
        raise ValueError("Group weights must be non-negative with positive sum.")
    w = w / float(w.sum())
    scale = np.empty(TOTAL_DIM_V2, dtype=np.float32)
    for g, wg in zip(GROUP_SPECS, w):
        scale[g.start:g.end] = np.sqrt(wg)
    return scale


def feature_v2_metadata() -> dict[str, Any]:
    return {
        "version": FEATURE_V2_VERSION,
        "card_size": [CARD_W, CARD_H],
        "total_dim": TOTAL_DIM_V2,
        "num_groups": len(GROUP_SPECS),
        "groups": [
            {"name": g.name, "zone": g.zone, "cue": g.cue, "dim": g.dim, "start": g.start, "end": g.end}
            for g in GROUP_SPECS
        ],
    }
