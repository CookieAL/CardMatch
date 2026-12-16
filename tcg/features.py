import io

import cv2
import numpy as np
from PIL import Image, ImageOps

from .common import FEATURES, digest


def decode(data):
    with Image.open(io.BytesIO(data)) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def pixel_hash(image):
    return digest(f"{image.width}x{image.height}:".encode() + image.tobytes())


def extract(image):
    """Urutan: sel per baris, lalu H, S, V di dalam sel."""
    size = (FEATURES["width"], FEATURES["height"])
    rgb = np.asarray(image.resize(size, Image.Resampling.BILINEAR))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    features = []
    for row in np.vsplit(hsv, 4):
        for cell in np.hsplit(row, 4):
            for channel, (bins, upper) in enumerate(zip(FEATURES["bins"], FEATURES["upper_bounds"])):
                counts, _ = np.histogram(cell[:, :, channel], bins=bins, range=(0, upper))
                features.extend(counts / counts.sum())
    return np.asarray(features, dtype=np.float64)


def columns(mask):
    if len(mask) != 16 or set(mask) - {"0", "1"} or "1" not in mask:
        raise ValueError("Mask harus memuat 16 bit dan minimal satu region aktif.")
    return np.repeat([bit == "1" for bit in mask], 16)


def regions(mask):
    return [f"R{i//4+1}C{i%4+1}" for i, bit in enumerate(mask) if bit == "1"]
