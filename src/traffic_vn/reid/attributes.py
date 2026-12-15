"""Lightweight CIELAB upper/lower color attribute descriptors (zero torch dependency)."""

from __future__ import annotations

import base64
import math
import threading

import cv2
import numpy as np

_ATTR_DIM = 16
_THREAD_LOCAL = threading.local()


def _get_clahe() -> cv2.CLAHE:
    clahe: cv2.CLAHE | None = getattr(_THREAD_LOCAL, "clahe", None)
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        _THREAD_LOCAL.clahe = clahe
    return clahe


def extract_lab_color_descriptor(crop_bgr: np.ndarray) -> np.ndarray:
    """Extract CLAHE-normalized 16-d CIELAB upper+lower color descriptor from inner 60% crop.

    Returns a float32 vector `[8-bin upper a/b + L, 8-bin lower a/b + L]` normalized to unit L1
    sum (`sum == 1.0`).
    """
    if (
        crop_bgr.size == 0
        or crop_bgr.ndim != 3
        or crop_bgr.shape[2] != 3
        or min(crop_bgr.shape[:2]) < 4
    ):
        return np.full(_ATTR_DIM, 1.0 / float(_ATTR_DIM), dtype=np.float32)

    h, w = crop_bgr.shape[:2]
    y1 = int(round(0.20 * h))
    y2 = max(y1 + 2, int(round(0.80 * h)))
    x1 = int(round(0.20 * w))
    x2 = max(x1 + 2, int(round(0.80 * w)))
    inner = crop_bgr[y1:y2, x1:x2]
    resized = cv2.resize(inner, (48, 64), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = _get_clahe().apply(lab[:, :, 0])

    # Split upper (helmet/windshield/roof) and lower (fairing/chassis/bumper)
    upper = lab[:32, :, :]
    lower = lab[32:, :, :]

    vec = np.empty(_ATTR_DIM, dtype=np.float32)
    for idx, region in enumerate((upper, lower)):
        # 4 bins on L-luminance + 2x2 coarse chromaticity (a, b) = 8 dims per half -> 16-d total.
        l_hist = cv2.calcHist([region], [0], None, [4], [0, 256]).reshape(-1)
        ab_hist = cv2.calcHist([region], [1, 2], None, [2, 2], [64, 192, 64, 192]).reshape(-1)
        half = np.concatenate([l_hist, ab_hist]).astype(np.float32)
        s = float(np.sum(half))
        if s > 1e-6:
            half /= s
        else:
            half[:] = 1.0 / 8.0
        vec[idx * 8 : (idx + 1) * 8] = half * 0.5

    total = float(np.sum(vec))
    if total > 1e-6:
        vec /= total
    return vec


def bhattacharyya_distance(h1: np.ndarray, h2: np.ndarray) -> float:
    """Compute bounded Bhattacharyya distance in `[0.0, 1.0]` between two descriptors."""
    a = np.asarray(h1, dtype=np.float32).reshape(-1)
    b = np.asarray(h2, dtype=np.float32).reshape(-1)
    if a.size != b.size or a.size == 0:
        return 1.0
    sa = float(np.sum(np.maximum(0.0, a)))
    sb = float(np.sum(np.maximum(0.0, b)))
    if sa <= 1e-9 or sb <= 1e-9:
        return 1.0
    bc = float(np.sum(np.sqrt(np.maximum(0.0, a / sa) * np.maximum(0.0, b / sb))))
    bc = min(1.0, max(0.0, bc))
    return float(math.sqrt(max(0.0, 1.0 - bc)))


def encode_attr_b64(attr: np.ndarray) -> str:
    """Encode a 16-d normalized float32 descriptor into a 16-byte quantized uint8 Base64 string."""
    q = np.clip(np.round(np.asarray(attr, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def decode_attr_b64(b64: str) -> np.ndarray:
    """Decode a 16-byte quantized attribute Base64 string back into normalized float32."""
    raw = np.frombuffer(base64.b64decode(b64.encode("ascii")), dtype=np.uint8).astype(np.float32)
    s = float(np.sum(raw))
    return (raw / s) if s > 1e-9 else np.full(_ATTR_DIM, 1.0 / float(_ATTR_DIM), dtype=np.float32)
