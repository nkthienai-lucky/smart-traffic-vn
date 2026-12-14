"""4-corner license plate validation, perspective rectification, and 2-line split."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import cv2
import numpy as np

from traffic_vn.data_centric.polygon_utils import (
    PolygonValidationError,
    order_4corners_cw,
    polygon_area,
)
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import PixelCorners4, PlateClass, PlateDetection

_MIN_EDGE_PX = 4.0
_MIN_HALF_HEIGHT_PX = 8


def validate_and_order_corners(
    corners_px: Sequence[tuple[float, float]] | np.ndarray,
    image_wh: tuple[int, int],
    *,
    min_area_px: float = 64.0,
) -> PixelCorners4:
    """Validate finite non-degenerate 4-corner polygon in pixels and return CW [TL,TR,BR,BL]."""
    img_w, img_h = image_wh
    if img_w <= 1 or img_h <= 1:
        raise AppError(ErrorCode.CV_LPR_001, f"Invalid image_wh for 4-corner warp: {image_wh}")

    pts = np.asarray(corners_px, dtype=np.float64)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        raise AppError(ErrorCode.CV_LPR_001, f"Invalid corner array shape/values: {pts.shape}")

    pts[:, 0] = np.clip(pts[:, 0], 0.0, float(img_w))
    pts[:, 1] = np.clip(pts[:, 1], 0.0, float(img_h))

    area = polygon_area(pts)
    if area < min_area_px:
        raise AppError(
            ErrorCode.CV_LPR_001,
            f"Degenerate plate quad area {area:.2f}px < {min_area_px:.2f}px",
        )

    for i in range(4):
        p_a = pts[i]
        p_b = pts[(i + 1) % 4]
        if float(np.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1])) < _MIN_EDGE_PX:
            raise AppError(ErrorCode.CV_LPR_001, "Degenerate plate edge length < 4px")

    try:
        ordered = order_4corners_cw(pts)
    except PolygonValidationError as exc:
        raise AppError(ErrorCode.CV_LPR_001, f"Invalid plate polygon: {exc}") from exc

    return ordered


def find_2line_split_row(
    plate_bgr: np.ndarray,
    *,
    low_frac: float = 0.42,
    high_frac: float = 0.58,
) -> int:
    """Find optimal horizontal seam splitting a 2-line plate without cutting characters."""
    if plate_bgr.size == 0 or plate_bgr.ndim < 2:
        raise AppError(ErrorCode.CV_LPR_001, "Empty plate crop passed to find_2line_split_row")
    h = int(plate_bgr.shape[0])
    if h < 2 * _MIN_HALF_HEIGHT_PX:
        return max(1, h // 2)

    if plate_bgr.ndim == 3 and plate_bgr.shape[2] == 3:
        gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    elif plate_bgr.ndim == 3 and plate_bgr.shape[2] == 4:
        gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGRA2GRAY)
    elif plate_bgr.ndim == 3 and plate_bgr.shape[2] == 1:
        gray = np.squeeze(plate_bgr, axis=2)
    elif plate_bgr.ndim == 2:
        gray = plate_bgr
    else:
        raise AppError(
            ErrorCode.CV_LPR_001,
            f"Unsupported plate shape {plate_bgr.shape} in find_2line_split_row",
        )
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    row_grad = gx.mean(axis=1)
    max_g = float(row_grad.max())
    grad_norm = row_grad / max_g if max_g > 1e-6 else np.zeros(h, dtype=np.float32)

    # Polarity-invariant energy: uniform inter-line gaps minimize both gradient and row std
    # regardless of dark-on-light (white/yellow) or light-on-dark (blue/red) plates.
    row_std = gray.std(axis=1).astype(np.float32)
    max_s = float(row_std.max())
    std_norm = row_std / max_s if max_s > 1e-6 else np.zeros(h, dtype=np.float32)
    energy = 0.70 * grad_norm + 0.30 * std_norm

    lo = max(_MIN_HALF_HEIGHT_PX, int(round(low_frac * h)))
    hi = min(h - _MIN_HALF_HEIGHT_PX, int(round(high_frac * h)))
    if lo >= hi:
        return h // 2

    rows = np.arange(lo, hi + 1, dtype=np.float32)
    center = 0.5 * float(h)
    prior = 0.12 * ((rows - center) / max(1.0, 0.16 * h)) ** 2
    scored = energy[lo : hi + 1] + prior
    best_offset = int(np.argmin(scored))
    return lo + best_offset


def _resize_crop(img: np.ndarray, dst_wh: tuple[int, int]) -> np.ndarray:
    dst_w, dst_h = dst_wh
    src_h, src_w = img.shape[:2]
    interp = cv2.INTER_AREA if (src_w > dst_w and src_h > dst_h) else cv2.INTER_CUBIC
    return np.asarray(cv2.resize(img, (dst_w, dst_h), interpolation=interp), dtype=np.uint8)


def split_and_concat_2line(
    plate_bgr: np.ndarray,
    *,
    canonical_2line_wh: tuple[int, int] = (96, 72),
    out_wh: tuple[int, int] = (160, 40),
) -> np.ndarray:
    """Split a rectified 2-line plate vertically and join [top | bottom] horizontally."""
    if plate_bgr.size == 0 or min(plate_bgr.shape[:2]) == 0:
        raise AppError(ErrorCode.CV_LPR_001, "Empty image passed to split_and_concat_2line")

    norm_bgr = _resize_crop(plate_bgr, canonical_2line_wh)
    split_row = find_2line_split_row(norm_bgr)
    top_half = norm_bgr[:split_row, :]
    bot_half = norm_bgr[split_row:, :]

    half_w = out_wh[0] // 2
    rem_w = out_wh[0] - half_w
    top_resized = _resize_crop(top_half, (half_w, out_wh[1]))
    bot_resized = _resize_crop(bot_half, (rem_w, out_wh[1]))
    return np.concatenate([top_resized, bot_resized], axis=1)


def warp_plate_4corner(
    image_bgr: np.ndarray,
    corners_px: Sequence[tuple[float, float]] | np.ndarray,
    plate_class: PlateClass,
    *,
    out_wh: tuple[int, int] = (160, 40),
    canonical_2line_wh: tuple[int, int] = (96, 72),
    min_area_px: float = 64.0,
) -> np.ndarray:
    """Rectify plate polygon via getPerspectiveTransform and normalize 1-line or 2-line."""
    if image_bgr.size == 0 or image_bgr.ndim != 3:
        raise AppError(ErrorCode.CV_LPR_001, "Invalid frame passed to warp_plate_4corner")
    h, w = image_bgr.shape[:2]
    ordered = validate_and_order_corners(corners_px, (w, h), min_area_px=min_area_px)
    src = np.asarray(ordered, dtype=np.float32)

    if plate_class == "LpD":
        dst_w, dst_h = out_wh
        dst = np.array(
            [[0.0, 0.0], [dst_w - 1.0, 0.0], [dst_w - 1.0, dst_h - 1.0], [0.0, dst_h - 1.0]],
            dtype=np.float32,
        )
        mat = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(image_bgr, mat, (dst_w, dst_h), flags=cv2.INTER_CUBIC)
        return np.asarray(warped, dtype=np.uint8)

    w2, h2 = canonical_2line_wh
    dst2 = np.array(
        [[0.0, 0.0], [w2 - 1.0, 0.0], [w2 - 1.0, h2 - 1.0], [0.0, h2 - 1.0]],
        dtype=np.float32,
    )
    mat2 = cv2.getPerspectiveTransform(src, dst2)
    rectified = cv2.warpPerspective(image_bgr, mat2, (w2, h2), flags=cv2.INTER_CUBIC)
    return split_and_concat_2line(rectified, canonical_2line_wh=canonical_2line_wh, out_wh=out_wh)


def preprocess_lpr_crop(
    crop_bgr: np.ndarray,
    estimated_lines: Literal[1, 2],
    *,
    out_wh: tuple[int, int] = (160, 40),
    mode: Literal["split_2line", "raw_resize"] = "split_2line",
) -> np.ndarray:
    """Unified static crop preprocessing for training, parity, and ablations."""
    if crop_bgr.size == 0 or min(crop_bgr.shape[:2]) == 0:
        raise AppError(ErrorCode.CV_LPR_001, "Empty crop passed to preprocess_lpr_crop")
    if mode == "split_2line" and estimated_lines == 2:
        return split_and_concat_2line(crop_bgr, out_wh=out_wh)
    return _resize_crop(crop_bgr, out_wh)


def rectify_lpr_crop_with_lpd(
    crop_bgr: np.ndarray,
    lpd_predict: Callable[[np.ndarray], Sequence[PlateDetection]],
    *,
    fallback_aspect_thres: float = 1.65,
    out_wh: tuple[int, int] = (160, 40),
) -> tuple[np.ndarray, bool]:
    """Pad a tight crop, rectify 4 corners via LPD if valid, or fall back by aspect ratio."""
    if crop_bgr.size == 0 or min(crop_bgr.shape[:2]) == 0:
        raise AppError(ErrorCode.CV_LPR_001, "Empty crop passed to rectify_lpr_crop_with_lpd")
    h, w = crop_bgr.shape[:2]
    pad = max(16, int(round(0.40 * max(h, w))))
    padded = cv2.copyMakeBorder(
        crop_bgr,
        pad,
        pad,
        pad,
        pad,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    dets = lpd_predict(padded)
    for det in dets:
        if det.corners_px is None:
            continue
        try:
            warped = warp_plate_4corner(padded, det.corners_px, det.plate_class, out_wh=out_wh)
            return warped, True
        except AppError:
            continue

    est: Literal[1, 2] = 2 if (w / float(max(1, h))) < fallback_aspect_thres else 1
    return preprocess_lpr_crop(crop_bgr, est, out_wh=out_wh, mode="split_2line"), False


def compute_laplacian_sharpness(crop_bgr: np.ndarray) -> float:
    """Return Laplacian variance sharpness score for motion-blur rejection."""
    if crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 4:
        return 0.0
    gray = (
        cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        if crop_bgr.ndim == 3 and crop_bgr.shape[2] == 3
        else crop_bgr
    )
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return float(lap.var())


def compute_plate_quality(
    plate_bgr: np.ndarray,
    lpd_conf: float,
    corners_px: PixelCorners4 | None = None,
) -> float:
    """Compute bounded quality weight in [0.0, 1.0] from conf, sharpness, area, and quad shape."""
    if plate_bgr.size == 0 or min(plate_bgr.shape[:2]) < 4:
        return 0.0
    conf_term = float(np.clip(lpd_conf, 0.0, 1.0))
    sharp = compute_laplacian_sharpness(plate_bgr)
    sharp_term = float(np.clip(sharp / 250.0, 0.0, 1.0))

    if corners_px is not None:
        pts = np.asarray(corners_px, dtype=np.float64)
        area = polygon_area(pts)
        area_term = float(np.clip(area / 2400.0, 0.0, 1.0))
        top_edge = float(np.hypot(pts[1, 0] - pts[0, 0], pts[1, 1] - pts[0, 1]))
        bot_edge = float(np.hypot(pts[2, 0] - pts[3, 0], pts[2, 1] - pts[3, 1]))
        max_e = max(top_edge, bot_edge, 1e-6)
        min_e = min(top_edge, bot_edge)
        sym_term = float(np.clip(min_e / max_e, 0.0, 1.0))
    else:
        ph, pw = plate_bgr.shape[:2]
        area_term = float(np.clip((ph * pw) / 2400.0, 0.0, 1.0))
        sym_term = 0.8

    score = 0.45 * conf_term + 0.30 * sharp_term + 0.15 * area_term + 0.10 * sym_term
    return float(np.clip(score, 0.0, 1.0))
