"""4-corner polygon normalization, reduction, IoU verification, and CW ordering."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from traffic_vn.schemas import BBoxXywhNorm, CornerPair, Corners4

_MIN_PRECLIP_COORD = -0.05
_MAX_PRECLIP_COORD = 1.05
_MIN_AREA_NORM = 1e-4
_MIN_APPROX_IOU = 0.85
_RASTER_SIZE = 512


@dataclass(frozen=True, slots=True)
class NormalizedPolygonResult:
    """Validated 4-corner CW polygon and tight normalized bounding box."""

    corners_cw: Corners4
    bbox_xywh_norm: BBoxXywhNorm
    used_min_area_rect: bool


class PolygonValidationError(ValueError):
    """Raised with a structured reason code when a polygon label is unusable."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}" if detail else reason)


def polygon_area(pts: np.ndarray) -> float:
    """Compute unsigned 2D polygon area via shoelace formula."""
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygon_iou_raster(poly_a: np.ndarray, poly_b: np.ndarray, size: int = _RASTER_SIZE) -> float:
    """Compute approximate polygon IoU by rasterizing inside the combined local bounding box."""
    arr_a = np.clip(np.asarray(poly_a, dtype=np.float64), 0.0, 1.0)
    arr_b = np.clip(np.asarray(poly_b, dtype=np.float64), 0.0, 1.0)
    if arr_a.ndim != 2 or arr_b.ndim != 2 or len(arr_a) < 3 or len(arr_b) < 3 or size < 2:
        return 0.0

    ax_min, ay_min = float(arr_a[:, 0].min()), float(arr_a[:, 1].min())
    ax_max, ay_max = float(arr_a[:, 0].max()), float(arr_a[:, 1].max())
    bx_min, by_min = float(arr_b[:, 0].min()), float(arr_b[:, 1].min())
    bx_max, by_max = float(arr_b[:, 0].max()), float(arr_b[:, 1].max())

    if ax_max <= bx_min or bx_max <= ax_min or ay_max <= by_min or by_max <= ay_min:
        return 0.0

    x_min = min(ax_min, bx_min)
    y_min = min(ay_min, by_min)
    span_x = max(ax_max, bx_max) - x_min
    span_y = max(ay_max, by_max) - y_min
    if span_x <= 1e-12 or span_y <= 1e-12:
        return 0.0

    scale = float(size - 1)
    pts_a = np.empty_like(arr_a, dtype=np.int32)
    pts_b = np.empty_like(arr_b, dtype=np.int32)
    pts_a[:, 0] = np.round(((arr_a[:, 0] - x_min) / span_x) * scale).astype(np.int32)
    pts_a[:, 1] = np.round(((arr_a[:, 1] - y_min) / span_y) * scale).astype(np.int32)
    pts_b[:, 0] = np.round(((arr_b[:, 0] - x_min) / span_x) * scale).astype(np.int32)
    pts_b[:, 1] = np.round(((arr_b[:, 1] - y_min) / span_y) * scale).astype(np.int32)

    mask_a = np.zeros((size, size), dtype=np.uint8)
    mask_b = np.zeros((size, size), dtype=np.uint8)
    cv2.fillPoly(mask_a, [pts_a], 1)
    cv2.fillPoly(mask_b, [pts_b], 1)
    union = int(np.count_nonzero(mask_a | mask_b))
    if union == 0:
        return 0.0
    inter = int(np.count_nonzero(mask_a & mask_b))
    return inter / union


def _cross_2d(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    v1x = float(p1[0] - p0[0])
    v1y = float(p1[1] - p0[1])
    v2x = float(p2[0] - p1[0])
    v2y = float(p2[1] - p1[1])
    return v1x * v2y - v1y * v2x


def order_4corners_cw(pts: np.ndarray) -> Corners4:
    """Order 4 convex vertices in image coordinates as [TL, TR, BR, BL] (CW)."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape != (4, 2) or not np.isfinite(arr).all():
        raise PolygonValidationError("invalid_vertex_count", f"Expected (4, 2), got {arr.shape}")

    crosses = [_cross_2d(arr[i], arr[(i + 1) % 4], arr[(i + 2) % 4]) for i in range(4)]
    eps = 1e-9
    if all(c < -eps for c in crosses):
        arr = arr[::-1].copy()
        crosses = [_cross_2d(arr[i], arr[(i + 1) % 4], arr[(i + 2) % 4]) for i in range(4)]
    elif not all(c > eps for c in crosses):
        raise PolygonValidationError("non_convex_polygon", f"cross_products={crosses}")

    edges: list[tuple[int, float, float, float]] = []
    for i in range(4):
        p_curr = arr[i]
        p_next = arr[(i + 1) % 4]
        dx = float(p_next[0] - p_curr[0])
        dy = float(p_next[1] - p_curr[1])
        mean_y = 0.5 * float(p_curr[1] + p_next[1])
        edges.append((i, dx, dy, mean_y))

    horizontal_top = [e for e in edges if e[1] > 0.0 and abs(e[1]) >= abs(e[2])]
    if horizontal_top:
        top_idx = min(horizontal_top, key=lambda e: (e[3], abs(e[2]) / max(e[1], 1e-9)))[0]
    else:
        pos_dx = [e for e in edges if e[1] > 0.0]
        if pos_dx:
            top_idx = min(pos_dx, key=lambda e: e[3])[0]
        else:
            top_idx = min(edges, key=lambda e: e[3])[0]

    ordered: list[CornerPair] = []
    for offset in range(4):
        pt = arr[(top_idx + offset) % 4]
        ordered.append((float(pt[0]), float(pt[1])))
    return (ordered[0], ordered[1], ordered[2], ordered[3])


def _reduce_polygon_to_4(clipped: np.ndarray) -> tuple[np.ndarray, bool]:
    """Reduce >4 vertex polygon to 4 convex corners preserving trapezoidal shape."""
    pts_f32 = clipped.astype(np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(pts_f32).reshape(-1, 2)
    if len(hull) == 4:
        return hull.astype(np.float64), False

    if len(hull) > 4:
        perimeter = float(cv2.arcLength(hull.astype(np.float32).reshape(-1, 1, 2), True))
        lo = 1e-4 * max(perimeter, 1e-4)
        hi = 0.35 * max(perimeter, 1e-4)
        best_quad: np.ndarray | None = None
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            approx = cv2.approxPolyDP(hull.astype(np.float32).reshape(-1, 1, 2), mid, True).reshape(
                -1, 2
            )
            if len(approx) == 4:
                best_quad = approx.astype(np.float64)
                break
            if len(approx) > 4:
                lo = mid
            else:
                hi = mid

        if best_quad is not None and polygon_iou_raster(clipped, best_quad) >= _MIN_APPROX_IOU:
            return np.clip(best_quad, 0.0, 1.0), False

    rect = cv2.minAreaRect(hull.astype(np.float32))
    box = np.clip(cv2.boxPoints(rect).astype(np.float64), 0.0, 1.0)
    return box, True


def normalize_polygon_label(coords: list[tuple[float, float]]) -> NormalizedPolygonResult:
    """Validate, clip, reduce to 4 CW corners, and compute tight normalized bbox."""
    if len(coords) < 4:
        raise PolygonValidationError("too_few_vertices", f"count={len(coords)}")

    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or not np.isfinite(arr).all():
        raise PolygonValidationError("non_finite_coords")

    if bool(np.any(arr < _MIN_PRECLIP_COORD) or np.any(arr > _MAX_PRECLIP_COORD)):
        raise PolygonValidationError("out_of_bounds_coords")

    clipped = np.clip(arr, 0.0, 1.0)
    used_min_rect = False
    if len(clipped) > 4:
        if polygon_area(clipped) < _MIN_AREA_NORM:
            raise PolygonValidationError("degenerate_area")
        quad, used_min_rect = _reduce_polygon_to_4(clipped)
        corners_cw = order_4corners_cw(quad)
    else:
        corners_cw = order_4corners_cw(clipped)
        quad = np.asarray(corners_cw, dtype=np.float64)

    if polygon_area(quad) < _MIN_AREA_NORM:
        raise PolygonValidationError("degenerate_area")
    xs = [c[0] for c in corners_cw]
    ys = [c[1] for c in corners_cw]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    w = max(0.0, min(1.0, x_max - x_min))
    h = max(0.0, min(1.0, y_max - y_min))
    cx = max(0.0, min(1.0, 0.5 * (x_min + x_max)))
    cy = max(0.0, min(1.0, 0.5 * (y_min + y_max)))
    if not (math.isfinite(w) and math.isfinite(h) and w > 0.0 and h > 0.0):
        raise PolygonValidationError("degenerate_bbox")

    return NormalizedPolygonResult(
        corners_cw=corners_cw,
        bbox_xywh_norm=(cx, cy, w, h),
        used_min_area_rect=used_min_rect,
    )
