"""Overflow-safe symmetric Buffered IoU (C-BIoU), Size-Ratio Guard, and Hungarian matching."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

_DISALLOWED_COST: float = 1e6
_MIN_RATIO_SIZE: float = 1e-3
_LARGE_SIDE_THRESHOLD: float = 1e150


def _validate_boxes(boxes: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"{name} must have shape (N, 4), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite coordinates")
    return arr


def _validate_beta_vec(beta: float | np.ndarray, length: int, name: str) -> np.ndarray:
    arr = np.asarray(beta, dtype=np.float64)
    if arr.ndim == 0:
        val = float(arr)
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")
        return np.full(length, val, dtype=np.float64)
    if arr.shape != (length,):
        raise ValueError(f"{name} must be scalar or shape ({length},), got {arr.shape}")
    if not np.isfinite(arr).all() or bool(np.any(arr < 0.0)):
        raise ValueError(f"{name} must contain finite values >= 0.0")
    return arr


def _extract_safe_wh(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    return w, h


def _expand_boxes_vec(boxes: np.ndarray, beta_vec: np.ndarray) -> np.ndarray:
    if not bool(np.any(beta_vec > 0.0)):
        return boxes
    w, h = _extract_safe_wh(boxes)
    xc = boxes[:, 0] + 0.5 * (boxes[:, 2] - boxes[:, 0])
    yc = boxes[:, 1] + 0.5 * (boxes[:, 3] - boxes[:, 1])
    half_w = 0.5 * w * (1.0 + beta_vec)
    half_h = 0.5 * h * (1.0 + beta_vec)
    return np.stack((xc - half_w, yc - half_h, xc + half_w, yc + half_h), axis=1)


def _pairwise_iou_from_axes(
    ax1: np.ndarray,
    ay1: np.ndarray,
    ax2: np.ndarray,
    ay2: np.ndarray,
    bx1: np.ndarray,
    by1: np.ndarray,
    bx2: np.ndarray,
    by2: np.ndarray,
) -> np.ndarray:
    w_a = np.maximum(ax2 - ax1, 0.0)
    h_a = np.maximum(ay2 - ay1, 0.0)
    w_b = np.maximum(bx2 - bx1, 0.0)
    h_b = np.maximum(by2 - by1, 0.0)
    area_a = w_a * h_a
    area_b = w_b * h_b

    inter_w = np.maximum(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0.0)
    inter_h = np.maximum(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0.0)
    inter = inter_w * inter_h

    union = area_a + area_b - inter
    iou = np.zeros_like(union, dtype=np.float64)
    np.divide(inter, union, out=iou, where=union > 0.0)
    np.clip(iou, 0.0, 1.0, out=iou)
    return iou


def _expand_scaled_axis_vec(
    c1: np.ndarray,
    c2: np.ndarray,
    beta_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if not bool(np.any(beta_grid > 0.0)):
        return c1, c2
    dx = c2 - c1
    w = np.maximum(dx, 0.0)
    center = c1 + 0.5 * dx
    large_beta = beta_grid > _LARGE_SIDE_THRESHOLD
    if bool(np.any(large_beta)):
        inv_b = np.where(large_beta, 1.0 / (1.0 + beta_grid), 1.0)
        center = center * inv_b
        half_w = np.where(large_beta, 0.5 * w, 0.5 * w * (1.0 + beta_grid))
    else:
        half_w = 0.5 * w * (1.0 + beta_grid)
    return center - half_w, center + half_w


def _pairwise_iou_extreme(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    beta_a: np.ndarray,
    beta_b: np.ndarray,
) -> np.ndarray:
    abs_xa = np.maximum(np.abs(boxes_a[:, 0]), np.abs(boxes_a[:, 2]))[:, None]
    abs_xb = np.maximum(np.abs(boxes_b[:, 0]), np.abs(boxes_b[:, 2]))[None, :]
    max_x = np.maximum(abs_xa, abs_xb)
    scale_x = np.where(max_x > _LARGE_SIDE_THRESHOLD, max_x, 1.0)

    abs_ya = np.maximum(np.abs(boxes_a[:, 1]), np.abs(boxes_a[:, 3]))[:, None]
    abs_yb = np.maximum(np.abs(boxes_b[:, 1]), np.abs(boxes_b[:, 3]))[None, :]
    max_y = np.maximum(abs_ya, abs_yb)
    scale_y = np.where(max_y > _LARGE_SIDE_THRESHOLD, max_y, 1.0)

    ba_col = beta_a[:, None]
    bb_row = beta_b[None, :]

    ax1, ax2 = _expand_scaled_axis_vec(
        boxes_a[:, None, 0] / scale_x, boxes_a[:, None, 2] / scale_x, ba_col
    )
    bx1, bx2 = _expand_scaled_axis_vec(
        boxes_b[None, :, 0] / scale_x, boxes_b[None, :, 2] / scale_x, bb_row
    )
    ay1, ay2 = _expand_scaled_axis_vec(
        boxes_a[:, None, 1] / scale_y, boxes_a[:, None, 3] / scale_y, ba_col
    )
    by1, by2 = _expand_scaled_axis_vec(
        boxes_b[None, :, 1] / scale_y, boxes_b[None, :, 3] / scale_y, bb_row
    )
    return _pairwise_iou_from_axes(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2)


def _compute_biou_core(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    beta_a: np.ndarray,
    beta_b: np.ndarray,
) -> np.ndarray:
    max_coord = max(float(np.max(np.abs(boxes_a))), float(np.max(np.abs(boxes_b))))
    max_beta = max(float(np.max(beta_a)), float(np.max(beta_b)))
    if max_coord > _LARGE_SIDE_THRESHOLD or (
        max_beta > 0.0 and max_coord > _LARGE_SIDE_THRESHOLD / (1.0 + max_beta)
    ):
        return _pairwise_iou_extreme(boxes_a, boxes_b, beta_a, beta_b)

    exp_a = _expand_boxes_vec(boxes_a, beta_a)
    exp_b = _expand_boxes_vec(boxes_b, beta_b)
    return _pairwise_iou_from_axes(
        exp_a[:, None, 0],
        exp_a[:, None, 1],
        exp_a[:, None, 2],
        exp_a[:, None, 3],
        exp_b[None, :, 0],
        exp_b[None, :, 1],
        exp_b[None, :, 2],
        exp_b[None, :, 3],
    )


def _size_ratio_rejection_core(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    ratio_limit: float,
) -> np.ndarray:
    if (
        float(np.max(np.abs(boxes_a))) > _LARGE_SIDE_THRESHOLD
        or float(np.max(np.abs(boxes_b))) > _LARGE_SIDE_THRESHOLD
    ):
        half_w_a = np.maximum(0.5 * boxes_a[:, 2] - 0.5 * boxes_a[:, 0], 0.0)
        half_h_a = np.maximum(0.5 * boxes_a[:, 3] - 0.5 * boxes_a[:, 1], 0.0)
        half_w_b = np.maximum(0.5 * boxes_b[:, 2] - 0.5 * boxes_b[:, 0], 0.0)
        half_h_b = np.maximum(0.5 * boxes_b[:, 3] - 0.5 * boxes_b[:, 1], 0.0)
        min_half = 0.5 * _MIN_RATIO_SIZE
        wa_s = np.maximum(half_w_a, min_half)[:, None]
        ha_s = np.maximum(half_h_a, min_half)[:, None]
        wb_s = np.maximum(half_w_b, min_half)[None, :]
        hb_s = np.maximum(half_h_b, min_half)[None, :]
        return (
            (wa_s / ratio_limit > wb_s)
            | (wb_s / ratio_limit > wa_s)
            | (ha_s / ratio_limit > hb_s)
            | (hb_s / ratio_limit > ha_s)
        )

    w_a, h_a = _extract_safe_wh(boxes_a)
    w_b, h_b = _extract_safe_wh(boxes_b)
    w_a_safe = np.maximum(w_a, _MIN_RATIO_SIZE)[:, None]
    h_a_safe = np.maximum(h_a, _MIN_RATIO_SIZE)[:, None]
    w_b_safe = np.maximum(w_b, _MIN_RATIO_SIZE)[None, :]
    h_b_safe = np.maximum(h_b, _MIN_RATIO_SIZE)[None, :]
    w_ratio = np.maximum(w_a_safe / w_b_safe, w_b_safe / w_a_safe)
    h_ratio = np.maximum(h_a_safe / h_b_safe, h_b_safe / h_a_safe)
    return np.asarray((w_ratio > ratio_limit) | (h_ratio > ratio_limit), dtype=bool)


def compute_biou_matrix(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    beta_a: float | np.ndarray = 0.0,
    beta_b: float | np.ndarray | None = None,
) -> np.ndarray:
    """Compute symmetric per-box Buffered IoU matrix of shape (N, M) for XYXY boxes."""
    arr_a = _validate_boxes(boxes_a, "boxes_a")
    arr_b = _validate_boxes(boxes_b, "boxes_b")
    n, m = arr_a.shape[0], arr_b.shape[0]
    ba = _validate_beta_vec(beta_a, n, "beta_a")
    if beta_b is None:
        if np.asarray(beta_a).ndim == 0:
            bb = _validate_beta_vec(beta_a, m, "beta_b")
        else:
            raise ValueError("beta_b must be provided explicitly when beta_a is a vector")
    else:
        bb = _validate_beta_vec(beta_b, m, "beta_b")

    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)
    return _compute_biou_core(arr_a, arr_b, ba, bb)


def compute_size_ratio_rejection(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    size_ratio_max: float | None,
) -> np.ndarray:
    """Compute boolean (N, M) mask where width/height ratio exceeds size_ratio_max."""
    arr_a = _validate_boxes(boxes_a, "boxes_a")
    arr_b = _validate_boxes(boxes_b, "boxes_b")
    n, m = arr_a.shape[0], arr_b.shape[0]
    if size_ratio_max is None or size_ratio_max <= 0.0 or n == 0 or m == 0:
        return np.zeros((n, m), dtype=bool)
    if size_ratio_max < 1.0:
        raise ValueError(f"size_ratio_max must be >= 1.0, got {size_ratio_max}")
    return _size_ratio_rejection_core(arr_a, arr_b, float(size_ratio_max))


def linear_match(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    *,
    beta_a: float | np.ndarray = 0.0,
    beta_b: float | np.ndarray | None = None,
    min_biou: float = 0.20,
    size_ratio_max: float | None = 2.5,
    extra_disallow_mask: np.ndarray | None = None,
    extra_cost: np.ndarray | None = None,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match two (N, 4)/(M, 4) XYXY box sets via gated finite Hungarian assignment."""
    arr_a = _validate_boxes(boxes_a, "boxes_a")
    arr_b = _validate_boxes(boxes_b, "boxes_b")
    n, m = arr_a.shape[0], arr_b.shape[0]
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))

    biou = compute_biou_matrix(arr_a, arr_b, beta_a=beta_a, beta_b=beta_b)
    size_rejected = compute_size_ratio_rejection(arr_a, arr_b, size_ratio_max)
    invalid_mask = (biou <= 0.0) | (biou < min_biou) | size_rejected
    if extra_disallow_mask is not None:
        if extra_disallow_mask.shape != (n, m):
            raise ValueError(
                f"extra_disallow_mask must have shape {(n, m)}, got {extra_disallow_mask.shape}"
            )
        invalid_mask = invalid_mask | extra_disallow_mask

    cost = 1.0 - biou
    if extra_cost is not None:
        if extra_cost.shape != (n, m):
            raise ValueError(f"extra_cost must have shape {(n, m)}, got {extra_cost.shape}")
        cost = cost + extra_cost
    cost[invalid_mask] = _DISALLOWED_COST
    row_ind, col_ind = linear_sum_assignment(cost)

    matched: list[tuple[int, int]] = []
    matched_rows: set[int] = set()
    matched_cols: set[int] = set()
    for r, c in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        if not invalid_mask[r, c]:
            matched.append((r, c))
            matched_rows.add(r)
            matched_cols.add(c)

    unmatched_rows = [i for i in range(n) if i not in matched_rows]
    unmatched_cols = [j for j in range(m) if j not in matched_cols]
    return matched, unmatched_rows, unmatched_cols
