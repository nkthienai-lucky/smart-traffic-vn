"""BaseDetector protocol and Layer 5 runtime detection boundary validation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES
from traffic_vn.errors import ErrorCode
from traffic_vn.logging_utils import StructuredLogger
from traffic_vn.schemas import CanonicalClassId, CanonicalClassName, Detection


@runtime_checkable
class BaseDetector(Protocol):
    """Unified detector contract shared across PyTorch, ONNX, and TensorRT backends."""

    @property
    def model_name(self) -> str: ...

    @property
    def param_count(self) -> int: ...

    @property
    def backend(self) -> str: ...

    def warmup(self, iters: int = 2) -> None: ...

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]: ...

    def predict_batch(self, frames_bgr: Sequence[np.ndarray]) -> list[list[Detection]]: ...


def _clip_and_build(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    conf: float,
    class_id: int,
    frame_w: int,
    frame_h: int,
) -> Detection | None:
    if not (
        math.isfinite(x1)
        and math.isfinite(y1)
        and math.isfinite(x2)
        and math.isfinite(y2)
        and math.isfinite(conf)
    ):
        return None
    if class_id not in CANONICAL_CLASSES:
        return None
    if not (0.0 <= conf <= 1.0):
        return None

    cx1 = max(0.0, min(float(frame_w), float(x1)))
    cy1 = max(0.0, min(float(frame_h), float(y1)))
    cx2 = max(0.0, min(float(frame_w), float(x2)))
    cy2 = max(0.0, min(float(frame_h), float(y2)))
    if cx1 >= cx2 or cy1 >= cy2:
        return None

    cid: CanonicalClassId = class_id  # type: ignore[assignment]
    cname: CanonicalClassName = CANONICAL_CLASSES[class_id]  # type: ignore[assignment]
    return Detection(
        xyxy=(cx1, cy1, cx2, cy2),
        conf=float(conf),
        class_id=cid,
        class_name=cname,
    )


def validate_detections(
    detections: Sequence[Detection],
    frame_w: int,
    frame_h: int,
    *,
    logger: StructuredLogger | None = None,
    cam_id: str | None = None,
    frame_id: int | None = None,
) -> list[Detection]:
    """Clip and validate Detection objects to frame bounds, logging CV_TRACK_001 on bad boxes."""
    valid: list[Detection] = []
    invalid_count = 0
    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        built = _clip_and_build(x1, y1, x2, y2, det.conf, int(det.class_id), frame_w, frame_h)
        if built is None:
            invalid_count += 1
        else:
            valid.append(built)

    if invalid_count > 0 and logger is not None:
        logger.warning(
            f"Filtered {invalid_count} invalid detection(s) at detector boundary",
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=ErrorCode.CV_TRACK_001,
            context={"filtered_count": invalid_count, "frame_wh": [frame_w, frame_h]},
        )
    return valid


def sanitize_raw_detections(
    boxes_xyxy: np.ndarray,
    confs: np.ndarray,
    class_ids: np.ndarray,
    frame_w: int,
    frame_h: int,
    *,
    logger: StructuredLogger | None = None,
    cam_id: str | None = None,
    frame_id: int | None = None,
) -> list[Detection]:
    """Convert raw backend arrays into validated Detection objects, logging CV_TRACK_001."""
    n = len(boxes_xyxy)
    if n == 0:
        return []

    boxes = np.asarray(boxes_xyxy, dtype=np.float64)
    conf_arr = np.asarray(confs, dtype=np.float64)
    cid_arr = np.asarray(class_ids, dtype=np.int64)
    fw = float(frame_w)
    fh = float(frame_h)

    finite_mask = np.all(np.isfinite(boxes), axis=1) & np.isfinite(conf_arr)
    cls_ok = (cid_arr >= 0) & (cid_arr <= 5)
    conf_ok = (conf_arr >= 0.0) & (conf_arr <= 1.0)
    cx1 = np.clip(boxes[:, 0], 0.0, fw)
    cy1 = np.clip(boxes[:, 1], 0.0, fh)
    cx2 = np.clip(boxes[:, 2], 0.0, fw)
    cy2 = np.clip(boxes[:, 3], 0.0, fh)
    geom_ok = (cx1 < cx2) & (cy1 < cy2)
    keep_mask = finite_mask & cls_ok & conf_ok & geom_ok

    invalid_count = int(n - int(np.count_nonzero(keep_mask)))
    valid: list[Detection] = []
    for x1, y1, x2, y2, c, cid_raw in zip(
        cx1[keep_mask].tolist(),
        cy1[keep_mask].tolist(),
        cx2[keep_mask].tolist(),
        cy2[keep_mask].tolist(),
        conf_arr[keep_mask].tolist(),
        cid_arr[keep_mask].tolist(),
        strict=True,
    ):
        cid: CanonicalClassId = cid_raw
        cname: CanonicalClassName = CANONICAL_CLASSES[cid_raw]  # type: ignore[assignment]
        valid.append(
            Detection.model_construct(
                xyxy=(float(x1), float(y1), float(x2), float(y2)),
                conf=float(c),
                class_id=cid,
                class_name=cname,
            )
        )

    if invalid_count > 0 and logger is not None:
        logger.warning(
            f"Filtered {invalid_count} invalid raw detection(s) from detector backend",
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=ErrorCode.CV_TRACK_001,
            context={"filtered_count": invalid_count, "frame_wh": [frame_w, frame_h]},
        )
    return valid


_FOUR_WHEELER_CLASSES: frozenset[int] = frozenset({1, 2, 3})
_BIKE_CLASSES: frozenset[int] = frozenset({0, 4})


def box_iou_and_iomin(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Compute `(IoU, IoMin)` where `IoMin = inter / min(area_a, area_b)`."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return (0.0, 0.0)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    union = max(1e-6, area_a + area_b - inter)
    min_area = max(1e-6, min(area_a, area_b))
    return (inter / union, inter / min_area)


def postprocess_traffic_detections(
    detections: Sequence[Detection],
    *,
    same_class_iou_thres: float = 0.60,
    nested_iou_thres: float = 0.40,
    nested_iomin_thres: float = 0.90,
    cross_vehicle_iou_thres: float = 0.72,
    cross_vehicle_nested_iou: float = 0.60,
    cross_vehicle_nested_iomin: float = 0.90,
    suppress_riders: bool = True,
    rider_min_bike_conf: float = 0.25,
) -> list[Detection]:
    """Deduplicate nested/cross-vehicle boxes and suppress motorbike-seated rider boxes."""
    if not detections:
        return []

    sorted_dets = sorted(detections, key=lambda d: d.conf, reverse=True)
    n = len(sorted_dets)
    boxes = np.asarray([d.xyxy for d in sorted_dets], dtype=np.float64)
    cids = [int(d.class_id) for d in sorted_dets]

    ix1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
    iy1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
    ix2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
    iy2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    areas = np.maximum(1e-6, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    union = np.maximum(1e-6, areas[:, None] + areas[None, :] - inter)
    min_area = np.maximum(1e-6, np.minimum(areas[:, None], areas[None, :]))
    iou_mat = (inter / union).tolist()
    iomin_mat = (inter / min_area).tolist()

    kept_idx: list[int] = []
    for i in range(n):
        c_cid = cids[i]
        c_is_four_wheeler = c_cid in _FOUR_WHEELER_CLASSES
        iou_row = iou_mat[i]
        iomin_row = iomin_mat[i]
        suppressed = False
        for j in kept_idx:
            iou = iou_row[j]
            if iou == 0.0:
                continue
            e_cid = cids[j]
            if c_cid == e_cid:
                if iou >= same_class_iou_thres or (
                    iou >= nested_iou_thres and iomin_row[j] >= nested_iomin_thres
                ):
                    suppressed = True
                    break
            elif (
                c_is_four_wheeler
                and e_cid in _FOUR_WHEELER_CLASSES
                and (
                    iou >= cross_vehicle_iou_thres
                    or (
                        iou >= cross_vehicle_nested_iou
                        and iomin_row[j] >= cross_vehicle_nested_iomin
                    )
                )
            ):
                suppressed = True
                break
        if not suppressed:
            kept_idx.append(i)

    if not suppress_riders:
        return [sorted_dets[i] for i in kept_idx]

    bike_indices = [
        j
        for j in kept_idx
        if cids[j] in _BIKE_CLASSES and sorted_dets[j].conf >= rider_min_bike_conf
    ]
    if not bike_indices:
        return [sorted_dets[i] for i in kept_idx]

    final_dets: list[Detection] = []
    for i in kept_idx:
        det = sorted_dets[i]
        if cids[i] != 5:
            final_dets.append(det)
            continue
        p_cx = 0.5 * (det.xyxy[0] + det.xyxy[2])
        p_w = max(1.0, det.xyxy[2] - det.xyxy[0])
        p_y2 = det.xyxy[3]
        is_rider = False
        iou_row = iou_mat[i]
        iomin_row = iomin_mat[i]
        for j in bike_indices:
            if iou_row[j] < 0.20 and iomin_row[j] < 0.45:
                continue
            bike = sorted_dets[j]
            m_cx = 0.5 * (bike.xyxy[0] + bike.xyxy[2])
            m_w = max(1.0, bike.xyxy[2] - bike.xyxy[0])
            m_h = max(1.0, bike.xyxy[3] - bike.xyxy[1])
            if abs(p_cx - m_cx) <= 0.60 * max(m_w, p_w) and p_y2 <= bike.xyxy[3] + 0.15 * m_h:
                is_rider = True
                break
        if not is_rider:
            final_dets.append(det)
    return final_dets
