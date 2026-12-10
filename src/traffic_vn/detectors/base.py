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
    valid: list[Detection] = []
    invalid_count = 0
    for box, conf, cid in zip(boxes_xyxy, confs, class_ids, strict=True):
        built = _clip_and_build(
            float(box[0]),
            float(box[1]),
            float(box[2]),
            float(box[3]),
            float(conf),
            int(cid),
            frame_w,
            frame_h,
        )
        if built is None:
            invalid_count += 1
        else:
            valid.append(built)

    if invalid_count > 0 and logger is not None:
        logger.warning(
            f"Filtered {invalid_count} invalid raw detection(s) from detector backend",
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=ErrorCode.CV_TRACK_001,
            context={"filtered_count": invalid_count, "frame_wh": [frame_w, frame_h]},
        )
    return valid


_VEHICLE_CLASSES: frozenset[int] = frozenset({0, 1, 2, 3, 4})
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
    same_class_iou_thres: float = 0.45,
    nested_iou_thres: float = 0.35,
    nested_iomin_thres: float = 0.80,
    cross_vehicle_iou_thres: float = 0.50,
    cross_vehicle_nested_iou: float = 0.40,
    cross_vehicle_nested_iomin: float = 0.85,
    suppress_riders: bool = True,
    rider_min_bike_conf: float = 0.25,
) -> list[Detection]:
    """Deduplicate nested/cross-vehicle boxes and suppress motorbike-seated rider boxes."""
    if not detections:
        return []

    sorted_dets = sorted(detections, key=lambda d: d.conf, reverse=True)
    kept: list[Detection] = []
    for cand in sorted_dets:
        c_cid = int(cand.class_id)
        suppressed = False
        for existing in kept:
            e_cid = int(existing.class_id)
            iou, iomin = box_iou_and_iomin(cand.xyxy, existing.xyxy)
            if c_cid == e_cid:
                if iou >= same_class_iou_thres or (
                    iou >= nested_iou_thres and iomin >= nested_iomin_thres
                ):
                    suppressed = True
                    break
            elif (
                c_cid in _VEHICLE_CLASSES
                and e_cid in _VEHICLE_CLASSES
                and (
                    iou >= cross_vehicle_iou_thres
                    or (iou >= cross_vehicle_nested_iou and iomin >= cross_vehicle_nested_iomin)
                )
            ):
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)

    if not suppress_riders:
        return kept

    bikes = [d for d in kept if int(d.class_id) in _BIKE_CLASSES and d.conf >= rider_min_bike_conf]
    if not bikes:
        return kept

    final_dets: list[Detection] = []
    for det in kept:
        if int(det.class_id) != 5:
            final_dets.append(det)
            continue
        p_cx = 0.5 * (det.xyxy[0] + det.xyxy[2])
        p_w = max(1.0, det.xyxy[2] - det.xyxy[0])
        p_y2 = det.xyxy[3]
        is_rider = False
        for bike in bikes:
            iou, iomin = box_iou_and_iomin(det.xyxy, bike.xyxy)
            if iou < 0.20 and iomin < 0.45:
                continue
            m_cx = 0.5 * (bike.xyxy[0] + bike.xyxy[2])
            m_w = max(1.0, bike.xyxy[2] - bike.xyxy[0])
            m_h = max(1.0, bike.xyxy[3] - bike.xyxy[1])
            if abs(p_cx - m_cx) <= 0.60 * max(m_w, p_w) and p_y2 <= bike.xyxy[3] + 0.15 * m_h:
                is_rider = True
                break
        if not is_rider:
            final_dets.append(det)
    return final_dets
