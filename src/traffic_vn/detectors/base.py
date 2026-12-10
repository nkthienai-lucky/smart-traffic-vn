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
