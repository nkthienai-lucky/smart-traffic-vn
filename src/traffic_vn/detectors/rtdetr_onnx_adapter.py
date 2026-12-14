"""License-clean Apache-2.0 contract adapter for NMS-free end-to-end ONNX Nano detectors."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES, COCO_TO_CANONICAL
from traffic_vn.detectors.base import sanitize_raw_detections
from traffic_vn.detectors.budget import check_nano_budget, count_onnx_params
from traffic_vn.detectors.onnx_adapter import create_onnx_session, letterbox_square
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.schemas import Detection


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -60.0, 60.0)
    return np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float32)


class OnnxEndToEndNanoDetector:
    """NMS-free query-based ONNX detector (RT-DETR / DEIMv2-Nano / D-FINE contract)."""

    def __init__(
        self,
        onnx_path: Path | str,
        *,
        providers: Sequence[str] | None = None,
        imgsz: int = 640,
        conf_floor: float = 0.10,
        max_det: int = 500,
        apply_sigmoid: bool | Literal["auto"] = "auto",
        preprocess_mode: Literal["letterbox", "direct_resize"] = "direct_resize",
        class_map: dict[int, int] | None = None,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._onnx_path = Path(onnx_path)
        self._imgsz = imgsz
        self._conf_floor = conf_floor
        self._max_det = max_det
        self._apply_sigmoid: bool | Literal["auto"] = apply_sigmoid
        self._preprocess_mode: Literal["letterbox", "direct_resize"] = preprocess_mode
        self._explicit_class_map = dict(class_map) if class_map is not None else None
        self._logger = logger or get_logger("rtdetr_onnx_detector")

        self._param_count = count_onnx_params(self._onnx_path)
        check_nano_budget(self._param_count, self._onnx_path)

        self._session = create_onnx_session(self._onnx_path, providers=providers)
        self._active_provider = self._session.get_providers()[0]
        self._input_name = self._session.get_inputs()[0].name
        self._output_names = [out.name for out in self._session.get_outputs()]
        if len(self._output_names) not in (1, 2):
            n_out = len(self._output_names)
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Expected 1 or 2 outputs from end-to-end ONNX detector, got {n_out}",
            )

    @property
    def model_name(self) -> str:
        return self._onnx_path.stem

    @property
    def param_count(self) -> int:
        return self._param_count

    @property
    def backend(self) -> str:
        return f"onnxruntime-e2e:{self._active_provider}"

    def warmup(self, iters: int = 2) -> None:
        dummy = np.zeros((self._imgsz, self._imgsz, 3), dtype=np.uint8)
        for _ in range(max(1, iters)):
            self.predict(dummy)

    def _preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        if self._preprocess_mode == "letterbox":
            padded, scale, pad_l, pad_t = letterbox_square(frame_bgr, new_shape=self._imgsz)
            rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
            chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
            return chw, scale, pad_l, pad_t

        resized = cv2.resize(frame_bgr, (self._imgsz, self._imgsz), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        return chw, 1.0, 0.0, 0.0

    def _resolve_class_map(self, num_classes: int) -> dict[int, int]:
        if self._explicit_class_map is not None:
            return self._explicit_class_map
        if num_classes == len(CANONICAL_CLASSES):
            return {i: i for i in CANONICAL_CLASSES}
        if num_classes == 80:
            return dict(COCO_TO_CANONICAL)
        raise AppError(
            ErrorCode.CV_MODEL_001,
            f"Cannot infer class_map for num_classes={num_classes}; pass explicit class_map",
        )

    def _decode_single(
        self,
        boxes_cxcywh: np.ndarray,
        scores_raw: np.ndarray,
        *,
        orig_wh: tuple[int, int],
        scale: float,
        pad_left: float,
        pad_top: float,
    ) -> list[Detection]:
        scores = np.asarray(scores_raw, dtype=np.float32)
        boxes_arr = np.asarray(boxes_cxcywh, dtype=np.float32)
        if scores.size == 0 or boxes_arr.size == 0:
            return []

        finite_scores_mask = np.isfinite(scores)
        if not np.any(finite_scores_mask):
            return []

        finite_only = np.where(finite_scores_mask, scores, np.nan)
        with np.errstate(invalid="ignore"):
            s_min = float(np.nanmin(finite_only))
            s_max = float(np.nanmax(finite_only))
        needs_sigmoid = self._apply_sigmoid is True or (
            self._apply_sigmoid == "auto" and (s_min < 0.0 or s_max > 1.0)
        )
        if needs_sigmoid:
            scores = _sigmoid(np.where(finite_scores_mask, scores, -60.0))

        num_classes = scores.shape[1]
        cmap = self._resolve_class_map(num_classes)
        mapped_cols = sorted(cmap.keys())
        if not mapped_cols:
            return []

        valid_scores = scores[:, mapped_cols]
        best_pos = np.argmax(valid_scores, axis=1)
        best_confs = valid_scores[np.arange(len(scores)), best_pos]
        best_cids = np.array([cmap[mapped_cols[p]] for p in best_pos], dtype=np.int32)

        valid_row_mask = (
            np.all(finite_scores_mask[:, mapped_cols], axis=1)
            & np.all(np.isfinite(boxes_arr), axis=1)
            & (boxes_arr[:, 2] > 0.0)
            & (boxes_arr[:, 3] > 0.0)
        )
        with np.errstate(invalid="ignore"):
            keep = valid_row_mask & (best_confs >= self._conf_floor) & (best_confs <= 1.0)
        if not np.any(keep):
            return []

        kept_boxes = boxes_arr[keep]
        kept_confs = best_confs[keep]
        kept_cids = best_cids[keep]

        order = np.argsort(-kept_confs)[: self._max_det]
        kept_boxes = kept_boxes[order]
        kept_confs = kept_confs[order]
        kept_cids = kept_cids[order]

        cx = kept_boxes[:, 0]
        cy = kept_boxes[:, 1]
        bw = kept_boxes[:, 2]
        bh = kept_boxes[:, 3]
        nx1 = cx - 0.5 * bw
        ny1 = cy - 0.5 * bh
        nx2 = cx + 0.5 * bw
        ny2 = cy + 0.5 * bh

        orig_w, orig_h = orig_wh
        if self._preprocess_mode == "letterbox":
            px1 = (nx1 * self._imgsz - pad_left) / scale
            py1 = (ny1 * self._imgsz - pad_top) / scale
            px2 = (nx2 * self._imgsz - pad_left) / scale
            py2 = (ny2 * self._imgsz - pad_top) / scale
        else:
            px1 = nx1 * orig_w
            py1 = ny1 * orig_h
            px2 = nx2 * orig_w
            py2 = ny2 * orig_h

        xyxy = np.stack([px1, py1, px2, py2], axis=1)
        return sanitize_raw_detections(
            xyxy,
            kept_confs,
            kept_cids,
            orig_w,
            orig_h,
            logger=self._logger,
        )

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        return self.predict_batch([frame_bgr])[0]

    def predict_batch(self, frames_bgr: Sequence[np.ndarray]) -> list[list[Detection]]:
        if not frames_bgr:
            return []

        outputs: list[list[Detection]] = []
        for frame in frames_bgr:
            h, w = frame.shape[:2]
            chw, scale, pad_l, pad_t = self._preprocess(frame)
            batch = np.expand_dims(chw, axis=0)
            raw_outs = self._session.run(self._output_names, {self._input_name: batch})
            if len(raw_outs) == 2:
                a0, a1 = np.asarray(raw_outs[0])[0], np.asarray(raw_outs[1])[0]
                if a0.shape[-1] == 4:
                    boxes, scores = a0, a1
                elif a1.shape[-1] == 4:
                    boxes, scores = a1, a0
                else:
                    raise AppError(
                        ErrorCode.CV_MODEL_001,
                        f"Expected one (Q, 4) box tensor, got {a0.shape} and {a1.shape}",
                    )
            else:
                merged = np.asarray(raw_outs[0])[0]
                if merged.ndim != 2 or merged.shape[1] <= 4:
                    raise AppError(
                        ErrorCode.CV_MODEL_001,
                        f"Expected (Q, 4+C) tensor, got {merged.shape}",
                    )
                boxes, scores = merged[:, :4], merged[:, 4:]

            outputs.append(
                self._decode_single(
                    boxes,
                    scores,
                    orig_wh=(w, h),
                    scale=scale,
                    pad_left=pad_l,
                    pad_top=pad_t,
                )
            )
        return outputs
