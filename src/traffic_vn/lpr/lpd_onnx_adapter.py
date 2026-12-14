"""License-clean ONNX Runtime 4-corner pose and box LPD detector."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from traffic_vn.detectors.onnx_adapter import letterbox_square
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.lpr.rectify import validate_and_order_corners
from traffic_vn.schemas import PixelCorners4, PlateClass, PlateDetection

if TYPE_CHECKING:
    from traffic_vn.runtime.backends import TensorRunner

_LPD_CLASSES: tuple[PlateClass, PlateClass] = ("LpD", "LpV")


def decode_lpd_onnx_output(
    raw_tensor: np.ndarray,
    orig_wh: tuple[int, int],
    *,
    scale: float,
    pad_left: float,
    pad_top: float,
    conf_floor: float = 0.20,
    iou_thres: float = 0.50,
    max_det: int = 20,
    min_area_px: float = 64.0,
    logger: StructuredLogger | None = None,
) -> list[PlateDetection]:
    """Decode `(1, 18, N)` pose LPD or `(1, 6, N)` box LPD ONNX predictions."""
    arr = np.asarray(raw_tensor, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise AppError(ErrorCode.CV_MODEL_001, f"Expected batch=1 LPD tensor, got {arr.shape}")
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] not in (6, 18):
        raise AppError(
            ErrorCode.CV_MODEL_001,
            f"Unsupported LPD ONNX output shape {raw_tensor.shape}; expected 6 or 18 channels",
        )

    has_keypoints = arr.shape[0] == 18
    preds = arr.T  # (N, C)
    cls_scores = preds[:, 4:6]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(preds)), cls_ids]

    with np.errstate(invalid="ignore"):
        keep_mask = (
            np.isfinite(confs)
            & (confs >= conf_floor)
            & (confs <= 1.0)
            & np.all(np.isfinite(preds[:, :4]), axis=1)
            & (preds[:, 2] > 0.0)
            & (preds[:, 3] > 0.0)
        )
    if not np.any(keep_mask):
        return []

    kept = preds[keep_mask]
    kept_confs = confs[keep_mask]
    kept_cids = cls_ids[keep_mask]

    cx, cy, bw, bh = kept[:, 0], kept[:, 1], kept[:, 2], kept[:, 3]
    x1 = cx - 0.5 * bw
    y1 = cy - 0.5 * bh

    nms_boxes = np.stack([x1, y1, bw, bh], axis=1).tolist()
    nms_scores = kept_confs.astype(float).tolist()
    indices_raw = cv2.dnn.NMSBoxes(
        nms_boxes,
        nms_scores,
        score_threshold=conf_floor,
        nms_threshold=iou_thres,
    )
    if len(indices_raw) == 0:
        return []

    indices = np.asarray(indices_raw, dtype=np.int64).reshape(-1)
    order = indices[np.argsort(-kept_confs[indices])]
    if len(order) > max_det:
        order = order[:max_det]

    orig_w, orig_h = orig_wh
    log = logger or get_logger("lpd_onnx_detector")
    results: list[PlateDetection] = []
    for idx in order.tolist():
        bx1 = float(np.clip((x1[idx] - pad_left) / scale, 0.0, float(orig_w)))
        by1 = float(np.clip((y1[idx] - pad_top) / scale, 0.0, float(orig_h)))
        bx2 = float(np.clip(((x1[idx] + bw[idx]) - pad_left) / scale, 0.0, float(orig_w)))
        by2 = float(np.clip(((y1[idx] + bh[idx]) - pad_top) / scale, 0.0, float(orig_h)))
        if not np.isfinite([bx1, by1, bx2, by2]).all() or bx2 <= bx1 + 1e-3 or by2 <= by1 + 1e-3:
            log.warning(
                "Dropped invalid un-letterboxed LPD bounding box",
                error_code=ErrorCode.CV_TRACK_001.value,
            )
            continue

        corners_px: PixelCorners4 | None = None
        if has_keypoints:
            kpt_raw = kept[idx, 6:18].reshape(4, 3)[:, :2]
            kpt_orig = np.empty((4, 2), dtype=np.float64)
            kpt_orig[:, 0] = (kpt_raw[:, 0] - pad_left) / scale
            kpt_orig[:, 1] = (kpt_raw[:, 1] - pad_top) / scale
            try:
                corners_px = validate_and_order_corners(kpt_orig, orig_wh, min_area_px=min_area_px)
            except AppError as exc:
                log.warning(
                    f"Dropped degenerate predicted plate corners: {exc}",
                    error_code=ErrorCode.CV_LPR_001.value,
                )
                corners_px = None

        results.append(
            PlateDetection(
                xyxy=(bx1, by1, bx2, by2),
                conf=float(np.clip(kept_confs[idx], 0.0, 1.0)),
                plate_class=_LPD_CLASSES[int(kept_cids[idx])],
                corners_px=corners_px,
            )
        )
    return results


class OnnxLpdPoseDetector:
    """License-clean Nano 4-corner pose / box LPD detector (ORT, OpenVINO, TRT)."""

    def __init__(
        self,
        onnx_path: Path | str | None = None,
        *,
        providers: Sequence[str] | None = None,
        runner: TensorRunner | None = None,
        model_name: str | None = None,
        imgsz: int = 416,
        conf_floor: float = 0.20,
        iou_thres: float = 0.50,
        max_det: int = 20,
        min_area_px: float = 64.0,
        logger: StructuredLogger | None = None,
    ) -> None:
        from traffic_vn.runtime.backends import OnnxTensorRunner

        if runner is None and onnx_path is None:
            raise AppError(ErrorCode.CV_MODEL_001, "OnnxLpdPoseDetector needs onnx_path or runner")

        self._onnx_path = Path(onnx_path) if onnx_path is not None else None
        self._model_name = model_name or (
            self._onnx_path.stem if self._onnx_path is not None else "lpd_nano"
        )
        self._imgsz = imgsz
        self._conf_floor = conf_floor
        self._iou_thres = iou_thres
        self._max_det = max_det
        self._min_area_px = min_area_px
        self._logger = logger or get_logger("lpd_onnx_detector")

        if runner is not None:
            self._runner: TensorRunner = runner
        else:
            assert self._onnx_path is not None
            self._runner = OnnxTensorRunner(self._onnx_path, providers=providers)

        self._param_count = self._runner.param_count or 0
        if self._runner.param_count is not None and self._param_count > 3_000_000:
            raise AppError(
                ErrorCode.CV_MODEL_005,
                f"LPD params {self._param_count} exceed Nano cap 3,000,000",
            )
        self._active_provider = self._runner.backend_name

        out_shape = self._runner.output_shape
        if len(out_shape) != 3 or (out_shape[1] is not None and out_shape[1] not in (6, 18)):
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Invalid LPD ONNX output tensor shape {out_shape}; expected (1, 6|18, N)",
            )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def param_count(self) -> int:
        return self._param_count

    @property
    def backend(self) -> str:
        return f"lpd:{self._runner.backend_name}"

    def warmup(self, iters: int = 2) -> None:
        dummy = np.zeros((self._imgsz, self._imgsz, 3), dtype=np.uint8)
        for _ in range(max(1, iters)):
            self.predict(dummy)

    def predict(self, crop_bgr: np.ndarray) -> list[PlateDetection]:
        """Detect license plate(s) and 4 CW corners inside a vehicle crop or frame."""
        if crop_bgr.size == 0 or min(crop_bgr.shape[:2]) == 0:
            return []
        orig_h, orig_w = crop_bgr.shape[:2]
        padded, scale, pad_l, pad_t = letterbox_square(crop_bgr, new_shape=self._imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        raw = self._runner.infer(chw[None, ...])
        return decode_lpd_onnx_output(
            raw,
            (orig_w, orig_h),
            scale=scale,
            pad_left=pad_l,
            pad_top=pad_t,
            conf_floor=self._conf_floor,
            iou_thres=self._iou_thres,
            max_det=self._max_det,
            min_area_px=self._min_area_px,
            logger=self._logger,
        )

    def predict_batch(self, crops_bgr: Sequence[np.ndarray]) -> list[list[PlateDetection]]:
        return [self.predict(crop) for crop in crops_bgr]
