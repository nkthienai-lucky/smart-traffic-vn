"""Offline AGPL-3.0 YOLO11n-pose / box reference adapter strictly for LPD parity evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from traffic_vn.detectors.budget import check_nano_budget
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.lpr.rectify import validate_and_order_corners
from traffic_vn.schemas import PixelCorners4, PlateClass, PlateDetection

_LPD_CLASSES: tuple[PlateClass, PlateClass] = ("LpD", "LpV")


class YOLO11nPoseLpdDetector:
    """Offline PyTorch YOLO11n(-pose) reference adapter matching OnnxLpdPoseDetector params."""

    def __init__(
        self,
        weights: Path | str,
        *,
        device: str = "cpu",
        imgsz: int = 416,
        conf_floor: float = 0.20,
        iou_thres: float = 0.50,
        max_det: int = 20,
        min_area_px: float = 64.0,
        logger: StructuredLogger | None = None,
    ) -> None:
        from ultralytics import YOLO  # type: ignore[attr-defined]

        self._weights = Path(weights)
        if not self._weights.is_file():
            raise AppError(ErrorCode.CV_MODEL_001, f"Missing LPD weights: {self._weights}")

        self._device = device
        self._imgsz = imgsz
        self._conf_floor = conf_floor
        self._iou_thres = iou_thres
        self._max_det = max_det
        self._min_area_px = min_area_px
        self._logger = logger or get_logger("lpd_yolo_detector")

        self._model = YOLO(str(self._weights))
        inner = getattr(self._model, "model", None)
        if inner is None:
            raise AppError(ErrorCode.CV_MODEL_001, f"Loaded empty model from {self._weights}")
        self._param_count = sum(int(p.numel()) for p in inner.parameters())
        check_nano_budget(self._param_count)

    @property
    def param_count(self) -> int:
        return self._param_count

    def warmup(self, iters: int = 2) -> None:
        dummy = np.zeros((self._imgsz, self._imgsz, 3), dtype=np.uint8)
        for _ in range(max(1, iters)):
            self.predict(dummy)

    def _parse_result(self, res: object, orig_w: int, orig_h: int) -> list[PlateDetection]:
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_arr = boxes.xyxy.detach().cpu().numpy()
        conf_arr = boxes.conf.detach().cpu().numpy()
        cls_arr = boxes.cls.detach().cpu().numpy().astype(int)

        keypoints_obj = getattr(res, "keypoints", None)
        kpt_arr = (
            keypoints_obj.xy.detach().cpu().numpy()
            if keypoints_obj is not None and keypoints_obj.xy is not None
            else None
        )

        out: list[PlateDetection] = []
        for idx, (box, conf, cid) in enumerate(zip(xyxy_arr, conf_arr, cls_arr, strict=True)):
            if cid not in (0, 1):
                continue
            bx1 = float(np.clip(box[0], 0.0, float(orig_w)))
            by1 = float(np.clip(box[1], 0.0, float(orig_h)))
            bx2 = float(np.clip(box[2], 0.0, float(orig_w)))
            by2 = float(np.clip(box[3], 0.0, float(orig_h)))
            if bx2 <= bx1 + 1e-3 or by2 <= by1 + 1e-3:
                continue

            corners_px: PixelCorners4 | None = None
            if kpt_arr is not None and idx < len(kpt_arr) and kpt_arr[idx].shape == (4, 2):
                try:
                    corners_px = validate_and_order_corners(
                        kpt_arr[idx], (orig_w, orig_h), min_area_px=self._min_area_px
                    )
                except AppError as exc:
                    self._logger.warning(
                        f"Dropped invalid PyTorch plate corners: {exc}",
                        error_code=ErrorCode.CV_LPR_001.value,
                    )
                    corners_px = None

            out.append(
                PlateDetection(
                    xyxy=(bx1, by1, bx2, by2),
                    conf=float(np.clip(conf, 0.0, 1.0)),
                    plate_class=_LPD_CLASSES[cid],
                    corners_px=corners_px,
                )
            )
        return out

    def predict(self, crop_bgr: np.ndarray) -> list[PlateDetection]:
        return self.predict_batch([crop_bgr])[0]

    def predict_batch(self, crops_bgr: Sequence[np.ndarray]) -> list[list[PlateDetection]]:
        if not crops_bgr:
            return []
        results = self._model.predict(
            source=list(crops_bgr),
            imgsz=self._imgsz,
            rect=False,
            conf=self._conf_floor,
            iou=self._iou_thres,
            agnostic_nms=True,
            max_det=self._max_det,
            device=self._device,
            verbose=False,
        )
        outputs: list[list[PlateDetection]] = []
        for crop, res in zip(crops_bgr, results, strict=True):
            h, w = crop.shape[:2]
            outputs.append(self._parse_result(res, w, h))
        return outputs

    def val_lpd(
        self, data_yaml: Path, *, split: Literal["val", "train"] = "val", imgsz: int = 416
    ) -> dict[str, float]:
        """Run Ultralytics validation returning box mAP metrics."""
        metrics = self._model.val(
            data=str(data_yaml.resolve()),
            split=split,
            imgsz=imgsz,
            device=self._device,
            verbose=False,
        )
        box_m = getattr(metrics, "box", None)
        ap50_per_class = getattr(box_m, "ap50", None)
        out = {
            "map50": float(getattr(box_m, "map50", 0.0)),
            "map50_95": float(getattr(box_m, "map", 0.0)),
            "lpd_ap50": float(ap50_per_class[0]) if ap50_per_class is not None else 0.0,
            "lpv_ap50": float(ap50_per_class[1])
            if ap50_per_class is not None and len(ap50_per_class) > 1
            else 0.0,
        }
        return out
