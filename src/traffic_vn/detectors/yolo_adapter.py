"""Isolated AGPL-3.0 Ultralytics YOLO11n adapter implementing BaseDetector."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from ultralytics import YOLO  # type: ignore[attr-defined]

from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES, COCO_TO_CANONICAL
from traffic_vn.detectors.base import sanitize_raw_detections
from traffic_vn.detectors.budget import check_nano_budget
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.schemas import Detection


class YOLO11nDetector:
    """Ultralytics YOLO11n detector wrapped behind BaseDetector with All-Nano budget guard."""

    def __init__(
        self,
        weights: Path | str = Path("models/yolo11n.pt"),
        *,
        device: str = "cuda:0",
        imgsz: int | tuple[int, int] = 640,
        conf_floor: float = 0.10,
        iou_thres: float = 0.70,
        max_det: int = 500,
        agnostic_nms: bool = True,
        class_mode: Literal["auto", "coco", "canonical"] = "auto",
        logger: StructuredLogger | None = None,
    ) -> None:
        self._weights = Path(weights)
        self._device = device
        self._imgsz = imgsz
        self._conf_floor = conf_floor
        self._iou_thres = iou_thres
        self._max_det = max_det
        self._agnostic_nms = agnostic_nms
        self._logger = logger or get_logger("yolo11n_detector")

        self._weights.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._model = YOLO(str(self._weights))
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Failed loading YOLO weights {self._weights}: {exc}",
            ) from exc

        inner = getattr(self._model, "model", None)
        if inner is None:
            raise AppError(ErrorCode.CV_MODEL_001, "Ultralytics YOLO instance missing .model")
        self._param_count = sum(int(p.numel()) for p in inner.parameters())
        check_nano_budget(self._param_count)

        names = getattr(self._model, "names", None) or {}
        num_names = len(names)
        if class_mode == "auto":
            if num_names == len(CANONICAL_CLASSES):
                resolved_mode: Literal["coco", "canonical"] = "canonical"
            elif num_names == 80:
                resolved_mode = "coco"
            else:
                raise AppError(
                    ErrorCode.CV_MODEL_001,
                    f"Unsupported YOLO class count {num_names} for auto class_mode",
                )
        else:
            resolved_mode = class_mode
        self._class_map: dict[int, int] = (
            {i: i for i in CANONICAL_CLASSES}
            if resolved_mode == "canonical"
            else dict(COCO_TO_CANONICAL)
        )

    @property
    def model_name(self) -> str:
        return self._weights.stem

    @property
    def param_count(self) -> int:
        return self._param_count

    @property
    def backend(self) -> str:
        return f"ultralytics:{self._device}"

    def warmup(self, iters: int = 2) -> None:
        """Warm up PyTorch/CUDA kernels with blank frames matching configured imgsz."""
        h, w = (
            (int(self._imgsz[0]), int(self._imgsz[1]))
            if isinstance(self._imgsz, tuple)
            else (int(self._imgsz), int(self._imgsz))
        )
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        for _ in range(max(1, iters)):
            self.predict(dummy)

    def _parse_result(self, result: object, frame_w: int, frame_h: int) -> list[Detection]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy_all = boxes.xyxy.detach().cpu().numpy()
        conf_all = boxes.conf.detach().cpu().numpy()
        cls_all = boxes.cls.detach().cpu().numpy().astype(int)

        keep_boxes: list[np.ndarray] = []
        keep_confs: list[float] = []
        keep_cids: list[int] = []
        for box, conf, raw_cls in zip(xyxy_all, conf_all, cls_all, strict=True):
            mapped = self._class_map.get(int(raw_cls))
            if mapped is None:
                continue
            keep_boxes.append(box)
            keep_confs.append(float(conf))
            keep_cids.append(mapped)

        if not keep_boxes:
            return []
        return sanitize_raw_detections(
            np.asarray(keep_boxes, dtype=np.float32),
            np.asarray(keep_confs, dtype=np.float32),
            np.asarray(keep_cids, dtype=np.int32),
            frame_w,
            frame_h,
            logger=self._logger,
        )

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Run single-frame detection with deterministic parity parameters."""
        return self.predict_batch([frame_bgr])[0]

    def predict_batch(self, frames_bgr: Sequence[np.ndarray]) -> list[list[Detection]]:
        """Run batched detection returning canonical Detection lists per frame."""
        if not frames_bgr:
            return []
        pred_imgsz: int | list[int] = (
            [int(self._imgsz[0]), int(self._imgsz[1])]
            if isinstance(self._imgsz, tuple)
            else int(self._imgsz)
        )
        results = self._model.predict(
            source=list(frames_bgr),
            imgsz=pred_imgsz,
            rect=False,
            conf=self._conf_floor,
            iou=self._iou_thres,
            agnostic_nms=self._agnostic_nms,
            max_det=self._max_det,
            device=self._device,
            verbose=False,
        )
        outputs: list[list[Detection]] = []
        for frame, res in zip(frames_bgr, results, strict=True):
            h, w = frame.shape[:2]
            outputs.append(self._parse_result(res, w, h))
        return outputs

    def export_onnx(
        self,
        out_path: Path,
        *,
        imgsz: int | tuple[int, int] = 640,
        opset: int = 17,
        simplify: bool = True,
        dynamic: bool = False,
    ) -> Path:
        """Export FP32 ONNX without baked NMS (static or dynamic batch) and enforce budget."""
        exp_imgsz: int | list[int] = list(imgsz) if isinstance(imgsz, tuple) else imgsz
        exported = Path(
            self._model.export(
                format="onnx",
                imgsz=exp_imgsz,
                opset=opset,
                simplify=simplify,
                dynamic=dynamic,
                nms=False,
                half=False,
                device="cpu",
            )
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if exported.resolve() != out_path.resolve():
            shutil.move(str(exported), str(out_path))
        check_nano_budget(self._param_count, out_path)
        meta_hw = (
            [int(imgsz[0]), int(imgsz[1])] if isinstance(imgsz, tuple) else [int(imgsz), int(imgsz)]
        )
        meta = {
            "param_count": self._param_count,
            "imgsz_hw": meta_hw,
            "dynamic": bool(dynamic),
        }
        out_path.with_name(f"{out_path.name}.meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        return out_path
