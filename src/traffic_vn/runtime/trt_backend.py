"""Thin Traffic-VN adapter delegating TensorRT inference to ``cv_edge_sdk.inference.trt``."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, NoReturn

import numpy as np
from cv_edge_sdk.inference.trt import TrtTensorRunner as _SdkTrtTensorRunner
from cv_edge_sdk.observability.errors import AppError as _SdkAppError

from traffic_vn.errors import AppError, ErrorCode

_logger = logging.getLogger(__name__)
_CANONICAL_COCO_INDICES: tuple[int, ...] = (3, 2, 5, 7, 1, 0)

_SDK_TO_LOCAL_ERROR: dict[str, ErrorCode] = {
    "CV_MODEL_001": ErrorCode.CV_MODEL_001,
    "CV_MODEL_002": ErrorCode.CV_MODEL_002,
    "CV_MODEL_003": ErrorCode.CV_MODEL_002,
    "CV_MODEL_005": ErrorCode.CV_MODEL_005,
}


def _to_imgsz_hw(imgsz: int | tuple[int, int] | None) -> tuple[int, int] | None:
    if imgsz is None:
        return None
    return (imgsz, imgsz) if isinstance(imgsz, int) else (int(imgsz[0]), int(imgsz[1]))


def _translate_sdk_error(
    exc: _SdkAppError,
    *,
    engine_path: Path | None = None,
) -> NoReturn:
    code = _SDK_TO_LOCAL_ERROR.get(exc.code_str, ErrorCode.CV_MODEL_002)
    details = dict(exc.details)
    if engine_path is not None:
        details.setdefault("engine_path", str(engine_path))
    details["cuda_oom"] = exc.code_str == "CV_MODEL_003"
    raise AppError(code, exc.message, details=details) from exc


class TrtTensorRunner:
    """TensorRT 10.x runner backed by ``cv_edge_sdk.inference.trt.TrtTensorRunner``."""

    def __init__(
        self,
        engine_path: Path | str,
        *,
        hard_cap: int = 3_000_000,
        device: str = "cuda:0",
    ) -> None:
        self._engine_path = Path(engine_path)
        try:
            sdk = _SdkTrtTensorRunner(
                self._engine_path,
                device=device,
                param_cap=hard_cap,
                verify_sha256=False,
                strict_meta=False,
            )
        except _SdkAppError as exc:
            _translate_sdk_error(exc, engine_path=self._engine_path)
        self._sdk = sdk
        self._precision = str((sdk.meta.precision if sdk.meta else None) or "fp16")
        self._lock = sdk._lock

    def _validate_in_shape(self, shape: tuple[int, ...]) -> None:
        for idx, exp in enumerate(self._sdk.input_shape):
            if exp is not None and (idx >= len(shape) or shape[idx] != exp):
                raise AppError(
                    ErrorCode.CV_MODEL_002,
                    f"Input shape {shape} mismatches TRT engine shape {self._sdk.input_shape}",
                )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sdk, name)

    @property
    def backend_name(self) -> str:
        return f"tensorrt:{self._precision}"

    @property
    def input_name(self) -> str:
        return self._sdk.input_name

    @property
    def output_name(self) -> str:
        return self._sdk.output_name

    @property
    def input_shape(self) -> tuple[int | None, ...]:
        return self._sdk.input_shape

    @property
    def output_shape(self) -> tuple[int | None, ...]:
        return self._sdk.output_shape

    @property
    def param_count(self) -> int | None:
        return self._sdk.param_count

    def _resolve_class_filter(
        self,
        class_mode: Literal["auto", "coco", "canonical"],
    ) -> tuple[Sequence[int] | None, bool]:
        out_shape = self._sdk.output_shape
        num_channels = out_shape[1] if len(out_shape) >= 2 else None
        if class_mode == "auto":
            resolved: Literal["coco", "canonical"] = "canonical" if num_channels == 10 else "coco"
        else:
            resolved = class_mode

        if resolved == "canonical":
            if num_channels is not None and num_channels != 10:
                raise AppError(
                    ErrorCode.CV_MODEL_001,
                    f"class_mode='canonical' requires 10 channels (4+6), got {num_channels}",
                )
            return None, False

        if num_channels is not None and num_channels != 84:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"class_mode='coco' requires 84 channels (4+80), got {num_channels}",
            )
        return _CANONICAL_COCO_INDICES, True

    def close(self) -> None:
        """Release TensorRT resources idempotently."""
        self._sdk.close()

    def infer(self, batch: np.ndarray) -> np.ndarray:
        self._validate_in_shape(tuple(int(d) for d in batch.shape))
        try:
            return self._sdk.infer(batch, check_finite=False)
        except _SdkAppError as exc:
            _translate_sdk_error(exc, engine_path=self._engine_path)

    def infer_cuda_tensor(self, tensor_cuda: Any) -> np.ndarray:
        try:
            return self._sdk.infer_cuda_tensor(tensor_cuda)
        except _SdkAppError as exc:
            _translate_sdk_error(exc, engine_path=self._engine_path)

    def infer_cuda_tensor_gpu(
        self,
        tensor_cuda: Any,
        *,
        ready_event: Any | None = None,
    ) -> Any:
        try:
            return self._sdk.infer_cuda_tensor_gpu(tensor_cuda, ready_event=ready_event)
        except _SdkAppError as exc:
            _translate_sdk_error(exc, engine_path=self._engine_path)

    def infer_bgr_letterbox(
        self,
        frame_bgr: np.ndarray,
        *,
        imgsz: int | tuple[int, int] = 640,
        pad_value: int = 114,
    ) -> tuple[np.ndarray, float, float, float]:
        hw = _to_imgsz_hw(imgsz)
        if hw is not None:
            self._validate_in_shape((1, 3, hw[0], hw[1]))
        try:
            return self._sdk.infer_bgr_raw_letterbox(
                frame_bgr,
                imgsz_hw=hw,
                pad_value=pad_value,
            )
        except _SdkAppError as exc:
            _translate_sdk_error(exc, engine_path=self._engine_path)

    def infer_batch_bgr_letterbox(
        self,
        frames_bgr: Sequence[np.ndarray],
        *,
        imgsz: int | tuple[int, int] = 640,
        conf_floor: float = 0.20,
        iou_thres: float = 0.45,
        max_det: int = 500,
        class_mode: Literal["auto", "coco", "canonical"] = "auto",
        pad_value: int = 114,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if not frames_bgr:
            return []
        hw = _to_imgsz_hw(imgsz)
        if hw is not None:
            self._validate_in_shape((len(frames_bgr), 3, hw[0], hw[1]))
        class_indices, remap = self._resolve_class_filter(class_mode)
        try:
            return self._sdk.infer_batch_bgr_letterbox(
                frames_bgr,
                imgsz_hw=hw,
                conf_thres=conf_floor,
                iou_thres=iou_thres,
                max_det=max_det,
                class_indices=class_indices,
                remap_class_ids=remap,
                pad_value=pad_value,
            )
        except _SdkAppError as exc:
            _translate_sdk_error(exc, engine_path=self._engine_path)

    def infer_batch_cuda_rgb_letterbox(
        self,
        frames_cuda: Sequence[Any],
        *,
        imgsz: int | tuple[int, int] = 640,
        conf_floor: float = 0.20,
        iou_thres: float = 0.45,
        max_det: int = 500,
        class_mode: Literal["auto", "coco", "canonical"] = "auto",
        pad_value: int = 114,
        ready_event: Any | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if not frames_cuda:
            return []
        hw = _to_imgsz_hw(imgsz)
        if hw is not None:
            self._validate_in_shape((len(frames_cuda), 3, hw[0], hw[1]))
        class_indices, remap = self._resolve_class_filter(class_mode)
        try:
            return self._sdk.infer_batch_cuda_rgb_letterbox(
                frames_cuda,
                imgsz_hw=hw,
                conf_thres=conf_floor,
                iou_thres=iou_thres,
                max_det=max_det,
                class_indices=class_indices,
                remap_class_ids=remap,
                pad_value=pad_value,
                ready_event=ready_event,
            )
        except _SdkAppError as exc:
            _translate_sdk_error(exc, engine_path=self._engine_path)

    def warmup_cuda_graphs(
        self,
        batch_sizes: Sequence[int],
        *,
        imgsz: int | tuple[int, int] | None = None,
    ) -> None:
        try:
            self._sdk.warmup_cuda_graphs(batch_sizes, imgsz_hw=_to_imgsz_hw(imgsz))
        except _SdkAppError as exc:
            _translate_sdk_error(exc, engine_path=self._engine_path)
