"""Unified license-clean TensorRunner abstractions for ONNX Runtime and OpenVINO CPU."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import cv2
import numpy as np
import yaml
from cv_edge_sdk.inference.openvino import (
    OpenVinoTensorRunner as _SdkOpenVinoTensorRunner,
)
from cv_edge_sdk.inference.openvino import (
    _get_ov_core as _sdk_get_ov_core,
)
from cv_edge_sdk.inference.runner import (
    normalize_tensor_shape as normalize_tensor_shape,
)
from cv_edge_sdk.inference.runner import (
    read_sidecar_meta,
)
from cv_edge_sdk.observability.errors import AppError as _SdkAppError
from pydantic import ValidationError

from traffic_vn.detectors.budget import check_nano_budget, count_onnx_params
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import EdgeProfileConfig, EdgeRuntimeBackend

_TRT_BACKENDS = frozenset({"trt_fp16", "trt_fp32", "trt_int8"})
OvInferencePrecision = Literal["f32", "bf16", "f16"]
OvPerformanceHint = Literal["LATENCY", "THROUGHPUT"]
_VALID_OV_PRECISIONS: tuple[str, ...] = ("f32", "bf16", "f16")


def _convert_sdk_error(
    exc: _SdkAppError, *, default_code: ErrorCode = ErrorCode.CV_MODEL_002
) -> AppError:
    """Map an SDK AppError to smart-traffic-vn's ErrorCode-typed AppError."""
    code_map = {
        "CV_MODEL_001": ErrorCode.CV_MODEL_001,
        "CV_MODEL_002": ErrorCode.CV_MODEL_002,
        "CV_MODEL_005": ErrorCode.CV_MODEL_005,
    }
    raw_code = exc.code.value if hasattr(exc.code, "value") else str(exc.code)
    msg = str(getattr(exc, "message", str(exc)))
    return AppError(
        code_map.get(str(raw_code), default_code),
        msg,
        details=dict(exc.details) if isinstance(exc.details, dict) else None,
    )


def _get_ov_core() -> Any:
    """Return a process-wide cached OpenVINO Core with safe disk compile cache."""
    import openvino as ov

    return _sdk_get_ov_core(ov, Path("models/openvino/.ov_cache").resolve())


@runtime_checkable
class TensorRunner(Protocol):
    """Minimal synchronous batched tensor inference contract across ORT, OpenVINO, and TRT."""

    @property
    def backend_name(self) -> str: ...

    @property
    def input_name(self) -> str: ...

    @property
    def output_name(self) -> str: ...

    @property
    def input_shape(self) -> tuple[int | None, ...]: ...

    @property
    def output_shape(self) -> tuple[int | None, ...]: ...

    @property
    def param_count(self) -> int | None: ...

    def infer(self, batch: np.ndarray) -> np.ndarray: ...


def _read_meta_param_count(model_path: Path) -> int | None:
    try:
        val = read_sidecar_meta(model_path).get("param_count")
    except (OSError, ValueError):
        return None
    return int(val) if isinstance(val, int) and val >= 0 else None


def load_edge_profile(yaml_path: str | Path) -> EdgeProfileConfig:
    """Load and validate an EdgeProfileConfig YAML file."""
    path = Path(yaml_path)
    if not path.is_file():
        raise AppError(
            ErrorCode.CV_MODEL_001,
            f"Edge profile config not found: {path}",
            details={"yaml_path": str(path)},
        )
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected mapping root in {path}")
        return EdgeProfileConfig.model_validate(raw)
    except (OSError, yaml.YAMLError, ValidationError, ValueError) as exc:
        raise AppError(
            ErrorCode.CV_MODEL_001,
            f"Invalid Edge profile config {path}: {exc}",
            details={"yaml_path": str(path)},
        ) from exc


class OnnxTensorRunner:
    """TensorRunner backed by ONNX Runtime (CPU or CUDA ExecutionProvider)."""

    def __init__(
        self,
        onnx_path: Path | str,
        *,
        providers: Sequence[str] | None = None,
        hard_cap: int = 3_000_000,
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = None,
    ) -> None:
        from traffic_vn.detectors.onnx_adapter import create_onnx_session

        path = Path(onnx_path)
        if not path.is_file():
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"ONNX model not found: {path}",
                details={"model_path": str(path)},
            )
        self._param_count = count_onnx_params(path)
        check_nano_budget(self._param_count, path, hard_cap=hard_cap)

        self._session = create_onnx_session(
            path,
            providers=providers,
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads,
        )
        self._active_provider = self._session.get_providers()[0]
        inp = self._session.get_inputs()[0]
        out = self._session.get_outputs()[0]
        self._input_name = str(inp.name)
        self._output_name = str(out.name)
        self._input_shape = normalize_tensor_shape(inp.shape)
        self._output_shape = normalize_tensor_shape(out.shape)

    @property
    def backend_name(self) -> str:
        return f"onnxruntime:{self._active_provider}"

    @property
    def input_name(self) -> str:
        return self._input_name

    @property
    def output_name(self) -> str:
        return self._output_name

    @property
    def input_shape(self) -> tuple[int | None, ...]:
        return self._input_shape

    @property
    def output_shape(self) -> tuple[int | None, ...]:
        return self._output_shape

    @property
    def param_count(self) -> int | None:
        return self._param_count

    def infer(self, batch: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(batch, dtype=np.float32)
        try:
            raw = self._session.run([self._output_name], {self._input_name: arr})[0]
            return np.asarray(raw, dtype=np.float32)
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MODEL_002,
                f"ONNX Runtime inference failed: {exc}",
                details={"backend": self.backend_name},
            ) from exc


class OpenVinoTensorRunner:
    """TensorRunner delegating to `cv_edge_sdk.inference.openvino.OpenVinoTensorRunner`."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        device_name: str = "CPU",
        hard_cap: int = 3_000_000,
        inference_precision: OvInferencePrecision | None = None,
        performance_hint: OvPerformanceHint | None = "THROUGHPUT",
        num_streams: int | str | None = None,
        num_threads: int | None = None,
        enable_hyper_threading: bool | None = None,
        lazy_base_compile: bool = True,
    ) -> None:
        """Compile or configure OpenVINO model on `device_name` via cv-edge-sdk."""
        if inference_precision is not None and inference_precision not in _VALID_OV_PRECISIONS:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Unsupported OpenVINO inference_precision: {inference_precision!r} "
                f"(expected one of {', '.join(_VALID_OV_PRECISIONS)})",
                details={"inference_precision": inference_precision},
            )
        path = Path(model_path)
        self._model_path = path
        self._device_name = device_name
        cache_dir = Path("models/openvino/.ov_cache").resolve()
        try:
            self._sdk = _SdkOpenVinoTensorRunner(
                path,
                device=device_name,
                param_cap=hard_cap,
                max_onnx_mb=12.5,
                cache_dir=cache_dir,
                inference_precision=inference_precision,
                performance_hint=performance_hint,
                num_streams=num_streams,
                num_threads=num_threads,
                enable_hyper_threading=enable_hyper_threading,
                lazy_base_compile=lazy_base_compile,
            )
        except _SdkAppError as exc:
            raise _convert_sdk_error(exc, default_code=ErrorCode.CV_MODEL_001) from exc
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Failed to configure OpenVINO model {path} on {device_name}: {exc}",
                details={"model_path": str(path), "device": device_name},
            ) from exc
        sdk_model = getattr(self._sdk, "_model", None)
        if sdk_model is not None:
            in_ps = sdk_model.inputs[0].partial_shape
            out_ps = sdk_model.outputs[0].partial_shape
            self._cached_input_shape: tuple[int | None, ...] = self._ov_partial_to_tuple(in_ps)
            self._cached_output_shape: tuple[int | None, ...] = self._ov_partial_to_tuple(out_ps)
        else:
            self._cached_input_shape = tuple(self._sdk.input_shape)
            self._cached_output_shape = tuple(self._sdk.output_shape)

    @staticmethod
    def _ov_partial_to_tuple(pshape: Any) -> tuple[int | None, ...]:
        dims: list[int | None] = []
        for dim in pshape:
            if getattr(dim, "is_static", False):
                val = int(dim.get_length())
                dims.append(val if val > 0 else None)
            elif isinstance(dim, int) and not isinstance(dim, bool):
                dims.append(dim if dim > 0 else None)
            else:
                dims.append(None)
        return tuple(dims)

    def _call_sdk(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except _SdkAppError as exc:
            raise _convert_sdk_error(exc) from exc
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MODEL_002,
                f"OpenVINO operation failed: {exc}",
                details={"backend": self.backend_name},
            ) from exc

    @property
    def backend_name(self) -> str:
        return f"openvino:{self._device_name}"

    @property
    def inference_precision(self) -> str:
        """Effective inference precision of the compiled model (e.g. "f32", "bf16")."""
        try:
            return self._sdk.inference_precision
        except _SdkAppError as exc:
            raise _convert_sdk_error(exc, default_code=ErrorCode.CV_MODEL_001) from exc
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MODEL_002,
                f"OpenVINO inference_precision query failed: {exc}",
                details={"backend": self.backend_name},
            ) from exc

    @property
    def input_name(self) -> str:
        return self._sdk.input_name

    @property
    def output_name(self) -> str:
        return self._sdk.output_name

    @property
    def input_shape(self) -> tuple[int | None, ...]:
        return self._cached_input_shape

    @property
    def output_shape(self) -> tuple[int | None, ...]:
        return self._cached_output_shape

    @property
    def param_count(self) -> int | None:
        return self._sdk.param_count

    def infer(self, batch: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(batch, dtype=np.float32)
        for idx, exp in enumerate(self.input_shape):
            if exp is not None and (idx >= arr.ndim or arr.shape[idx] != exp):
                raise AppError(
                    ErrorCode.CV_MODEL_002,
                    f"Input shape {arr.shape} mismatches OpenVINO expected {self.input_shape}",
                )
        try:
            return self._sdk.infer(arr, check_finite=False)
        except _SdkAppError as exc:
            raise _convert_sdk_error(exc) from exc
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MODEL_002,
                f"OpenVINO inference failed: {exc}",
                details={"backend": self.backend_name},
            ) from exc

    def infer_bgr_letterbox(
        self,
        frame_bgr: np.ndarray,
        *,
        imgsz: int | tuple[int, int] = 640,
        pad_value: int = 114,
    ) -> tuple[np.ndarray, float, float, float]:
        """Uint8 NHWC PrePostProcessor OpenVINO letterbox inference returning raw logits."""
        target_h, target_w = (
            (int(imgsz), int(imgsz)) if isinstance(imgsz, int) else (int(imgsz[0]), int(imgsz[1]))
        )
        if len(self.input_shape) == 4:
            exp_h, exp_w = self.input_shape[2], self.input_shape[3]
            if (exp_h is not None and target_h != exp_h) or (
                exp_w is not None and target_w != exp_w
            ):
                raise AppError(
                    ErrorCode.CV_MODEL_002,
                    f"Letterbox ({target_h}, {target_w}) mismatches OpenVINO {self.input_shape}",
                )
        try:
            if int(pad_value) == 114:
                raw_list, infos = self._sdk._run_batch_bgr_raw([frame_bgr], (target_h, target_w))
                out = raw_list[0]
                if out.ndim == len(self.output_shape) - 1:
                    out = out[None, ...]
                info = infos[0]
                return (
                    np.asarray(out, dtype=np.float32),
                    float(info.scale),
                    float(info.pad_x),
                    float(info.pad_y),
                )
            from traffic_vn.detectors.onnx_adapter import letterbox_image

            padded, scale, pad_l, pad_t = letterbox_image(
                frame_bgr,
                new_shape=(target_h, target_w),
                color=(int(pad_value), int(pad_value), int(pad_value)),
            )
            blob = cv2.dnn.blobFromImage(
                padded,
                scalefactor=1.0 / 255.0,
                size=(target_w, target_h),
                swapRB=True,
                crop=False,
            )
            return self.infer(blob), float(scale), float(pad_l), float(pad_t)
        except AppError:
            raise
        except _SdkAppError as exc:
            raise _convert_sdk_error(exc) from exc
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MODEL_002,
                f"OpenVINO BGR letterbox inference failed: {exc}",
                details={"backend": self.backend_name},
            ) from exc

    def infer_batch_bgr_letterbox_packed(
        self,
        frames_bgr: Sequence[np.ndarray],
        *,
        imgsz_hw: tuple[int, int] | None = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
        agnostic_nms: bool = False,
        class_indices: Sequence[int] | None = None,
        remap_class_ids: bool = False,
        conf_by_class: Sequence[float] | None = None,
        rules: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Delegate batched BGR PPP inference + Rust YOLO NMS to cv-edge-sdk."""
        res: tuple[np.ndarray, np.ndarray, list[int]] = self._call_sdk(
            self._sdk.infer_batch_bgr_letterbox_packed,
            frames_bgr,
            imgsz_hw=imgsz_hw,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
            agnostic_nms=agnostic_nms,
            class_indices=class_indices,
            remap_class_ids=remap_class_ids,
            conf_by_class=conf_by_class,
            rules=rules,
        )
        return res

    def infer_batch_nv12_packed(
        self,
        nv12_frames: Sequence[np.ndarray],
        *,
        imgsz_hw: tuple[int, int] | None = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
        agnostic_nms: bool = False,
        class_indices: Sequence[int] | None = None,
        remap_class_ids: bool = False,
        conf_by_class: Sequence[float] | None = None,
        rules: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Delegate batched NV12 PPP inference + Rust YOLO NMS to cv-edge-sdk."""
        res: tuple[np.ndarray, np.ndarray, list[int]] = self._call_sdk(
            self._sdk.infer_batch_nv12_packed,
            nv12_frames,
            imgsz_hw=imgsz_hw,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
            agnostic_nms=agnostic_nms,
            class_indices=class_indices,
            remap_class_ids=remap_class_ids,
            conf_by_class=conf_by_class,
            rules=rules,
        )
        return res

    def infer_batch_u8_nhwc(
        self,
        crops_bgr: Sequence[np.ndarray],
        *,
        imgsz_hw: tuple[int, int] | None = None,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> np.ndarray:
        """Delegate batched u8 NHWC normalized inference to cv-edge-sdk."""
        out: np.ndarray = self._call_sdk(
            self._sdk.infer_batch_u8_nhwc,
            crops_bgr,
            imgsz_hw=imgsz_hw,
            mean=mean,
            std=std,
        )
        return out


def create_tensor_runner(
    model_path: Path | str,
    backend: EdgeRuntimeBackend,
    *,
    hard_cap: int = 3_000_000,
    inference_precision: OvInferencePrecision | None = None,
    ov_performance_hint: OvPerformanceHint | None = "THROUGHPUT",
    ov_num_streams: int | str | None = None,
    ov_num_threads: int | None = None,
    ov_enable_hyper_threading: bool | None = None,
    ov_lazy_base_compile: bool = True,
    ort_intra_op_num_threads: int | None = None,
    ort_inter_op_num_threads: int | None = None,
) -> TensorRunner:
    """Instantiate a TensorRunner for the requested edge backend (lazy-loading TRT/torch)."""
    if backend == "onnx_cuda":
        return OnnxTensorRunner(
            model_path,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            hard_cap=hard_cap,
            intra_op_num_threads=ort_intra_op_num_threads,
            inter_op_num_threads=ort_inter_op_num_threads,
        )
    if backend == "onnx_cpu":
        return OnnxTensorRunner(
            model_path,
            providers=["CPUExecutionProvider"],
            hard_cap=hard_cap,
            intra_op_num_threads=ort_intra_op_num_threads,
            inter_op_num_threads=ort_inter_op_num_threads,
        )
    if backend == "openvino_cpu":
        return OpenVinoTensorRunner(
            model_path,
            device_name="CPU",
            hard_cap=hard_cap,
            inference_precision=inference_precision,
            performance_hint=ov_performance_hint,
            num_streams=ov_num_streams,
            num_threads=ov_num_threads,
            enable_hyper_threading=ov_enable_hyper_threading,
            lazy_base_compile=ov_lazy_base_compile,
        )
    if backend in _TRT_BACKENDS:
        from traffic_vn.runtime.trt_backend import TrtTensorRunner

        return TrtTensorRunner(model_path, hard_cap=hard_cap)
    raise AppError(
        ErrorCode.CV_MODEL_001,
        f"Unsupported runtime backend: {backend!r}",
        details={"backend": backend},
    )
