"""Unified license-clean TensorRunner abstractions for ONNX Runtime and OpenVINO CPU."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import cv2
import numpy as np
import yaml
from pydantic import ValidationError

from traffic_vn.detectors.budget import check_nano_budget, count_onnx_params
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import EdgeProfileConfig, EdgeRuntimeBackend

_TRT_BACKENDS = frozenset({"trt_fp16", "trt_int8"})
_OV_CORE: Any | None = None
_OV_CORE_LOCK = threading.Lock()


def _get_ov_core() -> Any:
    """Return a process-wide cached OpenVINO Core with safe disk compile cache."""
    global _OV_CORE
    with _OV_CORE_LOCK:
        if _OV_CORE is not None:
            return _OV_CORE
        import openvino as ov

        core = ov.Core()
        try:
            cache_dir = Path("models/openvino/.ov_cache").resolve()
            os.makedirs(cache_dir, exist_ok=True)
            core.set_property({"CACHE_DIR": str(cache_dir)})
        except Exception:
            pass
        _OV_CORE = core
        return _OV_CORE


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


def normalize_tensor_shape(dims: Sequence[Any]) -> tuple[int | None, ...]:
    """Normalize backend dimension metadata, mapping dynamic/negative/string dims to None."""
    out: list[int | None] = []
    for dim in dims:
        if isinstance(dim, int) and dim > 0:
            out.append(int(dim))
        else:
            out.append(None)
    return tuple(out)


def _read_meta_param_count(model_path: Path) -> int | None:
    meta_path = model_path.with_name(f"{model_path.name}.meta.json")
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        val = data.get("param_count")
        return int(val) if isinstance(val, int) and val >= 0 else None
    except (OSError, ValueError, TypeError):
        return None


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

        self._session = create_onnx_session(path, providers=providers)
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
    """TensorRunner backed by OpenVINO Runtime (supports .xml IR or .onnx on CPU/NPU)."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        device_name: str = "CPU",
        hard_cap: int = 3_000_000,
        inference_precision: Literal["f32", "bf16", "f16"] | None = None,
    ) -> None:
        """Compile `model_path` on `device_name`.

        `inference_precision` maps to OpenVINO's `INFERENCE_PRECISION_HINT`. When None, the
        plugin default applies: bf16 on x86 CPUs with AVX512-BF16/AMX, f16 on ARM, f32
        elsewhere. Pass "f32" where parity with an fp32 reference is required.
        """
        path = Path(model_path)
        self._precision_cfg: dict[str, str] = (
            {"INFERENCE_PRECISION_HINT": inference_precision}
            if inference_precision is not None
            else {}
        )
        if not path.is_file():
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"OpenVINO model not found: {path}",
                details={"model_path": str(path)},
            )
        if path.suffix.lower() == ".onnx":
            self._param_count: int | None = count_onnx_params(path)
            check_nano_budget(self._param_count, path, hard_cap=hard_cap)
        else:
            self._param_count = _read_meta_param_count(path)
            if self._param_count is not None and self._param_count > hard_cap:
                raise AppError(
                    ErrorCode.CV_MODEL_005,
                    f"OpenVINO model {path} params {self._param_count} exceed {hard_cap}",
                )

        try:
            core = _get_ov_core()
            model = core.read_model(str(path))
            try:
                compiled = core.compile_model(
                    model, device_name, {"PERFORMANCE_HINT": "LATENCY", **self._precision_cfg}
                )
            except Exception:
                compiled = core.compile_model(model, device_name, self._precision_cfg)
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Failed to compile OpenVINO model {path} on {device_name}: {exc}",
                details={"model_path": str(path), "device": device_name},
            ) from exc

        self._model_path = path
        self._device_name = device_name
        self._compiled = compiled
        self._request = compiled.create_infer_request()
        self._bgr_request: Any | None = None
        self._bgr_canvas: np.ndarray | None = None
        self._bgr_key: tuple[int, ...] | None = None

        in_port = compiled.input(0)
        out_port = compiled.output(0)
        self._input_name = str(in_port.get_any_name())
        self._output_name = str(out_port.get_any_name())
        self._input_shape = self._ov_partial_to_tuple(in_port.get_partial_shape())
        self._output_shape = self._ov_partial_to_tuple(out_port.get_partial_shape())

    @staticmethod
    def _ov_partial_to_tuple(pshape: Any) -> tuple[int | None, ...]:
        dims: list[int | None] = []
        for dim in pshape:
            if dim.is_static:
                val = int(dim.get_length())
                dims.append(val if val > 0 else None)
            else:
                dims.append(None)
        return tuple(dims)

    @property
    def backend_name(self) -> str:
        return f"openvino:{self._device_name}"

    @property
    def inference_precision(self) -> str:
        """Effective inference precision of the compiled model (e.g. "f32", "bf16")."""
        return str(self._compiled.get_property("INFERENCE_PRECISION_HINT").get_type_name())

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
        for idx, exp in enumerate(self._input_shape):
            if exp is not None and (idx >= arr.ndim or arr.shape[idx] != exp):
                raise AppError(
                    ErrorCode.CV_MODEL_002,
                    f"Input shape {arr.shape} mismatches OpenVINO expected {self._input_shape}",
                )
        try:
            self._request.infer({self._input_name: arr})
            out = self._request.get_output_tensor(0).data
            return np.asarray(out, dtype=np.float32).copy()
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MODEL_002,
                f"OpenVINO inference failed: {exc}",
                details={"backend": self.backend_name},
            ) from exc

    def _ensure_bgr_request(self) -> Any:
        if self._bgr_request is not None:
            return self._bgr_request
        import openvino as ov

        core = _get_ov_core()
        model = core.read_model(str(self._model_path))
        ppp = ov.preprocess.PrePostProcessor(model)
        ppp.input(0).tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC"))
        ppp.input(0).preprocess().reverse_channels().convert_element_type(ov.Type.f32).scale(255.0)
        ppp.input(0).model().set_layout(ov.Layout("NCHW"))
        built = ppp.build()
        try:
            compiled = core.compile_model(
                built, self._device_name, {"PERFORMANCE_HINT": "LATENCY", **self._precision_cfg}
            )
        except Exception:
            compiled = core.compile_model(built, self._device_name, self._precision_cfg)
        self._bgr_request = compiled.create_infer_request()
        return self._bgr_request

    def infer_bgr_letterbox(
        self,
        frame_bgr: np.ndarray,
        *,
        imgsz: int | tuple[int, int] = 640,
        pad_value: int = 114,
    ) -> tuple[np.ndarray, float, float, float]:
        """Zero-copy uint8 NHWC PrePostProcessor OpenVINO letterbox inference."""
        target_h, target_w = (
            (int(imgsz), int(imgsz)) if isinstance(imgsz, int) else (int(imgsz[0]), int(imgsz[1]))
        )
        if len(self._input_shape) == 4:
            exp_h, exp_w = self._input_shape[2], self._input_shape[3]
            if (exp_h is not None and target_h != exp_h) or (
                exp_w is not None and target_w != exp_w
            ):
                raise AppError(
                    ErrorCode.CV_MODEL_002,
                    f"Letterbox ({target_h}, {target_w}) mismatches OpenVINO {self._input_shape}",
                )

        orig_h, orig_w = frame_bgr.shape[:2]
        scale = min(target_h / orig_h, target_w / orig_w)
        new_unpad_w = round(orig_w * scale)
        new_unpad_h = round(orig_h * scale)
        left = round(((target_w - new_unpad_w) / 2.0) - 0.1)
        top = round(((target_h - new_unpad_h) / 2.0) - 0.1)

        roi = (
            cv2.resize(frame_bgr, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
            if (orig_w, orig_h) != (new_unpad_w, new_unpad_h)
            else frame_bgr
        )

        key = (target_h, target_w, new_unpad_w, new_unpad_h, left, top, int(pad_value))
        if (
            self._bgr_canvas is None
            or self._bgr_canvas.shape != (1, target_h, target_w, 3)
            or self._bgr_key != key
        ):
            self._bgr_canvas = np.full((1, target_h, target_w, 3), int(pad_value), dtype=np.uint8)
            self._bgr_key = key

        self._bgr_canvas[0, top : top + new_unpad_h, left : left + new_unpad_w, :] = roi

        try:
            import openvino as ov

            req = self._ensure_bgr_request()
            ov_tensor = ov.Tensor(self._bgr_canvas, shared_memory=True)
            req.set_input_tensor(ov_tensor)
            req.infer()
            out = req.get_output_tensor(0).data
            return (
                np.asarray(out, dtype=np.float32).copy(),
                scale,
                float(left),
                float(top),
            )
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MODEL_002,
                f"OpenVINO BGR letterbox inference failed: {exc}",
                details={"backend": self.backend_name},
            ) from exc


def create_tensor_runner(
    model_path: Path | str,
    backend: EdgeRuntimeBackend,
    *,
    hard_cap: int = 3_000_000,
) -> TensorRunner:
    """Instantiate a TensorRunner for the requested edge backend (lazy-loading TRT/torch)."""
    if backend == "onnx_cuda":
        return OnnxTensorRunner(
            model_path,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            hard_cap=hard_cap,
        )
    if backend == "onnx_cpu":
        return OnnxTensorRunner(
            model_path,
            providers=["CPUExecutionProvider"],
            hard_cap=hard_cap,
        )
    if backend == "openvino_cpu":
        return OpenVinoTensorRunner(model_path, device_name="CPU", hard_cap=hard_cap)
    if backend in _TRT_BACKENDS:
        from traffic_vn.runtime.trt_backend import TrtTensorRunner

        return TrtTensorRunner(model_path, hard_cap=hard_cap)
    raise AppError(
        ErrorCode.CV_MODEL_001,
        f"Unsupported runtime backend: {backend!r}",
        details={"backend": backend},
    )
