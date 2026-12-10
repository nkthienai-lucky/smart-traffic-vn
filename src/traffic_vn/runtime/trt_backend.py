"""TensorRT 10.x CUDA TensorRunner isolated from pure-CPU modules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorrt as trt
import torch

from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.runtime.backends import normalize_tensor_shape


def _trt_dtype_to_torch(dtype: trt.DataType) -> torch.dtype:
    mapping = {
        trt.DataType.FLOAT: torch.float32,
        trt.DataType.HALF: torch.float16,
        trt.DataType.INT32: torch.int32,
        trt.DataType.INT8: torch.int8,
        trt.DataType.BOOL: torch.bool,
    }
    return mapping.get(dtype, torch.float32)


class TrtTensorRunner:
    """TensorRT 10.x asynchronous GPU engine runner backed by PyTorch CUDA memory."""

    def __init__(
        self,
        engine_path: Path | str,
        *,
        hard_cap: int = 3_000_000,
        device: str = "cuda:0",
    ) -> None:
        self._engine_path = Path(engine_path)
        if not self._engine_path.is_file():
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"TensorRT engine not found: {self._engine_path}",
                details={"engine_path": str(self._engine_path)},
            )
        if not torch.cuda.is_available():
            raise AppError(
                ErrorCode.CV_MODEL_002,
                "CUDA device unavailable for TrtTensorRunner",
                details={"engine_path": str(self._engine_path)},
            )

        self._device = torch.device(device)
        meta_path = self._engine_path.with_name(f"{self._engine_path.name}.meta.json")
        self._param_count: int | None = None
        self._precision = "fp16"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                pc = meta.get("param_count")
                if isinstance(pc, int) and pc >= 0:
                    self._param_count = pc
                if isinstance(meta.get("precision"), str):
                    self._precision = str(meta["precision"])
            except (OSError, ValueError):
                pass
        if self._param_count is not None and self._param_count > hard_cap:
            raise AppError(
                ErrorCode.CV_MODEL_005,
                f"TRT engine {self._engine_path} params {self._param_count} exceed {hard_cap}",
            )

        try:
            logger = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(logger)
            engine_bytes = self._engine_path.read_bytes()
            engine = runtime.deserialize_cuda_engine(engine_bytes)
            if engine is None:
                raise RuntimeError("deserialize_cuda_engine returned None")
            context = engine.create_execution_context()
            if context is None:
                raise RuntimeError("create_execution_context returned None")
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Failed to deserialize TensorRT engine {self._engine_path}: {exc}",
                details={"engine_path": str(self._engine_path)},
            ) from exc

        self._runtime = runtime
        self._engine = engine
        self._context = context
        stream_cls: Any = torch.cuda.Stream
        self._stream: Any = stream_cls(device=self._device)

        in_names: list[str] = []
        out_names: list[str] = []
        for idx in range(engine.num_io_tensors):
            name = engine.get_tensor_name(idx)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                in_names.append(name)
            else:
                out_names.append(name)
        if not in_names or not out_names:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"TensorRT engine missing I/O tensors: in={in_names}, out={out_names}",
            )
        self._input_name = in_names[0]
        self._output_name = out_names[0]
        self._input_shape = normalize_tensor_shape(engine.get_tensor_shape(self._input_name))
        self._output_shape = normalize_tensor_shape(engine.get_tensor_shape(self._output_name))
        self._input_dtype = _trt_dtype_to_torch(engine.get_tensor_dtype(self._input_name))
        self._output_dtype = _trt_dtype_to_torch(engine.get_tensor_dtype(self._output_name))
        self._buffers: dict[str, torch.Tensor] = {}

    @property
    def backend_name(self) -> str:
        return f"tensorrt:{self._precision}"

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
                    f"Input shape {arr.shape} mismatches TRT engine shape {self._input_shape}",
                )

        try:
            with torch.cuda.stream(self._stream):
                if any(d is None for d in self._input_shape):
                    self._context.set_input_shape(self._input_name, tuple(arr.shape))
                in_shape = tuple(arr.shape)
                out_shape = tuple(int(d) for d in self._context.get_tensor_shape(self._output_name))

                in_buf = self._buffers.get(self._input_name)
                if (
                    in_buf is None
                    or tuple(in_buf.shape) != in_shape
                    or in_buf.dtype != self._input_dtype
                ):
                    in_buf = torch.empty(in_shape, dtype=self._input_dtype, device=self._device)
                    self._buffers[self._input_name] = in_buf

                out_buf = self._buffers.get(self._output_name)
                if (
                    out_buf is None
                    or tuple(out_buf.shape) != out_shape
                    or out_buf.dtype != self._output_dtype
                ):
                    out_buf = torch.empty(out_shape, dtype=self._output_dtype, device=self._device)
                    self._buffers[self._output_name] = out_buf

                cpu_tensor: Any = torch.from_numpy(arr)
                if cpu_tensor.dtype != self._input_dtype:
                    cpu_tensor = cpu_tensor.to(dtype=self._input_dtype)
                in_buf.copy_(cpu_tensor, non_blocking=False)

                self._context.set_tensor_address(self._input_name, int(in_buf.data_ptr()))
                self._context.set_tensor_address(self._output_name, int(out_buf.data_ptr()))
                ok = self._context.execute_async_v3(int(self._stream.cuda_stream))
                if not ok:
                    raise RuntimeError("TensorRT execute_async_v3 returned False")
                self._stream.synchronize()
                return np.asarray(
                    out_buf.detach().to(dtype=torch.float32).cpu().numpy(),
                    dtype=np.float32,
                )
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MODEL_002,
                f"TensorRT inference error: {exc}",
                details={"engine_path": str(self._engine_path)},
            ) from exc
