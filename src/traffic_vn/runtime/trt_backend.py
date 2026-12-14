"""TensorRT 10.x CUDA TensorRunner isolated from pure-CPU modules."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, NoReturn

import cv2
import numpy as np
import tensorrt as trt
import torch
from cv_edge_sdk.inference.runner import normalize_tensor_shape, read_sidecar_meta
from cv_edge_sdk.inference.trt import _is_cuda_oom, get_trt_logger
from torchvision.ops import batched_nms

from traffic_vn.errors import AppError, ErrorCode

_CANONICAL_COCO_INDICES: tuple[int, ...] = (3, 2, 5, 7, 1, 0)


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
        try:
            meta = read_sidecar_meta(self._engine_path)
        except (OSError, ValueError):
            meta = {}
        pc = meta.get("param_count")
        self._param_count: int | None = int(pc) if isinstance(pc, int) and pc >= 0 else None
        self._precision = (
            str(meta["precision"]) if isinstance(meta.get("precision"), str) else "fp16"
        )
        if self._param_count is not None and self._param_count > hard_cap:
            raise AppError(
                ErrorCode.CV_MODEL_005,
                f"TRT engine {self._engine_path} params {self._param_count} exceed {hard_cap}",
            )

        try:
            logger = get_trt_logger()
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

        self._runtime: Any = runtime
        self._engine: Any = engine
        self._context: Any = context
        self._lock = threading.Lock()
        self._closed = False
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
        self._host_in: torch.Tensor | None = None
        self._host_u8: torch.Tensor | None = None
        self._gpu_u8: torch.Tensor | None = None
        self._host_batch_u8: torch.Tensor | None = None
        self._gpu_batch_u8: torch.Tensor | None = None
        self._host_out: torch.Tensor | None = None
        self._letterbox_canvas: torch.Tensor | None = None
        self._letterbox_key: tuple[int, ...] | None = None
        self._coco_idx_tensor: torch.Tensor | None = None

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

    def _ensure_open(self) -> None:
        if self._closed or self._context is None:
            raise AppError(
                ErrorCode.CV_MODEL_002,
                "TrtTensorRunner is closed",
                details={"engine_path": str(self._engine_path)},
            )

    def _set_dynamic_input_shape(self, in_shape: tuple[int, ...]) -> None:
        if any(d is None for d in self._input_shape):
            ok = self._context.set_input_shape(self._input_name, in_shape)
            if not ok:
                raise AppError(
                    ErrorCode.CV_MODEL_002,
                    f"TensorRT set_input_shape returned False for {self._input_name}={in_shape}",
                    details={
                        "engine_path": str(self._engine_path),
                        "input_name": self._input_name,
                        "input_shape": list(in_shape),
                    },
                )

    def _release_gpu_buffers(self) -> None:
        self._buffers.clear()
        self._gpu_u8 = None
        self._gpu_batch_u8 = None
        self._letterbox_canvas = None
        self._letterbox_key = None
        self._coco_idx_tensor = None

    def _raise_inference_error(self, exc: Exception, label: str) -> NoReturn:
        is_oom = _is_cuda_oom(exc, torch)
        if is_oom:
            self._release_gpu_buffers()
            if hasattr(torch.cuda, "empty_cache"):
                torch.cuda.empty_cache()
        raise AppError(
            ErrorCode.CV_MODEL_002,
            f"{label}: {exc}",
            details={
                "engine_path": str(self._engine_path),
                "cuda_oom": is_oom,
            },
        ) from exc

    def close(self) -> None:
        """Release TensorRT context, engine, runtime, and cached buffers idempotently."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._release_gpu_buffers()
            self._host_in = None
            self._host_u8 = None
            self._host_batch_u8 = None
            self._host_out = None
            self._context = None
            self._engine = None
            self._runtime = None
            if hasattr(torch.cuda, "empty_cache"):
                torch.cuda.empty_cache()

    def infer(self, batch: np.ndarray) -> np.ndarray:
        arr = (
            batch
            if isinstance(batch, np.ndarray)
            and batch.dtype == np.float32
            and batch.flags.c_contiguous
            else np.ascontiguousarray(batch, dtype=np.float32)
        )
        for idx, exp in enumerate(self._input_shape):
            if exp is not None and (idx >= arr.ndim or arr.shape[idx] != exp):
                raise AppError(
                    ErrorCode.CV_MODEL_002,
                    f"Input shape {arr.shape} mismatches TRT engine shape {self._input_shape}",
                )

        with self._lock:
            self._ensure_open()
            try:
                with torch.cuda.stream(self._stream):
                    in_shape = tuple(arr.shape)
                    self._set_dynamic_input_shape(in_shape)
                    out_shape = tuple(
                        int(d) for d in self._context.get_tensor_shape(self._output_name)
                    )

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
                        out_buf = torch.empty(
                            out_shape, dtype=self._output_dtype, device=self._device
                        )
                        self._buffers[self._output_name] = out_buf

                    if (
                        self._host_in is None
                        or tuple(self._host_in.shape) != in_shape
                        or self._host_in.dtype != self._input_dtype
                    ):
                        self._host_in = torch.empty(
                            in_shape, dtype=self._input_dtype, pin_memory=True
                        )
                    self._host_in.copy_(torch.from_numpy(arr))
                    in_buf.copy_(self._host_in, non_blocking=True)

                    self._context.set_tensor_address(self._input_name, int(in_buf.data_ptr()))
                    self._context.set_tensor_address(self._output_name, int(out_buf.data_ptr()))
                    ok = self._context.execute_async_v3(int(self._stream.cuda_stream))
                    if not ok:
                        raise RuntimeError("TensorRT execute_async_v3 returned False")
                    self._stream.synchronize()
                    out_cpu = (
                        out_buf.detach()
                        if self._output_dtype == torch.float32
                        else out_buf.detach().to(dtype=torch.float32)
                    )
                    return np.asarray(out_cpu.cpu().numpy(), dtype=np.float32)
            except AppError:
                raise
            except Exception as exc:
                self._raise_inference_error(exc, "TensorRT inference error")

    def infer_bgr_letterbox(
        self,
        frame_bgr: np.ndarray,
        *,
        imgsz: int | tuple[int, int] = 640,
        pad_value: int = 114,
    ) -> tuple[np.ndarray, float, float, float]:
        """Resize uint8 BGR frame on CPU and run letterbox+normalize+TRT FP16 directly on GPU."""
        target_h, target_w = (imgsz, imgsz) if isinstance(imgsz, int) else imgsz
        orig_h, orig_w = frame_bgr.shape[:2]
        scale = min(target_h / orig_h, target_w / orig_w)
        new_unpad_w = round(orig_w * scale)
        new_unpad_h = round(orig_h * scale)
        dw = (target_w - new_unpad_w) / 2.0
        dh = (target_h - new_unpad_h) / 2.0
        left = round(dw - 0.1)
        top = round(dh - 0.1)

        resized = (
            cv2.resize(frame_bgr, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
            if (orig_w, orig_h) != (new_unpad_w, new_unpad_h)
            else frame_bgr
        )
        resized = np.ascontiguousarray(resized, dtype=np.uint8)
        in_shape = (1, 3, target_h, target_w)
        for idx, exp in enumerate(self._input_shape):
            if exp is not None and in_shape[idx] != exp:
                raise AppError(
                    ErrorCode.CV_MODEL_002,
                    f"Input shape {in_shape} mismatches TRT engine shape {self._input_shape}",
                )

        with self._lock:
            self._ensure_open()
            try:
                with torch.cuda.stream(self._stream):
                    self._set_dynamic_input_shape(in_shape)
                    out_shape = tuple(
                        int(d) for d in self._context.get_tensor_shape(self._output_name)
                    )

                    key = (target_h, target_w, new_unpad_w, new_unpad_h, left, top)
                    if (
                        self._letterbox_canvas is None
                        or tuple(self._letterbox_canvas.shape) != in_shape
                        or self._letterbox_key != key
                    ):
                        self._letterbox_canvas = torch.full(
                            in_shape,
                            float(pad_value) / 255.0,
                            dtype=self._input_dtype,
                            device=self._device,
                        )
                        self._letterbox_key = key

                    u8_shape = (new_unpad_h, new_unpad_w, 3)
                    if self._host_u8 is None or tuple(self._host_u8.shape) != u8_shape:
                        self._host_u8 = torch.empty(u8_shape, dtype=torch.uint8, pin_memory=True)
                        self._gpu_u8 = torch.empty(u8_shape, dtype=torch.uint8, device=self._device)
                    assert self._gpu_u8 is not None
                    self._host_u8.copy_(torch.from_numpy(resized))
                    self._gpu_u8.copy_(self._host_u8, non_blocking=True)

                    roi = self._gpu_u8.flip(-1).permute(2, 0, 1).to(dtype=self._input_dtype)
                    roi.mul_(1.0 / 255.0)
                    self._letterbox_canvas[
                        0, :, top : top + new_unpad_h, left : left + new_unpad_w
                    ] = roi

                    out_buf = self._buffers.get(self._output_name)
                    if (
                        out_buf is None
                        or tuple(out_buf.shape) != out_shape
                        or out_buf.dtype != self._output_dtype
                    ):
                        out_buf = torch.empty(
                            out_shape, dtype=self._output_dtype, device=self._device
                        )
                        self._buffers[self._output_name] = out_buf

                    self._context.set_tensor_address(
                        self._input_name, int(self._letterbox_canvas.data_ptr())
                    )
                    self._context.set_tensor_address(self._output_name, int(out_buf.data_ptr()))
                    ok = self._context.execute_async_v3(int(self._stream.cuda_stream))
                    if not ok:
                        raise RuntimeError("TensorRT execute_async_v3 returned False")

                    if self._host_out is None or tuple(self._host_out.shape) != out_shape:
                        self._host_out = torch.empty(
                            out_shape, dtype=torch.float32, pin_memory=True
                        )
                    out_src = (
                        out_buf
                        if self._output_dtype == torch.float32
                        else out_buf.to(dtype=torch.float32)
                    )
                    self._host_out.copy_(out_src, non_blocking=True)
                    self._stream.synchronize()
                    return (
                        np.array(self._host_out.numpy(), dtype=np.float32, copy=True),
                        scale,
                        float(left),
                        float(top),
                    )
            except AppError:
                raise
            except Exception as exc:
                self._raise_inference_error(exc, "TensorRT inference error")

    def _decode_gpu_batch_single_sync(
        self,
        raw_batch: torch.Tensor,
        *,
        metas: Sequence[tuple[float, int, int, int, int]],
        conf_floor: float,
        iou_thres: float,
        max_det: int,
        class_mode: Literal["auto", "coco", "canonical"],
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Vectorized cross-batch GPU decode + 1 batched_nms + single D2H sync."""
        n_batch = int(raw_batch.shape[0])
        num_channels = int(raw_batch.shape[1])
        if class_mode == "auto":
            resolved: Literal["coco", "canonical"] = "canonical" if num_channels == 10 else "coco"
        else:
            resolved = class_mode
        if resolved == "canonical" and num_channels != 10:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"class_mode='canonical' requires 10 channels (4+6), got {num_channels}",
            )
        if resolved == "coco" and num_channels != 84:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"class_mode='coco' requires 84 channels (4+80), got {num_channels}",
            )

        preds = raw_batch.transpose(1, 2).to(dtype=torch.float32)  # (B, N_anc, C)
        if resolved == "canonical":
            cls_scores = preds[:, :, 4:10]
        else:
            if self._coco_idx_tensor is None or self._coco_idx_tensor.device != preds.device:
                self._coco_idx_tensor = torch.tensor(
                    _CANONICAL_COCO_INDICES, device=preds.device, dtype=torch.long
                )
            cls_scores = preds[:, :, 4 + self._coco_idx_tensor]

        confs, cids = torch.max(cls_scores, dim=2)
        keep_mask = confs >= conf_floor
        b_idx, a_idx = torch.nonzero(keep_mask, as_tuple=True)
        if b_idx.numel() == 0:
            self._stream.synchronize()
            return [
                (
                    np.empty((0, 4), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    np.empty((0,), dtype=np.int64),
                )
                for _ in range(n_batch)
            ]

        sel_boxes = preds[b_idx, a_idx, :4]
        sel_confs = confs[b_idx, a_idx]
        sel_cids = cids[b_idx, a_idx]
        cx = sel_boxes[:, 0]
        cy = sel_boxes[:, 1]
        hw = 0.5 * sel_boxes[:, 2]
        hh = 0.5 * sel_boxes[:, 3]
        xyxy_lb = torch.stack([cx - hw, cy - hh, cx + hw, cy + hh], dim=1)
        nms_keys = b_idx * 16 + sel_cids
        keep_nms = batched_nms(xyxy_lb, sel_confs, nms_keys, float(iou_thres))

        kept_b = b_idx[keep_nms].to(dtype=torch.float32).unsqueeze(1)
        kept_xyxy = xyxy_lb[keep_nms]
        kept_cf = sel_confs[keep_nms].unsqueeze(1)
        kept_cd = sel_cids[keep_nms].to(dtype=torch.float32).unsqueeze(1)
        packed_gpu = torch.cat([kept_b, kept_xyxy, kept_cf, kept_cd], dim=1)
        packed_cpu = packed_gpu.cpu().numpy()
        self._stream.synchronize()

        out_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        b_col = packed_cpu[:, 0].astype(np.int64)
        for b_i, (sc, _, _, pl, pt) in enumerate(metas):
            rows = packed_cpu[b_col == b_i]
            if len(rows) > max_det:
                rows = rows[:max_det]
            if len(rows) == 0:
                out_list.append(
                    (
                        np.empty((0, 4), dtype=np.float32),
                        np.empty((0,), dtype=np.float32),
                        np.empty((0,), dtype=np.int64),
                    )
                )
                continue
            unlb = np.empty((len(rows), 4), dtype=np.float32)
            unlb[:, 0] = (rows[:, 1] - float(pl)) / sc
            unlb[:, 1] = (rows[:, 2] - float(pt)) / sc
            unlb[:, 2] = (rows[:, 3] - float(pl)) / sc
            unlb[:, 3] = (rows[:, 4] - float(pt)) / sc
            out_list.append(
                (
                    unlb,
                    rows[:, 5].astype(np.float32, copy=True),
                    rows[:, 6].astype(np.int64),
                )
            )
        return out_list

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
        """GPU-direct batched letterbox, TRT FP16 inference, and GPU batched_nms decode."""
        n_frames = len(frames_bgr)
        if n_frames == 0:
            return []
        target_h, target_w = (imgsz, imgsz) if isinstance(imgsz, int) else imgsz
        in_shape = (n_frames, 3, target_h, target_w)
        if self._input_shape[0] is not None and int(self._input_shape[0]) != n_frames:
            raise AppError(
                ErrorCode.CV_MODEL_002,
                f"Batch {n_frames} mismatches static TRT batch {self._input_shape}",
            )

        resized_list: list[np.ndarray] = []
        metas: list[tuple[float, int, int, int, int]] = []
        for frame in frames_bgr:
            orig_h, orig_w = frame.shape[:2]
            scale = min(target_h / orig_h, target_w / orig_w)
            new_unpad_w = round(orig_w * scale)
            new_unpad_h = round(orig_h * scale)
            left = round(((target_w - new_unpad_w) / 2.0) - 0.1)
            top = round(((target_h - new_unpad_h) / 2.0) - 0.1)
            res = (
                cv2.resize(frame, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
                if (orig_w, orig_h) != (new_unpad_w, new_unpad_h)
                else frame
            )
            resized_list.append(np.ascontiguousarray(res, dtype=np.uint8))
            metas.append((scale, new_unpad_w, new_unpad_h, left, top))

        with self._lock:
            self._ensure_open()
            try:
                with torch.cuda.stream(self._stream):
                    self._set_dynamic_input_shape(in_shape)
                    out_shape = tuple(
                        int(d) for d in self._context.get_tensor_shape(self._output_name)
                    )
                    all_same = all(
                        (m[1], m[2], m[3], m[4])
                        == (metas[0][1], metas[0][2], metas[0][3], metas[0][4])
                        for m in metas
                    )
                    key = (
                        n_frames,
                        target_h,
                        target_w,
                        metas[0][1],
                        metas[0][2],
                        metas[0][3],
                        metas[0][4],
                        int(pad_value),
                    )
                    if (
                        self._letterbox_canvas is None
                        or tuple(self._letterbox_canvas.shape) != in_shape
                        or not all_same
                        or self._letterbox_key != key
                    ):
                        self._letterbox_canvas = torch.full(
                            in_shape,
                            float(pad_value) / 255.0,
                            dtype=self._input_dtype,
                            device=self._device,
                        )
                        self._letterbox_key = key if all_same else None

                    if all_same:
                        _, nw, nh, left, top = metas[0]
                        b_shape = (n_frames, nh, nw, 3)
                        if (
                            self._host_batch_u8 is None
                            or tuple(self._host_batch_u8.shape) != b_shape
                        ):
                            self._host_batch_u8 = torch.empty(
                                b_shape, dtype=torch.uint8, pin_memory=True
                            )
                            self._gpu_batch_u8 = torch.empty(
                                b_shape, dtype=torch.uint8, device=self._device
                            )
                        assert self._gpu_batch_u8 is not None
                        host_np = self._host_batch_u8.numpy()
                        for b_i, res_arr in enumerate(resized_list):
                            host_np[b_i] = res_arr
                        self._gpu_batch_u8.copy_(self._host_batch_u8, non_blocking=True)
                        roi_b = (
                            self._gpu_batch_u8.flip(-1)
                            .permute(0, 3, 1, 2)
                            .to(dtype=self._input_dtype)
                            .mul_(1.0 / 255.0)
                        )
                        self._letterbox_canvas[:, :, top : top + nh, left : left + nw] = roi_b
                    else:
                        for b_i, (res_arr, (_, nw, nh, left, top)) in enumerate(
                            zip(resized_list, metas, strict=True)
                        ):
                            u8_shape = (nh, nw, 3)
                            if self._host_u8 is None or tuple(self._host_u8.shape) != u8_shape:
                                self._host_u8 = torch.empty(
                                    u8_shape, dtype=torch.uint8, pin_memory=True
                                )
                                self._gpu_u8 = torch.empty(
                                    u8_shape, dtype=torch.uint8, device=self._device
                                )
                            assert self._gpu_u8 is not None
                            self._host_u8.copy_(torch.from_numpy(res_arr))
                            self._gpu_u8.copy_(self._host_u8, non_blocking=False)
                            roi = self._gpu_u8.flip(-1).permute(2, 0, 1).to(dtype=self._input_dtype)
                            roi.mul_(1.0 / 255.0)
                            self._letterbox_canvas[b_i, :, top : top + nh, left : left + nw] = roi

                    out_buf = self._buffers.get(self._output_name)
                    if (
                        out_buf is None
                        or tuple(out_buf.shape) != out_shape
                        or out_buf.dtype != self._output_dtype
                    ):
                        out_buf = torch.empty(
                            out_shape, dtype=self._output_dtype, device=self._device
                        )
                        self._buffers[self._output_name] = out_buf

                    self._context.set_tensor_address(
                        self._input_name, int(self._letterbox_canvas.data_ptr())
                    )
                    self._context.set_tensor_address(self._output_name, int(out_buf.data_ptr()))
                    ok = self._context.execute_async_v3(int(self._stream.cuda_stream))
                    if not ok:
                        raise RuntimeError("TensorRT execute_async_v3 returned False")

                    return self._decode_gpu_batch_single_sync(
                        out_buf,
                        metas=metas,
                        conf_floor=conf_floor,
                        iou_thres=iou_thres,
                        max_det=max_det,
                        class_mode=class_mode,
                    )
            except AppError:
                raise
            except Exception as exc:
                self._raise_inference_error(exc, "TensorRT batched inference error")
