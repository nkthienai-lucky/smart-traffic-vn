"""Backend-agnostic NanoReIDEmbedder supporting ORT, OpenVINO, and TensorRT FP16."""

from __future__ import annotations

import base64
import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.schemas import EdgeRuntimeBackend

if TYPE_CHECKING:
    from traffic_vn.runtime.backends import TensorRunner

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    out = arr / norms
    if not np.all(np.isfinite(out)):
        raise AppError(ErrorCode.CV_REID_001, "Non-finite Re-ID embedding produced")
    return out.astype(np.float32)


def detect_embedding_collapse(embs: np.ndarray, *, max_mean_cos: float = 0.92) -> bool:
    """Return True if distinct batch embeddings collapsed toward the same point."""
    arr = _l2_normalize_rows(embs)
    if arr.shape[0] < 2:
        return False
    sim = arr @ arr.T
    n = arr.shape[0]
    off_diag = sim[~np.eye(n, dtype=bool)]
    return float(np.mean(off_diag)) > max_mean_cos


def encode_embedding_f16_b64(emb: np.ndarray) -> str:
    """Encode normalized embedding vector as float16 Base64 string for wire schemas."""
    vec = _l2_normalize_rows(emb)[0].astype(np.float16)
    return base64.b64encode(vec.tobytes()).decode("ascii")


def decode_embedding_f16_b64(b64: str) -> np.ndarray:
    """Decode float16 Base64 embedding back to float32 L2-normalized vector."""
    raw = np.frombuffer(base64.b64decode(b64.encode("ascii")), dtype=np.float16)
    return np.asarray(_l2_normalize_rows(raw.astype(np.float32))[0], dtype=np.float32)


def prepare_reid_batch_nchw(
    crops_bgr: Sequence[np.ndarray],
    *,
    input_hw: tuple[int, int] = (256, 192),
) -> np.ndarray:
    """Convert BGR crop sequence into ImageNet-normalized NCHW RGB float32 tensor."""
    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    if not crops_bgr:
        return np.empty((0, 3, h_in, w_in), dtype=np.float32)
    batch_rgb = np.empty((len(crops_bgr), h_in, w_in, 3), dtype=np.float32)
    for idx, crop in enumerate(crops_bgr):
        if crop.size == 0 or crop.ndim != 3 or crop.shape[2] != 3 or min(crop.shape[:2]) == 0:
            raise AppError(
                ErrorCode.CV_REID_001, "Empty or invalid crop passed to NanoReIDEmbedder"
            )
        resized = (
            cv2.resize(crop, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
            if crop.shape[:2] != (h_in, w_in)
            else crop
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        batch_rgb[idx] = rgb.astype(np.float32) * (1.0 / 255.0)
    nchw = np.transpose(batch_rgb, (0, 3, 1, 2))
    return np.ascontiguousarray((nchw - _IMAGENET_MEAN) / _IMAGENET_STD, dtype=np.float32)


class NanoReIDEmbedder:
    """Zero-torch inference wrapper around All-Nano Re-ID TensorRunner (<= 3.0M params)."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        backend: EdgeRuntimeBackend = "onnx_cpu",
        runner: TensorRunner | None = None,
        input_hw: tuple[int, int] = (256, 192),
        hard_cap: int = 3_000_000,
        max_batch_size: int = 32,
        logger: StructuredLogger | None = None,
    ) -> None:
        from traffic_vn.runtime.backends import create_tensor_runner

        if runner is None and model_path is None:
            raise AppError(ErrorCode.CV_MODEL_001, "NanoReIDEmbedder needs model_path or runner")

        self._logger = logger or get_logger("reid_embedder")
        self._runner: TensorRunner = (
            runner
            if runner is not None
            else create_tensor_runner(Path(str(model_path)), backend, hard_cap=hard_cap)
        )
        self._param_count = self._runner.param_count or 0
        if self._runner.param_count is not None and self._param_count > hard_cap:
            raise AppError(
                ErrorCode.CV_MODEL_005,
                f"Re-ID params {self._param_count} exceed Nano cap {hard_cap}",
            )

        in_shape = self._runner.input_shape
        if len(in_shape) == 4 and isinstance(in_shape[2], int) and isinstance(in_shape[3], int):
            self._input_hw = (int(in_shape[2]), int(in_shape[3]))
        else:
            self._input_hw = (int(input_hw[0]), int(input_hw[1]))

        out_shape = self._runner.output_shape
        self._emb_dim = int(out_shape[1]) if len(out_shape) >= 2 and out_shape[1] else 512
        self._max_batch_size = max(1, int(max_batch_size))
        self._gpu_norm_cache: dict[Any, tuple[Any, Any]] = {}

    @property
    def param_count(self) -> int:
        return self._param_count

    @property
    def input_hw(self) -> tuple[int, int]:
        return self._input_hw

    @property
    def emb_dim(self) -> int:
        return self._emb_dim

    @property
    def backend(self) -> str:
        return f"reid:{self._runner.backend_name}"

    def warmup(self, batch_size: int = 1) -> None:
        dummy = [
            np.zeros((self._input_hw[0], self._input_hw[1], 3), dtype=np.uint8)
            for _ in range(max(1, batch_size))
        ]
        self.predict_batch(dummy)

    def predict_batch(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Compute L2-normalized `(N, emb_dim)` float32 embeddings for BGR vehicle/person crops."""
        n = len(crops_bgr)
        if n == 0:
            return np.empty((0, self._emb_dim), dtype=np.float32)

        static_bs = self._runner.input_shape[0]
        u8_fn = getattr(self._runner, "infer_batch_u8_nhwc", None)
        if (
            callable(u8_fn)
            and (static_bs is None or static_bs <= 1)
            and all(crop.dtype == np.uint8 for crop in crops_bgr)
        ):
            for crop in crops_bgr:
                if (
                    crop.size == 0
                    or crop.ndim != 3
                    or crop.shape[2] != 3
                    or min(crop.shape[:2]) == 0
                ):
                    raise AppError(
                        ErrorCode.CV_REID_001, "Empty or invalid crop passed to NanoReIDEmbedder"
                    )
            if n > self._max_batch_size:
                u8_outs = [
                    _l2_normalize_rows(
                        u8_fn(
                            crops_bgr[i : i + self._max_batch_size],
                            imgsz_hw=self._input_hw,
                        )
                    )
                    for i in range(0, n, self._max_batch_size)
                ]
                return np.vstack(u8_outs)
            raw_u8 = u8_fn(crops_bgr, imgsz_hw=self._input_hw)
            return _l2_normalize_rows(raw_u8)

        if static_bs is not None and static_bs > 0 and n != static_bs:
            chunks = [crops_bgr[i : i + static_bs] for i in range(0, n, static_bs)]
            outs: list[np.ndarray] = []
            for ch in chunks:
                if len(ch) < static_bs:
                    pad_count = static_bs - len(ch)
                    padded = list(ch) + [ch[-1]] * pad_count
                    raw = self._runner.infer(
                        prepare_reid_batch_nchw(padded, input_hw=self._input_hw)
                    )[: len(ch)]
                else:
                    raw = self._runner.infer(prepare_reid_batch_nchw(ch, input_hw=self._input_hw))
                outs.append(_l2_normalize_rows(raw))
            return np.vstack(outs)

        if (static_bs is None or static_bs <= 0) and n > self._max_batch_size:
            dyn_outs = [
                _l2_normalize_rows(
                    self._runner.infer(
                        prepare_reid_batch_nchw(
                            crops_bgr[i : i + self._max_batch_size], input_hw=self._input_hw
                        )
                    )
                )
                for i in range(0, n, self._max_batch_size)
            ]
            return np.vstack(dyn_outs)

        tensor = prepare_reid_batch_nchw(crops_bgr, input_hw=self._input_hw)
        raw = self._runner.infer(tensor)
        return _l2_normalize_rows(raw)

    def _prepare_cuda_crops_input(self, crops_rgb_cuda: Any, torch_mod: Any) -> Any:
        dev = crops_rgb_cuda.device
        cached = self._gpu_norm_cache.get(dev)
        if cached is None:
            mean_t = torch_mod.tensor(
                [0.485, 0.456, 0.406], dtype=torch_mod.float32, device=dev
            ).view(1, 3, 1, 1)
            std_t = torch_mod.tensor(
                [0.229, 0.224, 0.225], dtype=torch_mod.float32, device=dev
            ).view(1, 3, 1, 1)
            cached = (mean_t, std_t)
            self._gpu_norm_cache[dev] = cached
        mean_t, std_t = cached
        target_dtype = getattr(self._runner, "_input_dtype", torch_mod.float32)
        norm_t = ((crops_rgb_cuda.to(dtype=torch_mod.float32) / 255.0) - mean_t) / std_t
        if norm_t.dtype != target_dtype:
            norm_t = norm_t.to(dtype=target_dtype)
        return norm_t

    def _run_cuda_crops_chunks(
        self,
        norm_t: Any,
        infer_fn: Any,
        torch_mod: Any,
        *,
        on_gpu: bool,
    ) -> Any:
        m = int(norm_t.shape[0])
        static_bs = self._runner.input_shape[0]
        step = int(static_bs) if (static_bs is not None and static_bs > 0) else self._max_batch_size

        def _norm_gpu(raw_t: Any) -> Any:
            raw_f32 = raw_t.to(dtype=torch_mod.float32)
            if int(raw_f32.ndim) == 1:
                raw_f32 = raw_f32.unsqueeze(0)
            norms = raw_f32.norm(p=2, dim=1, keepdim=True)
            safe_norms = torch_mod.where(norms > 1e-12, norms, torch_mod.ones_like(norms))
            return raw_f32 / safe_norms

        if m <= step and (static_bs is None or static_bs <= 0 or m == static_bs):
            raw = infer_fn(norm_t.contiguous())
            return _norm_gpu(raw) if on_gpu else _l2_normalize_rows(raw)

        outs: list[Any] = []
        for i in range(0, m, step):
            chunk = norm_t[i : i + step].contiguous()
            cur_n = int(chunk.shape[0])
            if static_bs is not None and static_bs > 0 and cur_n < static_bs:
                pad = chunk[-1:].expand(static_bs - cur_n, -1, -1, -1)
                chunk = torch_mod.cat([chunk, pad], dim=0).contiguous()
                raw = infer_fn(chunk)[:cur_n]
            else:
                raw = infer_fn(chunk)
            outs.append(_norm_gpu(raw) if on_gpu else _l2_normalize_rows(raw))
        return torch_mod.cat(outs, dim=0) if on_gpu else np.vstack(outs)

    def predict_batch_cuda_crops(self, crops_rgb_cuda: Any) -> np.ndarray:
        """Compute L2-normalized `(M, emb_dim)` embeddings from CUDA `[0..255]` RGB NCHW."""
        cuda_infer_fn = getattr(self._runner, "infer_cuda_tensor", None)
        if not callable(cuda_infer_fn):
            raise RuntimeError("TensorRunner lacks infer_cuda_tensor")
        torch = importlib.import_module("torch")
        if int(crops_rgb_cuda.shape[0]) == 0:
            return np.empty((0, self._emb_dim), dtype=np.float32)
        norm_t = self._prepare_cuda_crops_input(crops_rgb_cuda, torch)
        return np.asarray(
            self._run_cuda_crops_chunks(norm_t, cuda_infer_fn, torch, on_gpu=False),
            dtype=np.float32,
        )

    def predict_batch_cuda_crops_gpu(self, crops_rgb_cuda: Any) -> Any:
        """Compute GPU-resident L2-normalized `(M, emb_dim)` float32 tensor without host sync."""
        torch = importlib.import_module("torch")
        m = int(crops_rgb_cuda.shape[0])
        if m == 0:
            return torch.empty(
                (0, self._emb_dim), dtype=torch.float32, device=crops_rgb_cuda.device
            )
        cuda_infer_gpu_fn = getattr(self._runner, "infer_cuda_tensor_gpu", None)
        if callable(cuda_infer_gpu_fn):
            norm_t = self._prepare_cuda_crops_input(crops_rgb_cuda, torch)
            return self._run_cuda_crops_chunks(norm_t, cuda_infer_gpu_fn, torch, on_gpu=True)
        cpu_embs = self.predict_batch_cuda_crops(crops_rgb_cuda)
        return torch.from_numpy(cpu_embs).to(device=crops_rgb_cuda.device, dtype=torch.float32)

    def predict(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Compute single `(emb_dim,)` L2-normalized embedding."""
        return np.asarray(self.predict_batch([crop_bgr])[0], dtype=np.float32)
