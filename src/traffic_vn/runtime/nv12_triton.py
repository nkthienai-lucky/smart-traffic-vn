"""Fused Triton NV12 -> CHW RGB GPU preprocessing kernels with lazy torch imports."""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Sequence
from typing import Any

_HAS_TRITON = importlib.util.find_spec("triton") is not None
_TRITON_KERNEL: Any = None
_TRITON_INIT_ATTEMPTED = False


def is_triton_nv12_available() -> bool:
    """Return True when Triton NV12 kernel compilation is supported on CUDA."""
    if not _HAS_TRITON or importlib.util.find_spec("torch") is None:
        return False
    torch: Any = importlib.import_module("torch")
    return bool(torch.cuda.is_available())


def _get_nv12_triton_kernel() -> Any | None:
    global _TRITON_KERNEL, _TRITON_INIT_ATTEMPTED
    if _TRITON_INIT_ATTEMPTED:
        return _TRITON_KERNEL
    _TRITON_INIT_ATTEMPTED = True
    if not _HAS_TRITON:
        return None
    try:
        triton: Any = importlib.import_module("triton")
        tl: Any = importlib.import_module("triton.language")

        @triton.jit  # type: ignore[untyped-decorator]
        def _nv12_to_rgb_chw_kernel(  # type: ignore[no-untyped-def]
            nv12_ptr,
            out_ptr,
            width,
            hw,
            scale,
            BLOCK_SIZE: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < hw
            row = offs // width
            col = offs - row * width
            uv_offs = hw + (row >> 1) * width + (col & ~1)

            y_u8 = tl.load(nv12_ptr + offs, mask=mask, other=0).to(tl.float32)
            u_u8 = tl.load(nv12_ptr + uv_offs, mask=mask, other=128).to(tl.float32)
            v_u8 = tl.load(nv12_ptr + uv_offs + 1, mask=mask, other=128).to(tl.float32)

            yf = y_u8 - 16.0
            uf = u_u8 - 128.0
            vf = v_u8 - 128.0

            r = tl.minimum(tl.maximum(1.164383 * yf + 1.596027 * vf, 0.0), 255.0) * scale
            g = (
                tl.minimum(tl.maximum(1.164383 * yf - 0.391762 * uf - 0.812968 * vf, 0.0), 255.0)
                * scale
            )
            b = tl.minimum(tl.maximum(1.164383 * yf + 2.017232 * uf, 0.0), 255.0) * scale

            tl.store(out_ptr + offs, r, mask=mask)
            tl.store(out_ptr + hw + offs, g, mask=mask)
            tl.store(out_ptr + 2 * hw + offs, b, mask=mask)

        _TRITON_KERNEL = (_nv12_to_rgb_chw_kernel, triton)
    except Exception:
        _TRITON_KERNEL = None
    return _TRITON_KERNEL


def _nv12_to_rgb_torch(nv12_u8: Any, *, scale: float, out: Any, torch: Any) -> None:
    """Pure-PyTorch NV12 -> CHW RGB fallback writing into preallocated `out` `(3, H, W)`."""
    w = int(nv12_u8.shape[1])
    h = (int(nv12_u8.shape[0]) * 2) // 3
    y = nv12_u8[:h, :].to(dtype=torch.float32) - 16.0
    uv = nv12_u8[h:, :].reshape(h // 2, w // 2, 2).to(dtype=torch.float32)
    u = uv[:, :, 0].repeat_interleave(2, dim=0).repeat_interleave(2, dim=1) - 128.0
    v = uv[:, :, 1].repeat_interleave(2, dim=0).repeat_interleave(2, dim=1) - 128.0
    s = float(scale)
    out[0].copy_((1.164383 * y + 1.596027 * v).clamp_(0.0, 255.0).mul_(s))
    out[1].copy_((1.164383 * y - 0.391762 * u - 0.812968 * v).clamp_(0.0, 255.0).mul_(s))
    out[2].copy_((1.164383 * y + 2.017232 * u).clamp_(0.0, 255.0).mul_(s))


def nv12_to_rgb_chw(
    nv12_u8: Any,
    *,
    out: Any | None = None,
    scale: float = 1.0,
    dtype: Any | None = None,
) -> Any:
    """Convert contiguous `(H*3//2, W)` uint8 NV12 CUDA tensor into `(3, H, W)` RGB."""
    if nv12_u8.ndim != 2:
        raise ValueError(f"Expected 2D NV12 tensor (H*3//2, W), got {tuple(nv12_u8.shape)}")
    w = int(nv12_u8.shape[1])
    total_h = int(nv12_u8.shape[0])
    if (total_h * 2) % 3 != 0:
        raise ValueError(f"Invalid NV12 height {total_h} (must satisfy H*3//2)")
    h = (total_h * 2) // 3
    torch: Any = importlib.import_module("torch")
    src = nv12_u8.contiguous() if not nv12_u8.is_contiguous() else nv12_u8
    target_dtype = dtype or (out.dtype if out is not None else torch.float32)
    if out is None:
        out = torch.empty((3, h, w), dtype=target_dtype, device=src.device)

    tk = _get_nv12_triton_kernel() if src.is_cuda else None
    if tk is not None:
        kernel, triton = tk
        hw = h * w
        block = 1024
        grid = (triton.cdiv(hw, block),)
        kernel[grid](src, out, w, hw, float(scale), BLOCK_SIZE=block)
        return out

    _nv12_to_rgb_torch(src, scale=scale, out=out, torch=torch)
    return out


def nv12_batch_to_rgb_scaled(
    nv12_frames: Sequence[Any],
    out_batch: Any,
    *,
    scale: float = 1.0 / 255.0,
) -> Any:
    """Write N NV12 `(H*3//2, W)` frames directly into preallocated `(N, 3, H, W)` buffer."""
    for b_idx, fr in enumerate(nv12_frames):
        nv12_to_rgb_chw(fr, out=out_batch[b_idx], scale=scale, dtype=out_batch.dtype)
    return out_batch
