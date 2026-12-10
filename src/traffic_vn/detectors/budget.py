"""All-Nano budget enforcement (<= 3.0M params, <= 12.5 MiB FP32 ONNX)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx

from traffic_vn.errors import AppError, ErrorCode

NANO_PARAM_HARD_CAP = 3_000_000
NANO_ONNX_MAX_MB = 12.5


def count_onnx_params(onnx_path: Path) -> int:
    """Count total scalar weights stored in ONNX graph initializers."""
    if not onnx_path.is_file():
        raise AppError(ErrorCode.CV_MODEL_001, f"ONNX model file not found: {onnx_path}")
    model = onnx.load(str(onnx_path), load_external_data=False)
    total = 0
    for init in model.graph.initializer:
        total += int(np.prod(init.dims)) if init.dims else 1
    return total


def check_nano_budget(
    param_count: int,
    onnx_path: Path | None = None,
    *,
    hard_cap: int = NANO_PARAM_HARD_CAP,
    max_onnx_mb: float = NANO_ONNX_MAX_MB,
) -> None:
    """Raise CV_MODEL_005 if model parameters or ONNX file size exceed All-Nano limits."""
    if param_count > hard_cap:
        raise AppError(
            ErrorCode.CV_MODEL_005,
            f"Model param_count={param_count} exceeds All-Nano hard_cap={hard_cap}",
            {"param_count": param_count, "hard_cap": hard_cap},
        )
    if onnx_path is not None:
        if not onnx_path.is_file():
            raise AppError(ErrorCode.CV_MODEL_001, f"ONNX model file not found: {onnx_path}")
        size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
        if size_mb > max_onnx_mb:
            raise AppError(
                ErrorCode.CV_MODEL_005,
                f"ONNX size {size_mb:.2f} MB exceeds All-Nano limit {max_onnx_mb:.2f} MB",
                {"onnx_path": str(onnx_path), "size_mb": size_mb, "max_onnx_mb": max_onnx_mb},
            )
