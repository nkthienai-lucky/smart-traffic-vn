"""All-Nano budget enforcement (<= 3.0M params, <= 12.5 MiB FP32 ONNX) via cv-edge-sdk."""

from __future__ import annotations

from pathlib import Path

from cv_edge_sdk.inference.budget import (
    check_param_budget as _sdk_check_param_budget,
)
from cv_edge_sdk.inference.budget import (
    count_onnx_params as _sdk_count_onnx_params,
)
from cv_edge_sdk.observability.errors import AppError as SdkAppError

from traffic_vn.errors import P2_ERROR_REGISTRY, AppError, ErrorCode, wrap_sdk_error

NANO_PARAM_HARD_CAP = 3_000_000
NANO_ONNX_MAX_MB = 12.5


def count_onnx_params(onnx_path: Path) -> int:
    """Count total scalar weights stored in ONNX graph initializers."""
    try:
        return _sdk_count_onnx_params(onnx_path, registry=P2_ERROR_REGISTRY)
    except SdkAppError as exc:
        raise wrap_sdk_error(exc) from exc


def check_nano_budget(
    param_count: int,
    onnx_path: Path | None = None,
    *,
    hard_cap: int = NANO_PARAM_HARD_CAP,
    max_onnx_mb: float = NANO_ONNX_MAX_MB,
) -> None:
    """Raise CV_MODEL_005 if model parameters or ONNX file size exceed All-Nano limits."""
    if onnx_path is not None and not onnx_path.is_file():
        raise AppError(ErrorCode.CV_MODEL_001, f"ONNX model file not found: {onnx_path}")
    try:
        _sdk_check_param_budget(
            param_count,
            onnx_path,
            param_cap=hard_cap,
            max_onnx_mb=max_onnx_mb,
            registry=P2_ERROR_REGISTRY,
        )
    except SdkAppError as exc:
        raise wrap_sdk_error(exc) from exc
