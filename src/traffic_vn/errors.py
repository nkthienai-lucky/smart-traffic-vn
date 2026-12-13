"""Canonical error codes, metadata, and domain exception aligned with docs/05."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from cv_edge_sdk.observability.errors import (
    DEFAULT_ERROR_REGISTRY,
    ErrorMeta,
    ErrorRegistry,
)
from cv_edge_sdk.observability.errors import (
    AppError as SdkAppError,
)


class ErrorCode(StrEnum):
    """Standardized CV_<SUBSYSTEM>_<3-DIGIT> error codes from docs/05."""

    CV_INGEST_001 = "CV_INGEST_001"
    CV_INGEST_002 = "CV_INGEST_002"
    CV_MODEL_001 = "CV_MODEL_001"
    CV_MODEL_002 = "CV_MODEL_002"
    CV_MODEL_004 = "CV_MODEL_004"
    CV_MODEL_005 = "CV_MODEL_005"
    CV_TRACK_001 = "CV_TRACK_001"
    CV_LPR_001 = "CV_LPR_001"
    CV_LPR_002 = "CV_LPR_002"
    CV_CALIB_001 = "CV_CALIB_001"
    CV_DATA_001 = "CV_DATA_001"
    CV_API_001 = "CV_API_001"
    CV_REID_001 = "CV_REID_001"
    CV_MTMC_001 = "CV_MTMC_001"


ERROR_META: dict[ErrorCode, ErrorMeta] = {
    ErrorCode.CV_INGEST_001: ErrorMeta("P1", True, 503),
    ErrorCode.CV_INGEST_002: ErrorMeta("P2", True, None),
    ErrorCode.CV_MODEL_001: ErrorMeta("P0", False, None),
    ErrorCode.CV_MODEL_002: ErrorMeta("P0", True, None),
    ErrorCode.CV_MODEL_004: ErrorMeta("P1", False, None),
    ErrorCode.CV_MODEL_005: ErrorMeta("P0", False, None),
    ErrorCode.CV_TRACK_001: ErrorMeta("P2", False, None),
    ErrorCode.CV_LPR_001: ErrorMeta("P2", False, None),
    ErrorCode.CV_LPR_002: ErrorMeta("P2", False, None),
    ErrorCode.CV_CALIB_001: ErrorMeta("P2", False, None),
    ErrorCode.CV_DATA_001: ErrorMeta("P1", False, None),
    ErrorCode.CV_API_001: ErrorMeta("P2", True, 503),
    ErrorCode.CV_REID_001: ErrorMeta("P1", False, None),
    ErrorCode.CV_MTMC_001: ErrorMeta("P2", False, None),
}

P2_ERROR_REGISTRY: ErrorRegistry = DEFAULT_ERROR_REGISTRY.extend(
    {code.value: meta for code, meta in ERROR_META.items()}
)

_SDK_CODE_FALLBACK: dict[str, ErrorCode] = {
    "CV_INGEST_003": ErrorCode.CV_INGEST_001,
    "CV_INGEST_004": ErrorCode.CV_INGEST_001,
    "CV_MODEL_003": ErrorCode.CV_MODEL_002,
}


class AppError(SdkAppError):
    """Domain exception carrying a canonical ErrorCode and optional context details."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(code, message, details, registry=P2_ERROR_REGISTRY)

    @property
    def code(self) -> ErrorCode:
        """Return canonical P2 ErrorCode enum."""
        return ErrorCode(self._code)


def wrap_sdk_error(exc: SdkAppError) -> AppError:
    """Translate an SDK AppError into a P2 AppError bound to P2_ERROR_REGISTRY."""
    if isinstance(exc, AppError):
        return exc
    raw_code = exc.code_str
    mapped = _SDK_CODE_FALLBACK.get(raw_code)
    if mapped is None:
        try:
            mapped = ErrorCode(raw_code)
        except ValueError:
            mapped = ErrorCode.CV_API_001
    return AppError(mapped, exc.message, details=dict(exc.details))
