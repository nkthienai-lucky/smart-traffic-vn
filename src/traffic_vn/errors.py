"""Canonical error codes, metadata, and domain exception aligned with docs/05."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal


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


Severity = Literal["P0", "P1", "P2", "P3"]


@dataclass(frozen=True, slots=True)
class ErrorMeta:
    """Operational metadata associated with an ErrorCode."""

    severity: Severity
    retryable: bool
    http_status: int | None = None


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


class AppError(Exception):
    """Domain exception carrying a canonical ErrorCode and optional context details."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.details: dict[str, Any] = dict(details) if details is not None else {}
        super().__init__(f"[{code.value}] {message}")

    @property
    def meta(self) -> ErrorMeta:
        """Return operational metadata for this error code."""
        return ERROR_META[self.code]
