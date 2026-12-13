"""Structured single-line JSON logger backed by cv_edge_sdk.observability.logging."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Mapping
from typing import Any, TextIO

from cv_edge_sdk.observability.logging import (
    StructuredLogger as SdkStructuredLogger,
)
from cv_edge_sdk.observability.logging import (
    scrub_secrets,
)

from traffic_vn.errors import ErrorCode

__all__ = ["StructuredLogger", "get_logger", "scrub_secrets"]


class StructuredLogger:
    """Thread-safe JSON-line logger preserving P2 clock_fn/stdout contract via cv-edge-sdk."""

    def __init__(
        self,
        service: str,
        clock_fn: Callable[[], float] = time.monotonic,
        stream: TextIO | None = None,
    ) -> None:
        self._sdk = SdkStructuredLogger(
            service=service,
            clock=clock_fn,
            stream=stream if stream is not None else sys.stdout,
        )

    @property
    def sdk_logger(self) -> SdkStructuredLogger:
        """Return underlying cv-edge-sdk StructuredLogger."""
        return self._sdk

    def info(
        self,
        msg: Any,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
        error_code: ErrorCode | str | None = None,
        latency_ms: float | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        """Emit an INFO structured log line."""
        code_str = error_code.value if isinstance(error_code, ErrorCode) else error_code
        self._sdk.info(
            msg,
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=code_str,
            latency_ms=latency_ms,
            context=context,
        )

    def warning(
        self,
        msg: Any,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
        error_code: ErrorCode | str | None = None,
        latency_ms: float | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        """Emit a WARNING structured log line."""
        code_str = error_code.value if isinstance(error_code, ErrorCode) else error_code
        self._sdk.warning(
            msg,
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=code_str,
            latency_ms=latency_ms,
            context=context,
        )

    def error(
        self,
        msg: Any,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
        error_code: ErrorCode | str | None = None,
        latency_ms: float | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        """Emit an ERROR structured log line."""
        code_str = error_code.value if isinstance(error_code, ErrorCode) else error_code
        self._sdk.error(
            msg,
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=code_str,
            latency_ms=latency_ms,
            context=context,
        )


def get_logger(
    service: str,
    clock_fn: Callable[[], float] = time.monotonic,
    stream: TextIO | None = None,
) -> StructuredLogger:
    """Create a configured StructuredLogger instance."""
    return StructuredLogger(service=service, clock_fn=clock_fn, stream=stream)
