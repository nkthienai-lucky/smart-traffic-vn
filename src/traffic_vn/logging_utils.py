"""Structured single-line JSON logger with recursive secret scrubbing and rate-limiting."""

from __future__ import annotations

import base64
import json
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, TextIO

from traffic_vn.errors import ErrorCode

_URI_CREDS_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)([^\s/?#\"']+)@")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+(?:\[REDACTED\]|[^\s\"',;)\]}]+)")
_BASIC_RE = re.compile(r"(?i)\b(Basic)\s+(\[REDACTED\]|[^\s\"',;)\]}]+)")
_KGAT_RE = re.compile(r"\bKGAT_[A-Za-z0-9_-]+\b")
_BASIC_TOKEN_CHARS_RE = re.compile(r"^[A-Za-z0-9+/=_-]+$")
_BASIC_DIGIT_OR_SYM_RE = re.compile(r"[0-9+/=_]")
_KV_SECRET_RE = re.compile(
    r"""(?i)\b([A-Za-z0-9_.-]*(?:api[-_]?key|authorization|token|password|passwd|secret(?:[-_]?key)?|dsn|kaggle[-_]?key))(["']?\s*[:=]\s*)"""
    r"""(?:\[REDACTED\]|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|(?:Bearer|Basic)\s+(?:\[REDACTED\]|[^\s"',;)\]}]+)|[^\s,;&"')\]}]+)"""
)
_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(password|passwd|secret|token|api[-_]?key|authorization|dsn|kaggle[-_]?key)"
)

_RATE_LIMIT_WINDOW_SEC = 10.0


def _is_plausible_basic_token(token: str) -> bool:
    if not _BASIC_TOKEN_CHARS_RE.fullmatch(token):
        return False
    if len(token) >= 4 and token.endswith("="):
        return True
    if len(token) >= 8 and _BASIC_DIGIT_OR_SYM_RE.search(token):
        return True
    if len(token) >= 4:
        padded = token + ("=" * ((-len(token)) % 4))
        try:
            decoded = base64.b64decode(padded, validate=True).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return False
        if ":" in decoded:
            user, secret = decoded.split(":", 1)
            return bool(user and secret)
    return False


def _scrub_basic_match(match: re.Match[str]) -> str:
    prefix, token = match.group(1), match.group(2)
    if token == "[REDACTED]" or _is_plausible_basic_token(token):
        return f"{prefix} [REDACTED]"
    return match.group(0)


def _scrub_string(text: str) -> str:
    text = _URI_CREDS_RE.sub(r"\1***:***@", text)
    text = _BEARER_RE.sub("Bearer [REDACTED]", text)
    text = _BASIC_RE.sub(_scrub_basic_match, text)
    text = _KGAT_RE.sub("[REDACTED]", text)
    text = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", text)
    return text


def scrub_secrets(value: Any) -> Any:
    """Recursively redact credentials, tokens, and sensitive keys from arbitrary values."""
    if isinstance(value, str):
        return _scrub_string(value)
    if isinstance(value, (bytes, bytearray)):
        return _scrub_string(bytes(value).decode("utf-8", errors="replace"))
    if isinstance(value, BaseException):
        return _scrub_string(str(value))
    if isinstance(value, Mapping):
        cleaned: dict[Any, Any] = {}
        for k, v in value.items():
            if isinstance(k, str) and _SENSITIVE_KEY_RE.search(k):
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = scrub_secrets(v)
        return cleaned
    if isinstance(value, list):
        return [scrub_secrets(item) for item in value]
    if isinstance(value, tuple):
        return tuple(scrub_secrets(item) for item in value)
    if isinstance(value, set):
        return {scrub_secrets(item) for item in value}
    if isinstance(value, frozenset):
        return frozenset(scrub_secrets(item) for item in value)
    return value


class StructuredLogger:
    """Thread-safe JSON-line logger with per-(cam_id, error_code) 10s rate-limiting."""

    def __init__(
        self,
        service: str,
        clock_fn: Callable[[], float] = time.monotonic,
        stream: TextIO | None = None,
    ) -> None:
        self._service = service
        self._clock_fn = clock_fn
        self._stream = stream if stream is not None else sys.stdout
        self._lock = threading.Lock()
        self._rate_state: dict[tuple[str | None, str], tuple[float, int]] = {}

    def _emit(
        self,
        level: str,
        msg: Any,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
        error_code: ErrorCode | str | None = None,
        latency_ms: float | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        code_str = error_code.value if isinstance(error_code, ErrorCode) else error_code

        with self._lock:
            suppressed_count = 0
            if code_str is not None:
                now = self._clock_fn()
                key = (cam_id, code_str)
                prev = self._rate_state.get(key)
                if prev is not None:
                    last_emit, count = prev
                    if now - last_emit < _RATE_LIMIT_WINDOW_SEC:
                        self._rate_state[key] = (last_emit, count + 1)
                        return
                    suppressed_count = count
                self._rate_state[key] = (now, 0)

            scrubbed_msg = scrub_secrets(msg)
            if not isinstance(scrubbed_msg, (str, int, float, bool, type(None), dict, list)):
                scrubbed_msg = _scrub_string(str(scrubbed_msg))

            record = {
                "ts_iso": datetime.now(UTC)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z"),
                "level": level,
                "service": self._service,
                "cam_id": cam_id,
                "frame_id": frame_id,
                "error_code": code_str,
                "msg": scrubbed_msg,
                "latency_ms": latency_ms,
                "suppressed_count": suppressed_count,
                "context": scrub_secrets(context) if context is not None else {},
            }
            self._stream.write(
                json.dumps(record, default=lambda obj: scrub_secrets(str(obj))) + "\n"
            )
            self._stream.flush()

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
        self._emit(
            "INFO",
            msg,
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=error_code,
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
        self._emit(
            "WARNING",
            msg,
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=error_code,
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
        self._emit(
            "ERROR",
            msg,
            cam_id=cam_id,
            frame_id=frame_id,
            error_code=error_code,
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
