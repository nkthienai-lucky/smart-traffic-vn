"""Unit tests for structured JSON logging, rate-limiting, and recursive secret scrubbing."""

from __future__ import annotations

import io
import json
from types import MappingProxyType

from traffic_vn.errors import ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger, scrub_secrets


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def test_scrub_secrets_redacts_tokens_uris_and_nested_containers() -> None:
    payload = {
        "rtsp": "rtsp://admin:p@ssw0rd!@192.168.1.50:554/stream1",
        "bearer": "Authorization: Bearer super.jwt.token",
        "basic": "Authorization: Basic dXNlcjpzZWNyZXQ=",
        "kgat": "token leaked KGAT_abc123_XYZ_999 here",
        "kaggle_env": "KAGGLE_API_TOKEN=KGAT_987654 KAGGLE_KEY=mysecretkey",
        "kaggle_key": "raw-secret-value",
        "api_key": "sk-live-secret",
        "nested_proxy": MappingProxyType({"password": "123", "ok": "safe"}),
        "seq": ["KAGGLE_KEY='quoted'", ("secret=abc", b"Bearer byte_tok")],
        "bag": {"Authorization: Bearer set_tok"},
        "err": RuntimeError("failed on https://user:pw@example.com/api?token=secret123"),
    }

    cleaned = scrub_secrets(payload)
    dumped = json.dumps(cleaned, default=lambda obj: scrub_secrets(str(obj)))

    for forbidden in (
        "p@ssw0rd!",
        "super.jwt.token",
        "dXNlcjpzZWNyZXQ=",
        "KGAT_abc123_XYZ_999",
        "KGAT_987654",
        "mysecretkey",
        "raw-secret-value",
        "sk-live-secret",
        "byte_tok",
        "set_tok",
        "secret123",
        "pw@example.com",
    ):
        assert forbidden not in dumped, f"Secret leaked in scrubbed output: {forbidden}"

    assert "rtsp://***:***@192.168.1.50:554/stream1" in dumped
    assert cleaned["nested_proxy"]["ok"] == "safe"
    assert cleaned["nested_proxy"]["password"] == "[REDACTED]"


def test_structured_logger_emits_single_line_json_and_rate_limits() -> None:
    clock = _FakeClock(10.0)
    buf = io.StringIO()
    logger: StructuredLogger = get_logger("ingest", clock_fn=clock, stream=buf)

    logger.error(
        "Failed connecting rtsp://user:secret@10.0.0.2/h264",
        cam_id="cam_01",
        frame_id=5,
        error_code=ErrorCode.CV_INGEST_001,
        latency_ms=12.5,
        context={"kaggle_key": "abcd"},
    )
    clock.now = 15.0  # within 10s window -> suppressed
    logger.error("duplicate", cam_id="cam_01", frame_id=6, error_code=ErrorCode.CV_INGEST_001)
    logger.error("duplicate2", cam_id="cam_01", frame_id=7, error_code=ErrorCode.CV_INGEST_001)

    # Different cam_id is NOT suppressed
    logger.warning("other cam", cam_id="cam_02", error_code=ErrorCode.CV_INGEST_001)

    # Advance past 10s window -> emits with suppressed_count == 2
    clock.now = 20.5
    logger.error("recovered check", cam_id="cam_01", frame_id=8, error_code=ErrorCode.CV_INGEST_001)

    lines = buf.getvalue().strip().splitlines()
    assert len(lines) == 3

    first = json.loads(lines[0])
    assert first["level"] == "ERROR"
    assert first["service"] == "ingest"
    assert first["cam_id"] == "cam_01"
    assert first["frame_id"] == 5
    assert first["error_code"] == "CV_INGEST_001"
    assert first["suppressed_count"] == 0
    assert "secret" not in first["msg"]
    assert first["context"]["kaggle_key"] == "[REDACTED]"

    third = json.loads(lines[2])
    assert third["suppressed_count"] == 2
