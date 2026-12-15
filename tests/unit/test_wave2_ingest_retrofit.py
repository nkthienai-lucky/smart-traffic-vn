"""Unit tests verifying Wave 2 Stage 1 SDK retrofit in smart-traffic-vn."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from traffic_vn.runtime.ingest import FFmpegVideoSource, SharedNvdecMultiSource
from traffic_vn.runtime.motion_gate import GpuMotionGate, MotionGate
from traffic_vn.schemas import MotionGateConfig


def test_shared_nvdec_read_batch_handles_partial_pipe_reads() -> None:
    """Verify SharedNvdecMultiSource.read_batch handles short reads, mid-EOF, non-aliasing."""
    w, h, n = 64, 48, 2
    frame_bytes = w * (h * n) * 3 // 2
    frame0 = np.full((h * n * 3 // 2, w), 80, dtype=np.uint8).tobytes()
    frame1 = np.full((h * n * 3 // 2, w), 140, dtype=np.uint8).tobytes()
    truncated = b"\x11" * (frame_bytes // 2)
    payload = frame0 + frame1 + truncated

    class _ChunkedPipe:
        def __init__(self, data: bytes, chunk: int = 137) -> None:
            self._mv = memoryview(data)
            self._pos = 0
            self._chunk = chunk

        def readinto(self, dst: memoryview) -> int:
            if self._pos >= len(self._mv):
                return 0
            take = min(len(dst), self._chunk, len(self._mv) - self._pos)
            dst[:take] = self._mv[self._pos : self._pos + take]
            self._pos += take
            return take

        def close(self) -> None:
            return None

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = _ChunkedPipe(payload, chunk=137)

        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

    with patch("traffic_vn.runtime.ingest.subprocess.Popen", return_value=_FakeProc()):
        src = SharedNvdecMultiSource(
            [("cam0", "a.mp4"), ("cam1", "b.mp4")],
            target_width=w,
            target_height=h,
        )
        assert len(src._read_buf) == frame_bytes
        b0 = src.read_batch()
        b1 = src.read_batch()
        assert b0 is not None and b1 is not None
        assert b0[0]["cam0"].shape == (h, w, 3)
        assert b1[0]["cam1"].shape == (h, w, 3)
        assert not np.array_equal(b0[0]["cam0"], b1[0]["cam0"])
        assert b0[1]["cam0"] == pytest.approx(0.0)
        # Trailing truncated partial frame returns None cleanly without aliasing.
        assert src.read_batch() is None
        src.close()


def test_ffmpeg_video_source_delegates_cuda_scale_and_reconnect_to_sdk() -> None:
    """Verify FFmpegVideoSource passes cuda_scale & reconnect settings to SdkFFmpegNvdecSource."""
    captured: dict[str, Any] = {}

    class _FakeSdkSrc:
        width = 640
        height = 360
        fps = 30.0
        active_kind = "ffmpeg_nvdec"

        def __init__(self, uri: str, **kwargs: Any) -> None:
            captured["uri"] = uri
            captured.update(kwargs)

        def open(self) -> None:
            captured["opened"] = True

        def close(self) -> None:
            captured["closed"] = True

    with (
        patch("traffic_vn.runtime.ingest._resolve_target_size", return_value=(640, 360)),
        patch("traffic_vn.runtime.ingest.SdkFFmpegNvdecSource", _FakeSdkSrc),
    ):
        src = FFmpegVideoSource(
            "rtsp://cam/stream",
            target_width=640,
            target_height=360,
            use_nvdec=True,
            cuda_scale=True,
            max_reconnects=5,
            backoff_base_sec=0.25,
        )
        assert captured["opened"] is True
        assert captured["cuda_scale"] is True
        assert captured["max_reconnects"] == 5
        assert captured["base_backoff_sec"] == 0.25
        src.close()
        assert captured["closed"] is True


def test_motion_gate_step_luma_and_gpu_reexport() -> None:
    """Verify MotionGate.step_luma delegates cleanly and GpuMotionGate is re-exported."""
    assert GpuMotionGate is not None
    gate = MotionGate(
        MotionGateConfig(
            enabled=True,
            downscale_width=16,
            downscale_height=16,
            pixel_diff_threshold=20,
            min_changed_ratio=0.1,
            hold_frames=0,
            max_skip_frames=10,
        )
    )
    y0 = np.full((16, 16), 30, dtype=np.uint8)
    assert gate.step_luma(y0).reason == "warmup"
    assert gate.step_luma(y0).reason == "static_skip"
    y1 = y0.copy()
    y1[:8, :] = 200
    assert gate.step_luma(y1).reason == "motion"


def test_multicam_select_motion_detect_cids() -> None:
    """Verify _select_motion_detect_cids pads missing cams and skips non-CUDA frames."""
    from types import SimpleNamespace

    from traffic_vn.runtime.multicam import MultiCamEdgeOrchestrator

    orch = MultiCamEdgeOrchestrator.__new__(MultiCamEdgeOrchestrator)
    orch._cam_order = ["cam0", "cam1"]
    orch._gpu_motion_gate = None
    assert orch._select_motion_detect_cids({}, None) is None

    seen: list[Any] = []

    class _FakeGate:
        def evaluate_batch(self, ordered: list[Any], *, ready_event: Any = None) -> list[Any]:
            seen.append((ordered, ready_event))
            return [
                SimpleNamespace(should_run_detector=True),
                SimpleNamespace(should_run_detector=False),
            ]

    orch._gpu_motion_gate = _FakeGate()  # type: ignore[assignment]
    # CPU numpy frames return None cleanly without calling GPU gate
    cpu_batch = {"cam0": (np.zeros((8, 8, 3), dtype=np.uint8), 0, 0)}
    assert orch._select_motion_detect_cids(cpu_batch, None) is None
    assert seen == []

    # CUDA tensor triggers evaluation with cam1 padded as None
    fake_cuda = SimpleNamespace(is_cuda=True)
    gpu_batch = {"cam0": (fake_cuda, 1, 33)}
    allowed = orch._select_motion_detect_cids(gpu_batch, "ev")
    assert allowed == {"cam0"}
    assert len(seen) == 1
    assert seen[0][0] == [fake_cuda, None]
    assert seen[0][1] == "ev"
