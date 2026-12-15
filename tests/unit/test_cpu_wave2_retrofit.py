"""Unit tests for CPU Wave 2B retrofit: ffmpeg_cpu ingest and BatchCpuMotionGate."""

from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from traffic_vn.runtime.ingest import (
    FFmpegCpuVideoSource,
    FFmpegVideoSource,
    SharedCpuMultiSource,
    create_video_source,
)
from traffic_vn.runtime.motion_gate import BatchCpuMotionGate, MotionGate
from traffic_vn.runtime.multicam import MultiCamEdgeOrchestrator
from traffic_vn.schemas import CameraStreamSpec, MotionGateConfig, MultiCamProfileConfig


def _make_mp4(path: Path, *, color_bgr: tuple[int, int, int], frames: int = 4) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "64x64",
        "-r",
        "25",
        "-i",
        "pipe:0",
        "-c:v",
        "mpeg4",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    raw = np.full((64, 64, 3), color_bgr, dtype=np.uint8).tobytes() * frames
    subprocess.run(cmd, input=raw, check=True)


def test_multicam_profile_ffmpeg_cpu_and_motion_gate_defaults(tmp_path: Path) -> None:
    stream = CameraStreamSpec(
        camera_id="c0",
        source_uri="file:///tmp/x.mp4",
        camera_config_path=str(tmp_path / "c0.yaml"),
    )
    cfg = MultiCamProfileConfig(
        profile_name="cpu_32",
        backend="openvino_cpu",
        ingest_kind="ffmpeg_cpu",
        target_width=640,
        target_height=384,
        motion_gate=MotionGateConfig(),
        vehicle_model_path="v.xml",
        lpd_model_path="l.xml",
        ocr_model_path="o.xml",
        reid_model_path="r.xml",
        streams=[stream],
    )
    assert cfg.ingest_kind == "ffmpeg_cpu"
    assert cfg.motion_gate is not None

    with pytest.raises(ValueError, match="ffmpeg_cpu target resolution must use even width"):
        MultiCamProfileConfig(
            profile_name="odd",
            backend="openvino_cpu",
            ingest_kind="ffmpeg_cpu",
            target_width=641,
            target_height=384,
            vehicle_model_path="v.xml",
            lpd_model_path="l.xml",
            ocr_model_path="o.xml",
            reid_model_path="r.xml",
            streams=[stream],
        )

    mg = MotionGate(MotionGateConfig())
    assert mg._sdk.config.blur_ksize is None
    assert BatchCpuMotionGate is not None


def test_ffmpeg_read_exact_uses_readinto() -> None:
    payload = bytes(range(64))

    class _ReadIntoStream:
        def __init__(self, data: bytes) -> None:
            self._bio = io.BytesIO(data)
            self.used_readinto = False

        def readinto(self, buf: memoryview | bytearray) -> int:
            self.used_readinto = True
            return self._bio.readinto(buf)

    stream = _ReadIntoStream(payload)
    got = FFmpegVideoSource._read_exact(stream, 64)
    assert stream.used_readinto is True
    assert got is not None and bytes(got) == payload
    assert FFmpegVideoSource._read_exact(_ReadIntoStream(b"short"), 64) is None


def test_ffmpeg_cpu_video_source_and_shared_cpu_multi_source(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    vid_a = tmp_path / "a.mp4"
    vid_b = tmp_path / "b.mp4"
    _make_mp4(vid_a, color_bgr=(0, 0, 255), frames=4)
    _make_mp4(vid_b, color_bgr=(255, 0, 0), frames=4)

    with create_video_source(
        vid_a, ingest_kind="ffmpeg_cpu", target_width=64, target_height=64, cam_id="a"
    ) as src:
        assert isinstance(src, FFmpegCpuVideoSource)
        assert src.active_kind == "ffmpeg_cpu"
        frames = list(src)
        assert len(frames) >= 1 and frames[0].frame_bgr.shape == (64, 64, 3)

    multi = SharedCpuMultiSource([("a", vid_a), ("b", vid_b)], target_width=64, target_height=64)
    try:
        assert multi.cam_ids == ["a", "b"]
        res = multi.read_tick_with_clip()
        assert res is not None
        tick, clips = res
        assert len(tick.luma_planes()) == 2
        assert set(clips.keys()) == {"a", "b"}
        batch = multi.read_batch()
        assert batch is not None
        assert float(batch[0]["a"][:, :, 2].mean()) > 200.0
        assert float(batch[0]["b"][:, :, 0].mean()) > 200.0
    finally:
        multi.close()


def test_orchestrator_cpu_motion_gate_skips_static_ticks(tmp_path: Path) -> None:
    cam_yaml = tmp_path / "c0.yaml"
    cam_yaml.write_text(
        """
camera_id: c0
reference_width: 128
reference_height: 128
correspondences:
  - {image_norm: [0.1, 0.2], world_m: [0.0, 0.0]}
  - {image_norm: [0.9, 0.2], world_m: [10.0, 0.0]}
  - {image_norm: [0.9, 0.9], world_m: [10.0, 10.0]}
  - {image_norm: [0.1, 0.9], world_m: [0.0, 10.0]}
""",
        encoding="utf-8",
    )
    cfg = MultiCamProfileConfig(
        profile_name="cpu_mg",
        backend="openvino_cpu",
        ingest_kind="ffmpeg_cpu",
        enable_lpr=False,
        enable_reid_mtmc=False,
        motion_gate=MotionGateConfig(hold_frames=0, max_skip_frames=10),
        vehicle_model_path="v.xml",
        lpd_model_path="l.xml",
        ocr_model_path="o.xml",
        reid_model_path="r.xml",
        streams=[
            CameraStreamSpec(
                camera_id="c0", source_uri="file:///tmp/c0.mp4", camera_config_path=str(cam_yaml)
            )
        ],
    )

    class _CountingDetector:
        def __init__(self) -> None:
            self.calls = 0

        def predict_batch(self, frames: list[Any], **_: Any) -> list[list[Any]]:
            self.calls += 1
            return [[] for _ in frames]

        def predict_batch_packed(self, frames: list[Any], **_: Any) -> Any:
            self.calls += 1
            return (
                np.empty((0, 5), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
                [0] * (len(frames) + 1),
            )

    det = _CountingDetector()
    orch = MultiCamEdgeOrchestrator(
        cfg,
        frame_wh_by_cam={"c0": (128, 128)},
        fps_by_cam={"c0": 25.0},
        detector=det,  # type: ignore[arg-type]
        use_cpu_motion_gate=True,
        encode_hud_jpeg=False,
    )
    try:
        static_frame = np.full((128, 128, 3), 50, dtype=np.uint8)
        for fi in range(4):
            res = orch.process_batch({"c0": (static_frame, fi, fi * 40)})
            assert "c0" in res
        # Tick 0 = warmup (detect), ticks 1..3 = static_skip
        assert det.calls == 1
        assert res["c0"][1].motion_skipped_frames == 3
    finally:
        orch.close()
