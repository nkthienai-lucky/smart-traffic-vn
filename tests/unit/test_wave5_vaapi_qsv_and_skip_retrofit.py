"""Unit tests verifying Wave 5B cv-edge-sdk v0.6.0 VA-API/QSV and frame-skip retrofit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv_edge_sdk
import pytest

import traffic_vn.runtime.ingest as ingest_mod
import traffic_vn.runtime.multicam as multicam_mod
from traffic_vn.runtime.ingest import (
    SharedCpuMultiSource,
    create_video_source,
    probe_hw_decoders,
)
from traffic_vn.schemas import CameraStreamSpec, MultiCamProfileConfig


def _make_profile(
    tmp_path: Path,
    ingest_kind: str = "ffmpeg_vaapi",
    target_width: int = 640,
    target_height: int = 384,
) -> MultiCamProfileConfig:
    return MultiCamProfileConfig(
        profile_name="wave5_test",
        backend="openvino_cpu",
        ingest_kind=ingest_kind,  # type: ignore[arg-type]
        enable_lpr=False,
        enable_reid_mtmc=False,
        vehicle_model_path="v.xml",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.xml",
        target_width=target_width,
        target_height=target_height,
        db_path=str(tmp_path / "wave5.db"),
        streams=[
            CameraStreamSpec(
                camera_id="cam_01",
                source_uri="s1.mp4",
                camera_config_path="configs/cameras/vid1908_img0578.yaml",
            )
        ],
    )


def test_sdk_v060_version_and_probe_reexport() -> None:
    assert cv_edge_sdk.__version__ == "0.6.0"
    res = probe_hw_decoders(ffmpeg_bin="nonexistent_ffmpeg_bin_wave5")
    assert res["vaapi"] is False
    assert res["qsv"] is False


def test_schema_accepts_ffmpeg_vaapi_and_qsv_and_rejects_odd_dims(tmp_path: Path) -> None:
    p_vaapi = _make_profile(tmp_path, ingest_kind="ffmpeg_vaapi")
    p_qsv = _make_profile(tmp_path, ingest_kind="ffmpeg_qsv")
    assert p_vaapi.ingest_kind == "ffmpeg_vaapi"
    assert p_qsv.ingest_kind == "ffmpeg_qsv"

    with pytest.raises(ValueError, match="even"):
        _make_profile(tmp_path, ingest_kind="ffmpeg_vaapi", target_width=641)
    with pytest.raises(ValueError, match="even"):
        _make_profile(tmp_path, ingest_kind="ffmpeg_qsv", target_height=385)


def test_create_video_source_maps_vaapi_qsv_and_forwards_skip_decode_fps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    class _FakeFFmpegCpuVideoSource:
        def __init__(self, source: Any, **kwargs: Any) -> None:
            captured.append({"source": source, **kwargs})

    monkeypatch.setattr(ingest_mod, "FFmpegCpuVideoSource", _FakeFFmpegCpuVideoSource)

    create_video_source(
        "rtsp://cam1",
        ingest_kind="ffmpeg_vaapi",
        target_width=640,
        target_height=384,
        vaapi_device="/dev/dri/renderD129",
        skip_frame_noref=True,
        decode_fps=15.0,
    )
    create_video_source(
        "rtsp://cam2",
        ingest_kind="ffmpeg_qsv",
        target_width=512,
        target_height=320,
        skip_frame_noref=False,
        decode_fps=10.0,
    )
    create_video_source(
        "rtsp://cam3",
        ingest_kind="ffmpeg_cpu",
        hwaccel="auto",
        skip_frame_noref=True,
    )
    create_video_source(
        "rtsp://cam4",
        ingest_kind="ffmpeg_vaapi",
        hwaccel="auto",
    )
    create_video_source(
        "rtsp://cam5",
        ingest_kind="ffmpeg_qsv",
        hwaccel="none",
    )

    assert captured[0]["hwaccel"] == "vaapi"
    assert captured[0]["vaapi_device"] == "/dev/dri/renderD129"
    assert captured[0]["skip_frame_noref"] is True
    assert captured[0]["decode_fps"] == 15.0

    assert captured[1]["hwaccel"] == "qsv"
    assert captured[1]["skip_frame_noref"] is False
    assert captured[1]["decode_fps"] == 10.0

    assert captured[2]["hwaccel"] == "auto"
    assert captured[2]["skip_frame_noref"] is True
    assert captured[3]["hwaccel"] == "auto"
    assert captured[4]["hwaccel"] == "none"


def test_shared_cpu_multi_source_forwards_wave5_kwargs_and_active_hwaccel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_init: dict[str, Any] = {}

    class _FakeSdkMulti:
        def __init__(self, streams: Any, **kwargs: Any) -> None:
            seen_init["streams"] = list(streams)
            seen_init["kwargs"] = kwargs
            self.width_by_cam = {"cam_01": (640, 384)}
            self.width = 640
            self.height = 384
            self.fps = 30.0
            self.fps_by_cam = {"cam_01": 30.0}
            self.active_hwaccel = "none"

        def open(self) -> None:
            return None

        def read_tick(self, max_wait_ms: float = 5.0) -> Any:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setattr(ingest_mod, "SdkSharedCpuFFmpegMultiSource", _FakeSdkMulti)

    multi = SharedCpuMultiSource(
        [("cam_01", "clip.mp4")],
        target_width=640,
        target_height=384,
        skip_frame_noref=True,
        hwaccel="vaapi",
        vaapi_device="/dev/dri/renderD128",
        decode_fps=12.5,
    )
    assert seen_init["kwargs"]["hwaccel"] == "vaapi"
    assert seen_init["kwargs"]["vaapi_device"] == "/dev/dri/renderD128"
    assert seen_init["kwargs"]["skip_frame_noref"] is True
    assert seen_init["kwargs"]["decode_fps"] == 12.5
    assert multi.active_hwaccel == "none"
    assert multi.fps_by_cam["cam_01"] == pytest.approx(12.5)
    multi.close()


def test_shared_cpu_multi_source_respects_decode_fps_over_container_fps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cv2

    class _FakeSdkMulti:
        def __init__(self, streams: Any, **kwargs: Any) -> None:
            self.width = 640
            self.height = 384
            self.fps = 10.0
            self.active_hwaccel = "none"

        def open(self) -> None:
            return None

        def close(self) -> None:
            return None

    class _FakeCap:
        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FPS:
                return 30.0
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 300.0
            return 0.0

        def release(self) -> None:
            return None

    monkeypatch.setattr(ingest_mod, "SdkSharedCpuFFmpegMultiSource", _FakeSdkMulti)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _uri: _FakeCap())

    multi = SharedCpuMultiSource(
        [("cam_01", "clip.mp4")],
        decode_fps=10.0,
    )
    assert multi.fps_by_cam["cam_01"] == pytest.approx(10.0)
    assert multi._dur_by_cam["cam_01"] == pytest.approx(10.0)
    multi.close()


def test_run_multicam_edge_pipeline_wires_vaapi_qsv_into_shared_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen_multi_kwargs: list[dict[str, Any]] = []

    class _FakeSharedMulti:
        def __init__(self, streams: Any, **kwargs: Any) -> None:
            seen_multi_kwargs.append(kwargs)
            self.width_by_cam = {"cam_01": (640, 384)}
            self.fps_by_cam = {"cam_01": 30.0}

        def read_tick_with_clip(self) -> Any:
            return None

        def read_batch(self) -> Any:
            return None

        def close(self) -> None:
            return None

    class _FakeOrch:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.close_called = False

        def process_shared_tick(self, *args: Any, **kwargs: Any) -> None:
            return None

        def close(self) -> dict[str, Any]:
            self.close_called = True
            return {"total_frames_processed": 0}

    monkeypatch.setattr(ingest_mod, "SharedCpuMultiSource", _FakeSharedMulti)
    monkeypatch.setattr(multicam_mod, "MultiCamEdgeOrchestrator", _FakeOrch)

    p_vaapi = _make_profile(tmp_path, ingest_kind="ffmpeg_vaapi")
    multicam_mod.run_multicam_edge_pipeline(
        p_vaapi,
        max_frames=1,
        skip_frame_noref=True,
        vaapi_device="/dev/dri/renderD129",
        decode_fps=15.0,
        disable_local_store=True,
    )
    assert seen_multi_kwargs[-1]["hwaccel"] == "vaapi"
    assert seen_multi_kwargs[-1]["vaapi_device"] == "/dev/dri/renderD129"
    assert seen_multi_kwargs[-1]["skip_frame_noref"] is True
    assert seen_multi_kwargs[-1]["decode_fps"] == 15.0

    p_qsv = _make_profile(tmp_path, ingest_kind="ffmpeg_qsv")
    multicam_mod.run_multicam_edge_pipeline(
        p_qsv,
        max_frames=1,
        hwaccel="auto",
        skip_frame_noref=False,
        disable_local_store=True,
    )
    assert seen_multi_kwargs[-1]["hwaccel"] == "auto"
    assert seen_multi_kwargs[-1]["skip_frame_noref"] is False
