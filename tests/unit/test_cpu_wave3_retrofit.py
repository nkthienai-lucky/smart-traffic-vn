"""Unit tests verifying CPU Wave 3 scheduling, thread bounding, and overlay/cache retrofits."""

from __future__ import annotations

import os
import threading
import time
from typing import Any
from unittest.mock import MagicMock, patch

import cv2
import numpy as np


def _make_bare_orch() -> Any:
    from traffic_vn.runtime.multicam import MultiCamEdgeOrchestrator

    orch = MultiCamEdgeOrchestrator.__new__(MultiCamEdgeOrchestrator)
    orch._profile = MagicMock(
        detect_stride=1,
        profile_name="p",
        backend="openvino_cpu",
        telemetry_interval_frames=30,
    )
    orch._stagger_detect = False
    orch._cam_detect_phase = {}
    orch._gpu_motion_gate = None
    orch._cpu_motion_gate = None
    orch._cam_order = ["cam0"]
    orch._last_frame_idx_by_cam = {}
    orch._motion_skipped_by_cam = {"cam0": 0}
    orch._rust_cam_index = {"cam0": 0}
    orch._reid_extract_stride = 1
    orch._detector_runs = 0
    orch._analytics_on_detect_only = False
    orch._multi_hub = None
    orch._overlay_callback = MagicMock()
    orch._skip_hud_when_idle = False
    orch._hud_publish_stride = 1
    orch.reid_embedder = None
    orch.store = None
    orch._external_mtmc_callback = None
    orch._total_violations_by_cam = {"cam0": 0}
    orch._last_analytics_by_cam = {}
    orch._latest_flows = {"cam0": {"line_a": {"in": {"car": 2}}}}
    orch._flows_dirty = True
    orch._cached_merged_flows = {}
    orch._async_reid = False
    orch._reid_thread = None
    orch._track_global_ids = {"cam0": {7: "g_7"}}
    orch._global_id_lock = threading.Lock()
    orch._frame_wh = {"cam0": (640, 384)}
    orch._cam_lines_overlay = {}
    orch._last_overlay_cam_by_cam = {}
    orch._last_snap_by_cam = {}
    orch._last_tel_dump = {}
    orch._batch_latencies_ms = []
    orch._wall_batch_latencies_ms = []
    orch._last_batch_wall_ts = None
    orch._batches_processed = 0
    orch._total_frames_processed = 0
    orch._confirmed_plates = {}
    orch._plate_state_lock = threading.Lock()
    orch.detector = MagicMock()
    orch.detector.predict_batch_packed.return_value = (
        np.zeros((0, 5), dtype=np.float32),
        np.zeros((0,), dtype=np.int64),
        [0, 0],
    )
    orch._trackers = {"cam0": MagicMock()}
    orch._analytics = {"cam0": MagicMock()}
    return orch


def test_sharded_multicam_cpu_defaults_and_nvdec_guard(tmp_path: Any) -> None:
    """CPU backends default num_shards=1 and shared_nvdec requires ingest_kind == 'nvdec'."""
    from traffic_vn.runtime.sharded_multicam import (
        ShardedLiveCoordinator,
        run_sharded_multicam_pipeline,
    )
    from traffic_vn.schemas import CameraStreamSpec, MultiCamProfileConfig

    streams = [
        CameraStreamSpec(
            camera_id=f"c{i}",
            source_uri="dummy.mp4",
            camera_config_path="configs/cameras/vid1908_img0578.yaml",
        )
        for i in range(4)
    ]
    prof = MultiCamProfileConfig(
        profile_name="cpu-test",
        backend="openvino_cpu",
        ingest_kind="ffmpeg_cpu",
        enable_lpr=False,
        vehicle_model_path="m.xml",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.onnx",
        streams=streams,
        db_path=str(tmp_path / "test.db"),
    )

    coord = ShardedLiveCoordinator(prof, multi_hub=MagicMock())
    assert len(coord._shard_profiles) == 1

    captured_kwargs: list[dict[str, Any]] = []

    def _fake_pipe(cfg: Any, **kwargs: Any) -> dict[str, Any]:
        del cfg
        captured_kwargs.append(kwargs)
        return {"total_frames_processed": 2, "wall_sec": 0.1, "wall_aggregate_fps": 20.0}

    with (
        patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        patch(
            "traffic_vn.runtime.sharded_multicam.run_multicam_edge_pipeline",
            side_effect=_fake_pipe,
        ),
    ):
        res = run_sharded_multicam_pipeline(prof, max_frames=2)

    assert res["num_shards"] == 1
    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["shared_nvdec"] is False
    assert captured_kwargs[0]["shared_cpu_ffmpeg"] is True


def test_get_merged_flows_dirty_cache() -> None:
    """_get_merged_flows caches totals until _flows_dirty is set."""
    orch = _make_bare_orch()
    with patch(
        "traffic_vn.runtime.multicam._merge_flow_totals",
        return_value={"line_a": {"in": {"car": 2}}},
    ) as mock_merge:
        first = orch._get_merged_flows()
        second = orch._get_merged_flows()
        assert first == {"line_a": {"in": {"car": 2}}}
        assert second == first
        assert mock_merge.call_count == 1

        orch._flows_dirty = True
        orch._get_merged_flows()
        assert mock_merge.call_count == 2


def test_should_build_overlay_headless_and_active() -> None:
    """_should_build_overlay returns False only when both hub and callback are None."""
    orch = _make_bare_orch()
    orch._overlay_callback = None
    orch._multi_hub = None
    assert orch._should_build_overlay(["cam0"]) is False

    orch._multi_hub = MagicMock()
    assert orch._should_build_overlay(["cam0"]) is True

    orch._multi_hub = None
    orch._overlay_callback = MagicMock()
    assert orch._should_build_overlay(["cam0"]) is True


def test_process_batch_rust_reuses_ov_world_coords_for_reid() -> None:
    """_process_batch_rust reuses ov_f32 world coords & ov_usable instead of evaluate_point."""
    orch = _make_bare_orch()
    orch.reid_embedder = MagicMock()
    orch._track_start_ms = {}
    orch._pending_mtmc_obs = {}
    orch.associator = None
    orch._external_mtmc_callback = None
    orch._confirmed_plate_count = MagicMock(return_value=0)
    orch._analytics["cam0"].projector = MagicMock()

    ov_i64 = np.array([[7, 2, 10, 20, 50, 80, -1]], dtype=np.int64)
    ov_f32 = np.array([[1.0, -0.5, 12.5, 34.0]], dtype=np.float32)
    ov_usable = np.array([True], dtype=bool)
    reid_rows = [(7, (10.0, 20.0, 50.0, 80.0), 0.9, 2, 3, 0)]

    rust_engine = MagicMock()
    rust_engine.step_batch_packed_arrays.return_value = (
        [1],
        ov_i64,
        ov_f32,
        ov_usable,
        [0, 1],
        [[]],
        [[]],
        [reid_rows],
    )
    orch._rust_engine = rust_engine

    with patch.object(orch, "_run_reid_mtmc_step") as mock_reid:
        frame = np.zeros((384, 640, 3), dtype=np.uint8)
        orch._process_batch_rust(
            {"cam0": (frame, 0, 0)},
            cam_ids=["cam0"],
            clip_time_by_cam=None,
            ready_event=None,
            t0=time.perf_counter(),
        )

    orch._analytics["cam0"].projector.evaluate_point.assert_not_called()
    assert mock_reid.call_count == 1
    passed_ana = mock_reid.call_args[0][3]["cam0"]
    assert 7 in passed_ana.speeds
    assert passed_ana.speeds[7].world_xy_m == (12.5, 34.0)
    assert passed_ana.speeds[7].in_speed_roi is True


def test_cpu_thread_env_and_monotonic_prefetch_drop(tmp_path: Any) -> None:
    """run_multicam_edge_pipeline caps OpenCV/FFmpeg threads and keeps fi monotonic on drops."""
    from traffic_vn.runtime.multicam import run_multicam_edge_pipeline
    from traffic_vn.schemas import CameraStreamSpec, MultiCamProfileConfig

    prof = MultiCamProfileConfig(
        profile_name="cpu-pipe",
        backend="openvino_cpu",
        ingest_kind="opencv",
        enable_lpr=False,
        vehicle_model_path="m.xml",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.onnx",
        streams=[
            CameraStreamSpec(
                camera_id="cam0",
                source_uri="dummy.mp4",
                camera_config_path="configs/cameras/vid1908_img0578.yaml",
            )
        ],
        db_path=str(tmp_path / "pipe.db"),
    )

    class _FakeVf:
        def __init__(self, frame_idx: int) -> None:
            self.frame_idx = frame_idx
            self.frame_bgr = np.zeros((32, 32, 3), dtype=np.uint8)

    class _FakeSrc:
        width = 32
        height = 32
        fps = 25.0

        def __iter__(self) -> Any:
            yield _FakeVf(0)
            yield _FakeVf(3)
            yield _FakeVf(5)
            yield _FakeVf(0)
            yield _FakeVf(2)

        def close(self) -> None:
            return None

    seen_batches: list[dict[str, tuple[Any, int, int]]] = []
    fake_orch = MagicMock()
    fake_orch.process_batch.side_effect = lambda b: seen_batches.append(dict(b))
    fake_orch.close.return_value = {"total_frames_processed": 5}

    prev_opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|timeout;5000000|threads;8"
    try:
        with (
            patch.object(cv2, "setNumThreads") as mock_cv_threads,
            patch("traffic_vn.runtime.ingest.create_video_source", return_value=_FakeSrc()),
            patch(
                "traffic_vn.runtime.multicam.MultiCamEdgeOrchestrator",
                return_value=fake_orch,
            ) as mock_orch_cls,
        ):
            run_multicam_edge_pipeline(
                prof,
                prefetch_ingest=True,
                drop_oldest_ingest=False,
                max_frames=5,
                rust_num_threads=3,
                disable_local_store=True,
            )
        mock_cv_threads.assert_called_with(1)
        ff_opts = os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]
        assert "rtsp_transport;tcp" in ff_opts
        assert "timeout;5000000" in ff_opts
        assert ff_opts.split("|")[-1] == "threads;1"
        assert "threads;8" not in ff_opts
        assert mock_orch_cls.call_args.kwargs["rust_num_threads"] == 3
        fis = [b["cam0"][1] for b in seen_batches]
        assert fis == [0, 3, 5, 6, 8]
    finally:
        if prev_opts is None:
            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
        else:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = prev_opts
