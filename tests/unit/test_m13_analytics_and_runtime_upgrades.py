"""Regression unit tests for Milestone M13 analytics, WAL concurrency, and runtime upgrades."""

from __future__ import annotations

import asyncio
import math
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from traffic_vn.analytics.homography import HomographyProjector
from traffic_vn.analytics.pipeline import TrafficAnalyticsEngine
from traffic_vn.analytics.speed import SlidingWindowSpeedEstimator
from traffic_vn.analytics.violations import ViolationFSM
from traffic_vn.api.app import create_app
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
from traffic_vn.reid.embedder import NanoReIDEmbedder
from traffic_vn.runtime import pipeline as pipeline_mod
from traffic_vn.runtime.multicam import MultiCamEdgeOrchestrator, MultiCamFrameHub
from traffic_vn.runtime.pipeline import EdgeTrafficPipeline, LiveFrameHub
from traffic_vn.runtime.storage import SQLiteEventStore
from traffic_vn.schemas import (
    CameraCalibrationConfig,
    CameraStreamSpec,
    EdgeProfileConfig,
    FlowCountEvent,
    HomographyCorrespondence,
    LaneZoneConfig,
    MotionGateConfig,
    MtmcConfig,
    MultiCamProfileConfig,
    NoStopZoneConfig,
    SpeedConfig,
    SpeedSample,
    TelemetrySnapshot,
    TrackPlateState,
    TrackState,
    ViolationRulesConfig,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CAM_A_YAML = str(_REPO_ROOT / "configs" / "cameras" / "vid1908_img0578.yaml")
_CAM_B_YAML = str(_REPO_ROOT / "configs" / "cameras" / "vid1908_img0577.yaml")


def _topdown_cfg(*, dwell_sec: float = 1.0) -> CameraCalibrationConfig:
    return CameraCalibrationConfig(
        camera_id="m13_topdown",
        calibration_mode="synthetic_gt",
        reference_width=1000,
        reference_height=1000,
        correspondences=[
            HomographyCorrespondence(image_norm=(0.0, 1.0), world_m=(0.0, 0.0)),
            HomographyCorrespondence(image_norm=(1.0, 1.0), world_m=(10.0, 0.0)),
            HomographyCorrespondence(image_norm=(0.0, 0.0), world_m=(0.0, 10.0)),
            HomographyCorrespondence(image_norm=(1.0, 0.0), world_m=(10.0, 10.0)),
        ],
        speed_roi_norm=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        speed=SpeedConfig(
            window_sec=1.2,
            min_window_sec=0.4,
            min_samples=4,
            min_pair_dt_sec=0.15,
            max_meters_per_pixel=0.50,
            max_plausible_kmh=140.0,
        ),
        violations=ViolationRulesConfig(
            wrong_way_min_angle_deg=135.0,
            wrong_way_min_frames=4,
            wrong_way_min_dist_m=2.0,
            wrong_way_window_sec=5.0,
            illegal_stop_max_kmh=2.0,
            illegal_stop_max_drift_m=0.8,
            illegal_stop_min_frames=4,
            suspect_grace_misses=1,
            resolve_grace_frames=3,
        ),
        lane_zones=[
            LaneZoneConfig(
                zone_id="lane_up",
                polygon_norm=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
                allowed_classes=(0, 1, 2, 3, 4),
                allowed_direction_world=(0.0, 1.0),
                speed_limit_kmh=60.0,
            )
        ],
        no_stop_zones=[
            NoStopZoneConfig(
                zone_id="ns_zone",
                polygon_norm=[(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)],
                applicable_classes=(1, 2, 3),
                dwell_threshold_sec=dwell_sec,
            )
        ],
    )


def _trk(
    tid: int,
    *,
    cx: float,
    bottom_y: float,
    frame_idx: int,
    ts_ms: int,
    class_id: int = 1,
) -> TrackState:
    return TrackState(
        track_id=tid,
        frame_idx=frame_idx,
        ts_ms=ts_ms,
        xyxy=(cx - 15.0, max(0.0, bottom_y - 30.0), cx + 15.0, bottom_y),
        conf=0.9,
        class_id=class_id,  # type: ignore[arg-type]
        age_frames=frame_idx + 1,
        time_since_update=0,
    )


def test_violation_fsm_excludes_far_field_and_warmup_stop_latching() -> None:
    cfg = _topdown_cfg(dwell_sec=0.6)
    proj = HomographyProjector(cfg, frame_width=1000, frame_height=1000)
    fsm = ViolationFSM(proj, cfg, frame_width=1000, frame_height=1000)

    # 1. Warmup frames (speed_kmh=None) inside no_stop_zone must NOT latch anchor_world_xy.
    for f in range(3):
        ts = f * 200
        tr = _trk(1, cx=500.0, bottom_y=500.0, frame_idx=f, ts_ms=ts)
        sp = SpeedSample(
            track_id=1,
            frame_idx=f,
            ts_ms=ts,
            world_xy_m=(5.0, 5.0),
            meters_per_pixel=0.01,
            in_speed_roi=True,
            speed_kmh=None,
            rejected_reason="insufficient_window",
        )
        _, _, states = fsm.update([tr], {1: sp}, None, frame_idx=f, ts_ms=ts)
        assert states == {}
        assert fsm._entries[(1, "ILLEGAL_STOP", "ns_zone")].anchor_world_xy is None

    # 2. Far-field / behind-horizon samples with extreme world coords must not enter trajectory
    #    or trigger WRONG_WAY or latch/reset stop anchors.
    for idx, reason in enumerate(
        ["far_field_jacobian", "behind_horizon", "far_field_jacobian", "far_field_jacobian"]
    ):
        f = 3 + idx
        ts = f * 200
        tr = _trk(1, cx=500.0, bottom_y=500.0, frame_idx=f, ts_ms=ts)
        sp = SpeedSample(
            track_id=1,
            frame_idx=f,
            ts_ms=ts,
            world_xy_m=(5.0, -50.0 * (idx + 1)) if reason == "far_field_jacobian" else None,
            meters_per_pixel=2.0 if reason == "far_field_jacobian" else None,
            in_speed_roi=True,
            speed_kmh=None,
            rejected_reason=reason,  # type: ignore[arg-type]
        )
        ev, _, states = fsm.update([tr], {1: sp}, None, frame_idx=f, ts_ms=ts)
        assert ev == []
        assert states == {}
        assert fsm._entries[(1, "ILLEGAL_STOP", "ns_zone")].anchor_world_xy is None
        assert len(fsm._world_trajectories[1]) == 3

    # Fresh track with only far_field_jacobian / behind_horizon must not create a trajectory at all.
    tr2 = _trk(2, cx=500.0, bottom_y=500.0, frame_idx=10, ts_ms=2000)
    sp2 = SpeedSample(
        track_id=2,
        frame_idx=10,
        ts_ms=2000,
        world_xy_m=(5.0, -200.0),
        meters_per_pixel=2.5,
        in_speed_roi=True,
        speed_kmh=None,
        rejected_reason="far_field_jacobian",
    )
    ev2, _, states2 = fsm.update([tr2], {2: sp2}, None, frame_idx=10, ts_ms=2000)
    assert ev2 == []
    assert states2 == {}
    assert 2 not in fsm._world_trajectories

    # Already-latched stop anchor must not be overwritten/reset by a far_field_jacobian sample.
    tr3_ok = _trk(3, cx=500.0, bottom_y=500.0, frame_idx=0, ts_ms=0)
    sp3_ok = SpeedSample(
        track_id=3,
        frame_idx=0,
        ts_ms=0,
        world_xy_m=(5.0, 5.0),
        meters_per_pixel=0.01,
        in_speed_roi=True,
        speed_kmh=0.0,
    )
    fsm.update([tr3_ok], {3: sp3_ok}, None, frame_idx=0, ts_ms=0)
    assert fsm._entries[(3, "ILLEGAL_STOP", "ns_zone")].anchor_world_xy == (5.0, 5.0)
    sp3_far = SpeedSample(
        track_id=3,
        frame_idx=1,
        ts_ms=200,
        world_xy_m=(5.0, 99.0),
        meters_per_pixel=2.5,
        in_speed_roi=True,
        speed_kmh=None,
        rejected_reason="far_field_jacobian",
    )
    fsm.update([tr3_ok], {3: sp3_far}, None, frame_idx=1, ts_ms=200)
    assert fsm._entries[(3, "ILLEGAL_STOP", "ns_zone")].anchor_world_xy == (5.0, 5.0)


def test_wrong_way_outlier_spike_immunity_and_true_positive() -> None:
    cfg = _topdown_cfg()
    proj = HomographyProjector(cfg, frame_width=1000, frame_height=1000)
    fsm = ViolationFSM(proj, cfg, frame_width=1000, frame_height=1000)

    # Track 10 drives legally (+Y upward: y_px decreases) with 1 noisy far-backward spike at frame 3
    # and another at frame 7 -> must NEVER emit WRONG_WAY.
    y_px_legal = [900.0, 860.0, 820.0, 990.0, 780.0, 740.0, 700.0, 980.0, 660.0, 620.0]
    for f, y_px in enumerate(y_px_legal):
        ts = f * 150
        tr = _trk(10, cx=500.0, bottom_y=y_px, frame_idx=f, ts_ms=ts)
        wxy = proj.pixel_to_world(500.0, y_px)
        sp = SpeedSample(
            track_id=10,
            frame_idx=f,
            ts_ms=ts,
            world_xy_m=wxy,
            meters_per_pixel=0.01,
            in_speed_roi=True,
            speed_kmh=20.0,
        )
        ev, _, _ = fsm.update([tr], {10: sp}, None, frame_idx=f, ts_ms=ts)
        assert [e for e in ev if e.violation_type == "WRONG_WAY"] == []

    # Track 20 moves wrong-way (-Y downward: y_px increases) with 1 mid-window spike -> detects.
    y_px_wrong = [100.0, 160.0, 220.0, 280.0, 340.0, 400.0, 50.0, 460.0, 520.0, 580.0, 640.0]
    ww_events = []
    for f, y_px in enumerate(y_px_wrong):
        ts = f * 150
        tr = _trk(20, cx=500.0, bottom_y=y_px, frame_idx=f, ts_ms=ts)
        wxy = proj.pixel_to_world(500.0, y_px)
        sp = SpeedSample(
            track_id=20,
            frame_idx=f,
            ts_ms=ts,
            world_xy_m=wxy,
            meters_per_pixel=0.01,
            in_speed_roi=True,
            speed_kmh=20.0,
        )
        ev, _, _ = fsm.update([tr], {20: sp}, None, frame_idx=f, ts_ms=ts)
        ww_events.extend([e for e in ev if e.violation_type == "WRONG_WAY"])
    assert len(ww_events) == 1


def test_late_plate_update_preserved_after_violation_resolved() -> None:
    cfg = _topdown_cfg()
    engine = TrafficAnalyticsEngine(cfg, frame_width=1000, frame_height=1000)

    confirmed = []
    # Drive wrong-way (-Y) for 9 frames to confirm WRONG_WAY without plate.
    for f in range(9):
        ts = f * 150
        res = engine.process_frame(
            [_trk(7, cx=500.0, bottom_y=150.0 + f * 60.0, frame_idx=f, ts_ms=ts)],
            frame_idx=f,
            ts_ms=ts,
        )
        confirmed.extend(res.new_violations)
    assert len(confirmed) == 1
    assert confirmed[0].plate_text is None
    event_id = confirmed[0].event_id

    # Drive legally (+Y) until FSM transitions CONFIRMED -> RESOLVED before LPR confirms.
    resolved_seen = False
    for f in range(9, 24):
        ts = f * 150
        res = engine.process_frame(
            [_trk(7, cx=500.0, bottom_y=700.0 - (f - 9) * 60.0, frame_idx=f, ts_ms=ts)],
            frame_idx=f,
            ts_ms=ts,
        )
        if res.active_fsm_states.get("t7:WRONG_WAY:lane_up") == "RESOLVED":
            resolved_seen = True
            break
    assert resolved_seen

    # Now LPR confirms plate while track 7 is still active -> ViolationPlateUpdate MUST still emit!
    late_res = engine.process_frame(
        [_trk(7, cx=500.0, bottom_y=200.0, frame_idx=25, ts_ms=25 * 150)],
        plate_states={
            7: TrackPlateState(
                track_id=7,
                status="CONFIRMED",
                plate_text="30H77777",
                conf=0.96,
                locked=True,
            )
        },
        frame_idx=25,
        ts_ms=25 * 150,
    )
    assert len(late_res.plate_updates) == 1
    assert late_res.plate_updates[0].event_id == event_id
    assert late_res.plate_updates[0].plate_text == "30H77777"

    # Once track goes stale and prunes, internal resolved map is also cleared cleanly.
    engine.process_frame([], frame_idx=100, ts_ms=10_000)
    assert engine.violation_fsm.active_track_buffer_count() == 0
    assert engine.violation_fsm._resolved_awaiting_plate == {}


def test_speed_estimator_curved_turn_rotation_invariance() -> None:
    cfg = _topdown_cfg()
    proj = HomographyProjector(cfg, frame_width=1000, frame_height=1000)
    estimator = SlidingWindowSpeedEstimator(proj, cfg.speed)

    # Quarter-circle + beyond (~135 deg arc) at constant 10.0 m/s = 36.0 km/h (radius 3.5m).
    # Component-wise median(vx), median(vy) would underestimate by ~30-50%, whereas hypot(vx, vy)
    # median stays accurate within < 1.5 km/h.
    true_kmh = 36.0
    speed_mps = true_kmh / 3.6
    radius = 3.5
    cx_m, cy_m = 5.0, 5.0
    measured: list[float] = []
    for f in range(15):
        t_s = f * 0.08
        theta = (speed_mps * t_s) / radius
        wx = cx_m + radius * math.cos(theta)
        wy = cy_m + radius * math.sin(theta)
        u_px = wx * 100.0
        v_px = (10.0 - wy) * 100.0
        sample = estimator.update(
            _trk(3, cx=u_px, bottom_y=v_px, frame_idx=f, ts_ms=int(t_s * 1000))
        )
        if sample.speed_kmh is not None:
            measured.append(sample.speed_kmh)

    assert len(measured) >= 6
    assert abs(float(np.median(measured)) - true_kmh) < 1.5


def test_sqlite_event_store_dedicated_read_conn_query_only_and_concurrency(tmp_path: Path) -> None:
    db_path = tmp_path / "wal_concurrent.db"
    store = SQLiteEventStore(db_path)
    try:
        assert store._read_conn is not store._write_conn
        assert store._read_lock is not store._lock
        assert store.query_journal_mode().lower() == "wal"

        q_only = store._read_conn.execute("PRAGMA query_only;").fetchone()
        assert q_only is not None and int(q_only[0]) == 1

        with pytest.raises(sqlite3.OperationalError):
            store._read_conn.execute(
                "INSERT INTO flow_events("
                "camera_id, line_id, direction, track_id, class_id, "
                "class_name, frame_idx, ts_ms, footpoint_x, footpoint_y"
                ") VALUES ('c', 'l', 'in', 1, 1, 'car', 0, 0, 1.0, 2.0)"
            )

        # Concurrent writer and reader threads
        errors: list[BaseException] = []

        def _writer() -> None:
            try:
                for i in range(40):
                    store.record_flow_events(
                        [
                            FlowCountEvent(
                                camera_id="c1",
                                line_id="l1",
                                direction="in",
                                track_id=i + 1,
                                class_id=1,
                                class_name="car",
                                frame_idx=i,
                                ts_ms=i * 33,
                                footpoint_px=(100.0, 200.0),
                            )
                        ]
                    )
            except BaseException as exc:  # pragma: no cover - defensive
                errors.append(exc)

        def _reader() -> None:
            try:
                for _ in range(40):
                    _ = store.query_flow(limit=10)
                    _ = store.count_table("flow_events")
            except BaseException as exc:  # pragma: no cover - defensive
                errors.append(exc)

        tw = threading.Thread(target=_writer)
        tr = threading.Thread(target=_reader)
        tw.start()
        tr.start()
        tw.join()
        tr.join()
        assert errors == []
        assert store.count_table("flow_events") == 40
    finally:
        store.close()

    # :memory: fallback works cleanly too
    mem_store = SQLiteEventStore(":memory:")
    try:
        assert mem_store._read_conn is mem_store._write_conn
        assert mem_store.row_counts()["flow_events"] == 0
    finally:
        mem_store.close()


class _FakeDetRunner:
    backend_name = "fake_cpu"
    input_name = "images"
    output_name = "output0"
    input_shape = (None, 3, 480, 832)
    output_shape = (None, 10, 8400)
    param_count = 1_000_000

    def __init__(self) -> None:
        self.emit = True

    def infer(self, batch: np.ndarray) -> np.ndarray:
        b = int(batch.shape[0])
        out = np.zeros((b, 10, 8400), dtype=np.float32)
        if self.emit:
            for i in range(b):
                out[i, 0, 0] = 416.0
                out[i, 1, 0] = 280.0
                out[i, 2, 0] = 160.0
                out[i, 3, 0] = 120.0
                out[i, 5, 0] = 0.92
        return out


class _FakeReidRunner:
    backend_name = "fake_cpu"
    input_name = "images"
    output_name = "embedding"
    input_shape = (None, 3, 256, 192)
    output_shape = (None, 512)
    param_count = 1_000_000

    def infer(self, batch: np.ndarray) -> np.ndarray:
        vec = np.ones((int(batch.shape[0]), 512), dtype=np.float32)
        vec /= np.linalg.norm(vec, axis=1, keepdims=True)
        return vec


def _textured_frame(val: int = 120) -> np.ndarray:
    fr = np.full((720, 1280, 3), val, dtype=np.uint8)
    fr[220:340, 560:720] = 210
    fr[240:300:4, 580:700] = 20
    return fr


def _viewers_active(hub: LiveFrameHub | MultiCamFrameHub) -> bool:
    return hub.has_viewers


def test_idle_viewer_skip_hud_and_api_viewer_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Single-cam EdgeTrafficPipeline with skip_hud_when_idle=True
    hub = LiveFrameHub()
    assert not _viewers_active(hub)
    hub.remove_viewer()
    assert not _viewers_active(hub)

    encode_calls = 0
    orig_encode = pipeline_mod.encode_hud_jpeg

    def _spy_encode(*args: Any, **kwargs: Any) -> Any:
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(pipeline_mod, "encode_hud_jpeg", _spy_encode)

    profile = EdgeProfileConfig(
        profile_name="m13_idle_test",
        backend="onnx_cpu",
        ingest_kind="opencv",
        enable_lpr=False,
        motion_gate=MotionGateConfig(enabled=False),
        camera_config_path=_CAM_A_YAML,
        vehicle_model_path="v.onnx",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        db_path=str(tmp_path / "pipe.db"),
    )
    det_runner = _FakeDetRunner()
    fake_det = OnnxNanoDetector(
        runner=det_runner, imgsz=(480, 832), conf_floor=0.20, class_mode="canonical"
    )
    monkeypatch.setattr(pipeline_mod, "create_tensor_runner", lambda *a, **k: det_runner)
    monkeypatch.setattr(pipeline_mod, "OnnxNanoDetector", lambda *a, **k: fake_det)

    pipe = EdgeTrafficPipeline(
        profile,
        frame_width=1280,
        frame_height=720,
        hub=hub,
        encode_hud_jpeg=True,
        skip_hud_when_idle=True,
    )
    try:
        fr = _textured_frame()
        pipe.process_frame(fr, frame_idx=0, ts_ms=0)
        pipe.process_frame(fr, frame_idx=1, ts_ms=33)
        assert encode_calls == 0
        _, snap_idle = hub.snapshot(include_frame=True)
        assert snap_idle["telemetry"] is not None
        assert snap_idle["frame_jpeg_b64"] is None

        # Adding viewer immediately enables HUD + JPEG encoding
        hub.add_viewer()
        assert _viewers_active(hub)
        pipe.process_frame(fr, frame_idx=2, ts_ms=66)
        assert encode_calls == 1
        _, snap_no_frame = hub.snapshot(include_frame=False)
        assert snap_no_frame["frame_jpeg_b64"] is None
        _, snap_with_frame = hub.snapshot(include_frame=True)
        assert isinstance(snap_with_frame["frame_jpeg_b64"], str)
        assert len(snap_with_frame["frame_jpeg_b64"]) > 10
        hub.remove_viewer()
        assert not _viewers_active(hub)
    finally:
        pipe.close()

    # 2. FastAPI /ws/live and MJPEG routes register/unregister viewers + offload initial DB queries
    store = SQLiteEventStore(tmp_path / "api_viewers.db")
    try:
        snap_t = TelemetrySnapshot(
            ts_iso=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            profile_name="m13_api",
            backend="onnx_cpu",
            camera_id="cam_a",
            frame_idx=3,
            detector_runs=1,
            motion_skipped_frames=0,
            effective_fps=30.0,
            latency_p95_ms=5.0,
            active_tracks=1,
            confirmed_plates=0,
            total_violations=0,
            peak_vram_mb=0.0,
            peak_rss_mb=100.0,
        )
        store.record_telemetry(snap_t)
        fresh_hub = LiveFrameHub()
        to_thread_calls: list[str] = []
        orig_to_thread = asyncio.to_thread

        async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
            to_thread_calls.append(getattr(func, "__name__", str(func)))
            return await orig_to_thread(func, *args, **kwargs)

        monkeypatch.setattr(asyncio, "to_thread", _spy_to_thread)

        app = create_app(store, hub=fresh_hub, camera_id="cam_a", ws_poll_interval_sec=0.02)
        client = TestClient(app)

        assert not _viewers_active(fresh_hub)
        with client.websocket_connect("/ws/live?include_frame=0") as ws:
            assert _viewers_active(fresh_hub)
            msg = ws.receive_json()
            assert msg["telemetry"]["camera_id"] == "cam_a"
        assert not _viewers_active(fresh_hub)
        assert "query_telemetry" in to_thread_calls
        assert "query_flow" in to_thread_calls

        ok, jpg_buf = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))
        assert ok
        fresh_hub.publish(telemetry=snap_t, flow_totals={}, jpeg_bytes=jpg_buf.tobytes())
        resp = client.get("/api/v1/stream.mjpeg?max_frames=1")
        assert resp.status_code == 200
        assert not _viewers_active(fresh_hub)
    finally:
        store.close()


def test_multicam_idle_hud_heterogeneous_total_frames_and_exit_plate_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    multi_hub = MultiCamFrameHub(["cam_a", "cam_b"])
    assert not _viewers_active(multi_hub)

    mc_encode_calls = 0
    orig_encode = pipeline_mod.encode_hud_jpeg

    def _spy_mc_encode(*args: Any, **kwargs: Any) -> Any:
        nonlocal mc_encode_calls
        mc_encode_calls += 1
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr("traffic_vn.runtime.multicam.encode_hud_jpeg", _spy_mc_encode)

    det_runner = _FakeDetRunner()
    det = OnnxNanoDetector(
        runner=det_runner, imgsz=(480, 832), conf_floor=0.20, class_mode="canonical"
    )
    reid = NanoReIDEmbedder(runner=_FakeReidRunner())

    db_path = tmp_path / "mc.db"
    store = SQLiteEventStore(db_path)
    profile = MultiCamProfileConfig(
        profile_name="m13_mc",
        backend="onnx_cpu",
        ingest_kind="opencv",
        enable_lpr=False,
        async_lpr=False,
        enable_reid_mtmc=True,
        reid_sync_interval_frames=200,
        vehicle_model_path="v.onnx",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.onnx",
        db_path=str(db_path),
        streams=[
            CameraStreamSpec(camera_id="cam_a", source_uri="a.mp4", camera_config_path=_CAM_A_YAML),
            CameraStreamSpec(camera_id="cam_b", source_uri="b.mp4", camera_config_path=_CAM_B_YAML),
        ],
        mtmc=MtmcConfig(use_rust_gallery=False),
    )

    orch = MultiCamEdgeOrchestrator(
        profile,
        frame_wh_by_cam={"cam_a": (1280, 720), "cam_b": (1280, 720)},
        fps_by_cam={"cam_a": 30.0, "cam_b": 30.0},
        store=store,
        multi_hub=multi_hub,
        encode_hud_jpeg=True,
        skip_hud_when_idle=True,
        detector=det,
        reid_embedder=reid,
    )
    try:
        # Install a stub cascade on cam_a that confirms a plate on frames 0..3, then prunes it
        # (returns {}) when tracks becomes empty on exit!
        confirmed_plate = TrackPlateState(
            track_id=1,
            status="CONFIRMED",
            plate_text="30H12345",
            conf=0.95,
            valid_votes=3,
            consensus_ratio=1.0,
            locked=True,
        )

        class _StubCascade:
            def process_frame(
                self, frame_bgr: np.ndarray, tracks: list[TrackState], *, frame_idx: int
            ) -> dict[int, TrackPlateState]:
                del frame_bgr, frame_idx
                if tracks:
                    return {int(tracks[0].track_id): confirmed_plate}
                return {}

            def summary_metrics(self) -> dict[str, Any]:
                return {"enabled": True}

        orch._cascades["cam_a"] = _StubCascade()  # type: ignore[assignment]

        assert orch.associator is not None
        flushed_obs: list[Any] = []
        orig_assoc = orch.associator.associate_batch

        def _spy_assoc(obs_list: Any) -> Any:
            flushed_obs.extend(obs_list)
            return orig_assoc(obs_list)

        monkeypatch.setattr(orch.associator, "associate_batch", _spy_assoc)

        fr = _textured_frame()
        # 2 batches with both cam_a and cam_b (4 frames), idle viewers -> 0 HUD encodes
        orch.process_batch({"cam_a": (fr, 0, 0), "cam_b": (fr, 0, 0)})
        orch.process_batch({"cam_a": (fr, 1, 33), "cam_b": (fr, 1, 33)})
        assert mc_encode_calls == 0

        # Add viewer ONLY on cam_b -> encodes ONLY cam_b (1 call, no mosaic)
        cam_b_hub = multi_hub.get_hub("cam_b")
        assert cam_b_hub is not None
        cam_b_hub.add_viewer()
        assert _viewers_active(multi_hub)
        orch.process_batch({"cam_a": (fr, 2, 66), "cam_b": (fr, 2, 66)})
        assert mc_encode_calls == 1
        assert multi_hub.get_grid_hub().snapshot()[0] == 0
        cam_b_hub.remove_viewer()
        assert not _viewers_active(multi_hub)

        # Heterogeneous continuation: cam_a only for 2 frames, while track exits
        det_runner.emit = False
        for fi in range(3, 70):
            orch.process_batch({"cam_a": (fr, fi, fi * 33)})

        summary = orch.close()
        # 3 batches * 2 cams + 67 batches * 1 cam = 73 total frames (NOT 70 * 2 = 140)
        assert summary["total_frames_processed"] == 73
        cam_a_obs = [o for o in flushed_obs if o.camera_id == "cam_a"]
        assert len(cam_a_obs) >= 1
        assert cam_a_obs[-1].plate_state is not None
        assert cam_a_obs[-1].plate_state.plate_text == "30H12345"
    finally:
        store.close()
