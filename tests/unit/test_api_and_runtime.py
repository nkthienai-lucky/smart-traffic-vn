"""Unit tests for M5 FastAPI REST/WS, OpenVINO/ORT parity, FFmpeg fallback, and Rerun sink."""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper

from traffic_vn.analytics.homography import load_camera_config
from traffic_vn.api.app import create_app
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import StructuredLogger, scrub_secrets
from traffic_vn.runtime.backends import (
    OnnxTensorRunner,
    OpenVinoTensorRunner,
    _get_ov_core,
    create_tensor_runner,
    load_edge_profile,
    normalize_tensor_shape,
)
from traffic_vn.runtime.ingest import FFmpegVideoSource
from traffic_vn.runtime.pipeline import LiveFrameHub, draw_hud_overlay
from traffic_vn.runtime.rerun_sink import RerunTrafficSink
from traffic_vn.runtime.storage import SQLiteEventStore
from traffic_vn.schemas import (
    AnalyticsFrameResult,
    TelemetrySnapshot,
    TrackPlateState,
    TrackState,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_load_both_edge_profile_yamls() -> None:
    gpu_cfg = load_edge_profile(_REPO_ROOT / "configs" / "edge_nano_gpu.yaml")
    cpu_cfg = load_edge_profile(_REPO_ROOT / "configs" / "edge_nano_cpu.yaml")
    assert gpu_cfg.backend == "trt_fp16"
    assert gpu_cfg.ingest_kind == "nvdec"
    assert gpu_cfg.detect_stride == 1
    assert cpu_cfg.backend == "openvino_cpu"
    assert cpu_cfg.detect_stride == 3
    assert cpu_cfg.motion_gate.enabled is True
    assert cpu_cfg.async_lpr is True
    assert cpu_cfg.target_width == 1280 and cpu_cfg.target_height == 720


def test_normalize_tensor_shape_and_openvino_ort_parity(tmp_path: Path) -> None:
    assert normalize_tensor_shape([-1, "batch", 0, 3, 64]) == (None, None, None, 3, 64)

    onnx_path = tmp_path / "tiny_conv.onnx"
    weight = helper.make_tensor(
        "W",
        TensorProto.FLOAT,
        [2, 3, 3, 3],
        np.linspace(-0.2, 0.2, 54, dtype=np.float32),
    )
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Constant", inputs=[], outputs=["w"], value=weight),
                helper.make_node(
                    "Conv",
                    inputs=["images", "w"],
                    outputs=["logits"],
                    pads=[1, 1, 1, 1],
                ),
            ],
            "tiny_g",
            [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2, 32, 32])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=10,
    )
    onnx.save(model, str(onnx_path))

    ort_runner = OnnxTensorRunner(onnx_path, providers=["CPUExecutionProvider"])
    # Pin fp32: OpenVINO's CPU plugin defaults to bf16 inference on CPUs with AVX512-BF16/AMX
    # (some GitHub runners), which costs ~3 significant digits and breaks fp32 parity.
    ov_runner = OpenVinoTensorRunner(onnx_path, device_name="CPU", inference_precision="f32")
    assert ov_runner.inference_precision == "f32"
    ov_via_factory = create_tensor_runner(onnx_path, "openvino_cpu", inference_precision="f32")
    assert isinstance(ov_via_factory, OpenVinoTensorRunner)
    assert ov_via_factory.inference_precision == "f32"

    with pytest.raises(AppError, match="Unsupported OpenVINO inference_precision"):
        create_tensor_runner(
            tmp_path / "nonexistent.onnx",
            "openvino_cpu",
            inference_precision="int8",  # type: ignore[arg-type]
        )

    x = np.random.default_rng(7).normal(0.0, 1.0, size=(1, 3, 32, 32)).astype(np.float32)
    y_ort = ort_runner.infer(x)
    y_ov = ov_runner.infer(x)
    assert y_ort.shape == y_ov.shape == (1, 2, 32, 32)
    assert float(np.max(np.abs(y_ort - y_ov))) < 1e-4

    # Singleton ov.Core reuse + PrePostProcessor infer_bgr_letterbox exact parity
    assert _get_ov_core() is _get_ov_core()
    bgr = np.random.default_rng(11).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    y_bgr, scale, pad_l, pad_t = ov_runner.infer_bgr_letterbox(bgr, imgsz=32)
    assert scale == 1.0 and pad_l == 0.0 and pad_t == 0.0
    nchw_ref = (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0)[
        None, ...
    ]
    assert float(np.max(np.abs(y_bgr - ov_runner.infer(nchw_ref)))) < 1e-4


def test_fastapi_rest_ws_and_503_handling(tmp_path: Path) -> None:
    store = SQLiteEventStore(tmp_path / "api.db")
    hub = LiveFrameHub()
    snap = TelemetrySnapshot(
        ts_iso=datetime.now(UTC).isoformat(),
        profile_name="unit_api",
        backend="openvino_cpu",
        camera_id="cam_unit",
        frame_idx=5,
        detector_runs=2,
        motion_skipped_frames=3,
        effective_fps=18.5,
        latency_p95_ms=11.2,
        active_tracks=1,
        confirmed_plates=0,
        total_violations=0,
        peak_vram_mb=0.0,
        peak_rss_mb=128.0,
    )
    store.record_telemetry(snap)
    hub.publish(telemetry=snap, flow_totals={"l1": {"in": {"car": 1}}}, jpeg_b64=None)

    app = create_app(store, hub=hub, camera_id="cam_unit", ws_poll_interval_sec=0.05)
    client = TestClient(app)

    dash_resp = client.get("/")
    assert dash_resp.status_code == 200
    assert '<img id="hud"' in dash_resp.text
    for removed_el in ("Confirmed VN Plates", "plates-body", "vio-body", "flow-json", "k-plt"):
        assert removed_el not in dash_resp.text
    h = client.get("/health")
    assert h.status_code == 200 and h.json()["db_mode"].lower() == "wal"
    assert client.get("/api/v1/telemetry").json()["items"][0]["camera_id"] == "cam_unit"
    assert "totals" in client.get("/api/v1/flow").json()
    plates_resp = client.get("/api/v1/plates")
    assert plates_resp.status_code == 200 and "items" in plates_resp.json()
    vios_resp = client.get("/api/v1/violations")
    assert vios_resp.status_code == 200 and "items" in vios_resp.json()

    with client.websocket_connect("/ws/live") as ws:
        msg = ws.receive_json()
        assert msg["telemetry"]["camera_id"] == "cam_unit"
        assert msg["flow_totals"]["l1"]["in"]["car"] == 1

    # Closing SQLite connection triggers CV_API_001 + HTTP 503 cleanly.
    store.close()
    err_resp = client.get("/api/v1/telemetry")
    assert err_resp.status_code == 503
    assert err_resp.json()["error_code"] == ErrorCode.CV_API_001.value


def test_ffmpeg_nvdec_fallback_and_secret_scrubbing(tmp_path: Path, capsys: object) -> None:
    # Write a tiny 5-frame AVI file for ingest test
    vid_path = tmp_path / "mini.avi"
    writer = cv2.VideoWriter(
        str(vid_path),
        cv2.VideoWriter_fourcc(*"MJPG"),  # type: ignore[attr-defined]
        15.0,
        (320, 240),
    )
    assert writer.isOpened()
    for _ in range(5):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    log = StructuredLogger("ingest_test")
    # Point ffmpeg_bin to non-existent binary -> forces CV_INGEST_002 fallback to OpenCV resize.
    src = FFmpegVideoSource(
        vid_path,
        target_width=160,
        target_height=120,
        use_nvdec=True,
        ffmpeg_bin="/nonexistent/ffmpeg_missing_bin",
        logger=log,
    )
    frames = list(src)
    assert len(frames) == 5
    assert frames[0].frame_bgr.shape == (120, 160, 3)
    assert src.active_kind == "opencv_cpu_fallback"
    _ = capsys

    assert "***:***" in scrub_secrets("rtsp://admin:SuperSecret99@10.0.0.5:554/stream1")


def test_rerun_traffic_sink_headless_saves_nonempty_rrd(tmp_path: Path) -> None:
    rrd_path = tmp_path / "headless.rrd"
    sink = RerunTrafficSink(rrd_path, app_id="unit_rerun", image_stride=1)
    analytics = AnalyticsFrameResult(
        camera_id="cam_rr",
        frame_idx=0,
        ts_ms=0,
        speeds={},
        new_flow_events=[],
        new_violations=[],
        plate_updates=[],
        flow_totals={"l1": {"in": {"car": 2}}},
        active_fsm_states={},
    )
    sink.log_frame(
        frame_bgr=np.zeros((180, 320, 3), dtype=np.uint8),
        frame_idx=0,
        ts_ms=0,
        tracks=[],
        plate_states={},
        analytics=analytics,
        fps=30.0,
    )
    sink.close()
    assert rrd_path.is_file() and rrd_path.stat().st_size > 0


def test_ws_live_slow_client_drop_logs_cv_api_001(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    import asyncio

    store = SQLiteEventStore(tmp_path / "ws_slow.db")
    try:
        hub = LiveFrameHub()
        log = StructuredLogger("ws_slow_test")
        app = create_app(
            store,
            hub=hub,
            camera_id="cam_ws",
            ws_poll_interval_sec=0.01,
            ws_send_timeout_sec=0.01,
            logger=log,
        )

        async def _timeout_wait_for(*args: object, **kwargs: object) -> None:
            raise TimeoutError("simulated slow websocket client")

        monkeypatch.setattr(asyncio, "wait_for", _timeout_wait_for)
        client = TestClient(app)
        with client.websocket_connect("/ws/live") as ws, contextlib.suppress(Exception):
            ws.receive_text()
        captured = capsys.readouterr().out
        assert ErrorCode.CV_API_001.value in captured
    finally:
        store.close()


def test_draw_hud_overlay_4k_downscales_to_1280_and_plates_api_returns_total(
    tmp_path: Path,
) -> None:
    cam_cfg = load_camera_config(_REPO_ROOT / "configs/cameras/vid2107_113031.yaml")
    frame_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    tracks = [
        TrackState(
            track_id=10,
            frame_idx=5,
            ts_ms=166,
            xyxy=(1200.0, 800.0, 1500.0, 1200.0),
            conf=0.9,
            class_id=1,
            age_frames=10,
            time_since_update=0,
        )
    ]
    plates = {
        10: TrackPlateState(
            track_id=10,
            status="CONFIRMED",
            plate_text="30F96206",
            conf=0.99,
            valid_votes=3,
            consensus_ratio=1.0,
            locked=True,
        )
    }
    analytics = AnalyticsFrameResult(
        camera_id=cam_cfg.camera_id,
        frame_idx=5,
        ts_ms=166,
        speeds={},
        new_flow_events=[],
        new_violations=[],
        plate_updates=[],
        flow_totals={"main_line": {"away_from_cam": {"car": 2}}},
        active_fsm_states={"t10:OVERSPEED:overspeed": "CONFIRMED"},
    )
    hud = draw_hud_overlay(
        frame_4k,
        camera_cfg=cam_cfg,
        tracks=tracks,
        plate_states=plates,
        analytics=analytics,
        fps=55.0,
        did_detect=True,
    )
    assert hud.shape == (720, 1280, 3)

    store = SQLiteEventStore(tmp_path / "plates_total.db")
    try:
        store.upsert_confirmed_plates(cam_cfg.camera_id, plates, frame_idx=5)
        app = create_app(store, camera_id=cam_cfg.camera_id)
        client = TestClient(app)
        resp = client.get("/api/v1/plates?limit=10")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 1
        assert len(body["items"]) == 1
    finally:
        store.close()


def test_live_frame_hub_lazy_b64_and_mjpeg_stream_endpoint(tmp_path: Path) -> None:
    hub = LiveFrameHub()
    snap_model = TelemetrySnapshot(
        ts_iso=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        profile_name="unit_mjpeg",
        backend="trt_fp16",
        camera_id="cam_mj",
        frame_idx=1,
        detector_runs=1,
        motion_skipped_frames=0,
        effective_fps=30.0,
        latency_p95_ms=12.0,
        active_tracks=2,
        confirmed_plates=1,
        total_violations=0,
        peak_vram_mb=400.0,
        peak_rss_mb=800.0,
    )
    ok, buf = cv2.imencode(".jpg", np.zeros((32, 48, 3), dtype=np.uint8))
    assert ok
    jpg_bytes = buf.tobytes()

    hub.publish(telemetry=snap_model, flow_totals={"l1": {"out": {"car": 1}}}, jpeg_bytes=jpg_bytes)
    seq_wait, got_bytes = hub.wait_for_jpeg(0, timeout_sec=0.1)
    assert seq_wait == 1
    assert got_bytes == jpg_bytes

    _, snap_no_frame = hub.snapshot(include_frame=False)
    assert snap_no_frame["frame_jpeg_b64"] is None
    _, snap_with_frame = hub.snapshot(include_frame=True)
    assert isinstance(snap_with_frame["frame_jpeg_b64"], str)
    assert len(snap_with_frame["frame_jpeg_b64"]) > 10

    store = SQLiteEventStore(tmp_path / "mjpeg_test.db")
    try:
        app = create_app(store, hub=hub, camera_id="cam_mj")
        client = TestClient(app)
        resp = client.get("/api/v1/stream.mjpeg?max_frames=1")
        assert resp.status_code == 200
        assert "multipart/x-mixed-replace" in resp.headers["content-type"]
        assert b"\xff\xd8" in resp.content and b"\xff\xd9" in resp.content
    finally:
        store.close()


def test_edge_profile_config_accepts_enable_lpr_false() -> None:
    cfg = load_edge_profile(_REPO_ROOT / "configs/edge_nano_gpu.yaml")
    assert cfg.enable_lpr is True
    no_lpr = cfg.model_copy(update={"enable_lpr": False, "async_lpr": True})
    assert no_lpr.enable_lpr is False
    assert no_lpr.async_lpr is True


def test_async_lpr_worker_non_blocking_latest_frame() -> None:
    from typing import cast

    from traffic_vn.lpr.async_worker import AsyncLprWorker
    from traffic_vn.lpr.pipeline import LprCascade

    class _StubCascade:
        def __init__(self) -> None:
            self.calls = 0

        def process_frame(
            self, frame_bgr: np.ndarray, tracks: list[TrackState], *, frame_idx: int
        ) -> dict[int, TrackPlateState]:
            del frame_bgr, frame_idx
            self.calls += 1
            return {
                t.track_id: TrackPlateState(
                    track_id=t.track_id,
                    status="CONFIRMED",
                    plate_text="59A-123.45",
                    conf=0.95,
                    attempts=3,
                    valid_votes=3,
                    consensus_ratio=1.0,
                    locked=True,
                )
                for t in tracks
            }

    stub = _StubCascade()
    worker = AsyncLprWorker(cast(LprCascade, stub))
    try:
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        worker.submit(frame, [], frame_idx=0)
        assert worker.wait_idle(1.0)
        assert stub.calls == 0

        trk = TrackState(
            track_id=7,
            frame_idx=5,
            ts_ms=165,
            xyxy=(10.0, 10.0, 40.0, 50.0),
            conf=0.9,
            class_id=0,
            age_frames=5,
            time_since_update=0,
        )
        worker.submit(frame, [trk], frame_idx=5)
        assert worker.wait_idle(2.0)
        assert worker.last_error is None
        states = worker.latest_states()
        assert 7 in states and states[7].plate_text == "59A-123.45"
    finally:
        worker.close()


def test_async_lpr_worker_snapshot_precheck_and_zero_copy_stale_prune() -> None:
    import time
    from typing import cast

    from traffic_vn.lpr.async_worker import AsyncLprWorker
    from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector
    from traffic_vn.lpr.ocr_onnx_adapter import OnnxPlateOcr
    from traffic_vn.lpr.pipeline import LprCascade

    class _FakeLpd:
        def __init__(self) -> None:
            self.calls = 0

        def predict(self, veh_crop: np.ndarray) -> list[Any]:
            del veh_crop
            self.calls += 1
            time.sleep(0.005)
            return []

    class _FakeOcr:
        def predict_with_probs(self, warped: np.ndarray) -> tuple[Any, np.ndarray]:
            raise AssertionError("OCR should not be called when LPD returns empty")

    cascade = LprCascade(
        cast(OnnxLpdPoseDetector, _FakeLpd()),
        cast(OnnxPlateOcr, _FakeOcr()),
        cam_id="conc_cam",
    )
    worker = AsyncLprWorker(cascade)
    try:
        frame = np.random.default_rng(42).integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
        trks = [
            TrackState(
                track_id=i,
                frame_idx=0,
                ts_ms=0,
                xyxy=(300.0 + i * 80.0, 380.0, 420.0 + i * 80.0, 620.0),
                conf=0.9,
                class_id=0,
                age_frames=3,
                time_since_update=0,
            )
            for i in range(1, 5)
        ]
        for fi in range(30):
            worker.submit(frame, trks, frame_idx=fi)
            time.sleep(0.001)
        assert worker.wait_idle(2.0)
        assert worker.last_error is None
        assert len(worker.latest_states()) > 0

        # Track exit: advance past stale_grace_frames (60) without eligible tracks so prune runs.
        for fi in range(100, 200, 16):
            worker.submit(frame, [], frame_idx=fi)
        assert worker.wait_idle(2.0)
        assert worker.last_error is None
        assert worker.latest_states() == {}
    finally:
        worker.close()


def test_ws_live_initial_sqlite_fallback_before_first_publish(tmp_path: Path) -> None:
    store = SQLiteEventStore(tmp_path / "prepub.db")
    hub = LiveFrameHub()
    assert hub.snapshot() == (0, {})
    snap = TelemetrySnapshot(
        ts_iso=datetime.now(UTC).isoformat(),
        profile_name="unit_prepub",
        backend="openvino_cpu",
        camera_id="cam_prepub",
        frame_idx=5,
        detector_runs=2,
        motion_skipped_frames=0,
        effective_fps=25.0,
        latency_p95_ms=11.0,
        active_tracks=1,
        confirmed_plates=0,
        total_violations=0,
        peak_vram_mb=0.0,
        peak_rss_mb=128.0,
    )
    store.record_telemetry(snap)
    app = create_app(store, hub=hub, camera_id="cam_prepub")
    client = TestClient(app)
    with client.websocket_connect("/ws/live") as ws:
        msg = ws.receive_json()
        assert msg["telemetry"]["camera_id"] == "cam_prepub"
        assert msg["telemetry"]["frame_idx"] == 5
        assert "flow_totals" in msg
    store.close()
