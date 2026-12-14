"""Unit tests for Wave 4 (M17): packaging, FastAPI observability, stage backends & E2E."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from ops import export_nano
from traffic_vn.analytics.homography import load_camera_config
from traffic_vn.analytics.pipeline import TrafficAnalyticsEngine
from traffic_vn.api.app import create_app
from traffic_vn.mtmc.gallery import PythonVectorGallery, StreamingVectorGallery
from traffic_vn.runtime.backends import _TRT_BACKENDS, create_tensor_runner, load_edge_profile
from traffic_vn.runtime.ingest import OpenCvVideoSource
from traffic_vn.runtime.multicam import (
    MultiCamFrameHub,
    load_multicam_profile,
    run_multicam_edge_pipeline,
)
from traffic_vn.runtime.pipeline import LiveFrameHub, run_edge_pipeline_on_source
from traffic_vn.runtime.storage import SQLiteEventStore
from traffic_vn.schemas import (
    CameraCalibrationConfig,
    CameraStreamSpec,
    CountingLineConfig,
    EdgeProfileConfig,
    HomographyCorrespondence,
    LaneZoneConfig,
    MultiCamProfileConfig,
    TelemetrySnapshot,
    TrackState,
)


class _FakeVehicleRunner:
    """Minimal CPU-safe TensorRunner returning one moving car for synthetic E2E tests."""

    backend_name = "fake_cpu"
    input_name = "images"
    output_name = "output0"
    input_shape = (None, 3, 480, 832)
    output_shape = (None, 10, 8400)
    param_count = 1_000_000

    def __init__(self) -> None:
        self._step = 0

    def infer(self, batch: np.ndarray) -> np.ndarray:
        b = int(batch.shape[0])
        out = np.zeros((b, 10, 8400), dtype=np.float32)
        cx = 360.0 + float(self._step % 6) * 20.0
        for i in range(b):
            out[i, 0, 0] = cx
            out[i, 1, 0] = 300.0
            out[i, 2, 0] = 140.0
            out[i, 3, 0] = 100.0
            out[i, 5, 0] = 0.90  # class_id 1 -> car
        self._step += 1
        return out


def _write_synthetic_mp4(path: Path, *, frames: int = 4, w: int = 320, h: int = 240) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (w, h))
    assert writer.isOpened(), f"Could not create synthetic video {path}"
    try:
        for idx in range(frames):
            img = np.full((h, w, 3), 60 + idx * 15, dtype=np.uint8)
            cv2.rectangle(img, (80 + idx * 15, 90), (160 + idx * 15, 160), (220, 220, 220), -1)
            writer.write(img)
    finally:
        writer.release()
    return path


def _write_synthetic_camera_yaml(path: Path, *, cam_id: str = "cam0") -> Path:
    payload: dict[str, Any] = {
        "camera_id": cam_id,
        "calibration_mode": "synthetic_gt",
        "reference_width": 320,
        "reference_height": 240,
        "correspondences": [
            {"image_norm": [0.1, 0.9], "world_m": [-5.0, 0.0]},
            {"image_norm": [0.9, 0.9], "world_m": [5.0, 0.0]},
            {"image_norm": [0.1, 0.4], "world_m": [-5.0, 20.0]},
            {"image_norm": [0.9, 0.4], "world_m": [5.0, 20.0]},
        ],
        "counting_lines": [{"line_id": "l1", "p1_norm": [0.1, 0.6], "p2_norm": [0.9, 0.6]}],
        "lane_zones": [],
    }
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_fastapi_lifespan_health_ready_metrics_and_auth(tmp_path: Path) -> None:
    store = SQLiteEventStore(tmp_path / "events.sqlite")
    hub = LiveFrameHub()
    frame = np.full((64, 96, 3), 120, dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", frame)
    assert ok
    snap = TelemetrySnapshot(
        ts_iso="2026-12-14T11:00:00Z",
        profile_name="unit_wave4",
        backend="openvino_cpu",
        camera_id="cam0",
        frame_idx=3,
        detector_runs=2,
        motion_skipped_frames=1,
        effective_fps=42.5,
        latency_p95_ms=19.25,
        active_tracks=4,
        confirmed_plates=2,
        total_violations=1,
        peak_vram_mb=256.0,
        peak_rss_mb=512.0,
    )
    store.record_telemetry(snap)
    hub.publish(telemetry=snap, flow_totals={"l1": {"in": {"car": 3}}}, jpeg_bytes=enc.tobytes())

    app = create_app(store, hub=hub, api_key="secret-token")
    with TestClient(app) as client:
        assert not app.state.shutdown_event.is_set()

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["db_mode"].lower() == "wal"

        ready = client.get("/ready")
        assert ready.status_code == 200
        ready_body = ready.json()
        assert ready_body["status"] == "ready"
        assert ready_body["has_telemetry"] is True
        assert ready_body["db_mode"].lower() == "wal"

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "text/plain" in metrics.headers["content-type"]
        for metric_name in (
            "traffic_vn_up 1",
            "traffic_vn_active_mjpeg_streams",
            "traffic_vn_active_ws_connections",
            "traffic_vn_latest_fps 42.5000",
            "traffic_vn_vram_mb 256.0000",
            "traffic_vn_rss_mb 512.0000",
            "traffic_vn_flow_total",
            "traffic_vn_plates_total",
            "traffic_vn_violations_total",
            "traffic_vn_global_tracks_total",
        ):
            assert metric_name in metrics.text

        # Dashboard HTML contains API key helper UI
        dash = client.get("/")
        assert dash.status_code == 200
        assert "withApiKeyQuery" in dash.text
        assert "btn-api-key" in dash.text

        # .mjpeg allows query api_key and rejects missing/invalid keys
        assert client.get("/api/v1/stream.mjpeg?max_frames=1").status_code == 401
        assert client.get("/api/v1/stream.mjpeg?max_frames=1&api_key=wrong").status_code == 401
        with client.stream(
            "GET", "/api/v1/stream.mjpeg?max_frames=1&api_key=secret-token"
        ) as mjpeg:
            assert mjpeg.status_code == 200
            assert b"--frame" in mjpeg.read()

        # Simulate shutting down -> /ready returns 503 while /health stays 200
        app.state.shutdown_event.set()
        assert client.get("/health").status_code == 200
        shutting_ready = client.get("/ready")
        assert shutting_ready.status_code == 503
        assert shutting_ready.json()["status"] == "shutting_down"

    # Exiting lifespan sets shutdown_event cleanly
    assert app.state.shutdown_event.is_set()
    store.close()


def test_ready_returns_503_on_closed_store(tmp_path: Path) -> None:
    store = SQLiteEventStore(tmp_path / "closed.sqlite")
    app = create_app(store)
    store.close()
    with TestClient(app) as client:
        resp = client.get("/ready")
        assert resp.status_code == 503
        assert resp.json()["error_code"] == "CV_API_001"


def test_gallery_shared_base_operations() -> None:
    for cls in (PythonVectorGallery, StreamingVectorGallery):
        gallery = cls(dim=4)
        e1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        gallery.upsert("u1", "g1", "c0", "car", 100, 200, e1, plate_text="51A-12345")
        gallery.upsert("u2", "g2", "c1", "car", 300, 400, e2)
        assert len(gallery) == 2
        hits = gallery.search(np.array([0.98, 0.1, 0.0, 0.0], dtype=np.float32), top_k=2)
        assert hits[0].uid == "u1"
        assert hits[0].global_id == "g1"
        assert hits[0].sim > hits[1].sim
        assert gallery.update_global_id("g2", "g1") >= 1
        plate_hits = gallery.lookup_by_plate("51A-12345")
        assert len(plate_hits) == 1 and plate_hits[0][0].global_id == "g1"


def test_production_configs_and_explicit_stage_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    gpu_cfg = load_edge_profile(repo_root / "configs/edge_nano_gpu.yaml")
    cpu_cfg = load_edge_profile(repo_root / "configs/edge_nano_cpu.yaml")
    mc_cfg = load_multicam_profile(repo_root / "configs/edge_multicam_gpu.yaml")

    assert gpu_cfg.backend == "trt_fp16"
    assert gpu_cfg.ocr_backend == "trt_fp32"
    assert gpu_cfg.vehicle_backend is None
    assert "yolo11n_vn_v4" in gpu_cfg.vehicle_model_path

    assert cpu_cfg.backend == "openvino_cpu"
    assert "yolo11n_vn_v4" in cpu_cfg.vehicle_model_path

    assert mc_cfg.backend == "trt_fp16"
    assert mc_cfg.ocr_backend == "trt_fp32"
    assert "osnet_ain_x0_5_vn_v3" in mc_cfg.reid_model_path
    assert len(mc_cfg.streams) == 4

    assert "trt_fp32" in _TRT_BACKENDS

    class _FakeTrtMod:
        @staticmethod
        def TrtTensorRunner(model_path: Path | str, *, hard_cap: int = 3_000_000) -> Any:
            return _FakeVehicleRunner()

    import sys

    monkeypatch.setitem(sys.modules, "traffic_vn.runtime.trt_backend", _FakeTrtMod)
    runner = create_tensor_runner(repo_root / "models/fake.fp32.engine", "trt_fp32")
    assert runner.backend_name == "fake_cpu"


def test_export_nano_helpers(tmp_path: Path) -> None:
    assert export_nano.parse_imgsz_hw(None) is None
    assert export_nano.parse_imgsz_hw("480x832") == (480, 832)
    assert export_nano.parse_imgsz_hw("640X640") == (640, 640)
    with pytest.raises(ValueError):
        export_nano.parse_imgsz_hw("invalid")

    pref = tmp_path / "pref.onnx"
    leg = tmp_path / "leg.onnx"
    assert export_nano._default_onnx_path(pref, leg) == pref
    leg.write_bytes(b"leg")
    assert export_nano._default_onnx_path(pref, leg) == leg
    pref.write_bytes(b"pref")
    assert export_nano._default_onnx_path(pref, leg) == pref

    meta_file = tmp_path / "model.onnx.meta.json"
    meta_file.write_text('{"imgsz_hw": [480, 832]}', encoding="utf-8")
    assert export_nano._read_sidecar_imgsz_hw(tmp_path / "model.onnx") == (480, 832)


def test_synthetic_analytics_pipeline_smoke() -> None:
    cfg = CameraCalibrationConfig(
        camera_id="unit_smoke_synth",
        calibration_mode="synthetic_gt",
        reference_width=1000,
        reference_height=1000,
        correspondences=[
            HomographyCorrespondence(image_norm=(0.0, 1.0), world_m=(0.0, 0.0)),
            HomographyCorrespondence(image_norm=(1.0, 1.0), world_m=(10.0, 0.0)),
            HomographyCorrespondence(image_norm=(0.0, 0.0), world_m=(0.0, 10.0)),
            HomographyCorrespondence(image_norm=(1.0, 0.0), world_m=(10.0, 10.0)),
        ],
        counting_lines=[CountingLineConfig(line_id="l1", p1_norm=(0.1, 0.5), p2_norm=(0.9, 0.5))],
        lane_zones=[
            LaneZoneConfig(
                zone_id="z1",
                polygon_norm=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
                allowed_classes=(0, 1, 2, 3),
                allowed_direction_world=(0.0, 1.0),
            )
        ],
    )
    engine = TrafficAnalyticsEngine(cfg, frame_width=1000, frame_height=1000)
    total_flows = 0
    for f in range(12):
        ts = f * 100
        tr = TrackState(
            track_id=1,
            frame_idx=f,
            ts_ms=ts,
            xyxy=(480.0, 820.0 - f * 50.0, 520.0, 860.0 - f * 50.0),
            conf=0.95,
            class_id=1,
            age_frames=f + 1,
            time_since_update=0,
        )
        res = engine.process_frame([tr], frame_idx=f, ts_ms=ts)
        total_flows += len(res.new_flow_events)
        s = res.speeds[1].speed_kmh
        assert s is None or (math.isfinite(s) and 0.0 <= s <= 140.0)
    assert total_flows == 1


def test_opencv_source_and_e2e_runners_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vid_a = _write_synthetic_mp4(tmp_path / "cam_a.mp4", frames=4)
    vid_b = _write_synthetic_mp4(tmp_path / "cam_b.mp4", frames=4)
    cam_a_yaml = _write_synthetic_camera_yaml(tmp_path / "cam_a.yaml", cam_id="cam_a")
    cam_b_yaml = _write_synthetic_camera_yaml(tmp_path / "cam_b.yaml", cam_id="cam_b")
    assert load_camera_config(cam_a_yaml).camera_id == "cam_a"

    src = OpenCvVideoSource(vid_a, target_width=320, target_height=240)
    try:
        frames = list(src)
        assert len(frames) == 4
        assert frames[0].frame_bgr.shape == (240, 320, 3)
        assert src.active_kind == "opencv_cpu"
    finally:
        src.close()

    monkeypatch.setattr(
        "traffic_vn.runtime.pipeline.create_tensor_runner",
        lambda *_a, **_kw: _FakeVehicleRunner(),
    )
    monkeypatch.setattr(
        "traffic_vn.runtime.multicam.create_tensor_runner",
        lambda *_a, **_kw: _FakeVehicleRunner(),
    )

    edge_cfg = EdgeProfileConfig(
        profile_name="unit_e2e",
        backend="onnx_cpu",
        ingest_kind="opencv",
        target_width=320,
        target_height=240,
        camera_config_path=str(cam_a_yaml),
        vehicle_model_path=str(tmp_path / "veh.onnx"),
        lpd_model_path=str(tmp_path / "lpd.onnx"),
        ocr_model_path=str(tmp_path / "ocr.onnx"),
        db_path=str(tmp_path / "single.sqlite"),
        enable_lpr=False,
        telemetry_interval_frames=2,
    )
    hub = LiveFrameHub()
    summary_single = run_edge_pipeline_on_source(
        edge_cfg, vid_a, max_frames=4, hub=hub, encode_hud_jpeg=False
    )
    assert summary_single["frames"] == 4
    assert summary_single["ingest_active_kind"] == "opencv_cpu"
    single_store = SQLiteEventStore(tmp_path / "single.sqlite")
    try:
        assert len(single_store.query_telemetry(limit=10)) >= 1
    finally:
        single_store.close()

    mc_cfg = MultiCamProfileConfig(
        profile_name="unit_mc_e2e",
        backend="onnx_cpu",
        ingest_kind="opencv",
        target_width=320,
        target_height=240,
        vehicle_model_path=str(tmp_path / "veh.onnx"),
        lpd_model_path=str(tmp_path / "lpd.onnx"),
        ocr_model_path=str(tmp_path / "ocr.onnx"),
        reid_model_path=str(tmp_path / "reid.onnx"),
        db_path=str(tmp_path / "mc.sqlite"),
        enable_lpr=False,
        enable_reid_mtmc=False,
        telemetry_interval_frames=2,
        streams=[
            CameraStreamSpec(
                camera_id="cam_a",
                source_uri=str(vid_a),
                camera_config_path=str(cam_a_yaml),
            ),
            CameraStreamSpec(
                camera_id="cam_b",
                source_uri=str(vid_b),
                camera_config_path=str(cam_b_yaml),
            ),
        ],
    )
    mc_hub = MultiCamFrameHub(["cam_a", "cam_b"])
    summary_mc = run_multicam_edge_pipeline(
        mc_cfg, max_frames=3, multi_hub=mc_hub, encode_hud_jpeg=False
    )
    assert summary_mc["batches_processed"] == 3
    assert summary_mc["total_frames_processed"] == 6


def test_dockerfiles_compose_and_prometheus_packaging() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    for name in ("Dockerfile.cpu", "Dockerfile.gpu"):
        txt = (repo_root / "ops" / name).read_text(encoding="utf-8")
        assert "@sha256:" in txt
        assert "AS builder" in txt
        assert "AS runtime" in txt
        assert "USER appuser" in txt
        assert "HEALTHCHECK" in txt

    prom_cfg = yaml.safe_load((repo_root / "ops/prometheus.yml").read_text(encoding="utf-8"))
    assert isinstance(prom_cfg, dict)
    assert len(prom_cfg["scrape_configs"]) >= 2

    compose = yaml.safe_load((repo_root / "ops/docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    mediamtx = services["mediamtx"]
    assert "@sha256:" in mediamtx["image"]
    assert mediamtx["read_only"] is True
    assert "no-new-privileges:true" in mediamtx["security_opt"]
    assert "healthcheck" in mediamtx
    assert "limits" in mediamtx["deploy"]["resources"]

    assert "cpu" in services["api-cpu"]["profiles"]
    assert "gpu" in services["api-gpu"]["profiles"]
    assert "observability" in services["prometheus"]["profiles"]
    assert "observability" in services["grafana"]["profiles"]

    dockerignore = (repo_root / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for excluded in (".venv/", "data/", "models/", "runs/"):
        assert excluded in dockerignore
