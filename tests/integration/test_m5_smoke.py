"""Integration smoke test for M5 Dual-Profile Edge Pipeline + SQLite WAL + Rerun + API."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from traffic_vn.api.app import create_app
from traffic_vn.runtime.pipeline import LiveFrameHub, run_edge_pipeline_on_source
from traffic_vn.runtime.storage import SQLiteEventStore
from traffic_vn.schemas import EdgeProfileConfig, MotionGateConfig

pytestmark = pytest.mark.integration


def test_m5_edge_cpu_openvino_pipeline_sqlite_rerun_and_api_smoke(tmp_path: Path) -> None:
    veh_onnx = Path("models/yolo11n_vn_e1.onnx")
    lpd_onnx = Path("models/lpd_pose_4corner.onnx")
    ocr_onnx = Path("models/lpr_ocr_nano.onnx")
    clip_path = Path("data/prepared/vn_clips/vid1908_img0578_val_01.mp4")
    cam_cfg_path = Path("configs/cameras/vid1908_img0578.yaml")

    if not (
        veh_onnx.is_file()
        and lpd_onnx.is_file()
        and ocr_onnx.is_file()
        and clip_path.is_file()
        and cam_cfg_path.is_file()
    ):
        pytest.skip("M5 ONNX models or prepared clip missing")

    db_path = tmp_path / "m5_smoke.db"
    rrd_path = tmp_path / "m5_smoke.rrd"
    profile = EdgeProfileConfig(
        profile_name="m5_smoke_cpu_ov",
        backend="openvino_cpu",
        ingest_kind="opencv",
        target_width=1280,
        target_height=720,
        detect_stride=3,
        run_lpr_on_detect_only=True,
        motion_gate=MotionGateConfig(enabled=True, hold_frames=6, max_skip_frames=10),
        camera_config_path=str(cam_cfg_path),
        vehicle_model_path=str(veh_onnx),
        lpd_model_path=str(lpd_onnx),
        ocr_model_path=str(ocr_onnx),
        db_path=str(db_path),
        telemetry_interval_frames=10,
        rerun_rrd_path=str(rrd_path),
        rerun_image_stride=5,
    )

    hub = LiveFrameHub()
    store = SQLiteEventStore(db_path)
    try:
        summary = run_edge_pipeline_on_source(
            profile, clip_path, max_frames=30, store=store, hub=hub, encode_hud_jpeg=True
        )
        assert summary["frames"] == 30
        assert summary["detector_runs"] < 30  # Adaptive detect stride skipped intermediate frames
        assert rrd_path.is_file() and rrd_path.stat().st_size > 0
        seq, payload = hub.snapshot()
        assert seq >= 2 and payload.get("frame_jpeg_b64")

        app = create_app(store, hub=hub, camera_id="vid1908_img0578")
        client = TestClient(app)
        assert client.get("/health").json()["db_mode"].lower() == "wal"
        tels = client.get("/api/v1/telemetry").json()["items"]
        assert len(tels) >= 2
    finally:
        store.close()
