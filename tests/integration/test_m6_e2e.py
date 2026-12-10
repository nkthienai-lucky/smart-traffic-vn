"""M6 Full End-to-End integration test across real VN clips, WAL, Rerun, and FastAPI WS."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.verify_m6_e2e import _verify_single_run
from traffic_vn.schemas import EdgeProfileConfig, MotionGateConfig

pytestmark = pytest.mark.integration


def test_m6_full_e2e_gpu_or_cpu_across_1080p_and_4k_clips(tmp_path: Path) -> None:
    clips = [
        (
            "vid1908_img0578",
            Path("data/prepared/vn_clips/vid1908_img0578_val_01.mp4"),
            Path("configs/cameras/vid1908_img0578.yaml"),
        ),
        (
            "vid2107_113031",
            Path("data/prepared/vn_clips/vid2107_113031_test_01.mp4"),
            Path("configs/cameras/vid2107_113031.yaml"),
        ),
    ]
    veh_onnx = Path("models/yolo11n_vn_e1.onnx")
    lpd_onnx = Path("models/lpd_pose_4corner.onnx")
    ocr_onnx = Path("models/lpr_ocr_nano.onnx")
    if not (
        veh_onnx.is_file()
        and lpd_onnx.is_file()
        and ocr_onnx.is_file()
        and all(cp.is_file() and yp.is_file() for _, cp, yp in clips)
    ):
        pytest.skip("Required ONNX weights or VN clips missing for M6 E2E test")

    for cam_id, clip_path, cam_yaml in clips:
        profile = EdgeProfileConfig(
            profile_name=f"m6_e2e_{cam_id}",
            backend="openvino_cpu",
            ingest_kind="opencv",
            target_width=1280,
            target_height=720,
            detect_stride=3,
            motion_gate=MotionGateConfig(enabled=True, hold_frames=6, max_skip_frames=10),
            camera_config_path=str(cam_yaml),
            vehicle_model_path=str(veh_onnx),
            lpd_model_path=str(lpd_onnx),
            ocr_model_path=str(ocr_onnx),
            db_path=str(tmp_path / f"{cam_id}.db"),
            telemetry_interval_frames=10,
            rerun_rrd_path=str(tmp_path / f"{cam_id}.rrd"),
            rerun_image_stride=5,
        )
        res = _verify_single_run(profile, clip_path, max_frames=20, expect_rrd=True)
        assert res["passed"] is True
        assert res["ws_jpeg_verified"] is True
        assert res["implausible_speed_over_160_count"] == 0
