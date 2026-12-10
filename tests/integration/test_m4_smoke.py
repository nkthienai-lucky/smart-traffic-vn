"""Integration smoke test for M4 Homography, Speed, Flow Counting, and Violation FSM."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import pytest

from traffic_vn.analytics.homography import load_camera_config
from traffic_vn.analytics.pipeline import TrafficAnalyticsEngine
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector
from traffic_vn.lpr.ocr_onnx_adapter import OnnxPlateOcr
from traffic_vn.lpr.pipeline import LprCascade
from traffic_vn.schemas import (
    CameraCalibrationConfig,
    CountingLineConfig,
    HomographyCorrespondence,
    LaneZoneConfig,
    TrackState,
)
from traffic_vn.tracking.factory import create_tracker

pytestmark = pytest.mark.integration


def test_m4_synthetic_pipeline_smoke() -> None:
    cfg = CameraCalibrationConfig(
        camera_id="smoke_synth",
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


def test_m4_live_vn_clip_replay_smoke() -> None:
    veh_onnx = Path("models/yolo11n_vn_e1.onnx")
    lpd_onnx = Path("models/lpd_pose_4corner.onnx")
    ocr_onnx = Path("models/lpr_ocr_nano.onnx")
    clip_path = Path("data/prepared/vn_clips/vid2107_113031_test_01.mp4")
    cam_yaml = Path("configs/cameras/vid2107_113031.yaml")

    if not (
        veh_onnx.is_file()
        and lpd_onnx.is_file()
        and ocr_onnx.is_file()
        and clip_path.is_file()
        and cam_yaml.is_file()
    ):
        pytest.skip("M4 live ONNX weights or clip missing")

    cam_cfg = load_camera_config(cam_yaml)
    det = OnnxNanoDetector(veh_onnx, providers=["CPUExecutionProvider"], class_mode="canonical")
    lpd = OnnxLpdPoseDetector(lpd_onnx, providers=["CPUExecutionProvider"])
    ocr = OnnxPlateOcr(ocr_onnx, providers=["CPUExecutionProvider"])
    tracker = create_tracker(None, effective_fps=30.0)
    cascade = LprCascade(lpd, ocr, cam_id=cam_cfg.camera_id)

    cap = cv2.VideoCapture(str(clip_path))
    assert cap.isOpened()
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        engine = TrafficAnalyticsEngine(cam_cfg, frame_width=w, frame_height=h)
        for f_idx in range(30):
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = round(f_idx * 1000.0 / 30.0)
            dets = det.predict(frame)
            tracks = tracker.update(dets, frame_idx=f_idx, ts_ms=ts_ms, frame_wh=(w, h))
            plates = cascade.process_frame(frame, tracks, frame_idx=f_idx)
            res = engine.process_frame(tracks, plates, frame_idx=f_idx, ts_ms=ts_ms)
            for sample in res.speeds.values():
                if sample.speed_kmh is not None:
                    assert 0.0 <= sample.speed_kmh <= 160.0
    finally:
        cap.release()
