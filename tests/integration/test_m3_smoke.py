"""Live M3 integration smoke test using trained Nano 4-corner LPD + Nano OCR ONNX models."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import pytest

from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector
from traffic_vn.lpr.ocr_onnx_adapter import OnnxPlateOcr
from traffic_vn.lpr.pipeline import LprCascade
from traffic_vn.lpr.rectify import rectify_lpr_crop_with_lpd
from traffic_vn.schemas import LprCropSample
from traffic_vn.tracking.factory import create_tracker

pytestmark = pytest.mark.integration


def test_m3_live_lpd_ocr_and_cascade_smoke() -> None:
    lpd_onnx = Path("models/lpd_pose_4corner.onnx")
    ocr_onnx = Path("models/lpr_ocr_nano.onnx")
    veh_onnx = Path("models/yolo11n_vn_e1.onnx")
    clip_path = Path("data/prepared/vn_clips/vid2107_113031_test_01.mp4")
    lpr_manifest = Path("data/prepared/lpr/manifest.json")

    if not (
        lpd_onnx.is_file()
        and ocr_onnx.is_file()
        and veh_onnx.is_file()
        and clip_path.is_file()
        and lpr_manifest.is_file()
    ):
        pytest.skip("M3 trained ONNX models or prepared clip/dataset missing")

    lpd = OnnxLpdPoseDetector(lpd_onnx, providers=["CPUExecutionProvider"])
    ocr = OnnxPlateOcr(ocr_onnx, providers=["CPUExecutionProvider"])
    veh = OnnxNanoDetector(veh_onnx, providers=["CPUExecutionProvider"], class_mode="canonical")
    lpd.warmup(1)
    ocr.warmup(1)
    veh.warmup(1)

    # 1. Verify live 4-corner rectification + OCR read on a real val LPR plate crop
    val_items = [
        LprCropSample.model_validate(x)
        for x in json.loads(lpr_manifest.read_text(encoding="utf-8"))
        if x.get("split") == "val"
    ]
    sample_bgr = cv2.imread(str(Path("data/prepared/lpr") / val_items[0].image_relpath))
    assert sample_bgr is not None
    rect, _ = rectify_lpr_crop_with_lpd(sample_bgr, lpd.predict)
    ocr_res = ocr.predict(rect)
    assert ocr_res.char_probs_shape[1] == 37

    # 2. Verify live 3-stage cascade across 25 frames of vid2107_113031_test_01
    tracker = create_tracker(None, effective_fps=30.0)
    cascade = LprCascade(lpd, ocr, cam_id="smoke_m3")
    cap = cv2.VideoCapture(str(clip_path))
    assert cap.isOpened()
    try:
        for f_idx in range(25):
            ok, frame = cap.read()
            if not ok:
                break
            dets = veh.predict(frame)
            h, w = frame.shape[:2]
            tracks = tracker.update(
                dets, frame_idx=f_idx, ts_ms=round(f_idx * 1000.0 / 30.0), frame_wh=(w, h)
            )
            cascade.process_frame(frame, tracks, frame_idx=f_idx)
    finally:
        cap.release()

    summary = cascade.summary_metrics()
    assert summary["eligible_track_observations"] >= 0
    assert summary["triggered_lpd_calls"] <= summary["eligible_track_observations"]
