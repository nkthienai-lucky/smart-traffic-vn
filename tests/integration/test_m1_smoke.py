"""Live integration smoke test on real prepared VN clip + YOLO11n ONNX."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import pytest

from eval.proxy_metrics import compute_proxy_metrics
from traffic_vn.detectors.budget import NANO_ONNX_MAX_MB, NANO_PARAM_HARD_CAP
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
from traffic_vn.schemas import ProxyMetricsReport
from traffic_vn.tracking.baseline_bytetrack import BaselineByteTrack


@pytest.mark.integration
def test_m1_live_onnx_and_tracker_smoke() -> None:
    manifest_path = Path("data/prepared/vn_clips/manifest.json")
    onnx_path = Path("models/yolo11n.onnx")
    if not manifest_path.is_file() or not onnx_path.is_file():
        pytest.skip("Requires downloaded M1 clip manifest and exported models/yolo11n.onnx")

    clips = json.loads(manifest_path.read_text(encoding="utf-8"))
    clip_path = Path("data/prepared/vn_clips") / f"{clips[0]['clip_id']}.mp4"
    cap = cv2.VideoCapture(str(clip_path))
    assert cap.isOpened()

    det = OnnxNanoDetector(onnx_path, providers=["CPUExecutionProvider"])
    assert det.param_count <= NANO_PARAM_HARD_CAP
    onnx_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    assert onnx_mb <= NANO_ONNX_MAX_MB
    det.warmup(1)

    tracker = BaselineByteTrack(effective_fps=10.0)
    per_frame_dets = []
    per_frame_trks = []
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    for idx in range(30):
        ok, frame = cap.read()
        if not ok:
            break
        dets = det.predict(frame)
        trks = tracker.update(dets, frame_idx=idx, ts_ms=idx * 100, frame_wh=(w, h))
        per_frame_dets.append(dets)
        per_frame_trks.append(trks)
    cap.release()

    assert len(per_frame_dets) > 0
    metrics = compute_proxy_metrics(
        per_frame_detections=per_frame_dets,
        per_frame_tracks=per_frame_trks,
        frame_wh=(w, h),
        param_count=det.param_count,
        onnx_size_mb=onnx_mb,
    )
    report = ProxyMetricsReport(
        git_sha="smoke",
        created_at_iso="2026-12-10T00:00:00Z",
        runs={"smoke": metrics},
    )
    assert report.schema_version == "1.0"
