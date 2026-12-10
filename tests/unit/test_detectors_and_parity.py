"""Unit tests for OnnxNanoDetector decoding, letterbox, budget guard, and 4-gate parity."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from eval.check_detector_parity import evaluate_parity
from traffic_vn.detectors.base import (
    postprocess_traffic_detections,
    sanitize_raw_detections,
    validate_detections,
)
from traffic_vn.detectors.budget import check_nano_budget
from traffic_vn.detectors.onnx_adapter import decode_yolo_onnx_output, letterbox_square
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import get_logger
from traffic_vn.schemas import Detection


def test_budget_guard_rejects_over_3m_params_and_over_fp32_onnx_limit(tmp_path: Path) -> None:
    check_nano_budget(2_600_000)

    with pytest.raises(AppError) as param_err:
        check_nano_budget(3_000_001)
    assert param_err.value.code == ErrorCode.CV_MODEL_005

    missing_onnx = tmp_path / "missing.onnx"
    with pytest.raises(AppError) as missing_err:
        check_nano_budget(2_500_000, missing_onnx)
    assert missing_err.value.code == ErrorCode.CV_MODEL_001

    big_onnx = tmp_path / "big.onnx"
    big_onnx.write_bytes(b"\x00" * (int(12.6 * 1024 * 1024)))
    with pytest.raises(AppError) as size_err:
        check_nano_budget(2_500_000, big_onnx)
    assert size_err.value.code == ErrorCode.CV_MODEL_005


def test_onnx_decode_letterbox_nms_and_boundary_validation() -> None:
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    padded, scale, pad_l, pad_t = letterbox_square(frame, 640)
    assert padded.shape == (640, 640, 3)
    assert scale == pytest.approx(640.0 / 1920.0)
    assert pad_l == pytest.approx(0.0)
    assert pad_t == pytest.approx(140.0)

    # Dummy (1, 84, 8400) tensor:
    # Anchor 0: high-conf motorbike (COCO 3 -> canonical 0)
    # Anchor 1: overlapping lower-conf motorbike (suppressed by NMS iou=0.70)
    # Anchor 2: below conf_floor (0.05 < 0.10)
    # Anchor 3: car (COCO 2 -> canonical 1) at 0.35
    tensor = np.zeros((1, 84, 8400), dtype=np.float32)
    tensor[0, :4, 0] = [320.0, 320.0, 60.0, 80.0]
    tensor[0, 4 + 3, 0] = 0.85

    tensor[0, :4, 1] = [321.0, 321.0, 60.0, 80.0]
    tensor[0, 4 + 3, 1] = 0.60

    tensor[0, :4, 2] = [100.0, 320.0, 40.0, 40.0]
    tensor[0, 4 + 3, 2] = 0.05

    tensor[0, :4, 3] = [150.0, 260.0, 100.0, 60.0]
    tensor[0, 4 + 2, 3] = 0.35

    dets = decode_yolo_onnx_output(
        tensor,
        orig_wh=(1920, 1080),
        scale=scale,
        pad_left=pad_l,
        pad_top=pad_t,
        conf_floor=0.10,
        iou_thres=0.70,
    )
    assert len(dets) == 2
    assert dets[0].class_id == 0
    assert dets[0].class_name == "motorbike"
    assert dets[0].conf == pytest.approx(0.85, abs=1e-5)
    assert dets[1].class_id == 1
    assert dets[1].class_name == "car"

    # Empty tensor returns []
    empty = decode_yolo_onnx_output(
        np.zeros((1, 84, 8400), dtype=np.float32),
        orig_wh=(1920, 1080),
        scale=scale,
        pad_left=pad_l,
        pad_top=pad_t,
    )
    assert empty == []


def test_sanitize_raw_detections_logs_cv_track_001_on_invalid_boxes() -> None:
    buf = io.StringIO()
    logger = get_logger("det_test", stream=buf)
    boxes = np.array([[10.0, 10.0, 50.0, 50.0], [np.nan, 0.0, 20.0, 20.0]], dtype=np.float32)
    confs = np.array([0.8, 0.9], dtype=np.float32)
    cids = np.array([0, 1], dtype=np.int32)
    out = sanitize_raw_detections(boxes, confs, cids, 640, 480, logger=logger, frame_id=1)
    assert len(out) == 1
    assert "CV_TRACK_001" in buf.getvalue()


def test_validate_detections_clips_and_logs_cv_track_001_on_outside_box() -> None:
    buf = io.StringIO()
    logger = get_logger("val_det_test", stream=buf)
    d_clip = Detection(xyxy=(-10.0, 5.0, 100.0, 80.0), conf=0.9, class_id=0, class_name="motorbike")
    d_out = Detection(xyxy=(700.0, 10.0, 750.0, 50.0), conf=0.8, class_id=1, class_name="car")
    out = validate_detections([d_clip, d_out], 640, 480, logger=logger, cam_id="c1", frame_id=2)
    assert len(out) == 1
    assert out[0].xyxy == (0.0, 5.0, 100.0, 80.0)
    assert "CV_TRACK_001" in buf.getvalue()


def test_four_gate_parity_pass_and_fail() -> None:
    d1 = Detection(xyxy=(10.0, 20.0, 110.0, 120.0), conf=0.8, class_id=0, class_name="motorbike")
    d2 = Detection(xyxy=(10.2, 20.1, 109.9, 120.0), conf=0.79, class_id=0, class_name="motorbike")
    ok = evaluate_parity([[d1]], [[d2]])
    assert ok.passed
    assert ok.class_agreement == 1.0
    assert ok.mean_matched_iou >= 0.98

    d_wrong_cls = Detection(xyxy=(10.0, 20.0, 110.0, 120.0), conf=0.8, class_id=1, class_name="car")
    bad = evaluate_parity([[d1]], [[d_wrong_cls]])
    assert not bad.passed
    assert bad.class_agreement == 0.0

    # 198/200 = 0.99 < 0.995 must fail Gate 3 while 200/200 = 1.0 passes.
    refs_200 = [
        [
            Detection(
                xyxy=(float(i * 2), 10.0, float(i * 2 + 1), 20.0),
                conf=0.8,
                class_id=0,
                class_name="motorbike",
            )
        ]
        for i in range(200)
    ]
    cands_200 = [list(r) for r in refs_200]
    cands_200[0] = [Detection(xyxy=(0.0, 10.0, 1.0, 20.0), conf=0.8, class_id=1, class_name="car")]
    cands_200[1] = [Detection(xyxy=(2.0, 10.0, 3.0, 20.0), conf=0.8, class_id=1, class_name="car")]
    borderline_bad = evaluate_parity(refs_200, cands_200)
    assert not borderline_bad.passed
    assert borderline_bad.class_agreement == pytest.approx(0.99)


def test_onnx_decode_canonical_6class_tensor_and_mismatch_error() -> None:
    tensor = np.zeros((1, 10, 8400), dtype=np.float32)
    tensor[0, :4, 0] = [320.0, 320.0, 60.0, 80.0]
    tensor[0, 4 + 0, 0] = 0.91  # canonical 0 -> motorbike
    tensor[0, :4, 1] = [100.0, 200.0, 80.0, 60.0]
    tensor[0, 4 + 2, 1] = 0.77  # canonical 2 -> bus

    dets = decode_yolo_onnx_output(
        tensor,
        orig_wh=(640, 640),
        scale=1.0,
        pad_left=0.0,
        pad_top=0.0,
        class_mode="auto",
    )
    assert len(dets) == 2
    assert (dets[0].class_id, dets[0].class_name) == (0, "motorbike")
    assert (dets[1].class_id, dets[1].class_name) == (2, "bus")

    with pytest.raises(AppError) as err:
        decode_yolo_onnx_output(
            tensor,
            orig_wh=(640, 640),
            scale=1.0,
            pad_left=0.0,
            pad_top=0.0,
            class_mode="coco",
        )
    assert err.value.code == ErrorCode.CV_MODEL_001


def test_class_aware_nms_and_traffic_postprocess_dedup_and_rider_suppression() -> None:
    # 1. Class-aware NMS: high-conf person overlapping motorbike must NOT suppress motorbike.
    tensor = np.zeros((1, 10, 8400), dtype=np.float32)
    tensor[0, :4, 0] = [300.0, 300.0, 80.0, 140.0]
    tensor[0, 4 + 5, 0] = 0.90  # person (higher conf)
    tensor[0, :4, 1] = [300.0, 320.0, 76.0, 120.0]
    tensor[0, 4 + 0, 1] = 0.78  # motorbike (lower conf, IoU > 0.70 with person)
    raw_dets = decode_yolo_onnx_output(
        tensor, orig_wh=(640, 640), scale=1.0, pad_left=0.0, pad_top=0.0, iou_thres=0.45
    )
    assert sorted(int(d.class_id) for d in raw_dets) == [0, 5]

    # 2. Traffic post-processing:
    # - Nested same-class motorbike [rider+bike] vs [bike-only] (IoMin=1.0, IoU~0.44) -> keep 1
    # - Cross-vehicle car vs truck overlap -> keep higher-conf car
    # - Seated rider suppressed, sidewalk pedestrian kept
    outer_moto = Detection(
        xyxy=(100.0, 100.0, 180.0, 260.0), conf=0.80, class_id=0, class_name="motorbike"
    )
    inner_moto = Detection(
        xyxy=(108.0, 170.0, 172.0, 256.0), conf=0.65, class_id=0, class_name="motorbike"
    )
    rider = Detection(xyxy=(110.0, 102.0, 170.0, 220.0), conf=0.88, class_id=5, class_name="person")
    ped = Detection(xyxy=(420.0, 180.0, 455.0, 280.0), conf=0.82, class_id=5, class_name="person")
    car = Detection(xyxy=(240.0, 200.0, 380.0, 320.0), conf=0.85, class_id=1, class_name="car")
    dup_truck = Detection(
        xyxy=(245.0, 204.0, 376.0, 316.0), conf=0.62, class_id=3, class_name="truck"
    )

    cleaned = postprocess_traffic_detections([outer_moto, inner_moto, rider, ped, car, dup_truck])
    assert sorted((int(d.class_id), round(d.conf, 2)) for d in cleaned) == [
        (0, 0.80),
        (1, 0.85),
        (5, 0.82),
    ]


def test_onnx_detector_traffic_postprocess_keeps_persons_when_suppress_riders_false(
    tmp_path: Path,
) -> None:
    import onnx
    from onnx import TensorProto, helper

    from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector

    out = np.zeros((1, 10, 8400), dtype=np.float32)
    out[0, :4, 0] = [320.0, 320.0, 80.0, 160.0]
    out[0, 4 + 0, 0] = 0.82  # outer motorbike
    out[0, :4, 1] = [320.0, 355.0, 64.0, 86.0]
    out[0, 4 + 0, 1] = 0.66  # nested inner motorbike -> must be dropped
    out[0, :4, 2] = [320.0, 290.0, 60.0, 118.0]
    out[0, 4 + 5, 2] = 0.88  # person on motorbike -> must be retained

    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Constant",
                    inputs=[],
                    outputs=["output0"],
                    value=helper.make_tensor(
                        "v", TensorProto.FLOAT, [1, 10, 8400], out.reshape(-1)
                    ),
                )
            ],
            "det_person_keep",
            [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
            [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 10, 8400])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=10,
    )
    onnx_path = tmp_path / "det.onnx"
    onnx.save(model, str(onnx_path))

    det = OnnxNanoDetector(
        onnx_path,
        providers=["CPUExecutionProvider"],
        conf_floor=0.20,
        iou_thres=0.45,
        class_mode="canonical",
        traffic_postprocess=True,
        suppress_riders=False,
    )
    preds = det.predict(np.zeros((640, 640, 3), dtype=np.uint8))
    assert sorted(int(d.class_id) for d in preds) == [0, 5]


def test_postprocess_preserves_bicycle_and_det_metrics_unmatched_gt(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from eval.det_metrics import compute_coco_ap

    moto = Detection(
        xyxy=(100.0, 100.0, 170.0, 220.0), conf=0.75, class_id=0, class_name="motorbike"
    )
    bike = Detection(xyxy=(104.0, 108.0, 166.0, 218.0), conf=0.22, class_id=4, class_name="bicycle")
    car = Detection(xyxy=(300.0, 150.0, 420.0, 260.0), conf=0.82, class_id=1, class_name="car")
    bike_near_car = Detection(
        xyxy=(310.0, 165.0, 375.0, 255.0), conf=0.14, class_id=4, class_name="bicycle"
    )
    kept = postprocess_traffic_detections([moto, bike, car, bike_near_car])
    assert sorted(int(d.class_id) for d in kept) == [0, 1, 4, 4]

    # Two overlapping GTs of class 0; pred1 closer to GT0, pred2 overlaps both -> must match GT1.
    gt = [[(0, (10.0, 10.0, 50.0, 50.0)), (0, (16.0, 10.0, 56.0, 50.0))]]
    preds = [
        [
            Detection(xyxy=(11.0, 10.0, 51.0, 50.0), conf=0.90, class_id=0, class_name="motorbike"),
            Detection(xyxy=(12.0, 10.0, 52.0, 50.0), conf=0.70, class_id=0, class_name="motorbike"),
        ]
    ]
    res = compute_coco_ap(gt, preds, class_names={0: "motorbike"})
    assert res["mAP50"] == pytest.approx(1.0)
