"""Unit tests for pure NumPy COCO 101-point AP evaluator."""

from __future__ import annotations

import pytest

from eval.det_metrics import compute_coco_ap
from traffic_vn.schemas import Detection


def test_coco_ap_perfect_and_partial_match() -> None:
    gt = [
        [
            (0, (10.0, 10.0, 50.0, 50.0)),
            (1, (100.0, 100.0, 200.0, 200.0)),
        ]
    ]
    perfect_preds = [
        [
            Detection(xyxy=(10.0, 10.0, 50.0, 50.0), conf=0.95, class_id=0, class_name="motorbike"),
            Detection(xyxy=(100.0, 100.0, 200.0, 200.0), conf=0.90, class_id=1, class_name="car"),
        ]
    ]
    res = compute_coco_ap(gt, perfect_preds)
    assert res["mAP50"] == pytest.approx(1.0)
    assert res["mAP50_motorbike"] == pytest.approx(1.0)
    assert res["mAP50_95"] == pytest.approx(1.0)

    # Missed car + 1 FP motorbike lowers AP
    partial_preds = [
        [
            Detection(xyxy=(10.0, 10.0, 50.0, 50.0), conf=0.95, class_id=0, class_name="motorbike"),
            Detection(
                xyxy=(300.0, 300.0, 340.0, 340.0),
                conf=0.60,
                class_id=0,
                class_name="motorbike",
            ),
        ]
    ]
    res_part = compute_coco_ap(gt, partial_preds)
    assert res_part["mAP50"] == pytest.approx(0.5)
    assert res_part["mAP50_motorbike"] == pytest.approx(1.0)  # TP ranked above FP -> AP=1.0
