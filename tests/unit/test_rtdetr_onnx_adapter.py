"""Contract tests for OnnxEndToEndNanoDetector using real synthetic ONNX graphs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from traffic_vn.detectors.rtdetr_onnx_adapter import OnnxEndToEndNanoDetector
from traffic_vn.errors import AppError, ErrorCode


def _build_two_output_e2e_onnx(
    path: Path,
    boxes: np.ndarray,
    scores: np.ndarray,
    *,
    extra_weight_elems: int = 16,
) -> None:
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])
    out_boxes = helper.make_tensor_value_info("boxes", TensorProto.FLOAT, list(boxes.shape))
    out_scores = helper.make_tensor_value_info("scores", TensorProto.FLOAT, list(scores.shape))

    const_boxes = helper.make_tensor(
        "c_boxes", TensorProto.FLOAT, list(boxes.shape), boxes.flatten().tolist()
    )
    const_scores = helper.make_tensor(
        "c_scores", TensorProto.FLOAT, list(scores.shape), scores.flatten().tolist()
    )
    dummy_weights = helper.make_tensor(
        "backbone_w",
        TensorProto.FLOAT,
        [extra_weight_elems],
        np.zeros(extra_weight_elems, dtype=np.float32).tolist(),
    )

    n_zero = helper.make_node("ReduceMean", inputs=["images"], outputs=["_unused"], keepdims=0)
    n1 = helper.make_node("Constant", inputs=[], outputs=["boxes"], value=const_boxes)
    n2 = helper.make_node("Constant", inputs=[], outputs=["scores"], value=const_scores)

    graph = helper.make_graph(
        [n_zero, n1, n2],
        "synthetic_e2e_det",
        [inp],
        [out_boxes, out_scores],
        initializer=[dummy_weights],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))


def _build_merged_e2e_onnx(path: Path, merged: np.ndarray) -> None:
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])
    out = helper.make_tensor_value_info("preds", TensorProto.FLOAT, list(merged.shape))
    const_merged = helper.make_tensor(
        "c_preds", TensorProto.FLOAT, list(merged.shape), merged.flatten().tolist()
    )
    n1 = helper.make_node("Constant", inputs=[], outputs=["preds"], value=const_merged)
    graph = helper.make_graph([n1], "synthetic_e2e_merged", [inp], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))


def test_e2e_two_output_logits_auto_sigmoid_and_direct_resize(tmp_path: Path) -> None:
    onnx_path = tmp_path / "rtdetr_nano.onnx"
    # Query 0: logit +3.0 on class 0 (motorbike) -> sigmoid ~0.9526
    # Query 1: logit -4.0 on all -> below conf_floor=0.10
    boxes = np.array([[[0.5, 0.5, 0.2, 0.4], [0.1, 0.1, 0.1, 0.1]]], dtype=np.float32)
    logits = np.full((1, 2, 6), -4.0, dtype=np.float32)
    logits[0, 0, 0] = 3.0
    _build_two_output_e2e_onnx(onnx_path, boxes, logits)

    det = OnnxEndToEndNanoDetector(
        onnx_path,
        providers=["CPUExecutionProvider"],
        apply_sigmoid="auto",
        preprocess_mode="direct_resize",
    )
    det.warmup(1)
    frame = np.zeros((1000, 2000, 3), dtype=np.uint8)
    preds = det.predict(frame)

    assert len(preds) == 1
    assert preds[0].class_id == 0
    assert preds[0].class_name == "motorbike"
    assert preds[0].conf > 0.95
    assert preds[0].xyxy == pytest.approx((800.0, 300.0, 1200.0, 700.0), abs=1e-3)


def test_e2e_probs_no_double_sigmoid_and_letterbox_unscale(tmp_path: Path) -> None:
    onnx_path = tmp_path / "deim_probs.onnx"
    # Merged (1, 2, 10): 4 bbox + 6 canonical probs already in [0, 1]
    # Center (0.5, 0.5) on 640x640 letterboxed 1920x1080 -> unscaled center (960, 540)
    merged = np.zeros((1, 2, 10), dtype=np.float32)
    merged[0, 0, :4] = [0.5, 0.5, 0.2, 0.2]
    merged[0, 0, 4 + 1] = 0.80  # car
    # Query 1 out-of-bounds box -> clipped safely by sanitize_raw_detections
    merged[0, 1, :4] = [1.05, 0.5, 0.2, 0.2]
    merged[0, 1, 4 + 3] = 0.60  # truck
    _build_merged_e2e_onnx(onnx_path, merged)

    det = OnnxEndToEndNanoDetector(
        onnx_path,
        providers=["CPUExecutionProvider"],
        apply_sigmoid="auto",
        preprocess_mode="letterbox",
    )
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    preds = det.predict(frame)

    assert len(preds) == 2
    assert preds[0].class_name == "car"
    assert preds[0].conf == pytest.approx(0.80, abs=1e-5)  # NOT double-sigmoided!
    cx = 0.5 * (preds[0].xyxy[0] + preds[0].xyxy[2])
    cy = 0.5 * (preds[0].xyxy[1] + preds[0].xyxy[3])
    assert cx == pytest.approx(960.0, abs=1.0)
    assert cy == pytest.approx(540.0, abs=1.0)
    assert preds[1].xyxy[2] <= 1920.0


def test_e2e_budget_guard_rejects_over_3m_params(tmp_path: Path) -> None:
    onnx_path = tmp_path / "too_big.onnx"
    boxes = np.zeros((1, 1, 4), dtype=np.float32)
    scores = np.zeros((1, 1, 6), dtype=np.float32)
    _build_two_output_e2e_onnx(onnx_path, boxes, scores, extra_weight_elems=3_000_050)

    with pytest.raises(AppError) as err:
        OnnxEndToEndNanoDetector(onnx_path)
    assert err.value.code == ErrorCode.CV_MODEL_005
