"""Unit tests for CPU Wave 1B retrofit: SDK OpenVINO delegation & packed Rust decode."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.runtime.backends import (
    OnnxTensorRunner,
    OpenVinoTensorRunner,
    create_tensor_runner,
)


def _make_canonical_tiny_yolo(path: Path, *, in_h: int = 64, in_w: int = 64) -> None:
    """Create tiny canonical YOLO ONNX mapping (1,3,H,W) -> (1,10,3)."""
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, in_h, in_w])
    y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 10, 3])
    mean_node = helper.make_node("ReduceMean", ["images"], ["m"], axes=[2, 3], keepdims=1)
    flat_node = helper.make_node("Flatten", ["m"], ["f"], axis=1)
    w_arr = np.zeros((3, 30), dtype=np.float32)
    b_arr = np.zeros(30, dtype=np.float32)
    # 3 anchors:
    # a0: motorbike (cls 0) [40, 40, 20, 30] conf 0.90
    # a1: person rider (cls 5) atop a0 [40, 35, 14, 20] conf 0.70 -> suppressed
    # a2: car (cls 1) [100, 100, 30, 30] below per-class floor 0.65 (conf 0.55)
    b_arr[0:12] = [40, 40, 100, 40, 35, 100, 20, 14, 30, 30, 20, 30]
    b_arr[4 * 3 + 0] = 0.90  # a0 motorbike
    b_arr[9 * 3 + 1] = 0.70  # a1 person rider
    b_arr[5 * 3 + 2] = 0.55  # a2 car
    w_init = helper.make_tensor("W", TensorProto.FLOAT, [3, 30], w_arr.flatten().tolist())
    b_init = helper.make_tensor("B", TensorProto.FLOAT, [30], b_arr.tolist())
    mm_node = helper.make_node("Gemm", ["f", "W", "B"], ["flat_out"])
    sh_init = helper.make_tensor("S", TensorProto.INT64, [3], [1, 10, 3])
    rs_node = helper.make_node("Reshape", ["flat_out", "S"], ["output0"])
    graph = helper.make_graph(
        [mean_node, flat_node, mm_node, rs_node],
        "tiny_canonical_yolo",
        [x],
        [y],
        initializer=[w_init, b_init, sh_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.save(model, str(path))


def test_openvino_delegation_throughput_and_ort_threads(tmp_path: Path) -> None:
    onnx_path = tmp_path / "tiny_canonical.onnx"
    _make_canonical_tiny_yolo(onnx_path)

    ort_runner = create_tensor_runner(
        onnx_path,
        "onnx_cpu",
        ort_intra_op_num_threads=2,
        ort_inter_op_num_threads=1,
    )
    assert isinstance(ort_runner, OnnxTensorRunner)
    assert ort_runner.backend_name == "onnxruntime:CPUExecutionProvider"

    ov_runner = create_tensor_runner(
        onnx_path,
        "openvino_cpu",
        inference_precision="f32",
        ov_performance_hint="THROUGHPUT",
        ov_num_streams=2,
        ov_num_threads=4,
        ov_lazy_base_compile=True,
    )
    assert isinstance(ov_runner, OpenVinoTensorRunner)
    assert ov_runner.backend_name == "openvino:CPU"
    assert ov_runner.inference_precision == "f32"

    frame = np.full((128, 128, 3), 120, dtype=np.uint8)
    raw_bgr, scale, pad_l, pad_t = ov_runner.infer_bgr_letterbox(frame, imgsz=64)
    assert raw_bgr.shape == (1, 10, 3)
    assert scale == pytest.approx(0.5)
    assert pad_l == 0.0 and pad_t == 0.0

    with pytest.raises(AppError) as exc_info:
        OpenVinoTensorRunner(onnx_path, inference_precision="bad")  # type: ignore[arg-type]
    assert exc_info.value.code == ErrorCode.CV_MODEL_001


def test_onnx_nano_detector_ov_packed_batch_parity(tmp_path: Path) -> None:
    onnx_path = tmp_path / "tiny_canonical.onnx"
    _make_canonical_tiny_yolo(onnx_path)

    ov_runner = create_tensor_runner(
        onnx_path,
        "openvino_cpu",
        inference_precision="f32",
        ov_lazy_base_compile=True,
    )
    ort_runner = create_tensor_runner(onnx_path, "onnx_cpu")

    kwargs = dict(
        imgsz=64,
        conf_floor=0.25,
        iou_thres=0.70,
        class_mode="canonical",
        traffic_postprocess=True,
        suppress_riders=True,
        conf_floor_by_class={1: 0.65},
    )
    det_ov = OnnxNanoDetector(runner=ov_runner, **kwargs)  # type: ignore[arg-type]
    det_ort = OnnxNanoDetector(runner=ort_runner, **kwargs)  # type: ignore[arg-type]

    frames = [np.full((64, 64, 3), 100, dtype=np.uint8) for _ in range(3)]
    res_ov = det_ov.predict_batch(frames)
    res_ort = det_ort.predict_batch(frames)
    assert len(res_ov) == 3
    for d_ov, d_ort in zip(res_ov, res_ort, strict=True):
        assert [d.class_id for d in d_ov] == [d.class_id for d in d_ort] == [0]

    boxes_ov, cids_ov, off_ov = det_ov.predict_batch_packed(frames)
    boxes_ort, cids_ort, off_ort = det_ort.predict_batch_packed(frames)
    assert off_ov == off_ort == [0, 1, 2, 3]
    assert cids_ov.tolist() == cids_ort.tolist() == [0, 0, 0]
    np.testing.assert_allclose(boxes_ov, boxes_ort, atol=1e-3)
