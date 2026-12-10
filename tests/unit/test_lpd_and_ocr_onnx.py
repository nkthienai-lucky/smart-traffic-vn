"""Unit tests with real onnx.helper graphs for LPD Pose/Box ONNX, OCR ONNX, and LprCascade."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import get_logger
from traffic_vn.lpr.grammar import VN_OCR_ALPHABET
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector, decode_lpd_onnx_output
from traffic_vn.lpr.ocr_onnx_adapter import OnnxPlateOcr
from traffic_vn.lpr.pipeline import LprCascade
from traffic_vn.schemas import LprTriggerConfig, TemporalVotingConfig, TrackState


def _build_const_onnx(
    path: Path,
    *,
    input_shape: list[int],
    output_tensor: np.ndarray,
    output_name: str = "output",
) -> Path:
    const_node = helper.make_node(
        "Constant",
        inputs=[],
        outputs=[output_name],
        value=helper.make_tensor(
            name="const_val",
            data_type=TensorProto.FLOAT,
            dims=list(output_tensor.shape),
            vals=output_tensor.flatten().tolist(),
        ),
    )
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, input_shape)
    out = helper.make_tensor_value_info(output_name, TensorProto.FLOAT, list(output_tensor.shape))
    graph = helper.make_graph([const_node], "const_lpr_graph", [inp], [out])
    model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _make_lpd_pose_tensor(plate_class_idx: int = 1) -> np.ndarray:
    t = np.zeros((1, 18, 16), dtype=np.float32)
    # Anchor 0 centered in 416x416 letterbox of a 200x100 vehicle crop:
    # scale=416/200=2.08, pad_t=(416-208)/2=104 -> center of crop (100,50) maps to (208, 208)
    t[0, :4, 0] = [208.0, 208.0, 120.0, 80.0]
    t[0, 4 + plate_class_idx, 0] = 0.92
    # 4 CW corners around (208, 208) with vis=2.0
    t[0, 6:18, 0] = [
        150.0,
        170.0,
        2.0,  # TL
        266.0,
        172.0,
        2.0,  # TR
        268.0,
        248.0,
        2.0,  # BR
        148.0,
        246.0,
        2.0,  # BL
    ]
    return t


def _make_ocr_logits_tensor(plate: str = "30H12345") -> np.ndarray:
    t = np.full((1, 40, 1 + len(VN_OCR_ALPHABET)), -8.0, dtype=np.float32)
    step = 0
    for ch in plate:
        cls_i = 1 + VN_OCR_ALPHABET.index(ch)
        t[0, step : step + 2, cls_i] = 6.0
        t[0, step + 2, 0] = 6.0
        step += 3
    t[0, step:, 0] = 6.0
    return t


def test_decode_lpd_pose_and_box_and_error_guards() -> None:
    pose_t = _make_lpd_pose_tensor(plate_class_idx=1)
    dets = decode_lpd_onnx_output(
        pose_t,
        orig_wh=(200, 100),
        scale=2.08,
        pad_left=0.0,
        pad_top=104.0,
    )
    assert len(dets) == 1
    assert dets[0].plate_class == "LpV"
    assert dets[0].corners_px is not None

    # Box-only (1, 6, 16)
    box_t = pose_t[:, :6, :].copy()
    box_dets = decode_lpd_onnx_output(
        box_t, orig_wh=(200, 100), scale=2.08, pad_left=0.0, pad_top=104.0
    )
    assert len(box_dets) == 1
    assert box_dets[0].corners_px is None

    # Invalid channel count triggers CV_MODEL_001
    with pytest.raises(AppError) as err:
        decode_lpd_onnx_output(
            np.zeros((1, 10, 16), dtype=np.float32),
            orig_wh=(200, 100),
            scale=2.08,
            pad_left=0.0,
            pad_top=104.0,
        )
    assert err.value.code == ErrorCode.CV_MODEL_001


def test_lpd_ocr_onnx_adapters_and_lpr_cascade_end_to_end(tmp_path: Path) -> None:
    lpd_path = _build_const_onnx(
        tmp_path / "lpd_pose.onnx",
        input_shape=[1, 3, 416, 416],
        output_tensor=_make_lpd_pose_tensor(plate_class_idx=1),
    )
    ocr_path = _build_const_onnx(
        tmp_path / "ocr.onnx",
        input_shape=[1, 3, 40, 160],
        output_tensor=_make_ocr_logits_tensor("30H12345"),
    )

    lpd = OnnxLpdPoseDetector(lpd_path, providers=["CPUExecutionProvider"])
    ocr = OnnxPlateOcr(ocr_path, providers=["CPUExecutionProvider"])
    lpd.warmup(1)
    ocr.warmup(1)

    buf = io.StringIO()
    logger = get_logger("cascade_test", stream=buf)
    cascade = LprCascade(
        lpd,
        ocr,
        trigger_cfg=LprTriggerConfig(cooldown_frames=1, min_crop_sharpness=0.0),
        voting_cfg=TemporalVotingConfig(min_valid_votes=3, min_lock_weight=0.5, consensus_min=0.65),
        cam_id="cam01",
        logger=logger,
    )

    frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
    for f_idx in range(4):
        tr = TrackState(
            track_id=42,
            frame_idx=f_idx,
            ts_ms=f_idx * 100,
            xyxy=(400.0, 350.0, 600.0, 550.0),
            conf=0.90,
            class_id=1,
            age_frames=f_idx + 1,
            time_since_update=0,
        )
        states = cascade.process_frame(frame, [tr], frame_idx=f_idx)

    assert states[42].status == "CONFIRMED"
    assert states[42].plate_text == "30H12345"
    assert states[42].locked
    summary = cascade.summary_metrics()
    assert summary["triggered_lpd_calls"] == 3  # Early-exit stopped f_idx=3!
    assert summary["temporal_voting_regex_valid_rate"] == 1.0

    # Wrong-shape ONNX must fail fast with CV_MODEL_001
    bad_onnx = _build_const_onnx(
        tmp_path / "bad_ocr.onnx",
        input_shape=[1, 3, 40, 160],
        output_tensor=np.zeros((1, 40, 12), dtype=np.float32),
    )
    with pytest.raises(AppError) as bad_err:
        OnnxPlateOcr(bad_onnx, providers=["CPUExecutionProvider"])
    assert bad_err.value.code == ErrorCode.CV_MODEL_001
