"""Unit tests for Dual-Teacher Weighted Boxes Fusion (WBF) and V3 zero-leakage validation."""

from __future__ import annotations

import numpy as np
import pytest

from traffic_vn.data_centric.prepare_v3_dataset import validate_v3_zero_leakage, wbf_fuse_boxes
from traffic_vn.errors import AppError
from traffic_vn.schemas import ClipManifestItem


def test_wbf_fuses_overlapping_same_class_and_keeps_distinct_classes() -> None:
    b1 = np.array([[0.10, 0.20, 0.50, 0.60], [0.60, 0.10, 0.80, 0.40]], dtype=np.float32)
    s1 = np.array([0.80, 0.90], dtype=np.float32)
    l1 = np.array([0, 1], dtype=np.int64)

    b2 = np.array([[0.12, 0.22, 0.52, 0.62], [0.60, 0.10, 0.80, 0.40]], dtype=np.float32)
    s2 = np.array([0.60, 0.15], dtype=np.float32)  # 0.15 < skip_box_thr=0.20
    l2 = np.array([0, 0], dtype=np.int64)  # class 0 vs model1 class 1

    fb, fs, fl = wbf_fuse_boxes(
        [b1, b2],
        [s1, s2],
        [l1, l2],
        weights=[1.5, 1.0],
        iou_thr=0.55,
        skip_box_thr=0.20,
    )

    assert len(fb) == 2
    assert set(fl.tolist()) == {0, 1}
    idx0 = int(np.where(fl == 0)[0][0])
    idx1 = int(np.where(fl == 1)[0][0])

    # Class 0 coordinates are weighted average of model1 (w*s=1.2) and model2 (w*s=0.6)
    expected_x1 = (1.2 * 0.10 + 0.6 * 0.12) / 1.8
    assert np.isclose(fb[idx0, 0], expected_x1, atol=1e-5)
    assert np.isclose(fs[idx0], (1.2 + 0.6) / 2.5, atol=1e-5)
    # Class 1 box only matched model1 -> confidence is 1.5*0.9 / 2.5 = 0.54
    assert np.isclose(fs[idx1], (1.5 * 0.90) / 2.5, atol=1e-5)


def test_wbf_empty_inputs_and_zero_leakage_guard() -> None:
    fb, fs, fl = wbf_fuse_boxes([], [], [])
    assert fb.shape == (0, 4) and fs.shape == (0,) and fl.shape == (0,)

    clips = [
        ClipManifestItem(
            clip_id="vid1908_100801_train_01",
            source_folder="VID_1908",
            source_file_id="f1",
            source_filename="a.mp4",
            session_id="vid1908_100801",
            split="train",
            start_sec=0.0,
            duration_sec=10.0,
            fps=30.0,
            width=1920,
            height=1080,
            sha256="a" * 64,
        ),
        ClipManifestItem(
            clip_id="vid1908_img0578_val_01",
            source_folder="VID_1908",
            source_file_id="f2",
            source_filename="b.mp4",
            session_id="vid1908_img0578",
            split="val",
            start_sec=0.0,
            duration_sec=10.0,
            fps=30.0,
            width=1920,
            height=1080,
            sha256="b" * 64,
        ),
        ClipManifestItem(
            clip_id="vid1908_img0577_test_01",
            source_folder="VID_1908",
            source_file_id="f3",
            source_filename="c.mp4",
            session_id="vid1908_img0577",
            split="test",
            start_sec=0.0,
            duration_sec=10.0,
            fps=30.0,
            width=1920,
            height=1080,
            sha256="c" * 64,
        ),
    ]

    validate_v3_zero_leakage(
        ["./images/train/vd_01.jpg", "./images/train/vn_vid1908_100801_train_01_00000.jpg"],
        val_image_names=["vid1908_img0578_val_01_f000015.jpg"],
        clips=clips,
    )

    with pytest.raises(AppError):
        validate_v3_zero_leakage(
            ["./images/train/vn_wbf_vid1908_img0577_test_01_00010.jpg"],
            val_image_names=["vid1908_img0578_val_01_f000015.jpg"],
            clips=clips,
        )
