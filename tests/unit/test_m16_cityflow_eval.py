"""Unit tests for CityFlow S02 metadata parsing, GT filtering, and ROI checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from eval.bench_cityflow_mtmc import is_inside_roi, load_cityflow_gt, parse_cam_timestamps


def test_parse_cam_timestamps(tmp_path: Path) -> None:
    ts_file = tmp_path / "S02.txt"
    ts_file.write_text("c006 0\nc007 0.061\nc008 0.421\nc009 0.660\n", encoding="utf-8")
    parsed = parse_cam_timestamps(ts_file)
    assert parsed == {"c006": 0.0, "c007": 0.061, "c008": 0.421, "c009": 0.660}


def test_load_cityflow_gt_frame_step_filtering(tmp_path: Path) -> None:
    gt_file = tmp_path / "gt.txt"
    gt_file.write_text(
        "\n".join(
            [
                "1,96,10,20,100,80,1,-1,-1,-1",
                "2,96,12,22,100,80,1,-1,-1,-1",
                "3,97,30,40,120,90,1,-1,-1,-1",
                "4,97,32,42,120,90,1,-1,-1,-1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    all_boxes = load_cityflow_gt(gt_file, frame_step=1)
    assert [b.frame_id for b in all_boxes] == [1, 2, 3, 4]

    step2_boxes = load_cityflow_gt(gt_file, frame_step=2)
    assert [(b.frame_id, b.track_id) for b in step2_boxes] == [(1, 96), (3, 97)]


def test_is_inside_roi_uses_bottom_center() -> None:
    roi = np.zeros((100, 200), dtype=np.uint8)
    roi[50:90, 60:160] = 255

    # Bottom-center (100, 80) lies inside white ROI mask
    assert is_inside_roi((80.0, 20.0, 120.0, 80.0), roi) is True
    # Bottom-center (30, 80) lies outside white ROI mask
    assert is_inside_roi((10.0, 20.0, 50.0, 80.0), roi) is False
    # None mask permits all boxes
    assert is_inside_roi((10.0, 20.0, 50.0, 80.0), None) is True
