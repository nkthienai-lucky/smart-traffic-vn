"""Unit tests for the evaluation-validity audit helpers. All data is synthetic."""

from __future__ import annotations

from pathlib import Path

import pytest

import eval.audit_eval_validity as audit


def test_unchanged_box_count_is_a_per_file_multiset_match(tmp_path: Path) -> None:
    gold, teacher = tmp_path / "gold", tmp_path / "teacher"
    gold.mkdir()
    teacher.mkdir()
    (teacher / "a.txt").write_text(
        "0 0.100000 0.2 0.3 0.4\n0 0.1 0.2 0.3 0.4\n1 0.5 0.5 0.1 0.1\n2 0.7 0.7 0.1 0.1\n"
    )
    # kept (other formatting), kept, relabeled 1 -> 3, one teacher box deleted
    (gold / "a.txt").write_text("0 0.1 0.2 0.3 0.4\n0 0.1 0.2 0.3 0.4\n3 0.5 0.5 0.1 0.1\n")
    # the same box in a different file must not match
    (teacher / "b.txt").write_text("")
    (gold / "b.txt").write_text("2 0.7 0.7 0.1 0.1\n")
    assert audit.compare_label_dirs(gold, teacher) == {
        "files": 2,
        "byte_identical_files": 0,
        "boxes": 4,
        "reference_boxes": 4,
        "boxes_unchanged": 2,
    }


def test_gt_displacement_separates_single_frame_tracks(tmp_path: Path) -> None:
    gt = tmp_path / "gt.txt"
    gt.write_text(
        "\n".join(
            [
                "1,7,0,0,10,10,1,-1,-1,-1",
                "3,7,30,40,10,10,1,-1,-1,-1",
                "1,8,0,0,10,10,1,-1,-1,-1",
                "3,8,60,80,10,10,1,-1,-1,-1",
                "1,9,5,5,10,10,1,-1,-1,-1",
                "2,9,500,500,10,10,1,-1,-1,-1",
            ]
        )
    )
    stats = audit.gt_pixel_displacement_stats([gt], frame_step=2)
    assert stats["tracks"] == 3
    assert stats["single_frame_tracks"] == 1  # track 9: its second box is on a skipped frame
    assert stats["multi_frame_tracks"] == 2
    assert stats["multi_frame_min_px"] == pytest.approx(50.0)
    assert stats["multi_frame_p50_px"] == pytest.approx(75.0)


def test_throughput_rows_put_wall_clock_next_to_steady() -> None:
    runs = [
        {
            "run_label": "x",
            "total_streams": 32,
            "steady_aggregate_fps": 1274.78,
            "wall_aggregate_fps": 1009.23,
            "wall_sec": 28.537,
            "total_frames_processed": 28800,
            "min_objects_per_cam_target": 0,
        }
    ]
    assert audit.throughput_rows(runs) == [
        {
            "run_label": "x",
            "streams": 32,
            "frames": 28800,
            "wall_sec": 28.537,
            "steady_aggregate_fps": 1274.78,
            "steady_per_stream_fps": 39.84,
            "wall_aggregate_fps": 1009.23,
            "wall_per_stream_fps": 31.54,
            "synthetic_detection_padding_to": 0,
        }
    ]
