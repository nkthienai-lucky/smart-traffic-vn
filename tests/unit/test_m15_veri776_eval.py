"""Unit tests for VeRi-776 filename parsing and cross-camera Re-ID retrieval metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from eval.bench_veri776_reid import evaluate_reid_retrieval, parse_veri776_filename


def test_parse_veri776_filename_valid_and_invalid() -> None:
    sample = parse_veri776_filename(Path("/tmp/0002_c002_00030600_0.jpg"))
    assert sample.vehicle_id == 2
    assert sample.camera_id == "c002"
    assert sample.frame_id == 30600

    with pytest.raises(ValueError, match="Invalid VeRi-776"):
        parse_veri776_filename(Path("/tmp/not_veri.jpg"))

    with pytest.raises(ValueError, match="camera token"):
        parse_veri776_filename(Path("/tmp/0002_cam2_00030600_0.jpg"))


def test_evaluate_reid_retrieval_excludes_same_camera_same_id() -> None:
    # Two queries (veh 1 @ c001, veh 2 @ c001).
    # Gallery has exact same-camera match for veh 1 (should be excluded!),
    # plus a cross-camera match for veh 1 ranked #1 among remaining gallery,
    # and for veh 2 a distractor ranked #1 ahead of cross-camera match at rank #2.
    q_embs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    q_vids = [1, 2]
    q_cams = ["c001", "c001"]

    g_embs = np.array(
        [
            [1.0, 0.0, 0.0],  # veh 1, c001 (junk: same id + same cam -> excluded)
            [0.9, 0.2, 0.0],  # veh 1, c002 (cross-cam TP -> rank 1 for q0)
            [0.1, 0.99, 0.0],  # veh 99, c003 (distractor ahead of veh 2 -> rank 1 FP for q1)
            [0.0, 0.8, 0.2],  # veh 2, c002 (cross-cam TP -> rank 2 for q1)
        ],
        dtype=np.float32,
    )
    g_vids = [1, 1, 99, 2]
    g_cams = ["c001", "c002", "c003", "c002"]

    metrics = evaluate_reid_retrieval(q_embs, q_vids, q_cams, g_embs, g_vids, g_cams)
    assert metrics["valid_queries"] == 2
    assert metrics["rank1"] == 0.5
    assert metrics["rank5"] == 1.0
    # q0 AP = 1/1 = 1.0; q1 AP = 1/2 = 0.5 => mean AP = 0.75
    assert metrics["mAP"] == 0.75
    assert metrics["pos_neg_cos_margin"] > 0.0
    assert metrics["collapsed"] is False
