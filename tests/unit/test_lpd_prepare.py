"""Unit tests for 4-corner polygon normalization, rotation robustness, and LPD preparation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from traffic_vn.data_centric.lpd_prepare import prepare_lpd_dataset
from traffic_vn.data_centric.polygon_utils import (
    PolygonValidationError,
    normalize_polygon_label,
    order_4corners_cw,
)


def _rotated_lpv_corners(angle_deg: float, cx: float = 0.5, cy: float = 0.5) -> np.ndarray:
    """Create [TL, TR, BR, BL] of a 4:3 LpV plate rotated by angle_deg (CW in image coords)."""
    w, h = 0.24, 0.18
    base = np.array(
        [
            [-0.5 * w, -0.5 * h],
            [0.5 * w, -0.5 * h],
            [0.5 * w, 0.5 * h],
            [-0.5 * w, 0.5 * h],
        ],
        dtype=np.float64,
    )
    rad = math.radians(angle_deg)
    rot = np.array([[math.cos(rad), math.sin(rad)], [-math.sin(rad), math.cos(rad)]])
    return np.asarray(base @ rot + np.array([cx, cy], dtype=np.float64), dtype=np.float64)


@pytest.mark.parametrize("angle_deg", [-40.0, 40.0])
def test_order_4corners_preserves_exact_lpv_orientation_within_45deg(angle_deg: float) -> None:
    expected = _rotated_lpv_corners(angle_deg)
    # Shuffle and reverse to CCW before ordering
    ccw_shuffled = np.roll(expected[::-1], shift=2, axis=0)
    ordered = np.asarray(order_4corners_cw(ccw_shuffled), dtype=np.float64)
    np.testing.assert_allclose(ordered, expected, atol=1e-6)


@pytest.mark.parametrize("angle_deg", [-45.0, 45.0, -55.0, 55.0])
def test_order_4corners_at_45_and_55_deg_remains_valid_cw(angle_deg: float) -> None:
    pts = _rotated_lpv_corners(angle_deg)
    ordered = np.asarray(order_4corners_cw(pts[::-1]), dtype=np.float64)
    # Must preserve exact vertex set and strictly positive CW cross products
    for i in range(4):
        v1 = ordered[(i + 1) % 4] - ordered[i]
        v2 = ordered[(i + 2) % 4] - ordered[(i + 1) % 4]
        assert float(v1[0] * v2[1] - v1[1] * v2[0]) > 0.0
    assert ordered[0][0] < ordered[1][0]  # top edge goes left-to-right


def test_normalize_polygon_rejects_non_convex_and_reduces_trapezoid() -> None:
    # Bowtie / self-intersecting polygon
    bowtie = [(0.2, 0.2), (0.8, 0.8), (0.8, 0.2), (0.2, 0.8)]
    with pytest.raises(PolygonValidationError) as exc_info:
        normalize_polygon_label(bowtie)
    assert exc_info.value.reason == "non_convex_polygon"

    # Out-of-bounds beyond [-0.05, 1.05]
    with pytest.raises(PolygonValidationError) as exc_oob:
        normalize_polygon_label([(-0.2, 0.2), (0.5, 0.2), (0.5, 0.5), (0.2, 0.5)])
    assert exc_oob.value.reason == "out_of_bounds_coords"

    # Slightly out-of-bounds within [-0.05, 1.05] gets clipped to [0.0, 1.0]
    res_clip = normalize_polygon_label([(-0.02, 0.2), (0.6, 0.2), (0.6, 0.6), (-0.02, 0.6)])
    assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in res_clip.corners_cw)
    assert res_clip.corners_cw[0][0] == pytest.approx(0.0)

    # 6-vertex tilted trapezoid -> approxPolyDP preserves tilted shape without minAreaRect
    trap_6 = [
        (0.25, 0.30),
        (0.50, 0.32),
        (0.75, 0.34),
        (0.82, 0.62),
        (0.48, 0.60),
        (0.18, 0.58),
    ]
    res_trap = normalize_polygon_label(trap_6)
    assert len(res_trap.corners_cw) == 4
    assert not res_trap.used_min_area_rect


def test_prepare_lpd_dataset_handles_valid_alias_and_dedup(tmp_path: Path) -> None:
    raw = tmp_path / "raw_lpd"
    for split in ("train", "valid"):
        (raw / split / "images").mkdir(parents=True)
        (raw / split / "labels").mkdir(parents=True)

    (raw / "data.yaml").write_text("names: ['LpD', 'LpV']\n", encoding="utf-8")

    # Create distinct textured images (not solid colors, so pHash differs!)
    rng = np.random.default_rng(123)
    img_a = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    img_b = np.zeros((120, 160, 3), dtype=np.uint8)
    img_b[:60, :] = 255  # sharp horizontal split -> distinct pHash

    Image.fromarray(img_a).save(raw / "train" / "images" / "a.jpg")
    (raw / "train" / "labels" / "a.txt").write_text(
        "0 0.2 0.3 0.6 0.3 0.6 0.5 0.2 0.5\n", encoding="utf-8"
    )

    # Duplicate of img_a placed in valid/ -> must be dropped from val
    Image.fromarray(img_a).save(raw / "valid" / "images" / "dup_a.jpg")
    (raw / "valid" / "labels" / "dup_a.txt").write_text(
        "0 0.2 0.3 0.6 0.3 0.6 0.5 0.2 0.5\n", encoding="utf-8"
    )

    # Unique img_b in valid/ -> preserved in val
    Image.fromarray(img_b).save(raw / "valid" / "images" / "b.jpg")
    (raw / "valid" / "labels" / "b.txt").write_text(
        "1 0.3 0.3 0.7 0.3 0.7 0.7 0.3 0.7\n", encoding="utf-8"
    )

    prep = tmp_path / "prepared_lpd"
    report = prepare_lpd_dataset(raw, prep)

    assert report.split_counts == {"train": 1, "val": 1}
    assert report.rejected_counts["cross_or_intra_split_duplicate"] == 1
    assert (prep / "dataset.yaml").is_file()
    ds_cfg = yaml.safe_load((prep / "dataset.yaml").read_text(encoding="utf-8"))
    assert ds_cfg["kpt_shape"] == [4, 3]
    manifest = json.loads((prep / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 2
