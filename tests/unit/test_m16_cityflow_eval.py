"""Unit tests for CityFlow S02 metadata parsing, GT filtering, and ROI checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from eval.bench_cityflow_mtmc import (
    _build_intersection_topology,
    gps_to_local_meters,
    is_inside_roi,
    load_cityflow_gt,
    parse_cam_timestamps,
    parse_cityflow_homography,
    project_pixel_to_gps,
)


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


def test_cityflow_homography_and_gps_to_meters(tmp_path: Path) -> None:
    calib = tmp_path / "calibration.txt"
    calib.write_text(
        "Homography matrix: "
        "-39.660220243283760 15.592282221103229 3099.834691537730578;"
        "-1.073038463974085 0.181163893667474 62.034492542754101;"
        "0.001914912485368 0.011919314669326 1.000000000000000\n"
        "Reprojection error: 10.25\n",
        encoding="utf-8",
    )
    h_mat = parse_cityflow_homography(calib)
    assert h_mat.shape == (3, 3)

    lat0, lon0 = project_pixel_to_gps(h_mat, (960.0, 540.0))
    assert 42.0 < lat0 < 43.0
    assert -91.5 < lon0 < -90.0

    # Round-trip forward H@[lat, lon, 1] reconstructs (960, 540)
    px = h_mat @ np.array([lat0, lon0, 1.0], dtype=np.float64)
    px /= px[2]
    assert abs(float(px[0]) - 960.0) < 1e-4
    assert abs(float(px[1]) - 540.0) < 1e-4

    x0, y0 = gps_to_local_meters(lat0, lon0, ref_lat=lat0, ref_lon=lon0)
    assert abs(x0) < 1e-9 and abs(y0) < 1e-9

    lat1, lon1 = project_pixel_to_gps(h_mat, (1060.0, 620.0))
    xm, ym = gps_to_local_meters(lat1, lon1, ref_lat=lat0, ref_lon=lon0)
    assert (xm * xm + ym * ym) > 1.0


def test_build_intersection_topology_with_homographies(tmp_path: Path) -> None:
    c1 = tmp_path / "c1.txt"
    c2 = tmp_path / "c2.txt"
    c1.write_text(
        "Homography matrix: "
        "-39.660220243283760 15.592282221103229 3099.834691537730578;"
        "-1.073038463974085 0.181163893667474 62.034492542754101;"
        "0.001914912485368 0.011919314669326 1.000000000000000\n",
        encoding="utf-8",
    )
    c2.write_text(
        "Homography matrix: "
        "-27.427113961042565 -39.189053665166234 -2389.953892327823723;"
        "2.476953702287311 2.548626326045717 125.966417265179615;"
        "-0.017764283728878 0.002702351308935 1.000000000000000\n",
        encoding="utf-8",
    )
    hs = {"c006": parse_cityflow_homography(c1), "c007": parse_cityflow_homography(c2)}
    topo = _build_intersection_topology(
        ("c006", "c007"),
        cam_homographies=hs,
        enable_world_overlap=True,
    )
    assert ("c006", "c007") in topo.overlap_pairs
    assert ("c007", "c006") in topo.overlap_pairs
    dist = topo.transitions[("c006", "c007")].distance_m
    assert 15.0 < dist < 25.0
