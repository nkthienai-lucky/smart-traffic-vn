"""Unit tests for CityFlow S02 metadata parsing, GT filtering, and ROI checks."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import eval.bench_cityflow_mtmc as bench
from eval.bench_cityflow_mtmc import (
    _build_intersection_topology,
    compute_tracklet_pixel_displacement,
    embed_keyframes_batch,
    gps_to_local_meters,
    is_inside_roi,
    load_cityflow_gt,
    parse_cam_timestamps,
    parse_cityflow_homography,
    project_pixel_to_gps,
    subsample_world_samples,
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


def test_pixel_displacement_and_hflip_tta_average() -> None:
    assert compute_tracklet_pixel_displacement([]) == 0.0
    assert compute_tracklet_pixel_displacement([(10.0, 20.0)]) == 0.0
    assert compute_tracklet_pixel_displacement([(0.0, 0.0), (30.0, 40.0)]) == 50.0

    class _MockEmbedder:
        emb_dim = 4

        def predict_batch(self, crops: list[np.ndarray]) -> np.ndarray:
            out = []
            for c in crops:
                # Leftmost pixel intensity breaks symmetry so flip returns a distinct vector
                if float(c[0, 0, 0]) > 0.5:
                    out.append([1.0, 0.0, 0.0, 0.0])
                else:
                    out.append([0.0, 1.0, 0.0, 0.0])
            return np.asarray(out, dtype=np.float32)

    img = np.zeros((8, 8, 3), dtype=np.uint8)
    img[:, :4, :] = 200  # asymmetric left vs right
    no_tta = embed_keyframes_batch(_MockEmbedder(), [img], tta_hflip=False)
    assert np.allclose(no_tta[0], [1.0, 0.0, 0.0, 0.0], atol=1e-5)

    with_tta = embed_keyframes_batch(_MockEmbedder(), [img], tta_hflip=True)
    expected = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32) / np.sqrt(2.0)
    assert np.allclose(with_tta[0], expected, atol=1e-5)
    assert abs(float(np.linalg.norm(with_tta[0])) - 1.0) < 1e-5


@pytest.mark.parametrize("n", [25, 30, 47, 48, 49, 71, 95, 500])
def test_subsample_world_samples_spans_the_whole_track(n: int) -> None:
    samples = [(i * 200, (float(i), 0.0)) for i in range(n)]
    out = subsample_world_samples(samples, max_samples=24)
    idx = [ts // 200 for ts, _ in out]
    assert len(idx) == 24
    assert idx[0] == 0
    assert idx[-1] == n - 1
    gaps = np.diff(idx)
    assert gaps.min() >= 1
    assert gaps.max() - gaps.min() <= 1


@pytest.mark.parametrize("n", [0, 1, 7, 24])
def test_subsample_world_samples_keeps_short_tracks_unchanged(n: int) -> None:
    samples = [(i, (float(i), 0.0)) for i in range(n)]
    assert subsample_world_samples(samples, max_samples=24) == tuple(samples)


def test_reid_candidate_eval_passes_whole_track_world_samples_to_the_associators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guards the call site, not just the helper: observations must reach the end of the track."""
    seen: dict[str, list[Any]] = {"online": [], "offline": []}

    class _Embedder:
        def __init__(self, *_: Any, **__: Any) -> None:
            pass

        def warmup(self, _: int) -> None:
            pass

        def predict_batch(self, crops: list[np.ndarray]) -> np.ndarray:
            return np.ones((len(crops), 4), dtype=np.float32)

    class _Pooler:
        def __init__(self, *_: Any) -> None:
            pass

        def add_observation(self, *_: Any, **__: Any) -> None:
            pass

        def get_prototype(self, _: int) -> Any:
            return SimpleNamespace(
                emb=np.ones(4, dtype=np.float32),
                alt_emb=None,
                part_vis=(1.0, 1.0),
                attr_hist=None,
                mean_quality=1.0,
            )

    class _Online:
        def __init__(self, *_: Any) -> None:
            pass

        def associate(self, obs: Any) -> Any:
            seen["online"].append(obs)
            return SimpleNamespace(global_id="G-1")

    class _Offline:
        def __init__(self, *_: Any) -> None:
            pass

        def cluster(self, observations: list[Any], **_: Any) -> list[Any]:
            seen["offline"].extend(observations)
            return []

    monkeypatch.setattr(bench, "NanoReIDEmbedder", _Embedder)
    monkeypatch.setattr(bench, "DualPrototypePooler", _Pooler)
    monkeypatch.setattr(bench, "TrackletObservation", SimpleNamespace)
    monkeypatch.setattr(bench, "OnlineMtmcAssociator", _Online)
    monkeypatch.setattr(bench, "OfflineMtmcAssociator", _Offline)
    monkeypatch.setattr(bench, "_evaluate_mtmc", lambda *_: {})

    n = 40
    samples = [(i * 200, (float(i), 0.0)) for i in range(n)]
    crop = np.zeros((8, 8, 3), dtype=np.uint8)
    bench._eval_reid_candidate(
        label="unit",
        reid_path=Path("unused.engine"),
        reid_backend="onnx_cpu",
        cams=("c006",),
        gt_per_cam={"c006": []},
        seq_lens={"c006": n},
        raw_per_cam={"c006": []},
        trk_times={"c006": {1: (0, (n - 1) * 200)}},
        trk_cls={"c006": {1: "car"}},
        trk_keyframes={"c006": {1: [(crop, 1.0, (1.0, 1.0))]}},
        trk_world_samples={"c006": {1: samples}},
        topo=None,  # type: ignore[arg-type]
        total_obs=1,
        selected_kf=1,
    )

    for mode in ("online", "offline"):
        (obs,) = seen[mode]
        assert len(obs.world_samples) == 24
        assert obs.world_samples[0] == samples[0]
        assert obs.world_samples[-1] == samples[-1]
