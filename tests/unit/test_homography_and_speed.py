"""Unit tests for M4 Homography calibration, Jacobian far-field guard, and sliding speed."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from traffic_vn.analytics.homography import HomographyProjector, load_camera_config
from traffic_vn.analytics.speed import SlidingWindowSpeedEstimator
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import CameraCalibrationConfig, HomographyCorrespondence, TrackState

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CAMERA_CONFIG_DIR = _REPO_ROOT / "configs" / "cameras"


def _make_synthetic_pinhole_camera(
    *,
    width: int = 1920,
    height: int = 1080,
) -> tuple[CameraCalibrationConfig, np.ndarray]:
    """Construct a synthetic pinhole camera mapping road meters (X, Y) -> pixels (u, v)."""
    fx, fy = 1200.0, 1200.0
    cx, cy = width * 0.5, height * 0.45
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Camera positioned 7.5m high, tilted down ~15 deg overlooking a road extending along +Y.
    pitch_rad = np.deg2rad(16.0)
    # World ground plane Z=0: X right, Y forward along road.
    # Camera frame: x_c right, y_c down, z_c forward along optical axis.
    r_mat = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -np.sin(pitch_rad), -np.cos(pitch_rad)],
            [0.0, np.cos(pitch_rad), -np.sin(pitch_rad)],
        ],
        dtype=np.float64,
    )
    cam_pos_world = np.array([5.25, -4.0, 7.5], dtype=np.float64)
    t_vec = -r_mat @ cam_pos_world
    # Homography world(X,Y,1) -> pixel(u,v,1) via H_w2i = K * [r1, r2, t]
    h_w2i = k_mat @ np.column_stack([r_mat[:, 0], r_mat[:, 1], t_vec])

    world_pts = [(0.0, 8.0), (10.5, 8.0), (0.0, 40.0), (10.5, 40.0)]
    correspondences: list[HomographyCorrespondence] = []
    for wx, wy in world_pts:
        p = h_w2i @ np.array([wx, wy, 1.0], dtype=np.float64)
        u = float(p[0] / p[2])
        v = float(p[1] / p[2])
        correspondences.append(
            HomographyCorrespondence(
                image_norm=(u / float(width), v / float(height)),
                world_m=(wx, wy),
            )
        )

    cfg = CameraCalibrationConfig(
        camera_id="synth_cam",
        calibration_mode="synthetic_gt",
        reference_width=width,
        reference_height=height,
        correspondences=correspondences,
        speed_roi_norm=[],
    )
    return cfg, h_w2i


def _project_world_to_track(
    h_w2i: np.ndarray,
    *,
    track_id: int,
    world_x: float,
    world_y: float,
    frame_idx: int,
    ts_ms: int,
    jitter_u: float = 0.0,
    jitter_v: float = 0.0,
) -> TrackState:
    p = h_w2i @ np.array([world_x, world_y, 1.0], dtype=np.float64)
    u = float(p[0] / p[2]) + jitter_u
    v = float(p[1] / p[2]) + jitter_v
    return TrackState(
        track_id=track_id,
        frame_idx=frame_idx,
        ts_ms=ts_ms,
        xyxy=(u - 25.0, max(0.0, v - 60.0), u + 25.0, v),
        conf=0.9,
        class_id=1,
        age_frames=frame_idx + 1,
        time_since_update=0,
    )


def test_load_all_four_camera_configs_succeeds() -> None:
    yaml_paths = sorted(_CAMERA_CONFIG_DIR.glob("*.yaml"))
    assert len(yaml_paths) == 4
    for path in yaml_paths:
        cfg = load_camera_config(path)
        assert cfg.calibration_mode == "approximate_urban_lane_3_5m"
        proj = HomographyProjector(
            cfg, frame_width=cfg.reference_width, frame_height=cfg.reference_height
        )
        assert proj.cond_norm <= cfg.max_cond_number
        assert proj.reproj_rmse_m <= cfg.max_reproj_rmse_m
        # Near-field road center should yield reasonable meters/pixel (< 0.15 m/px).
        near_m_per_px = proj.local_meters_per_pixel(
            0.5 * cfg.reference_width, 0.80 * cfg.reference_height
        )
        assert near_m_per_px is not None
        assert 0.001 < near_m_per_px < 0.15


def test_missing_camera_yaml_raises_cv_calib_001() -> None:
    with pytest.raises(AppError) as exc_info:
        load_camera_config(_CAMERA_CONFIG_DIR / "does_not_exist.yaml")
    assert exc_info.value.code == ErrorCode.CV_CALIB_001


def test_forward_camera_h_sign_canonicalization() -> None:
    cfg, h_w2i = _make_synthetic_pinhole_camera()
    # Verify OpenCV's raw findHomography indeed produces negative w' on this forward camera.
    src_px = np.array(
        [(c.image_norm[0] * 1920.0, c.image_norm[1] * 1080.0) for c in cfg.correspondences],
        dtype=np.float64,
    )
    dst_m = np.array([c.world_m for c in cfg.correspondences], dtype=np.float64)
    h_raw, _ = cv2.findHomography(src_px, dst_m, method=0)
    assert h_raw is not None
    w_raw = h_raw[2, 0] * src_px[:, 0] + h_raw[2, 1] * src_px[:, 1] + h_raw[2, 2]
    assert np.all(w_raw < 0.0)

    # HomographyProjector must canonicalize H -> -H cleanly instead of falsely raising CV_CALIB_001.
    proj = HomographyProjector(cfg, frame_width=1920, frame_height=1080)
    pt = proj.pixel_to_world(float(src_px[0, 0]), float(src_px[0, 1]))
    assert pt is not None
    assert abs(pt[0] - dst_m[0, 0]) < 1e-4
    assert abs(pt[1] - dst_m[0, 1]) < 1e-4
    # Point above horizon (row 0) still rejected as behind_horizon.
    assert proj.pixel_to_world(960.0, 10.0) is None
    _ = h_w2i


def test_three_of_four_collinear_raises_cv_calib_001() -> None:
    bad_cfg = CameraCalibrationConfig(
        camera_id="bad_collinear",
        reference_width=1920,
        reference_height=1080,
        correspondences=[
            HomographyCorrespondence(image_norm=(0.2, 0.8), world_m=(0.0, 0.0)),
            HomographyCorrespondence(image_norm=(0.5, 0.8), world_m=(5.0, 0.0)),
            HomographyCorrespondence(image_norm=(0.8, 0.8), world_m=(10.0, 0.0)),
            HomographyCorrespondence(image_norm=(0.5, 0.3), world_m=(5.0, 20.0)),
        ],
    )
    with pytest.raises(AppError) as exc_info:
        HomographyProjector(bad_cfg, frame_width=1920, frame_height=1080)
    assert exc_info.value.code == ErrorCode.CV_CALIB_001


def test_ill_conditioned_and_large_reproj_error_raise_cv_calib_001() -> None:
    # Over-determined with conflicting 5th point -> RMSE exceeds max_reproj_rmse_m.
    cfg = CameraCalibrationConfig(
        camera_id="bad_reproj",
        reference_width=1920,
        reference_height=1080,
        max_reproj_rmse_m=0.1,
        correspondences=[
            HomographyCorrespondence(image_norm=(0.2, 0.8), world_m=(0.0, 0.0)),
            HomographyCorrespondence(image_norm=(0.8, 0.8), world_m=(10.0, 0.0)),
            HomographyCorrespondence(image_norm=(0.3, 0.3), world_m=(0.0, 30.0)),
            HomographyCorrespondence(image_norm=(0.7, 0.3), world_m=(10.0, 30.0)),
            HomographyCorrespondence(image_norm=(0.5, 0.55), world_m=(12.0, 5.0)),
        ],
    )
    with pytest.raises(AppError) as exc_info:
        HomographyProjector(cfg, frame_width=1920, frame_height=1080)
    assert exc_info.value.code == ErrorCode.CV_CALIB_001


def test_analytic_jacobian_matches_finite_difference_svd_and_scales_across_resolutions() -> None:
    cfg = load_camera_config(_CAMERA_CONFIG_DIR / "vid2107_113031.yaml")
    proj_4k = HomographyProjector(cfg, frame_width=3840, frame_height=2160)
    proj_1080 = HomographyProjector(cfg, frame_width=1920, frame_height=1080)

    eps = 1e-3
    for nx, ny in [(0.35, 0.80), (0.50, 0.55), (0.60, 0.30)]:
        u_4k, v_4k = nx * 3840.0, ny * 2160.0
        analytic_4k = proj_4k.local_meters_per_pixel(u_4k, v_4k)
        assert analytic_4k is not None

        p_ux = proj_4k.pixel_to_world(u_4k + eps, v_4k)
        p_uxm = proj_4k.pixel_to_world(u_4k - eps, v_4k)
        p_vy = proj_4k.pixel_to_world(u_4k, v_4k + eps)
        p_vym = proj_4k.pixel_to_world(u_4k, v_4k - eps)
        assert p_ux and p_uxm and p_vy and p_vym

        j_fd = np.array(
            [
                [(p_ux[0] - p_uxm[0]) / (2.0 * eps), (p_vy[0] - p_vym[0]) / (2.0 * eps)],
                [(p_ux[1] - p_uxm[1]) / (2.0 * eps), (p_vy[1] - p_vym[1]) / (2.0 * eps)],
            ],
            dtype=np.float64,
        )
        fd_sigma = float(np.linalg.svd(j_fd, compute_uv=False)[0])
        assert abs(analytic_4k - fd_sigma) < 1e-5

        # Actual active-frame Jacobian scales inversely with stream width (2x larger m/px at 1080p).
        analytic_1080 = proj_1080.local_meters_per_pixel(nx * 1920.0, ny * 1080.0)
        assert analytic_1080 is not None
        assert abs(analytic_1080 - 2.0 * analytic_4k) < 1e-6


@pytest.mark.parametrize("fps", [10, 15, 30])
@pytest.mark.parametrize("true_kmh", [30.0, 50.0, 80.0])
def test_synthetic_perspective_speed_mae_under_jitter(fps: int, true_kmh: float) -> None:
    cfg, h_w2i = _make_synthetic_pinhole_camera()
    proj = HomographyProjector(cfg, frame_width=1920, frame_height=1080)
    estimator = SlidingWindowSpeedEstimator(proj, cfg.speed)

    rng = np.random.default_rng(seed=100 + fps + int(true_kmh))
    speed_mps = true_kmh / 3.6
    dt_s = 1.0 / float(fps)
    total_frames = int(round(1.6 * fps))

    errors: list[float] = []
    for f in range(total_frames):
        t_s = f * dt_s
        y_m = 6.0 + speed_mps * t_s
        if y_m > 28.0:
            break
        ju, jv = rng.normal(0.0, 1.0, size=2) * 1.5
        tr = _project_world_to_track(
            h_w2i,
            track_id=1,
            world_x=5.25,
            world_y=y_m,
            frame_idx=f,
            ts_ms=int(round(t_s * 1000.0)),
            jitter_u=float(np.clip(ju, -2.5, 2.5)),
            jitter_v=float(np.clip(jv, -2.5, 2.5)),
        )
        sample = estimator.update(tr)
        assert sample.speed_kmh is None or sample.speed_kmh <= cfg.speed.max_plausible_kmh
        if sample.speed_kmh is not None:
            errors.append(abs(sample.speed_kmh - true_kmh))

    assert len(errors) >= 3
    mae = float(np.mean(errors))
    assert mae < 2.5


def test_far_field_uncertainty_guard_blocks_horizon_blowup() -> None:
    cfg, h_w2i = _make_synthetic_pinhole_camera()
    proj = HomographyProjector(cfg, frame_width=1920, frame_height=1080)
    estimator = SlidingWindowSpeedEstimator(proj, cfg.speed)

    rng = np.random.default_rng(seed=7)
    # Drive far away (y=220..260m) where 1 pixel corresponds to > 0.35 m/px.
    rejected = 0
    for f in range(25):
        t_s = f / 15.0
        y_m = 230.0 + (40.0 / 3.6) * t_s
        ju, jv = rng.normal(0.0, 2.0, size=2)
        tr = _project_world_to_track(
            h_w2i,
            track_id=9,
            world_x=5.25,
            world_y=y_m,
            frame_idx=f,
            ts_ms=int(round(t_s * 1000.0)),
            jitter_u=float(ju),
            jitter_v=float(jv),
        )
        sample = estimator.update(tr)
        assert sample.speed_kmh is None
        assert sample.rejected_reason in {"far_field_jacobian", "behind_horizon", "outside_roi"}
        rejected += 1
    assert rejected == 25


def test_stationary_speed_under_jitter_stays_below_1kmh() -> None:
    cfg, h_w2i = _make_synthetic_pinhole_camera()
    proj = HomographyProjector(cfg, frame_width=1280, frame_height=720)
    estimator = SlidingWindowSpeedEstimator(proj, cfg.speed)

    rng = np.random.default_rng(seed=99)
    speeds: list[float] = []
    for f in range(30):
        ju, jv = np.clip(rng.normal(0.0, 1.5, size=2), -2.5, 2.5)
        tr = _project_world_to_track(
            h_w2i,
            track_id=11,
            world_x=5.25,
            world_y=12.0,
            frame_idx=f,
            ts_ms=f * 33,
            jitter_u=float(ju),
            jitter_v=float(jv),
        )
        # Project using 1280x720 scaling from 1920x1080 reference synthetic coords
        sx, sy = 1280.0 / 1920.0, 720.0 / 1080.0
        x1, y1, x2, y2 = tr.xyxy
        tr_720 = tr.model_copy(update={"xyxy": (x1 * sx, y1 * sy, x2 * sx, y2 * sy)})
        sample = estimator.update(tr_720)
        if sample.speed_kmh is not None:
            speeds.append(sample.speed_kmh)

    assert len(speeds) >= 5
    assert max(speeds) < 1.0
