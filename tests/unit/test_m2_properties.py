"""Layer 3 Hypothesis property tests for perspective scale, vector BIoU, NSA Kalman & tracking."""

from __future__ import annotations

import numpy as np
from cv_edge_sdk.tracking import (
    KalmanConfig,
    compute_biou_matrix,
    initiate_kalman,
    predict_kalman,
    update_kalman,
)
from hypothesis import given, settings
from hypothesis import strategies as st

from traffic_vn.schemas import Detection, PerspectiveTrackerConfig
from traffic_vn.tracking.perspective_tracker import (
    PerspectiveCBIoUTracker,
    compute_perspective_scale,
)


@settings(max_examples=80)
@given(
    y1=st.floats(min_value=-500.0, max_value=2500.0, allow_nan=False, allow_infinity=False),
    y2=st.floats(min_value=-500.0, max_value=2500.0, allow_nan=False, allow_infinity=False),
    frame_h=st.integers(min_value=100, max_value=2160),
)
def test_property_perspective_scale_monotonic_and_bounded(
    y1: float, y2: float, frame_h: int
) -> None:
    s1 = compute_perspective_scale(y1, frame_h)
    s2 = compute_perspective_scale(y2, frame_h)
    assert 0.25 <= s1 <= 1.25
    assert 0.25 <= s2 <= 1.25
    if y1 <= y2:
        assert s1 <= s2 + 1e-12


@settings(max_examples=60)
@given(
    scale_exp=st.sampled_from([1.0, 1e6, 1e155]),
    beta_a0=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    beta_b0=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
def test_property_vector_biou_finite_and_in_unit_interval(
    scale_exp: float,
    beta_a0: float,
    beta_b0: float,
) -> None:
    boxes_a = np.array([[10.0, 20.0, 30.0, 40.0], [5.0, 5.0, 5.0, 5.0]]) * scale_exp
    boxes_b = np.array([[15.0, 22.0, 35.0, 45.0], [0.0, 0.0, 0.0, 0.0]]) * scale_exp
    mat = compute_biou_matrix(
        boxes_a,
        boxes_b,
        beta_a=np.array([beta_a0, 0.0]),
        beta_b=np.array([beta_b0, 0.5]),
        expand_mode="half",
    )
    assert np.isfinite(mat).all()
    assert bool(np.all((mat >= 0.0) & (mat <= 1.0)))


@settings(max_examples=40)
@given(
    confs=st.lists(
        st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=12,
    ),
    dx=st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
)
def test_property_kalman_psd_and_predict_only_bounded(confs: list[float], dx: float) -> None:
    cfg = KalmanConfig(
        nsa_mode="inv_conf_var",
        damp_pos_velocity=False,
        min_box_size=1.0,
        init_pos_uses_qp=True,
    )
    state = initiate_kalman((280.0, 170.0, 320.0, 230.0), cfg)
    for idx, c in enumerate(confs):
        state = predict_kalman(state, cfg, is_lost=(idx % 3 == 0))
        if idx % 3 != 0:
            xc = 300.0 + idx * dx
            state = update_kalman(state, (xc - 20.0, 170.0, xc + 20.0, 230.0), conf=c, cfg=cfg)
        assert np.isfinite(state.mean).all()
        assert np.isfinite(state.cov).all()
        assert state.mean[2] >= 1.0 and state.mean[3] >= 1.0
        np.testing.assert_allclose(state.cov, state.cov.T, atol=1e-9)
        eigvals = np.linalg.eigvalsh(state.cov)
        assert float(np.min(eigvals)) >= -1e-7

    trk = PerspectiveCBIoUTracker(PerspectiveTrackerConfig(min_consecutive_frames=1))
    det = Detection(xyxy=(100.0, 100.0, 140.0, 160.0), conf=0.9, class_id=0, class_name="motorbike")
    trk.update([det], 0, 0, frame_wh=(640, 480))
    for step in range(1, 5):
        states = trk.predict_only(step, step * 33, frame_wh=(640, 480))
        for st_item in states:
            x1, y1, x2, y2 = st_item.xyxy
            assert 0.0 <= x1 < x2 <= 640.0
            assert 0.0 <= y1 < y2 <= 480.0
