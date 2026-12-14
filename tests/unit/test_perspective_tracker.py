"""Unit tests for NSA Kalman, symmetric vector C-BIoU, PerspectiveCBIoUTracker, and factory."""

from __future__ import annotations

import numpy as np
import pytest
from cv_edge_sdk.tracking import (
    KalmanConfig,
    compute_biou_matrix,
    initiate_kalman,
    linear_match,
    predict_kalman,
    state_to_xyxy,
    update_kalman,
    warp_kalman_state,
)

from traffic_vn.schemas import Detection, PerspectiveTrackerConfig, TrackerConfig
from traffic_vn.tracking.baseline_bytetrack import BaselineByteTrack
from traffic_vn.tracking.factory import create_tracker
from traffic_vn.tracking.perspective_tracker import (
    PerspectiveCBIoUTracker,
    compute_perspective_scale,
)


def _det(x1: float, y1: float, x2: float, y2: float, conf: float = 0.8, cid: int = 0) -> Detection:
    names = {0: "motorbike", 1: "car", 2: "bus", 3: "truck", 4: "bicycle", 5: "person"}
    return Detection(xyxy=(x1, y1, x2, y2), conf=conf, class_id=cid, class_name=names[cid])  # type: ignore[arg-type]


def test_symmetric_vector_biou_and_size_ratio_guard() -> None:
    boxes_a = np.array([[0.0, 0.0, 20.0, 40.0], [100.0, 100.0, 140.0, 160.0]])
    boxes_b = np.array([[22.0, 0.0, 42.0, 40.0], [100.0, 100.0, 220.0, 160.0]])  # 3x wide -> fail

    mat = compute_biou_matrix(
        boxes_a,
        boxes_b,
        beta_a=np.array([0.4, 0.2]),
        beta_b=np.array([0.4, 0.2]),
        expand_mode="half",
    )
    assert mat.shape == (2, 2)
    assert mat[0, 0] > 0.1  # expanded gap closes!

    cost = np.where(mat >= 0.1, 1.0 - mat, 1e6)
    # Apply size_ratio_max=2.5 rejection as PerspectiveCBIoUTracker does (pair (1, 1) is 3x wide)
    cost[1, 1] = 1e6
    matches = linear_match(cost, max_cost=1.0 - 0.1)
    assert matches == [(0, 0)]

    # Verify PerspectiveCBIoUTracker enforces size_ratio_max=2.5 end-to-end
    trk = PerspectiveCBIoUTracker(
        PerspectiveTrackerConfig(min_consecutive_frames=1, size_ratio_max=2.5)
    )
    t0 = trk.update([_det(100.0, 100.0, 140.0, 160.0, conf=0.9)], 0, 0, (1280, 720))
    assert len(t0) == 1
    tid0 = t0[0].track_id
    # 3x wide detection (120px vs 40px) must not match tid0
    t1 = trk.update([_det(100.0, 100.0, 220.0, 160.0, conf=0.9)], 1, 33, (1280, 720))
    assert all(st.track_id != tid0 for st in t1)


def test_stage2_high_conf_fast_motion_recovery_and_direction_gate_vs_braking() -> None:
    cfg = PerspectiveTrackerConfig(
        effective_fps=10.0,
        min_consecutive_frames=3,
        beta_1=0.15,
        b_base=0.50,
        min_biou_s2=0.10,
        direction_gate_enabled=True,
        min_direction_speed_px=2.0,
        max_direction_angle_deg=120.0,
    )
    trk = PerspectiveCBIoUTracker(cfg)

    # Vehicle moves +25 px/frame to the right for 4 frames (confirmed, speed ~25 px/frame)
    for f in range(4):
        x = 100.0 + f * 25.0
        active = trk.update([_det(x, 600.0, x + 40.0, 680.0, conf=0.85)], f, f * 100, (1280, 720))
    assert len(active) == 1
    tid = active[0].track_id

    # Frame 4 (braking/decelerating): vehicle moves forward by +14 px instead of +25 px
    # Must NOT be rejected by Pre-Predict Direction Gate (still right of last_obs_xy)
    active_brake = trk.update(
        [_det(175.0 + 14.0, 600.0, 215.0 + 14.0, 680.0, conf=0.85)], 4, 400, (1280, 720)
    )
    assert len(active_brake) == 1
    assert active_brake[0].track_id == tid

    # Frame 5: fast-motion jump +38 px forward (recovered by Stage 2 beta_2(y))
    active_fast = trk.update(
        [_det(189.0 + 38.0, 600.0, 229.0 + 38.0, 680.0, conf=0.85)], 5, 500, (1280, 720)
    )
    assert len(active_fast) == 1
    assert active_fast[0].track_id == tid

    # Frame 6: sudden opposite-direction detection (-30 px left) -> Direction Gate blocks!
    opp = trk.update(
        [_det(227.0 - 30.0, 600.0, 267.0 - 30.0, 680.0, conf=0.85)], 6, 600, (1280, 720)
    )
    assert opp == []  # Track tid NOT falsely matched to opposite-direction det!


def test_perspective_tracker_frame_wh_none_fallback_and_factory() -> None:
    assert compute_perspective_scale(0.0, 1000) == pytest.approx(0.25)
    assert compute_perspective_scale(950.0, 1000) == pytest.approx(1.0)
    assert compute_perspective_scale(1000.0, 1000) == pytest.approx(1.0625)
    assert compute_perspective_scale(1000.0, 1000, y_near=0.60) == pytest.approx(1.25)

    p_trk = create_tracker(TrackerConfig(kind="perspective_cbiou_nsa"), effective_fps=15.0)
    c_trk = create_tracker(TrackerConfig(kind="cbiou_nsa"), effective_fps=15.0)
    b_trk = create_tracker(TrackerConfig(kind="baseline_bytetrack"), effective_fps=15.0)
    assert isinstance(p_trk, PerspectiveCBIoUTracker)
    assert isinstance(c_trk, PerspectiveCBIoUTracker)
    assert not c_trk.config.perspective_enabled
    assert isinstance(b_trk, BaselineByteTrack)

    # Works cleanly even when frame_wh=None
    for f in range(4):
        out = p_trk.update([_det(50.0 + f * 5, 50.0, 90.0 + f * 5, 110.0, 0.85)], f, f * 66)
    assert len(out) == 1
    pred = p_trk.predict_only(4, 264, frame_wh=None)
    assert len(pred) == 1
    assert pred[0].xyxy[0] < pred[0].xyxy[2]


def test_nsa_kalman_clamps_small_boxes() -> None:
    cfg = KalmanConfig(min_box_size=1.0, nsa_mode="inv_conf_var")
    state = initiate_kalman((49.9, 49.75, 50.1, 50.25), cfg)
    assert state.mean[2] >= 1.0 and state.mean[3] >= 1.0
    pred = predict_kalman(state, cfg, is_lost=True)
    assert pred.mean[2] >= 1.0 and pred.mean[3] >= 1.0


def test_perspective_tracker_blocks_nested_duplicate_spawn() -> None:
    trk = PerspectiveCBIoUTracker(PerspectiveTrackerConfig(min_consecutive_frames=2))
    outer = _det(100.0, 100.0, 180.0, 280.0, 0.85, cid=0)
    inner = _det(106.0, 175.0, 174.0, 275.0, 0.72, cid=0)
    for f in range(5):
        out = trk.update([outer, inner], frame_idx=f, ts_ms=f * 33, frame_wh=(1280, 720))
    assert len(out) == 1


def test_sdk_kalman_nsa_scaling_and_warp_state() -> None:
    cfg = KalmanConfig(
        use_nsa_kalman=True,
        nsa_alpha_min=0.15,
        nsa_alpha_max=4.0,
        nsa_mode="inv_conf_var",
        min_box_size=1.0,
        init_pos_uses_qp=True,
    )
    st_hi = initiate_kalman((100.0, 200.0, 160.0, 280.0), cfg)
    st_lo = initiate_kalman((100.0, 200.0, 160.0, 280.0), cfg)
    p_hi = predict_kalman(st_hi, cfg, is_lost=False)
    p_lo = predict_kalman(st_lo, cfg, is_lost=False)

    u_hi = update_kalman(p_hi, (104.0, 202.0, 164.0, 282.0), conf=0.95, cfg=cfg)
    u_lo = update_kalman(p_lo, (104.0, 202.0, 164.0, 282.0), conf=0.20, cfg=cfg)
    # High confidence pulls state closer to measurement and yields smaller posterior variance
    assert abs(float(u_hi.mean[0]) - 134.0) < abs(float(u_lo.mean[0]) - 134.0)
    assert float(u_hi.cov[0, 0]) < float(u_lo.cov[0, 0])

    # Identity affine warp leaves state unchanged; translation shifts (xc, yc)
    ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    m_id, c_id = warp_kalman_state(u_hi.mean, u_hi.cov, ident, min_box_size=1.0)
    np.testing.assert_allclose(m_id, u_hi.mean, atol=1e-12)
    np.testing.assert_allclose(c_id, u_hi.cov, atol=1e-12)

    shift = np.array([[1.0, 0.0, 12.5], [0.0, 1.0, -4.0]], dtype=np.float64)
    m_sh, c_sh = warp_kalman_state(u_hi.mean, u_hi.cov, shift, min_box_size=1.0)
    assert float(m_sh[0]) == pytest.approx(float(u_hi.mean[0]) + 12.5)
    assert float(m_sh[1]) == pytest.approx(float(u_hi.mean[1]) - 4.0)
    np.testing.assert_allclose(c_sh, c_sh.T, atol=1e-12)
    x1, y1, x2, y2 = state_to_xyxy(m_sh, min_box_size=1.0)
    assert x2 > x1 and y2 > y1


def test_rust_perspective_tracker_exact_parity_with_python() -> None:
    t_py = PerspectiveCBIoUTracker(PerspectiveTrackerConfig(use_rust_core=False))
    t_rs = PerspectiveCBIoUTracker(PerspectiveTrackerConfig(use_rust_core=True))
    assert t_rs._rust_core is not None

    max_diff = 0.0
    moto_ids: set[int] = set()
    car_ids: set[int] = set()
    for fi in range(36):
        ts = fi * 33
        if fi in (12, 13, 22):
            rp = t_py.predict_only(fi, ts, (1280, 720), is_stride_skip=(fi != 22))
            rr = t_rs.predict_only(fi, ts, (1280, 720), is_stride_skip=(fi != 22))
        else:
            cid_moto = 4 if fi % 5 == 0 else 0
            cid_car = 2 if fi % 6 == 0 else 1
            dets = [
                _det(
                    200.0 + fi * 4.0,
                    320.0 + fi * 1.5,
                    255.0 + fi * 4.0,
                    410.0 + fi * 1.5,
                    0.68,
                    cid=cid_moto,
                ),
                _det(540.0 + fi * 3.0, 240.0, 680.0 + fi * 3.0, 350.0, 0.78, cid=cid_car),
            ]
            if fi >= 6:
                # Low-conf recovery + person on top of motorbike
                dets.append(
                    _det(
                        205.0 + fi * 4.0,
                        315.0 + fi * 1.5,
                        245.0 + fi * 4.0,
                        380.0 + fi * 1.5,
                        0.25,
                        cid=5,
                    )
                )
            rp = t_py.update(dets, frame_idx=fi, ts_ms=ts, frame_wh=(1280, 720))
            rr = t_rs.update(dets, frame_idx=fi, ts_ms=ts, frame_wh=(1280, 720))
        assert len(rp) == len(rr)
        rp_sorted = sorted(rp, key=lambda t: t.track_id)
        rr_sorted = sorted(rr, key=lambda t: t.track_id)
        for a, b in zip(rp_sorted, rr_sorted, strict=True):
            assert a.track_id == b.track_id
            assert a.class_id == b.class_id
            diff = max(abs(x - y) for x, y in zip(a.xyxy, b.xyxy, strict=True))
            max_diff = max(max_diff, diff)
            if a.class_id in (0, 4):
                moto_ids.add(a.track_id)
            elif a.class_id in (1, 2, 3):
                car_ids.add(a.track_id)
    assert max_diff < 1e-10
    # Cross-class compatible recovery should keep single stable ID across {0,4} and {1,2,3}
    assert len(moto_ids) == 1
    assert len(car_ids) == 1


def test_tracker_oru_occlusion_recovery_tentative_coast_and_rust_parity() -> None:
    cfg_py = PerspectiveTrackerConfig(use_rust_core=False, instant_confirm_conf=0.80)
    cfg_rs = PerspectiveTrackerConfig(use_rust_core=True, instant_confirm_conf=0.80)
    t_py = PerspectiveCBIoUTracker(cfg_py)
    t_rs = PerspectiveCBIoUTracker(cfg_rs)
    assert t_rs._rust_core is not None

    max_diff = 0.0
    ids_seen: set[int] = set()
    # Frame 0: tentative at conf=0.58; F1: missed; F2: low-conf 0.35 continuation;
    # F3: confirmed; F4..8: steady; F9..12: 4-frame occlusion; F13..18: ORU re-entry.
    for fi in range(19):
        ts = fi * 33
        if fi == 0:
            dets = [_det(100.0, 300.0, 160.0, 390.0, conf=0.58, cid=0)]
        elif fi == 1:
            dets = []  # tentative coasting keeps track alive
        elif fi == 2:
            dets = [_det(112.0, 302.0, 172.0, 392.0, conf=0.35, cid=0)]  # Stage 4b tentative cont
        elif 3 <= fi <= 8:
            x = 100.0 + fi * 6.0
            y = 300.0 + fi * 1.0
            dets = [_det(x, y, x + 60.0, y + 90.0, conf=0.70, cid=0)]
        elif 9 <= fi <= 12:
            dets = []  # 4-frame occlusion gap
        else:
            x = 100.0 + fi * 6.0
            y = 300.0 + fi * 1.0
            conf = 0.38 if fi == 13 else 0.72  # Stage 3a-ext recovery at tsu=5 then steady
            dets = [_det(x, y, x + 60.0, y + 90.0, conf=conf, cid=0)]
        rp = t_py.update(dets, frame_idx=fi, ts_ms=ts, frame_wh=(1280, 720))
        rr = t_rs.update(dets, frame_idx=fi, ts_ms=ts, frame_wh=(1280, 720))
        assert len(rp) == len(rr)
        for a, b in zip(rp, rr, strict=True):
            assert a.track_id == b.track_id
            assert a.class_id == b.class_id
            max_diff = max(max_diff, max(abs(u - v) for u, v in zip(a.xyxy, b.xyxy, strict=True)))
            ids_seen.add(a.track_id)

    assert max_diff < 1e-10
    assert len(ids_seen) == 1
