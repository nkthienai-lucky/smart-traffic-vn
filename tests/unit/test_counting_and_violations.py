"""Unit tests for M4 two-way line crossing counter and Anti-False-Alarm Violation FSM."""

from __future__ import annotations

from traffic_vn.analytics.pipeline import TrafficAnalyticsEngine
from traffic_vn.schemas import (
    CameraCalibrationConfig,
    CountingLineConfig,
    HomographyCorrespondence,
    LaneZoneConfig,
    NoStopZoneConfig,
    SpeedConfig,
    TrackPlateState,
    TrackState,
    ViolationRulesConfig,
)


def _make_topdown_config() -> CameraCalibrationConfig:
    """Create 100 px/m top-down virtual camera (1000x1000 px = 10m x 10m road, +Y up)."""
    # (0,1000)->(0,0), (1000,1000)->(10,0), (0,0)->(0,10), (1000,0)->(10,10)
    return CameraCalibrationConfig(
        camera_id="unit_topdown",
        calibration_mode="synthetic_gt",
        reference_width=1000,
        reference_height=1000,
        correspondences=[
            HomographyCorrespondence(image_norm=(0.0, 1.0), world_m=(0.0, 0.0)),
            HomographyCorrespondence(image_norm=(1.0, 1.0), world_m=(10.0, 0.0)),
            HomographyCorrespondence(image_norm=(0.0, 0.0), world_m=(0.0, 10.0)),
            HomographyCorrespondence(image_norm=(1.0, 0.0), world_m=(10.0, 10.0)),
        ],
        speed_roi_norm=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        default_speed_limit_kmh=60.0,
        track_stale_sec=2.0,
        speed=SpeedConfig(
            window_sec=1.2,
            min_window_sec=0.4,
            min_samples=5,
            min_pair_dt_sec=0.20,
            max_meters_per_pixel=0.50,
            max_plausible_kmh=140.0,
        ),
        violations=ViolationRulesConfig(
            wrong_way_min_angle_deg=135.0,
            wrong_way_min_frames=5,
            wrong_way_min_dist_m=2.0,
            wrong_way_window_sec=4.0,
            wrong_lane_min_sec=0.8,
            wrong_lane_min_frames=5,
            illegal_stop_max_kmh=2.0,
            illegal_stop_max_drift_m=0.8,
            illegal_stop_min_frames=5,
            overspeed_tolerance_kmh=5.0,
            overspeed_min_frames=5,
            suspect_grace_misses=1,
            resolve_grace_frames=3,
        ),
        counting_lines=[
            CountingLineConfig(
                line_id="midline",
                p1_norm=(0.1, 0.5),
                p2_norm=(0.9, 0.5),
                in_label="toward_cam",
                out_label="away_from_cam",
                cooldown_sec=2.0,
                min_step_px=2.0,
            )
        ],
        lane_zones=[
            LaneZoneConfig(
                zone_id="car_only_left",
                polygon_norm=[(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)],
                allowed_classes=(1, 2, 3),
                allowed_direction_world=(
                    0.0,
                    1.0,
                ),  # Legal traffic goes +Y (up in image, y px shrinks)
                speed_limit_kmh=50.0,
            ),
            LaneZoneConfig(
                zone_id="mixed_right",
                polygon_norm=[(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)],
                allowed_classes=(0, 1, 2, 3, 4),
                allowed_direction_world=(0.0, 1.0),
                speed_limit_kmh=60.0,
            ),
        ],
        no_stop_zones=[
            NoStopZoneConfig(
                zone_id="curb_no_stop",
                polygon_norm=[(0.75, 0.1), (0.98, 0.1), (0.98, 0.9), (0.75, 0.9)],
                applicable_classes=(1, 2, 3),
                dwell_threshold_sec=1.5,
            )
        ],
    )


def _track(
    tid: int,
    *,
    cx: float,
    bottom_y: float,
    class_id: int = 1,
    frame_idx: int = 0,
    ts_ms: int = 0,
    time_since_update: int = 0,
) -> TrackState:
    return TrackState(
        track_id=tid,
        frame_idx=frame_idx,
        ts_ms=ts_ms,
        xyxy=(cx - 20.0, max(0.0, bottom_y - 40.0), cx + 20.0, bottom_y),
        conf=0.92,
        class_id=class_id,  # type: ignore[arg-type]
        age_frames=frame_idx + 1,
        time_since_update=time_since_update,
    )


def test_two_way_line_crossing_cooldown_and_slow_crawl() -> None:
    cfg = _make_topdown_config()
    engine = TrafficAnalyticsEngine(cfg, frame_width=1000, frame_height=1000)

    # Start at ts_ms = 0 specifically to test absence of sentinel-0 cooldown bug.
    # Track 1 crosses y=490 -> y=510 (toward_cam), then oscillates within cooldown.
    # Track 2 crawls 0.5 px/frame across y=500 (< min_step_px=2.0) and MUST still count.
    events = []
    for i, (y1, y2) in enumerate(
        [
            (490.0, 499.0),
            (505.0, 499.5),  # Track 1 crosses (+1 toward_cam) at ts=100ms
            (496.0, 500.0),  # Track 1 bounces within cooldown -> ignored!
            (506.0, 500.5),  # Track 1 bounces again within cooldown
            (506.0, 501.2),  # Track 2 crawled past anchor (cum diff 2.2 >= 2.0) -> +1 toward_cam!
        ]
    ):
        ts = i * 100
        res = engine.process_frame(
            [
                _track(1, cx=300.0, bottom_y=y1, class_id=0, frame_idx=i, ts_ms=ts),
                _track(2, cx=700.0, bottom_y=y2, class_id=1, frame_idx=i, ts_ms=ts),
            ],
            frame_idx=i,
            ts_ms=ts,
        )
        events.extend(res.new_flow_events)

    assert len(events) == 2
    assert (
        events[0].track_id == 1
        and events[0].direction == "toward_cam"
        and events[0].class_name == "motorbike"
    )
    assert (
        events[1].track_id == 2
        and events[1].direction == "toward_cam"
        and events[1].class_name == "car"
    )

    # After cooldown expires (ts >= 2200ms), track 1 crossing upward counts away_from_cam.
    res_out = engine.process_frame(
        [_track(1, cx=300.0, bottom_y=480.0, class_id=0, frame_idx=10, ts_ms=2500)],
        frame_idx=10,
        ts_ms=2500,
    )
    assert len(res_out.new_flow_events) == 1
    assert res_out.new_flow_events[0].direction == "away_from_cam"
    assert res_out.flow_totals["midline"]["toward_cam"] == {"motorbike": 1, "car": 1}
    assert res_out.flow_totals["midline"]["away_from_cam"] == {"motorbike": 1}


def test_wrong_way_fsm_with_1frame_miss_ttl_and_late_plate_update() -> None:
    cfg = _make_topdown_config()
    engine = TrafficAnalyticsEngine(cfg, frame_width=1000, frame_height=1000)

    confirmed_events = []
    plate_updates = []
    states_history = []

    # Legal direction in mixed_right is +Y (y_px decreases). Move downward (-Y world).
    # Frame 3 simulates a 1-frame detector miss so TTL preserves ongoing SUSPECT state.
    for f in range(12):
        ts = f * 150
        y_px = 200.0 + f * 50.0  # 0.5m per 150ms step -> reaches 2.5m by frame 5
        if f == 3:
            res = engine.process_frame([], None, frame_idx=f, ts_ms=ts)
        else:
            plates = (
                {
                    10: TrackPlateState(
                        track_id=10,
                        status="CONFIRMED",
                        plate_text="30H12345",
                        conf=0.95,
                        locked=True,
                    )
                }
                if f == 9
                else None
            )
            res = engine.process_frame(
                [_track(10, cx=650.0, bottom_y=y_px, class_id=1, frame_idx=f, ts_ms=ts)],
                plate_states=plates,
                frame_idx=f,
                ts_ms=ts,
            )
        confirmed_events.extend(res.new_violations)
        plate_updates.extend(res.plate_updates)
        if res.active_fsm_states:
            states_history.append(res.active_fsm_states)

    ww_events = [e for e in confirmed_events if e.violation_type == "WRONG_WAY"]
    assert len(ww_events) == 1
    assert ww_events[0].plate_text is None
    assert len(plate_updates) == 1
    assert plate_updates[0].event_id == ww_events[0].event_id
    assert plate_updates[0].plate_text == "30H12345"

    # Drive legally (+Y upward) for resolve_grace_frames=3 -> transitions CONFIRMED -> RESOLVED.
    resolved_seen = False
    for f in range(12, 22):
        ts = f * 150
        y_px = 800.0 - (f - 12) * 60.0
        res = engine.process_frame(
            [_track(10, cx=650.0, bottom_y=y_px, class_id=1, frame_idx=f, ts_ms=ts)],
            frame_idx=f,
            ts_ms=ts,
        )
        assert not [e for e in res.new_violations if e.violation_type == "WRONG_WAY"]
        if res.active_fsm_states.get("t10:WRONG_WAY:mixed_right") == "RESOLVED":
            resolved_seen = True
    assert resolved_seen


def test_wrong_lane_overspeed_and_illegal_stop_with_anti_fa_and_pruning() -> None:
    cfg = _make_topdown_config()
    engine = TrafficAnalyticsEngine(cfg, frame_width=1000, frame_height=1000)

    all_violations = []
    cfg_os = _make_topdown_config().model_copy(
        update={
            "lane_zones": [
                LaneZoneConfig(
                    zone_id="car_only_left",
                    polygon_norm=[(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)],
                    allowed_classes=(1, 2, 3),
                    allowed_direction_world=(0.0, 1.0),
                    speed_limit_kmh=25.0,
                )
            ]
        }
    )
    engine2 = TrafficAnalyticsEngine(cfg_os, frame_width=1000, frame_height=1000)

    for f in range(15):
        t_list = [
            # Track 20: motorbike in car_only_left moving 60 px / 50ms = 43.2 km/h (> 25+5).
            _track(20, cx=250.0, bottom_y=960.0 - f * 60.0, class_id=0, frame_idx=f, ts_ms=f * 50),
            # Legal car moving 20 px / 50ms = 14.4 km/h in car_only_left -> 0 violations.
            _track(21, cx=300.0, bottom_y=960.0 - f * 20.0, class_id=1, frame_idx=f, ts_ms=f * 50),
        ]
        res = engine2.process_frame(t_list, frame_idx=f, ts_ms=f * 50)
        all_violations.extend(res.new_violations)

    # Finish wrong_lane_min_sec (>=0.8s) for Track 20 by dwelling slightly longer
    for f in range(15, 22):
        ts = f * 50  # up to 1050ms
        res = engine2.process_frame(
            [
                _track(
                    20,
                    cx=250.0,
                    bottom_y=120.0 - (f - 15) * 15.0,
                    class_id=0,
                    frame_idx=f,
                    ts_ms=ts,
                ),
                _track(
                    21,
                    cx=300.0,
                    bottom_y=660.0 - (f - 15) * 20.0,
                    class_id=1,
                    frame_idx=f,
                    ts_ms=ts,
                ),
            ],
            frame_idx=f,
            ts_ms=ts,
        )
        all_violations.extend(res.new_violations)

    v_types_20 = {v.violation_type for v in all_violations if v.track_id == 20}
    v_types_21 = {v.violation_type for v in all_violations if v.track_id == 21}
    assert "OVERSPEED" in v_types_20
    assert "WRONG_LANE" in v_types_20
    assert len(v_types_21) == 0

    # Test ILLEGAL_STOP vs brief stop + TTL pruning.
    all_stop_v = []
    for f in range(12):
        ts = f * 250  # 0..2750 ms (> 1.5s dwell threshold)
        tracks = [
            _track(22, cx=860.0, bottom_y=500.0, class_id=3, frame_idx=f, ts_ms=ts),
        ]
        if f < 3:
            # Track 23 stops briefly for only 500ms -> anti-FA rejects!
            tracks.append(_track(23, cx=860.0, bottom_y=650.0, class_id=1, frame_idx=f, ts_ms=ts))
        elif f == 4:
            # Moves out fast!
            tracks.append(_track(23, cx=600.0, bottom_y=650.0, class_id=1, frame_idx=f, ts_ms=ts))
        res = engine.process_frame(tracks, frame_idx=f, ts_ms=ts)
        all_stop_v.extend(res.new_violations)

    assert [v.track_id for v in all_stop_v] == [22]
    assert all_stop_v[0].violation_type == "ILLEGAL_STOP"

    # Advance > track_stale_sec (2.0s) with empty frames -> all buffers must prune cleanly to 0!
    engine.process_frame([], frame_idx=50, ts_ms=10_000)
    assert engine.speed_estimator.active_track_buffer_count() == 0
    assert engine.line_counter.active_track_buffer_count() == 0
    assert engine.violation_fsm.active_track_buffer_count() == 0


def test_person_excluded_from_flow_counting_and_vehicle_violations() -> None:
    cfg = _make_topdown_config().model_copy(
        update={
            "lane_zones": [
                LaneZoneConfig(
                    zone_id="car_only",
                    polygon_norm=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
                    allowed_classes=(1, 2, 3),
                    allowed_direction_world=(0.0, 1.0),
                    speed_limit_kmh=25.0,
                )
            ]
        }
    )
    engine = TrafficAnalyticsEngine(cfg, frame_width=1000, frame_height=1000)
    all_flow = []
    all_vios = []
    # Fast upward person inside car-only lane -> excluded from flow and violations
    for f in range(10):
        ts = f * 100
        y_px = 900.0 - f * 70.0
        res = engine.process_frame(
            [_track(99, cx=500.0, bottom_y=y_px, class_id=5, frame_idx=f, ts_ms=ts)],
            frame_idx=f,
            ts_ms=ts,
        )
        all_flow.extend(res.new_flow_events)
        all_vios.extend(res.new_violations)

    assert all_flow == []
    assert all_vios == []
