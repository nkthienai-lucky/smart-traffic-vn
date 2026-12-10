"""Hypothesis property-based invariant tests for M4 analytics safety and bounds."""

from __future__ import annotations

import math

from hypothesis import given, settings
from hypothesis import strategies as st

from traffic_vn.analytics.pipeline import TrafficAnalyticsEngine
from traffic_vn.schemas import (
    CameraCalibrationConfig,
    CountingLineConfig,
    HomographyCorrespondence,
    LaneZoneConfig,
    NoStopZoneConfig,
    SpeedConfig,
    TrackState,
)


def _build_engine() -> TrafficAnalyticsEngine:
    cfg = CameraCalibrationConfig(
        camera_id="prop_cam",
        calibration_mode="synthetic_gt",
        reference_width=1920,
        reference_height=1080,
        correspondences=[
            HomographyCorrespondence(image_norm=(0.15, 0.90), world_m=(0.0, 0.0)),
            HomographyCorrespondence(image_norm=(0.85, 0.90), world_m=(10.5, 0.0)),
            HomographyCorrespondence(image_norm=(0.40, 0.25), world_m=(0.0, 35.0)),
            HomographyCorrespondence(image_norm=(0.65, 0.25), world_m=(10.5, 35.0)),
        ],
        speed_roi_norm=[(0.15, 0.90), (0.85, 0.90), (0.65, 0.25), (0.40, 0.25)],
        speed=SpeedConfig(max_plausible_kmh=140.0),
        counting_lines=[CountingLineConfig(line_id="l1", p1_norm=(0.2, 0.55), p2_norm=(0.8, 0.55))],
        lane_zones=[
            LaneZoneConfig(
                zone_id="z1",
                polygon_norm=[(0.15, 0.90), (0.85, 0.90), (0.65, 0.25), (0.40, 0.25)],
                allowed_classes=(1, 2, 3),
                allowed_direction_world=(0.0, 1.0),
            )
        ],
        no_stop_zones=[
            NoStopZoneConfig(
                zone_id="ns1",
                polygon_norm=[(0.65, 0.85), (0.82, 0.85), (0.70, 0.45), (0.58, 0.45)],
                dwell_threshold_sec=1.0,
            )
        ],
    )
    return TrafficAnalyticsEngine(cfg, frame_width=1920, frame_height=1080)


@settings(max_examples=40, deadline=None)
@given(
    pts=st.lists(
        st.tuples(
            st.floats(min_value=50.0, max_value=1870.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=10.0, max_value=1070.0, allow_nan=False, allow_infinity=False),
            st.integers(min_value=0, max_value=5),
        ),
        min_size=1,
        max_size=25,
    )
)
def test_arbitrary_trajectories_never_produce_invalid_speeds_or_negative_counts(
    pts: list[tuple[float, float, int]],
) -> None:
    engine = _build_engine()
    emitted_ids: set[str] = set()

    for idx, (cx, y2, cls_id) in enumerate(pts):
        ts_ms = idx * 100
        tr = TrackState(
            track_id=1,
            frame_idx=idx,
            ts_ms=ts_ms,
            xyxy=(cx - 15.0, max(0.0, y2 - 30.0), cx + 15.0, y2),
            conf=0.85,
            class_id=cls_id,  # type: ignore[arg-type]
            age_frames=idx + 1,
            time_since_update=0,
        )
        res = engine.process_frame([tr], frame_idx=idx, ts_ms=ts_ms)
        sample = res.speeds[1]
        if sample.speed_kmh is not None:
            assert math.isfinite(sample.speed_kmh)
            assert 0.0 <= sample.speed_kmh <= 140.0
        for ev in res.new_violations:
            assert ev.event_id not in emitted_ids
            emitted_ids.add(ev.event_id)
        for dir_map in res.flow_totals.values():
            for class_map in dir_map.values():
                for count in class_map.values():
                    assert count >= 0
