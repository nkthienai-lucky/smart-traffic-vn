"""Spatial-temporal traffic analytics: Homography, speed, flow counting, and Violation FSM."""

from __future__ import annotations

from traffic_vn.analytics.counting import LineCrossingCounter
from traffic_vn.analytics.homography import (
    HomographyProjector,
    load_camera_config,
    point_in_polygon,
)
from traffic_vn.analytics.pipeline import TrafficAnalyticsEngine
from traffic_vn.analytics.speed import SlidingWindowSpeedEstimator
from traffic_vn.analytics.violations import ViolationFSM

__all__ = [
    "HomographyProjector",
    "LineCrossingCounter",
    "SlidingWindowSpeedEstimator",
    "TrafficAnalyticsEngine",
    "ViolationFSM",
    "load_camera_config",
    "point_in_polygon",
]
