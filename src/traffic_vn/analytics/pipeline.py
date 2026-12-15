"""Unified TrafficAnalyticsEngine composing Homography, Speed, Flow Counting, and Violations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from traffic_vn.analytics.counting import LineCrossingCounter
from traffic_vn.analytics.homography import HomographyProjector
from traffic_vn.analytics.speed import SlidingWindowSpeedEstimator
from traffic_vn.analytics.violations import ViolationFSM
from traffic_vn.errors import ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.schemas import (
    AnalyticsFrameResult,
    CameraCalibrationConfig,
    SpeedSample,
    TrackPlateState,
    TrackState,
)


class TrafficAnalyticsEngine:
    """Single-camera spatial-temporal analytics orchestrator (CPU-clean, zero torch/ultralytics)."""

    def __init__(
        self,
        config: CameraCalibrationConfig,
        frame_width: int,
        frame_height: int,
        *,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._config = config
        self._logger = logger or get_logger("traffic_analytics")
        self.projector = HomographyProjector(
            config, frame_width=frame_width, frame_height=frame_height
        )
        self.speed_estimator = SlidingWindowSpeedEstimator(self.projector, config.speed)
        self.line_counter = LineCrossingCounter(
            config.camera_id,
            config.counting_lines,
            frame_width=frame_width,
            frame_height=frame_height,
            reference_width=config.reference_width,
            reference_height=config.reference_height,
        )
        self.violation_fsm = ViolationFSM(
            self.projector,
            config,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        self._last_seen_ts_ms: dict[int, int] = {}

    def process_frame(
        self,
        tracks: Sequence[TrackState],
        plate_states: Mapping[int, TrackPlateState] | None = None,
        *,
        frame_idx: int,
        ts_ms: int,
    ) -> AnalyticsFrameResult:
        """Process one frame of tracked vehicles and return speeds, flow counts, and violations."""
        speeds: dict[int, SpeedSample] = {}
        rejected_calib_reasons: list[str] = []

        for tr in tracks:
            tid = int(tr.track_id)
            self._last_seen_ts_ms[tid] = max(self._last_seen_ts_ms.get(tid, ts_ms), ts_ms)
            sample = self.speed_estimator.update(tr)
            speeds[tid] = sample
            if sample.rejected_reason in {"behind_horizon", "far_field_jacobian"}:
                rejected_calib_reasons.append(sample.rejected_reason)

        if rejected_calib_reasons:
            self._logger.warning(
                "Far-field or horizon point excluded from speed estimation",
                cam_id=self._config.camera_id,
                frame_id=frame_idx,
                error_code=ErrorCode.CV_CALIB_001.value,
                context={
                    "rejected_tracks": len(rejected_calib_reasons),
                    "reasons": sorted(set(rejected_calib_reasons)),
                },
            )

        new_flow_events = self.line_counter.update(tracks, frame_idx=frame_idx, ts_ms=ts_ms)
        new_violations, plate_updates, fsm_states = self.violation_fsm.update(
            tracks,
            speeds,
            plate_states,
            frame_idx=frame_idx,
            ts_ms=ts_ms,
        )

        # Prune per-track buffers after track_stale_sec (protects against 1-frame misses).
        cutoff_ts_ms = int(ts_ms) - int(round(self._config.track_stale_sec * 1000.0))
        if cutoff_ts_ms > 0:
            stale_ids = [
                tid for tid, last_ts in self._last_seen_ts_ms.items() if last_ts < cutoff_ts_ms
            ]
            if stale_ids:
                for tid in stale_ids:
                    self._last_seen_ts_ms.pop(tid, None)
                self.speed_estimator.prune_stale_tracks(cutoff_ts_ms)
                self.line_counter.prune_stale_tracks(cutoff_ts_ms)
                self.violation_fsm.prune_stale_tracks(cutoff_ts_ms)

        return AnalyticsFrameResult.model_construct(
            camera_id=self._config.camera_id,
            frame_idx=frame_idx,
            ts_ms=ts_ms,
            speeds=speeds,
            new_flow_events=new_flow_events,
            new_violations=new_violations,
            plate_updates=plate_updates,
            flow_totals=self.line_counter.totals_snapshot(),
            active_fsm_states=fsm_states,
        )
