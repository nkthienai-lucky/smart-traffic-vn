"""Config-driven factory for single-camera trackers."""

from __future__ import annotations

from traffic_vn.schemas import PerspectiveTrackerConfig, TrackerConfig
from traffic_vn.tracking.baseline_bytetrack import BaselineByteTrack
from traffic_vn.tracking.perspective_tracker import PerspectiveCBIoUTracker, TrackerProtocol


def create_tracker(
    cfg: TrackerConfig | None = None,
    *,
    effective_fps: float | None = None,
) -> TrackerProtocol:
    """Instantiate baseline_bytetrack, cbiou_nsa, or perspective_cbiou_nsa tracker."""
    resolved = cfg if cfg is not None else TrackerConfig()
    params = resolved.params
    if effective_fps is not None:
        params = params.model_copy(update={"effective_fps": effective_fps})

    if resolved.kind == "baseline_bytetrack":
        return BaselineByteTrack(
            high_conf=params.high_conf,
            conf_low=params.conf_low,
            activation_thres=params.activation_thres,
            iou_thres=params.min_biou_s1,
            min_consecutive_frames=params.min_consecutive_frames,
            lost_track_buffer_sec=params.lost_track_buffer_sec,
            effective_fps=params.effective_fps,
        )

    if resolved.kind == "cbiou_nsa":
        flat_params: PerspectiveTrackerConfig = params.model_copy(
            update={"perspective_enabled": False}
        )
        return PerspectiveCBIoUTracker(flat_params)

    return PerspectiveCBIoUTracker(params)
