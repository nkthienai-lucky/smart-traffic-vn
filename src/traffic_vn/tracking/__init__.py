"""Single-camera tracking algorithms."""

from traffic_vn.tracking.baseline_bytetrack import BaselineByteTrack
from traffic_vn.tracking.factory import create_tracker
from traffic_vn.tracking.perspective_tracker import PerspectiveCBIoUTracker, TrackerProtocol

__all__ = [
    "BaselineByteTrack",
    "PerspectiveCBIoUTracker",
    "TrackerProtocol",
    "create_tracker",
]
