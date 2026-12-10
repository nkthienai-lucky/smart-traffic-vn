"""Detector protocols, budget guards, and runtime backends."""

from traffic_vn.detectors.base import BaseDetector, sanitize_raw_detections, validate_detections
from traffic_vn.detectors.budget import check_nano_budget, count_onnx_params

__all__ = [
    "BaseDetector",
    "check_nano_budget",
    "count_onnx_params",
    "sanitize_raw_detections",
    "validate_detections",
]
