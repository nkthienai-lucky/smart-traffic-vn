"""Lightweight frame-difference MotionGate backed by cv_edge_sdk.ingest.motion_gate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from cv_edge_sdk.ingest import BatchCpuMotionGate, GpuMotionGate
from cv_edge_sdk.ingest.motion_gate import MotionGate as SdkMotionGate
from cv_edge_sdk.ingest.motion_gate import MotionGateConfig as SdkMotionGateConfig

from traffic_vn.schemas import MotionGateConfig


@dataclass(frozen=True, slots=True)
class MotionGateDecision:
    """Result of evaluating MotionGate on the current frame."""

    should_detect: bool
    changed_ratio: float
    reason: str


class MotionGate:
    """Downsampled frame-difference motion gate with hysteresis and periodic force-refresh."""

    def __init__(self, config: MotionGateConfig) -> None:
        self._cfg = config
        self._sdk = SdkMotionGate(
            SdkMotionGateConfig(
                enabled=bool(config.enabled),
                downscale_width=int(config.downscale_width),
                downscale_height=int(config.downscale_height),
                pixel_diff_threshold=int(config.pixel_diff_threshold),
                min_changed_ratio=float(config.min_changed_ratio),
                hold_frames=int(config.hold_frames),
                max_skip_frames=int(config.max_skip_frames),
                blur_ksize=getattr(config, "blur_ksize", None),
            )
        )

    def reset(self) -> None:
        """Reset internal reference frame and hysteresis counters."""
        self._sdk.reset()

    def step_luma(self, y_plane: np.ndarray) -> MotionGateDecision:
        """Evaluate whether detector should execute directly on a 2D Y-plane/grayscale buffer."""
        dec = self._sdk.evaluate_luma(y_plane)
        reason = "gate_disabled" if dec.reason == "disabled" else dec.reason
        return MotionGateDecision(
            should_detect=dec.should_run_detector,
            changed_ratio=dec.changed_ratio,
            reason=reason,
        )

    def step(self, frame_bgr: np.ndarray) -> MotionGateDecision:
        """Evaluate whether detector should execute on this frame."""
        dec = self._sdk.evaluate(frame_bgr)
        reason = "gate_disabled" if dec.reason == "disabled" else dec.reason
        return MotionGateDecision(
            should_detect=dec.should_run_detector,
            changed_ratio=dec.changed_ratio,
            reason=reason,
        )


__all__ = ["BatchCpuMotionGate", "GpuMotionGate", "MotionGate", "MotionGateDecision"]
