"""Lightweight frame-difference MotionGate for Edge CPU/NPU detector gating."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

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
        self._prev_gray: np.ndarray | None = None
        self._hold_remaining = 0
        self._consecutive_skipped = 0

    def reset(self) -> None:
        """Reset internal reference frame and hysteresis counters."""
        self._prev_gray = None
        self._hold_remaining = 0
        self._consecutive_skipped = 0

    def step(self, frame_bgr: np.ndarray) -> MotionGateDecision:
        """Evaluate whether detector should execute on this frame."""
        if not self._cfg.enabled:
            return MotionGateDecision(should_detect=True, changed_ratio=1.0, reason="gate_disabled")

        small = cv2.resize(
            frame_bgr,
            (self._cfg.downscale_width, self._cfg.downscale_height),
            interpolation=cv2.INTER_AREA,
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0.0)

        if self._prev_gray is None:
            self._prev_gray = blurred
            self._hold_remaining = self._cfg.hold_frames
            self._consecutive_skipped = 0
            return MotionGateDecision(should_detect=True, changed_ratio=1.0, reason="warmup")

        diff = cv2.absdiff(blurred, self._prev_gray)
        changed_ratio = float(np.mean(diff >= int(self._cfg.pixel_diff_threshold)))
        self._prev_gray = blurred

        if changed_ratio >= float(self._cfg.min_changed_ratio):
            self._hold_remaining = int(self._cfg.hold_frames)
            self._consecutive_skipped = 0
            return MotionGateDecision(
                should_detect=True, changed_ratio=changed_ratio, reason="motion"
            )

        if self._hold_remaining > 0:
            self._hold_remaining -= 1
            self._consecutive_skipped = 0
            return MotionGateDecision(
                should_detect=True, changed_ratio=changed_ratio, reason="hysteresis_hold"
            )

        if self._consecutive_skipped >= int(self._cfg.max_skip_frames):
            self._consecutive_skipped = 0
            return MotionGateDecision(
                should_detect=True, changed_ratio=changed_ratio, reason="periodic_refresh"
            )

        self._consecutive_skipped += 1
        return MotionGateDecision(
            should_detect=False, changed_ratio=changed_ratio, reason="static_skip"
        )
