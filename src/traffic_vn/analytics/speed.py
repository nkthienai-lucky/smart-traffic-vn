"""Sliding-window Homography speed estimation with strided-pair median filtering."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from traffic_vn.analytics.homography import HomographyProjector
from traffic_vn.schemas import SpeedConfig, SpeedSample, TrackState


def _fast_median_1d(arr: np.ndarray) -> float:
    """Linear-time median of a non-empty 1D array without np.median ureduce overhead."""
    n = int(arr.shape[0])
    if n == 1:
        return float(arr[0])
    mid = n // 2
    if n % 2 == 1:
        return float(np.partition(arr, mid)[mid])
    part = np.partition(arr, (mid - 1, mid))
    return 0.5 * (float(part[mid - 1]) + float(part[mid]))


class SlidingWindowSpeedEstimator:
    """Computes far-field-guarded sliding-window median speed (km/h) per track."""

    def __init__(self, projector: HomographyProjector, config: SpeedConfig) -> None:
        self._projector = projector
        self._cfg = config
        self._history: dict[int, deque[tuple[int, float, float]]] = {}
        self._last_seen_ts_ms: dict[int, int] = {}

    def update(self, track: TrackState) -> SpeedSample:
        """Update per-track spatial buffer (when not coasting) and compute speed in km/h."""
        tid = int(track.track_id)
        ts_ms = int(track.ts_ms)
        self._last_seen_ts_ms[tid] = max(self._last_seen_ts_ms.get(tid, ts_ms), ts_ms)

        u, v = self._projector.footpoint_from_xyxy(track.xyxy)
        world_xy, m_per_px, in_roi, reject_reason = self._projector.evaluate_point(
            u,
            v,
            max_meters_per_pixel=self._cfg.max_meters_per_pixel,
        )

        if track.time_since_update > 0:
            return SpeedSample.model_construct(
                track_id=tid,
                frame_idx=track.frame_idx,
                ts_ms=ts_ms,
                world_xy_m=world_xy,
                meters_per_pixel=m_per_px,
                in_speed_roi=in_roi,
                speed_kmh=None,
                rejected_reason="coasting",
            )

        if reject_reason is not None or world_xy is None:
            return SpeedSample.model_construct(
                track_id=tid,
                frame_idx=track.frame_idx,
                ts_ms=ts_ms,
                world_xy_m=world_xy,
                meters_per_pixel=m_per_px,
                in_speed_roi=in_roi,
                speed_kmh=None,
                rejected_reason=reject_reason or "behind_horizon",
            )

        hist = self._history.setdefault(tid, deque())
        if hist:
            prev_ts = hist[-1][0]
            if ts_ms < prev_ts:
                hist.clear()
            elif ts_ms == prev_ts:
                # Ignore duplicate timestamp without clearing existing history.
                return self._compute_sample(tid, track, world_xy, m_per_px, in_roi, hist)

        hist.append((ts_ms, world_xy[0], world_xy[1]))
        cutoff_ms = ts_ms - int(round(self._cfg.window_sec * 1000.0))
        while hist and hist[0][0] < cutoff_ms:
            hist.popleft()

        return self._compute_sample(tid, track, world_xy, m_per_px, in_roi, hist)

    def _compute_sample(
        self,
        tid: int,
        track: TrackState,
        world_xy: tuple[float, float],
        m_per_px: float | None,
        in_roi: bool,
        hist: deque[tuple[int, float, float]],
    ) -> SpeedSample:
        min_win_ms = self._cfg.min_window_sec * 1000.0
        if len(hist) < self._cfg.min_samples or (hist[-1][0] - hist[0][0]) < min_win_ms:
            return SpeedSample.model_construct(
                track_id=tid,
                frame_idx=track.frame_idx,
                ts_ms=track.ts_ms,
                world_xy_m=world_xy,
                meters_per_pixel=m_per_px,
                in_speed_roi=in_roi,
                speed_kmh=None,
                rejected_reason="insufficient_window",
            )

        arr = np.asarray(hist, dtype=np.float64)
        t_arr = arr[:, 0]
        x_arr = arr[:, 1]
        y_arr = arr[:, 2]

        min_pair_ms = self._cfg.min_pair_dt_sec * 1000.0
        dt_mat = t_arr[None, :] - t_arr[:, None]
        valid = dt_mat >= min_pair_ms

        if bool(np.any(valid)):
            dx = x_arr[None, :] - x_arr[:, None]
            dy = y_arr[None, :] - y_arr[:, None]
            dt_s = dt_mat[valid] / 1000.0
            vx = dx[valid] / dt_s
            vy = dy[valid] / dt_s
            finite_mask = np.isfinite(vx) & np.isfinite(vy)
            if not bool(np.any(finite_mask)):
                return SpeedSample.model_construct(
                    track_id=tid,
                    frame_idx=track.frame_idx,
                    ts_ms=track.ts_ms,
                    world_xy_m=world_xy,
                    meters_per_pixel=m_per_px,
                    in_speed_roi=in_roi,
                    speed_kmh=None,
                    rejected_reason="implausible_speed",
                )
            med_vx = _fast_median_1d(vx[finite_mask])
            med_vy = _fast_median_1d(vy[finite_mask])
            median_kmh = math.hypot(med_vx, med_vy) * 3.6
        else:
            dt_ms = float(t_arr[-1] - t_arr[0])
            if dt_ms <= 0.0:
                return SpeedSample.model_construct(
                    track_id=tid,
                    frame_idx=track.frame_idx,
                    ts_ms=track.ts_ms,
                    world_xy_m=world_xy,
                    meters_per_pixel=m_per_px,
                    in_speed_roi=in_roi,
                    speed_kmh=None,
                    rejected_reason="insufficient_window",
                )
            dist_m = math.hypot(float(x_arr[-1] - x_arr[0]), float(y_arr[-1] - y_arr[0]))
            median_kmh = (dist_m / (dt_ms / 1000.0)) * 3.6
        if not math.isfinite(median_kmh) or median_kmh > float(self._cfg.max_plausible_kmh):
            return SpeedSample.model_construct(
                track_id=tid,
                frame_idx=track.frame_idx,
                ts_ms=track.ts_ms,
                world_xy_m=world_xy,
                meters_per_pixel=m_per_px,
                in_speed_roi=in_roi,
                speed_kmh=None,
                rejected_reason="implausible_speed",
            )

        return SpeedSample.model_construct(
            track_id=tid,
            frame_idx=track.frame_idx,
            ts_ms=track.ts_ms,
            world_xy_m=world_xy,
            meters_per_pixel=m_per_px,
            in_speed_roi=in_roi,
            speed_kmh=max(0.0, median_kmh),
            rejected_reason=None,
        )

    def prune_stale_tracks(self, cutoff_ts_ms: int) -> None:
        """Evict track histories whose last observation precedes cutoff_ts_ms."""
        stale_ids = [
            tid for tid, last_ts in self._last_seen_ts_ms.items() if last_ts < cutoff_ts_ms
        ]
        for tid in stale_ids:
            self._last_seen_ts_ms.pop(tid, None)
            self._history.pop(tid, None)

    def active_track_buffer_count(self) -> int:
        """Return number of tracks retained in internal buffers (for leak testing)."""
        return len(self._history)
