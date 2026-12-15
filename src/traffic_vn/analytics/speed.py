"""Sliding-window Homography speed estimation with strided-pair median filtering."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from traffic_vn.analytics.homography import HomographyProjector
from traffic_vn.schemas import SpeedConfig, SpeedRejectReason, SpeedSample, TrackState

_OBJ_NEW = object.__new__
_SPEED_SAMPLE_FIELDS: frozenset[str] = frozenset(
    {
        "track_id",
        "frame_idx",
        "ts_ms",
        "world_xy_m",
        "meters_per_pixel",
        "in_speed_roi",
        "speed_kmh",
        "rejected_reason",
    }
)


def _fast_speed_sample(
    track_id: int,
    frame_idx: int,
    ts_ms: int,
    world_xy_m: tuple[float, float] | None,
    meters_per_pixel: float | None,
    in_speed_roi: bool,
    speed_kmh: float | None,
    rejected_reason: SpeedRejectReason | None,
) -> SpeedSample:
    m = _OBJ_NEW(SpeedSample)
    object.__setattr__(
        m,
        "__dict__",
        {
            "track_id": track_id,
            "frame_idx": frame_idx,
            "ts_ms": ts_ms,
            "world_xy_m": world_xy_m,
            "meters_per_pixel": meters_per_pixel,
            "in_speed_roi": in_speed_roi,
            "speed_kmh": speed_kmh,
            "rejected_reason": rejected_reason,
        },
    )
    object.__setattr__(m, "__pydantic_fields_set__", set(_SPEED_SAMPLE_FIELDS))
    return m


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

        if track.time_since_update > 0:
            return _fast_speed_sample(
                tid,
                track.frame_idx,
                ts_ms,
                None,
                None,
                False,
                None,
                "coasting",
            )

        u, v = self._projector.footpoint_from_xyxy(track.xyxy)
        world_xy, m_per_px, in_roi, reject_reason = self._projector.evaluate_point(
            u,
            v,
            max_meters_per_pixel=self._cfg.max_meters_per_pixel,
        )

        if reject_reason is not None or world_xy is None:
            return _fast_speed_sample(
                tid,
                track.frame_idx,
                ts_ms,
                world_xy,
                m_per_px,
                in_roi,
                None,
                reject_reason or "behind_horizon",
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
        n = len(hist)
        if n < self._cfg.min_samples or (hist[-1][0] - hist[0][0]) < min_win_ms:
            return _fast_speed_sample(
                tid,
                track.frame_idx,
                track.ts_ms,
                world_xy,
                m_per_px,
                in_roi,
                None,
                "insufficient_window",
            )

        pts = list(hist)
        min_pair_ms = self._cfg.min_pair_dt_sec * 1000.0
        speeds_mps: list[float] = []
        # Cap sampled vertices at <= 8 so O(m^2) strided pairs stay <= 28 per track.
        step = 1 if n <= 8 else max(1, (n - 1) // 7)
        sampled = pts[::step]
        if sampled[-1][0] != pts[-1][0]:
            sampled.append(pts[-1])
        m = len(sampled)
        for i in range(m - 1):
            ti, xi, yi = sampled[i]
            for j in range(i + 1, m):
                tj, xj, yj = sampled[j]
                dt_ms_p = tj - ti
                if dt_ms_p < min_pair_ms:
                    continue
                inv_dt = 1000.0 / float(dt_ms_p)
                spd = math.hypot((xj - xi) * inv_dt, (yj - yi) * inv_dt)
                if math.isfinite(spd):
                    speeds_mps.append(spd)

        if speeds_mps:
            speeds_mps.sort()
            k = len(speeds_mps)
            mid = k // 2
            med_mps = (
                speeds_mps[mid] if (k & 1) == 1 else 0.5 * (speeds_mps[mid - 1] + speeds_mps[mid])
            )
            median_kmh = med_mps * 3.6
        else:
            dt_ms = float(pts[-1][0] - pts[0][0])
            if dt_ms <= 0.0:
                return _fast_speed_sample(
                    tid,
                    track.frame_idx,
                    track.ts_ms,
                    world_xy,
                    m_per_px,
                    in_roi,
                    None,
                    "insufficient_window",
                )
            dist_m = math.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])
            median_kmh = (dist_m / (dt_ms / 1000.0)) * 3.6
        if not math.isfinite(median_kmh) or median_kmh > float(self._cfg.max_plausible_kmh):
            return _fast_speed_sample(
                tid,
                track.frame_idx,
                track.ts_ms,
                world_xy,
                m_per_px,
                in_roi,
                None,
                "implausible_speed",
            )

        return _fast_speed_sample(
            tid,
            track.frame_idx,
            track.ts_ms,
            world_xy,
            m_per_px,
            in_roi,
            max(0.0, median_kmh),
            None,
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
