"""Two-way directional vehicle line-crossing counter with anchor & cooldown guard."""

from __future__ import annotations

import math
from collections.abc import Sequence

from traffic_vn.analytics.homography import HomographyProjector
from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES
from traffic_vn.schemas import (
    CanonicalClassName,
    CountingLineConfig,
    FlowCountEvent,
    Point2D,
    TrackState,
)

_CROSS_EPS = 1e-9


def _cross2d(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _segments_intersect_with_half_open_sign(
    p_prev: Point2D,
    p_curr: Point2D,
    a: Point2D,
    b: Point2D,
) -> int:
    """Return +1 (in) or -1 (out) if [p_prev, p_curr] crosses [a, b] using half-open side rule."""
    ab_x = b[0] - a[0]
    ab_y = b[1] - a[1]
    orient_prev = _cross2d(ab_x, ab_y, p_prev[0] - a[0], p_prev[1] - a[1])
    orient_curr = _cross2d(ab_x, ab_y, p_curr[0] - a[0], p_curr[1] - a[1])

    # Ignore collinear slides or same-side motion relative to half-open convention (<=0 vs >0).
    prev_pos = orient_prev > _CROSS_EPS
    curr_pos = orient_curr > _CROSS_EPS
    if prev_pos == curr_pos:
        return 0
    if abs(orient_prev) <= _CROSS_EPS and abs(orient_curr) <= _CROSS_EPS:
        return 0

    pq_x = p_curr[0] - p_prev[0]
    pq_y = p_curr[1] - p_prev[1]
    denom = _cross2d(pq_x, pq_y, ab_x, ab_y)
    if abs(denom) <= _CROSS_EPS:
        return 0

    ap_x = a[0] - p_prev[0]
    ap_y = a[1] - p_prev[1]
    t_seg = _cross2d(ap_x, ap_y, ab_x, ab_y) / denom
    u_line = _cross2d(ap_x, ap_y, pq_x, pq_y) / denom
    if not (-_CROSS_EPS <= t_seg <= 1.0 + _CROSS_EPS and -_CROSS_EPS <= u_line <= 1.0 + _CROSS_EPS):
        return 0

    return 1 if (not prev_pos and curr_pos) else -1


class LineCrossingCounter:
    """Counts directional per-class crossings over configured virtual counting lines."""

    def __init__(
        self,
        camera_id: str,
        lines: Sequence[CountingLineConfig],
        *,
        frame_width: int,
        frame_height: int,
        reference_width: int,
        reference_height: int,
    ) -> None:
        self._camera_id = camera_id
        self._lines = list(lines)
        scale = min(
            float(frame_width) / float(reference_width),
            float(frame_height) / float(reference_height),
        )
        self._line_segments_px: dict[str, tuple[Point2D, Point2D, CountingLineConfig, float]] = {}
        self._totals: dict[str, dict[str, dict[str, int]]] = {}
        for line in self._lines:
            p1 = (line.p1_norm[0] * float(frame_width), line.p1_norm[1] * float(frame_height))
            p2 = (line.p2_norm[0] * float(frame_width), line.p2_norm[1] * float(frame_height))
            min_step_scaled = float(line.min_step_px) * scale
            self._line_segments_px[line.line_id] = (p1, p2, line, min_step_scaled)
            self._totals[line.line_id] = {line.in_label: {}, line.out_label: {}}

        self._anchors: dict[tuple[int, str], Point2D] = {}
        self._last_cross_ts_ms: dict[tuple[int, str], int] = {}
        self._last_seen_ts_ms: dict[int, int] = {}

    def update(
        self, tracks: Sequence[TrackState], *, frame_idx: int, ts_ms: int
    ) -> list[FlowCountEvent]:
        """Evaluate line crossings for active tracks and return new FlowCountEvents."""
        events: list[FlowCountEvent] = []
        for tr in tracks:
            tid = int(tr.track_id)
            self._last_seen_ts_ms[tid] = max(
                self._last_seen_ts_ms.get(tid, int(tr.ts_ms)), int(tr.ts_ms)
            )
            if tr.time_since_update > 0 or not self._lines:
                continue

            curr_px = HomographyProjector.footpoint_from_xyxy(tr.xyxy)
            for line_id, (a_px, b_px, cfg, min_step_px) in self._line_segments_px.items():
                if tr.class_id not in cfg.countable_classes:
                    continue
                key = (tid, line_id)
                prev_px = self._anchors.get(key)
                if prev_px is None:
                    self._anchors[key] = curr_px
                    continue

                if math.hypot(curr_px[0] - prev_px[0], curr_px[1] - prev_px[1]) < min_step_px:
                    # Keep anchor pinned until displacement >= min_step_px against slow crawls.
                    continue

                cross_sign = _segments_intersect_with_half_open_sign(prev_px, curr_px, a_px, b_px)
                self._anchors[key] = curr_px
                if cross_sign == 0:
                    continue

                last_cross = self._last_cross_ts_ms.get(key)
                if last_cross is not None:
                    elapsed_sec = float(int(ts_ms) - last_cross) / 1000.0
                    if elapsed_sec < float(cfg.cooldown_sec):
                        continue

                self._last_cross_ts_ms[key] = int(ts_ms)
                direction = cfg.in_label if cross_sign > 0 else cfg.out_label
                class_name_str = CANONICAL_CLASSES[int(tr.class_id)]
                class_name: CanonicalClassName = class_name_str  # type: ignore[assignment]
                dir_counts = self._totals[line_id][direction]
                dir_counts[class_name] = dir_counts.get(class_name, 0) + 1

                events.append(
                    FlowCountEvent(
                        camera_id=self._camera_id,
                        line_id=line_id,
                        direction=direction,
                        track_id=tid,
                        class_id=tr.class_id,
                        class_name=class_name,
                        frame_idx=frame_idx,
                        ts_ms=ts_ms,
                        footpoint_px=curr_px,
                    )
                )
        return events

    def totals_snapshot(self) -> dict[str, dict[str, dict[str, int]]]:
        """Return deep copy of cumulative directional class totals per line."""
        return {
            line_id: {direction: dict(class_map) for direction, class_map in dir_map.items()}
            for line_id, dir_map in self._totals.items()
        }

    def prune_stale_tracks(self, cutoff_ts_ms: int) -> None:
        """Evict per-track crossing anchors and cooldown records older than cutoff_ts_ms."""
        stale_ids = {
            tid for tid, last_ts in self._last_seen_ts_ms.items() if last_ts < cutoff_ts_ms
        }
        if not stale_ids:
            return
        for tid in stale_ids:
            self._last_seen_ts_ms.pop(tid, None)
        for key in [k for k in self._anchors if k[0] in stale_ids]:
            self._anchors.pop(key, None)
        for key in [k for k in self._last_cross_ts_ms if k[0] in stale_ids]:
            self._last_cross_ts_ms.pop(key, None)

    def active_track_buffer_count(self) -> int:
        """Return number of tracks retained in internal anchor buffers (for leak testing)."""
        return len(self._last_seen_ts_ms)
