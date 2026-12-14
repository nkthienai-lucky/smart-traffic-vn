"""Lazy Best-Zone LPR trigger minimizing redundant LPD+OCR calls across vehicle tracks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from traffic_vn.lpr.rectify import compute_laplacian_sharpness
from traffic_vn.schemas import LprTriggerConfig, TrackPlateState, TrackState


class LazyLprTrigger:
    """Gate selecting tracks ready for LPD+OCR with ROI, size, sharpness, cooldown, and lock."""

    def __init__(self, cfg: LprTriggerConfig | None = None) -> None:
        self._cfg = cfg or LprTriggerConfig()
        self._eligible_set = set(self._cfg.eligible_class_ids)
        self._last_attempt: dict[int, int] = {}
        self._last_seen: dict[int, int] = {}
        self._attempts: dict[int, int] = {}
        self.eligible_track_observations = 0
        self.triggered_calls = 0

    @property
    def call_reduction_rate(self) -> float:
        """Fraction of eligible vehicle track observations skipped by Lazy trigger."""
        if self.eligible_track_observations <= 0:
            return 0.0
        skipped = max(0, self.eligible_track_observations - self.triggered_calls)
        return skipped / float(self.eligible_track_observations)

    def attempts_for(self, track_id: int) -> int:
        return self._attempts.get(track_id, 0)

    def _box_meets_resolution_min(
        self, class_id: int, bw: float, bh: float, frame_w: int, frame_h: int
    ) -> bool:
        if class_id == 0:  # motorbike
            min_w = max(self._cfg.min_moto_w_px, self._cfg.min_moto_w_frac * frame_w)
            min_h = max(self._cfg.min_moto_h_px, self._cfg.min_moto_h_frac * frame_h)
            return bw >= min_w and bh >= min_h
        min_w = max(self._cfg.min_four_wheel_w_px, self._cfg.min_four_wheel_w_frac * frame_w)
        min_h = max(self._cfg.min_four_wheel_h_px, self._cfg.min_four_wheel_h_frac * frame_h)
        return bw >= min_w and bh >= min_h

    def _track_passes_precheck(
        self,
        tr: TrackState,
        *,
        locked_tids: frozenset[int] | None,
        plate_states: Mapping[int, TrackPlateState] | None,
        attempts_map: Mapping[int, int],
        last_attempt_map: Mapping[int, int],
        frame_w: int,
        frame_h: int,
        frame_idx: int,
    ) -> int | None:
        if tr.time_since_update > 0 or tr.class_id not in self._eligible_set:
            return None
        if locked_tids is not None:
            if tr.track_id in locked_tids:
                return None
        elif plate_states is not None:
            state = plate_states.get(tr.track_id)
            if state is not None and state.locked:
                return None
        attempts = attempts_map.get(tr.track_id, 0)
        if attempts >= self._cfg.max_lpr_attempts:
            return None
        last_f = last_attempt_map.get(tr.track_id)
        if last_f is not None and (frame_idx - last_f) < self._cfg.cooldown_frames:
            return None
        x1, y1, x2, y2 = tr.xyxy
        bw = x2 - x1
        bh = y2 - y1
        if not self._box_meets_resolution_min(tr.class_id, bw, bh, frame_w, frame_h):
            return None
        cx_norm = (0.5 * (x1 + x2)) / float(frame_w)
        y2_norm = y2 / float(frame_h)
        if not (
            self._cfg.roi_x_min <= cx_norm <= self._cfg.roi_x_max
            and self._cfg.roi_y_min <= y2_norm <= self._cfg.roi_y_max
        ):
            return None
        return attempts

    def has_eligible_from_snapshot(
        self,
        tracks: Sequence[TrackState],
        frame_wh: tuple[int, int],
        frame_idx: int,
        *,
        locked_tids: frozenset[int],
        attempts_map: Mapping[int, int],
        last_attempt_map: Mapping[int, int],
    ) -> bool:
        """Pure read-only precheck against an immutable snapshot (thread-safe for callers)."""
        frame_w, frame_h = frame_wh
        if frame_w <= 1 or frame_h <= 1:
            return False
        return any(
            self._track_passes_precheck(
                tr,
                locked_tids=locked_tids,
                plate_states=None,
                attempts_map=attempts_map,
                last_attempt_map=last_attempt_map,
                frame_w=frame_w,
                frame_h=frame_h,
                frame_idx=frame_idx,
            )
            is not None
            for tr in tracks
        )

    def has_eligible_candidates(
        self,
        tracks: Sequence[TrackState],
        plate_states: Mapping[int, TrackPlateState],
        frame_wh: tuple[int, int],
        frame_idx: int,
    ) -> bool:
        """Pure read-only precheck avoiding unnecessary full-frame pixel copies."""
        frame_w, frame_h = frame_wh
        if frame_w <= 1 or frame_h <= 1:
            return False
        return any(
            self._track_passes_precheck(
                tr,
                locked_tids=None,
                plate_states=plate_states,
                attempts_map=self._attempts,
                last_attempt_map=self._last_attempt,
                frame_w=frame_w,
                frame_h=frame_h,
                frame_idx=frame_idx,
            )
            is not None
            for tr in tracks
        )

    def select_candidates(
        self,
        tracks: Sequence[TrackState],
        plate_states: Mapping[int, TrackPlateState],
        frame_wh: tuple[int, int],
        frame_idx: int,
        frame_bgr: np.ndarray | None = None,
    ) -> list[TrackState]:
        """Select subset of confirmed active tracks eligible to invoke LPD+OCR this frame."""
        frame_w, frame_h = frame_wh
        if frame_w <= 1 or frame_h <= 1:
            return []

        eligible: list[tuple[int, float, TrackState]] = []
        for tr in tracks:
            if tr.time_since_update > 0 or tr.class_id not in self._eligible_set:
                continue
            self._last_seen[tr.track_id] = max(self._last_seen.get(tr.track_id, 0), frame_idx)
            self.eligible_track_observations += 1

            attempts = self._track_passes_precheck(
                tr,
                locked_tids=None,
                plate_states=plate_states,
                attempts_map=self._attempts,
                last_attempt_map=self._last_attempt,
                frame_w=frame_w,
                frame_h=frame_h,
                frame_idx=frame_idx,
            )
            if attempts is None:
                continue
            x1, y1, x2, y2 = tr.xyxy
            eligible.append((attempts, -((x2 - x1) * (y2 - y1)), tr))

        eligible.sort(key=lambda item: (item[0], item[1]))
        cap = int(self._cfg.max_candidates_per_frame)
        selected: list[TrackState] = []
        for attempts, _neg_area, tr in eligible:
            if frame_bgr is not None and self._cfg.min_crop_sharpness > 0.0:
                x1, y1, x2, y2 = tr.xyxy
                ix1 = max(0, int(np.floor(x1)))
                iy1 = max(0, int(np.floor(y1)))
                ix2 = min(frame_w, int(np.ceil(x2)))
                iy2 = min(frame_h, int(np.ceil(y2)))
                if ix2 <= ix1 + 4 or iy2 <= iy1 + 4:
                    continue
                crop = frame_bgr[iy1:iy2, ix1:ix2]
                if compute_laplacian_sharpness(crop) < self._cfg.min_crop_sharpness:
                    continue

            self._attempts[tr.track_id] = attempts + 1
            self._last_attempt[tr.track_id] = frame_idx
            self.triggered_calls += 1
            selected.append(tr)
            if len(selected) >= cap:
                break

        return selected

    def prune_stale_tracks(
        self,
        active_track_ids: set[int],
        *,
        frame_idx: int | None = None,
        grace_frames: int = 0,
    ) -> None:
        """Drop per-track trigger caches once exited beyond grace_frames."""
        for tid in active_track_ids:
            if frame_idx is not None:
                self._last_seen[tid] = max(self._last_seen.get(tid, 0), frame_idx)
        candidate_tids = set(self._last_seen).union(self._attempts, self._last_attempt)
        stale = [
            tid
            for tid in candidate_tids
            if tid not in active_track_ids
            and (frame_idx is None or (frame_idx - self._last_seen.get(tid, 0)) > grace_frames)
        ]
        for tid in stale:
            self._attempts.pop(tid, None)
            self._last_attempt.pop(tid, None)
            self._last_seen.pop(tid, None)
