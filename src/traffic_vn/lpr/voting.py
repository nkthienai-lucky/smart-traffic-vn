"""Quality-weighted temporal plate voting with VN grammar alignment and CV_LPR_002 pruning."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from traffic_vn.errors import ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.lpr.grammar import (
    VN_OCR_ALPHABET,
    correct_plate_with_grammar,
    is_valid_vn_plate,
)
from traffic_vn.schemas import TemporalVotingConfig, TrackPlateState

_CHAR_TO_IDX: dict[str, int] = {ch: i for i, ch in enumerate(VN_OCR_ALPHABET)}


def _hamming_distance(text_a: str, text_b: str) -> int:
    return sum(1 for ch_a, ch_b in zip(text_a, text_b, strict=True) if ch_a != ch_b)


@dataclass(slots=True)
class _PlateObservation:
    raw_text: str
    corrected_text: str
    char_probs: np.ndarray
    quality_weight: float
    is_valid_vn_regex: bool


@dataclass(slots=True)
class _TrackVoteHistory:
    track_id: int
    attempts: int = 0
    last_seen_frame: int = 0
    observations: list[_PlateObservation] = field(default_factory=list)
    status: str = "PENDING"
    plate_text: str | None = None
    conf: float = 0.0
    valid_votes: int = 0
    consensus_ratio: float = 0.0
    flip_count: int = 0
    locked: bool = False
    logged_unconfirmed: bool = False

    def to_schema(self) -> TrackPlateState:
        status_lit: str = self.status
        if status_lit not in {"PENDING", "CONFIRMED", "UNCONFIRMED"}:
            status_lit = "PENDING"
        return TrackPlateState(
            track_id=self.track_id,
            status=status_lit,  # type: ignore[arg-type]
            plate_text=self.plate_text,
            conf=float(np.clip(self.conf, 0.0, 1.0)),
            attempts=self.attempts,
            valid_votes=self.valid_votes,
            consensus_ratio=float(np.clip(self.consensus_ratio, 0.0, 1.0)),
            flip_count=self.flip_count,
            locked=self.locked,
        )


class TemporalPlateVoter:
    """Track-level quality-weighted character voting with hysteresis lock & CV_LPR_002."""

    def __init__(
        self,
        cfg: TemporalVotingConfig | None = None,
        *,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._cfg = cfg or TemporalVotingConfig()
        self._logger = logger or get_logger("temporal_plate_voter")
        self._tracks: dict[int, _TrackVoteHistory] = {}

    def get_state(self, track_id: int) -> TrackPlateState | None:
        hist = self._tracks.get(track_id)
        return hist.to_schema() if hist is not None else None

    def active_states(self) -> dict[int, TrackPlateState]:
        return {tid: hist.to_schema() for tid, hist in self._tracks.items()}

    def _get_or_create(self, track_id: int) -> _TrackVoteHistory:
        hist = self._tracks.get(track_id)
        if hist is None:
            hist = _TrackVoteHistory(track_id=track_id)
            self._tracks[track_id] = hist
        return hist

    def record_attempt(
        self,
        track_id: int,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
    ) -> TrackPlateState:
        """Record an LPD+OCR invocation attempt and finalize UNCONFIRMED if budget exhausted."""
        hist = self._get_or_create(track_id)
        if frame_id is not None:
            hist.last_seen_frame = max(hist.last_seen_frame, int(frame_id))
        if hist.locked:
            return hist.to_schema()
        hist.attempts += 1
        self._check_exhausted(hist, cam_id=cam_id, frame_id=frame_id)
        return hist.to_schema()

    def _check_exhausted(
        self,
        hist: _TrackVoteHistory,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
    ) -> None:
        if hist.locked or hist.status == "CONFIRMED":
            return
        if hist.attempts >= self._cfg.max_lpr_attempts:
            hist.status = "UNCONFIRMED"
            hist.plate_text = None
            if not hist.logged_unconfirmed:
                hist.logged_unconfirmed = True
                self._logger.warning(
                    f"Track {hist.track_id} exhausted {hist.attempts} LPR attempts without plate",
                    error_code=ErrorCode.CV_LPR_002.value,
                    cam_id=cam_id,
                    frame_id=frame_id,
                )

    def add_observation(
        self,
        track_id: int,
        *,
        raw_text: str,
        corrected_text: str,
        char_probs: np.ndarray,
        quality_weight: float,
        is_valid_vn_regex: bool,
        count_attempt: bool = False,
        cam_id: str | None = None,
        frame_id: int | None = None,
    ) -> TrackPlateState:
        """Merge an OCR read into track voting history and evaluate hysteresis lock."""
        hist = self._get_or_create(track_id)
        if frame_id is not None:
            hist.last_seen_frame = max(hist.last_seen_frame, int(frame_id))
        if hist.locked:
            return hist.to_schema()

        if count_attempt:
            hist.attempts += 1

        clean_text = corrected_text if corrected_text else raw_text
        w = max(0.0, float(quality_weight))
        if clean_text and w > 0.0:
            probs_arr = np.asarray(char_probs, dtype=np.float32)
            if probs_arr.shape == (len(clean_text), len(VN_OCR_ALPHABET)):
                hist.observations.append(
                    _PlateObservation(
                        raw_text=raw_text,
                        corrected_text=clean_text,
                        char_probs=probs_arr,
                        quality_weight=w,
                        is_valid_vn_regex=bool(is_valid_vn_regex),
                    )
                )

        self._recompute_consensus(hist, cam_id=cam_id, frame_id=frame_id)
        return hist.to_schema()

    def _recompute_consensus(
        self,
        hist: _TrackVoteHistory,
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
    ) -> None:
        valid_obs = [o for o in hist.observations if o.is_valid_vn_regex and o.corrected_text]
        pool = valid_obs if valid_obs else [o for o in hist.observations if o.corrected_text]
        if not pool:
            self._check_exhausted(hist, cam_id=cam_id, frame_id=frame_id)
            return

        len_weights: dict[int, float] = defaultdict(float)
        for obs in pool:
            len_weights[len(obs.corrected_text)] += obs.quality_weight
        best_len = max(len_weights, key=lambda ln: (len_weights[ln], ln))

        aligned = [o for o in pool if len(o.corrected_text) == best_len]
        if not aligned or best_len == 0:
            self._check_exhausted(hist, cam_id=cam_id, frame_id=frame_id)
            return

        accum = np.zeros((best_len, len(VN_OCR_ALPHABET)), dtype=np.float64)
        total_pool_w = 0.0
        for obs in aligned:
            accum += float(obs.quality_weight) * obs.char_probs.astype(np.float64)
            total_pool_w += float(obs.quality_weight)

        row_sums = np.maximum(accum.sum(axis=1, keepdims=True), 1e-9)
        norm_probs = (accum / row_sums).astype(np.float32)
        greedy_indices = np.argmax(norm_probs, axis=1)
        greedy_text = "".join(VN_OCR_ALPHABET[int(i)] for i in greedy_indices)
        final_text, final_valid = correct_plate_with_grammar(greedy_text, char_probs=norm_probs)

        mean_char_conf = float(np.mean(np.max(norm_probs, axis=1))) if best_len > 0 else 0.0

        prev_text = hist.plate_text
        if prev_text is not None and final_text and final_text != prev_text:
            hist.flip_count += 1

        valid_aligned = [o for o in aligned if o.is_valid_vn_regex]
        valid_weight_sum = sum(o.quality_weight for o in valid_aligned)
        winner_valid_obs = [o for o in valid_aligned if o.corrected_text == final_text]
        winner_weight_sum = sum(o.quality_weight for o in winner_valid_obs)
        consensus_ratio = winner_weight_sum / valid_weight_sum if valid_weight_sum > 1e-9 else 0.0

        hist.plate_text = final_text if final_text else None
        hist.conf = float(np.clip(mean_char_conf, 0.0, 1.0))
        hist.valid_votes = len(winner_valid_obs)
        hist.consensus_ratio = float(np.clip(consensus_ratio, 0.0, 1.0))

        if (
            final_valid
            and is_valid_vn_plate(final_text)
            and hist.valid_votes >= self._cfg.min_valid_votes
            and winner_weight_sum >= self._cfg.min_lock_weight
            and hist.consensus_ratio >= self._cfg.consensus_min
        ):
            hist.status = "CONFIRMED"
            hist.locked = True
            return

        if (
            final_valid
            and is_valid_vn_plate(final_text)
            and len(valid_aligned) >= self._cfg.min_valid_votes
            and valid_weight_sum > 1e-9
        ):
            near_valid_obs = [
                o for o in valid_aligned if _hamming_distance(o.corrected_text, final_text) <= 1
            ]
            near_weight_sum = sum(o.quality_weight for o in near_valid_obs)
            near_support_ratio = near_weight_sum / valid_weight_sum
            pos_support: list[float] = []
            for pos, ch in enumerate(final_text):
                agree_w = sum(
                    o.quality_weight for o in valid_aligned if o.corrected_text[pos] == ch
                )
                pos_agree = agree_w / valid_weight_sum
                ch_idx = _CHAR_TO_IDX.get(ch)
                pos_post = float(norm_probs[pos, ch_idx]) if ch_idx is not None else 0.0
                pos_support.append(max(pos_agree, pos_post))
            mean_pos_support = float(np.mean(pos_support)) if pos_support else 0.0
            min_pos_support = float(np.min(pos_support)) if pos_support else 0.0
            char_consensus = min(near_support_ratio, mean_pos_support)
            if (
                len(near_valid_obs) >= self._cfg.min_valid_votes
                and near_weight_sum >= self._cfg.min_lock_weight
                and char_consensus >= self._cfg.consensus_min
                and min_pos_support > 0.50
            ):
                hist.valid_votes = len(near_valid_obs)
                hist.consensus_ratio = float(np.clip(char_consensus, 0.0, 1.0))
                hist.status = "CONFIRMED"
                hist.locked = True
                return

        if (
            self._cfg.fast_lock_enabled
            and final_valid
            and is_valid_vn_plate(final_text)
            and hist.valid_votes >= self._cfg.fast_lock_min_votes
            and mean_char_conf >= self._cfg.fast_lock_min_conf
            and winner_weight_sum >= self._cfg.fast_lock_min_weight
            and hist.consensus_ratio >= self._cfg.fast_lock_consensus_min
        ):
            hist.status = "CONFIRMED"
            hist.locked = True
            return

        self._check_exhausted(hist, cam_id=cam_id, frame_id=frame_id)

    def prune_stale_tracks(
        self,
        active_track_ids: set[int],
        *,
        cam_id: str | None = None,
        frame_id: int | None = None,
    ) -> list[TrackPlateState]:
        """Finalize exited tracks past stale_grace_frames (logging CV_LPR_002) and free history."""
        finalized: list[TrackPlateState] = []
        grace = int(self._cfg.stale_grace_frames)
        stale_ids: list[int] = []
        for tid, hist in self._tracks.items():
            if tid in active_track_ids:
                if frame_id is not None:
                    hist.last_seen_frame = max(hist.last_seen_frame, int(frame_id))
                continue
            if frame_id is None or (int(frame_id) - hist.last_seen_frame) > grace:
                stale_ids.append(tid)
        for tid in stale_ids:
            hist = self._tracks.pop(tid)
            if hist.status != "CONFIRMED":
                hist.status = "UNCONFIRMED"
                hist.plate_text = None
                if hist.attempts > 0 and not hist.logged_unconfirmed:
                    hist.logged_unconfirmed = True
                    self._logger.warning(
                        f"Exited track {tid} without confirmed plate ({hist.attempts} attempts)",
                        error_code=ErrorCode.CV_LPR_002.value,
                        cam_id=cam_id,
                        frame_id=frame_id,
                    )
            finalized.append(hist.to_schema())
        return finalized
