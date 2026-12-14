"""License-clean LprCascade connecting Lazy Trigger, 4-Corner LPD, Warp, OCR, and Voting."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence

import numpy as np

from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector
from traffic_vn.lpr.ocr_onnx_adapter import OnnxPlateOcr
from traffic_vn.lpr.rectify import compute_plate_quality, warp_plate_4corner
from traffic_vn.lpr.trigger import LazyLprTrigger
from traffic_vn.lpr.voting import TemporalPlateVoter
from traffic_vn.schemas import (
    LprTriggerConfig,
    TemporalVotingConfig,
    TrackPlateState,
    TrackState,
)


class LprCascade:
    """Orchestrates Lazy Best-Zone LPR, 4-Corner Warp, 2-Line Split, OCR, and Temporal Voting."""

    def __init__(
        self,
        lpd: OnnxLpdPoseDetector,
        ocr: OnnxPlateOcr,
        *,
        trigger_cfg: LprTriggerConfig | None = None,
        voting_cfg: TemporalVotingConfig | None = None,
        cam_id: str | None = None,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._lpd = lpd
        self._ocr = ocr
        self._logger = logger or get_logger("lpr_cascade")
        self._cam_id = cam_id
        t_cfg = trigger_cfg or LprTriggerConfig()
        v_cfg = voting_cfg or TemporalVotingConfig()
        if trigger_cfg is not None and voting_cfg is None:
            v_cfg = v_cfg.model_copy(update={"max_lpr_attempts": t_cfg.max_lpr_attempts})
        elif voting_cfg is not None and trigger_cfg is None:
            t_cfg = t_cfg.model_copy(update={"max_lpr_attempts": v_cfg.max_lpr_attempts})
        elif t_cfg.max_lpr_attempts != v_cfg.max_lpr_attempts:
            default_attempts = LprTriggerConfig().max_lpr_attempts
            if v_cfg.max_lpr_attempts == default_attempts:
                synced = t_cfg.max_lpr_attempts
            elif t_cfg.max_lpr_attempts == default_attempts:
                synced = v_cfg.max_lpr_attempts
            else:
                synced = min(t_cfg.max_lpr_attempts, v_cfg.max_lpr_attempts)
            self._logger.warning(
                f"Mismatched max_lpr_attempts (trigger={t_cfg.max_lpr_attempts}, "
                f"voting={v_cfg.max_lpr_attempts}); syncing both to {synced}",
                cam_id=cam_id,
            )
            t_cfg = t_cfg.model_copy(update={"max_lpr_attempts": synced})
            v_cfg = v_cfg.model_copy(update={"max_lpr_attempts": synced})

        self._v_cfg = v_cfg
        self._trigger = LazyLprTrigger(t_cfg)
        self._voter = TemporalPlateVoter(self._v_cfg, logger=self._logger)
        self._snapshot_lock = threading.Lock()
        self._locked_tids_snap: frozenset[int] = frozenset()
        self._attempts_snap: dict[int, int] = {}
        self._last_attempt_snap: dict[int, int] = {}

        self.single_frame_reads = 0
        self.single_frame_regex_valid = 0
        self.total_exited_tracks = 0
        self.exited_confirmed_tracks = 0
        self.exited_flips = 0

    def prune_stale_tracks(
        self,
        active_track_ids: set[int],
        *,
        frame_idx: int,
    ) -> dict[int, TrackPlateState]:
        """Prune exited track buffers even on frames where LPR inference is skipped."""
        exited = self._voter.prune_stale_tracks(
            active_track_ids, cam_id=self._cam_id, frame_id=frame_idx
        )
        self._trigger.prune_stale_tracks(
            active_track_ids,
            frame_idx=frame_idx,
            grace_frames=self._v_cfg.stale_grace_frames,
        )
        for ex in exited:
            self.total_exited_tracks += 1
            if ex.status == "CONFIRMED":
                self.exited_confirmed_tracks += 1
            self.exited_flips += ex.flip_count
        states = self._voter.active_states()
        self._refresh_precheck_snapshot(states)
        return states

    def _refresh_precheck_snapshot(self, states: Mapping[int, TrackPlateState]) -> None:
        locked = frozenset(int(tid) for tid, st in states.items() if st.locked)
        attempts = dict(self._trigger._attempts)
        last_att = dict(self._trigger._last_attempt)
        with self._snapshot_lock:
            self._locked_tids_snap = locked
            self._attempts_snap = attempts
            self._last_attempt_snap = last_att

    def has_eligible_candidates(
        self,
        tracks: Sequence[TrackState],
        frame_wh: tuple[int, int],
        *,
        frame_idx: int,
    ) -> bool:
        """Read-only snapshot check avoiding races and full-frame copies when LPR will skip all."""
        with self._snapshot_lock:
            locked = self._locked_tids_snap
            attempts = self._attempts_snap
            last_att = self._last_attempt_snap
        return self._trigger.has_eligible_from_snapshot(
            tracks,
            frame_wh,
            frame_idx,
            locked_tids=locked,
            attempts_map=attempts,
            last_attempt_map=last_att,
        )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        tracks: Sequence[TrackState],
        frame_idx: int,
    ) -> dict[int, TrackPlateState]:
        """Run lazy LPR for eligible active tracks on the current frame and prune exited ones."""
        if frame_bgr.size == 0 or frame_bgr.ndim != 3:
            return self._voter.active_states()

        img_h, img_w = frame_bgr.shape[:2]
        active_ids = {t.track_id for t in tracks}
        current_states = self.prune_stale_tracks(active_ids, frame_idx=frame_idx)
        candidates = self._trigger.select_candidates(
            tracks,
            current_states,
            (img_w, img_h),
            frame_idx=frame_idx,
            frame_bgr=frame_bgr,
        )

        pad_frac = self._v_cfg.crop_pad_frac
        for tr in candidates:
            x1, y1, x2, y2 = tr.xyxy
            bw, bh = x2 - x1, y2 - y1
            px1 = max(0, int(np.floor(x1 - pad_frac * bw)))
            py1 = max(0, int(np.floor(y1 - pad_frac * bh)))
            px2 = min(img_w, int(np.ceil(x2 + pad_frac * bw)))
            py2 = min(img_h, int(np.ceil(y2 + pad_frac * bh)))
            if px2 <= px1 + 8 or py2 <= py1 + 8:
                self._voter.record_attempt(tr.track_id, cam_id=self._cam_id, frame_id=frame_idx)
                continue

            veh_crop = frame_bgr[py1:py2, px1:px2]
            plates = self._lpd.predict(veh_crop)
            if not plates:
                self._voter.record_attempt(tr.track_id, cam_id=self._cam_id, frame_id=frame_idx)
                continue

            accepted_read = False
            for plate in plates[:2]:
                corners = plate.corners_px
                if corners is None:
                    bx1, by1, bx2, by2 = plate.xyxy
                    if (bx2 - bx1) * (by2 - by1) < self._v_cfg.min_plate_area_px:
                        continue
                    corners = ((bx1, by1), (bx2, by1), (bx2, by2), (bx1, by2))
                try:
                    warped = warp_plate_4corner(
                        veh_crop,
                        corners,
                        plate.plate_class,
                        min_area_px=self._v_cfg.min_plate_area_px,
                    )
                except AppError as exc:
                    if exc.code == ErrorCode.CV_LPR_001:
                        self._logger.warning(
                            f"Dropped degenerate plate quad on track {tr.track_id}: {exc}",
                            error_code=ErrorCode.CV_LPR_001.value,
                            cam_id=self._cam_id,
                            frame_id=frame_idx,
                        )
                        continue
                    raise

                ocr_res, char_probs = self._ocr.predict_with_probs(warped)
                self.single_frame_reads += 1
                if ocr_res.is_valid_vn_regex:
                    self.single_frame_regex_valid += 1

                quality = compute_plate_quality(warped, plate.conf, corners)
                self._voter.add_observation(
                    tr.track_id,
                    raw_text=ocr_res.raw_text,
                    corrected_text=ocr_res.corrected_text,
                    char_probs=char_probs,
                    quality_weight=max(0.05, quality),
                    is_valid_vn_regex=ocr_res.is_valid_vn_regex,
                    count_attempt=not accepted_read,
                    cam_id=self._cam_id,
                    frame_id=frame_idx,
                )
                accepted_read = True
                break

            if not accepted_read:
                self._voter.record_attempt(tr.track_id, cam_id=self._cam_id, frame_id=frame_idx)

        states = self._voter.active_states()
        self._refresh_precheck_snapshot(states)
        return states

    def summary_metrics(self) -> dict[str, float | int]:
        """Compute LPR cascade telemetry and proxy rates for current & exited tracks."""
        active = self._voter.active_states()
        all_states = list(active.values())
        active_confirmed = sum(1 for s in all_states if s.status == "CONFIRMED")
        active_unconfirmed = sum(1 for s in all_states if s.status == "UNCONFIRMED")
        active_pending = sum(1 for s in all_states if s.status == "PENDING")
        active_flips = sum(s.flip_count for s in all_states)
        active_with_plate = sum(1 for s in all_states if s.plate_text is not None)

        total_tracks_seen = self.total_exited_tracks + len(all_states)
        confirmed_total = self.exited_confirmed_tracks + active_confirmed
        total_flips = self.exited_flips + active_flips
        with_plate_total = self.exited_confirmed_tracks + active_with_plate

        sf_rate = (
            self.single_frame_regex_valid / float(self.single_frame_reads)
            if self.single_frame_reads > 0
            else 0.0
        )
        tv_rate = confirmed_total / float(with_plate_total) if with_plate_total > 0 else 0.0
        flip_rate = total_flips / float(max(1, total_tracks_seen))
        return {
            "eligible_track_observations": self._trigger.eligible_track_observations,
            "triggered_lpd_calls": self._trigger.triggered_calls,
            "lazy_lpr_call_reduction_pct": round(self._trigger.call_reduction_rate * 100.0, 2),
            "single_frame_reads": self.single_frame_reads,
            "single_frame_regex_valid_rate": round(sf_rate, 4),
            "temporal_voting_regex_valid_rate": round(tv_rate, 4),
            "total_tracks_seen": total_tracks_seen,
            "confirmed_tracks": confirmed_total,
            "unconfirmed_tracks": active_unconfirmed,
            "pending_tracks": active_pending,
            "total_flips": total_flips,
            "lpr_consensus_flip_rate": round(flip_rate, 4),
        }
