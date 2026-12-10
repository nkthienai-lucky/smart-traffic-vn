"""Perspective-Aware 4-Stage C-BIoU + NSA Kalman tracker for 10-15 FPS VN traffic."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES
from traffic_vn.detectors.base import box_iou_and_iomin
from traffic_vn.schemas import CanonicalClassId, Detection, PerspectiveTrackerConfig, TrackState
from traffic_vn.tracking.cbiou import linear_match
from traffic_vn.tracking.kalman_nsa import KalmanConfig, ScaleProportionalKalman


@runtime_checkable
class TrackerProtocol(Protocol):
    """Unified single-camera tracker interface shared across Baseline and Perspective trackers."""

    def update(
        self,
        detections: Sequence[Detection],
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
    ) -> list[TrackState]: ...

    def predict_only(
        self,
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
        *,
        is_stride_skip: bool = False,
    ) -> list[TrackState]: ...

    def reset(self) -> None: ...


def compute_perspective_scale(
    y_foot: float,
    frame_h: int,
    *,
    y_horizon: float = 0.15,
    y_near: float = 0.95,
) -> float:
    """Compute monotonic depth scale s(y) in [0.25, 1.25] from foot coordinate y_foot."""
    if frame_h <= 0 or y_near <= y_horizon:
        return 0.75
    y_norm = min(1.0, max(0.0, y_foot / float(frame_h)))
    raw = (y_norm - y_horizon) / (y_near - y_horizon)
    return min(1.25, max(0.25, raw))


def _xyxy_to_xc_yc_w_h(xyxy: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = xyxy
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return np.array([x1 + 0.5 * w, y1 + 0.5 * h, w, h], dtype=np.float64)


@dataclass(slots=True)
class _Tracklet:
    track_id: int
    class_id: CanonicalClassId
    mean: np.ndarray
    cov: np.ndarray
    last_obs_xy: tuple[float, float]
    conf: float
    hits: int
    age_frames: int
    time_since_update: int
    confirmed: bool


class PerspectiveCBIoUTracker:
    """4-stage per-class C-BIoU + NSA Kalman tracker with perspective scaling and direction gate."""

    def __init__(self, config: PerspectiveTrackerConfig | None = None) -> None:
        self._cfg = config if config is not None else PerspectiveTrackerConfig()
        self.lost_track_buffer_frames = max(
            1, round(self._cfg.lost_track_buffer_sec * self._cfg.effective_fps)
        )
        self._kf = ScaleProportionalKalman(
            KalmanConfig(
                use_nsa_kalman=self._cfg.use_nsa_kalman,
                nsa_alpha_min=self._cfg.nsa_alpha_min,
                nsa_alpha_max=self._cfg.nsa_alpha_max,
                coasting_velocity_damping=self._cfg.coasting_velocity_damping,
            )
        )
        self._cos_thres = math.cos(math.radians(self._cfg.max_direction_angle_deg))
        self._next_id = 1
        self._tracks_by_cls: dict[int, list[_Tracklet]] = {cid: [] for cid in CANONICAL_CLASSES}

    @property
    def config(self) -> PerspectiveTrackerConfig:
        return self._cfg

    def reset(self) -> None:
        self._next_id = 1
        self._tracks_by_cls = {cid: [] for cid in CANONICAL_CLASSES}

    def _alloc_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def _perspective_betas(
        self,
        boxes_xyxy: np.ndarray,
        frame_wh: tuple[int, int] | None,
    ) -> np.ndarray:
        n = len(boxes_xyxy)
        b_base = float(self._cfg.b_base)
        if not self._cfg.perspective_enabled or frame_wh is None or frame_wh[1] <= 0 or n == 0:
            return np.full(n, b_base, dtype=np.float64)

        fh = frame_wh[1]
        scales = np.array(
            [
                compute_perspective_scale(
                    float(box[3]),
                    fh,
                    y_horizon=self._cfg.y_horizon,
                    y_near=self._cfg.y_near,
                )
                for box in boxes_xyxy
            ],
            dtype=np.float64,
        )
        return b_base * (0.8 + 0.4 * scales)

    def _direction_disallow_mask(
        self,
        tracks: list[_Tracklet],
        dets: list[Detection],
    ) -> np.ndarray | None:
        if not self._cfg.direction_gate_enabled or not tracks or not dets:
            return None
        mask = np.zeros((len(tracks), len(dets)), dtype=bool)
        for ti, trk in enumerate(tracks):
            if trk.hits < self._cfg.min_consecutive_frames:
                continue
            vx, vy = float(trk.mean[4]), float(trk.mean[5])
            speed = math.hypot(vx, vy)
            if speed < self._cfg.min_direction_speed_px:
                continue
            w_trk = max(1.0, float(trk.mean[2]))
            px, py = trk.last_obs_xy
            for di, det in enumerate(dets):
                det_cx = 0.5 * (det.xyxy[0] + det.xyxy[2])
                det_cy = 0.5 * (det.xyxy[1] + det.xyxy[3])
                dx = det_cx - px
                dy = det_cy - py
                disp = math.hypot(dx, dy)
                if disp > 0.25 * w_trk:
                    cos_sim = (vx * dx + vy * dy) / (speed * disp)
                    if cos_sim < self._cos_thres:
                        mask[ti, di] = True
        return mask

    def _apply_match_update(self, trk: _Tracklet, det: Detection) -> None:
        meas = _xyxy_to_xc_yc_w_h(det.xyxy)
        trk.mean, trk.cov = self._kf.update(trk.mean, trk.cov, meas, conf=det.conf)
        trk.last_obs_xy = (float(meas[0]), float(meas[1]))
        trk.conf = det.conf
        trk.hits += 1
        trk.time_since_update = 0
        if trk.hits >= self._cfg.min_consecutive_frames:
            trk.confirmed = True

    def _apply_match_updates_batch(
        self,
        tracks_pool: list[_Tracklet],
        dets_pool: list[Detection],
        matches: list[tuple[int, int]],
    ) -> None:
        if not matches:
            return
        if len(matches) == 1:
            ti, di = matches[0]
            self._apply_match_update(tracks_pool[ti], dets_pool[di])
            return
        sel_trks = [tracks_pool[ti] for ti, _ in matches]
        sel_dets = [dets_pool[di] for _, di in matches]
        means = np.stack([t.mean for t in sel_trks], axis=0)
        covs = np.stack([t.cov for t in sel_trks], axis=0)
        d_boxes = np.asarray([d.xyxy for d in sel_dets], dtype=np.float64)
        zs = np.empty((len(matches), 4), dtype=np.float64)
        zs[:, 0] = 0.5 * (d_boxes[:, 0] + d_boxes[:, 2])
        zs[:, 1] = 0.5 * (d_boxes[:, 1] + d_boxes[:, 3])
        zs[:, 2] = d_boxes[:, 2] - d_boxes[:, 0]
        zs[:, 3] = d_boxes[:, 3] - d_boxes[:, 1]
        confs = np.asarray([d.conf for d in sel_dets], dtype=np.float64)
        new_means, new_covs = self._kf.update_batch(means, covs, zs, confs)
        min_cons = self._cfg.min_consecutive_frames
        for idx, (trk, det) in enumerate(zip(sel_trks, sel_dets, strict=True)):
            trk.mean = new_means[idx]
            trk.cov = new_covs[idx]
            trk.last_obs_xy = (float(zs[idx, 0]), float(zs[idx, 1]))
            trk.conf = det.conf
            trk.hits += 1
            trk.time_since_update = 0
            if trk.hits >= min_cons:
                trk.confirmed = True

    def _emit_active(
        self,
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None,
    ) -> list[TrackState]:
        states: list[TrackState] = []
        for cid in sorted(self._tracks_by_cls):
            for trk in self._tracks_by_cls[cid]:
                if not trk.confirmed or trk.time_since_update > 0:
                    continue
                states.append(
                    TrackState.model_construct(
                        track_id=trk.track_id,
                        frame_idx=frame_idx,
                        ts_ms=ts_ms,
                        xyxy=ScaleProportionalKalman.mean_to_xyxy(trk.mean, frame_wh),
                        conf=trk.conf,
                        class_id=trk.class_id,
                        age_frames=trk.age_frames,
                        time_since_update=trk.time_since_update,
                    )
                )
        return states

    def predict_only(
        self,
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
        *,
        is_stride_skip: bool = False,
    ) -> list[TrackState]:
        """Advance Kalman predictions without detector updates (supports stride skip)."""
        states: list[TrackState] = []
        for cid in sorted(self._tracks_by_cls):
            kept: list[_Tracklet] = []
            for trk in self._tracks_by_cls[cid]:
                trk.mean, trk.cov = self._kf.predict(trk.mean, trk.cov, is_lost=not is_stride_skip)
                trk.age_frames += 1
                if not is_stride_skip:
                    trk.time_since_update += 1

                if is_stride_skip:
                    kept.append(trk)
                    if trk.confirmed and trk.time_since_update == 0:
                        states.append(
                            TrackState.model_construct(
                                track_id=trk.track_id,
                                frame_idx=frame_idx,
                                ts_ms=ts_ms,
                                xyxy=ScaleProportionalKalman.mean_to_xyxy(trk.mean, frame_wh),
                                conf=trk.conf,
                                class_id=trk.class_id,
                                age_frames=trk.age_frames,
                                time_since_update=0,
                            )
                        )
                elif trk.confirmed and trk.time_since_update <= self.lost_track_buffer_frames:
                    kept.append(trk)
                    states.append(
                        TrackState.model_construct(
                            track_id=trk.track_id,
                            frame_idx=frame_idx,
                            ts_ms=ts_ms,
                            xyxy=ScaleProportionalKalman.mean_to_xyxy(trk.mean, frame_wh),
                            conf=trk.conf,
                            class_id=trk.class_id,
                            age_frames=trk.age_frames,
                            time_since_update=trk.time_since_update,
                        )
                    )
                elif not trk.confirmed and trk.time_since_update <= 1:
                    kept.append(trk)
            self._tracks_by_cls[cid] = kept
        return states

    def update(
        self,
        detections: Sequence[Detection],
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
    ) -> list[TrackState]:
        """Run 4-stage per-class Perspective C-BIoU + NSA association."""
        dets_by_cls: dict[int, list[Detection]] = {cid: [] for cid in CANONICAL_CLASSES}
        for det in detections:
            dets_by_cls[int(det.class_id)].append(det)

        for cid, cls_dets in dets_by_cls.items():
            tracks = self._tracks_by_cls[cid]
            if not tracks and not cls_dets:
                continue
            if len(tracks) >= 2:
                means_b = np.stack([t.mean for t in tracks], axis=0)
                covs_b = np.stack([t.cov for t in tracks], axis=0)
                lost_b = np.asarray([t.time_since_update > 0 for t in tracks], dtype=bool)
                p_means, p_covs = self._kf.predict_batch(means_b, covs_b, lost_b)
                for idx, trk in enumerate(tracks):
                    trk.mean = p_means[idx]
                    trk.cov = p_covs[idx]
                    trk.age_frames += 1
                    trk.time_since_update += 1
            elif len(tracks) == 1:
                trk = tracks[0]
                trk.mean, trk.cov = self._kf.predict(
                    trk.mean, trk.cov, is_lost=(trk.time_since_update > 0)
                )
                trk.age_frames += 1
                trk.time_since_update += 1

            high_dets = [d for d in cls_dets if d.conf >= self._cfg.high_conf]
            low_dets = [d for d in cls_dets if self._cfg.conf_low <= d.conf < self._cfg.high_conf]

            # Before matching, time_since_update == 1 means active on previous frame; > 1 means lost
            confirmed_active: list[_Tracklet] = []
            lost_tracks: list[_Tracklet] = []
            tentative_pool: list[_Tracklet] = []
            pred_box_by_id: dict[int, tuple[float, float, float, float]] = {}
            for t in tracks:
                pred_box_by_id[t.track_id] = ScaleProportionalKalman.mean_to_xyxy(t.mean, frame_wh)
                if t.confirmed:
                    if t.time_since_update == 1:
                        confirmed_active.append(t)
                    else:
                        lost_tracks.append(t)
                else:
                    tentative_pool.append(t)

            # Stage 1: tight high-conf matching on active confirmed tracks
            if confirmed_active and high_dets:
                s1_t_boxes = np.asarray(
                    [pred_box_by_id[t.track_id] for t in confirmed_active], dtype=np.float64
                )
                s1_d_boxes = np.asarray([d.xyxy for d in high_dets], dtype=np.float64)
                m1, rem_act_s1, rem_high_s1 = linear_match(
                    s1_t_boxes,
                    s1_d_boxes,
                    beta_a=self._cfg.beta_1,
                    min_biou=self._cfg.min_biou_s1,
                    size_ratio_max=self._cfg.size_ratio_max,
                )
                self._apply_match_updates_batch(confirmed_active, high_dets, m1)
            else:
                rem_act_s1 = list(range(len(confirmed_active)))
                rem_high_s1 = list(range(len(high_dets)))

            # Stage 2: fast-motion & lost recovery on remaining high-conf dets via beta_2(y)
            s2_tracks = [confirmed_active[i] for i in rem_act_s1] + lost_tracks
            s2_dets = [high_dets[j] for j in rem_high_s1]
            if s2_tracks and s2_dets:
                s2_t_boxes = np.asarray(
                    [pred_box_by_id[t.track_id] for t in s2_tracks], dtype=np.float64
                )
                s2_d_boxes = np.asarray([d.xyxy for d in s2_dets], dtype=np.float64)
                m2, rem_s2_t, rem_high_s2 = linear_match(
                    s2_t_boxes,
                    s2_d_boxes,
                    beta_a=self._perspective_betas(s2_t_boxes, frame_wh),
                    beta_b=self._perspective_betas(s2_d_boxes, frame_wh),
                    min_biou=self._cfg.min_biou_s2,
                    size_ratio_max=self._cfg.size_ratio_max,
                    extra_disallow_mask=self._direction_disallow_mask(s2_tracks, s2_dets),
                )
                self._apply_match_updates_batch(s2_tracks, s2_dets, m2)
            else:
                rem_s2_t = list(range(len(s2_tracks)))
                rem_high_s2 = list(range(len(s2_dets)))

            # Stage 3: low-conf association on still-unmatched recently active confirmed tracks
            s3_tracks = [s2_tracks[i] for i in rem_s2_t if s2_tracks[i].time_since_update <= 2]
            if s3_tracks and low_dets:
                s3_t_boxes = np.asarray(
                    [pred_box_by_id[t.track_id] for t in s3_tracks], dtype=np.float64
                )
                s3_d_boxes = np.asarray([d.xyxy for d in low_dets], dtype=np.float64)
                m3, _, _ = linear_match(
                    s3_t_boxes,
                    s3_d_boxes,
                    beta_a=self._perspective_betas(s3_t_boxes, frame_wh),
                    beta_b=self._perspective_betas(s3_d_boxes, frame_wh),
                    min_biou=self._cfg.min_biou_s3,
                    size_ratio_max=self._cfg.size_ratio_max,
                    extra_disallow_mask=self._direction_disallow_mask(s3_tracks, low_dets),
                )
                self._apply_match_updates_batch(s3_tracks, low_dets, m3)

            # Stage 4: tentative tracks vs remaining high-conf detections + spawn
            rem_high_dets = [s2_dets[j] for j in rem_high_s2]
            if tentative_pool and rem_high_dets:
                s4_t_boxes = np.asarray(
                    [pred_box_by_id[t.track_id] for t in tentative_pool], dtype=np.float64
                )
                s4_d_boxes = np.asarray([d.xyxy for d in rem_high_dets], dtype=np.float64)
                m4, _, spawn_idx = linear_match(
                    s4_t_boxes,
                    s4_d_boxes,
                    beta_a=self._cfg.beta_1,
                    min_biou=self._cfg.min_biou_s1,
                    size_ratio_max=self._cfg.size_ratio_max,
                )
                self._apply_match_updates_batch(tentative_pool, rem_high_dets, m4)
            else:
                spawn_idx = list(range(len(rem_high_dets)))

            next_tracks: list[_Tracklet] = []
            for trk in confirmed_active + lost_tracks:
                if trk.time_since_update <= self.lost_track_buffer_frames:
                    next_tracks.append(trk)
            for trk in tentative_pool:
                if trk.confirmed or trk.time_since_update == 0:
                    next_tracks.append(trk)

            # Deduplicate active confirmed tracks (nested / converged duplicates).
            active_confirmed = [
                (idx, trk, ScaleProportionalKalman.mean_to_xyxy(trk.mean, frame_wh))
                for idx, trk in enumerate(next_tracks)
                if trk.confirmed and trk.time_since_update == 0
            ]
            active_confirmed.sort(
                key=lambda item: (item[1].hits, item[1].age_frames, item[1].conf),
                reverse=True,
            )
            kept_confirmed_boxes: list[tuple[float, float, float, float]] = []
            suppressed_idx: set[int] = set()
            n_ac = len(active_confirmed)
            if n_ac >= 2:
                ac_boxes = np.asarray([b for _, _, b in active_confirmed], dtype=np.float64)
                ix1 = np.maximum(ac_boxes[:, None, 0], ac_boxes[None, :, 0])
                iy1 = np.maximum(ac_boxes[:, None, 1], ac_boxes[None, :, 1])
                ix2 = np.minimum(ac_boxes[:, None, 2], ac_boxes[None, :, 2])
                iy2 = np.minimum(ac_boxes[:, None, 3], ac_boxes[None, :, 3])
                inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                areas = np.maximum(
                    1e-6, (ac_boxes[:, 2] - ac_boxes[:, 0]) * (ac_boxes[:, 3] - ac_boxes[:, 1])
                )
                union = np.maximum(1e-6, areas[:, None] + areas[None, :] - inter)
                min_area = np.maximum(1e-6, np.minimum(areas[:, None], areas[None, :]))
                iou_ac = (inter / union).tolist()
                iomin_ac = (inter / min_area).tolist()
                kept_ac_pos: list[int] = []
                dup_t = self._cfg.dup_track_iou_thres
                nest_iou = self._cfg.dup_track_nested_iou
                nest_iomin = self._cfg.dup_track_nested_iomin
                for i_ac in range(n_ac):
                    iou_r = iou_ac[i_ac]
                    iomin_r = iomin_ac[i_ac]
                    dup = False
                    for j_ac in kept_ac_pos:
                        iou_v = iou_r[j_ac]
                        if iou_v >= dup_t or (iou_v >= nest_iou and iomin_r[j_ac] >= nest_iomin):
                            dup = True
                            break
                    if dup:
                        suppressed_idx.add(active_confirmed[i_ac][0])
                    else:
                        kept_ac_pos.append(i_ac)
                        kept_confirmed_boxes.append(active_confirmed[i_ac][2])
            elif n_ac == 1:
                kept_confirmed_boxes.append(active_confirmed[0][2])
            if suppressed_idx:
                next_tracks = [t for i, t in enumerate(next_tracks) if i not in suppressed_idx]

            # Guard Stage 4 spawning against active confirmed boxes to stop nested dup births.
            spawn_guard_boxes = list(kept_confirmed_boxes)
            for di in spawn_idx:
                det = rem_high_dets[di]
                if det.conf < self._cfg.activation_thres:
                    continue
                if any(
                    iou >= self._cfg.spawn_overlap_iou_max or (iou >= 0.35 and iomin >= 0.80)
                    for iou, iomin in (box_iou_and_iomin(det.xyxy, gb) for gb in spawn_guard_boxes)
                ):
                    continue
                meas = _xyxy_to_xc_yc_w_h(det.xyxy)
                mean0, cov0 = self._kf.initiate(meas)
                spawn_guard_boxes.append(det.xyxy)
                next_tracks.append(
                    _Tracklet(
                        track_id=self._alloc_id(),
                        class_id=det.class_id,
                        mean=mean0,
                        cov=cov0,
                        last_obs_xy=(float(meas[0]), float(meas[1])),
                        conf=det.conf,
                        hits=1,
                        age_frames=1,
                        time_since_update=0,
                        confirmed=self._cfg.min_consecutive_frames <= 1,
                    )
                )

            self._tracks_by_cls[cid] = next_tracks

        return self._emit_active(frame_idx, ts_ms, frame_wh)
