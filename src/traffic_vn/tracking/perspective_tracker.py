"""Perspective-Aware 4-Stage C-BIoU + NSA Kalman tracker for 10-15 FPS VN traffic."""

from __future__ import annotations

import importlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES
from traffic_vn.schemas import CanonicalClassId, Detection, PerspectiveTrackerConfig, TrackState
from traffic_vn.tracking.cbiou import linear_match
from traffic_vn.tracking.kalman_nsa import KalmanConfig, ScaleProportionalKalman

# Compatible vehicle super-groups for cross-class recovery (prevents 1-frame ID breaks):
# 0: two-wheeler {motorbike, bicycle}, 1: four-wheeler {car, bus, truck}, 2: {person}
_CLASS_COMPAT_GROUP: tuple[int, ...] = (0, 1, 1, 1, 0, 2)

try:
    _RUST_TRACKER_CLS: type[Any] | None = getattr(
        importlib.import_module("traffic_vn_tracker_rs"), "PyRustPerspectiveTracker", None
    )
except ImportError:
    _RUST_TRACKER_CLS = None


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
    last_obs_xywh: tuple[float, float, float, float]
    last_obs_frame: int
    last_obs_mean: np.ndarray
    last_obs_cov: np.ndarray
    obs_history: list[tuple[int, float, float]]
    obs_vel_xy: tuple[float, float]
    conf: float
    hits: int
    age_frames: int
    time_since_update: int
    confirmed: bool
    class_votes: list[float]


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
        self._rust_core: object | None = None
        if self._cfg.use_rust_core and _RUST_TRACKER_CLS is not None:
            self._rust_core = _RUST_TRACKER_CLS(
                high_conf=float(self._cfg.high_conf),
                conf_low=float(self._cfg.conf_low),
                activation_thres=float(self._cfg.activation_thres),
                min_consecutive_frames=int(self._cfg.min_consecutive_frames),
                instant_confirm_conf=float(self._cfg.instant_confirm_conf),
                fast_confirm_conf=float(self._cfg.fast_confirm_conf),
                tentative_max_miss=int(self._cfg.tentative_max_miss),
                stage3_max_tsu=int(self._cfg.stage3_max_tsu),
                ocm_weight=float(self._cfg.ocm_weight),
                lost_vel_damping=float(self._cfg.lost_vel_damping),
                enable_oru=bool(self._cfg.enable_oru),
                lost_track_buffer_frames=int(self.lost_track_buffer_frames),
                beta_1=float(self._cfg.beta_1),
                b_base=float(self._cfg.b_base),
                min_biou_s1=float(self._cfg.min_biou_s1),
                min_biou_s2=float(self._cfg.min_biou_s2),
                min_biou_s3=float(self._cfg.min_biou_s3),
                cross_class_matching=bool(self._cfg.cross_class_matching),
                cross_class_min_biou=float(self._cfg.cross_class_min_biou),
                size_ratio_max=self._cfg.size_ratio_max,
                spawn_overlap_iou_max=float(self._cfg.spawn_overlap_iou_max),
                dup_track_iou_thres=float(self._cfg.dup_track_iou_thres),
                dup_track_nested_iou=float(self._cfg.dup_track_nested_iou),
                dup_track_nested_iomin=float(self._cfg.dup_track_nested_iomin),
                perspective_enabled=bool(self._cfg.perspective_enabled),
                y_horizon=float(self._cfg.y_horizon),
                y_near=float(self._cfg.y_near),
                direction_gate_enabled=bool(self._cfg.direction_gate_enabled),
                min_direction_speed_px=float(self._cfg.min_direction_speed_px),
                cos_thres=float(self._cos_thres),
                use_nsa_kalman=bool(self._cfg.use_nsa_kalman),
                nsa_alpha_min=float(self._cfg.nsa_alpha_min),
                nsa_alpha_max=float(self._cfg.nsa_alpha_max),
                coasting_velocity_damping=float(self._cfg.coasting_velocity_damping),
            )

    @property
    def config(self) -> PerspectiveTrackerConfig:
        return self._cfg

    def reset(self) -> None:
        self._next_id = 1
        self._tracks_by_cls = {cid: [] for cid in CANONICAL_CLASSES}
        if self._rust_core is not None:
            self._rust_core.reset()  # type: ignore[attr-defined]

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

    def _direction_cost_and_mask(
        self,
        tracks: list[_Tracklet],
        dets: list[Detection],
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Compute soft OC-SORT OCM angular cost and extreme-opposite hard veto mask."""
        if not tracks or not dets:
            return (None, None)
        need_ocm = self._cfg.ocm_weight > 0.0
        need_gate = self._cfg.direction_gate_enabled
        if not need_ocm and not need_gate:
            return (None, None)

        extra_cost = np.zeros((len(tracks), len(dets)), dtype=np.float64) if need_ocm else None
        mask = np.zeros((len(tracks), len(dets)), dtype=bool) if need_gate else None
        hard_cos_limit = min(float(self._cos_thres), -0.75)

        for ti, trk in enumerate(tracks):
            if trk.hits < self._cfg.min_consecutive_frames:
                continue
            ovx, ovy = trk.obs_vel_xy
            obs_speed = math.hypot(ovx, ovy)
            if obs_speed >= self._cfg.min_direction_speed_px:
                vx, vy, speed = ovx, ovy, obs_speed
            else:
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
                if disp <= 0.25 * w_trk:
                    continue
                cos_sim = (vx * dx + vy * dy) / (speed * disp)
                if extra_cost is not None and disp > 0.35 * w_trk and cos_sim < 0.0:
                    extra_cost[ti, di] = float(self._cfg.ocm_weight) * (-cos_sim)
                if (
                    mask is not None
                    and disp > 0.60 * w_trk
                    and speed >= 4.0
                    and cos_sim < hard_cos_limit
                ):
                    mask[ti, di] = True
        return (extra_cost, mask)

    def _should_confirm(self, hits: int, conf: float) -> bool:
        if hits >= self._cfg.min_consecutive_frames:
            return True
        if conf >= self._cfg.instant_confirm_conf and hits >= 1:
            return True
        return conf >= self._cfg.fast_confirm_conf and hits >= 2

    def _update_track_class_votes(self, trk: _Tracklet, det: Detection) -> None:
        votes = trk.class_votes
        for k in range(6):
            votes[k] *= 0.90
        votes[int(det.class_id)] += float(det.conf)
        best_cid = int(trk.class_id)
        best_score = votes[best_cid]
        for k in range(6):
            if votes[k] > best_score + 1e-12:
                best_score = votes[k]
                best_cid = k
        trk.class_id = best_cid  # type: ignore[assignment]

    def _apply_match_update(
        self,
        trk: _Tracklet,
        det: Detection,
        frame_idx: int,
        *,
        count_hit: bool = True,
    ) -> None:
        meas = _xyxy_to_xc_yc_w_h(det.xyxy)
        gap = frame_idx - trk.last_obs_frame
        if self._cfg.enable_oru and gap >= 2:
            m_oru = trk.last_obs_mean.copy()
            c_oru = trk.last_obs_cov.copy()
            x0, y0, w0, h0 = trk.last_obs_xywh
            dx = float(meas[0]) - x0
            dy = float(meas[1]) - y0
            dw = float(meas[2]) - w0
            dh = float(meas[3]) - h0
            inv_gap = 1.0 / float(gap)
            for step_k in range(1, gap):
                frac = float(step_k) * inv_gap
                m_oru, c_oru = self._kf.predict(m_oru, c_oru, is_lost=False)
                z_virt = np.array(
                    [x0 + frac * dx, y0 + frac * dy, w0 + frac * dw, h0 + frac * dh],
                    dtype=np.float64,
                )
                m_oru, c_oru = self._kf.update(m_oru, c_oru, z_virt, conf=det.conf)
            m_oru, c_oru = self._kf.predict(m_oru, c_oru, is_lost=False)
            trk.mean, trk.cov = self._kf.update(m_oru, c_oru, meas, conf=det.conf)
        else:
            trk.mean, trk.cov = self._kf.update(trk.mean, trk.cov, meas, conf=det.conf)

        nx, ny = float(meas[0]), float(meas[1])
        trk.obs_history.append((frame_idx, nx, ny))
        if len(trk.obs_history) > 3:
            del trk.obs_history[0]
        ref_f, ox, oy = trk.obs_history[0]
        dt = max(1, frame_idx - ref_f)
        trk.obs_vel_xy = ((nx - ox) / float(dt), (ny - oy) / float(dt))
        trk.last_obs_xy = (nx, ny)
        trk.last_obs_xywh = (nx, ny, float(meas[2]), float(meas[3]))
        trk.last_obs_frame = frame_idx
        trk.last_obs_mean = trk.mean.copy()
        trk.last_obs_cov = trk.cov.copy()
        trk.conf = det.conf
        if count_hit:
            trk.hits += 1
        trk.time_since_update = 0
        self._update_track_class_votes(trk, det)
        if count_hit and self._should_confirm(trk.hits, det.conf):
            trk.confirmed = True

    def _apply_match_updates_batch(
        self,
        tracks_pool: list[_Tracklet],
        dets_pool: list[Detection],
        matches: list[tuple[int, int]],
        frame_idx: int,
        *,
        count_hit: bool = True,
    ) -> None:
        if not matches:
            return
        direct_matches: list[tuple[int, int]] = []
        for ti, di in matches:
            trk = tracks_pool[ti]
            if self._cfg.enable_oru and (frame_idx - trk.last_obs_frame) >= 2:
                self._apply_match_update(trk, dets_pool[di], frame_idx, count_hit=count_hit)
            else:
                direct_matches.append((ti, di))
        if not direct_matches:
            return
        if len(direct_matches) == 1:
            ti, di = direct_matches[0]
            self._apply_match_update(tracks_pool[ti], dets_pool[di], frame_idx, count_hit=count_hit)
            return
        sel_trks = [tracks_pool[ti] for ti, _ in direct_matches]
        sel_dets = [dets_pool[di] for _, di in direct_matches]
        means = np.stack([t.mean for t in sel_trks], axis=0)
        covs = np.stack([t.cov for t in sel_trks], axis=0)
        d_boxes = np.asarray([d.xyxy for d in sel_dets], dtype=np.float64)
        zs = np.empty((len(direct_matches), 4), dtype=np.float64)
        zs[:, 0] = 0.5 * (d_boxes[:, 0] + d_boxes[:, 2])
        zs[:, 1] = 0.5 * (d_boxes[:, 1] + d_boxes[:, 3])
        zs[:, 2] = d_boxes[:, 2] - d_boxes[:, 0]
        zs[:, 3] = d_boxes[:, 3] - d_boxes[:, 1]
        confs = np.asarray([d.conf for d in sel_dets], dtype=np.float64)
        new_means, new_covs = self._kf.update_batch(means, covs, zs, confs)
        for idx, (trk, det) in enumerate(zip(sel_trks, sel_dets, strict=True)):
            trk.mean = new_means[idx]
            trk.cov = new_covs[idx]
            nx, ny = float(zs[idx, 0]), float(zs[idx, 1])
            nw, nh = float(zs[idx, 2]), float(zs[idx, 3])
            trk.obs_history.append((frame_idx, nx, ny))
            if len(trk.obs_history) > 3:
                del trk.obs_history[0]
            ref_f, ox, oy = trk.obs_history[0]
            dt = max(1, frame_idx - ref_f)
            trk.obs_vel_xy = ((nx - ox) / float(dt), (ny - oy) / float(dt))
            trk.last_obs_xy = (nx, ny)
            trk.last_obs_xywh = (nx, ny, nw, nh)
            trk.last_obs_frame = frame_idx
            trk.last_obs_mean = trk.mean.copy()
            trk.last_obs_cov = trk.cov.copy()
            trk.conf = det.conf
            if count_hit:
                trk.hits += 1
            trk.time_since_update = 0
            self._update_track_class_votes(trk, det)
            if count_hit and self._should_confirm(trk.hits, det.conf):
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
        if self._rust_core is not None:
            raw_out = self._rust_core.predict_only(  # type: ignore[attr-defined]
                int(frame_idx), int(ts_ms), frame_wh, bool(is_stride_skip)
            )
            return [
                TrackState.model_construct(
                    track_id=tid,
                    frame_idx=frame_idx,
                    ts_ms=ts_ms,
                    xyxy=xyxy,
                    conf=conf,
                    class_id=cid,
                    age_frames=age,
                    time_since_update=tsu,
                )
                for tid, xyxy, conf, cid, age, tsu in raw_out
            ]
        states: list[TrackState] = []
        for cid in sorted(self._tracks_by_cls):
            kept: list[_Tracklet] = []
            for trk in self._tracks_by_cls[cid]:
                is_lost = not is_stride_skip
                if is_lost and trk.time_since_update >= 3:
                    trk.mean[4] *= float(self._cfg.lost_vel_damping)
                    trk.mean[5] *= float(self._cfg.lost_vel_damping)
                trk.mean, trk.cov = self._kf.predict(trk.mean, trk.cov, is_lost=is_lost)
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
                elif not trk.confirmed and trk.time_since_update <= self._cfg.tentative_max_miss:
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
        """Run 4-stage + compatible cross-class Perspective C-BIoU + NSA association."""
        if self._rust_core is not None:
            det_tuples = [
                (d.xyxy[0], d.xyxy[1], d.xyxy[2], d.xyxy[3], float(d.conf), int(d.class_id))
                for d in detections
            ]
            raw_out = self._rust_core.update(  # type: ignore[attr-defined]
                det_tuples, int(frame_idx), int(ts_ms), frame_wh
            )
            return [
                TrackState.model_construct(
                    track_id=tid,
                    frame_idx=frame_idx,
                    ts_ms=ts_ms,
                    xyxy=xyxy,
                    conf=conf,
                    class_id=cid,
                    age_frames=age,
                    time_since_update=tsu,
                )
                for tid, xyxy, conf, cid, age, tsu in raw_out
            ]

        all_tracks: list[_Tracklet] = [
            trk for cid in sorted(CANONICAL_CLASSES) for trk in self._tracks_by_cls[cid]
        ]
        lost_damp = float(self._cfg.lost_vel_damping)
        for trk in all_tracks:
            if trk.time_since_update >= 3:
                trk.mean[4] *= lost_damp
                trk.mean[5] *= lost_damp
        if len(all_tracks) >= 2:
            means_b = np.stack([t.mean for t in all_tracks], axis=0)
            covs_b = np.stack([t.cov for t in all_tracks], axis=0)
            lost_b = np.asarray([t.time_since_update > 0 for t in all_tracks], dtype=bool)
            p_means, p_covs = self._kf.predict_batch(means_b, covs_b, lost_b)
            for idx, trk in enumerate(all_tracks):
                trk.mean = p_means[idx]
                trk.cov = p_covs[idx]
                trk.age_frames += 1
                trk.time_since_update += 1
        elif len(all_tracks) == 1:
            trk = all_tracks[0]
            trk.mean, trk.cov = self._kf.predict(
                trk.mean, trk.cov, is_lost=(trk.time_since_update > 0)
            )
            trk.age_frames += 1
            trk.time_since_update += 1

        pred_box_by_id: dict[int, tuple[float, float, float, float]] = {
            t.track_id: ScaleProportionalKalman.mean_to_xyxy(t.mean, frame_wh) for t in all_tracks
        }

        dets_by_cls: dict[int, list[Detection]] = {cid: [] for cid in CANONICAL_CLASSES}
        for det in detections:
            dets_by_cls[int(det.class_id)].append(det)

        tracks_by_cls_in: dict[int, list[_Tracklet]] = {cid: [] for cid in CANONICAL_CLASSES}
        for t in all_tracks:
            tracks_by_cls_in[int(t.class_id)].append(t)

        unmatched_confirmed_all: list[_Tracklet] = []
        unmatched_high_dets_all: list[Detection] = []
        kept_survivors: list[_Tracklet] = []
        match_high_floor = min(float(self._cfg.high_conf), float(self._cfg.activation_thres))

        for cid in sorted(CANONICAL_CLASSES):
            tracks = tracks_by_cls_in[cid]
            cls_dets = dets_by_cls[cid]
            high_dets = [d for d in cls_dets if d.conf >= match_high_floor]
            low_dets = [d for d in cls_dets if self._cfg.conf_low <= d.conf < match_high_floor]

            confirmed_active: list[_Tracklet] = []
            lost_tracks: list[_Tracklet] = []
            tentative_pool: list[_Tracklet] = []
            for t in tracks:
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
                self._apply_match_updates_batch(confirmed_active, high_dets, m1, frame_idx)
                for ti, _ in m1:
                    kept_survivors.append(confirmed_active[ti])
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
                s2_ocm, s2_dir = self._direction_cost_and_mask(s2_tracks, s2_dets)
                m2, rem_s2_t, rem_high_s2 = linear_match(
                    s2_t_boxes,
                    s2_d_boxes,
                    beta_a=self._perspective_betas(s2_t_boxes, frame_wh),
                    beta_b=self._perspective_betas(s2_d_boxes, frame_wh),
                    min_biou=self._cfg.min_biou_s2,
                    size_ratio_max=self._cfg.size_ratio_max,
                    extra_disallow_mask=s2_dir,
                    extra_cost=s2_ocm,
                )
                self._apply_match_updates_batch(s2_tracks, s2_dets, m2, frame_idx)
                for ti, _ in m2:
                    kept_survivors.append(s2_tracks[ti])
            else:
                rem_s2_t = list(range(len(s2_tracks)))
                rem_high_s2 = list(range(len(s2_dets)))

            # Stage 3a: low-conf association on recently missed (<=2) confirmed tracks
            # Stage 3a-ext: extended low-conf recovery (2 < tsu <= stage3_max_tsu)
            s3_recent = [s2_tracks[i] for i in rem_s2_t if s2_tracks[i].time_since_update <= 2]
            s3_ext = [
                s2_tracks[i]
                for i in rem_s2_t
                if 2 < s2_tracks[i].time_since_update <= self._cfg.stage3_max_tsu
            ]
            still_lost = [
                s2_tracks[i]
                for i in rem_s2_t
                if s2_tracks[i].time_since_update > self._cfg.stage3_max_tsu
            ]
            rem_low_dets = list(low_dets)
            if s3_recent and rem_low_dets:
                s3_t_boxes = np.asarray(
                    [pred_box_by_id[t.track_id] for t in s3_recent], dtype=np.float64
                )
                s3_d_boxes = np.asarray([d.xyxy for d in rem_low_dets], dtype=np.float64)
                s3_ocm, s3_dir = self._direction_cost_and_mask(s3_recent, rem_low_dets)
                m3, rem_s3_t, rem_s3_d = linear_match(
                    s3_t_boxes,
                    s3_d_boxes,
                    beta_a=self._perspective_betas(s3_t_boxes, frame_wh),
                    beta_b=self._perspective_betas(s3_d_boxes, frame_wh),
                    min_biou=self._cfg.min_biou_s3,
                    size_ratio_max=self._cfg.size_ratio_max,
                    extra_disallow_mask=s3_dir,
                    extra_cost=s3_ocm,
                )
                self._apply_match_updates_batch(s3_recent, rem_low_dets, m3, frame_idx)
                for ti, _ in m3:
                    kept_survivors.append(s3_recent[ti])
                unmatched_confirmed_all.extend([s3_recent[i] for i in rem_s3_t])
                rem_low_dets = [rem_low_dets[j] for j in rem_s3_d]
            else:
                unmatched_confirmed_all.extend(s3_recent)

            if s3_ext and rem_low_dets:
                ext_t_boxes = np.asarray(
                    [pred_box_by_id[t.track_id] for t in s3_ext], dtype=np.float64
                )
                ext_d_boxes = np.asarray([d.xyxy for d in rem_low_dets], dtype=np.float64)
                ext_ocm, ext_dir = self._direction_cost_and_mask(s3_ext, rem_low_dets)
                m3e, rem_ext_t, rem_ext_d = linear_match(
                    ext_t_boxes,
                    ext_d_boxes,
                    beta_a=self._perspective_betas(ext_t_boxes, frame_wh),
                    beta_b=self._perspective_betas(ext_d_boxes, frame_wh),
                    min_biou=max(float(self._cfg.min_biou_s3), 0.25),
                    size_ratio_max=self._cfg.size_ratio_max,
                    extra_disallow_mask=ext_dir,
                    extra_cost=ext_ocm,
                )
                self._apply_match_updates_batch(s3_ext, rem_low_dets, m3e, frame_idx)
                for ti, _ in m3e:
                    kept_survivors.append(s3_ext[ti])
                unmatched_confirmed_all.extend([s3_ext[i] for i in rem_ext_t])
                rem_low_dets = [rem_low_dets[j] for j in rem_ext_d]
            else:
                unmatched_confirmed_all.extend(s3_ext)
            unmatched_confirmed_all.extend(still_lost)

            # Stage 4: same-class tentative tracks vs remaining high-conf detections
            rem_high_dets = [s2_dets[j] for j in rem_high_s2]
            if tentative_pool and rem_high_dets:
                s4_t_boxes = np.asarray(
                    [pred_box_by_id[t.track_id] for t in tentative_pool], dtype=np.float64
                )
                s4_d_boxes = np.asarray([d.xyxy for d in rem_high_dets], dtype=np.float64)
                m4, rem_tent, rem_det4 = linear_match(
                    s4_t_boxes,
                    s4_d_boxes,
                    beta_a=self._cfg.beta_1,
                    min_biou=self._cfg.min_biou_s1,
                    size_ratio_max=self._cfg.size_ratio_max,
                )
                self._apply_match_updates_batch(tentative_pool, rem_high_dets, m4, frame_idx)
                for ti, _ in m4:
                    kept_survivors.append(tentative_pool[ti])
                rem_tent_tracks = [tentative_pool[i] for i in rem_tent]
                unmatched_high_dets_all.extend([rem_high_dets[j] for j in rem_det4])
            else:
                rem_tent_tracks = list(tentative_pool)
                unmatched_high_dets_all.extend(rem_high_dets)

            # Stage 4b: low-conf continuation & tentative coasting
            if rem_tent_tracks and rem_low_dets:
                t4b_boxes = np.asarray(
                    [pred_box_by_id[t.track_id] for t in rem_tent_tracks], dtype=np.float64
                )
                d4b_boxes = np.asarray([d.xyxy for d in rem_low_dets], dtype=np.float64)
                m4b, rem_t4b, _ = linear_match(
                    t4b_boxes,
                    d4b_boxes,
                    beta_a=self._cfg.beta_1,
                    min_biou=max(float(self._cfg.min_biou_s3), 0.35),
                    size_ratio_max=self._cfg.size_ratio_max,
                )
                self._apply_match_updates_batch(
                    rem_tent_tracks, rem_low_dets, m4b, frame_idx, count_hit=False
                )
                for ti, _ in m4b:
                    kept_survivors.append(rem_tent_tracks[ti])
                rem_tent_tracks = [rem_tent_tracks[i] for i in rem_t4b]
            for tt in rem_tent_tracks:
                if tt.time_since_update <= self._cfg.tentative_max_miss:
                    kept_survivors.append(tt)

        # Stage 3b: cross-class compatible recovery (two-wheel {0,4}, four-wheel {1,2,3})
        if self._cfg.cross_class_matching and unmatched_confirmed_all and unmatched_high_dets_all:
            cc_t_boxes = np.asarray(
                [pred_box_by_id[t.track_id] for t in unmatched_confirmed_all], dtype=np.float64
            )
            cc_d_boxes = np.asarray([d.xyxy for d in unmatched_high_dets_all], dtype=np.float64)
            compat_disallow = np.asarray(
                [
                    [
                        _CLASS_COMPAT_GROUP[int(trk.class_id)]
                        != _CLASS_COMPAT_GROUP[int(det.class_id)]
                        for det in unmatched_high_dets_all
                    ]
                    for trk in unmatched_confirmed_all
                ],
                dtype=bool,
            )
            cc_ocm, dir_disallow = self._direction_cost_and_mask(
                unmatched_confirmed_all, unmatched_high_dets_all
            )
            if dir_disallow is not None:
                compat_disallow |= dir_disallow
            m_cc, rem_cc_t, rem_cc_d = linear_match(
                cc_t_boxes,
                cc_d_boxes,
                beta_a=self._perspective_betas(cc_t_boxes, frame_wh),
                beta_b=self._perspective_betas(cc_d_boxes, frame_wh),
                min_biou=max(self._cfg.min_biou_s2, self._cfg.cross_class_min_biou),
                size_ratio_max=self._cfg.size_ratio_max,
                extra_disallow_mask=compat_disallow,
                extra_cost=cc_ocm,
            )
            self._apply_match_updates_batch(
                unmatched_confirmed_all, unmatched_high_dets_all, m_cc, frame_idx
            )
            for ti, _ in m_cc:
                kept_survivors.append(unmatched_confirmed_all[ti])
            unmatched_confirmed_all = [unmatched_confirmed_all[i] for i in rem_cc_t]
            unmatched_high_dets_all = [unmatched_high_dets_all[j] for j in rem_cc_d]

        for trk in unmatched_confirmed_all:
            if trk.time_since_update <= self.lost_track_buffer_frames:
                kept_survivors.append(trk)

        # Deduplicate active confirmed tracks within compatible groups (no car+truck double box)
        active_confirmed = [
            (idx, trk, ScaleProportionalKalman.mean_to_xyxy(trk.mean, frame_wh))
            for idx, trk in enumerate(kept_survivors)
            if trk.confirmed and trk.time_since_update == 0
        ]
        active_confirmed.sort(
            key=lambda item: (item[1].hits, item[1].age_frames, item[1].conf),
            reverse=True,
        )
        kept_confirmed_info: list[tuple[tuple[float, float, float, float], int]] = []
        suppressed_idx: set[int] = set()
        n_ac = len(active_confirmed)
        if n_ac >= 2:
            ac_boxes = np.asarray([b for _, _, b in active_confirmed], dtype=np.float64)
            ac_grps = [_CLASS_COMPAT_GROUP[int(trk.class_id)] for _, trk, _ in active_confirmed]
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
                gi = ac_grps[i_ac]
                dup = False
                for j_ac in kept_ac_pos:
                    if ac_grps[j_ac] != gi:
                        continue
                    iou_v = iou_r[j_ac]
                    if iou_v >= dup_t or (iou_v >= nest_iou and iomin_r[j_ac] >= nest_iomin):
                        dup = True
                        break
                if dup:
                    suppressed_idx.add(active_confirmed[i_ac][0])
                else:
                    kept_ac_pos.append(i_ac)
                    kept_confirmed_info.append((active_confirmed[i_ac][2], gi))
        elif n_ac == 1:
            kept_confirmed_info.append(
                (active_confirmed[0][2], _CLASS_COMPAT_GROUP[int(active_confirmed[0][1].class_id)])
            )
        if suppressed_idx:
            kept_survivors = [t for i, t in enumerate(kept_survivors) if i not in suppressed_idx]

        # Guard Stage 4 spawning against active confirmed boxes (vectorized within compat groups)
        rem_spawn = [d for d in unmatched_high_dets_all if d.conf >= self._cfg.activation_thres]
        if rem_spawn:
            g_boxes_list = [b for b, _ in kept_confirmed_info]
            g_grps_list = [g for _, g in kept_confirmed_info]
            for det in rem_spawn:
                d_grp = _CLASS_COMPAT_GROUP[int(det.class_id)]
                dx1, dy1, dx2, dy2 = det.xyxy
                d_area = max(1e-6, (dx2 - dx1) * (dy2 - dy1))
                blocked = False
                for gb, gg in zip(g_boxes_list, g_grps_list, strict=True):
                    if gg != d_grp:
                        continue
                    inter_w = min(dx2, gb[2]) - max(dx1, gb[0])
                    if inter_w <= 0.0:
                        continue
                    inter_h = min(dy2, gb[3]) - max(dy1, gb[1])
                    if inter_h <= 0.0:
                        continue
                    inter_a = inter_w * inter_h
                    g_area = max(1e-6, (gb[2] - gb[0]) * (gb[3] - gb[1]))
                    iou_s = inter_a / max(1e-6, d_area + g_area - inter_a)
                    iomin_s = inter_a / min(d_area, g_area)
                    if iou_s >= self._cfg.spawn_overlap_iou_max or (
                        iou_s >= 0.35 and iomin_s >= 0.80
                    ):
                        blocked = True
                        break
                if blocked:
                    continue
                meas = _xyxy_to_xc_yc_w_h(det.xyxy)
                mean0, cov0 = self._kf.initiate(meas)
                votes = [0.0] * 6
                votes[int(det.class_id)] = float(det.conf)
                g_boxes_list.append(det.xyxy)
                g_grps_list.append(d_grp)
                obs_xy = (float(meas[0]), float(meas[1]))
                kept_survivors.append(
                    _Tracklet(
                        track_id=self._alloc_id(),
                        class_id=det.class_id,
                        mean=mean0,
                        cov=cov0,
                        last_obs_xy=obs_xy,
                        last_obs_xywh=(
                            obs_xy[0],
                            obs_xy[1],
                            float(meas[2]),
                            float(meas[3]),
                        ),
                        last_obs_frame=frame_idx,
                        last_obs_mean=mean0.copy(),
                        last_obs_cov=cov0.copy(),
                        obs_history=[(frame_idx, obs_xy[0], obs_xy[1])],
                        obs_vel_xy=(0.0, 0.0),
                        conf=det.conf,
                        hits=1,
                        age_frames=1,
                        time_since_update=0,
                        confirmed=self._should_confirm(1, det.conf),
                        class_votes=votes,
                    )
                )

        self._tracks_by_cls = {cid: [] for cid in CANONICAL_CLASSES}
        for t in kept_survivors:
            self._tracks_by_cls[int(t.class_id)].append(t)

        return self._emit_active(frame_idx, ts_ms, frame_wh)
