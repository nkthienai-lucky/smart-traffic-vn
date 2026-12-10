"""Per-class BaselineByteTrack with 8-state Kalman filter and safe predict_only clamping."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES
from traffic_vn.schemas import CanonicalClassId, Detection, TrackState

_MIN_ASPECT_RATIO = 0.05
_MIN_HEIGHT = 1.0
_MIN_BOX_EDGE = 1.0


def _xyxy_to_xc_yc_a_h(xyxy: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = xyxy
    w = max(_MIN_BOX_EDGE, x2 - x1)
    h = max(_MIN_HEIGHT, y2 - y1)
    xc = x1 + 0.5 * w
    yc = y1 + 0.5 * h
    a = max(_MIN_ASPECT_RATIO, w / h)
    return np.array([xc, yc, a, h], dtype=np.float64)


def _state_to_xyxy(
    mean: np.ndarray,
    frame_wh: tuple[int, int] | None = None,
) -> tuple[float, float, float, float]:
    """Clamp aspect ratio and height, convert to xyxy, and optionally clamp to frame bounds."""
    xc = float(mean[0])
    yc = float(mean[1])
    a = max(_MIN_ASPECT_RATIO, float(mean[2]))
    h = max(_MIN_HEIGHT, float(mean[3]))
    w = max(_MIN_BOX_EDGE, a * h)
    x1 = xc - 0.5 * w
    y1 = yc - 0.5 * h
    x2 = xc + 0.5 * w
    y2 = yc + 0.5 * h

    if frame_wh is not None:
        fw, fh = float(frame_wh[0]), float(frame_wh[1])
        x1 = max(0.0, min(fw - _MIN_BOX_EDGE, x1))
        y1 = max(0.0, min(fh - _MIN_BOX_EDGE, y1))
        x2 = max(x1 + _MIN_BOX_EDGE, min(fw, x2))
        y2 = max(y1 + _MIN_BOX_EDGE, min(fh, y2))
    elif x2 <= x1 or y2 <= y1:
        x2 = x1 + _MIN_BOX_EDGE
        y2 = y1 + _MIN_BOX_EDGE

    return (x1, y1, x2, y2)


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


class _Kalman8D:
    """Constant-velocity 8D Kalman filter [xc, yc, a, h, vx, vy, va, vh]."""

    def __init__(self) -> None:
        self._f = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._f[i, i + 4] = 1.0
        self._h = np.eye(4, 8, dtype=np.float64)
        self._std_pos = 1.0 / 20.0
        self._std_vel = 1.0 / 160.0

    def initiate(self, meas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.zeros(8, dtype=np.float64)
        mean[:4] = meas
        h = max(_MIN_HEIGHT, float(meas[3]))
        std = np.array(
            [
                2.0 * self._std_pos * h,
                2.0 * self._std_pos * h,
                1e-2,
                2.0 * self._std_pos * h,
                10.0 * self._std_vel * h,
                10.0 * self._std_vel * h,
                1e-5,
                10.0 * self._std_vel * h,
            ],
            dtype=np.float64,
        )
        return mean, np.diag(std * std)

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = max(_MIN_HEIGHT, float(mean[3]))
        std = np.array(
            [
                self._std_pos * h,
                self._std_pos * h,
                1e-2,
                self._std_pos * h,
                self._std_vel * h,
                self._std_vel * h,
                1e-5,
                self._std_vel * h,
            ],
            dtype=np.float64,
        )
        q = np.diag(std * std)
        mean_p = self._f @ mean
        mean_p[2] = max(_MIN_ASPECT_RATIO, float(mean_p[2]))
        mean_p[3] = max(_MIN_HEIGHT, float(mean_p[3]))
        cov_p = self._f @ cov @ self._f.T + q
        cov_p = 0.5 * (cov_p + cov_p.T)
        return mean_p, cov_p

    def update(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        meas: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        h = max(_MIN_HEIGHT, float(mean[3]))
        r_std = np.array(
            [self._std_pos * h, self._std_pos * h, 1e-1, self._std_pos * h],
            dtype=np.float64,
        )
        r = np.diag(r_std * r_std)
        s = self._h @ cov @ self._h.T + r
        k = np.linalg.solve(s.T, self._h @ cov.T).T
        mean_u = mean + k @ (meas - self._h @ mean)
        mean_u[2] = max(_MIN_ASPECT_RATIO, float(mean_u[2]))
        mean_u[3] = max(_MIN_HEIGHT, float(mean_u[3]))
        i_kh = np.eye(8, dtype=np.float64) - k @ self._h
        cov_u = i_kh @ cov @ i_kh.T + k @ r @ k.T
        cov_u = 0.5 * (cov_u + cov_u.T)
        return mean_u, cov_u


@dataclass(slots=True)
class _STrack:
    track_id: int
    class_id: CanonicalClassId
    mean: np.ndarray
    cov: np.ndarray
    conf: float
    hits: int
    age_frames: int
    time_since_update: int
    confirmed: bool


def _associate_iou(
    tracks: list[_STrack],
    dets: list[Detection],
    iou_thres: float,
    frame_wh: tuple[int, int] | None,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))

    t_boxes = np.asarray([_state_to_xyxy(t.mean, frame_wh) for t in tracks], dtype=np.float64)
    d_boxes = np.asarray([d.xyxy for d in dets], dtype=np.float64)
    ious = _iou_matrix(t_boxes, d_boxes)
    cost = 1.0 - ious
    row_ind, col_ind = linear_sum_assignment(cost)

    matches: list[tuple[int, int]] = []
    matched_t: set[int] = set()
    matched_d: set[int] = set()
    for r, c in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        if ious[r, c] >= iou_thres:
            matches.append((r, c))
            matched_t.add(r)
            matched_d.add(c)

    unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
    unmatched_d = [j for j in range(len(dets)) if j not in matched_d]
    return matches, unmatched_t, unmatched_d


class BaselineByteTrack:
    """Per-class ByteTrack baseline with FPS-scaled lost buffer and safe predict_only."""

    def __init__(
        self,
        *,
        high_conf: float = 0.55,
        conf_low: float = 0.15,
        activation_thres: float = 0.55,
        iou_thres: float = 0.20,
        min_consecutive_frames: int = 3,
        lost_track_buffer_sec: float = 2.0,
        effective_fps: float = 30.0,
    ) -> None:
        self.high_conf = high_conf
        self.conf_low = conf_low
        self.activation_thres = activation_thres
        self.iou_thres = iou_thres
        self.min_consecutive_frames = max(1, int(min_consecutive_frames))
        self.lost_track_buffer_sec = lost_track_buffer_sec
        self.effective_fps = effective_fps
        self.lost_track_buffer_frames = max(1, round(lost_track_buffer_sec * effective_fps))

        self._kf = _Kalman8D()
        self._next_id = 1
        self._tracks_by_cls: dict[int, list[_STrack]] = {cid: [] for cid in CANONICAL_CLASSES}

    def reset(self) -> None:
        """Clear all active/lost tracks and reset ID counter."""
        self._next_id = 1
        self._tracks_by_cls = {cid: [] for cid in CANONICAL_CLASSES}

    def _alloc_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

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
                    TrackState(
                        track_id=trk.track_id,
                        frame_idx=frame_idx,
                        ts_ms=ts_ms,
                        xyxy=_state_to_xyxy(trk.mean, frame_wh),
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
        """Advance Kalman predictions without detector updates (for adaptive stride)."""
        states: list[TrackState] = []
        for cid in sorted(self._tracks_by_cls):
            kept: list[_STrack] = []
            for trk in self._tracks_by_cls[cid]:
                trk.mean, trk.cov = self._kf.predict(trk.mean, trk.cov)
                trk.age_frames += 1
                if not is_stride_skip:
                    trk.time_since_update += 1

                if is_stride_skip:
                    kept.append(trk)
                    if trk.confirmed and trk.time_since_update == 0:
                        states.append(
                            TrackState(
                                track_id=trk.track_id,
                                frame_idx=frame_idx,
                                ts_ms=ts_ms,
                                xyxy=_state_to_xyxy(trk.mean, frame_wh),
                                conf=trk.conf,
                                class_id=trk.class_id,
                                age_frames=trk.age_frames,
                                time_since_update=0,
                            )
                        )
                elif trk.confirmed and trk.time_since_update <= self.lost_track_buffer_frames:
                    kept.append(trk)
                    states.append(
                        TrackState(
                            track_id=trk.track_id,
                            frame_idx=frame_idx,
                            ts_ms=ts_ms,
                            xyxy=_state_to_xyxy(trk.mean, frame_wh),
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
        """Run per-class two-stage ByteTrack association and return active confirmed tracks."""
        dets_by_cls: dict[int, list[Detection]] = {cid: [] for cid in CANONICAL_CLASSES}
        for det in detections:
            dets_by_cls[int(det.class_id)].append(det)

        for cid, cls_dets in dets_by_cls.items():
            tracks = self._tracks_by_cls[cid]
            for trk in tracks:
                trk.mean, trk.cov = self._kf.predict(trk.mean, trk.cov)
                trk.age_frames += 1
                trk.time_since_update += 1

            high_dets = [d for d in cls_dets if d.conf >= self.high_conf]
            low_dets = [d for d in cls_dets if self.conf_low <= d.conf < self.high_conf]

            confirmed_pool = [t for t in tracks if t.confirmed]
            tentative_pool = [t for t in tracks if not t.confirmed]

            # Stage 1: match high-confidence detections to confirmed (tracked + lost)
            m1, rem_conf_idx, rem_high_idx = _associate_iou(
                confirmed_pool, high_dets, self.iou_thres, frame_wh
            )
            for ti, di in m1:
                trk = confirmed_pool[ti]
                det = high_dets[di]
                trk.mean, trk.cov = self._kf.update(trk.mean, trk.cov, _xyxy_to_xc_yc_a_h(det.xyxy))
                trk.conf = det.conf
                trk.hits += 1
                trk.time_since_update = 0

            # Stage 2: match low-confidence detections to recently active confirmed tracks
            active_unmatched = [
                confirmed_pool[i] for i in rem_conf_idx if confirmed_pool[i].time_since_update <= 2
            ]
            dormant_confirmed = [
                confirmed_pool[i] for i in rem_conf_idx if confirmed_pool[i].time_since_update > 2
            ]
            m2, rem_active_idx, _ = _associate_iou(
                active_unmatched, low_dets, self.iou_thres, frame_wh
            )
            for ti, di in m2:
                trk = active_unmatched[ti]
                det = low_dets[di]
                trk.mean, trk.cov = self._kf.update(trk.mean, trk.cov, _xyxy_to_xc_yc_a_h(det.xyxy))
                trk.conf = det.conf
                trk.hits += 1
                trk.time_since_update = 0

            # Stage 3: match remaining high detections to tentative tracks
            rem_high_dets = [high_dets[i] for i in rem_high_idx]
            m3, rem_tent_idx, new_det_idx = _associate_iou(
                tentative_pool, rem_high_dets, self.iou_thres, frame_wh
            )
            for ti, di in m3:
                trk = tentative_pool[ti]
                det = rem_high_dets[di]
                trk.mean, trk.cov = self._kf.update(trk.mean, trk.cov, _xyxy_to_xc_yc_a_h(det.xyxy))
                trk.conf = det.conf
                trk.hits += 1
                trk.time_since_update = 0
                if trk.hits >= self.min_consecutive_frames:
                    trk.confirmed = True

            next_tracks: list[_STrack] = []
            for trk in confirmed_pool:
                if trk.time_since_update <= self.lost_track_buffer_frames:
                    next_tracks.append(trk)
            for ti in range(len(tentative_pool)):
                if ti not in rem_tent_idx or tentative_pool[ti].time_since_update == 0:
                    next_tracks.append(tentative_pool[ti])

            # Avoid unused variable lint by keeping dormant_confirmed accounted in confirmed_pool
            _ = (rem_active_idx, dormant_confirmed)

            for di in new_det_idx:
                det = rem_high_dets[di]
                if det.conf < self.activation_thres:
                    continue
                mean0, cov0 = self._kf.initiate(_xyxy_to_xc_yc_a_h(det.xyxy))
                confirmed_now = self.min_consecutive_frames <= 1
                next_tracks.append(
                    _STrack(
                        track_id=self._alloc_id(),
                        class_id=det.class_id,
                        mean=mean0,
                        cov=cov0,
                        conf=det.conf,
                        hits=1,
                        age_frames=1,
                        time_since_update=0,
                        confirmed=confirmed_now,
                    )
                )

            self._tracks_by_cls[cid] = next_tracks

        return self._emit_active(frame_idx, ts_ms, frame_wh)
