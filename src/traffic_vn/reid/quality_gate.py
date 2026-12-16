"""Cheap-first Lazy Quality Gate & Viewpoint Trigger for VN Edge Re-ID (zero torch)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES
from traffic_vn.schemas import ReidConfig, TrackState

TriggerReason = Literal[
    "TRACK_BIRTH",
    "OCCLUSION_RECOVERY",
    "VIEWPOINT_SHIFT",
    "QUALITY_REFRESH",
    "EXIT_ROI",
]


@dataclass(frozen=True, slots=True)
class KeyframeCandidate:
    """Selected track observation passing cheap geometry and Laplacian sharpness checks."""

    track_id: int
    class_name: str
    frame_idx: int
    ts_ms: int
    xyxy: tuple[float, float, float, float]
    quality: float
    reason: TriggerReason
    part_vis: tuple[float, float]


@dataclass(slots=True)
class GeoSurvivor:
    """Track observation passing geometric quality gate, awaiting Laplacian sharpness check."""

    track_id: int
    class_name: str
    xyxy: tuple[float, float, float, float]
    geom_q: float
    reason: TriggerReason
    over_base_budget: bool
    is_exit_roi: bool
    heading_rad: float | None
    aspect_wh: float
    part_vis: tuple[float, float]
    ix1: int
    iy1: int
    ix2: int
    iy2: int


@dataclass(slots=True)
class _TrackGateHistory:
    keyframes_emitted: int = 0
    best_quality: float = 0.0
    last_emit_frame: int = -10_000
    was_occluded: bool = False
    last_heading_rad: float | None = None
    last_aspect_wh: float | None = None
    prev_center_xy: tuple[float, float] | None = None


def _batch_box_occlusion_stats(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return vectorized `(max_overlap_iou, lower_fg_occ, upper_fg_occ)` arrays for `(N, 4)`."""
    n = int(boxes.shape[0])
    zeros = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return zeros, zeros.copy(), zeros.copy()

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(1e-6, (x2 - x1) * (y2 - y1))

    iw = np.maximum(
        0.0, np.minimum(x2[:, None], x2[None, :]) - np.maximum(x1[:, None], x1[None, :])
    )
    ih = np.maximum(
        0.0, np.minimum(y2[:, None], y2[None, :]) - np.maximum(y1[:, None], y1[None, :])
    )
    inter = iw * ih
    union = np.maximum(1e-6, areas[:, None] + areas[None, :] - inter)
    iou = inter / union
    np.fill_diagonal(iou, 0.0)
    max_ious = np.max(iou, axis=1)

    ymid = 0.5 * (y1 + y2)
    half_h = np.maximum(1e-3, 0.5 * (y2 - y1))
    lower_areas = np.maximum(1e-6, (x2 - x1) * half_h)

    fg_mask = y2[None, :] > (y2[:, None] + 2.0)
    np.fill_diagonal(fg_mask, False)

    ly = np.maximum(
        0.0, np.minimum(y2[:, None], y2[None, :]) - np.maximum(ymid[:, None], y1[None, :])
    )
    uy = np.maximum(
        0.0, np.minimum(ymid[:, None], y2[None, :]) - np.maximum(y1[:, None], y1[None, :])
    )
    l_inter = np.where(fg_mask, iw * ly, 0.0)
    u_inter = np.where(fg_mask, iw * uy, 0.0)

    lower_occs = np.clip(np.max(l_inter, axis=1) / lower_areas, 0.0, 1.0)
    upper_occs = np.clip(np.max(u_inter, axis=1) / lower_areas, 0.0, 1.0)
    return max_ious, lower_occs, upper_occs


def _box_occlusion_stats(idx: int, boxes: np.ndarray) -> tuple[float, float, float]:
    """Return `(max_overlap_iou, lower_foreground_occ, upper_foreground_occ)` for box `idx`."""
    n = int(boxes.shape[0])
    if n <= 1:
        return 0.0, 0.0, 0.0
    bx1, by1, bx2, by2 = boxes[idx]
    b_area = max(1e-6, (bx2 - bx1) * (by2 - by1))

    ix1 = np.maximum(bx1, boxes[:, 0])
    iy1 = np.maximum(by1, boxes[:, 1])
    ix2 = np.minimum(bx2, boxes[:, 2])
    iy2 = np.minimum(by2, boxes[:, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    areas = np.maximum(1e-6, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    iou = inter / np.maximum(1e-6, b_area + areas - inter)
    iou[idx] = 0.0
    max_iou = float(np.max(iou))

    # Foreground occlusion mask: other boxes whose bottom footpoint is closer to camera (y2 > by2).
    fg_mask = boxes[:, 3] > (by2 + 2.0)
    fg_mask[idx] = False
    if not bool(np.any(fg_mask)):
        return max_iou, 0.0, 0.0

    ymid = 0.5 * (by1 + by2)
    half_h = max(1e-3, 0.5 * (by2 - by1))
    fg_boxes = boxes[fg_mask]
    # Lower half occlusion
    lx1 = np.maximum(bx1, fg_boxes[:, 0])
    ly1 = np.maximum(ymid, fg_boxes[:, 1])
    lx2 = np.minimum(bx2, fg_boxes[:, 2])
    ly2 = np.minimum(by2, fg_boxes[:, 3])
    lower_inter = np.maximum(0.0, lx2 - lx1) * np.maximum(0.0, ly2 - ly1)
    lower_area = max(1e-6, (bx2 - bx1) * half_h)
    lower_occ = min(1.0, float(np.max(lower_inter)) / lower_area)

    # Upper half occlusion
    ux1 = np.maximum(bx1, fg_boxes[:, 0])
    uy1 = np.maximum(by1, fg_boxes[:, 1])
    ux2 = np.minimum(bx2, fg_boxes[:, 2])
    uy2 = np.minimum(ymid, fg_boxes[:, 3])
    upper_inter = np.maximum(0.0, ux2 - ux1) * np.maximum(0.0, uy2 - uy1)
    upper_occ = min(1.0, float(np.max(upper_inter)) / lower_area)
    return max_iou, lower_occ, upper_occ


def _angle_diff_deg(a_rad: float, b_rad: float) -> float:
    diff = abs(a_rad - b_rad) % (2.0 * math.pi)
    if diff > math.pi:
        diff = 2.0 * math.pi - diff
    return math.degrees(diff)


class LazyQualityGate:
    """Zero-ML cheap-first keyframe selector reducing Re-ID GPU/CPU calls by >= 92%."""

    def __init__(self, cfg: ReidConfig | None = None) -> None:
        self._cfg = cfg or ReidConfig()
        self._hist: dict[int, _TrackGateHistory] = {}
        self.total_track_observations = 0
        self.selected_keyframes = 0

    @property
    def skip_ratio(self) -> float:
        if self.total_track_observations == 0:
            return 0.0
        return 1.0 - (float(self.selected_keyframes) / float(self.total_track_observations))

    def prune_stale_tracks(self, active_ids: set[int]) -> None:
        for tid in [k for k in self._hist if k not in active_ids]:
            self._hist.pop(tid, None)

    def select_geometry_candidates(
        self,
        tracks: Sequence[TrackState],
        *,
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int],
    ) -> list[GeoSurvivor]:
        """Run cheap geometry/trigger filters without touching pixels (for batched GPU crops)."""
        del ts_ms
        fw, fh = int(frame_wh[0]), int(frame_wh[1])
        if not tracks or fw <= 0 or fh <= 0:
            return []
        active_tracks = [t for t in tracks if t.time_since_update == 0]
        if not active_tracks:
            return []

        boxes = np.asarray([t.xyxy for t in active_tracks], dtype=np.float64)
        max_ious, lower_occs, upper_occs = _batch_box_occlusion_stats(boxes)
        survivors: list[GeoSurvivor] = []
        viewpoint_rad_thres = self._cfg.viewpoint_angle_deg
        exit_margin_x = 0.06 * float(fw)
        exit_margin_y = 0.06 * float(fh)

        for idx, tr in enumerate(active_tracks):
            self.total_track_observations += 1
            cls_name = CANONICAL_CLASSES.get(int(tr.class_id), "motorbike")
            hist = self._hist.setdefault(int(tr.track_id), _TrackGateHistory())

            x1, y1, x2, y2 = tr.xyxy
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            area = bw * bh
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            heading_rad: float | None = None
            if hist.prev_center_xy is not None:
                dx = cx - hist.prev_center_xy[0]
                dy = cy - hist.prev_center_xy[1]
                if math.hypot(dx, dy) >= 2.5:
                    heading_rad = math.atan2(dy, dx)
                    if hist.last_heading_rad is None and hist.keyframes_emitted > 0:
                        hist.last_heading_rad = heading_rad
            hist.prev_center_xy = (cx, cy)

            soft_cap = 2 * self._cfg.max_keyframes_per_track
            if hist.keyframes_emitted >= soft_cap:
                continue
            over_base_budget = hist.keyframes_emitted >= self._cfg.max_keyframes_per_track

            min_area = (
                self._cfg.min_area_motorbike_px
                if cls_name in {"motorbike", "bicycle", "person"}
                else self._cfg.min_area_vehicle_px
            )
            if area < min_area:
                continue

            clipped_w = max(0.0, min(float(fw), x2) - max(0.0, x1))
            clipped_h = max(0.0, min(float(fh), y2) - max(0.0, y1))
            vis_ratio = (clipped_w * clipped_h) / area
            trunc = max(0.0, 1.0 - vis_ratio)
            if trunc > self._cfg.max_border_truncation:
                continue

            max_iou = float(max_ious[idx])
            lower_occ = float(lower_occs[idx])
            upper_occ = float(upper_occs[idx])
            if max_iou > self._cfg.max_occlusion_iou:
                hist.was_occluded = True
                continue

            aspect_wh = bw / bh
            near_border = (
                x1 <= exit_margin_x
                or x2 >= float(fw) - exit_margin_x
                or y1 <= exit_margin_y
                or y2 >= float(fh) - exit_margin_y
            )
            is_exit_roi = near_border and (frame_idx - hist.last_emit_frame) >= 6
            reason: TriggerReason | None = None
            if hist.keyframes_emitted == 0:
                reason = "TRACK_BIRTH"
            elif not over_base_budget and hist.was_occluded:
                reason = "OCCLUSION_RECOVERY"
                hist.was_occluded = False
            elif (
                heading_rad is not None
                and hist.last_heading_rad is not None
                and _angle_diff_deg(heading_rad, hist.last_heading_rad) >= viewpoint_rad_thres
            ) or (
                hist.last_aspect_wh is not None
                and abs(aspect_wh - hist.last_aspect_wh) / max(1e-3, hist.last_aspect_wh)
                >= self._cfg.aspect_ratio_shift
            ):
                reason = "VIEWPOINT_SHIFT"
            elif is_exit_roi:
                reason = "EXIT_ROI"

            s_area = min(1.0, math.sqrt(area / max(1.0, min_area * 16.0)))
            geom_q = (
                0.25 * float(tr.conf)
                + 0.30 * (1.0 - min(1.0, max_iou))
                + 0.20 * s_area
                + 0.10 * (1.0 - min(1.0, trunc))
            )

            if reason is None:
                if (frame_idx - hist.last_emit_frame) >= 12 and (geom_q + 0.15) > (
                    hist.best_quality + 0.08
                ):
                    reason = "QUALITY_REFRESH"
                else:
                    continue

            ix1 = max(0, int(math.floor(x1)))
            iy1 = max(0, int(math.floor(y1)))
            ix2 = min(fw, int(math.ceil(x2)))
            iy2 = min(fh, int(math.ceil(y2)))
            if ix2 <= ix1 + 4 or iy2 <= iy1 + 4:
                continue

            part_vis = (round(1.0 - upper_occ, 4), round(1.0 - lower_occ, 4))
            survivors.append(
                GeoSurvivor(
                    track_id=int(tr.track_id),
                    class_name=cls_name,
                    xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    geom_q=geom_q,
                    reason=reason,
                    over_base_budget=over_base_budget,
                    is_exit_roi=is_exit_roi,
                    heading_rad=heading_rad,
                    aspect_wh=aspect_wh,
                    part_vis=part_vis,
                    ix1=ix1,
                    iy1=iy1,
                    ix2=ix2,
                    iy2=iy2,
                )
            )
        return survivors

    def finalize_candidates_with_sharpness(
        self,
        survivors: Sequence[GeoSurvivor],
        lap_vars: Sequence[float],
        *,
        frame_idx: int,
        ts_ms: int,
    ) -> list[tuple[int, KeyframeCandidate]]:
        """Finalize geometric survivors using precomputed Laplacian variances.

        Returns list of `(survivor_index, KeyframeCandidate)` preserving mapping back to crops.
        """
        selected: list[tuple[int, KeyframeCandidate]] = []
        sharp_ref = max(1.0, self._cfg.sharpness_ref)
        for s_idx, (surv, lap_var) in enumerate(zip(survivors, lap_vars, strict=True)):
            hist = self._hist.setdefault(int(surv.track_id), _TrackGateHistory())
            s_sharp = min(1.0, float(lap_var) / sharp_ref)
            quality = min(1.0, max(0.0, surv.geom_q + 0.15 * s_sharp))
            reason: TriggerReason = surv.reason

            if surv.over_base_budget:
                if (
                    reason == "VIEWPOINT_SHIFT"
                    and quality <= hist.best_quality + 0.08
                    and surv.is_exit_roi
                ):
                    reason = "EXIT_ROI"
                if reason not in {"QUALITY_REFRESH", "VIEWPOINT_SHIFT", "EXIT_ROI"}:
                    continue
                if reason != "EXIT_ROI" and quality <= hist.best_quality + 0.08:
                    continue
            elif reason == "QUALITY_REFRESH" and quality <= hist.best_quality + 0.05:
                continue

            hist.keyframes_emitted += 1
            hist.last_emit_frame = frame_idx
            hist.best_quality = max(hist.best_quality, quality)
            if surv.heading_rad is not None:
                hist.last_heading_rad = surv.heading_rad
            hist.last_aspect_wh = surv.aspect_wh
            self.selected_keyframes += 1

            selected.append(
                (
                    s_idx,
                    KeyframeCandidate(
                        track_id=surv.track_id,
                        class_name=surv.class_name,
                        frame_idx=frame_idx,
                        ts_ms=ts_ms,
                        xyxy=surv.xyxy,
                        quality=round(quality, 4),
                        reason=reason,
                        part_vis=surv.part_vis,
                    ),
                )
            )
        return selected

    def select(
        self,
        frame_bgr: np.ndarray | None,
        tracks: Sequence[TrackState],
        *,
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
        crop_fn: Callable[[int, int, int, int], np.ndarray] | None = None,
    ) -> list[KeyframeCandidate]:
        """Select keyframe candidates needing Re-ID embedding extraction this frame."""
        if not tracks:
            return []
        if frame_wh is not None:
            fw, fh = int(frame_wh[0]), int(frame_wh[1])
        elif frame_bgr is not None and frame_bgr.size > 0:
            fh, fw = frame_bgr.shape[:2]
        else:
            return []
        if fw <= 0 or fh <= 0:
            return []
        if crop_fn is None and (frame_bgr is None or frame_bgr.size == 0):
            return []

        survivors = self.select_geometry_candidates(
            tracks, frame_idx=frame_idx, ts_ms=ts_ms, frame_wh=(fw, fh)
        )
        if not survivors:
            return []

        valid_survs: list[GeoSurvivor] = []
        lap_vars: list[float] = []
        for surv in survivors:
            crop_bgr = (
                crop_fn(surv.ix1, surv.iy1, surv.ix2, surv.iy2) if crop_fn is not None else None
            )
            if crop_bgr is None:
                assert frame_bgr is not None
                crop_bgr = frame_bgr[surv.iy1 : surv.iy2, surv.ix1 : surv.ix2]
            if crop_bgr.size == 0:
                continue
            patch = cv2.resize(crop_bgr, (96, 96), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
            if gray.dtype == np.uint8:
                ddepth = cv2.CV_16S
            elif gray.dtype == np.float32:
                ddepth = cv2.CV_32F
            else:
                gray = gray.astype(np.float64, copy=False)
                ddepth = cv2.CV_64F
            lap = cv2.Laplacian(gray, ddepth)
            _, stddev = cv2.meanStdDev(lap)
            s0 = float(stddev[0, 0])
            lap_vars.append(s0 * s0 if math.isfinite(s0) else 0.0)
            valid_survs.append(surv)

        if not valid_survs:
            return []
        return [
            cand
            for _, cand in self.finalize_candidates_with_sharpness(
                valid_survs, lap_vars, frame_idx=frame_idx, ts_ms=ts_ms
            )
        ]
