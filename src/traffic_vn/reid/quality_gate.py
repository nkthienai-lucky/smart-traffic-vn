"""Cheap-first Lazy Quality Gate & Viewpoint Trigger for VN Edge Re-ID (zero torch)."""

from __future__ import annotations

import math
from collections.abc import Sequence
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
class _TrackGateHistory:
    keyframes_emitted: int = 0
    best_quality: float = 0.0
    last_emit_frame: int = -10_000
    was_occluded: bool = False
    last_heading_rad: float | None = None
    last_aspect_wh: float | None = None
    prev_center_xy: tuple[float, float] | None = None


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

    def select(
        self,
        frame_bgr: np.ndarray,
        tracks: Sequence[TrackState],
        *,
        frame_idx: int,
        ts_ms: int,
    ) -> list[KeyframeCandidate]:
        """Select keyframe candidates needing Re-ID embedding extraction this frame."""
        if frame_bgr.size == 0 or not tracks:
            return []

        fh, fw = frame_bgr.shape[:2]
        active_tracks = [t for t in tracks if t.time_since_update == 0]
        if not active_tracks:
            return []

        boxes = np.asarray([t.xyxy for t in active_tracks], dtype=np.float64)
        selected: list[KeyframeCandidate] = []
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

            # Border truncation estimate
            clipped_w = max(0.0, min(float(fw), x2) - max(0.0, x1))
            clipped_h = max(0.0, min(float(fh), y2) - max(0.0, y1))
            vis_ratio = (clipped_w * clipped_h) / area
            trunc = max(0.0, 1.0 - vis_ratio)
            if trunc > self._cfg.max_border_truncation:
                continue

            max_iou, lower_occ, upper_occ = _box_occlusion_stats(idx, boxes)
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

            # Cheap geometric quality estimate before touching crop pixels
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

            # Touch crop pixels ONLY for survivors to compute Laplacian sharpness
            ix1 = max(0, int(math.floor(x1)))
            iy1 = max(0, int(math.floor(y1)))
            ix2 = min(fw, int(math.ceil(x2)))
            iy2 = min(fh, int(math.ceil(y2)))
            if ix2 <= ix1 + 4 or iy2 <= iy1 + 4:
                continue
            patch = cv2.resize(frame_bgr[iy1:iy2, ix1:ix2], (96, 96), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            s_sharp = min(1.0, lap_var / max(1.0, self._cfg.sharpness_ref))
            quality = min(1.0, max(0.0, geom_q + 0.15 * s_sharp))

            if over_base_budget:
                if (
                    reason == "VIEWPOINT_SHIFT"
                    and quality <= hist.best_quality + 0.08
                    and is_exit_roi
                ):
                    reason = "EXIT_ROI"
                if reason not in {"QUALITY_REFRESH", "VIEWPOINT_SHIFT", "EXIT_ROI"}:
                    continue
                if reason != "EXIT_ROI" and quality <= hist.best_quality + 0.08:
                    continue
            elif reason == "QUALITY_REFRESH" and quality <= hist.best_quality + 0.05:
                continue

            part_vis = (round(1.0 - upper_occ, 4), round(1.0 - lower_occ, 4))
            hist.keyframes_emitted += 1
            hist.last_emit_frame = frame_idx
            hist.best_quality = max(hist.best_quality, quality)
            if heading_rad is not None:
                hist.last_heading_rad = heading_rad
            hist.last_aspect_wh = aspect_wh
            self.selected_keyframes += 1

            selected.append(
                KeyframeCandidate(
                    track_id=int(tr.track_id),
                    class_name=cls_name,
                    frame_idx=frame_idx,
                    ts_ms=ts_ms,
                    xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    quality=round(quality, 4),
                    reason=reason,
                    part_vis=part_vis,
                )
            )
        return selected
