"""Anti-False-Alarm Violation FSM (IDLE -> SUSPECT -> CONFIRMED -> RESOLVED)."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from traffic_vn.analytics.homography import (
    HomographyProjector,
    as_polygon_array,
    point_in_polygon_pts,
    polygon_bbox,
)
from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES
from traffic_vn.schemas import (
    CameraCalibrationConfig,
    CanonicalClassName,
    LaneZoneConfig,
    NoStopZoneConfig,
    Point2D,
    SpeedSample,
    TrackPlateState,
    TrackState,
    ViolationEvent,
    ViolationFsmState,
    ViolationPlateUpdate,
    ViolationType,
)

FsmKey = tuple[int, ViolationType, str]


@dataclass(slots=True)
class _RuleEntry:
    state: ViolationFsmState = "IDLE"
    hit_frames: int = 0
    first_hit_ts_ms: int | None = None
    suspect_miss_streak: int = 0
    resolve_miss_streak: int = 0
    anchor_world_xy: Point2D | None = None
    episode: int = 0
    active_event_id: str | None = None
    plate_attached: bool = False


@dataclass(slots=True)
class _LanePolygonPx:
    cfg: LaneZoneConfig
    poly_px: list[Point2D]
    poly_arr: np.ndarray
    bbox: tuple[float, float, float, float] | None
    unit_dir: Point2D | None


@dataclass(slots=True)
class _NoStopPolygonPx:
    cfg: NoStopZoneConfig
    poly_px: list[Point2D]
    poly_arr: np.ndarray
    bbox: tuple[float, float, float, float] | None


def _serialize_key(key: FsmKey) -> str:
    return f"t{key[0]}:{key[1]}:{key[2]}"


class ViolationFSM:
    """Per-track multi-rule hysteresis state machine emitting low-false-alarm violations."""

    def __init__(
        self,
        projector: HomographyProjector,
        config: CameraCalibrationConfig,
        *,
        frame_width: int,
        frame_height: int,
    ) -> None:
        self._projector = projector
        self._cfg = config
        self._rules = config.violations
        self._w = float(frame_width)
        self._h = float(frame_height)

        self._lanes: list[_LanePolygonPx] = []
        for lane in config.lane_zones:
            unit_dir: Point2D | None = None
            if lane.allowed_direction_world is not None:
                dx, dy = lane.allowed_direction_world
                norm = math.hypot(dx, dy)
                unit_dir = (dx / norm, dy / norm)
            poly_px = [(p[0] * self._w, p[1] * self._h) for p in lane.polygon_norm]
            self._lanes.append(
                _LanePolygonPx(
                    cfg=lane,
                    poly_px=poly_px,
                    poly_arr=as_polygon_array(poly_px),
                    bbox=polygon_bbox(poly_px),
                    unit_dir=unit_dir,
                )
            )

        self._no_stop_zones: list[_NoStopPolygonPx] = []
        for zone in config.no_stop_zones:
            poly_px = [(p[0] * self._w, p[1] * self._h) for p in zone.polygon_norm]
            self._no_stop_zones.append(
                _NoStopPolygonPx(
                    cfg=zone,
                    poly_px=poly_px,
                    poly_arr=as_polygon_array(poly_px),
                    bbox=polygon_bbox(poly_px),
                )
            )

        self._entries: dict[FsmKey, _RuleEntry] = {}
        self._world_trajectories: dict[int, deque[tuple[int, float, float]]] = {}
        self._last_seen_ts_ms: dict[int, int] = {}
        self._confirmed_awaiting_plate: dict[int, list[FsmKey]] = {}
        self._resolved_awaiting_plate: dict[int, list[str]] = {}

    def update(
        self,
        tracks: Sequence[TrackState],
        speeds: Mapping[int, SpeedSample],
        plate_states: Mapping[int, TrackPlateState] | None,
        *,
        frame_idx: int,
        ts_ms: int,
    ) -> tuple[list[ViolationEvent], list[ViolationPlateUpdate], dict[str, ViolationFsmState]]:
        """Evaluate all violation rules for active tracks and emit confirmed events/updates."""
        new_events: list[ViolationEvent] = []
        plate_updates: list[ViolationPlateUpdate] = []
        frame_states: dict[str, ViolationFsmState] = {}

        # 1. Emit late plate updates for confirmed or resolved violations once LPR confirms.
        if plate_states:
            for tid, plate_state in plate_states.items():
                if plate_state.status != "CONFIRMED" or not plate_state.plate_text:
                    continue
                tid_int = int(tid)
                keys = self._confirmed_awaiting_plate.pop(tid_int, None)
                if keys:
                    for key in keys:
                        entry = self._entries.get(key)
                        if entry is None or entry.active_event_id is None or entry.plate_attached:
                            continue
                        entry.plate_attached = True
                        plate_updates.append(
                            ViolationPlateUpdate(
                                event_id=entry.active_event_id,
                                camera_id=self._cfg.camera_id,
                                track_id=tid_int,
                                plate_text=plate_state.plate_text,
                                frame_idx=frame_idx,
                                ts_ms=ts_ms,
                            )
                        )
                resolved_ids = self._resolved_awaiting_plate.pop(tid_int, None)
                if resolved_ids:
                    for event_id in resolved_ids:
                        plate_updates.append(
                            ViolationPlateUpdate(
                                event_id=event_id,
                                camera_id=self._cfg.camera_id,
                                track_id=tid_int,
                                plate_text=plate_state.plate_text,
                                frame_idx=frame_idx,
                                ts_ms=ts_ms,
                            )
                        )

        seen_keys_this_frame: set[FsmKey] = set()

        for tr in tracks:
            tid = int(tr.track_id)
            self._last_seen_ts_ms[tid] = max(
                self._last_seen_ts_ms.get(tid, int(tr.ts_ms)), int(tr.ts_ms)
            )
            if tr.time_since_update > 0:
                continue

            foot_px = HomographyProjector.footpoint_from_xyxy(tr.xyxy)
            speed_sample = speeds.get(tid)
            if speed_sample is not None:
                world_xy: Point2D | None = (
                    None
                    if speed_sample.rejected_reason in {"far_field_jacobian", "behind_horizon"}
                    else speed_sample.world_xy_m
                )
            else:
                eval_xy, _, _, rej_reason = self._projector.evaluate_point(foot_px[0], foot_px[1])
                world_xy = (
                    None if rej_reason in {"far_field_jacobian", "behind_horizon"} else eval_xy
                )
            if world_xy is not None:
                self._append_world_trajectory(tid, ts_ms, world_xy)

            plate_text = (
                plate_states[tid].plate_text
                if plate_states and tid in plate_states and plate_states[tid].status == "CONFIRMED"
                else None
            )
            speed_kmh = speed_sample.speed_kmh if speed_sample is not None else None

            fx, fy = foot_px
            containing_lanes = [
                lane
                for lane in self._lanes
                if point_in_polygon_pts(fx, fy, lane.poly_px, lane.bbox)
            ]

            # Evaluate lane rules (WRONG_WAY and WRONG_LANE) only for vehicle classes.
            if tr.class_id in self._rules.lane_applicable_classes:
                for lane in containing_lanes:
                    # Rule 1: WRONG_WAY
                    if lane.unit_dir is not None:
                        ww_key: FsmKey = (tid, "WRONG_WAY", lane.cfg.zone_id)
                        seen_keys_this_frame.add(ww_key)
                        matched, evidence = self._check_wrong_way(tid, ts_ms, lane.unit_dir)
                        self._step_entry(
                            key=ww_key,
                            matched=matched,
                            evidence=evidence,
                            track=tr,
                            world_xy=world_xy,
                            speed_kmh=speed_kmh,
                            plate_text=plate_text,
                            min_frames=self._rules.wrong_way_min_frames,
                            min_duration_sec=0.0,
                            frame_idx=frame_idx,
                            ts_ms=ts_ms,
                            out_events=new_events,
                            out_states=frame_states,
                        )

                    # Rule 2: WRONG_LANE
                    wl_key: FsmKey = (tid, "WRONG_LANE", lane.cfg.zone_id)
                    seen_keys_this_frame.add(wl_key)
                    wl_matched = tr.class_id not in lane.cfg.allowed_classes
                    wl_ev = (
                        {
                            "zone_id": lane.cfg.zone_id,
                            "allowed_classes": list(lane.cfg.allowed_classes),
                        }
                        if wl_matched
                        else None
                    )
                    self._step_entry(
                        key=wl_key,
                        matched=wl_matched,
                        evidence=wl_ev,
                        track=tr,
                        world_xy=world_xy,
                        speed_kmh=speed_kmh,
                        plate_text=plate_text,
                        min_frames=self._rules.wrong_lane_min_frames,
                        min_duration_sec=self._rules.wrong_lane_min_sec,
                        frame_idx=frame_idx,
                        ts_ms=ts_ms,
                        out_events=new_events,
                        out_states=frame_states,
                    )

            # Rule 3: ILLEGAL_STOP
            for ns_zone in self._no_stop_zones:
                if tr.class_id not in ns_zone.cfg.applicable_classes:
                    continue
                if not point_in_polygon_pts(fx, fy, ns_zone.poly_px, ns_zone.bbox):
                    continue
                ns_key: FsmKey = (tid, "ILLEGAL_STOP", ns_zone.cfg.zone_id)
                seen_keys_this_frame.add(ns_key)
                ns_entry = self._entries.setdefault(ns_key, _RuleEntry())
                matched, ev = self._check_illegal_stop(
                    ns_entry,
                    world_xy=world_xy,
                    speed_kmh=speed_kmh,
                    zone=ns_zone.cfg,
                )
                self._step_entry(
                    key=ns_key,
                    matched=matched,
                    evidence=ev,
                    track=tr,
                    world_xy=world_xy,
                    speed_kmh=speed_kmh,
                    plate_text=plate_text,
                    min_frames=self._rules.illegal_stop_min_frames,
                    min_duration_sec=ns_zone.cfg.dwell_threshold_sec,
                    frame_idx=frame_idx,
                    ts_ms=ts_ms,
                    out_events=new_events,
                    out_states=frame_states,
                )

            # Rule 4: OVERSPEED (single rule per track_id for motorized vehicle classes only)
            if tr.class_id in self._rules.overspeed_applicable_classes:
                os_key: FsmKey = (tid, "OVERSPEED", "overspeed")
                seen_keys_this_frame.add(os_key)
                lane_limits = [
                    float(lane.cfg.speed_limit_kmh)
                    for lane in containing_lanes
                    if lane.cfg.speed_limit_kmh is not None
                ]
                eff_limit = (
                    min(lane_limits) if lane_limits else float(self._cfg.default_speed_limit_kmh)
                )
                os_matched = speed_kmh is not None and speed_kmh > eff_limit + float(
                    self._rules.overspeed_tolerance_kmh
                )
                os_ev = (
                    {
                        "speed_limit_kmh": eff_limit,
                        "tolerance_kmh": self._rules.overspeed_tolerance_kmh,
                    }
                    if os_matched
                    else None
                )
                self._step_entry(
                    key=os_key,
                    matched=os_matched,
                    evidence=os_ev,
                    track=tr,
                    world_xy=world_xy,
                    speed_kmh=speed_kmh,
                    plate_text=plate_text,
                    min_frames=self._rules.overspeed_min_frames,
                    min_duration_sec=0.0,
                    frame_idx=frame_idx,
                    ts_ms=ts_ms,
                    out_events=new_events,
                    out_states=frame_states,
                )

        # Any active track entry not evaluated on this observed frame gets a miss step.
        active_observed_ids = {int(tr.track_id) for tr in tracks if tr.time_since_update == 0}
        for key in list(self._entries):
            if key[0] not in active_observed_ids or key in seen_keys_this_frame:
                continue
            self._step_miss_only(key=key, out_states=frame_states)

        return (new_events, plate_updates, frame_states)

    def _append_world_trajectory(self, tid: int, ts_ms: int, world_xy: Point2D) -> None:
        traj = self._world_trajectories.setdefault(tid, deque())
        if traj:
            if ts_ms < traj[-1][0]:
                traj.clear()
            elif ts_ms == traj[-1][0]:
                return
        traj.append((ts_ms, world_xy[0], world_xy[1]))
        cutoff = ts_ms - int(round(self._rules.wrong_way_window_sec * 1000.0))
        while traj and traj[0][0] < cutoff:
            traj.popleft()

    @staticmethod
    def _angle_against_unit(dx: float, dy: float, allowed_unit: Point2D) -> float:
        dist = math.hypot(dx, dy)
        dot = (dx / dist) * allowed_unit[0] + (dy / dist) * allowed_unit[1]
        cos_theta = max(-1.0, min(1.0, float(dot)))
        return math.degrees(math.acos(cos_theta))

    def _check_wrong_way(
        self,
        tid: int,
        ts_ms: int,
        allowed_unit: Point2D,
    ) -> tuple[bool, dict[str, Any]]:
        traj = self._world_trajectories.get(tid)
        if not traj or len(traj) < 3:
            return (False, {})

        min_dist = float(self._rules.wrong_way_min_dist_m)
        min_angle = float(self._rules.wrong_way_min_angle_deg)
        pts = list(traj)
        n = len(pts)

        if n >= 6:
            hx = sorted((pts[0][1], pts[1][1], pts[2][1]))[1]
            hy = sorted((pts[0][2], pts[1][2], pts[2][2]))[1]
            tx = sorted((pts[-3][1], pts[-2][1], pts[-1][1]))[1]
            ty = sorted((pts[-3][2], pts[-2][2], pts[-1][2]))[1]
            dx = tx - hx
            dy = ty - hy
        else:
            dx = pts[-1][1] - pts[0][1]
            dy = pts[-1][2] - pts[0][2]
            dist_raw = math.hypot(dx, dy)
            if dist_raw < min_dist or dist_raw <= 1e-6:
                return (False, {})
            if self._angle_against_unit(dx, dy, allowed_unit) <= min_angle:
                return (False, {})
            step_dxs = [pts[i + 1][1] - pts[i][1] for i in range(n - 1)]
            step_dys = [pts[i + 1][2] - pts[i][2] for i in range(n - 1)]
            if n == 3:
                for sx, sy in zip(step_dxs, step_dys, strict=True):
                    if math.hypot(sx, sy) <= 1e-6:
                        return (False, {})
                    if self._angle_against_unit(sx, sy, allowed_unit) <= min_angle:
                        return (False, {})
            else:
                inner_dx = pts[-2][1] - pts[1][1]
                inner_dy = pts[-2][2] - pts[1][2]
                if math.hypot(inner_dx, inner_dy) <= 1e-6:
                    return (False, {})
                if self._angle_against_unit(inner_dx, inner_dy, allowed_unit) <= min_angle:
                    return (False, {})
                step_dxs.sort()
                step_dys.sort()
                km = len(step_dxs)
                mid = km // 2
                med_sx = (
                    step_dxs[mid] if (km & 1) == 1 else 0.5 * (step_dxs[mid - 1] + step_dxs[mid])
                )
                med_sy = (
                    step_dys[mid] if (km & 1) == 1 else 0.5 * (step_dys[mid - 1] + step_dys[mid])
                )
                if math.hypot(med_sx, med_sy) <= 1e-6:
                    return (False, {})
                if self._angle_against_unit(med_sx, med_sy, allowed_unit) <= min_angle:
                    return (False, {})

        dist = math.hypot(dx, dy)
        if dist < min_dist or dist <= 1e-6:
            return (False, {})
        angle_deg = self._angle_against_unit(dx, dy, allowed_unit)
        matched = angle_deg > min_angle
        return (
            matched,
            {
                "angle_deg": round(angle_deg, 2),
                "displacement_m": round(dist, 3),
                "ts_ms": ts_ms,
            },
        )

    def _check_illegal_stop(
        self,
        entry: _RuleEntry,
        *,
        world_xy: Point2D | None,
        speed_kmh: float | None,
        zone: NoStopZoneConfig,
    ) -> tuple[bool, dict[str, Any]]:
        if world_xy is None:
            return (False, {})
        if speed_kmh is None or not math.isfinite(speed_kmh):
            return (False, {})
        if speed_kmh > float(self._rules.illegal_stop_max_kmh):
            return (False, {})
        if entry.anchor_world_xy is None:
            entry.anchor_world_xy = world_xy
            return (True, {"zone_id": zone.zone_id, "drift_m": 0.0})
        drift = math.hypot(
            world_xy[0] - entry.anchor_world_xy[0],
            world_xy[1] - entry.anchor_world_xy[1],
        )
        if drift > float(self._rules.illegal_stop_max_drift_m):
            entry.anchor_world_xy = world_xy
            return (False, {})
        return (True, {"zone_id": zone.zone_id, "drift_m": round(drift, 3)})

    def _step_miss_only(
        self,
        *,
        key: FsmKey,
        out_states: dict[str, ViolationFsmState],
    ) -> None:
        entry = self._entries[key]
        if entry.state == "IDLE":
            return
        if entry.state == "SUSPECT":
            entry.suspect_miss_streak += 1
            if entry.suspect_miss_streak > int(self._rules.suspect_grace_misses):
                self._reset_to_idle(entry)
            else:
                out_states[_serialize_key(key)] = "SUSPECT"
        elif entry.state == "CONFIRMED":
            entry.resolve_miss_streak += 1
            if entry.resolve_miss_streak >= int(self._rules.resolve_grace_frames):
                out_states[_serialize_key(key)] = "RESOLVED"
                self._resolve_and_rearm(key, entry)
            else:
                out_states[_serialize_key(key)] = "CONFIRMED"

    def _step_entry(
        self,
        *,
        key: FsmKey,
        matched: bool,
        evidence: dict[str, Any] | None,
        track: TrackState,
        world_xy: Point2D | None,
        speed_kmh: float | None,
        plate_text: str | None,
        min_frames: int,
        min_duration_sec: float,
        frame_idx: int,
        ts_ms: int,
        out_events: list[ViolationEvent],
        out_states: dict[str, ViolationFsmState],
    ) -> None:
        entry = self._entries.get(key)

        if not matched:
            if entry is not None:
                self._step_miss_only(key=key, out_states=out_states)
            return

        if entry is None:
            entry = _RuleEntry()
            self._entries[key] = entry
        serialized = _serialize_key(key)

        if entry.state == "IDLE":
            entry.state = "SUSPECT"
            entry.hit_frames = 1
            entry.first_hit_ts_ms = ts_ms
            entry.suspect_miss_streak = 0
            entry.resolve_miss_streak = 0
        elif entry.state == "SUSPECT":
            entry.hit_frames += 1
            entry.suspect_miss_streak = 0
            entry.resolve_miss_streak = 0
        elif entry.state == "CONFIRMED":
            entry.hit_frames += 1
            entry.resolve_miss_streak = 0
            out_states[serialized] = "CONFIRMED"
            return

        elapsed_sec = (
            float(ts_ms - entry.first_hit_ts_ms) / 1000.0
            if entry.first_hit_ts_ms is not None
            else 0.0
        )
        if entry.hit_frames >= min_frames and elapsed_sec >= min_duration_sec:
            entry.state = "CONFIRMED"
            entry.episode += 1
            event_id = f"{self._cfg.camera_id}_{key[1]}_{key[2]}_t{key[0]}_ep{entry.episode}"
            entry.active_event_id = event_id
            entry.plate_attached = plate_text is not None
            if not entry.plate_attached:
                self._confirmed_awaiting_plate.setdefault(key[0], []).append(key)

            class_name_str = CANONICAL_CLASSES[int(track.class_id)]
            class_name: CanonicalClassName = class_name_str  # type: ignore[assignment]
            ev_payload = dict(evidence) if evidence else {}
            ev_payload["hit_frames"] = entry.hit_frames
            ev_payload["duration_sec"] = round(elapsed_sec, 3)

            out_events.append(
                ViolationEvent(
                    event_id=event_id,
                    camera_id=self._cfg.camera_id,
                    track_id=key[0],
                    violation_type=key[1],
                    rule_id=key[2],
                    class_id=track.class_id,
                    class_name=class_name,
                    plate_text=plate_text,
                    speed_kmh=speed_kmh,
                    world_xy_m=world_xy,
                    bbox_xyxy=track.xyxy,
                    frame_idx=frame_idx,
                    ts_ms=ts_ms,
                    evidence=ev_payload,
                )
            )
            out_states[serialized] = "CONFIRMED"
        else:
            out_states[serialized] = "SUSPECT"

    @staticmethod
    def _reset_to_idle(entry: _RuleEntry) -> None:
        entry.state = "IDLE"
        entry.hit_frames = 0
        entry.first_hit_ts_ms = None
        entry.suspect_miss_streak = 0
        entry.resolve_miss_streak = 0
        entry.anchor_world_xy = None

    def _resolve_and_rearm(self, key: FsmKey, entry: _RuleEntry) -> None:
        keys = self._confirmed_awaiting_plate.get(key[0])
        if keys and key in keys:
            keys.remove(key)
            if not keys:
                self._confirmed_awaiting_plate.pop(key[0], None)
        if entry.active_event_id is not None and not entry.plate_attached:
            self._resolved_awaiting_plate.setdefault(key[0], []).append(entry.active_event_id)
        entry.active_event_id = None
        entry.plate_attached = False
        self._reset_to_idle(entry)

    def prune_stale_tracks(self, cutoff_ts_ms: int) -> None:
        """Remove all FSM and trajectory state for tracks absent past cutoff_ts_ms."""
        stale_ids = {
            tid for tid, last_ts in self._last_seen_ts_ms.items() if last_ts < cutoff_ts_ms
        }
        if not stale_ids:
            return
        for tid in stale_ids:
            self._last_seen_ts_ms.pop(tid, None)
            self._world_trajectories.pop(tid, None)
            self._confirmed_awaiting_plate.pop(tid, None)
            self._resolved_awaiting_plate.pop(tid, None)
        for key in [k for k in self._entries if k[0] in stale_ids]:
            self._entries.pop(key, None)

    def active_track_buffer_count(self) -> int:
        """Return number of tracks retained in internal FSM/trajectory state."""
        return len(self._last_seen_ts_ms)
