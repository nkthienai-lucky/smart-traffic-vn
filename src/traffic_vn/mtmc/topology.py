"""Spatio-Temporal Camera Topology, Jacobian-Guarded Homography & Zone Transitions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from traffic_vn.data_centric.taxonomy import normalize_canonical_class_name
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import MtmcConfig

_MIN_DEPTH_EPS = 1e-6


@dataclass(frozen=True, slots=True)
class TransitionEdge:
    """Directed camera-to-camera transit window and Gaussian timing prior."""

    from_cam: str
    to_cam: str
    t_min_ms: int
    t_max_ms: int
    mu_ms: float
    sigma_ms: float
    distance_m: float = 0.0


@dataclass(frozen=True, slots=True)
class ZoneTransitionEdge:
    """Exit-zone -> entry-zone transit prior coupling road distance and live speed bounds."""

    from_cam: str
    exit_zone_id: str
    to_cam: str
    entry_zone_id: str
    road_distance_m: float
    v_min_kmh: float = 8.0
    v_max_kmh: float = 70.0
    red_light_sec: float = 35.0
    skew_sec: float = 1.5
    turn_prior_penalty: float = 0.0

    def effective_window_ms(
        self, live_speed_kmh: float | None = None
    ) -> tuple[int, int, float, float]:
        t_min_sec = max(
            0.0, (self.road_distance_m / max(1.0, self.v_max_kmh / 3.6)) - self.skew_sec
        )
        low_kmh = (
            max(self.v_min_kmh, 0.4 * float(live_speed_kmh))
            if live_speed_kmh is not None and live_speed_kmh > 1.0
            else self.v_min_kmh
        )
        t_max_sec = (self.road_distance_m / max(0.5, low_kmh / 3.6)) + self.red_light_sec
        mu_ms = 0.5 * (t_min_sec + max(t_min_sec + 1.0, t_max_sec)) * 1000.0
        sigma_ms = max(2500.0, 0.35 * (t_max_sec - t_min_sec) * 1000.0)
        return (int(round(t_min_sec * 1000.0)), int(round(t_max_sec * 1000.0)), mu_ms, sigma_ms)


@dataclass(frozen=True, slots=True)
class StCheckResult:
    """Structured result of spatio-temporal compatibility verification."""

    allowed: bool
    penalty: float
    reason: str
    dt_ms: int | None = None
    overlap_dist_m: float | None = None


class CameraProjector:
    """3x3 projective homography with H~-H canonicalization and Jacobian far-field guard."""

    def __init__(
        self,
        homography_3x3: list[list[float]] | np.ndarray,
        *,
        image_wh: tuple[int, int] = (1920, 1080),
        reference_wh: tuple[int, int] | None = None,
        max_meters_per_pixel: float = 0.35,
    ) -> None:
        h = np.asarray(homography_3x3, dtype=np.float64)
        if h.shape != (3, 3) or not np.all(np.isfinite(h)):
            raise AppError(ErrorCode.CV_MTMC_001, "Camera homography_3x3 must be finite 3x3")

        # Canonicalize H ~ -H over foreground grid in lower half of frame.
        w_img, h_img = float(image_wh[0]), float(image_wh[1])
        ref_w, ref_h = (
            (float(reference_wh[0]), float(reference_wh[1]))
            if reference_wh is not None
            else (w_img, h_img)
        )
        if w_img <= 0.0 or h_img <= 0.0 or ref_w <= 0.0 or ref_h <= 0.0:
            raise AppError(
                ErrorCode.CV_MTMC_001,
                "CameraProjector image_wh and reference_wh must be positive",
            )
        xs = np.linspace(0.2 * w_img, 0.8 * w_img, 4)
        ys = np.linspace(0.45 * h_img, 0.92 * h_img, 4)
        gx, gy = np.meshgrid(xs, ys)
        w_primes = h[2, 0] * gx + h[2, 1] * gy + h[2, 2]
        if float(np.median(w_primes)) < 0.0:
            h = -h

        self._h = h
        self._max_mpp = float(max_meters_per_pixel)
        self._scale_to_ref_x = w_img / ref_w
        self._scale_to_ref_y = h_img / ref_h

    def local_meters_per_pixel(self, u: float, v: float) -> float | None:
        w_p = self._h[2, 0] * u + self._h[2, 1] * v + self._h[2, 2]
        if not math.isfinite(w_p) or w_p <= _MIN_DEPTH_EPS:
            return None
        inv_w = 1.0 / w_p
        xm = (self._h[0, 0] * u + self._h[0, 1] * v + self._h[0, 2]) * inv_w
        ym = (self._h[1, 0] * u + self._h[1, 1] * v + self._h[1, 2]) * inv_w
        a = (self._h[0, 0] - xm * self._h[2, 0]) * inv_w
        b = (self._h[0, 1] - xm * self._h[2, 1]) * inv_w
        c = (self._h[1, 0] - ym * self._h[2, 0]) * inv_w
        d = (self._h[1, 1] - ym * self._h[2, 1]) * inv_w
        p = a * a + c * c
        q = b * b + d * d
        r = a * b + c * d
        disc = math.hypot(p - q, 2.0 * r)
        smax = math.sqrt(max(0.0, 0.5 * (p + q + disc)))
        return smax if math.isfinite(smax) else None

    def project_point(self, u: float, v: float) -> tuple[float, float] | None:
        w_p = float(self._h[2, 0] * u + self._h[2, 1] * v + self._h[2, 2])
        if not math.isfinite(w_p) or w_p <= _MIN_DEPTH_EPS:
            return None
        mpp = self.local_meters_per_pixel(u, v)
        if mpp is None:
            return None
        mpp_ref = mpp * min(self._scale_to_ref_x, self._scale_to_ref_y)
        if mpp_ref > self._max_mpp:
            return None
        xm = float((self._h[0, 0] * u + self._h[0, 1] * v + self._h[0, 2]) / w_p)
        ym = float((self._h[1, 0] * u + self._h[1, 1] * v + self._h[1, 2]) / w_p)
        if not (math.isfinite(xm) and math.isfinite(ym)):
            return None
        return (xm, ym)


class SpatioTemporalGraph:
    """Class-adaptive camera topology supporting FOV overlap & ZoneTransitionEdge priors."""

    def __init__(
        self,
        *,
        cameras: set[str],
        overlap_pairs: set[tuple[str, str]],
        transitions: dict[tuple[str, str], TransitionEdge],
        zone_transitions: dict[tuple[str, str, str, str], ZoneTransitionEdge] | None = None,
        projectors: dict[str, CameraProjector] | None = None,
        cfg: MtmcConfig | None = None,
    ) -> None:
        self.cameras = set(cameras)
        self.overlap_pairs = set(overlap_pairs)
        self.transitions = dict(transitions)
        self.zone_transitions = dict(zone_transitions) if zone_transitions else {}
        self.projectors = dict(projectors) if projectors else {}
        self._cfg = cfg or MtmcConfig()

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        *,
        cfg: MtmcConfig | None = None,
        image_wh: tuple[int, int] = (1920, 1080),
        max_meters_per_pixel: float = 0.50,
    ) -> SpatioTemporalGraph:
        """Load and validate camera topology YAML (fail-closed with CV_MTMC_001)."""
        p = Path(yaml_path)
        if not p.is_file():
            raise AppError(ErrorCode.CV_MTMC_001, f"Topology YAML not found: {p}")
        try:
            raw: Any = yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise AppError(
                ErrorCode.CV_MTMC_001, f"Failed to parse topology YAML {p}: {exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise AppError(ErrorCode.CV_MTMC_001, f"Invalid topology root in {p}")

        cams_raw = raw.get("cameras", {})
        if not isinstance(cams_raw, dict) or not cams_raw:
            raise AppError(ErrorCode.CV_MTMC_001, f"Missing 'cameras' map in {p}")

        cameras = {str(k) for k in cams_raw}
        projectors: dict[str, CameraProjector] = {}
        for cam_id, cdata in cams_raw.items():
            if isinstance(cdata, dict) and "homography_3x3" in cdata:
                ref_w = cdata.get("reference_width")
                ref_h = cdata.get("reference_height")
                ref_wh = (
                    (int(ref_w), int(ref_h)) if ref_w is not None and ref_h is not None else None
                )
                cam_wh_raw = cdata.get("image_wh")
                cam_wh = (
                    (int(cam_wh_raw[0]), int(cam_wh_raw[1]))
                    if isinstance(cam_wh_raw, (list, tuple)) and len(cam_wh_raw) == 2
                    else image_wh
                )
                projectors[str(cam_id)] = CameraProjector(
                    cdata["homography_3x3"],
                    image_wh=cam_wh,
                    reference_wh=ref_wh,
                    max_meters_per_pixel=max_meters_per_pixel,
                )

        overlap_pairs: set[tuple[str, str]] = set()
        for pair in raw.get("overlap_pairs", []) or []:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                ca, cb = str(pair[0]), str(pair[1])
                overlap_pairs.add((ca, cb))
                overlap_pairs.add((cb, ca))

        transitions: dict[tuple[str, str], TransitionEdge] = {}
        raw_edges = raw.get("transition_edges") or raw.get("transitions") or []
        for ed in raw_edges:
            if not isinstance(ed, dict):
                continue
            fc = str(ed["from_cam"])
            tc = str(ed["to_cam"])
            transitions[(fc, tc)] = TransitionEdge(
                from_cam=fc,
                to_cam=tc,
                t_min_ms=int(ed.get("t_min_ms", 0)),
                t_max_ms=int(ed.get("t_max_ms", 120_000)),
                mu_ms=float(ed.get("mu_ms", 5_000.0)),
                sigma_ms=max(1.0, float(ed.get("sigma_ms", 10_000.0))),
                distance_m=float(ed.get("distance_m", 0.0)),
            )

        zone_transitions: dict[tuple[str, str, str, str], ZoneTransitionEdge] = {}
        for zed in raw.get("zone_transitions", []) or []:
            if not isinstance(zed, dict):
                continue
            ze = ZoneTransitionEdge(
                from_cam=str(zed["from_cam"]),
                exit_zone_id=str(zed["exit_zone_id"]),
                to_cam=str(zed["to_cam"]),
                entry_zone_id=str(zed["entry_zone_id"]),
                road_distance_m=float(zed["road_distance_m"]),
                v_min_kmh=float(zed.get("v_min_kmh", 8.0)),
                v_max_kmh=float(zed.get("v_max_kmh", 70.0)),
                red_light_sec=float(zed.get("red_light_sec", 35.0)),
                skew_sec=float(zed.get("skew_sec", 1.5)),
                turn_prior_penalty=float(zed.get("turn_prior_penalty", 0.0)),
            )
            zone_transitions[(ze.from_cam, ze.exit_zone_id, ze.to_cam, ze.entry_zone_id)] = ze

        return cls(
            cameras=cameras,
            overlap_pairs=overlap_pairs,
            transitions=transitions,
            zone_transitions=zone_transitions,
            projectors=projectors,
            cfg=cfg,
        )

    def query_window_ms(self, from_cam: str, to_cam: str) -> tuple[int, int]:
        """Return permissive `[t_min_ms, t_max_ms]` lag for gallery temporal filtering."""
        if (from_cam, to_cam) in self.overlap_pairs:
            t_max = int(self._cfg.window_sec * 1000.0)
            edge = self.transitions.get((from_cam, to_cam))
            if edge is not None:
                t_max = max(t_max, edge.t_max_ms)
            return (0, t_max)
        edge = self.transitions.get((from_cam, to_cam))
        rev = self.transitions.get((to_cam, from_cam))
        lo = min(
            edge.t_min_ms if edge is not None else 0,
            rev.t_min_ms if rev is not None else 0,
        )
        hi = max(
            edge.t_max_ms if edge is not None else int(self._cfg.window_sec * 1000.0),
            rev.t_max_ms if rev is not None else int(self._cfg.window_sec * 1000.0),
        )
        return (lo, hi)

    def check_pair(
        self,
        *,
        cam_a: str,
        t_start_a: int,
        t_end_a: int,
        class_a: str,
        world_xy_a: tuple[float, float] | None = None,
        exit_zone_a: str | None = None,
        entry_zone_a: str | None = None,
        cam_b: str,
        t_start_b: int,
        t_end_b: int,
        class_b: str,
        world_xy_b: tuple[float, float] | None = None,
        exit_zone_b: str | None = None,
        entry_zone_b: str | None = None,
        is_occluded: bool = False,
        live_speed_kmh: float | None = None,
    ) -> StCheckResult:
        """Evaluate ST feasibility and normalized penalty `[0.0, 1.0]` between two tracklets."""
        if cam_a == cam_b:
            # Same-camera temporal overlap is impossible for distinct tracklets of same object.
            if min(t_end_a, t_end_b) >= max(t_start_a, t_start_b):
                return StCheckResult(False, 1.0, "same_camera_overlap")
            return StCheckResult(True, 0.25, "same_camera_sequential")

        norm_cls_a = normalize_canonical_class_name(class_a)
        norm_cls_b = normalize_canonical_class_name(class_b)

        # 1. Temporal overlap path for overlapping FOV pairs
        has_time_overlap = min(t_end_a, t_end_b) >= max(t_start_a, t_start_b)
        if has_time_overlap and (cam_a, cam_b) in self.overlap_pairs:
            if world_xy_a is not None and world_xy_b is not None:
                dist_m = math.hypot(world_xy_a[0] - world_xy_b[0], world_xy_a[1] - world_xy_b[1])
                nom_a = float(self._cfg.d_max_nominal_m.get(norm_cls_a, 4.5))  # type: ignore[call-overload]
                nom_b = float(self._cfg.d_max_nominal_m.get(norm_cls_b, 4.5))  # type: ignore[call-overload]
                occ_a = float(self._cfg.d_max_occluded_m.get(norm_cls_a, 6.5))  # type: ignore[call-overload]
                occ_b = float(self._cfg.d_max_occluded_m.get(norm_cls_b, 6.5))  # type: ignore[call-overload]
                limit = max(occ_a, occ_b) if is_occluded else max(nom_a, nom_b)
                if dist_m > limit:
                    return StCheckResult(
                        False, 1.0, "overlap_world_dist_exceeded", overlap_dist_m=dist_m
                    )
                pen = min(0.85, 0.5 * (dist_m / max(0.5, limit)))
                return StCheckResult(True, round(pen, 4), "overlap_world_ok", overlap_dist_m=dist_m)
            return StCheckResult(True, 0.30, "overlap_missing_world_xy")

        # 2. Directed chronological transit (earlier -> later)
        if t_end_a <= t_start_b:
            fc, tc, ez, nz, dt = cam_a, cam_b, exit_zone_a, entry_zone_b, t_start_b - t_end_a
        elif t_end_b <= t_start_a:
            fc, tc, ez, nz, dt = cam_b, cam_a, exit_zone_b, entry_zone_a, t_start_a - t_end_b
        else:
            # Time overlap without declared overlap_pairs: allow unless disconnected.
            e_ab = self.transitions.get((cam_a, cam_b))
            e_ba = self.transitions.get((cam_b, cam_a))
            edges = [e for e in (e_ab, e_ba) if e is not None]
            if not edges and (cam_a, cam_b) not in self.overlap_pairs:
                return StCheckResult(False, 1.0, "non_overlapping_disconnected")
            if edges and min(e.t_min_ms for e in edges) > 2000:
                return StCheckResult(False, 1.0, "impossible_simultaneous_transit", dt_ms=0)
            return StCheckResult(True, 0.35, "quasi_overlap_transit", dt_ms=0)

        if ez is not None and nz is not None and (fc, ez, tc, nz) in self.zone_transitions:
            ze = self.zone_transitions[(fc, ez, tc, nz)]
            t_min, t_max, mu_ms, sigma_ms = ze.effective_window_ms(live_speed_kmh)
            if dt < t_min or dt > t_max:
                return StCheckResult(False, 1.0, "zone_transit_window_miss", dt_ms=dt)
            z = (float(dt) - mu_ms) / sigma_ms
            pen = min(1.0, (1.0 - math.exp(-0.5 * z * z)) + ze.turn_prior_penalty)
            return StCheckResult(True, round(pen, 4), "zone_transit_ok", dt_ms=dt)

        edge = self.transitions.get((fc, tc))
        if edge is None:
            if (fc, tc) in self.overlap_pairs:
                return StCheckResult(True, 0.25, "overlap_seq_no_edge", dt_ms=dt)
            return StCheckResult(False, 1.0, "no_transition_edge", dt_ms=dt)

        if dt < edge.t_min_ms or dt > edge.t_max_ms:
            return StCheckResult(False, 1.0, "transition_window_miss", dt_ms=dt)
        z = (float(dt) - edge.mu_ms) / max(1.0, edge.sigma_ms)
        pen = 1.0 - math.exp(-0.5 * z * z)
        return StCheckResult(True, round(min(1.0, max(0.0, pen)), 4), "transition_ok", dt_ms=dt)
