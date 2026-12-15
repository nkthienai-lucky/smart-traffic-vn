"""Perspective-Aware 4-Stage C-BIoU + NSA Kalman tracker backed by cv_edge_sdk.tracking."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from cv_edge_sdk.observability.errors import AppError as SdkAppError
from cv_edge_sdk.tracking import (
    KalmanConfig as SdkKalmanConfig,
)
from cv_edge_sdk.tracking import (
    RawDetection,
    TrackOutput,
    UnifiedTracker,
    UnifiedTrackerConfig,
)

from traffic_vn.errors import P2_ERROR_REGISTRY, AppError, ErrorCode, wrap_sdk_error
from traffic_vn.schemas import Detection, PerspectiveTrackerConfig, TrackState

# Compatible vehicle super-groups for cross-class recovery (prevents 1-frame ID breaks):
# 0: two-wheeler {motorbike, bicycle}, 1: four-wheeler {car, bus, truck}, 2: {person}
_CLASS_COMPAT_GROUPS: dict[int, int] = {0: 0, 1: 1, 2: 1, 3: 1, 4: 0, 5: 2}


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


_OBJ_NEW = object.__new__
_TRACK_STATE_FIELDS: frozenset[str] = frozenset(
    {
        "track_id",
        "frame_idx",
        "ts_ms",
        "xyxy",
        "conf",
        "class_id",
        "age_frames",
        "time_since_update",
        "hits",
    }
)


def _fast_track_state(
    track_id: int,
    frame_idx: int,
    ts_ms: int,
    xyxy: tuple[float, float, float, float],
    conf: float,
    class_id: int,
    age_frames: int,
    time_since_update: int,
    hits: int | None = None,
) -> TrackState:
    m = _OBJ_NEW(TrackState)
    object.__setattr__(
        m,
        "__dict__",
        {
            "track_id": track_id,
            "frame_idx": frame_idx,
            "ts_ms": ts_ms,
            "xyxy": xyxy,
            "conf": conf,
            "class_id": class_id,
            "age_frames": age_frames,
            "time_since_update": time_since_update,
            "hits": hits,
        },
    )
    object.__setattr__(m, "__pydantic_fields_set__", set(_TRACK_STATE_FIELDS))
    return m


def _to_track_state(out: TrackOutput, frame_idx: int, ts_ms: int) -> TrackState:
    return _fast_track_state(
        int(out.track_id),
        frame_idx,
        ts_ms,
        out.xyxy,
        float(out.conf),
        int(out.class_id),
        int(out.age_frames),
        int(out.time_since_update),
        hits=int(out.hits),
    )


class PerspectiveCBIoUTracker:
    """4-stage per-class C-BIoU + NSA Kalman tracker delegating to cv_edge_sdk.UnifiedTracker."""

    def __init__(self, config: PerspectiveTrackerConfig | None = None) -> None:
        self._cfg = config if config is not None else PerspectiveTrackerConfig()
        self.lost_track_buffer_frames = max(
            1, round(self._cfg.lost_track_buffer_sec * self._cfg.effective_fps)
        )
        cos_thres = math.cos(math.radians(self._cfg.max_direction_angle_deg))
        sdk_cfg = UnifiedTrackerConfig.p2_perspective_preset(
            high_conf=float(self._cfg.high_conf),
            conf_low=float(self._cfg.conf_low),
            activation_thres=float(self._cfg.activation_thres),
            min_consecutive_frames=int(self._cfg.min_consecutive_frames),
            instant_confirm_conf=float(self._cfg.instant_confirm_conf),
            fast_confirm_conf=float(self._cfg.fast_confirm_conf),
            tentative_max_miss=int(self._cfg.tentative_max_miss),
            stage3_max_tsu=int(self._cfg.stage3_max_tsu),
            lost_track_buffer_frames=int(self.lost_track_buffer_frames),
            frame_rate=float(self._cfg.effective_fps),
            beta_1=float(self._cfg.beta_1),
            b_base=float(self._cfg.b_base),
            min_biou_s1=float(self._cfg.min_biou_s1),
            min_biou_s2=float(self._cfg.min_biou_s2),
            min_biou_s3=float(self._cfg.min_biou_s3),
            kalman=SdkKalmanConfig(
                use_nsa_kalman=bool(self._cfg.use_nsa_kalman),
                nsa_alpha_min=float(self._cfg.nsa_alpha_min),
                nsa_alpha_max=float(self._cfg.nsa_alpha_max),
                coasting_velocity_damping=float(self._cfg.coasting_velocity_damping),
                nsa_mode="inv_conf_var",
                damp_pos_velocity=False,
                min_box_size=1.0,
                init_pos_uses_qp=True,
            ),
            perspective_enabled=bool(self._cfg.perspective_enabled),
            y_horizon=float(self._cfg.y_horizon),
            y_near=float(self._cfg.y_near),
            ocm_weight=float(self._cfg.ocm_weight),
            lost_vel_damping=float(self._cfg.lost_vel_damping),
            enable_oru=bool(self._cfg.enable_oru),
            direction_gate_enabled=bool(self._cfg.direction_gate_enabled),
            min_direction_speed_px=float(self._cfg.min_direction_speed_px),
            cos_thres=float(cos_thres),
            cross_class_matching=bool(self._cfg.cross_class_matching),
            cross_class_min_biou=float(self._cfg.cross_class_min_biou),
            class_compat_groups=dict(_CLASS_COMPAT_GROUPS),
            size_ratio_max=self._cfg.size_ratio_max,
            spawn_overlap_iou_max=float(self._cfg.spawn_overlap_iou_max),
            dup_track_iou_thres=float(self._cfg.dup_track_iou_thres),
            dup_track_nested_iou=float(self._cfg.dup_track_nested_iou),
            dup_track_nested_iomin=float(self._cfg.dup_track_nested_iomin),
            compute_occlusion=False,
            oru_require_lost=True,
        )
        self._sdk = UnifiedTracker(
            sdk_cfg,
            backend="auto" if self._cfg.use_rust_core else "python",
            registry=P2_ERROR_REGISTRY,
        )
        self._rust_core: Any = self._sdk._impl if self._sdk.backend_name == "rust" else None

    @property
    def config(self) -> PerspectiveTrackerConfig:
        return self._cfg

    @property
    def sdk_config_dict(self) -> dict[str, Any]:
        """Return plain dict representation of the underlying UnifiedTrackerConfig."""
        return dict(self._sdk.config.model_dump())

    def reset(self) -> None:
        self._sdk.reset()

    def predict_only(
        self,
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
        *,
        is_stride_skip: bool = False,
    ) -> list[TrackState]:
        """Advance Kalman predictions without detector updates (supports stride skip)."""
        fi = int(frame_idx)
        ts = int(ts_ms)
        if self._rust_core is not None:
            try:
                rows = self._rust_core.predict_only(fi, ts, frame_wh, bool(is_stride_skip), None)
            except ValueError as exc:
                raise AppError(ErrorCode.CV_TRACK_001, str(exc)) from exc
            return [
                _fast_track_state(
                    r[0],
                    fi,
                    ts,
                    r[1],
                    r[2],
                    r[3],
                    r[4],
                    r[5],
                    hits=(int(r[6]) if len(r) > 6 else None),
                )
                for r in rows
            ]
        try:
            outs = self._sdk.predict_only(
                fi,
                ts,
                frame_wh=frame_wh,
                is_stride_skip=bool(is_stride_skip),
            )
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc
        return [_to_track_state(o, fi, ts) for o in outs]

    def predict_only_raw(
        self,
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
        *,
        is_stride_skip: bool = False,
    ) -> list[tuple[Any, ...]] | None:
        """Zero-allocation Rust predict_only returning raw tuples (or None for Python backend)."""
        if self._rust_core is None:
            return None
        try:
            rows: list[tuple[Any, ...]] = self._rust_core.predict_only(
                int(frame_idx), int(ts_ms), frame_wh, bool(is_stride_skip), None
            )
        except ValueError as exc:
            raise AppError(ErrorCode.CV_TRACK_001, str(exc)) from exc
        return rows

    @staticmethod
    def rows_to_track_states(
        rows: Sequence[tuple[Any, ...]], frame_idx: int, ts_ms: int
    ) -> list[TrackState]:
        """Materialize `TrackState` objects from `predict_only_raw` tuples when needed."""
        fi = int(frame_idx)
        ts = int(ts_ms)
        return [
            _fast_track_state(
                r[0],
                fi,
                ts,
                r[1],
                r[2],
                r[3],
                r[4],
                r[5],
                hits=(int(r[6]) if len(r) > 6 else None),
            )
            for r in rows
        ]

    def update(
        self,
        detections: Sequence[Detection],
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
    ) -> list[TrackState]:
        """Run 4-stage + compatible cross-class Perspective C-BIoU + NSA association."""
        fi = int(frame_idx)
        ts = int(ts_ms)
        if self._rust_core is not None:
            raw_tuples = [(d.xyxy, float(d.conf), int(d.class_id)) for d in detections]
            try:
                rows = self._rust_core.update(raw_tuples, fi, ts, frame_wh, None)
            except ValueError as exc:
                raise AppError(ErrorCode.CV_TRACK_001, str(exc)) from exc
            return [
                _fast_track_state(
                    r[0],
                    fi,
                    ts,
                    r[1],
                    r[2],
                    r[3],
                    r[4],
                    r[5],
                    hits=(int(r[6]) if len(r) > 6 else None),
                )
                for r in rows
            ]
        raw_dets = [
            RawDetection(xyxy=d.xyxy, conf=float(d.conf), class_id=int(d.class_id))
            for d in detections
        ]
        try:
            outs = self._sdk.update(
                raw_dets,
                frame_idx=fi,
                ts_ms=ts,
                frame_wh=frame_wh,
            )
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc
        return [_to_track_state(o, fi, ts) for o in outs]
