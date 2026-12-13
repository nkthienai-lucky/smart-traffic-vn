"""Perspective-Aware 4-Stage C-BIoU + NSA Kalman tracker backed by cv_edge_sdk.tracking."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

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

from traffic_vn.errors import P2_ERROR_REGISTRY, wrap_sdk_error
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


def _to_track_state(out: TrackOutput, frame_idx: int, ts_ms: int) -> TrackState:
    return TrackState.model_construct(
        track_id=out.track_id,
        frame_idx=frame_idx,
        ts_ms=ts_ms,
        xyxy=out.xyxy,
        conf=out.conf,
        class_id=out.class_id,
        age_frames=out.age_frames,
        time_since_update=out.time_since_update,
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
        )
        self._sdk = UnifiedTracker(
            sdk_cfg,
            backend="auto" if self._cfg.use_rust_core else "python",
            registry=P2_ERROR_REGISTRY,
        )
        self._rust_core: object | None = (
            self._sdk._impl if self._sdk.backend_name == "rust" else None
        )

    @property
    def config(self) -> PerspectiveTrackerConfig:
        return self._cfg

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
        try:
            outs = self._sdk.predict_only(
                int(frame_idx),
                int(ts_ms),
                frame_wh=frame_wh,
                is_stride_skip=bool(is_stride_skip),
            )
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc
        return [_to_track_state(o, frame_idx, ts_ms) for o in outs]

    def update(
        self,
        detections: Sequence[Detection],
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int] | None = None,
    ) -> list[TrackState]:
        """Run 4-stage + compatible cross-class Perspective C-BIoU + NSA association."""
        raw_dets = [
            RawDetection(xyxy=d.xyxy, conf=float(d.conf), class_id=int(d.class_id))
            for d in detections
        ]
        try:
            outs = self._sdk.update(
                raw_dets,
                frame_idx=int(frame_idx),
                ts_ms=int(ts_ms),
                frame_wh=frame_wh,
            )
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc
        return [_to_track_state(o, frame_idx, ts_ms) for o in outs]
