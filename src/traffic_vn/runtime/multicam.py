"""Live Multi-Camera Batched MTMC Orchestrator & Mosaic Grid FrameHub (zero torch imports)."""

from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import resource
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import yaml
from cv_edge_sdk.ingest import BatchCpuMotionGate, GpuMotionGate
from cv_edge_sdk.ingest.motion_gate import MotionGateConfig as SdkMotionGateConfig
from cv_edge_sdk.tracking.tracker import RustMultiCamEngine

from traffic_vn.analytics.homography import load_camera_config
from traffic_vn.analytics.pipeline import TrafficAnalyticsEngine
from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES
from traffic_vn.detectors.base import pack_detection_batches
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger, scrub_secrets
from traffic_vn.lpr.async_worker import AsyncLprWorker
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector
from traffic_vn.lpr.ocr_onnx_adapter import OnnxPlateOcr
from traffic_vn.lpr.pipeline import LprCascade
from traffic_vn.mtmc.associator import OnlineMtmcAssociator, TrackletObservation
from traffic_vn.mtmc.topology import SpatioTemporalGraph, TransitionEdge
from traffic_vn.reid.attributes import extract_lab_color_descriptor
from traffic_vn.reid.embedder import NanoReIDEmbedder
from traffic_vn.reid.pooling import DualPrototypePooler
from traffic_vn.reid.quality_gate import LazyQualityGate
from traffic_vn.runtime.backends import TensorRunner, create_tensor_runner
from traffic_vn.runtime.pipeline import (
    LiveFrameHub,
    _sample_vram_mb,
    encode_hud_jpeg,
)
from traffic_vn.runtime.storage import SQLiteEventStore
from traffic_vn.schemas import (
    AnalyticsFrameResult,
    CameraCalibrationConfig,
    CanonicalClassId,
    CanonicalClassName,
    Detection,
    FlowCountEvent,
    GlobalTrackLink,
    MultiCamProfileConfig,
    PerspectiveTrackerConfig,
    SpeedSample,
    TelemetrySnapshot,
    TrackPlateState,
    TrackState,
    ViolationEvent,
    ViolationType,
)
from traffic_vn.tracking.perspective_tracker import PerspectiveCBIoUTracker, _fast_track_state

_VEHICLE_REID_CLASSES: frozenset[int] = frozenset({0, 1, 2, 3})


def _is_cuda_frame(frame: Any) -> bool:
    return bool(getattr(frame, "is_cuda", False))


def _cuda_crop_to_bgr(frame: Any, ix1: int, iy1: int, ix2: int, iy2: int) -> np.ndarray:
    """Slice a tiny RGB CUDA tensor bbox crop and transfer only the crop to CPU uint8 BGR."""
    shape = tuple(int(d) for d in frame.shape)
    if len(shape) == 3 and shape[0] in (1, 3, 4) and shape[2] not in (1, 3, 4):
        crop_t = frame[:, iy1:iy2, ix1:ix2].permute(1, 2, 0).flip(-1)
    else:
        crop_t = frame[iy1:iy2, ix1:ix2, :].flip(-1)
    return np.ascontiguousarray(crop_t.detach().cpu().numpy(), dtype=np.uint8)


def _cuda_frame_to_bgr(frame: Any) -> np.ndarray:
    """Convert a full CUDA RGB tensor to CPU uint8 BGR only if a CPU caller explicitly needs it."""
    shape = tuple(int(d) for d in frame.shape)
    t_hwc = (
        frame.permute(1, 2, 0).flip(-1)
        if (len(shape) == 3 and shape[0] in (1, 3, 4) and shape[2] not in (1, 3, 4))
        else frame.flip(-1)
    )
    return np.ascontiguousarray(t_hwc.detach().cpu().numpy(), dtype=np.uint8)


def _zero_copy_ring_slots(prefetch_queue_depth: int) -> int:
    """NVDEC ring slots needed so a batch is not overwritten while the consumer processes it.

    With a blocking prefetch queue these batches are alive at once: the one inside
    ``process_batch``, ``prefetch_queue_depth`` queued ones, and one the reader has already
    decoded and is holding in a blocked ``put``. The SDK assigns slots round-robin.
    """
    return int(prefetch_queue_depth) + 2


def _own_cuda_frames(frames: Mapping[str, Any], ready_event: Any | None) -> dict[str, Any]:
    """Copy CUDA frames out of the NVDEC ring, for holders with no bound on how long they read.

    Returns only after the copies have executed, so the source slots may be recycled at once.
    Host frames and ``None`` entries are passed through unchanged. Both fences go through
    objects the caller already holds, because this module must not import torch.
    """
    owned = dict(frames)
    cuda_cids = [cid for cid, fr in owned.items() if _is_cuda_frame(fr)]
    if not cuda_cids:
        return owned
    if ready_event is not None:
        ready_event.synchronize()
    for cid in cuda_cids:
        owned[cid] = owned[cid].clone()
    # A device-to-host read is synchronous on the current stream, so it follows every clone above.
    owned[cuda_cids[-1]].reshape(-1)[:1].cpu()
    return owned


@dataclass(slots=True)
class _HudCamJob:
    """Snapshot of one camera's HUD payload for asynchronous JPEG encoding."""

    cid: str
    frame_bgr: np.ndarray
    tracks: list[TrackState]
    plate_states: dict[int, TrackPlateState]
    analytics: AnalyticsFrameResult
    did_detect: bool
    global_ids: dict[int, str]
    snap: TelemetrySnapshot
    need_cam_jpg: bool


@dataclass(slots=True)
class _HudBatchJob:
    """Latest batch HUD snapshot queued into a 1-slot drop-oldest mailbox."""

    items: list[_HudCamJob]
    merged_flows: dict[str, Any]
    fps_per_cam: float
    need_grid: bool


@dataclass(slots=True)
class _ReidBatchJob:
    """Latest Re-ID + MTMC batch snapshot queued into a 1-slot drop-oldest mailbox."""

    frames_by_cam: dict[str, tuple[Any, int, int]]
    per_cam_tracks: dict[str, list[TrackState]]
    per_cam_plates: dict[str, dict[int, TrackPlateState]]
    per_cam_analytics: dict[str, AnalyticsFrameResult]
    did_detect_by_cam: dict[str, bool]
    batch_num: int
    ready_event: Any | None = None


class _LockedTensorRunner:
    """Thread-safe TensorRunner wrapper sharing one TRT/OpenVINO runner across workers."""

    def __init__(self, runner: TensorRunner) -> None:
        self._runner = runner
        self._lock = threading.Lock()

    @property
    def backend_name(self) -> str:
        return self._runner.backend_name

    @property
    def input_name(self) -> str:
        return self._runner.input_name

    @property
    def output_name(self) -> str:
        return self._runner.output_name

    @property
    def input_shape(self) -> tuple[int | None, ...]:
        return self._runner.input_shape

    @property
    def output_shape(self) -> tuple[int | None, ...]:
        return self._runner.output_shape

    @property
    def param_count(self) -> int | None:
        return self._runner.param_count

    def infer(self, batch: np.ndarray) -> np.ndarray:
        with self._lock:
            return self._runner.infer(batch)


class MultiCamFrameHub:
    """Per-camera LiveFrameHub registry plus live composite 2x2/grid mosaic hub."""

    def __init__(
        self, camera_ids: Sequence[str] = (), *, grid_wh: tuple[int, int] = (1280, 720)
    ) -> None:
        self._lock = threading.Lock()
        self._grid_wh = (int(grid_wh[0]), int(grid_wh[1]))
        self._hubs: dict[str, LiveFrameHub] = {}
        self._latest_frames: dict[str, np.ndarray] = {}
        self._grid_hub = LiveFrameHub()
        self._viewers = 0
        self._overlay_seq: int = 0
        self._latest_overlay: dict[str, Any] = {}
        self._cam_seq: dict[str, int] = {}
        self._cam_sig: dict[str, tuple[Any, ...]] = {}
        for cid in camera_ids:
            cid_s = str(cid)
            self._hubs[cid_s] = LiveFrameHub()
            self._cam_seq[cid_s] = 0

    def publish_overlay(self, overlay: dict[str, Any]) -> None:
        """Publish compact per-camera track/geometry overlay metadata for Canvas UIs."""
        cams = overlay.get("cameras")
        with self._lock:
            self._overlay_seq += 1
            if isinstance(cams, Mapping):
                for cid, cam_ov in cams.items():
                    if isinstance(cam_ov, Mapping):
                        trks = cam_ov.get("tracks") or ()
                        first_t = tuple(trks[0][:6]) if trks else None
                        last_t = tuple(trks[-1][:6]) if trks else None
                        sig: tuple[Any, ...] = (
                            cam_ov.get("clip_t"),
                            len(trks),
                            first_t,
                            last_t,
                        )
                        if self._cam_sig.get(cid) != sig:
                            self._cam_sig[cid] = sig
                            self._cam_seq[cid] = self._cam_seq.get(cid, 0) + 1
            self._latest_overlay = dict(overlay)

    def snapshot_overlay(self) -> tuple[int, dict[str, Any]]:
        """Return `(overlay_seq, latest_overlay_dict)` atomically."""
        with self._lock:
            return self._overlay_seq, dict(self._latest_overlay)

    def snapshot_overlay_for_cams(
        self,
        cam_filter: set[str] | None = None,
    ) -> tuple[int, dict[str, int], dict[str, Any]]:
        """Return `(overlay_seq, per_cam_seqs, overlay_dict)` filtered to requested cameras."""
        with self._lock:
            ov = self._latest_overlay
            if not ov:
                return self._overlay_seq, {}, {}
            cams = ov.get("cameras")
            if cam_filter is not None and isinstance(cams, dict):
                sel_cams = {k: v for k, v in cams.items() if k in cam_filter}
                sel_seqs = {k: self._cam_seq.get(k, 0) for k in cam_filter if k in cams}
                out_ov = dict(ov)
                out_ov["cameras"] = sel_cams
                return self._overlay_seq, sel_seqs, out_ov
            all_seqs = dict(self._cam_seq)
            return self._overlay_seq, all_seqs, dict(ov)

    def add_viewer(self) -> None:
        """Increment direct viewer count on the multi-camera hub."""
        with self._lock:
            self._viewers += 1

    def remove_viewer(self) -> None:
        """Decrement direct viewer count on the multi-camera hub."""
        with self._lock:
            self._viewers = max(0, self._viewers - 1)

    @property
    def has_direct_viewers(self) -> bool:
        """Return True if viewers are directly registered on MultiCamFrameHub."""
        with self._lock:
            return self._viewers > 0

    @property
    def grid_has_viewers(self) -> bool:
        """Return True if the composite grid stream or MultiCamFrameHub has viewers."""
        with self._lock:
            return self._viewers > 0 or self._grid_hub.has_viewers

    @property
    def has_viewers(self) -> bool:
        """Return True if the grid hub, direct hub, or any per-camera hub has active viewers."""
        with self._lock:
            if self._viewers > 0 or self._grid_hub.has_viewers:
                return True
            return any(h.has_viewers for h in self._hubs.values())

    def register_camera(self, camera_id: str) -> LiveFrameHub:
        with self._lock:
            cid = str(camera_id)
            hub = self._hubs.get(cid)
            if hub is None:
                hub = LiveFrameHub()
                self._hubs[cid] = hub
            self._cam_seq.setdefault(cid, 0)
            return hub

    def camera_ids(self) -> list[str]:
        with self._lock:
            return list(self._hubs.keys())

    def get_hub(self, camera_id: str) -> LiveFrameHub | None:
        with self._lock:
            return self._hubs.get(str(camera_id))

    def get_grid_hub(self) -> LiveFrameHub:
        return self._grid_hub

    @property
    def tile_wh(self) -> tuple[int, int]:
        """Return target `(tile_w, tile_h)` for the current number of registered cameras."""
        with self._lock:
            n = max(1, len(self._hubs))
        cols = 1 if n <= 1 else (2 if n <= 4 else math.ceil(math.sqrt(n)))
        rows = max(1, math.ceil(n / cols))
        gw, gh = self._grid_wh
        return (max(64, gw // cols), max(48, gh // rows))

    def publish(
        self,
        camera_id: str,
        *,
        telemetry: TelemetrySnapshot,
        flow_totals: dict[str, Any],
        jpeg_bytes: bytes | None = None,
        canvas_bgr: np.ndarray | None = None,
        publish_grid: bool = True,
    ) -> None:
        hub = self.register_camera(camera_id)
        hub.publish(telemetry=telemetry, flow_totals=flow_totals, jpeg_bytes=jpeg_bytes)
        if canvas_bgr is None:
            return

        with self._lock:
            self._latest_frames[str(camera_id)] = canvas_bgr
            if not publish_grid:
                return
            ordered_ids = list(self._hubs.keys())
            frames_snap = {
                cid: self._latest_frames[cid] for cid in ordered_ids if cid in self._latest_frames
            }

        if not frames_snap:
            return

        n = len(ordered_ids)
        cols = 1 if n <= 1 else (2 if n <= 4 else math.ceil(math.sqrt(n)))
        rows = max(1, math.ceil(n / cols))
        gw, gh = self._grid_wh
        cw = max(64, gw // cols)
        ch = max(48, gh // rows)
        mosaic = np.full((rows * ch, cols * cw, 3), 12, dtype=np.uint8)
        for idx, cid in enumerate(ordered_ids):
            r, c = divmod(idx, cols)
            y1, x1 = r * ch, c * cw
            fr = frames_snap.get(cid)
            if fr is not None and fr.size > 0:
                tile = (
                    fr
                    if (fr.shape[1] == cw and fr.shape[0] == ch)
                    else cv2.resize(fr, (cw, ch), interpolation=cv2.INTER_LINEAR)
                )
                mosaic[y1 : y1 + ch, x1 : x1 + cw] = tile
            else:
                cv2.putText(
                    mosaic,
                    f"{cid} (waiting)",
                    (x1 + 16, y1 + ch // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (148, 163, 184),
                    1,
                    cv2.LINE_AA,
                )
        ok, enc = cv2.imencode(".jpg", mosaic, [int(cv2.IMWRITE_JPEG_QUALITY), 55])
        if ok:
            self._grid_hub.publish(
                telemetry=telemetry, flow_totals=flow_totals, jpeg_bytes=enc.tobytes()
            )


def load_multicam_profile(yaml_path: str | Path) -> MultiCamProfileConfig:
    """Load and strictly validate a MultiCamProfileConfig YAML file."""
    path = Path(yaml_path)
    if not path.is_file():
        raise AppError(
            ErrorCode.CV_MODEL_001,
            f"Multi-cam profile YAML not found: {path}",
            details={"yaml_path": str(path)},
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AppError(ErrorCode.CV_MODEL_001, f"Expected mapping root in {path}")
    return MultiCamProfileConfig.model_validate(raw)


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _merge_flow_totals(
    per_cam: Mapping[str, dict[str, dict[str, dict[str, int]]]],
) -> dict[str, dict[str, dict[str, int]]]:
    merged: dict[str, dict[str, dict[str, int]]] = {}
    for cam_flows in per_cam.values():
        for line_id, dir_map in cam_flows.items():
            dst_line = merged.setdefault(line_id, {})
            for direction, cls_map in dir_map.items():
                dst_dir = dst_line.setdefault(direction, {})
                for cls_name, cnt in cls_map.items():
                    dst_dir[cls_name] = dst_dir.get(cls_name, 0) + int(cnt)
    return merged


class MultiCamEdgeOrchestrator:
    """Simultaneous multi-stream batched detector + LPR + All-Nano Re-ID + Online MTMC."""

    def __init__(
        self,
        profile: MultiCamProfileConfig,
        *,
        frame_wh_by_cam: Mapping[str, tuple[int, int]],
        fps_by_cam: Mapping[str, float] | None = None,
        store: SQLiteEventStore | None = None,
        multi_hub: MultiCamFrameHub | None = None,
        encode_hud_jpeg: bool = False,
        hud_publish_stride: int = 1,
        skip_hud_when_idle: bool = False,
        async_hud: bool = False,
        async_reid: bool = False,
        reid_extract_stride: int = 1,
        max_reid_crops_per_batch: int | None = None,
        stagger_detect: bool = False,
        analytics_on_detect_only: bool = False,
        overlay_callback: Callable[[dict[str, Any]], None] | None = None,
        external_mtmc_callback: Callable[[dict[str, Any]], None] | None = None,
        detector: OnnxNanoDetector | None = None,
        lpd_runner: TensorRunner | None = None,
        ocr_runner: TensorRunner | None = None,
        reid_embedder: NanoReIDEmbedder | None = None,
        use_rust_multicam_engine: bool = True,
        rust_num_threads: int | None = None,
        use_gpu_motion_gate: bool = False,
        use_cpu_motion_gate: bool = False,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._profile = profile
        self._logger = logger or get_logger("multicam_edge")
        self.store = store
        self._multi_hub = multi_hub
        self._encode_hud_jpeg = bool(encode_hud_jpeg)
        self._hud_publish_stride = max(1, int(hud_publish_stride))
        self._skip_hud_when_idle = bool(skip_hud_when_idle)
        self._reid_extract_stride = max(1, int(reid_extract_stride))
        self._stagger_detect = bool(stagger_detect)
        self._analytics_on_detect_only = bool(analytics_on_detect_only)
        self._overlay_callback = overlay_callback
        self._external_mtmc_callback = external_mtmc_callback
        self._ext_event_lock = threading.Lock()
        self._pending_ext_flows: list[Any] = []
        self._pending_ext_violations: list[Any] = []
        self._pending_ext_plate_updates: list[Any] = []
        self._last_analytics_by_cam: dict[str, AnalyticsFrameResult] = {}
        self._last_snap_by_cam: dict[str, TelemetrySnapshot] = {}
        self._last_tel_dump: dict[str, Any] = {}
        self._pending_ready_event: Any | None = None
        self._cam_order: list[str] = [s.camera_id for s in profile.streams]
        self._motion_skipped_by_cam: dict[str, int] = {s.camera_id: 0 for s in profile.streams}
        self._gpu_motion_gate: GpuMotionGate | None = None
        self._cpu_motion_gate: BatchCpuMotionGate | None = None
        self._precomputed_motion_allow: set[str] | None = None
        mg = getattr(profile, "motion_gate", None)
        mg_enabled = bool(getattr(mg, "enabled", True))
        if (
            profile.streams
            and mg_enabled
            and (use_gpu_motion_gate or use_cpu_motion_gate or mg is not None)
        ):
            sdk_mg_cfg = (
                SdkMotionGateConfig(
                    enabled=True,
                    downscale_width=int(mg.downscale_width),
                    downscale_height=int(mg.downscale_height),
                    pixel_diff_threshold=int(mg.pixel_diff_threshold),
                    min_changed_ratio=float(mg.min_changed_ratio),
                    hold_frames=int(mg.hold_frames),
                    max_skip_frames=int(mg.max_skip_frames),
                    blur_ksize=getattr(mg, "blur_ksize", None),
                )
                if mg is not None
                else SdkMotionGateConfig(enabled=True)
            )
            if use_gpu_motion_gate:
                self._gpu_motion_gate = GpuMotionGate(len(profile.streams), sdk_mg_cfg)
            elif use_cpu_motion_gate or mg is not None:
                self._cpu_motion_gate = BatchCpuMotionGate(len(profile.streams), sdk_mg_cfg)
        self._plate_state_lock = threading.Lock()
        self._last_evict_batch: int = 0
        self._cam_detect_phase: dict[str, int] = {
            s.camera_id: idx % max(1, int(profile.detect_stride))
            for idx, s in enumerate(profile.streams)
        }
        self._max_reid_crops: int | None = (
            max(1, int(max_reid_crops_per_batch))
            if max_reid_crops_per_batch is not None
            else (8 if async_reid else None)
        )
        self._async_hud = bool(async_hud) and self._multi_hub is not None and self._encode_hud_jpeg
        self._hud_lock = threading.Lock()
        self._hud_event = threading.Event()
        self._hud_stop = threading.Event()
        self._pending_hud_job: _HudBatchJob | None = None
        self._hud_thread: threading.Thread | None = None
        self._global_id_lock = threading.Lock()
        self._known_active_tids: dict[str, set[int]] = {}
        self._reid_lock = threading.Lock()
        self._reid_event = threading.Event()
        self._reid_stop = threading.Event()
        self._pending_reid_job: _ReidBatchJob | None = None
        self._reid_thread: threading.Thread | None = None

        self._cam_cfgs: dict[str, CameraCalibrationConfig] = {}
        self._cam_lines_overlay: dict[str, list[list[Any]]] = {}
        self._frame_wh: dict[str, tuple[int, int]] = {}
        self._fps_by_cam: dict[str, float] = {}
        self._trackers: dict[str, PerspectiveCBIoUTracker] = {}
        self._analytics: dict[str, TrafficAnalyticsEngine] = {}
        self._quality_gates: dict[str, LazyQualityGate] = {}
        self._poolers: dict[str, DualPrototypePooler] = {}
        self._cascades: dict[str, LprCascade] = {}
        self._async_workers: dict[str, AsyncLprWorker] = {}

        # Per-camera MTMC state
        self._track_start_ms: dict[tuple[str, int], int] = {}
        self._track_last_ms: dict[tuple[str, int], int] = {}
        self._track_cls: dict[tuple[str, int], str] = {}
        self._track_world_samples: dict[tuple[str, int], list[tuple[int, tuple[float, float]]]] = {}
        self._track_last_sync_frame: dict[tuple[str, int], int] = {}
        self._track_synced_plate: dict[tuple[str, int], str | None] = {}
        self._pending_mtmc_obs: dict[str, TrackletObservation] = {}
        self._pending_store_links: list[GlobalTrackLink] = []
        self._track_global_ids: dict[str, dict[int, str]] = {}
        self._pending_clip_times: dict[str, float] = {}
        self._prev_track_kinematics: dict[
            str, dict[int, tuple[float, float, float, float, float]]
        ] = {s.camera_id: {} for s in profile.streams}
        self._active_tids_by_cam: dict[str, set[int]] = {
            s.camera_id: set() for s in profile.streams
        }
        self._last_overlay_cam_by_cam: dict[str, dict[str, Any]] = {}
        self._confirmed_plates: dict[str, set[int]] = {}
        self._latest_plate_states: dict[str, dict[int, TrackPlateState]] = {}
        self._last_known_plate_states: dict[tuple[str, int], TrackPlateState] = {}
        self._latest_flows: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
        self._flows_dirty: bool = True
        self._cached_merged_flows: dict[str, Any] = {}
        self._last_frame_idx_by_cam: dict[str, int] = {}

        if detector is not None:
            self.detector = detector
        else:
            veh_runner = create_tensor_runner(
                profile.vehicle_model_path,
                profile.vehicle_backend or profile.backend,
                hard_cap=3_000_000,
            )
            self.detector = OnnxNanoDetector(
                runner=veh_runner,
                model_name=Path(profile.vehicle_model_path).stem,
                conf_floor=0.15,
                iou_thres=0.60,
                conf_floor_by_class={0: 0.22, 1: 0.20, 2: 0.20, 3: 0.20, 4: 0.20, 5: 0.22},
                class_mode="canonical",
                traffic_postprocess=True,
                suppress_riders=False,
                logger=self._logger,
            )
            self.detector.warmup(1)
            warmup_graphs = getattr(self.detector, "warmup_cuda_graphs", None)
            if callable(warmup_graphs):
                n_cams = len(profile.streams)
                stride = max(1, int(profile.detect_stride))
                if self._stagger_detect and stride > 1:
                    graph_bs = sorted(
                        {max(1, n_cams // stride), max(1, (n_cams + stride - 1) // stride)}
                    )
                else:
                    graph_bs = [max(1, n_cams)]
                warmup_graphs(graph_bs)

        self._shared_lpd: OnnxLpdPoseDetector | None = None
        self._shared_ocr: OnnxPlateOcr | None = None
        if profile.enable_lpr:
            lpd_r = lpd_runner or create_tensor_runner(
                profile.lpd_model_path,
                profile.lpd_backend or profile.backend,
                hard_cap=3_000_000,
            )
            ocr_r = ocr_runner or create_tensor_runner(
                profile.ocr_model_path,
                profile.ocr_backend or profile.backend,
                hard_cap=2_000_000,
            )
            self._shared_lpd = OnnxLpdPoseDetector(
                runner=_LockedTensorRunner(lpd_r),
                model_name=Path(profile.lpd_model_path).stem,
                logger=self._logger,
            )
            self._shared_ocr = OnnxPlateOcr(
                runner=_LockedTensorRunner(ocr_r),
                use_beam_search=profile.ocr_decoder == "beam",
                logger=self._logger,
            )
            self._shared_lpd.warmup(1)
            self._shared_ocr.warmup(1)

        self.reid_embedder: NanoReIDEmbedder | None = None
        self.associator: OnlineMtmcAssociator | None = None
        if profile.enable_reid_mtmc:
            if reid_embedder is not None:
                self.reid_embedder = reid_embedder
            else:
                r_backend = profile.reid_backend or profile.backend
                self.reid_embedder = NanoReIDEmbedder(
                    profile.reid_model_path,
                    backend=r_backend,
                    input_hw=profile.reid.input_hw,
                    logger=self._logger,
                )
                self.reid_embedder.warmup(1)
            if self._external_mtmc_callback is None:
                topo = SpatioTemporalGraph(
                    cameras={s.camera_id for s in profile.streams},
                    overlap_pairs=set(),
                    transitions={
                        (tr.from_cam, tr.to_cam): TransitionEdge(
                            from_cam=tr.from_cam,
                            to_cam=tr.to_cam,
                            t_min_ms=tr.t_min_ms,
                            t_max_ms=tr.t_max_ms,
                            mu_ms=tr.mu_ms,
                            sigma_ms=tr.sigma_ms,
                            distance_m=tr.distance_m,
                        )
                        for tr in profile.transitions
                    },
                )
                self.associator = OnlineMtmcAssociator(topo, profile.mtmc, logger=self._logger)

        for stream in profile.streams:
            cid = stream.camera_id
            cam_cfg = load_camera_config(stream.camera_config_path)
            wh = frame_wh_by_cam[cid]
            fps = float((fps_by_cam or {}).get(cid, 30.0))
            self._cam_cfgs[cid] = cam_cfg
            self._frame_wh[cid] = (int(wh[0]), int(wh[1]))
            self._cam_lines_overlay[cid] = [
                [
                    round(float(line.p1_norm[0]) * float(wh[0]), 1),
                    round(float(line.p1_norm[1]) * float(wh[1]), 1),
                    round(float(line.p2_norm[0]) * float(wh[0]), 1),
                    round(float(line.p2_norm[1]) * float(wh[1]), 1),
                    line.line_id,
                ]
                for line in cam_cfg.counting_lines
            ]
            self._fps_by_cam[cid] = fps
            eff_fps = max(1.0, fps / max(1, int(profile.detect_stride)))
            self._trackers[cid] = PerspectiveCBIoUTracker(
                PerspectiveTrackerConfig(
                    effective_fps=eff_fps,
                    nsa_alpha_max=1.5,
                    lost_track_buffer_sec=1.0,
                )
            )
            self._analytics[cid] = TrafficAnalyticsEngine(
                cam_cfg, frame_width=wh[0], frame_height=wh[1], logger=self._logger
            )
            self._quality_gates[cid] = LazyQualityGate(profile.reid)
            self._poolers[cid] = DualPrototypePooler(profile.reid)
            self._track_global_ids[cid] = {}
            self._confirmed_plates[cid] = set()
            self._latest_plate_states[cid] = {}
            self._latest_flows[cid] = {}
            if self._multi_hub is not None:
                self._multi_hub.register_camera(cid)
            if self._shared_lpd is not None and self._shared_ocr is not None:
                cascade = LprCascade(
                    self._shared_lpd,
                    self._shared_ocr,
                    trigger_cfg=profile.lpr_trigger,
                    voting_cfg=profile.lpr_voting,
                    cam_id=cid,
                    logger=self._logger,
                )
                self._cascades[cid] = cascade
                if profile.async_lpr:
                    self._async_workers[cid] = AsyncLprWorker(cascade)

        self._batch_latencies_ms: list[float] = []
        self._wall_batch_latencies_ms: list[float] = []
        self._last_batch_wall_ts: float | None = None
        self._total_violations_by_cam: dict[str, int] = {s.camera_id: 0 for s in profile.streams}
        self._persisted_anomalies = 0
        self._global_tracks_seen: set[str] = set()
        self._batches_processed = 0
        self._total_frames_processed = 0
        self._detector_runs = 0
        self._rust_engine: Any = None
        self._rust_cam_index: dict[str, int] = {}
        if (
            bool(use_rust_multicam_engine)
            and RustMultiCamEngine is not None
            and not self._cascades
            and not self._async_workers
            and not self._encode_hud_jpeg
            and profile.streams
            and all(
                isinstance(self._trackers[s.camera_id], PerspectiveCBIoUTracker)
                and self._trackers[s.camera_id]._rust_core is not None
                for s in profile.streams
            )
        ):
            cam_specs: list[dict[str, Any]] = []
            for idx, stream in enumerate(profile.streams):
                cid = stream.camera_id
                self._rust_cam_index[cid] = idx
                cam_cfg = self._cam_cfgs[cid]
                ana = self._analytics[cid]
                trk = self._trackers[cid]
                phase = self._cam_detect_phase.get(cid, 0) if self._stagger_detect else 0
                cam_specs.append(
                    {
                        "frame_wh": self._frame_wh[cid],
                        "detect_phase": int(phase),
                        "tracker_config": trk.sdk_config_dict,
                        "analytics_config": {
                            "camera_id": cid,
                            "reference_width": float(cam_cfg.reference_width),
                            "reference_height": float(cam_cfg.reference_height),
                            "homography_matrix": ana.projector.matrix.reshape(-1).tolist(),
                            "default_speed_limit_kmh": float(cam_cfg.default_speed_limit_kmh),
                            "track_stale_sec": float(cam_cfg.track_stale_sec),
                            "speed_roi_norm": [list(pt) for pt in cam_cfg.speed_roi_norm],
                            "speed": cam_cfg.speed.model_dump(mode="python"),
                            "counting_lines": [
                                line.model_dump(mode="python") for line in cam_cfg.counting_lines
                            ],
                            "lane_zones": [
                                zone.model_dump(mode="python") for zone in cam_cfg.lane_zones
                            ],
                            "no_stop_zones": [
                                ns.model_dump(mode="python") for ns in cam_cfg.no_stop_zones
                            ],
                            "violations": cam_cfg.violations.model_dump(mode="python"),
                        },
                    }
                )
            resolved_threads = (
                max(1, int(rust_num_threads))
                if rust_num_threads is not None
                else (
                    min(4, max(2, (os.cpu_count() or 4) // 2))
                    if profile.backend in {"openvino_cpu", "onnx_cpu"}
                    else None
                )
            )
            if resolved_threads is not None:
                try:
                    self._rust_engine = RustMultiCamEngine(cam_specs, num_threads=resolved_threads)
                except TypeError:
                    self._rust_engine = RustMultiCamEngine(cam_specs)
            else:
                self._rust_engine = RustMultiCamEngine(cam_specs)
        self._async_reid = bool(async_reid) and self.reid_embedder is not None
        if self._async_reid:
            self._reid_thread = threading.Thread(
                target=self._reid_worker_loop,
                name="multicam-reid",
                daemon=True,
            )
            self._reid_thread.start()
        if self._async_hud:
            self._hud_thread = threading.Thread(
                target=self._hud_worker_loop,
                name="multicam-hud",
                daemon=True,
            )
            self._hud_thread.start()

    def _should_build_overlay(self, cam_ids: Sequence[str]) -> bool:
        del cam_ids
        return (
            getattr(self, "_overlay_callback", None) is not None
            or getattr(self, "_multi_hub", None) is not None
        )

    def _get_merged_flows(self) -> dict[str, Any]:
        if getattr(self, "_flows_dirty", True):
            self._cached_merged_flows = _merge_flow_totals(self._latest_flows)
            self._flows_dirty = False
        return self._cached_merged_flows

    def _hud_needs(self, cid: str) -> tuple[bool, bool]:
        """Return (need_grid, need_cam_jpg) for a camera given current viewer flags."""
        if self._multi_hub is None or not self._encode_hud_jpeg:
            return False, False
        if not self._skip_hud_when_idle:
            return True, True
        cam_hub = self._multi_hub.get_hub(cid)
        need_grid = self._multi_hub.grid_has_viewers
        need_cam_jpg = self._multi_hub.has_direct_viewers or (
            cam_hub is not None and cam_hub.has_viewers
        )
        return need_grid, need_cam_jpg

    def _hud_worker_loop(self) -> None:
        """Render HUD overlays, composite grid mosaic, and encode JPEGs off the GPU thread."""
        while True:
            self._hud_event.wait(timeout=0.5)
            self._hud_event.clear()
            with self._hud_lock:
                job = self._pending_hud_job
                self._pending_hud_job = None
            if job is None:
                if self._hud_stop.is_set():
                    return
                continue
            if self._multi_hub is None:
                continue
            last_idx = len(job.items) - 1
            tile_w = self._multi_hub.tile_wh[0]
            for i, item in enumerate(job.items):
                canvas: np.ndarray | None = None
                jpg_bytes: bytes | None = None
                if job.need_grid or item.need_cam_jpg:
                    hud_max_w = tile_w if (job.need_grid and not item.need_cam_jpg) else 1280
                    with contextlib.suppress(Exception):
                        canvas, jpg_bytes = encode_hud_jpeg(
                            item.frame_bgr,
                            camera_cfg=self._cam_cfgs[item.cid],
                            tracks=item.tracks,
                            plate_states=item.plate_states,
                            analytics=item.analytics,
                            fps=job.fps_per_cam,
                            did_detect=item.did_detect,
                            show_plates=self._profile.enable_lpr,
                            global_ids=item.global_ids,
                            encode_jpeg=item.need_cam_jpg,
                            max_width=hud_max_w,
                        )
                self._multi_hub.publish(
                    item.cid,
                    telemetry=item.snap,
                    flow_totals=job.merged_flows,
                    jpeg_bytes=jpg_bytes,
                    canvas_bgr=canvas,
                    publish_grid=(i == last_idx) and job.need_grid,
                )
            if self._hud_stop.is_set():
                with self._hud_lock:
                    if self._pending_hud_job is None:
                        return

    def _confirmed_plate_count(self, cid: str) -> int:
        with self._plate_state_lock:
            return len(self._confirmed_plates.get(cid, ()))

    def _build_observation(
        self,
        cid: str,
        tid: int,
        *,
        plate_states: Mapping[int, TrackPlateState],
    ) -> TrackletObservation | None:
        key = (cid, tid)
        pooler = self._poolers[cid]
        try:
            proto = pooler.get_prototype(tid)
        except KeyError:
            return None
        ws = tuple(self._track_world_samples.get(key, ()))
        world_xy = ws[-1][1] if ws else None
        with self._plate_state_lock:
            plate_state = plate_states.get(tid) or self._last_known_plate_states.get(key)
        return TrackletObservation(
            uid=f"{cid}:{tid}",
            camera_id=cid,
            track_id=tid,
            class_name=self._track_cls.get(key, "motorbike"),
            t_start_ms=self._track_start_ms.get(key, 0),
            t_end_ms=self._track_last_ms.get(key, 0),
            emb=proto.emb,
            alt_emb=proto.alt_emb,
            part_vis=proto.part_vis,
            attr_hist=proto.attr_hist,
            world_xy_m=world_xy,
            world_samples=ws,
            quality=proto.mean_quality,
            plate_state=plate_state,
        )

    @staticmethod
    def _serialize_obs(obs: TrackletObservation) -> dict[str, Any]:
        return {
            "uid": obs.uid,
            "camera_id": obs.camera_id,
            "track_id": int(obs.track_id),
            "class_name": obs.class_name,
            "t_start_ms": int(obs.t_start_ms),
            "t_end_ms": int(obs.t_end_ms),
            "emb_f16": np.asarray(obs.emb, dtype=np.float16).tobytes(),
            "alt_f16": (
                np.asarray(obs.alt_emb, dtype=np.float16).tobytes()
                if obs.alt_emb is not None
                else None
            ),
            "part_vis": obs.part_vis,
            "attr_bytes": (
                np.asarray(obs.attr_hist, dtype=np.float32).tobytes()
                if obs.attr_hist is not None
                else None
            ),
            "world_xy_m": obs.world_xy_m,
            "world_samples": obs.world_samples,
            "quality": float(obs.quality),
            "plate_state": obs.plate_state.model_dump() if obs.plate_state is not None else None,
            "entry_zone_id": obs.entry_zone_id,
            "exit_zone_id": obs.exit_zone_id,
        }

    def _flush_external_events(
        self,
        observations: Sequence[TrackletObservation] = (),
        *,
        max_ts_ms: int = 0,
        evict: bool = False,
    ) -> None:
        if self._external_mtmc_callback is None:
            return
        with self._ext_event_lock:
            flows = list(self._pending_ext_flows)
            vios = list(self._pending_ext_violations)
            pups = list(self._pending_ext_plate_updates)
            self._pending_ext_flows.clear()
            self._pending_ext_violations.clear()
            self._pending_ext_plate_updates.clear()
        if not observations and not flows and not vios and not pups and not evict:
            return
        payload: dict[str, Any] = {
            "obs": [self._serialize_obs(o) for o in observations],
            "max_ts_ms": int(max_ts_ms),
            "evict": bool(evict),
        }
        if flows:
            payload["flow_events"] = [e.model_dump() for e in flows]
        if vios:
            payload["violations"] = [v.model_dump() for v in vios]
        if pups:
            payload["plate_updates"] = [p.model_dump() for p in pups]
        with contextlib.suppress(Exception):
            self._external_mtmc_callback(payload)

    def _sync_mtmc_observations(
        self,
        observations: Sequence[TrackletObservation],
        *,
        flush_store: bool = False,
        max_ts_ms: int = 0,
    ) -> None:
        if self._external_mtmc_callback is not None:
            self._flush_external_events(observations, max_ts_ms=max_ts_ms, evict=flush_store)
            return
        if self.associator is None:
            return
        if observations:
            links: list[GlobalTrackLink] = self.associator.associate_batch(observations)
            with self._global_id_lock:
                for lk in links:
                    self._track_global_ids.setdefault(lk.camera_id, {})[int(lk.track_id)] = (
                        lk.global_id
                    )
                    if len(self._global_tracks_seen) > 100_000:
                        self._global_tracks_seen.clear()
                    self._global_tracks_seen.add(lk.global_id)
            if links:
                self._pending_store_links.extend(links)
        if self.store is not None and (flush_store or len(self._pending_store_links) >= 64):
            removed_gids = self.associator.pop_unpersisted_removed_gids()
            if self._pending_store_links or removed_gids:
                self.store.upsert_global_track_links(
                    self._pending_store_links,
                    removed_global_ids=removed_gids,
                )
                self._pending_store_links.clear()
            new_anoms = self.associator.pop_unpersisted_anomalies()
            if new_anoms:
                self.store.record_plate_anomalies(new_anoms)
                self._persisted_anomalies += len(new_anoms)

    def _run_reid_mtmc_step(
        self,
        frames_by_cam: Mapping[str, tuple[Any, int, int]],
        per_cam_tracks: Mapping[str, list[TrackState]],
        per_cam_plates: Mapping[str, dict[int, TrackPlateState]],
        per_cam_analytics: Mapping[str, AnalyticsFrameResult],
        did_detect_by_cam: Mapping[str, bool],
        *,
        batch_num: int,
        ready_event: Any | None = None,
    ) -> None:
        """Update per-track observations, run batched Re-ID embeddings, and sync MTMC."""
        reid_crop_jobs: list[tuple[str, int, np.ndarray, float, tuple[float, float]]] = []
        gpu_survivors_by_cam: dict[str, Any] = {}
        gpu_frames_by_cam: dict[str, Any] = {}
        gpu_fi_by_cam: dict[str, int] = {}
        gpu_ts_by_cam: dict[str, int] = {}
        mtmc_obs_batch: list[TrackletObservation] = []
        has_exited_obs = False
        can_gpu_reid = callable(getattr(self.reid_embedder, "predict_batch_cuda_crops", None))

        for cid, (frame_bgr, frame_idx, ts_ms) in frames_by_cam.items():
            tracks = per_cam_tracks[cid]
            plate_states = per_cam_plates[cid]
            analytics = per_cam_analytics[cid]
            active_ids = {int(t.track_id) for t in tracks}
            for tr in tracks:
                tid = int(tr.track_id)
                key = (cid, tid)
                if key not in self._track_start_ms:
                    self._track_start_ms[key] = int(ts_ms)
                self._track_last_ms[key] = int(ts_ms)
                self._track_cls[key] = CANONICAL_CLASSES[int(tr.class_id)]
                sp = analytics.speeds.get(tid)
                if sp is not None and sp.world_xy_m is not None:
                    buf = self._track_world_samples.setdefault(key, [])
                    buf.append((int(ts_ms), sp.world_xy_m))
                    if len(buf) > 12:
                        del buf[:-12]

            if (
                self.reid_embedder is not None
                and frame_bgr is not None
                and did_detect_by_cam.get(cid, False)
                and self._reid_extract_due(cid, frame_idx)
            ):
                qg_cap = 12 if len(tracks) > 60 else 40
                tracks_for_qg = (
                    sorted(
                        tracks,
                        key=lambda t: (
                            (float(t.xyxy[2]) - float(t.xyxy[0]))
                            * (float(t.xyxy[3]) - float(t.xyxy[1]))
                        ),
                        reverse=True,
                    )[:qg_cap]
                    if len(tracks) > qg_cap
                    else tracks
                )
                is_cuda = _is_cuda_frame(frame_bgr)
                if is_cuda and can_gpu_reid:
                    survs = self._quality_gates[cid].select_geometry_candidates(
                        tracks_for_qg,
                        frame_idx=frame_idx,
                        ts_ms=ts_ms,
                        frame_wh=self._frame_wh[cid],
                    )
                    if survs:
                        gpu_survivors_by_cam[cid] = survs
                        gpu_frames_by_cam[cid] = frame_bgr
                        gpu_fi_by_cam[cid] = int(frame_idx)
                        gpu_ts_by_cam[cid] = int(ts_ms)
                else:
                    fw, fh = (
                        self._frame_wh[cid] if is_cuda else (frame_bgr.shape[1], frame_bgr.shape[0])
                    )
                    crop_cache: dict[tuple[int, int, int, int], np.ndarray] = {}

                    def _get_crop(
                        x1i: int,
                        y1i: int,
                        x2i: int,
                        y2i: int,
                        *,
                        _fr: Any = frame_bgr,
                        _is_cuda: bool = is_cuda,
                        _cache: dict[tuple[int, int, int, int], np.ndarray] = crop_cache,
                    ) -> np.ndarray:
                        key_c = (x1i, y1i, x2i, y2i)
                        cached = _cache.get(key_c)
                        if cached is not None:
                            return cached
                        arr = (
                            _cuda_crop_to_bgr(_fr, x1i, y1i, x2i, y2i)
                            if _is_cuda
                            else _fr[y1i:y2i, x1i:x2i]
                        )
                        _cache[key_c] = arr
                        return arr

                    cands = self._quality_gates[cid].select(
                        None if is_cuda else frame_bgr,
                        tracks_for_qg,
                        frame_idx=frame_idx,
                        ts_ms=ts_ms,
                        frame_wh=(int(fw), int(fh)),
                        crop_fn=_get_crop if is_cuda else None,
                    )
                    for cand in cands:
                        x1, y1, x2, y2 = cand.xyxy
                        ix1, iy1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
                        ix2, iy2 = (
                            min(int(fw), int(math.ceil(x2))),
                            min(int(fh), int(math.ceil(y2))),
                        )
                        if ix2 <= ix1 + 4 or iy2 <= iy1 + 4:
                            continue
                        crop = _get_crop(ix1, iy1, ix2, iy2)
                        reid_crop_jobs.append(
                            (cid, int(cand.track_id), crop, float(cand.quality), cand.part_vis)
                        )

            prev_tids = self._active_tids_by_cam.setdefault(cid, set())
            stale_tids = [tid for tid in prev_tids if tid not in active_ids]
            self._active_tids_by_cam[cid] = set(active_ids)
            for tid in stale_tids:
                if (
                    (self.associator is not None or self._external_mtmc_callback is not None)
                    and self.reid_embedder is not None
                    and self._poolers[cid].has_track(tid)
                ):
                    obs = self._build_observation(cid, tid, plate_states=plate_states)
                    if obs is not None:
                        mtmc_obs_batch.append(obs)
                        has_exited_obs = True
                k = (cid, tid)
                self._track_start_ms.pop(k, None)
                self._track_last_ms.pop(k, None)
                self._track_cls.pop(k, None)
                self._track_world_samples.pop(k, None)
                self._track_last_sync_frame.pop(k, None)
                self._track_synced_plate.pop(k, None)
                with self._plate_state_lock:
                    self._confirmed_plates.get(cid, set()).discard(tid)
                    self._last_known_plate_states.pop(k, None)
                with self._global_id_lock:
                    self._track_global_ids[cid].pop(tid, None)

            if self.reid_embedder is not None:
                self._quality_gates[cid].prune_stale_tracks(active_ids)
                self._poolers[cid].prune_stale_tracks(active_ids)

        if self.reid_embedder is not None and gpu_survivors_by_cam:
            from traffic_vn.reid.gpu_zero_copy import extract_reid_batch_gpu

            gpu_results = extract_reid_batch_gpu(
                gpu_frames_by_cam,
                gpu_survivors_by_cam,
                self._quality_gates,
                self.reid_embedder,
                frame_idx_by_cam=gpu_fi_by_cam,
                ts_ms_by_cam=gpu_ts_by_cam,
                input_hw=self._profile.reid.input_hw,
                max_crops=self._max_reid_crops,
                ready_event=ready_event,
            )
            for cid, cand, emb, attr in gpu_results:
                self._poolers[cid].add_observation_fast(
                    int(cand.track_id),
                    emb,
                    quality=float(cand.quality),
                    part_vis=cand.part_vis,
                    attr_hist=attr,
                )

        if self.reid_embedder is not None and reid_crop_jobs:
            if self._max_reid_crops is not None and len(reid_crop_jobs) > self._max_reid_crops:
                reid_crop_jobs.sort(key=lambda job: job[3], reverse=True)
                reid_crop_jobs = reid_crop_jobs[: self._max_reid_crops]
            embs = self.reid_embedder.predict_batch([job[2] for job in reid_crop_jobs])
            for (cid, tid, crop, qual, part_vis), emb in zip(reid_crop_jobs, embs, strict=True):
                attr = extract_lab_color_descriptor(crop)
                self._poolers[cid].add_observation_fast(
                    tid, emb, quality=qual, part_vis=part_vis, attr_hist=attr
                )

        if self.associator is not None or self._external_mtmc_callback is not None:
            sync_interval = max(1, int(self._profile.reid_sync_interval_frames))
            async_obs_cap = 32 if self._async_reid else None
            for cid in frames_by_cam:
                if async_obs_cap is not None and len(mtmc_obs_batch) >= async_obs_cap:
                    break
                plate_states = per_cam_plates[cid]
                frame_idx = frames_by_cam[cid][1]
                pooler = self._poolers[cid]
                with self._global_id_lock:
                    linked_tids = set(self._track_global_ids.get(cid, ()))
                for tr in per_cam_tracks[cid]:
                    tid = int(tr.track_id)
                    if int(tr.class_id) not in _VEHICLE_REID_CLASSES or not pooler.has_track(tid):
                        continue
                    key = (cid, tid)
                    plate_st = plate_states.get(tid)
                    conf_plate = (
                        plate_st.plate_text
                        if (
                            plate_st is not None
                            and plate_st.status == "CONFIRMED"
                            and plate_st.plate_text
                        )
                        else None
                    )
                    prev_plate = self._track_synced_plate.get(key)
                    last_sync = self._track_last_sync_frame.get(key, -sync_interval)
                    effective_sync_interval = (
                        sync_interval * 4
                        if (self._async_reid and tid in linked_tids)
                        else sync_interval
                    )
                    if (conf_plate and conf_plate != prev_plate) or (
                        frame_idx - last_sync >= effective_sync_interval
                    ):
                        obs = self._build_observation(cid, tid, plate_states=plate_states)
                        if obs is not None:
                            mtmc_obs_batch.append(obs)
                            self._track_last_sync_frame[key] = frame_idx
                            self._track_synced_plate[key] = conf_plate
                            if async_obs_cap is not None and len(mtmc_obs_batch) >= async_obs_cap:
                                break
            if async_obs_cap is not None and len(mtmc_obs_batch) > async_obs_cap:
                mtmc_obs_batch = mtmc_obs_batch[:async_obs_cap]
            for obs in mtmc_obs_batch:
                self._pending_mtmc_obs[obs.uid] = obs
            is_cadence_flush = (batch_num - self._last_evict_batch) >= sync_interval
            if is_cadence_flush:
                self._last_evict_batch = batch_num
            max_ts_ms = max((int(v[2]) for v in frames_by_cam.values()), default=0)
            if self._pending_mtmc_obs and (
                has_exited_obs or is_cadence_flush or len(self._pending_mtmc_obs) >= 32
            ):
                pending_obs = list(self._pending_mtmc_obs.values())
                self._pending_mtmc_obs.clear()
                self._sync_mtmc_observations(
                    pending_obs, flush_store=is_cadence_flush, max_ts_ms=max_ts_ms
                )
            elif is_cadence_flush and (
                self._pending_store_links or self._external_mtmc_callback is not None
            ):
                self._sync_mtmc_observations((), flush_store=True, max_ts_ms=max_ts_ms)
            if is_cadence_flush and self.associator is not None and frames_by_cam:
                self.associator.evict_expired(max_ts_ms)

    def _reid_extract_due(self, cam_id: str, frame_idx: int) -> bool:
        phase = self._cam_detect_phase.get(cam_id, 0) if self._stagger_detect else 0
        return (int(frame_idx) + phase) % self._reid_extract_stride == 0

    def _async_reid_job_frames(
        self,
        frames_by_cam: Mapping[str, tuple[Any, int, int]],
        cam_ids: Iterable[str],
        did_detect_by_cam: Mapping[str, bool],
        ready_event: Any | None,
    ) -> dict[str, tuple[Any, int, int]]:
        """Frames for a `_ReidBatchJob`.

        `_run_reid_mtmc_step` reads pixels only for cameras that ran detection and are due for
        extraction, so only those are copied out of the NVDEC ring.
        """
        job = {cid: frames_by_cam[cid] for cid in cam_ids}
        owned = _own_cuda_frames(
            {
                cid: frame
                for cid, (frame, frame_idx, _) in job.items()
                if did_detect_by_cam.get(cid, False) and self._reid_extract_due(cid, frame_idx)
            },
            ready_event,
        )
        for cid, frame in owned.items():
            job[cid] = (frame, job[cid][1], job[cid][2])
        return job

    def _reid_worker_loop(self) -> None:
        """Execute batched Re-ID feature extraction and MTMC sync off the 30 FPS main loop."""
        while True:
            self._reid_event.wait(timeout=0.5)
            self._reid_event.clear()
            with self._reid_lock:
                job = self._pending_reid_job
                self._pending_reid_job = None
            if job is None:
                if self._reid_stop.is_set():
                    return
                continue
            try:
                self._run_reid_mtmc_step(
                    job.frames_by_cam,
                    job.per_cam_tracks,
                    job.per_cam_plates,
                    job.per_cam_analytics,
                    job.did_detect_by_cam,
                    batch_num=job.batch_num,
                    ready_event=job.ready_event,
                )
            except Exception as exc:
                self._logger.warning("ReID worker error", context={"error": str(exc)})
            if self._reid_stop.is_set():
                with self._reid_lock:
                    if self._pending_reid_job is None:
                        return

    def set_clip_times(self, clip_time_by_cam: Mapping[str, float]) -> None:
        """Store per-camera clip playback timestamps for the next `process_batch` call."""
        self._pending_clip_times = {str(k): float(v) for k, v in clip_time_by_cam.items()}

    def set_ready_event(self, ready_event: Any | None) -> None:
        """Store a CUDA event recorded by NVDEC for the next `process_batch` call."""
        self._pending_ready_event = ready_event

    def set_motion_allow(self, allow: set[str] | None) -> None:
        """Store pre-evaluated motion-allow camera IDs for the next `process_batch` call."""
        self._precomputed_motion_allow = allow

    def _select_motion_detect_cids(
        self,
        frames_by_cam: Mapping[str, tuple[Any, int, int]],
        ready_event: Any | None,
        *,
        precomputed_allow: set[str] | None = None,
    ) -> set[str] | None:
        """Evaluate GPU or CPU batch motion gate across streams, or None when inactive."""
        if precomputed_allow is not None:
            return precomputed_allow
        gpu_gate = self._gpu_motion_gate
        if gpu_gate is not None:
            ordered_frames = [
                frames_by_cam[cid][0] if cid in frames_by_cam else None for cid in self._cam_order
            ]
            if not any(_is_cuda_frame(fr) for fr in ordered_frames):
                return None
            decisions = gpu_gate.evaluate_batch(ordered_frames, ready_event=ready_event)
            return {
                cid
                for cid, dec in zip(self._cam_order, decisions, strict=True)
                if dec.should_run_detector
            }

        cpu_gate = getattr(self, "_cpu_motion_gate", None)
        if cpu_gate is None:
            return None
        ordered = [
            frames_by_cam[cid][0] if cid in frames_by_cam else None for cid in self._cam_order
        ]
        first_valid = next((fr for fr in ordered if fr is not None), None)
        if first_valid is None:
            return set()
        if _is_cuda_frame(first_valid):
            return None
        missing_idxs = [idx for idx, fr in enumerate(ordered) if fr is None]
        if getattr(first_valid, "ndim", 0) == 2:
            fallback_y = np.zeros_like(first_valid)
            lumas = [
                fr if (fr is not None and getattr(fr, "ndim", 0) == 2) else fallback_y
                for fr in ordered
            ]
            decisions = cpu_gate.evaluate_batch_luma(lumas)
        else:
            fallback_bgr = np.zeros_like(first_valid)
            bgrs = [fr if fr is not None else fallback_bgr for fr in ordered]
            decisions = cpu_gate.evaluate_batch(bgrs)
        for idx in missing_idxs:
            cpu_gate.reset(idx)
        return {
            cid
            for cid, fr, dec in zip(self._cam_order, ordered, decisions, strict=True)
            if fr is not None and dec.should_run_detector
        }

    def process_batch(
        self,
        frames_by_cam: Mapping[str, tuple[Any, int, int]],
        *,
        clip_time_by_cam: Mapping[str, float] | None = None,
    ) -> dict[str, tuple[AnalyticsFrameResult, TelemetrySnapshot]]:
        """Process one synchronized multi-camera batch `(frame_bgr_or_cuda, frame_idx, ts_ms)`."""
        if clip_time_by_cam is None and self._pending_clip_times:
            clip_time_by_cam = self._pending_clip_times
        self._pending_clip_times = {}
        ready_event = self._pending_ready_event
        self._pending_ready_event = None
        precomputed_allow = self._precomputed_motion_allow
        self._precomputed_motion_allow = None
        if not frames_by_cam:
            return {}
        t0 = time.perf_counter()
        cam_ids = [cid for cid in frames_by_cam if cid in self._trackers]
        if not cam_ids:
            return {}

        if self._rust_engine is not None:
            return self._process_batch_rust(
                frames_by_cam,
                cam_ids=cam_ids,
                clip_time_by_cam=clip_time_by_cam,
                ready_event=ready_event,
                precomputed_allow=precomputed_allow,
                t0=t0,
            )

        stride = max(1, int(self._profile.detect_stride))
        motion_allow = self._select_motion_detect_cids(
            frames_by_cam, ready_event, precomputed_allow=precomputed_allow
        )
        det_cam_ids: list[str] = []
        det_frames: list[Any] = []
        motion_skipped_cids: set[str] = set()
        for cid in cam_ids:
            frame_bgr, frame_idx, _ = frames_by_cam[cid]
            phase = self._cam_detect_phase.get(cid, 0) if self._stagger_detect else 0
            if (int(frame_idx) + phase) % stride == 0 and (
                frame_bgr is not None or precomputed_allow is not None
            ):
                if motion_allow is None or (frame_bgr is not None and cid in motion_allow):
                    if frame_bgr is not None:
                        det_cam_ids.append(cid)
                        det_frames.append(frame_bgr)
                else:
                    motion_skipped_cids.add(cid)
                    self._motion_skipped_by_cam[cid] = self._motion_skipped_by_cam.get(cid, 0) + 1

        dets_by_cam: dict[str, list[Detection]] = {}
        did_detect_by_cam: dict[str, bool] = {}
        if det_frames:
            self._detector_runs += 1
            dets_batch = (
                self.detector.predict_batch(det_frames, ready_event=ready_event)
                if ready_event is not None
                else self.detector.predict_batch(det_frames)
            )
            for cid, dets in zip(det_cam_ids, dets_batch, strict=True):
                dets_by_cam[cid] = dets
                did_detect_by_cam[cid] = True

        per_cam_tracks: dict[str, list[TrackState]] = {}
        per_cam_raw_tracks: dict[str, list[tuple[Any, ...]]] = {}
        per_cam_plates: dict[str, dict[int, TrackPlateState]] = {}
        per_cam_analytics: dict[str, AnalyticsFrameResult] = {}
        any_reid_tick = False
        batch_flows: list[FlowCountEvent] = []
        batch_viols: list[ViolationEvent] = []
        batch_plate_ups: list[Any] = []
        batch_plate_states: list[tuple[str, dict[int, TrackPlateState], int]] = []
        batch_tel_snaps: list[TelemetrySnapshot] = []

        for cid in cam_ids:
            frame_bgr, frame_idx, ts_ms = frames_by_cam[cid]
            self._last_frame_idx_by_cam[cid] = max(
                self._last_frame_idx_by_cam.get(cid, 0), int(frame_idx)
            )
            wh = self._frame_wh[cid]
            did_detect = did_detect_by_cam.get(cid, False)
            can_skip_ts_alloc = (
                not did_detect
                and self._analytics_on_detect_only
                and cid in self._last_analytics_by_cam
                and cid not in self._cascades
                and not self._encode_hud_jpeg
            )
            raw_rows: list[tuple[Any, ...]] | None = None
            tracks: list[TrackState] = []
            if did_detect:
                tracks = self._trackers[cid].update(
                    dets_by_cam[cid], frame_idx=frame_idx, ts_ms=ts_ms, frame_wh=wh
                )
                per_cam_tracks[cid] = tracks
            elif can_skip_ts_alloc:
                raw_rows = self._trackers[cid].predict_only_raw(
                    frame_idx,
                    ts_ms,
                    frame_wh=wh,
                    is_stride_skip=(cid not in motion_skipped_cids),
                )
                if raw_rows is not None:
                    per_cam_raw_tracks[cid] = raw_rows
                else:
                    tracks = self._trackers[cid].predict_only(
                        frame_idx,
                        ts_ms,
                        frame_wh=wh,
                        is_stride_skip=(cid not in motion_skipped_cids),
                    )
                    per_cam_tracks[cid] = tracks
            else:
                tracks = self._trackers[cid].predict_only(
                    frame_idx,
                    ts_ms,
                    frame_wh=wh,
                    is_stride_skip=(cid not in motion_skipped_cids),
                )
                per_cam_tracks[cid] = tracks

            if cid in self._async_workers:
                if did_detect:
                    cpu_fr = (
                        _cuda_frame_to_bgr(frame_bgr) if _is_cuda_frame(frame_bgr) else frame_bgr
                    )
                    self._async_workers[cid].submit(cpu_fr, tracks, frame_idx=frame_idx)
                plate_states = self._async_workers[cid].latest_states()
            elif cid in self._cascades:
                if frame_bgr is not None:
                    cpu_fr = (
                        _cuda_frame_to_bgr(frame_bgr) if _is_cuda_frame(frame_bgr) else frame_bgr
                    )
                    plate_states = self._cascades[cid].process_frame(
                        cpu_fr, tracks, frame_idx=frame_idx
                    )
                else:
                    plate_states = dict(self._latest_plate_states.get(cid, {}))
            else:
                plate_states = {}
            per_cam_plates[cid] = plate_states
            self._latest_plate_states[cid] = dict(plate_states)

            if plate_states:
                with self._plate_state_lock:
                    for tid, st in plate_states.items():
                        tid_int = int(tid)
                        pkey = (cid, tid_int)
                        prev_st = self._last_known_plate_states.get(pkey)
                        if (
                            prev_st is None
                            or st.status == "CONFIRMED"
                            or prev_st.status != "CONFIRMED"
                        ):
                            self._last_known_plate_states[pkey] = st
                        if st.status == "CONFIRMED" and st.plate_text:
                            self._confirmed_plates[cid].add(tid_int)

            phase = self._cam_detect_phase.get(cid, 0) if self._stagger_detect else 0
            n_tracks = len(raw_rows) if raw_rows is not None else len(tracks)
            crowd_skip_ana = n_tracks > 100 and (((int(frame_idx) + phase) // stride) & 1) == 1
            if (
                self._analytics_on_detect_only
                and cid in self._last_analytics_by_cam
                and (not did_detect or crowd_skip_ana)
            ):
                prev_ana = self._last_analytics_by_cam[cid]
                analytics = AnalyticsFrameResult.model_construct(
                    camera_id=cid,
                    frame_idx=int(frame_idx),
                    ts_ms=int(ts_ms),
                    speeds=prev_ana.speeds,
                    new_flow_events=[],
                    new_violations=[],
                    plate_updates=[],
                    flow_totals=prev_ana.flow_totals,
                    active_fsm_states=prev_ana.active_fsm_states,
                )
            else:
                if cid not in per_cam_tracks and raw_rows is not None:
                    tracks = self._trackers[cid].rows_to_track_states(raw_rows, frame_idx, ts_ms)
                    per_cam_tracks[cid] = tracks
                analytics = self._analytics[cid].process_frame(
                    tracks, plate_states, frame_idx=frame_idx, ts_ms=ts_ms
                )
                self._last_analytics_by_cam[cid] = analytics
            per_cam_analytics[cid] = analytics
            if analytics.new_flow_events or cid not in self._latest_flows:
                self._flows_dirty = True
            self._latest_flows[cid] = analytics.flow_totals
            self._total_violations_by_cam[cid] = self._total_violations_by_cam.get(cid, 0) + len(
                analytics.new_violations
            )

            if self.store is not None:
                if analytics.new_flow_events:
                    batch_flows.extend(analytics.new_flow_events)
                if analytics.new_violations:
                    batch_viols.extend(analytics.new_violations)
                if analytics.plate_updates:
                    batch_plate_ups.extend(analytics.plate_updates)
                if plate_states:
                    batch_plate_states.append((cid, plate_states, frame_idx))
            elif self._external_mtmc_callback is not None and (
                analytics.new_flow_events or analytics.new_violations or analytics.plate_updates
            ):
                with self._ext_event_lock:
                    if analytics.new_flow_events:
                        self._pending_ext_flows.extend(analytics.new_flow_events)
                    if analytics.new_violations:
                        self._pending_ext_violations.extend(analytics.new_violations)
                    if analytics.plate_updates:
                        self._pending_ext_plate_updates.extend(analytics.plate_updates)

            if did_detect and ((int(frame_idx) + phase) % self._reid_extract_stride == 0):
                any_reid_tick = True

        batch_num = self._batches_processed + 1
        need_sync_reid = not (self._async_reid and self._reid_thread is not None)
        if need_sync_reid and per_cam_raw_tracks:
            for r_cid, r_rows in per_cam_raw_tracks.items():
                if r_cid not in per_cam_tracks:
                    _, r_fi, r_ts = frames_by_cam[r_cid]
                    per_cam_tracks[r_cid] = self._trackers[r_cid].rows_to_track_states(
                        r_rows, r_fi, r_ts
                    )
        if self._async_reid and self._reid_thread is not None:
            if any_reid_tick and per_cam_tracks:
                reid_job = _ReidBatchJob(
                    frames_by_cam=self._async_reid_job_frames(
                        frames_by_cam, per_cam_tracks, did_detect_by_cam, ready_event
                    ),
                    per_cam_tracks=per_cam_tracks,
                    per_cam_plates={c: dict(per_cam_plates[c]) for c in per_cam_tracks},
                    per_cam_analytics={c: per_cam_analytics[c] for c in per_cam_tracks},
                    did_detect_by_cam=dict(did_detect_by_cam),
                    batch_num=batch_num,
                    ready_event=ready_event,
                )
                with self._reid_lock:
                    self._pending_reid_job = reid_job
                self._reid_event.set()
        else:
            self._run_reid_mtmc_step(
                frames_by_cam,
                per_cam_tracks,
                per_cam_plates,
                per_cam_analytics,
                did_detect_by_cam,
                batch_num=batch_num,
                ready_event=ready_event,
            )

        now_wall = time.perf_counter()
        mean_ms, p95_ms, agg_fps = self._record_batch_timing(now_wall, t0, len(cam_ids))

        out: dict[str, tuple[AnalyticsFrameResult, TelemetrySnapshot]] = {}
        merged_flows = self._get_merged_flows()
        last_cid = cam_ids[-1]
        fps_per_cam = agg_fps / max(1, len(cam_ids))
        build_overlay = self._should_build_overlay(cam_ids)
        overlay_cams: dict[str, Any] = {}
        hud_items: list[_HudCamJob] = []
        any_grid_needed = False
        any_cam_needed = False
        for cid in cam_ids:
            frame_bgr, frame_idx, ts_ms = frames_by_cam[cid]
            analytics = per_cam_analytics[cid]
            tracks_opt = per_cam_tracks.get(cid)
            raw_opt = per_cam_raw_tracks.get(cid)
            n_tracks = len(tracks_opt) if tracks_opt is not None else len(raw_opt or ())
            plate_states = per_cam_plates[cid]
            need_hud_pub = self._multi_hub is not None and (
                frame_idx % self._hud_publish_stride == 0
            )
            if build_overlay or need_hud_pub:
                with self._global_id_lock:
                    gids_snap = dict(self._track_global_ids.get(cid, {}))
            else:
                gids_snap = {}
            if build_overlay:
                wh = self._frame_wh[cid]
                t_sec = (
                    float(clip_time_by_cam[cid])
                    if (clip_time_by_cam is not None and cid in clip_time_by_cam)
                    else float(ts_ms) / 1000.0
                )
                active_k_tids: set[int] = set()
                ov_tracks: list[list[Any]] = []
                cam_kin = self._prev_track_kinematics.setdefault(cid, {})
                if raw_opt is not None and tracks_opt is None:
                    iter_items: Any = (
                        (r[0], r[3], r[1], r[5], r[2], (r[6] if len(r) > 6 else r[4]))
                        for r in raw_opt
                    )
                else:
                    iter_items = (
                        (
                            tr.track_id,
                            tr.class_id,
                            tr.xyxy,
                            tr.time_since_update,
                            tr.conf,
                            (tr.hits if tr.hits is not None else tr.age_frames),
                        )
                        for tr in (tracks_opt or ())
                    )
                for tid_raw, cls_raw, xyxy, tsu_raw, conf_raw, hits_raw in iter_items:
                    if int(tsu_raw) > 0 or (int(hits_raw) < 2 and float(conf_raw) < 0.30):
                        continue
                    tid = int(tid_raw)
                    active_k_tids.add(tid)
                    x1 = float(xyxy[0])
                    y1 = float(xyxy[1])
                    x2 = float(xyxy[2])
                    y2 = float(xyxy[3])
                    cx = 0.5 * (x1 + x2)
                    cy = 0.5 * (y1 + y2)
                    prev_k = cam_kin.get(tid)
                    if prev_k is not None:
                        dt_s = t_sec - prev_k[2]
                        if 0.005 <= dt_s <= 0.5:
                            ivx = max(-1200.0, min(1200.0, (cx - prev_k[0]) / dt_s))
                            ivy = max(-1200.0, min(1200.0, (cy - prev_k[1]) / dt_s))
                            vx = 0.55 * ivx + 0.45 * prev_k[3]
                            vy = 0.55 * ivy + 0.45 * prev_k[4]
                        else:
                            vx, vy = 0.0, 0.0
                    else:
                        vx, vy = 0.0, 0.0
                    cam_kin[tid] = (cx, cy, t_sec, vx, vy)
                    sp = analytics.speeds.get(tid)
                    ov_tracks.append(
                        [
                            tid,
                            int(cls_raw),
                            int(x1),
                            int(y1),
                            int(x2),
                            int(y2),
                            gids_snap.get(tid),
                            (
                                int(sp.speed_kmh)
                                if (sp is not None and sp.speed_kmh is not None)
                                else None
                            ),
                            float(int(vx)),
                            float(int(vy)),
                        ]
                    )
                for tid_k in [k for k in cam_kin if k not in active_k_tids]:
                    cam_kin.pop(tid_k, None)
                ov_cam_entry = {
                    "w": wh[0],
                    "h": wh[1],
                    "clip_t": (
                        round(float(clip_time_by_cam[cid]), 3)
                        if (clip_time_by_cam is not None and cid in clip_time_by_cam)
                        else None
                    ),
                    "fps": round(fps_per_cam, 1),
                    "did_detect": bool(did_detect_by_cam.get(cid, False)),
                    "tracks": ov_tracks,
                    "lines": self._cam_lines_overlay.get(cid, []),
                }
                self._last_overlay_cam_by_cam[cid] = ov_cam_entry
                overlay_cams[cid] = ov_cam_entry
            is_tel_flush = (cid == last_cid) and (
                frame_idx % self._profile.telemetry_interval_frames == 0
            )
            refresh_snap = (
                is_tel_flush
                or cid not in self._last_snap_by_cam
                or (self._multi_hub is None and not self._analytics_on_detect_only)
                or (self._multi_hub is not None and (self._batches_processed & 7) == 0)
            )
            if not refresh_snap:
                snap = self._last_snap_by_cam[cid]
            else:
                snap = TelemetrySnapshot(
                    ts_iso=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    profile_name=self._profile.profile_name,
                    backend=self._profile.backend,
                    camera_id=cid,
                    frame_idx=frame_idx,
                    detector_runs=self._detector_runs,
                    motion_skipped_frames=self._motion_skipped_by_cam.get(cid, 0),
                    effective_fps=round(agg_fps, 2),
                    latency_p95_ms=round(p95_ms, 3),
                    active_tracks=n_tracks,
                    confirmed_plates=self._confirmed_plate_count(cid),
                    total_violations=self._total_violations_by_cam.get(cid, 0),
                    peak_vram_mb=round(_sample_vram_mb(), 2) if is_tel_flush else 0.0,
                    peak_rss_mb=round(_peak_rss_mb(), 2),
                )
                self._last_snap_by_cam[cid] = snap
            if self.store is not None and is_tel_flush:
                batch_tel_snaps.append(snap)

            if self._multi_hub is not None and (frame_idx % self._hud_publish_stride == 0):
                need_grid, need_cam_jpg = self._hud_needs(cid)
                if (need_grid or need_cam_jpg) and tracks_opt is None and raw_opt is not None:
                    tracks_opt = self._trackers[cid].rows_to_track_states(raw_opt, frame_idx, ts_ms)
                    per_cam_tracks[cid] = tracks_opt
                hud_tracks = tracks_opt or []
                if self._async_hud and self._hud_thread is not None:
                    any_grid_needed = any_grid_needed or need_grid
                    any_cam_needed = any_cam_needed or need_cam_jpg
                    hud_fr = (
                        _cuda_frame_to_bgr(frame_bgr)
                        if ((need_grid or need_cam_jpg) and _is_cuda_frame(frame_bgr))
                        else frame_bgr
                    )
                    hud_items.append(
                        _HudCamJob(
                            cid=cid,
                            frame_bgr=hud_fr,
                            tracks=hud_tracks,
                            plate_states=dict(plate_states),
                            analytics=analytics,
                            did_detect=did_detect_by_cam.get(cid, False),
                            global_ids=gids_snap,
                            snap=snap,
                            need_cam_jpg=need_cam_jpg,
                        )
                    )
                else:
                    canvas: np.ndarray | None = None
                    jpg_bytes: bytes | None = None
                    if (need_grid or need_cam_jpg) and frame_bgr is not None:
                        hud_max_w = (
                            self._multi_hub.tile_wh[0] if (need_grid and not need_cam_jpg) else 1280
                        )
                        hud_fr = (
                            _cuda_frame_to_bgr(frame_bgr)
                            if _is_cuda_frame(frame_bgr)
                            else frame_bgr
                        )
                        canvas, jpg_bytes = encode_hud_jpeg(
                            hud_fr,
                            camera_cfg=self._cam_cfgs[cid],
                            tracks=hud_tracks,
                            plate_states=plate_states,
                            analytics=analytics,
                            fps=fps_per_cam,
                            did_detect=did_detect_by_cam.get(cid, False),
                            show_plates=self._profile.enable_lpr,
                            global_ids=gids_snap,
                            encode_jpeg=need_cam_jpg,
                            max_width=hud_max_w,
                        )
                    self._multi_hub.publish(
                        cid,
                        telemetry=snap,
                        flow_totals=merged_flows,
                        jpeg_bytes=jpg_bytes,
                        canvas_bgr=canvas,
                        publish_grid=(cid == last_cid) and need_grid,
                    )
            out[cid] = (analytics, snap)

        if self.store is not None:
            rec_batch_fn = getattr(self.store, "record_batch_events", None)
            if callable(rec_batch_fn):
                rec_batch_fn(
                    flow_events=batch_flows,
                    violations=batch_viols,
                    plate_updates=batch_plate_ups,
                    confirmed_plates_by_cam=batch_plate_states,
                    telemetry_snaps=batch_tel_snaps,
                )
            else:
                if batch_flows:
                    self.store.record_flow_events(batch_flows)
                if batch_viols:
                    self.store.record_violations(batch_viols)
                if batch_plate_ups:
                    self.store.apply_plate_updates(batch_plate_ups)
                for p_cid, p_states, p_fi in batch_plate_states:
                    self.store.upsert_confirmed_plates(p_cid, p_states, frame_idx=p_fi)
                for t_snap in batch_tel_snaps:
                    self.store.record_telemetry(t_snap)

        if build_overlay and overlay_cams:
            last_snap = out[last_cid][1]
            if not self._last_tel_dump or (
                ((self._batches_processed - 1) & 7) == 0
                and getattr(self, "_last_tel_snap", None) is not last_snap
            ):
                self._last_tel_dump = last_snap.model_dump()
                self._last_tel_snap = last_snap
            ov_payload = {
                "batch": self._batches_processed,
                "telemetry": self._last_tel_dump,
                "flow_totals": merged_flows,
                "cameras": overlay_cams,
            }
            if self._multi_hub is not None:
                self._multi_hub.publish_overlay(ov_payload)
            if self._overlay_callback is not None:
                with contextlib.suppress(Exception):
                    self._overlay_callback(
                        {
                            **ov_payload,
                            "shard_agg_fps": round(agg_fps, 2),
                            "shard_p95_ms": round(p95_ms, 2),
                            "shard_active_tracks": sum(
                                len(per_cam_tracks[c])
                                if c in per_cam_tracks
                                else len(per_cam_raw_tracks.get(c, ()))
                                for c in cam_ids
                            ),
                        }
                    )

        if self._multi_hub is not None and hud_items:
            if any_grid_needed or any_cam_needed:
                job = _HudBatchJob(
                    items=hud_items,
                    merged_flows=merged_flows,
                    fps_per_cam=fps_per_cam,
                    need_grid=any_grid_needed,
                )
                with self._hud_lock:
                    self._pending_hud_job = job
                self._hud_event.set()
            else:
                for item in hud_items:
                    self._multi_hub.publish(
                        item.cid,
                        telemetry=item.snap,
                        flow_totals=merged_flows,
                        jpeg_bytes=None,
                        canvas_bgr=None,
                        publish_grid=False,
                    )
        return out

    def _record_batch_timing(
        self, now_wall: float, t0: float, n_cams: int
    ) -> tuple[float, float, float]:
        dur_ms = (now_wall - t0) * 1000.0
        self._batch_latencies_ms.append(dur_ms)
        if len(self._batch_latencies_ms) > 300:
            del self._batch_latencies_ms[:-300]
        if self._last_batch_wall_ts is not None:
            wall_dt_ms = max(0.05, (now_wall - self._last_batch_wall_ts) * 1000.0)
            self._wall_batch_latencies_ms.append(wall_dt_ms)
            if len(self._wall_batch_latencies_ms) > 120:
                del self._wall_batch_latencies_ms[:-120]
        self._last_batch_wall_ts = now_wall
        self._batches_processed += 1
        self._total_frames_processed += n_cams

        wall_warm = (
            self._wall_batch_latencies_ms[5:]
            if len(self._wall_batch_latencies_ms) > 5
            else self._wall_batch_latencies_ms
        )
        mean_ms = float(np.mean(wall_warm)) if wall_warm else max(dur_ms, 1e-3)
        p95_ms = float(np.percentile(wall_warm, 95)) if wall_warm else dur_ms
        agg_fps = (1000.0 * n_cams) / mean_ms if mean_ms > 0.0 else 0.0
        return mean_ms, p95_ms, agg_fps

    def _process_batch_rust(
        self,
        frames_by_cam: Mapping[str, tuple[Any, int, int]],
        *,
        cam_ids: list[str],
        clip_time_by_cam: Mapping[str, float] | None,
        ready_event: Any | None,
        precomputed_allow: set[str] | None = None,
        t0: float,
    ) -> dict[str, tuple[AnalyticsFrameResult, TelemetrySnapshot]]:
        stride = max(1, int(self._profile.detect_stride))
        motion_allow = self._select_motion_detect_cids(
            frames_by_cam, ready_event, precomputed_allow=precomputed_allow
        )
        cam_indices: list[int] = []
        frame_indices: list[int] = []
        ts_ms_list: list[int] = []
        clip_times: list[float] = []
        did_detect_flags: list[bool] = []
        det_slot_for_cam: list[int] = []
        det_frames: list[Any] = []
        did_detect_by_cam: dict[str, bool] = {}
        any_reid_tick = False

        for cid in cam_ids:
            frame_bgr, frame_idx_raw, ts_ms_raw = frames_by_cam[cid]
            fi = int(frame_idx_raw)
            ts = int(ts_ms_raw)
            self._last_frame_idx_by_cam[cid] = max(self._last_frame_idx_by_cam.get(cid, 0), fi)
            phase = self._cam_detect_phase.get(cid, 0) if self._stagger_detect else 0
            eligible_det = (frame_bgr is not None or precomputed_allow is not None) and (
                fi + phase
            ) % stride == 0
            did_det = (
                eligible_det
                and frame_bgr is not None
                and (motion_allow is None or cid in motion_allow)
            )
            if eligible_det and not did_det:
                self._motion_skipped_by_cam[cid] = self._motion_skipped_by_cam.get(cid, 0) + 1
            cam_indices.append(self._rust_cam_index[cid])
            frame_indices.append(fi)
            ts_ms_list.append(ts)
            clip_times.append(
                float(clip_time_by_cam[cid])
                if (clip_time_by_cam is not None and cid in clip_time_by_cam)
                else float(ts) / 1000.0
            )
            did_detect_flags.append(did_det)
            if did_det:
                det_slot_for_cam.append(len(det_frames))
                det_frames.append(frame_bgr)
                did_detect_by_cam[cid] = True
                if (fi + phase) % self._reid_extract_stride == 0:
                    any_reid_tick = True
            else:
                det_slot_for_cam.append(-1)

        if det_frames:
            self._detector_runs += 1
            packed_fn = getattr(self.detector, "predict_batch_packed", None)
            if callable(packed_fn):
                det_boxes, det_classes, det_offsets = (
                    packed_fn(det_frames, ready_event=ready_event)
                    if ready_event is not None
                    else packed_fn(det_frames)
                )
            else:
                dets_batch = (
                    self.detector.predict_batch(det_frames, ready_event=ready_event)
                    if ready_event is not None
                    else self.detector.predict_batch(det_frames)
                )
                det_boxes, det_classes, det_offsets = pack_detection_batches(dets_batch)
        else:
            det_boxes = np.empty((0, 5), dtype=np.float32)
            det_classes = np.empty((0,), dtype=np.int64)
            det_offsets = [0]

        build_overlay = self._should_build_overlay(cam_ids)
        need_reid = bool(any_reid_tick and self.reid_embedder is not None)
        packed_arr_fn = getattr(self._rust_engine, "step_batch_packed_arrays", None)
        ov_i64: np.ndarray | None = None
        ov_f32: np.ndarray | None = None
        ov_usable: np.ndarray | None = None
        ov_off: Sequence[int] | None = None
        if callable(packed_arr_fn):
            n_tracks_list, ov_i64, ov_f32, ov_usable, ov_off, flows_all, viols_all, reid_all = (
                packed_arr_fn(
                    cam_indices=cam_indices,
                    frame_indices=frame_indices,
                    ts_ms_list=ts_ms_list,
                    clip_times=clip_times,
                    did_detect=did_detect_flags,
                    det_slot_for_cam=det_slot_for_cam,
                    detect_stride=stride,
                    analytics_on_detect_only=self._analytics_on_detect_only,
                    need_reid=need_reid,
                    build_overlay=build_overlay,
                    det_boxes=det_boxes,
                    det_classes=det_classes,
                    det_offsets=det_offsets,
                )
            )
            cam_rows: list[tuple[int, list[Any], list[Any], list[Any], Any]] = [
                (
                    int(n_tracks_list[idx]),
                    [],
                    flows_all[idx],
                    viols_all[idx],
                    reid_all[idx],
                )
                for idx in range(len(cam_ids))
            ]
        else:
            cam_rows = self._rust_engine.step_batch_packed(
                cam_indices=cam_indices,
                frame_indices=frame_indices,
                ts_ms_list=ts_ms_list,
                clip_times=clip_times,
                did_detect=did_detect_flags,
                det_slot_for_cam=det_slot_for_cam,
                detect_stride=stride,
                analytics_on_detect_only=self._analytics_on_detect_only,
                need_reid=need_reid,
                build_overlay=build_overlay,
                det_boxes=det_boxes,
                det_classes=det_classes,
                det_offsets=det_offsets,
            )

        per_cam_n_tracks: dict[str, int] = {}
        per_cam_tracks: dict[str, list[TrackState]] = {}
        per_cam_plates: dict[str, dict[int, TrackPlateState]] = {}
        per_cam_analytics: dict[str, AnalyticsFrameResult] = {}
        ov_rows_by_cam: dict[str, list[Any]] = {}
        ov_slice_by_cam: dict[str, tuple[int, int]] = {}
        rust_batch_flows: list[FlowCountEvent] = []
        rust_batch_viols: list[ViolationEvent] = []
        rust_batch_tel_snaps: list[TelemetrySnapshot] = []

        for idx, (cid, fi, ts, (n_tracks, ov_rows, raw_flows, raw_viols, reid_rows)) in enumerate(
            zip(cam_ids, frame_indices, ts_ms_list, cam_rows, strict=True)
        ):
            per_cam_n_tracks[cid] = int(n_tracks)
            per_cam_plates[cid] = {}
            ov_rows_by_cam[cid] = ov_rows
            if ov_off is not None:
                ov_slice_by_cam[cid] = (int(ov_off[idx]), int(ov_off[idx + 1]))

            new_flows: list[FlowCountEvent] = []
            if raw_flows:
                for line_id, direction, tid, cls_i, e_fi, e_ts, foot_xy in raw_flows:
                    cls_id_typed: CanonicalClassId = int(cls_i)  # type: ignore[assignment]
                    cls_name_str = (
                        CANONICAL_CLASSES[cls_id_typed]
                        if 0 <= cls_id_typed < len(CANONICAL_CLASSES)
                        else str(cls_id_typed)
                    )
                    cls_name: CanonicalClassName = cls_name_str  # type: ignore[assignment]
                    new_flows.append(
                        FlowCountEvent.model_construct(
                            camera_id=cid,
                            line_id=line_id,
                            direction=direction,
                            track_id=int(tid),
                            class_id=cls_id_typed,
                            class_name=cls_name,
                            frame_idx=int(e_fi),
                            ts_ms=int(e_ts),
                            footpoint_px=(float(foot_xy[0]), float(foot_xy[1])),
                        )
                    )
                raw_totals = self._rust_engine.flow_totals(self._rust_cam_index[cid])
                self._flows_dirty = True
                self._latest_flows[cid] = {
                    lid: {
                        direction: {
                            (
                                CANONICAL_CLASSES[int(c_int)]
                                if 0 <= int(c_int) < len(CANONICAL_CLASSES)
                                else str(c_int)
                            ): int(cnt)
                            for c_int, cnt in cls_map.items()
                        }
                        for direction, cls_map in dir_map.items()
                    }
                    for lid, dir_map in raw_totals.items()
                }
            elif cid not in self._latest_flows:
                self._flows_dirty = True
                self._latest_flows[cid] = self._analytics[cid].line_counter.totals_snapshot()

            new_viols: list[ViolationEvent] = []
            if raw_viols:
                for (
                    ev_id,
                    vtype,
                    rule_id,
                    tid,
                    cls_i,
                    spd_kmh,
                    w_xy,
                    xyxy,
                    e_fi,
                    e_ts,
                    ev_json,
                ) in raw_viols:
                    cls_id_v: CanonicalClassId = int(cls_i)  # type: ignore[assignment]
                    cls_name_v_str = (
                        CANONICAL_CLASSES[cls_id_v]
                        if 0 <= cls_id_v < len(CANONICAL_CLASSES)
                        else str(cls_id_v)
                    )
                    cls_name_v: CanonicalClassName = cls_name_v_str  # type: ignore[assignment]
                    vtype_t: ViolationType = vtype
                    new_viols.append(
                        ViolationEvent.model_construct(
                            event_id=ev_id,
                            camera_id=cid,
                            track_id=int(tid),
                            violation_type=vtype_t,
                            rule_id=rule_id,
                            class_id=cls_id_v,
                            class_name=cls_name_v,
                            plate_text=None,
                            speed_kmh=spd_kmh,
                            world_xy_m=w_xy,
                            bbox_xyxy=xyxy,
                            frame_idx=int(e_fi),
                            ts_ms=int(e_ts),
                            evidence=json.loads(ev_json) if ev_json else {},
                        )
                    )
                self._total_violations_by_cam[cid] = self._total_violations_by_cam.get(
                    cid, 0
                ) + len(new_viols)

            rust_speeds: dict[int, SpeedSample] = {}
            if need_reid and reid_rows is not None:
                per_cam_tracks[cid] = [
                    _fast_track_state(r[0], fi, ts, r[1], r[2], r[3], r[4], r[5]) for r in reid_rows
                ]
                ana_engine = self._analytics.get(cid)
                if ana_engine is not None and reid_rows:
                    ov_world_by_tid: dict[int, tuple[tuple[float, float], bool]] = {}
                    if (
                        ov_i64 is not None
                        and ov_f32 is not None
                        and ov_usable is not None
                        and cid in ov_slice_by_cam
                    ):
                        s_ov_w, e_ov_w = ov_slice_by_cam[cid]
                        if s_ov_w < e_ov_w:
                            tids_arr = ov_i64[s_ov_w:e_ov_w, 0].tolist()
                            w_arr = ov_f32[s_ov_w:e_ov_w, 2:4].tolist()
                            u_arr = ov_usable[s_ov_w:e_ov_w].tolist()
                            for tid_ov, w_ov, u_ov in zip(tids_arr, w_arr, u_arr, strict=True):
                                ov_world_by_tid[int(tid_ov)] = (
                                    (float(w_ov[0]), float(w_ov[1])),
                                    bool(u_ov),
                                )
                    for r in reid_rows:
                        tid_i = int(r[0])
                        cached_w = ov_world_by_tid.get(tid_i)
                        if cached_w is not None:
                            w_xy_c, w_usable_c = cached_w
                            rust_speeds[tid_i] = SpeedSample.model_construct(
                                track_id=tid_i,
                                frame_idx=fi,
                                ts_ms=ts,
                                world_xy_m=(w_xy_c if w_usable_c else None),
                                meters_per_pixel=1.0,
                                in_speed_roi=w_usable_c,
                                speed_kmh=None,
                                rejected_reason=(None if w_usable_c else "out_of_world_bounds"),
                            )
                            continue
                        x1, _y1, x2, y2 = r[1]
                        foot_u = 0.5 * (float(x1) + float(x2))
                        foot_v = float(y2)
                        w_xy_p, sigma_p, in_roi_p, rej_p = ana_engine.projector.evaluate_point(
                            foot_u, foot_v
                        )
                        rust_speeds[tid_i] = SpeedSample.model_construct(
                            track_id=tid_i,
                            frame_idx=fi,
                            ts_ms=ts,
                            world_xy_m=(w_xy_p if rej_p is None else None),
                            meters_per_pixel=sigma_p,
                            in_speed_roi=in_roi_p,
                            speed_kmh=None,
                            rejected_reason=rej_p,
                        )

            analytics = AnalyticsFrameResult.model_construct(
                camera_id=cid,
                frame_idx=fi,
                ts_ms=ts,
                speeds=rust_speeds,
                new_flow_events=new_flows,
                new_violations=new_viols,
                plate_updates=[],
                flow_totals=self._latest_flows[cid],
                active_fsm_states={},
            )
            self._last_analytics_by_cam[cid] = analytics
            per_cam_analytics[cid] = analytics

            if self.store is not None:
                if new_flows:
                    rust_batch_flows.extend(new_flows)
                if new_viols:
                    rust_batch_viols.extend(new_viols)
            elif self._external_mtmc_callback is not None and (new_flows or new_viols):
                with self._ext_event_lock:
                    if new_flows:
                        self._pending_ext_flows.extend(new_flows)
                    if new_viols:
                        self._pending_ext_violations.extend(new_viols)

        batch_num = self._batches_processed + 1
        if need_reid and per_cam_tracks:
            if self._async_reid and self._reid_thread is not None:
                reid_job = _ReidBatchJob(
                    frames_by_cam=self._async_reid_job_frames(
                        frames_by_cam, per_cam_tracks, did_detect_by_cam, ready_event
                    ),
                    per_cam_tracks=per_cam_tracks,
                    per_cam_plates={c: {} for c in per_cam_tracks},
                    per_cam_analytics={c: per_cam_analytics[c] for c in per_cam_tracks},
                    did_detect_by_cam=dict(did_detect_by_cam),
                    batch_num=batch_num,
                    ready_event=ready_event,
                )
                with self._reid_lock:
                    self._pending_reid_job = reid_job
                self._reid_event.set()
            else:
                self._run_reid_mtmc_step(
                    frames_by_cam,
                    per_cam_tracks,
                    per_cam_plates,
                    per_cam_analytics,
                    did_detect_by_cam,
                    batch_num=batch_num,
                    ready_event=ready_event,
                )

        now_wall = time.perf_counter()
        _, p95_ms, agg_fps = self._record_batch_timing(now_wall, t0, len(cam_ids))
        fps_per_cam = agg_fps / max(1, len(cam_ids))
        merged_flows = self._get_merged_flows()
        last_cid = cam_ids[-1]
        out: dict[str, tuple[AnalyticsFrameResult, TelemetrySnapshot]] = {}
        overlay_cams: dict[str, Any] = {}

        for cid, fi, clip_t in zip(cam_ids, frame_indices, clip_times, strict=True):
            n_tracks = per_cam_n_tracks[cid]
            analytics = per_cam_analytics[cid]
            if build_overlay:
                with self._global_id_lock:
                    gids_snap = dict(self._track_global_ids.get(cid, {}))
                wh = self._frame_wh[cid]
                if ov_i64 is not None and ov_f32 is not None and cid in ov_slice_by_cam:
                    s_ov, e_ov = ov_slice_by_cam[cid]
                    if s_ov == e_ov:
                        ov_tracks = []
                    else:
                        ov_tracks = [
                            [
                                int(i_row[0]),
                                int(i_row[1]),
                                int(i_row[2]),
                                int(i_row[3]),
                                int(i_row[4]),
                                int(i_row[5]),
                                gids_snap.get(int(i_row[0])),
                                int(i_row[6]) if int(i_row[6]) >= 0 else None,
                                float(int(f_row[0])),
                                float(int(f_row[1])),
                            ]
                            for i_row, f_row in zip(
                                ov_i64[s_ov:e_ov].tolist(),
                                ov_f32[s_ov:e_ov].tolist(),
                                strict=True,
                            )
                        ]
                else:
                    ov_tracks = [
                        [
                            r[0],
                            r[1],
                            r[2],
                            r[3],
                            r[4],
                            r[5],
                            gids_snap.get(r[0]),
                            r[6],
                            r[7],
                            r[8],
                        ]
                        for r in ov_rows_by_cam[cid]
                    ]
                ov_cam_entry = {
                    "w": wh[0],
                    "h": wh[1],
                    "clip_t": round(clip_t, 3),
                    "fps": round(fps_per_cam, 1),
                    "did_detect": bool(did_detect_by_cam.get(cid, False)),
                    "tracks": ov_tracks,
                    "lines": self._cam_lines_overlay.get(cid, []),
                }
                self._last_overlay_cam_by_cam[cid] = ov_cam_entry
                overlay_cams[cid] = ov_cam_entry

            is_tel_flush = (cid == last_cid) and (fi % self._profile.telemetry_interval_frames == 0)
            refresh_snap = (
                is_tel_flush
                or cid not in self._last_snap_by_cam
                or (self._multi_hub is None and not self._analytics_on_detect_only)
                or (self._multi_hub is not None and (self._batches_processed & 7) == 0)
            )
            if not refresh_snap:
                snap = self._last_snap_by_cam[cid]
            else:
                snap = TelemetrySnapshot(
                    ts_iso=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    profile_name=self._profile.profile_name,
                    backend=self._profile.backend,
                    camera_id=cid,
                    frame_idx=fi,
                    detector_runs=self._detector_runs,
                    motion_skipped_frames=self._motion_skipped_by_cam.get(cid, 0),
                    effective_fps=round(agg_fps, 2),
                    latency_p95_ms=round(p95_ms, 3),
                    active_tracks=n_tracks,
                    confirmed_plates=self._confirmed_plate_count(cid),
                    total_violations=self._total_violations_by_cam.get(cid, 0),
                    peak_vram_mb=round(_sample_vram_mb(), 2) if is_tel_flush else 0.0,
                    peak_rss_mb=round(_peak_rss_mb(), 2),
                )
                self._last_snap_by_cam[cid] = snap
            if self.store is not None and is_tel_flush:
                rust_batch_tel_snaps.append(snap)
            if self._multi_hub is not None and (fi % self._hud_publish_stride == 0):
                self._multi_hub.publish(
                    cid,
                    telemetry=snap,
                    flow_totals=merged_flows,
                    jpeg_bytes=None,
                    canvas_bgr=None,
                    publish_grid=False,
                )
            out[cid] = (analytics, snap)

        if self.store is not None:
            rec_batch_fn = getattr(self.store, "record_batch_events", None)
            if callable(rec_batch_fn):
                rec_batch_fn(
                    flow_events=rust_batch_flows,
                    violations=rust_batch_viols,
                    telemetry_snaps=rust_batch_tel_snaps,
                )
            else:
                if rust_batch_flows:
                    self.store.record_flow_events(rust_batch_flows)
                if rust_batch_viols:
                    self.store.record_violations(rust_batch_viols)
                for t_snap in rust_batch_tel_snaps:
                    self.store.record_telemetry(t_snap)

        if build_overlay and overlay_cams:
            last_snap = out[last_cid][1]
            if not self._last_tel_dump or (
                ((self._batches_processed - 1) & 7) == 0
                and getattr(self, "_last_tel_snap", None) is not last_snap
            ):
                self._last_tel_dump = last_snap.model_dump()
                self._last_tel_snap = last_snap
            ov_payload = {
                "batch": self._batches_processed,
                "telemetry": self._last_tel_dump,
                "flow_totals": merged_flows,
                "cameras": overlay_cams,
            }
            if self._multi_hub is not None:
                self._multi_hub.publish_overlay(ov_payload)
            if self._overlay_callback is not None:
                with contextlib.suppress(Exception):
                    self._overlay_callback(
                        {
                            **ov_payload,
                            "shard_agg_fps": round(agg_fps, 2),
                            "shard_p95_ms": round(p95_ms, 2),
                            "shard_active_tracks": sum(per_cam_n_tracks.values()),
                        }
                    )
        return out

    def close(self) -> dict[str, Any]:
        """Flush async HUD/Re-ID + async LPR workers + pending MTMC tracklets and return summary."""
        if self._hud_thread is not None:
            self._hud_stop.set()
            self._hud_event.set()
            self._hud_thread.join(timeout=2.0)
            self._hud_thread = None

        if self._reid_thread is not None:
            self._reid_stop.set()
            self._reid_event.set()
            self._reid_thread.join(timeout=2.0)
            self._reid_thread = None

        for cid, worker in self._async_workers.items():
            worker.wait_idle(timeout_sec=1.5)
            final_states = worker.latest_states()
            self._latest_plate_states[cid] = dict(final_states)
            with self._plate_state_lock:
                for tid, st in final_states.items():
                    tid_int = int(tid)
                    pkey = (cid, tid_int)
                    prev_st = self._last_known_plate_states.get(pkey)
                    if prev_st is None or st.status == "CONFIRMED" or prev_st.status != "CONFIRMED":
                        self._last_known_plate_states[pkey] = st
                    if st.status == "CONFIRMED" and st.plate_text:
                        self._confirmed_plates[cid].add(tid_int)
            if self.store is not None and final_states:
                self.store.upsert_confirmed_plates(
                    cid, final_states, frame_idx=self._last_frame_idx_by_cam.get(cid, 0)
                )
            worker.close()

        if self.associator is not None or self._external_mtmc_callback is not None:
            final_by_uid: dict[str, TrackletObservation] = dict(self._pending_mtmc_obs)
            self._pending_mtmc_obs.clear()
            for cid, tid in list(self._track_start_ms):
                obs = self._build_observation(
                    cid, tid, plate_states=self._latest_plate_states.get(cid, {})
                )
                if obs is not None:
                    final_by_uid[obs.uid] = obs
            self._sync_mtmc_observations(list(final_by_uid.values()), flush_store=True)
        self._last_known_plate_states.clear()

        warm = (
            self._batch_latencies_ms[10:]
            if len(self._batch_latencies_ms) > 10
            else self._batch_latencies_ms
        )
        mean_ms = float(np.mean(warm)) if warm else 0.0
        p95_ms = float(np.percentile(warm, 95)) if warm else 0.0
        n_streams = len(self._trackers)
        avg_streams = (
            self._total_frames_processed / self._batches_processed
            if self._batches_processed > 0
            else float(n_streams)
        )
        with self._plate_state_lock:
            confirmed_by_cam = {cid: len(s) for cid, s in self._confirmed_plates.items()}
        return {
            "profile_name": self._profile.profile_name,
            "backend": self._profile.backend,
            "streams": n_streams,
            "batches_processed": self._batches_processed,
            "total_frames_processed": self._total_frames_processed,
            "aggregate_fps": round((1000.0 * avg_streams) / mean_ms, 2) if mean_ms > 0.0 else 0.0,
            "per_stream_fps": round(1000.0 / mean_ms, 2) if mean_ms > 0.0 else 0.0,
            "batch_mean_ms": round(mean_ms, 3),
            "batch_p95_ms": round(p95_ms, 3),
            "confirmed_plates_by_cam": confirmed_by_cam,
            "total_global_tracks": len(self._global_tracks_seen),
            "total_plate_anomalies": len(self.associator.anomalies) if self.associator else 0,
            "async_lpr_errors": {
                cid: str(w.last_error) if w.last_error else None
                for cid, w in self._async_workers.items()
            },
            "peak_vram_mb": round(_sample_vram_mb(), 2),
            "peak_rss_mb": round(_peak_rss_mb(), 2),
        }


def run_multicam_edge_pipeline(
    profile: MultiCamProfileConfig,
    *,
    max_frames: int | None = None,
    store: SQLiteEventStore | None = None,
    multi_hub: MultiCamFrameHub | None = None,
    encode_hud_jpeg: bool = True,
    hud_publish_stride: int = 1,
    skip_hud_when_idle: bool = False,
    async_hud: bool = True,
    async_reid: bool = True,
    loop_sources: bool = False,
    prefetch_ingest: bool = False,
    drop_oldest_ingest: bool = False,
    realtime_clock: bool = False,
    shared_nvdec: bool = False,
    shared_cpu_ffmpeg: bool = False,
    zero_copy_nvdec: bool = False,
    hwaccel: Literal["none", "auto", "vaapi", "qsv"] | None = None,
    vaapi_device: str = "/dev/dri/renderD128",
    skip_frame_noref: bool = False,
    decode_fps: float | None = None,
    use_gpu_motion_gate: bool = False,
    use_cpu_motion_gate: bool = False,
    reid_extract_stride: int | None = None,
    stagger_detect: bool = False,
    analytics_on_detect_only: bool = False,
    pace_fps: float | None = None,
    rust_num_threads: int | None = None,
    overlay_callback: Callable[[dict[str, Any]], None] | None = None,
    external_mtmc_callback: Callable[[dict[str, Any]], None] | None = None,
    disable_local_store: bool = False,
    stop_event: Any | None = None,
    logger: StructuredLogger | None = None,
) -> dict[str, Any]:
    """Execute MultiCamEdgeOrchestrator across all configured streams simultaneously."""
    from traffic_vn.runtime.ingest import (
        SharedCpuMultiSource,
        SharedNvdecMultiSource,
        create_video_source,
    )

    if profile.backend in {"openvino_cpu", "onnx_cpu"}:
        with contextlib.suppress(Exception):
            cv2.setNumThreads(1)
        existing_ff_opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")
        opts_tokens = [
            tok for tok in existing_ff_opts.split("|") if tok and not tok.startswith("threads;")
        ]
        opts_tokens.append("threads;1")
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "|".join(opts_tokens)

    log = logger or get_logger("multicam_runner")
    eff_hwaccel: Literal["none", "auto", "vaapi", "qsv"] = (
        hwaccel
        if hwaccel is not None
        else (
            "vaapi"
            if profile.ingest_kind == "ffmpeg_vaapi"
            else ("qsv" if profile.ingest_kind == "ffmpeg_qsv" else "none")
        )
    )
    owns_store = store is None and not disable_local_store
    active_store: SQLiteEventStore | None = None if disable_local_store else store
    sources: dict[str, Any] = {}
    shared_src: Any = None
    orch: MultiCamEdgeOrchestrator | None = None
    orch_closed = False
    prefetch_stop = threading.Event()
    prefetch_threads: list[threading.Thread] = []
    prefetch_queues: dict[str, queue.Queue[Any]] = {}
    camera_reader_errors: dict[str, Exception] = {}

    t_wall0 = time.perf_counter()
    eff_drop_oldest = bool(drop_oldest_ingest or realtime_clock)
    prefetch_queue_depth = 1 if eff_drop_oldest else 2
    use_cuda_scale = (
        profile.ingest_kind == "nvdec"
        and profile.target_width is not None
        and profile.target_height is not None
    )
    try:
        if zero_copy_nvdec and not encode_hud_jpeg and profile.backend in {"trt_fp16", "trt_int8"}:
            try:
                from traffic_vn.runtime.nvdec_zero_copy import (
                    ZeroCopyNvdecMultiSource,
                    is_pynvvideocodec_available,
                )

                if is_pynvvideocodec_available():
                    shared_src = ZeroCopyNvdecMultiSource(
                        [(s.camera_id, s.source_uri) for s in profile.streams],
                        target_width=int(profile.target_width or 832),
                        target_height=int(profile.target_height or 480),
                        loop_sources=loop_sources,
                        ring_slots=_zero_copy_ring_slots(prefetch_queue_depth),
                        logger=getattr(log, "sdk_logger", None),
                    )
                    wh_by_cam = shared_src.width_by_cam
                    fps_by_cam = shared_src.fps_by_cam
                else:
                    log.warning(
                        "PyNvVideoCodec/CUDA unavailable; falling back from zero_copy_nvdec"
                    )
            except Exception as exc:
                log.warning(f"ZeroCopyNvdecMultiSource failed ({exc}); falling back cleanly")
                shared_src = None

        if shared_src is None and shared_nvdec:
            shared_src = SharedNvdecMultiSource(
                [(s.camera_id, s.source_uri) for s in profile.streams],
                target_width=int(profile.target_width or 832),
                target_height=int(profile.target_height or 480),
                loop_sources=loop_sources,
                logger=log,
            )
            wh_by_cam = shared_src.width_by_cam
            fps_by_cam = shared_src.fps_by_cam
        elif (
            shared_src is None
            and not loop_sources
            and (
                shared_cpu_ffmpeg
                or profile.ingest_kind in {"ffmpeg_cpu", "ffmpeg_vaapi", "ffmpeg_qsv"}
            )
        ):
            shared_src = SharedCpuMultiSource(
                [(s.camera_id, s.source_uri) for s in profile.streams],
                target_width=int(profile.target_width or 640),
                target_height=int(profile.target_height or 384),
                skip_frame_noref=skip_frame_noref,
                hwaccel=eff_hwaccel,
                vaapi_device=vaapi_device,
                decode_fps=decode_fps,
                logger=log,
            )
            wh_by_cam = shared_src.width_by_cam
            fps_by_cam = shared_src.fps_by_cam
        elif shared_src is None:
            for s in profile.streams:
                sources[s.camera_id] = create_video_source(
                    s.source_uri,
                    ingest_kind=profile.ingest_kind,
                    target_width=profile.target_width,
                    target_height=profile.target_height,
                    cam_id=s.camera_id,
                    cuda_scale=use_cuda_scale,
                    hwaccel=eff_hwaccel,
                    vaapi_device=vaapi_device,
                    skip_frame_noref=skip_frame_noref,
                    decode_fps=decode_fps,
                    logger=log,
                )
            wh_by_cam = {cid: (src.width, src.height) for cid, src in sources.items()}
            fps_by_cam = {cid: src.fps for cid, src in sources.items()}
        if active_store is None and not disable_local_store:
            active_store = SQLiteEventStore(profile.db_path)
        resolved_reid_stride = (
            max(1, int(reid_extract_stride))
            if reid_extract_stride is not None
            else (
                max(profile.detect_stride, profile.reid_sync_interval_frames)
                if profile.detect_stride >= 3
                else (
                    max(
                        profile.detect_stride,
                        min(6, max(1, profile.reid_sync_interval_frames // 2)),
                    )
                    if profile.detect_stride > 1
                    else 1
                )
            )
        )
        orch = MultiCamEdgeOrchestrator(
            profile,
            frame_wh_by_cam=wh_by_cam,
            fps_by_cam=fps_by_cam,
            store=active_store,
            multi_hub=multi_hub,
            encode_hud_jpeg=encode_hud_jpeg,
            hud_publish_stride=hud_publish_stride,
            skip_hud_when_idle=skip_hud_when_idle,
            async_hud=async_hud,
            async_reid=async_reid,
            reid_extract_stride=resolved_reid_stride,
            stagger_detect=stagger_detect,
            analytics_on_detect_only=analytics_on_detect_only,
            overlay_callback=overlay_callback,
            external_mtmc_callback=external_mtmc_callback,
            use_gpu_motion_gate=use_gpu_motion_gate,
            use_cpu_motion_gate=use_cpu_motion_gate,
            rust_num_threads=rust_num_threads,
            logger=log,
        )

        frame_count = 0
        pace_interval = (
            (1.0 / float(pace_fps)) if (pace_fps is not None and pace_fps > 0.0) else 0.0
        )
        next_tick = time.perf_counter()

        def _pace_frame() -> None:
            nonlocal next_tick
            if pace_interval <= 0.0:
                return
            next_tick += pace_interval
            now = time.perf_counter()
            sleep_s = next_tick - now
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            elif sleep_s < -0.25:
                next_tick = now

        def _stopped() -> bool:
            return bool(stop_event is not None and stop_event.is_set())

        if shared_src is not None:
            shared_q: queue.Queue[Any] = queue.Queue(maxsize=prefetch_queue_depth)
            prefetch_queues["__shared__"] = shared_q

            def _put_shared(item: Any) -> bool:
                if eff_drop_oldest and item is not None:
                    try:
                        shared_q.put_nowait(item)
                        return True
                    except queue.Full:
                        with contextlib.suppress(queue.Empty):
                            shared_q.get_nowait()
                        with contextlib.suppress(queue.Full):
                            shared_q.put_nowait(item)
                        return True
                while not prefetch_stop.is_set() and not _stopped():
                    try:
                        shared_q.put(item, timeout=0.05)
                        return True
                    except queue.Full:
                        continue
                return False

            fps_vals = sorted(
                float(v) for v in shared_src.fps_by_cam.values() if 0.05 <= float(v) <= 120.0
            )
            pace_src_fps = fps_vals[len(fps_vals) // 2] if fps_vals else 30.0
            stride_cfg = max(1, int(profile.detect_stride))
            is_zc_src = bool(getattr(shared_src, "is_cuda_zero_copy", False))
            is_cpu_shared = isinstance(shared_src, SharedCpuMultiSource)
            skip_unused_clone = (
                is_zc_src
                and stride_cfg > 1
                and not encode_hud_jpeg
                and not profile.enable_lpr
                and not use_gpu_motion_gate
            )
            lazy_cpu_nv12 = is_cpu_shared and not encode_hud_jpeg and not profile.enable_lpr
            cam_phases = dict(getattr(orch, "_cam_detect_phase", {})) if stagger_detect else {}
            shared_cam_ids = [s.camera_id for s in profile.streams]
            reader_errors: list[Exception] = []

            def _shared_reader() -> None:
                read_t0 = time.perf_counter()
                b_idx = 0
                try:
                    while not prefetch_stop.is_set() and not _stopped():
                        if realtime_clock and b_idx > 0:
                            target_w = read_t0 + (float(b_idx) / pace_src_fps)
                            wait_s = target_w - time.perf_counter()
                            if wait_s > 0.001 and prefetch_stop.wait(timeout=wait_s):
                                return
                            elif wait_s < -0.25:
                                read_t0 = time.perf_counter() - (float(b_idx) / pace_src_fps)
                        motion_allow_tick: set[str] | None = None
                        if lazy_cpu_nv12:
                            res_tick = shared_src.read_tick_with_clip()
                            if res_tick is None:
                                _put_shared(None)
                                return
                            tick, clip_d = res_tick
                            if orch._cpu_motion_gate is not None:
                                decs = orch._cpu_motion_gate.evaluate_batch_luma(tick.luma_planes())
                                motion_allow_tick = {
                                    cid
                                    for cid, d in zip(shared_cam_ids, decs, strict=True)
                                    if d.should_run_detector
                                }
                            active_idxs = [
                                k
                                for k, cid in enumerate(shared_cam_ids)
                                if (motion_allow_tick is None or cid in motion_allow_tick)
                                and (
                                    stride_cfg == 1
                                    or (b_idx + cam_phases.get(cid, 0)) % stride_cfg == 0
                                )
                            ]
                            frames_d: dict[str, Any] = {cid: None for cid in shared_cam_ids}
                            if active_idxs:
                                active_bgrs = tick.extract_bgr(active_idxs)
                                for pos, k in enumerate(active_idxs):
                                    frames_d[shared_cam_ids[k]] = active_bgrs[pos]
                            ready_ev = None
                        else:
                            if skip_unused_clone:
                                active_cids = {
                                    cid
                                    for cid in shared_cam_ids
                                    if (b_idx + cam_phases.get(cid, 0)) % stride_cfg == 0
                                }
                                res = shared_src.read_batch(clone_cids=active_cids)
                            else:
                                res = shared_src.read_batch()
                            if res is None:
                                _put_shared(None)
                                return
                            frames_d, clip_d = res
                            ready_ev = getattr(shared_src, "last_ready_event", None)
                            if is_zc_src and eff_drop_oldest:
                                # A drop-oldest `put` never blocks, so the reader can lap a ring
                                # of any size while the consumer is still on an older batch.
                                frames_d = _own_cuda_frames(frames_d, ready_ev)
                                ready_ev = None
                        cur_bi = b_idx
                        b_idx += 1
                        if not _put_shared((frames_d, clip_d, cur_bi, ready_ev, motion_allow_tick)):
                            return
                except Exception as exc:
                    # Hand the failure to the consumer: a bare sentinel would look like clean EOF.
                    if not prefetch_stop.is_set() and not _stopped():
                        log.error(f"Shared ingest reader failed: {type(exc).__name__}: {exc}")
                        reader_errors.append(exc)
                    _put_shared(None)

            th = threading.Thread(target=_shared_reader, name="shared-nvdec-ingest", daemon=True)
            th.start()
            prefetch_threads.append(th)

            while not _stopped() and (max_frames is None or frame_count < max_frames):
                item = None
                while not _stopped():
                    try:
                        item = shared_q.get(timeout=0.2)
                        break
                    except queue.Empty:
                        continue
                if _stopped():
                    break
                if item is None:
                    if reader_errors:
                        raise reader_errors[0]
                    break
                frames_dict, shared_clip_t, batch_fi, ready_ev, motion_allow_tick = item
                ts_ms = (
                    round((time.perf_counter() - t_wall0) * 1000.0)
                    if realtime_clock
                    else round(frame_count * 1000.0 / pace_src_fps)
                )
                shared_batch = {cid: (fr, batch_fi, ts_ms) for cid, fr in frames_dict.items()}
                if motion_allow_tick is not None and hasattr(orch, "set_motion_allow"):
                    orch.set_motion_allow(motion_allow_tick)
                if ready_ev is not None and hasattr(orch, "set_ready_event"):
                    orch.set_ready_event(ready_ev)
                if hasattr(orch, "set_clip_times"):
                    orch.set_clip_times(shared_clip_t)
                orch.process_batch(shared_batch)
                _pace_frame()
                frame_count += 1
        elif prefetch_ingest:

            def _put_item(q: queue.Queue[Any], item: Any) -> bool:
                if eff_drop_oldest and item is not None:
                    try:
                        q.put_nowait(item)
                        return True
                    except queue.Full:
                        with contextlib.suppress(queue.Empty):
                            q.get_nowait()
                        with contextlib.suppress(queue.Full):
                            q.put_nowait(item)
                        return True
                while not prefetch_stop.is_set() and not _stopped():
                    try:
                        q.put(item, timeout=0.05)
                        return True
                    except queue.Full:
                        continue
                return False

            def _reader_loop(cid: str, spec_uri: str, q: queue.Queue[Any]) -> None:
                src_local = sources[cid]
                it_local = iter(src_local)
                cam_fps = max(1e-3, fps_by_cam[cid])
                clip_t0 = time.perf_counter()
                try:
                    while not prefetch_stop.is_set() and not _stopped():
                        try:
                            vf = next(it_local)
                        except StopIteration:
                            with contextlib.suppress(Exception):
                                src_local.close()
                            if not loop_sources or prefetch_stop.is_set() or _stopped():
                                _put_item(q, None)
                                return
                            src_local = create_video_source(
                                spec_uri,
                                ingest_kind=profile.ingest_kind,
                                target_width=profile.target_width,
                                target_height=profile.target_height,
                                cam_id=cid,
                                cuda_scale=use_cuda_scale,
                                hwaccel=eff_hwaccel,
                                vaapi_device=vaapi_device,
                                skip_frame_noref=skip_frame_noref,
                                decode_fps=decode_fps,
                                logger=log,
                            )
                            sources[cid] = src_local
                            it_local = iter(src_local)
                            clip_t0 = time.perf_counter()
                            try:
                                vf = next(it_local)
                            except StopIteration:
                                with contextlib.suppress(Exception):
                                    src_local.close()
                                _put_item(q, None)
                                return
                        if realtime_clock:
                            target_wall = clip_t0 + (float(vf.frame_idx) / cam_fps)
                            wait_s = target_wall - time.perf_counter()
                            if wait_s > 0.001 and prefetch_stop.wait(timeout=wait_s):
                                return
                        if not _put_item(q, vf):
                            return
                except Exception as exc:
                    # Hand the failure to the consumer: a bare sentinel would look like clean EOF.
                    if not prefetch_stop.is_set() and not _stopped():
                        log.error(f"Ingest reader for {cid} failed: {type(exc).__name__}: {exc}")
                        camera_reader_errors[cid] = exc
                    _put_item(q, None)

            spec_uri_by_cam = {s.camera_id: s.source_uri for s in profile.streams}
            active_cams = list(sources.keys())
            for cid in active_cams:
                q: queue.Queue[Any] = queue.Queue(maxsize=prefetch_queue_depth)
                prefetch_queues[cid] = q
                th = threading.Thread(
                    target=_reader_loop,
                    args=(cid, spec_uri_by_cam[cid], q),
                    name=f"ingest-{cid}",
                    daemon=True,
                )
                th.start()
                prefetch_threads.append(th)

            last_raw_fi: dict[str, int] = {}
            last_mono_fi: dict[str, int] = {}
            while (
                active_cams and not _stopped() and (max_frames is None or frame_count < max_frames)
            ):
                batch: dict[str, tuple[np.ndarray, int, int]] = {}
                clip_time_by_cam: dict[str, float] = {}
                still_active: list[str] = []
                vf_by_cam: dict[str, Any] = {}
                pending_cids: list[str] = []
                for cid in active_cams:
                    try:
                        vf_by_cam[cid] = prefetch_queues[cid].get_nowait()
                    except queue.Empty:
                        pending_cids.append(cid)
                wait_deadline = time.perf_counter() + 0.2
                for cid in pending_cids:
                    while not _stopped():
                        rem = max(0.005, wait_deadline - time.perf_counter())
                        try:
                            vf_by_cam[cid] = prefetch_queues[cid].get(timeout=rem)
                            break
                        except queue.Empty:
                            if time.perf_counter() >= wait_deadline:
                                wait_deadline = time.perf_counter() + 0.2
                            continue
                if _stopped():
                    break
                for cid in active_cams:
                    vf = vf_by_cam.get(cid)
                    if vf is None:
                        continue
                    still_active.append(cid)
                    raw_fi = int(vf.frame_idx)
                    if cid in last_raw_fi and raw_fi > last_raw_fi[cid]:
                        fi = last_mono_fi[cid] + (raw_fi - last_raw_fi[cid])
                    elif cid in last_mono_fi:
                        fi = last_mono_fi[cid] + 1
                    else:
                        fi = raw_fi
                    last_raw_fi[cid] = raw_fi
                    last_mono_fi[cid] = fi
                    ts_ms = (
                        round((time.perf_counter() - t_wall0) * 1000.0)
                        if realtime_clock
                        else round(fi * 1000.0 / max(1e-3, fps_by_cam[cid]))
                    )
                    clip_time_by_cam[cid] = float(raw_fi) / max(1e-3, fps_by_cam[cid])
                    batch[cid] = (vf.frame_bgr, fi, ts_ms)
                active_cams = still_active
                if not batch or _stopped():
                    break
                if hasattr(orch, "set_clip_times"):
                    orch.set_clip_times(clip_time_by_cam)
                orch.process_batch(batch)
                _pace_frame()
                frame_count += 1
            # A failed camera drops out on its own; the run fails only if none was left healthy.
            if sources and len(camera_reader_errors) == len(sources):
                raise next(iter(camera_reader_errors.values()))
        else:
            iters: dict[str, Iterator[Any]] = {cid: iter(src) for cid, src in sources.items()}
            while iters and (max_frames is None or frame_count < max_frames):
                batch = {}
                clip_time_by_cam = {}
                for cid in list(iters):
                    try:
                        vf = next(iters[cid])
                    except StopIteration:
                        if not loop_sources:
                            iters.pop(cid, None)
                            with contextlib.suppress(Exception):
                                sources[cid].close()
                            continue
                        with contextlib.suppress(Exception):
                            sources[cid].close()
                        spec = next(s for s in profile.streams if s.camera_id == cid)
                        sources[cid] = create_video_source(
                            spec.source_uri,
                            ingest_kind=profile.ingest_kind,
                            target_width=profile.target_width,
                            target_height=profile.target_height,
                            cam_id=cid,
                            cuda_scale=use_cuda_scale,
                            hwaccel=eff_hwaccel,
                            vaapi_device=vaapi_device,
                            skip_frame_noref=skip_frame_noref,
                            decode_fps=decode_fps,
                            logger=log,
                        )
                        iters[cid] = iter(sources[cid])
                        try:
                            vf = next(iters[cid])
                        except StopIteration:
                            iters.pop(cid, None)
                            with contextlib.suppress(Exception):
                                sources[cid].close()
                            continue
                    ts_ms = round(frame_count * 1000.0 / max(1e-3, fps_by_cam[cid]))
                    clip_time_by_cam[cid] = float(vf.frame_idx) / max(1e-3, fps_by_cam[cid])
                    batch[cid] = (vf.frame_bgr, frame_count, ts_ms)
                if not batch:
                    break
                if hasattr(orch, "set_clip_times"):
                    orch.set_clip_times(clip_time_by_cam)
                orch.process_batch(batch)
                _pace_frame()
                frame_count += 1
        summary = orch.close()
        orch_closed = True
    finally:
        prefetch_stop.set()
        if shared_src is not None:
            with contextlib.suppress(Exception):
                shared_src.close()
        for q in prefetch_queues.values():
            while not q.empty():
                with contextlib.suppress(queue.Empty):
                    q.get_nowait()
        for th in prefetch_threads:
            th.join(timeout=1.0)
        if orch is not None and not orch_closed:
            with contextlib.suppress(Exception):
                orch.close()
        for src in sources.values():
            with contextlib.suppress(Exception):
                src.close()
        if owns_store and active_store is not None:
            with contextlib.suppress(Exception):
                active_store.close()

    wall_sec = max(1e-6, time.perf_counter() - t_wall0)
    summary["wall_sec"] = round(wall_sec, 3)
    summary["wall_aggregate_fps"] = round(summary["total_frames_processed"] / wall_sec, 2)
    summary["failed_cameras"] = {
        cid: scrub_secrets(f"{type(exc).__name__}: {exc}")
        for cid, exc in sorted(camera_reader_errors.items())
    }
    return summary
