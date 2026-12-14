"""Live Multi-Camera Batched MTMC Orchestrator & Mosaic Grid FrameHub (zero torch imports)."""

from __future__ import annotations

import contextlib
import math
import queue
import resource
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from traffic_vn.analytics.homography import load_camera_config
from traffic_vn.analytics.pipeline import TrafficAnalyticsEngine
from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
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
    Detection,
    GlobalTrackLink,
    MultiCamProfileConfig,
    PerspectiveTrackerConfig,
    TelemetrySnapshot,
    TrackPlateState,
    TrackState,
)
from traffic_vn.tracking.perspective_tracker import PerspectiveCBIoUTracker

_VEHICLE_REID_CLASSES: frozenset[int] = frozenset({0, 1, 2, 3})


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

    frames_by_cam: dict[str, tuple[np.ndarray, int, int]]
    per_cam_tracks: dict[str, list[TrackState]]
    per_cam_plates: dict[str, dict[int, TrackPlateState]]
    per_cam_analytics: dict[str, AnalyticsFrameResult]
    did_detect_by_cam: dict[str, bool]
    batch_num: int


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
        for cid in camera_ids:
            self._hubs[str(cid)] = LiveFrameHub()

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
        detector: OnnxNanoDetector | None = None,
        lpd_runner: TensorRunner | None = None,
        ocr_runner: TensorRunner | None = None,
        reid_embedder: NanoReIDEmbedder | None = None,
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
        self._confirmed_plates: dict[str, set[int]] = {}
        self._latest_plate_states: dict[str, dict[int, TrackPlateState]] = {}
        self._last_known_plate_states: dict[tuple[str, int], TrackPlateState] = {}
        self._latest_flows: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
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
                conf_floor_by_class={0: 0.16, 1: 0.18, 2: 0.18, 3: 0.18, 4: 0.12, 5: 0.15},
                class_mode="canonical",
                traffic_postprocess=True,
                suppress_riders=False,
                logger=self._logger,
            )
            self.detector.warmup(1)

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
            self._fps_by_cam[cid] = fps
            self._trackers[cid] = PerspectiveCBIoUTracker(
                PerspectiveTrackerConfig(effective_fps=fps)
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
                            show_plates=True,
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

    def _sync_mtmc_observations(
        self,
        observations: Sequence[TrackletObservation],
        *,
        flush_store: bool = False,
    ) -> None:
        if self.associator is None:
            return
        if observations:
            links: list[GlobalTrackLink] = self.associator.associate_batch(observations)
            with self._global_id_lock:
                for lk in links:
                    self._track_global_ids.setdefault(lk.camera_id, {})[int(lk.track_id)] = (
                        lk.global_id
                    )
                    self._global_tracks_seen.add(lk.global_id)
            if links:
                self._pending_store_links.extend(links)
        if self.store is not None and (flush_store or len(self._pending_store_links) >= 64):
            if self._pending_store_links:
                self.store.upsert_global_track_links(self._pending_store_links)
                self._pending_store_links.clear()
            if len(self.associator.anomalies) > self._persisted_anomalies:
                new_anoms = self.associator.anomalies[self._persisted_anomalies :]
                self.store.record_plate_anomalies(new_anoms)
                self._persisted_anomalies = len(self.associator.anomalies)

    def _run_reid_mtmc_step(
        self,
        frames_by_cam: Mapping[str, tuple[np.ndarray, int, int]],
        per_cam_tracks: Mapping[str, list[TrackState]],
        per_cam_plates: Mapping[str, dict[int, TrackPlateState]],
        per_cam_analytics: Mapping[str, AnalyticsFrameResult],
        did_detect_by_cam: Mapping[str, bool],
        *,
        batch_num: int,
    ) -> None:
        """Update per-track observations, run batched Re-ID embeddings, and sync MTMC."""
        reid_crop_jobs: list[tuple[str, int, np.ndarray, float, tuple[float, float]]] = []
        mtmc_obs_batch: list[TrackletObservation] = []
        has_exited_obs = False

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
                and did_detect_by_cam.get(cid, False)
                and (int(frame_idx) % self._reid_extract_stride == 0)
            ):
                cands = self._quality_gates[cid].select(
                    frame_bgr, tracks, frame_idx=frame_idx, ts_ms=ts_ms
                )
                fh, fw = frame_bgr.shape[:2]
                for cand in cands:
                    x1, y1, x2, y2 = cand.xyxy
                    ix1, iy1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
                    ix2, iy2 = min(fw, int(math.ceil(x2))), min(fh, int(math.ceil(y2)))
                    if ix2 <= ix1 + 4 or iy2 <= iy1 + 4:
                        continue
                    crop = frame_bgr[iy1:iy2, ix1:ix2]
                    reid_crop_jobs.append(
                        (cid, int(cand.track_id), crop, float(cand.quality), cand.part_vis)
                    )

            stale_tids = [
                tid
                for (c_k, tid) in list(self._track_start_ms)
                if c_k == cid and tid not in active_ids
            ]
            for tid in stale_tids:
                if self.associator is not None and self.reid_embedder is not None:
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
                self._last_known_plate_states.pop(k, None)
                with self._global_id_lock:
                    self._track_global_ids[cid].pop(tid, None)

            if self.reid_embedder is not None:
                self._quality_gates[cid].prune_stale_tracks(active_ids)
                self._poolers[cid].prune_stale_tracks(active_ids)

        if self.reid_embedder is not None and reid_crop_jobs:
            if self._max_reid_crops is not None and len(reid_crop_jobs) > self._max_reid_crops:
                reid_crop_jobs.sort(key=lambda job: job[3], reverse=True)
                reid_crop_jobs = reid_crop_jobs[: self._max_reid_crops]
            embs = self.reid_embedder.predict_batch([job[2] for job in reid_crop_jobs])
            for (cid, tid, crop, qual, part_vis), emb in zip(reid_crop_jobs, embs, strict=True):
                attr = extract_lab_color_descriptor(crop)
                self._poolers[cid].add_observation(
                    tid, emb, quality=qual, part_vis=part_vis, attr_hist=attr
                )

        if self.associator is not None:
            sync_interval = max(1, int(self._profile.reid_sync_interval_frames))
            for cid in frames_by_cam:
                plate_states = per_cam_plates[cid]
                frame_idx = frames_by_cam[cid][1]
                with self._global_id_lock:
                    linked_tids = set(self._track_global_ids.get(cid, ()))
                for tr in per_cam_tracks[cid]:
                    tid = int(tr.track_id)
                    if int(tr.class_id) not in _VEHICLE_REID_CLASSES:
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
            for obs in mtmc_obs_batch:
                self._pending_mtmc_obs[obs.uid] = obs
            is_cadence_flush = batch_num % sync_interval == 0
            if self._pending_mtmc_obs and (
                has_exited_obs or is_cadence_flush or len(self._pending_mtmc_obs) >= 32
            ):
                pending_obs = list(self._pending_mtmc_obs.values())
                self._pending_mtmc_obs.clear()
                self._sync_mtmc_observations(pending_obs, flush_store=is_cadence_flush)
            elif is_cadence_flush and self._pending_store_links:
                self._sync_mtmc_observations((), flush_store=True)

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
            with contextlib.suppress(Exception):
                self._run_reid_mtmc_step(
                    job.frames_by_cam,
                    job.per_cam_tracks,
                    job.per_cam_plates,
                    job.per_cam_analytics,
                    job.did_detect_by_cam,
                    batch_num=job.batch_num,
                )
            if self._reid_stop.is_set():
                with self._reid_lock:
                    if self._pending_reid_job is None:
                        return
            else:
                self._reid_stop.wait(timeout=0.12)

    def process_batch(
        self,
        frames_by_cam: Mapping[str, tuple[np.ndarray, int, int]],
    ) -> dict[str, tuple[AnalyticsFrameResult, TelemetrySnapshot]]:
        """Process one synchronized multi-camera batch `(frame_bgr, frame_idx, ts_ms)`."""
        if not frames_by_cam:
            return {}
        t0 = time.perf_counter()
        cam_ids = [cid for cid in frames_by_cam if cid in self._trackers]
        if not cam_ids:
            return {}

        stride = max(1, int(self._profile.detect_stride))
        det_cam_ids: list[str] = []
        det_frames: list[np.ndarray] = []
        for cid in cam_ids:
            frame_bgr, frame_idx, _ = frames_by_cam[cid]
            if int(frame_idx) % stride == 0:
                det_cam_ids.append(cid)
                det_frames.append(frame_bgr)

        dets_by_cam: dict[str, list[Detection]] = {}
        did_detect_by_cam: dict[str, bool] = {}
        if det_frames:
            self._detector_runs += 1
            dets_batch = self.detector.predict_batch(det_frames)
            for cid, dets in zip(det_cam_ids, dets_batch, strict=True):
                dets_by_cam[cid] = dets
                did_detect_by_cam[cid] = True

        per_cam_tracks: dict[str, list[TrackState]] = {}
        per_cam_plates: dict[str, dict[int, TrackPlateState]] = {}
        per_cam_analytics: dict[str, AnalyticsFrameResult] = {}
        any_reid_tick = False

        for cid in cam_ids:
            frame_bgr, frame_idx, ts_ms = frames_by_cam[cid]
            self._last_frame_idx_by_cam[cid] = max(
                self._last_frame_idx_by_cam.get(cid, 0), int(frame_idx)
            )
            wh = self._frame_wh[cid]
            if did_detect_by_cam.get(cid, False):
                tracks = self._trackers[cid].update(
                    dets_by_cam[cid], frame_idx=frame_idx, ts_ms=ts_ms, frame_wh=wh
                )
            else:
                tracks = self._trackers[cid].predict_only(
                    frame_idx, ts_ms, frame_wh=wh, is_stride_skip=True
                )
            per_cam_tracks[cid] = tracks

            if cid in self._async_workers:
                if did_detect_by_cam.get(cid, False):
                    self._async_workers[cid].submit(frame_bgr, tracks, frame_idx=frame_idx)
                plate_states = self._async_workers[cid].latest_states()
            elif cid in self._cascades:
                plate_states = self._cascades[cid].process_frame(
                    frame_bgr, tracks, frame_idx=frame_idx
                )
            else:
                plate_states = {}
            per_cam_plates[cid] = plate_states
            self._latest_plate_states[cid] = dict(plate_states)

            for tid, st in plate_states.items():
                tid_int = int(tid)
                pkey = (cid, tid_int)
                prev_st = self._last_known_plate_states.get(pkey)
                if prev_st is None or st.status == "CONFIRMED" or prev_st.status != "CONFIRMED":
                    self._last_known_plate_states[pkey] = st
                if st.status == "CONFIRMED" and st.plate_text:
                    self._confirmed_plates[cid].add(tid_int)

            analytics = self._analytics[cid].process_frame(
                tracks, plate_states, frame_idx=frame_idx, ts_ms=ts_ms
            )
            per_cam_analytics[cid] = analytics
            self._latest_flows[cid] = analytics.flow_totals
            self._total_violations_by_cam[cid] = self._total_violations_by_cam.get(cid, 0) + len(
                analytics.new_violations
            )

            if self.store is not None:
                self.store.record_flow_events(analytics.new_flow_events)
                self.store.record_violations(analytics.new_violations)
                self.store.apply_plate_updates(analytics.plate_updates)
                self.store.upsert_confirmed_plates(cid, plate_states, frame_idx=frame_idx)

            if did_detect_by_cam.get(cid, False) and (
                int(frame_idx) % self._reid_extract_stride == 0
            ):
                any_reid_tick = True

        batch_num = self._batches_processed + 1
        if self._async_reid and self._reid_thread is not None:
            if any_reid_tick:
                reid_job = _ReidBatchJob(
                    frames_by_cam=dict(frames_by_cam),
                    per_cam_tracks=per_cam_tracks,
                    per_cam_plates={c: dict(v) for c, v in per_cam_plates.items()},
                    per_cam_analytics=per_cam_analytics,
                    did_detect_by_cam=dict(did_detect_by_cam),
                    batch_num=batch_num,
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
            )

        now_wall = time.perf_counter()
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
        self._total_frames_processed += len(cam_ids)

        wall_warm = (
            self._wall_batch_latencies_ms[5:]
            if len(self._wall_batch_latencies_ms) > 5
            else self._wall_batch_latencies_ms
        )
        mean_ms = float(np.mean(wall_warm)) if wall_warm else max(dur_ms, 1e-3)
        p95_ms = float(np.percentile(wall_warm, 95)) if wall_warm else dur_ms
        agg_fps = (1000.0 * len(cam_ids)) / mean_ms if mean_ms > 0.0 else 0.0

        out: dict[str, tuple[AnalyticsFrameResult, TelemetrySnapshot]] = {}
        merged_flows = _merge_flow_totals(self._latest_flows)
        last_cid = cam_ids[-1]
        fps_per_cam = agg_fps / max(1, len(cam_ids))
        hud_items: list[_HudCamJob] = []
        any_grid_needed = False
        any_cam_needed = False
        for cid in cam_ids:
            frame_bgr, frame_idx, _ = frames_by_cam[cid]
            analytics = per_cam_analytics[cid]
            tracks = per_cam_tracks[cid]
            plate_states = per_cam_plates[cid]
            snap = TelemetrySnapshot(
                ts_iso=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                profile_name=self._profile.profile_name,
                backend=self._profile.backend,
                camera_id=cid,
                frame_idx=frame_idx,
                detector_runs=self._detector_runs,
                motion_skipped_frames=0,
                effective_fps=round(agg_fps, 2),
                latency_p95_ms=round(p95_ms, 3),
                active_tracks=len(tracks),
                confirmed_plates=len(self._confirmed_plates[cid]),
                total_violations=self._total_violations_by_cam.get(cid, 0),
                peak_vram_mb=round(_sample_vram_mb(), 2)
                if (frame_idx % self._profile.telemetry_interval_frames == 0 and cid == last_cid)
                else 0.0,
                peak_rss_mb=round(_peak_rss_mb(), 2),
            )
            if (
                self.store is not None
                and cid == last_cid
                and (frame_idx % self._profile.telemetry_interval_frames == 0)
            ):
                self.store.record_telemetry(snap)

            if self._multi_hub is not None and (frame_idx % self._hud_publish_stride == 0):
                need_grid, need_cam_jpg = self._hud_needs(cid)
                if self._async_hud and self._hud_thread is not None:
                    any_grid_needed = any_grid_needed or need_grid
                    any_cam_needed = any_cam_needed or need_cam_jpg
                    with self._global_id_lock:
                        gids_snap = dict(self._track_global_ids.get(cid, {}))
                    hud_items.append(
                        _HudCamJob(
                            cid=cid,
                            frame_bgr=frame_bgr,
                            tracks=tracks,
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
                    if need_grid or need_cam_jpg:
                        hud_max_w = (
                            self._multi_hub.tile_wh[0] if (need_grid and not need_cam_jpg) else 1280
                        )
                        with self._global_id_lock:
                            gids_snap = dict(self._track_global_ids.get(cid, {}))
                        canvas, jpg_bytes = encode_hud_jpeg(
                            frame_bgr,
                            camera_cfg=self._cam_cfgs[cid],
                            tracks=tracks,
                            plate_states=plate_states,
                            analytics=analytics,
                            fps=fps_per_cam,
                            did_detect=did_detect_by_cam.get(cid, False),
                            show_plates=True,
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

        if self.associator is not None:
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
            "confirmed_plates_by_cam": {cid: len(s) for cid, s in self._confirmed_plates.items()},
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
    reid_extract_stride: int | None = None,
    logger: StructuredLogger | None = None,
) -> dict[str, Any]:
    """Execute MultiCamEdgeOrchestrator across all configured streams simultaneously."""
    from traffic_vn.runtime.ingest import create_video_source

    log = logger or get_logger("multicam_runner")
    owns_store = store is None
    active_store: SQLiteEventStore | None = store
    sources: dict[str, Any] = {}
    orch: MultiCamEdgeOrchestrator | None = None
    orch_closed = False
    prefetch_stop = threading.Event()
    prefetch_threads: list[threading.Thread] = []
    prefetch_queues: dict[str, queue.Queue[Any]] = {}

    t_wall0 = time.perf_counter()
    use_cuda_scale = (
        profile.ingest_kind == "nvdec"
        and profile.target_width is not None
        and profile.target_height is not None
    )
    try:
        for s in profile.streams:
            sources[s.camera_id] = create_video_source(
                s.source_uri,
                ingest_kind=profile.ingest_kind,
                target_width=profile.target_width,
                target_height=profile.target_height,
                cam_id=s.camera_id,
                cuda_scale=use_cuda_scale,
                logger=log,
            )
        if active_store is None:
            active_store = SQLiteEventStore(profile.db_path)

        wh_by_cam = {cid: (src.width, src.height) for cid, src in sources.items()}
        fps_by_cam = {cid: src.fps for cid, src in sources.items()}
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
            logger=log,
        )

        frame_count = 0
        if prefetch_ingest:

            def _put_item(q: queue.Queue[Any], item: Any) -> bool:
                while not prefetch_stop.is_set():
                    try:
                        q.put(item, timeout=0.05)
                        return True
                    except queue.Full:
                        continue
                return False

            def _reader_loop(cid: str, spec_uri: str, q: queue.Queue[Any]) -> None:
                src_local = sources[cid]
                it_local = iter(src_local)
                try:
                    while not prefetch_stop.is_set():
                        try:
                            vf = next(it_local)
                        except StopIteration:
                            with contextlib.suppress(Exception):
                                src_local.close()
                            if not loop_sources or prefetch_stop.is_set():
                                _put_item(q, None)
                                return
                            src_local = create_video_source(
                                spec_uri,
                                ingest_kind=profile.ingest_kind,
                                target_width=profile.target_width,
                                target_height=profile.target_height,
                                cam_id=cid,
                                cuda_scale=use_cuda_scale,
                                logger=log,
                            )
                            sources[cid] = src_local
                            it_local = iter(src_local)
                            try:
                                vf = next(it_local)
                            except StopIteration:
                                with contextlib.suppress(Exception):
                                    src_local.close()
                                _put_item(q, None)
                                return
                        if not _put_item(q, vf):
                            return
                except Exception:
                    _put_item(q, None)

            spec_uri_by_cam = {s.camera_id: s.source_uri for s in profile.streams}
            active_cams = list(sources.keys())
            for cid in active_cams:
                q: queue.Queue[Any] = queue.Queue(maxsize=2)
                prefetch_queues[cid] = q
                th = threading.Thread(
                    target=_reader_loop,
                    args=(cid, spec_uri_by_cam[cid], q),
                    name=f"ingest-{cid}",
                    daemon=True,
                )
                th.start()
                prefetch_threads.append(th)

            while active_cams and (max_frames is None or frame_count < max_frames):
                batch: dict[str, tuple[np.ndarray, int, int]] = {}
                still_active: list[str] = []
                for cid in active_cams:
                    vf = prefetch_queues[cid].get()
                    if vf is None:
                        continue
                    still_active.append(cid)
                    ts_ms = round(frame_count * 1000.0 / max(1.0, fps_by_cam[cid]))
                    batch[cid] = (vf.frame_bgr, frame_count, ts_ms)
                active_cams = still_active
                if not batch:
                    break
                orch.process_batch(batch)
                frame_count += 1
        else:
            iters: dict[str, Iterator[Any]] = {cid: iter(src) for cid, src in sources.items()}
            while iters and (max_frames is None or frame_count < max_frames):
                batch = {}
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
                    ts_ms = round(frame_count * 1000.0 / max(1.0, fps_by_cam[cid]))
                    batch[cid] = (vf.frame_bgr, frame_count, ts_ms)
                if not batch:
                    break
                orch.process_batch(batch)
                frame_count += 1
        summary = orch.close()
        orch_closed = True
    finally:
        prefetch_stop.set()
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
    return summary
