"""Multi-process sharded orchestrator for scaling 30+ cameras across GIL boundaries."""

from __future__ import annotations

import contextlib
import logging
import multiprocessing as mp
import os
import queue
import shutil
import threading
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from cv_edge_sdk.runtime import ShmLatestSlot

from traffic_vn.mtmc.associator import OnlineMtmcAssociator, TrackletObservation
from traffic_vn.mtmc.topology import SpatioTemporalGraph, TransitionEdge
from traffic_vn.runtime.multicam import MultiCamFrameHub, run_multicam_edge_pipeline
from traffic_vn.runtime.storage import SQLiteEventStore
from traffic_vn.schemas import (
    CameraStreamSpec,
    FlowCountEvent,
    GlobalTrackLink,
    MultiCamProfileConfig,
    TelemetrySnapshot,
    TrackPlateState,
    ViolationEvent,
    ViolationPlateUpdate,
)

_logger = logging.getLogger(__name__)


def partition_streams(
    streams: Sequence[CameraStreamSpec],
    num_shards: int,
) -> list[list[CameraStreamSpec]]:
    """Split camera streams into contiguous balanced shards across `1..min(num_shards, N)`."""
    items = list(streams)
    if not items:
        return []
    k = max(1, min(int(num_shards), len(items)))
    q, r = divmod(len(items), k)
    buckets: list[list[CameraStreamSpec]] = []
    start = 0
    for idx in range(k):
        size = q + (1 if idx < r else 0)
        buckets.append(items[start : start + size])
        start += size
    return buckets


def build_shard_profiles(
    profile: MultiCamProfileConfig,
    num_shards: int,
) -> list[MultiCamProfileConfig]:
    """Split a MultiCamProfileConfig into isolated per-shard profiles with local SQLite DBs."""
    buckets = partition_streams(profile.streams, num_shards)
    if len(buckets) <= 1:
        return [profile]
    base_db = Path(profile.db_path)
    out: list[MultiCamProfileConfig] = []
    for idx, shard_streams in enumerate(buckets):
        cam_ids = {s.camera_id for s in shard_streams}
        shard_transitions = [
            tr for tr in profile.transitions if tr.from_cam in cam_ids and tr.to_cam in cam_ids
        ]
        shard_db = str(base_db.with_name(f"{base_db.stem}_shard{idx}{base_db.suffix}"))
        out.append(
            profile.model_copy(
                update={
                    "profile_name": f"{profile.profile_name}_shard{idx}",
                    "streams": shard_streams,
                    "transitions": shard_transitions,
                    "db_path": shard_db,
                }
            )
        )
    return out


def _should_use_zero_copy_nvdec(cfg: MultiCamProfileConfig) -> bool:
    if cfg.backend not in {"trt_fp16", "trt_int8"} or cfg.ingest_kind != "nvdec":
        return False
    from traffic_vn.runtime.nvdec_zero_copy import is_pynvvideocodec_available

    return is_pynvvideocodec_available()


def _shard_worker_entry(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one shard in a freshly spawned OS process (thread-pinned, own GIL + TRT context)."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
    try:
        import cv2

        cv2.setNumThreads(1)
        cfg = MultiCamProfileConfig.model_validate(payload["profile"])
        req_zc = payload.get("zero_copy_nvdec")
        use_zero_copy = bool(req_zc) if req_zc is not None else _should_use_zero_copy_nvdec(cfg)
        loop_flag = bool(payload.get("loop_sources", False))
        has_ffmpeg = shutil.which("ffmpeg") is not None and len(cfg.streams) > 1
        use_shared_nvdec = has_ffmpeg and cfg.ingest_kind == "nvdec"
        use_shared_cpu = (
            has_ffmpeg
            and cfg.ingest_kind in {"ffmpeg_cpu", "ffmpeg_vaapi", "ffmpeg_qsv"}
            and not loop_flag
        )
        return run_multicam_edge_pipeline(
            cfg,
            max_frames=payload["max_frames"],
            encode_hud_jpeg=False,
            async_hud=False,
            async_reid=bool(cfg.enable_reid_mtmc),
            skip_hud_when_idle=True,
            prefetch_ingest=True,
            shared_nvdec=use_shared_nvdec,
            shared_cpu_ffmpeg=use_shared_cpu,
            zero_copy_nvdec=use_zero_copy,
            loop_sources=loop_flag,
            stagger_detect=bool(payload["stagger_detect"]),
            analytics_on_detect_only=bool(payload["analytics_on_detect_only"]),
        )
    except Exception as exc:
        raise RuntimeError(f"Shard worker failed ({type(exc).__name__}): {exc}") from None


def run_sharded_multicam_pipeline(
    profile: MultiCamProfileConfig,
    *,
    num_shards: int | None = None,
    max_frames: int | None = None,
    stagger_detect: bool = True,
    analytics_on_detect_only: bool = True,
    enable_reid_mtmc: bool | None = None,
    detect_stride: int | None = None,
    zero_copy_nvdec: bool | None = None,
    loop_sources: bool = False,
) -> dict[str, Any]:
    """Execute a MultiCamProfileConfig across `num_shards` isolated OS worker processes."""
    updates: dict[str, Any] = {}
    if enable_reid_mtmc is not None:
        updates["enable_reid_mtmc"] = bool(enable_reid_mtmc)
    if detect_stride is not None:
        updates["detect_stride"] = max(1, int(detect_stride))
    effective_profile = profile.model_copy(update=updates) if updates else profile
    eff_shards = (
        (1 if effective_profile.backend in {"openvino_cpu", "onnx_cpu"} else 2)
        if num_shards is None
        else max(1, int(num_shards))
    )
    shard_profiles = build_shard_profiles(effective_profile, eff_shards)
    if not shard_profiles:
        raise ValueError("Cannot run sharded pipeline with 0 streams")

    t0 = time.perf_counter()
    if len(shard_profiles) == 1:
        shard_summaries = [
            _shard_worker_entry(
                {
                    "profile": shard_profiles[0].model_dump(),
                    "max_frames": max_frames,
                    "stagger_detect": stagger_detect,
                    "analytics_on_detect_only": analytics_on_detect_only,
                    "zero_copy_nvdec": zero_copy_nvdec,
                    "loop_sources": loop_sources,
                }
            )
        ]
    else:
        payloads = [
            {
                "profile": sp.model_dump(),
                "max_frames": max_frames,
                "stagger_detect": stagger_detect,
                "analytics_on_detect_only": analytics_on_detect_only,
                "zero_copy_nvdec": zero_copy_nvdec,
                "loop_sources": loop_sources,
            }
            for sp in shard_profiles
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(payloads)) as pool:
            shard_summaries = pool.map(_shard_worker_entry, payloads)

    wall_sec = max(1e-6, time.perf_counter() - t0)
    total_streams = len(effective_profile.streams)
    total_frames = sum(int(s.get("total_frames_processed", 0)) for s in shard_summaries)
    wall_agg_fps = total_frames / wall_sec
    wall_per_stream_fps = wall_agg_fps / max(1, total_streams)
    steady_agg_fps = sum(float(s.get("aggregate_fps", 0.0)) for s in shard_summaries)
    steady_per_stream_fps = steady_agg_fps / max(1, total_streams)
    peak_vram_mb = max((float(s.get("peak_vram_mb", 0.0)) for s in shard_summaries), default=0.0)
    total_rss_mb = sum(float(s.get("peak_rss_mb", 0.0)) for s in shard_summaries)
    total_global_tracks = sum(int(s.get("total_global_tracks", 0)) for s in shard_summaries)

    return {
        "profile_name": effective_profile.profile_name,
        "backend": effective_profile.backend,
        "num_shards": len(shard_profiles),
        "total_streams": total_streams,
        "detect_stride": int(effective_profile.detect_stride),
        "stagger_detect": bool(stagger_detect),
        "analytics_on_detect_only": bool(analytics_on_detect_only),
        "enable_reid_mtmc": bool(effective_profile.enable_reid_mtmc),
        "total_frames_processed": total_frames,
        "wall_sec": round(wall_sec, 3),
        "wall_aggregate_fps": round(wall_agg_fps, 2),
        "wall_per_stream_fps": round(wall_per_stream_fps, 2),
        "steady_aggregate_fps": round(steady_agg_fps, 2),
        "steady_per_stream_fps": round(steady_per_stream_fps, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "sum_shard_rss_mb": round(total_rss_mb, 2),
        "total_global_tracks": total_global_tracks,
        "shards": shard_summaries,
    }


def _sharded_live_worker_entry(
    shard_idx: int,
    profile_dict: dict[str, Any],
    overlay_queue: Any,
    mtmc_queue: Any,
    stop_event: Any,
    *,
    stagger_detect: bool = True,
    analytics_on_detect_only: bool = True,
    zero_copy_nvdec: bool | None = None,
    overlay_shm_name: str | None = None,
    overlay_shm_bytes: int = 524_288,
) -> None:
    """Run one live real-time shard worker pushing overlays (SHM/queue) & MTMC obs."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
    import cv2

    cv2.setNumThreads(1)
    cfg = MultiCamProfileConfig.model_validate(profile_dict)
    shm_writer: ShmLatestSlot | None = None
    if overlay_shm_name:
        with contextlib.suppress(Exception):
            shm_writer = ShmLatestSlot(
                overlay_shm_name,
                slot_bytes=int(overlay_shm_bytes),
                create=False,
            )
    ov_seq = 0

    def _push_overlay(payload: dict[str, Any]) -> None:
        nonlocal ov_seq
        ov_seq += 1
        out_payload = {**payload, "_ov_seq": ov_seq}
        if shm_writer is not None:
            try:
                shm_writer.write_json(out_payload)
                return
            except ValueError:
                pass
            except Exception:
                pass
        # Never call get_nowait() on mp.Queue from producers; sole consumer drains every tick.
        with contextlib.suppress(queue.Full, OSError, ValueError):
            overlay_queue.put_nowait((shard_idx, out_payload))

    def _push_mtmc(payload: dict[str, Any]) -> None:
        try:
            mtmc_queue.put(payload, timeout=0.05)
        except queue.Full:
            _logger.warning(
                "mtmc_queue full on shard %d; dropping %d obs, %d flows, %d viols",
                shard_idx,
                len(payload.get("obs") or ()),
                len(payload.get("flow_events") or ()),
                len(payload.get("violations") or ()),
            )
        except (OSError, ValueError):
            pass

    use_zero_copy = (
        bool(zero_copy_nvdec) if zero_copy_nvdec is not None else _should_use_zero_copy_nvdec(cfg)
    )
    use_shared_nvdec = (
        shutil.which("ffmpeg") is not None and len(cfg.streams) > 1 and cfg.ingest_kind == "nvdec"
    )
    try:
        run_multicam_edge_pipeline(
            cfg,
            encode_hud_jpeg=False,
            async_hud=False,
            async_reid=bool(cfg.enable_reid_mtmc),
            skip_hud_when_idle=True,
            prefetch_ingest=True,
            shared_nvdec=use_shared_nvdec,
            zero_copy_nvdec=use_zero_copy,
            realtime_clock=True,
            loop_sources=True,
            stagger_detect=stagger_detect,
            analytics_on_detect_only=analytics_on_detect_only,
            overlay_callback=_push_overlay,
            external_mtmc_callback=_push_mtmc,
            disable_local_store=True,
            stop_event=stop_event,
        )
    finally:
        if shm_writer is not None:
            with contextlib.suppress(Exception):
                shm_writer.close()


def _merge_shard_flows(per_shard: dict[int, dict[str, Any]]) -> dict[str, Any]:
    merged: dict[str, dict[str, dict[str, int]]] = {}
    for flows in per_shard.values():
        for line_id, dir_map in flows.items():
            dst_line = merged.setdefault(str(line_id), {})
            for direction, cls_map in dir_map.items():
                dst_dir = dst_line.setdefault(str(direction), {})
                for cls_name, cnt in cls_map.items():
                    key = str(cls_name)
                    dst_dir[key] = dst_dir.get(key, 0) + int(cnt)
    return merged


class ShardedLiveCoordinator:
    """Coordinator managing N isolated real-time shard processes + merged UI overlay hub."""

    def __init__(
        self,
        profile: MultiCamProfileConfig,
        *,
        multi_hub: MultiCamFrameHub,
        store: SQLiteEventStore | None = None,
        num_shards: int | None = None,
        stagger_detect: bool = True,
        analytics_on_detect_only: bool = True,
        zero_copy_nvdec: bool | None = None,
        use_shm_overlay: bool = True,
        overlay_shm_bytes: int = 524_288,
    ) -> None:
        self._profile = profile
        self._multi_hub = multi_hub
        self._store = store
        eff_shards = (
            (1 if profile.backend in {"openvino_cpu", "onnx_cpu"} else 4)
            if num_shards is None
            else max(1, int(num_shards))
        )
        self._shard_profiles = build_shard_profiles(profile, eff_shards)
        self._ctx = mp.get_context("spawn")
        self._stop_event: Any = self._ctx.Event()
        self._shard_queues: list[Any] = [self._ctx.Queue(maxsize=4) for _ in self._shard_profiles]
        self._mtmc_queues: list[Any] = [self._ctx.Queue(maxsize=16) for _ in self._shard_profiles]
        self._use_shm_overlay = bool(use_shm_overlay)
        self._overlay_shm_bytes = max(4096, int(overlay_shm_bytes))
        self._overlay_shms: list[ShmLatestSlot | None] = []
        self._overlay_shm_seqs: list[int] = []
        self._workers: list[Any] = []
        self._stagger_detect = bool(stagger_detect)
        self._analytics_on_detect_only = bool(analytics_on_detect_only)
        self._zero_copy_nvdec = zero_copy_nvdec
        self._merger_thread: threading.Thread | None = None
        self._mtmc_thread: threading.Thread | None = None
        self._local_stop = threading.Event()
        self._gid_lock = threading.Lock()
        self._global_id_map: dict[tuple[str, int], str] = {}
        self._associator: OnlineMtmcAssociator | None = None
        if profile.enable_reid_mtmc:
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
            self._associator = OnlineMtmcAssociator(topo, profile.mtmc)

    @property
    def associator(self) -> OnlineMtmcAssociator | None:
        """Return the unified cross-shard MTMC associator."""
        return self._associator

    def start(self) -> None:
        """Spawn shard worker processes and start coordinator merger + MTMC store threads."""
        if self._workers:
            return
        self._overlay_shms = []
        self._overlay_shm_seqs = [0] * len(self._shard_profiles)
        uid_base = f"tvn_ov_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        for idx in range(len(self._shard_profiles)):
            slot: ShmLatestSlot | None = None
            if self._use_shm_overlay:
                with contextlib.suppress(Exception):
                    slot = ShmLatestSlot(
                        f"{uid_base}_{idx}",
                        slot_bytes=self._overlay_shm_bytes,
                        create=True,
                    )
            self._overlay_shms.append(slot)

        for idx, sp in enumerate(self._shard_profiles):
            shm_slot = self._overlay_shms[idx]
            proc = self._ctx.Process(
                target=_sharded_live_worker_entry,
                args=(
                    idx,
                    sp.model_dump(),
                    self._shard_queues[idx],
                    self._mtmc_queues[idx],
                    self._stop_event,
                ),
                kwargs={
                    "stagger_detect": self._stagger_detect,
                    "analytics_on_detect_only": self._analytics_on_detect_only,
                    "zero_copy_nvdec": self._zero_copy_nvdec,
                    "overlay_shm_name": shm_slot.name if shm_slot is not None else None,
                    "overlay_shm_bytes": self._overlay_shm_bytes,
                },
                name=f"shard-live-{idx}",
                daemon=True,
            )
            proc.start()
            self._workers.append(proc)
        self._mtmc_thread = threading.Thread(
            target=self._mtmc_store_loop,
            name="shard-mtmc-store",
            daemon=True,
        )
        self._mtmc_thread.start()
        self._merger_thread = threading.Thread(
            target=self._merger_loop,
            name="shard-overlay-merger",
            daemon=True,
        )
        self._merger_thread.start()

    @staticmethod
    def _deserialize_obs(d: dict[str, Any]) -> TrackletObservation:
        emb = np.frombuffer(d["emb_f16"], dtype=np.float16).astype(np.float32)
        alt_b = d.get("alt_f16")
        alt = (
            np.frombuffer(alt_b, dtype=np.float16).astype(np.float32) if alt_b is not None else None
        )
        attr_b = d.get("attr_bytes")
        attr = np.frombuffer(attr_b, dtype=np.float32).copy() if attr_b is not None else None
        ps_d = d.get("plate_state")
        ps = TrackPlateState.model_validate(ps_d) if isinstance(ps_d, dict) else None
        return TrackletObservation(
            uid=str(d["uid"]),
            camera_id=str(d["camera_id"]),
            track_id=int(d["track_id"]),
            class_name=str(d["class_name"]),
            t_start_ms=int(d["t_start_ms"]),
            t_end_ms=int(d["t_end_ms"]),
            emb=emb,
            alt_emb=alt,
            part_vis=(float(d["part_vis"][0]), float(d["part_vis"][1])),
            attr_hist=attr,
            world_xy_m=(
                (float(d["world_xy_m"][0]), float(d["world_xy_m"][1]))
                if d.get("world_xy_m") is not None
                else None
            ),
            world_samples=tuple(
                (int(t), (float(w[0]), float(w[1]))) for t, w in (d.get("world_samples") or ())
            ),
            quality=float(d.get("quality", 0.5)),
            plate_state=ps,
            entry_zone_id=d.get("entry_zone_id"),
            exit_zone_id=d.get("exit_zone_id"),
        )

    def _mtmc_store_loop(self) -> None:
        pending_links: list[GlobalTrackLink] = []
        last_evict_t = 0.0
        max_seen_ts_ms = 0
        draining = False
        while True:
            msgs: list[dict[str, Any]] = []
            for mq in self._mtmc_queues:
                for _ in range(16):
                    try:
                        msgs.append(mq.get_nowait())
                    except (queue.Empty, EOFError, OSError, ValueError):
                        break
            if not msgs:
                if self._local_stop.is_set():
                    if draining:
                        break
                    draining = True
                    continue
                self._local_stop.wait(timeout=0.015)
                continue
            draining = False

            obs_batch: list[TrackletObservation] = []
            flow_events: list[FlowCountEvent] = []
            violations: list[ViolationEvent] = []
            plate_updates: list[ViolationPlateUpdate] = []
            want_evict = False
            for m in msgs:
                max_seen_ts_ms = max(max_seen_ts_ms, int(m.get("max_ts_ms", 0)))
                if m.get("evict"):
                    want_evict = True
                for od in m.get("obs") or ():
                    obs_batch.append(self._deserialize_obs(od))
                for fe in m.get("flow_events") or ():
                    flow_events.append(FlowCountEvent.model_validate(fe))
                for ve in m.get("violations") or ():
                    violations.append(ViolationEvent.model_validate(ve))
                for pu in m.get("plate_updates") or ():
                    plate_updates.append(ViolationPlateUpdate.model_validate(pu))

            if self._associator is not None and obs_batch:
                links = self._associator.associate_batch(obs_batch)
                if links:
                    with self._gid_lock:
                        if len(self._global_id_map) > 50_000:
                            self._global_id_map.clear()
                        for lk in links:
                            self._global_id_map[(lk.camera_id, int(lk.track_id))] = lk.global_id
                    pending_links.extend(links)

            now = time.perf_counter()
            if self._associator is not None and want_evict and (now - last_evict_t) >= 1.0:
                last_evict_t = now
                if max_seen_ts_ms > 0:
                    self._associator.evict_expired(max_seen_ts_ms)

            if self._store is not None:
                if flow_events:
                    self._store.record_flow_events(flow_events)
                if violations:
                    self._store.record_violations(violations)
                if plate_updates:
                    self._store.apply_plate_updates(plate_updates)
                if self._associator is not None and (pending_links or want_evict):
                    removed_gids = self._associator.pop_unpersisted_removed_gids()
                    if pending_links or removed_gids:
                        self._store.upsert_global_track_links(
                            pending_links,
                            removed_global_ids=removed_gids,
                        )
                        pending_links.clear()
                    new_anoms = self._associator.pop_unpersisted_anomalies()
                    if new_anoms:
                        self._store.record_plate_anomalies(new_anoms)

        if self._store is not None and self._associator is not None and pending_links:
            with contextlib.suppress(Exception):
                self._store.upsert_global_track_links(
                    pending_links,
                    removed_global_ids=self._associator.pop_unpersisted_removed_gids(),
                )

    def _merger_loop(self) -> None:
        cameras: dict[str, Any] = {}
        shard_fps: dict[int, float] = {}
        shard_p95: dict[int, float] = {}
        shard_trk: dict[int, int] = {}
        shard_rss: dict[int, float] = {}
        shard_vram: dict[int, float] = {}
        shard_flows: dict[int, dict[str, Any]] = {}
        last_tel: dict[str, Any] | None = None
        last_persist_ts = 0.0
        merged_batches = 0
        last_ov_seq: dict[int, int] = {}

        while not self._local_stop.is_set() and not self._stop_event.is_set():
            batch_items: list[tuple[int, dict[str, Any]]] = []
            shm_slots = list(self._overlay_shms)
            for idx, q in enumerate(self._shard_queues):
                shm_slot = shm_slots[idx] if idx < len(shm_slots) else None
                shm_hit: tuple[int, dict[str, Any], float] | None = None
                if shm_slot is not None:
                    with contextlib.suppress(Exception):
                        shm_hit = shm_slot.read_json(after_seq=self._overlay_shm_seqs[idx])
                latest_for_shard: tuple[int, dict[str, Any]] | None = None
                best_seq = last_ov_seq.get(idx, -1)
                if shm_hit is not None:
                    self._overlay_shm_seqs[idx] = shm_hit[0]
                    cand_seq = int(shm_hit[1].get("_ov_seq", shm_hit[1].get("batch", -1)))
                    if cand_seq < 0 or cand_seq >= best_seq:
                        latest_for_shard = (idx, shm_hit[1])
                        if cand_seq >= 0:
                            best_seq = cand_seq
                for _ in range(16):
                    try:
                        q_item = q.get_nowait()
                    except (queue.Empty, EOFError, OSError, ValueError):
                        break
                    q_payload = (
                        q_item[1] if isinstance(q_item, tuple) and len(q_item) == 2 else None
                    )
                    if isinstance(q_payload, dict):
                        raw_q_seq = q_payload.get("_ov_seq", q_payload.get("batch", -1))
                        cand_seq = int(-1 if raw_q_seq is None else raw_q_seq)
                        if cand_seq < 0 or cand_seq >= best_seq:
                            latest_for_shard = q_item
                            if cand_seq >= 0:
                                best_seq = cand_seq
                if latest_for_shard is not None:
                    last_ov_seq[idx] = best_seq
                    batch_items.append(latest_for_shard)
            if not batch_items:
                self._local_stop.wait(timeout=0.005)
                continue

            for shard_idx, payload in batch_items:
                cams = payload.get("cameras") or {}
                cameras.update(cams)
                shard_fps[shard_idx] = float(payload.get("shard_agg_fps", 0.0))
                shard_p95[shard_idx] = float(payload.get("shard_p95_ms", 0.0))
                shard_trk[shard_idx] = int(payload.get("shard_active_tracks", 0))
                shard_flows[shard_idx] = payload.get("flow_totals") or {}
                tel = payload.get("telemetry")
                if isinstance(tel, dict):
                    last_tel = tel
                    rss = float(tel.get("peak_rss_mb", 0.0) or 0.0)
                    vram = float(tel.get("peak_vram_mb", 0.0) or 0.0)
                    if rss > 0.0:
                        shard_rss[shard_idx] = rss
                    if vram > 0.0:
                        shard_vram[shard_idx] = vram

            if not cameras:
                continue
            with self._gid_lock:
                gmap = self._global_id_map
                if gmap:
                    for cid, cam_ov in cameras.items():
                        if isinstance(cam_ov, dict):
                            for tr in cam_ov.get("tracks") or ():
                                gid = gmap.get((cid, int(tr[0])))
                                if gid is not None:
                                    tr[6] = gid
            merged_batches += 1
            total_fps = round(sum(shard_fps.values()), 2)
            max_p95 = round(max(shard_p95.values(), default=0.0), 3)
            total_trk = sum(shard_trk.values())
            total_rss = round(sum(shard_rss.values()), 2)
            peak_vram = round(max(shard_vram.values(), default=0.0), 2)
            merged_flows = _merge_shard_flows(shard_flows)

            merged_tel: dict[str, Any] | None = None
            if last_tel is not None:
                n_s = len(self._shard_profiles)
                per_s = len(self._shard_profiles[0].streams) if self._shard_profiles else 0
                merged_tel = {
                    **last_tel,
                    "profile_name": f"{self._profile.profile_name} ({n_s}x{per_s})",
                    "effective_fps": total_fps,
                    "latency_p95_ms": max_p95,
                    "active_tracks": total_trk,
                    "peak_vram_mb": peak_vram,
                    "peak_rss_mb": total_rss,
                }
            self._multi_hub.publish_overlay(
                {
                    "batch": merged_batches,
                    "telemetry": merged_tel,
                    "flow_totals": merged_flows,
                    "cameras": dict(cameras),
                }
            )
            now = time.perf_counter()
            if (
                self._store is not None
                and merged_tel is not None
                and (now - last_persist_ts) >= 1.0
            ):
                last_persist_ts = now
                with contextlib.suppress(Exception):
                    self._store.record_telemetry(TelemetrySnapshot.model_validate(merged_tel))

    def wait(self) -> None:
        """Block until workers finish or stop() is triggered."""
        for proc in self._workers:
            proc.join()

    def stop(self) -> None:
        """Stop all shard worker processes and the merger thread cleanly."""
        self._stop_event.set()
        for proc in self._workers:
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
        self._workers.clear()
        self._local_stop.set()
        if self._merger_thread is not None:
            self._merger_thread.join(timeout=1.0)
            self._merger_thread = None
        if self._mtmc_thread is not None:
            self._mtmc_thread.join(timeout=2.0)
            self._mtmc_thread = None
        for shm_slot in self._overlay_shms:
            if shm_slot is not None:
                with contextlib.suppress(Exception):
                    shm_slot.close()
                    shm_slot.unlink()
        self._overlay_shms.clear()
        for q in (*self._shard_queues, *self._mtmc_queues):
            with contextlib.suppress(Exception):
                q.close()
                q.join_thread()
