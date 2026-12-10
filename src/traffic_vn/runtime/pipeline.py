"""End-to-end EdgeTrafficPipeline combining ingest, backends, stride, MotionGate, and analytics."""

from __future__ import annotations

import os
import resource
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from traffic_vn.analytics.homography import load_camera_config
from traffic_vn.analytics.pipeline import TrafficAnalyticsEngine
from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
from traffic_vn.errors import ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector
from traffic_vn.lpr.ocr_onnx_adapter import OnnxPlateOcr
from traffic_vn.lpr.pipeline import LprCascade
from traffic_vn.runtime.backends import create_tensor_runner
from traffic_vn.runtime.motion_gate import MotionGate
from traffic_vn.runtime.rerun_sink import RerunTrafficSink
from traffic_vn.runtime.storage import SQLiteEventStore
from traffic_vn.schemas import (
    AnalyticsFrameResult,
    CameraCalibrationConfig,
    EdgeProfileConfig,
    EdgeRuntimeBackend,
    PrecisionGateReport,
    TelemetrySnapshot,
    TrackPlateState,
    TrackState,
)
from traffic_vn.tracking.factory import create_tracker


def _sample_vram_mb() -> float:
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return float(info.used) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def draw_hud_overlay(
    frame_bgr: np.ndarray,
    *,
    camera_cfg: CameraCalibrationConfig,
    tracks: list[TrackState],
    plate_states: dict[int, TrackPlateState],
    analytics: AnalyticsFrameResult,
    fps: float,
    did_detect: bool,
) -> np.ndarray:
    """Render headless HUD overlay onto a copy of frame_bgr (never calls cv2.imshow)."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    for line in camera_cfg.counting_lines:
        p1 = (round(line.p1_norm[0] * w), round(line.p1_norm[1] * h))
        p2 = (round(line.p2_norm[0] * w), round(line.p2_norm[1] * h))
        cv2.line(canvas, p1, p2, (0, 215, 255), 2, cv2.LINE_AA)

    for tr in tracks:
        x1, y1, x2, y2 = (round(v) for v in tr.xyxy)
        color = (60, 220, 60) if tr.time_since_update == 0 else (180, 180, 60)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cls_name = CANONICAL_CLASSES[int(tr.class_id)]
        parts = [f"#{tr.track_id} {cls_name}"]
        sp = analytics.speeds.get(tr.track_id)
        if sp is not None and sp.speed_kmh is not None:
            parts.append(f"{sp.speed_kmh:.0f}km/h")
        ps = plate_states.get(tr.track_id)
        if ps is not None and ps.status == "CONFIRMED" and ps.plate_text:
            parts.append(f"[{ps.plate_text}]")
        cv2.putText(
            canvas,
            " ".join(parts),
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )

    banner = f"{camera_cfg.camera_id} | {fps:.1f} FPS | det={'ON' if did_detect else 'SKIP'}"
    cv2.rectangle(canvas, (8, 8), (min(w - 8, 520), 38), (20, 20, 20), -1)
    cv2.putText(canvas, banner, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return canvas


class LiveFrameHub:
    """Thread-safe non-blocking latest HUD JPEG and state holder for WebSocket streaming."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._latest_payload: dict[str, Any] = {}

    def publish(
        self, *, telemetry: TelemetrySnapshot, flow_totals: dict[str, Any], jpeg_b64: str | None
    ) -> None:
        with self._lock:
            self._seq += 1
            self._latest_payload = {
                "seq": self._seq,
                "telemetry": telemetry.model_dump(),
                "flow_totals": flow_totals,
                "frame_jpeg_b64": jpeg_b64,
            }

    def snapshot(self) -> tuple[int, dict[str, Any]]:
        with self._lock:
            return (self._seq, dict(self._latest_payload))


class EdgeTrafficPipeline:
    """Orchestrates Dual-Profile inference, Adaptive Stride, MotionGate, Storage & Rerun."""

    def __init__(
        self,
        profile: EdgeProfileConfig,
        *,
        frame_width: int,
        frame_height: int,
        effective_fps: float = 30.0,
        store: SQLiteEventStore | None = None,
        rerun_sink: RerunTrafficSink | None = None,
        hub: LiveFrameHub | None = None,
        encode_hud_jpeg: bool = False,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._profile = profile
        self._logger = logger or get_logger("edge_pipeline")
        self._cam_cfg = load_camera_config(profile.camera_config_path)
        self._frame_wh = (int(frame_width), int(frame_height))
        self._fps = float(effective_fps)
        self._encode_hud_jpeg = encode_hud_jpeg
        self._hub = hub

        resolved_models = self._resolve_stage_models()
        veh_runner = create_tensor_runner(
            resolved_models["vehicle"][0], resolved_models["vehicle"][1], hard_cap=3_000_000
        )
        lpd_runner = create_tensor_runner(
            resolved_models["lpd"][0], resolved_models["lpd"][1], hard_cap=3_000_000
        )
        ocr_runner = create_tensor_runner(
            resolved_models["ocr"][0], resolved_models["ocr"][1], hard_cap=2_000_000
        )

        self.detector = OnnxNanoDetector(
            runner=veh_runner,
            model_name=Path(resolved_models["vehicle"][0]).stem,
            class_mode="canonical",
            logger=self._logger,
        )
        self.lpd = OnnxLpdPoseDetector(
            runner=lpd_runner,
            model_name=Path(resolved_models["lpd"][0]).stem,
            logger=self._logger,
        )
        self.ocr = OnnxPlateOcr(runner=ocr_runner, logger=self._logger)

        self.detector.warmup(1)
        self.lpd.warmup(1)
        self.ocr.warmup(1)

        self.tracker = create_tracker(None, effective_fps=self._fps)
        self.lpr_cascade = LprCascade(
            self.lpd,
            self.ocr,
            cam_id=self._cam_cfg.camera_id,
            logger=self._logger,
        )
        self.analytics = TrafficAnalyticsEngine(
            self._cam_cfg,
            frame_width=self._frame_wh[0],
            frame_height=self._frame_wh[1],
            logger=self._logger,
        )
        self.motion_gate = MotionGate(profile.motion_gate)
        self.store = store
        self.rerun_sink = rerun_sink

        self._motion_active_frames = 0
        self._had_active_tracks = False
        self._detector_runs = 0
        self._motion_skipped_frames = 0
        self._total_violations = 0
        self._latencies_ms: list[float] = []
        self._active_backend_desc = (
            f"veh={veh_runner.backend_name}|"
            f"lpd={lpd_runner.backend_name}|ocr={ocr_runner.backend_name}"
        )

    def _resolve_stage_models(
        self,
    ) -> dict[Literal["vehicle", "lpd", "ocr"], tuple[str, EdgeRuntimeBackend]]:
        stages: dict[Literal["vehicle", "lpd", "ocr"], tuple[str, EdgeRuntimeBackend]] = {
            "vehicle": (self._profile.vehicle_model_path, self._profile.backend),
            "lpd": (self._profile.lpd_model_path, self._profile.backend),
            "ocr": (self._profile.ocr_model_path, self._profile.backend),
        }
        if self._profile.backend != "trt_int8" or not self._profile.precision_gate_report_path:
            return stages

        report_path = Path(self._profile.precision_gate_report_path)
        if not report_path.is_file():
            return stages
        report = PrecisionGateReport.model_validate_json(report_path.read_text(encoding="utf-8"))
        for rec in report.records:
            if not rec.passed:
                fb = self._profile.fallback_fp16_paths.get(rec.stage)
                if fb and os.path.isfile(fb):
                    stages[rec.stage] = (fb, "trt_fp16")
                    self._logger.warning(
                        f"CV_MODEL_004 Precision Gate rejected INT8 for stage {rec.stage}; "
                        f"using FP16 fallback {fb}",
                        cam_id=self._cam_cfg.camera_id,
                        error_code=ErrorCode.CV_MODEL_004.value,
                    )
        return stages

    @property
    def backend_summary(self) -> str:
        return self._active_backend_desc

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_idx: int,
        ts_ms: int,
    ) -> tuple[AnalyticsFrameResult, TelemetrySnapshot]:
        """Run one frame through MotionGate, Adaptive Stride, LPR, Analytics, and sinks."""
        t0 = time.perf_counter()
        gate_dec = self.motion_gate.step(frame_bgr)
        did_detect = False

        if not gate_dec.should_detect:
            self._motion_skipped_frames += 1
            if self._had_active_tracks:
                tracks = self.tracker.predict_only(
                    frame_idx, ts_ms, frame_wh=self._frame_wh, is_stride_skip=False
                )
            else:
                tracks = []
        else:
            stride = self._profile.detect_stride
            run_det = (self._motion_active_frames % stride == 0) or (not self._had_active_tracks)
            self._motion_active_frames += 1
            if run_det:
                did_detect = True
                self._detector_runs += 1
                dets = self.detector.predict(frame_bgr)
                tracks = self.tracker.update(
                    dets, frame_idx=frame_idx, ts_ms=ts_ms, frame_wh=self._frame_wh
                )
            else:
                tracks = self.tracker.predict_only(
                    frame_idx, ts_ms, frame_wh=self._frame_wh, is_stride_skip=True
                )

        self._had_active_tracks = len(tracks) > 0
        active_ids = {int(t.track_id) for t in tracks}

        if did_detect or not self._profile.run_lpr_on_detect_only:
            plate_states = self.lpr_cascade.process_frame(frame_bgr, tracks, frame_idx=frame_idx)
        else:
            plate_states = self.lpr_cascade.prune_stale_tracks(active_ids, frame_idx=frame_idx)

        analytics = self.analytics.process_frame(
            tracks, plate_states, frame_idx=frame_idx, ts_ms=ts_ms
        )

        dur_ms = (time.perf_counter() - t0) * 1000.0
        self._latencies_ms.append(dur_ms)
        if len(self._latencies_ms) > 300:
            del self._latencies_ms[:-300]

        warm = self._latencies_ms[5:] if len(self._latencies_ms) > 5 else self._latencies_ms
        mean_ms = float(np.mean(warm)) if warm else max(dur_ms, 1e-3)
        inst_fps = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0
        p95_ms = float(np.percentile(warm, 95)) if warm else dur_ms

        self._total_violations += len(analytics.new_violations)
        confirmed_count = sum(1 for st in plate_states.values() if st.status == "CONFIRMED")

        if self.store is not None:
            self.store.record_flow_events(analytics.new_flow_events)
            self.store.record_violations(analytics.new_violations)
            self.store.apply_plate_updates(analytics.plate_updates)
            self.store.upsert_confirmed_plates(
                self._cam_cfg.camera_id, plate_states, frame_idx=frame_idx
            )

        if self.rerun_sink is not None:
            self.rerun_sink.log_frame(
                frame_bgr=frame_bgr,
                frame_idx=frame_idx,
                ts_ms=ts_ms,
                tracks=tracks,
                plate_states=plate_states,
                analytics=analytics,
                fps=inst_fps,
            )

        snap = TelemetrySnapshot(
            ts_iso=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            profile_name=self._profile.profile_name,
            backend=self._profile.backend,
            camera_id=self._cam_cfg.camera_id,
            frame_idx=frame_idx,
            detector_runs=self._detector_runs,
            motion_skipped_frames=self._motion_skipped_frames,
            effective_fps=round(inst_fps, 2),
            latency_p95_ms=round(p95_ms, 3),
            active_tracks=len(tracks),
            confirmed_plates=confirmed_count,
            total_violations=self._total_violations,
            peak_vram_mb=round(_sample_vram_mb(), 2)
            if (frame_idx % self._profile.telemetry_interval_frames == 0)
            else 0.0,
            peak_rss_mb=round(_peak_rss_mb(), 2),
        )
        if self.store is not None and (frame_idx % self._profile.telemetry_interval_frames == 0):
            self.store.record_telemetry(snap)

        if self._hub is not None and (frame_idx % self._profile.telemetry_interval_frames == 0):
            jpeg_b64: str | None = None
            if self._encode_hud_jpeg:
                import base64

                hud = draw_hud_overlay(
                    frame_bgr,
                    camera_cfg=self._cam_cfg,
                    tracks=tracks,
                    plate_states=plate_states,
                    analytics=analytics,
                    fps=inst_fps,
                    did_detect=did_detect,
                )
                ok, buf = cv2.imencode(".jpg", hud, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok:
                    jpeg_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            self._hub.publish(
                telemetry=snap,
                flow_totals=analytics.flow_totals,
                jpeg_b64=jpeg_b64,
            )

        return (analytics, snap)

    def build_summary(self, *, frames_processed: int) -> dict[str, Any]:
        """Compute aggregate performance metrics across the full run."""
        warm = self._latencies_ms[15:] if len(self._latencies_ms) > 15 else self._latencies_ms
        mean_ms = float(np.mean(warm)) if warm else 0.0
        p95_ms = float(np.percentile(warm, 95)) if warm else 0.0
        return {
            "profile_name": self._profile.profile_name,
            "backend": self._profile.backend,
            "backend_detail": self._active_backend_desc,
            "camera_id": self._cam_cfg.camera_id,
            "frames": frames_processed,
            "detector_runs": self._detector_runs,
            "motion_skipped_frames": self._motion_skipped_frames,
            "effective_fps": round(1000.0 / mean_ms, 2) if mean_ms > 0.0 else 0.0,
            "latency_mean_ms": round(mean_ms, 3),
            "latency_p95_ms": round(p95_ms, 3),
            "total_violations": self._total_violations,
            "flow_totals": self.analytics.line_counter.totals_snapshot(),
            "lpr_summary": self.lpr_cascade.summary_metrics(),
            "peak_vram_mb": round(_sample_vram_mb(), 2),
            "peak_rss_mb": round(_peak_rss_mb(), 2),
        }


def run_edge_pipeline_on_source(
    profile: EdgeProfileConfig,
    source_uri: str | Path,
    *,
    max_frames: int | None = None,
    store: SQLiteEventStore | None = None,
    hub: LiveFrameHub | None = None,
    encode_hud_jpeg: bool = False,
    on_frame: Callable[[AnalyticsFrameResult, TelemetrySnapshot], None] | None = None,
    logger: StructuredLogger | None = None,
) -> dict[str, Any]:
    """Convenience runner executing EdgeTrafficPipeline over a video file or RTSP stream."""
    from traffic_vn.runtime.ingest import create_video_source

    log = logger or get_logger("edge_runner")
    cam_cfg = load_camera_config(profile.camera_config_path)
    src = create_video_source(
        source_uri,
        ingest_kind=profile.ingest_kind,
        target_width=profile.target_width,
        target_height=profile.target_height,
        cam_id=cam_cfg.camera_id,
        logger=log,
    )
    owns_store = store is None
    active_store = store if store is not None else SQLiteEventStore(profile.db_path)
    rerun_sink = (
        RerunTrafficSink(profile.rerun_rrd_path, image_stride=profile.rerun_image_stride)
        if profile.rerun_rrd_path
        else None
    )
    pipeline = EdgeTrafficPipeline(
        profile,
        frame_width=src.width,
        frame_height=src.height,
        effective_fps=src.fps,
        store=active_store,
        rerun_sink=rerun_sink,
        hub=hub,
        encode_hud_jpeg=encode_hud_jpeg,
        logger=log,
    )
    frames_processed = 0
    try:
        with src:
            for vf in src:
                if max_frames is not None and vf.frame_idx >= max_frames:
                    break
                res, snap = pipeline.process_frame(
                    vf.frame_bgr, frame_idx=vf.frame_idx, ts_ms=vf.ts_ms
                )
                frames_processed += 1
                if on_frame is not None:
                    on_frame(res, snap)
    finally:
        if rerun_sink is not None:
            rerun_sink.close()
        if owns_store:
            active_store.close()

    summary = pipeline.build_summary(frames_processed=frames_processed)
    summary["ingest_active_kind"] = src.active_kind
    return summary
