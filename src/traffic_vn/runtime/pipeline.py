"""End-to-end EdgeTrafficPipeline combining ingest, backends, stride, MotionGate, and analytics."""

from __future__ import annotations

import base64
import contextlib
import os
import resource
import threading
import time
from collections.abc import Callable, Mapping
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
from traffic_vn.lpr.async_worker import AsyncLprWorker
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

_NVML_HANDLE: Any | None = None
_NVML_UNAVAILABLE = False


def _sample_vram_mb() -> float:
    global _NVML_HANDLE, _NVML_UNAVAILABLE
    if _NVML_UNAVAILABLE:
        return 0.0
    try:
        import pynvml

        if _NVML_HANDLE is None:
            pynvml.nvmlInit()
            _NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(_NVML_HANDLE)
        return float(info.used) / (1024.0 * 1024.0)
    except Exception:
        _NVML_UNAVAILABLE = True
        return 0.0


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


_HUD_CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (60, 215, 110),  # motorbike - bright emerald
    1: (255, 175, 40),  # car - sky blue
    2: (220, 90, 230),  # bus - magenta
    3: (0, 155, 255),  # truck - amber orange
    4: (210, 220, 40),  # bicycle - cyan
    5: (240, 195, 110),  # person - crisp sky lavender
}


def _extract_confirmed_violations(analytics: AnalyticsFrameResult) -> dict[int, str]:
    violated: dict[int, str] = {}
    for key, state in analytics.active_fsm_states.items():
        if state != "CONFIRMED" or not key.startswith("t"):
            continue
        parts = key.split(":", 2)
        if len(parts) >= 2 and parts[0][1:].isdigit():
            violated.setdefault(int(parts[0][1:]), parts[1])
    for ev in analytics.new_violations:
        violated[int(ev.track_id)] = ev.violation_type
    return violated


def _draw_pill_label(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    *,
    bg_color: tuple[int, int, int],
    fg_color: tuple[int, int, int],
    font_scale: float,
    occupied: list[tuple[int, int, int, int]] | None,
) -> None:
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, round(font_scale * 2.2))
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pw, ph = tw + 10, th + baseline + 6
    px1 = max(2, min(w - pw - 2, x))
    py1 = max(2, min(h - ph - 2, y - ph))

    if occupied is not None:
        for _ in range(4):
            py2 = py1 + ph
            px2 = px1 + pw
            hit = next(
                (
                    r
                    for r in occupied
                    if not (px2 <= r[0] or px1 >= r[2] or py2 <= r[1] or py1 >= r[3])
                ),
                None,
            )
            if hit is None:
                break
            if hit[1] - ph - 2 >= 2:
                py1 = hit[1] - ph - 2
            elif hit[3] + ph + 2 <= h - 2:
                py1 = hit[3] + 2
            else:
                break

    px2, py2 = min(w - 2, px1 + pw), min(h - 2, py1 + ph)
    if occupied is not None:
        occupied.append((px1, py1, px2, py2))
    cv2.rectangle(canvas, (px1, py1), (px2, py2), bg_color, -1)
    cv2.putText(
        canvas,
        text,
        (px1 + 5, py2 - baseline - 3),
        font,
        font_scale,
        fg_color,
        thickness,
        cv2.LINE_AA,
    )


def draw_hud_overlay(
    frame_bgr: np.ndarray,
    *,
    camera_cfg: CameraCalibrationConfig,
    tracks: list[TrackState],
    plate_states: dict[int, TrackPlateState],
    analytics: AnalyticsFrameResult,
    fps: float,
    did_detect: bool,
    show_plates: bool = False,
    global_ids: Mapping[int, str] | None = None,
    max_width: int = 1280,
) -> np.ndarray:
    """Render readable headless HUD overlay (downscaled to max_width px) without imshow."""
    orig_h, orig_w = frame_bgr.shape[:2]
    target_max_w = max(64, int(max_width))
    if orig_w > target_max_w:
        scale = float(target_max_w) / float(orig_w)
        out_h = max(2, int(round(orig_h * scale)))
        canvas = cv2.resize(frame_bgr, (target_max_w, out_h), interpolation=cv2.INTER_LINEAR)
    else:
        scale = 1.0
        canvas = frame_bgr.copy()

    h, w = canvas.shape[:2]
    font_scale = max(0.36 if w < 640 else 0.44, min(0.68, w / 1920.0 * 0.65))
    banner_h = 28 if w < 640 else 40
    violated_tracks = _extract_confirmed_violations(analytics)
    occupied: list[tuple[int, int, int, int]] | None = (
        [(8, 8, min(w - 8, 700), banner_h)] if len(tracks) <= 35 else None
    )

    for line in camera_cfg.counting_lines:
        p1 = (round(line.p1_norm[0] * w), round(line.p1_norm[1] * h))
        p2 = (round(line.p2_norm[0] * w), round(line.p2_norm[1] * h))
        cv2.line(canvas, p1, p2, (0, 215, 255), 2, cv2.LINE_AA)
        line_counts = analytics.flow_totals.get(line.line_id, {})
        out_tot = sum(line_counts.get(line.out_label, {}).values())
        in_tot = sum(line_counts.get(line.in_label, {}).values())
        _draw_pill_label(
            canvas,
            f"OUT:{out_tot} IN:{in_tot}",
            p1[0] + 6,
            p1[1] - 4,
            bg_color=(20, 24, 34),
            fg_color=(0, 215, 255),
            font_scale=font_scale * 0.9,
            occupied=occupied,
        )

    for tr in tracks:
        x1, y1, x2, y2 = (round(v * scale) for v in tr.xyxy)
        v_type = violated_tracks.get(int(tr.track_id))
        if v_type is not None:
            box_color = (0, 0, 255)
            thickness = 3
        elif tr.time_since_update > 0:
            box_color = (160, 160, 80)
            thickness = 1
        else:
            box_color = _HUD_CLASS_COLORS.get(int(tr.class_id), (60, 220, 60))
            thickness = 2

        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, thickness)
        cls_name = CANONICAL_CLASSES[int(tr.class_id)]
        parts = [f"#{tr.track_id}"]
        gid = global_ids.get(int(tr.track_id)) if global_ids is not None else None
        if gid:
            parts.append(gid)
        parts.append(cls_name)
        sp = analytics.speeds.get(tr.track_id)
        if sp is not None and sp.speed_kmh is not None and int(tr.class_id) != 5:
            parts.append(f"{sp.speed_kmh:.0f}km/h")
        if v_type is not None:
            parts.append(f"[{v_type}]")

        _draw_pill_label(
            canvas,
            " ".join(parts),
            x1,
            y1 - 2,
            bg_color=(0, 0, 195) if v_type is not None else (18, 22, 30),
            fg_color=(255, 255, 255) if v_type is not None else box_color,
            font_scale=font_scale,
            occupied=occupied,
        )
        if show_plates:
            ps = plate_states.get(tr.track_id)
            if ps is not None and ps.status == "CONFIRMED" and ps.plate_text:
                _draw_pill_label(
                    canvas,
                    ps.plate_text,
                    x1,
                    y2 + 2,
                    bg_color=(0, 215, 255),
                    fg_color=(10, 10, 10),
                    font_scale=font_scale * 0.95,
                    occupied=occupied,
                )

    flow_sum = sum(
        sum(cls_map.values())
        for dir_map in analytics.flow_totals.values()
        for cls_map in dir_map.values()
    )
    banner = (
        f"{camera_cfg.camera_id} | {fps:.1f} FPS | det={'ON' if did_detect else 'SKIP'} | "
        f"trk={len(tracks)} | flow={flow_sum} | vio={len(violated_tracks)}"
    )
    banner_y = 22 if w < 640 else 30
    banner_thick = 1 if w < 640 else 2
    cv2.rectangle(canvas, (8, 8), (min(w - 8, 700), banner_h), (15, 20, 32), -1)
    cv2.putText(
        canvas,
        banner,
        (14, banner_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        min(0.62, font_scale * 1.1),
        (245, 248, 255),
        banner_thick,
        cv2.LINE_AA,
    )
    return canvas


def encode_hud_jpeg(
    frame_bgr: np.ndarray,
    *,
    camera_cfg: CameraCalibrationConfig,
    tracks: list[TrackState],
    plate_states: dict[int, TrackPlateState],
    analytics: AnalyticsFrameResult,
    fps: float,
    did_detect: bool,
    show_plates: bool = False,
    global_ids: Mapping[int, str] | None = None,
    encode_jpeg: bool = True,
    jpeg_quality: int = 68,
    max_width: int = 1280,
) -> tuple[np.ndarray, bytes | None]:
    """Render HUD overlay and optionally encode it as JPEG bytes."""
    canvas = draw_hud_overlay(
        frame_bgr,
        camera_cfg=camera_cfg,
        tracks=tracks,
        plate_states=plate_states,
        analytics=analytics,
        fps=fps,
        did_detect=did_detect,
        show_plates=show_plates,
        global_ids=global_ids,
        max_width=max_width,
    )
    if not encode_jpeg:
        return (canvas, None)
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    return (canvas, buf.tobytes() if ok else None)


class LiveFrameHub:
    """Thread-safe non-blocking latest HUD JPEG and state holder for MJPEG/WS streaming."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._seq = 0
        self._payload: dict[str, Any] | None = None
        self._jpeg_bytes: bytes | None = None
        self._jpeg_b64: str | None = None
        self._viewers = 0

    def add_viewer(self) -> None:
        """Increment the active viewer count in a thread-safe manner."""
        with self._cond:
            self._viewers += 1

    def remove_viewer(self) -> None:
        """Decrement the active viewer count in a thread-safe manner."""
        with self._cond:
            self._viewers = max(0, self._viewers - 1)

    @property
    def has_viewers(self) -> bool:
        """Return True when at least one MJPEG or WebSocket viewer is connected."""
        with self._cond:
            return self._viewers > 0

    def publish(
        self,
        *,
        telemetry: TelemetrySnapshot,
        flow_totals: dict[str, Any],
        jpeg_bytes: bytes | None = None,
        jpeg_b64: str | None = None,
    ) -> None:
        """Publish latest telemetry, flow totals, and optional JPEG frame."""
        payload = {
            "telemetry": telemetry.model_dump(),
            "flow_totals": flow_totals,
        }
        with self._cond:
            self._seq += 1
            self._payload = payload
            self._jpeg_bytes = jpeg_bytes
            self._jpeg_b64 = jpeg_b64
            self._cond.notify_all()

    def get_jpeg_if_newer(self, last_seq: int) -> tuple[int, bytes | None]:
        """Non-blocking check returning (seq, jpeg_bytes) when seq > last_seq."""
        with self._cond:
            if self._seq <= last_seq:
                return (self._seq, None)
            if self._jpeg_bytes is None and self._jpeg_b64 is not None:
                self._jpeg_bytes = base64.b64decode(self._jpeg_b64)
            return (self._seq, self._jpeg_bytes)

    def wait_for_jpeg(self, last_seq: int, timeout_sec: float = 1.0) -> tuple[int, bytes | None]:
        """Block until a newer frame sequence arrives or timeout expires."""
        with self._cond:
            if self._seq <= last_seq:
                self._cond.wait(timeout=max(0.0, float(timeout_sec)))
            if self._seq <= last_seq:
                return (self._seq, None)
            if self._jpeg_bytes is None and self._jpeg_b64 is not None:
                self._jpeg_bytes = base64.b64decode(self._jpeg_b64)
            return (self._seq, self._jpeg_bytes)

    def snapshot(self, *, include_frame: bool = True) -> tuple[int, dict[str, Any]]:
        """Return latest sequence and telemetry dict, lazily base64-encoding JPEG if requested."""
        with self._cond:
            if self._payload is None:
                return (self._seq, {})
            frame_b64: str | None = None
            if include_frame:
                if self._jpeg_b64 is None and self._jpeg_bytes is not None:
                    self._jpeg_b64 = base64.b64encode(self._jpeg_bytes).decode("ascii")
                frame_b64 = self._jpeg_b64
            payload = {
                "seq": self._seq,
                "telemetry": self._payload.get("telemetry"),
                "flow_totals": self._payload.get("flow_totals"),
                "frame_jpeg_b64": frame_b64,
            }
            return (self._seq, payload)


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
        hud_publish_stride: int = 1,
        skip_hud_when_idle: bool = False,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._profile = profile
        self._logger = logger or get_logger("edge_pipeline")
        self._cam_cfg = load_camera_config(profile.camera_config_path)
        self._frame_wh = (int(frame_width), int(frame_height))
        self._fps = float(effective_fps)
        self._encode_hud_jpeg = encode_hud_jpeg
        self._hud_publish_stride = max(1, int(hud_publish_stride))
        self._skip_hud_when_idle = bool(skip_hud_when_idle)
        self._hub = hub

        resolved_models = self._resolve_stage_models()
        veh_runner = create_tensor_runner(
            resolved_models["vehicle"][0], resolved_models["vehicle"][1], hard_cap=3_000_000
        )
        self.detector = OnnxNanoDetector(
            runner=veh_runner,
            model_name=Path(resolved_models["vehicle"][0]).stem,
            conf_floor=0.15,
            iou_thres=0.60,
            conf_floor_by_class={0: 0.16, 1: 0.18, 2: 0.18, 3: 0.18, 4: 0.12, 5: 0.15},
            class_mode="canonical",
            traffic_postprocess=True,
            suppress_riders=False,
            logger=self._logger,
        )
        self.detector.warmup(1)

        self.tracker = create_tracker(None, effective_fps=self._fps)
        self.lpd: OnnxLpdPoseDetector | None = None
        self.ocr: OnnxPlateOcr | None = None
        self.lpr_cascade: LprCascade | None = None
        self._async_lpr: AsyncLprWorker | None = None
        if profile.enable_lpr:
            lpd_runner = create_tensor_runner(
                resolved_models["lpd"][0], resolved_models["lpd"][1], hard_cap=3_000_000
            )
            ocr_runner = create_tensor_runner(
                resolved_models["ocr"][0], resolved_models["ocr"][1], hard_cap=2_000_000
            )
            self.lpd = OnnxLpdPoseDetector(
                runner=lpd_runner,
                model_name=Path(resolved_models["lpd"][0]).stem,
                logger=self._logger,
            )
            self.ocr = OnnxPlateOcr(
                runner=ocr_runner,
                use_beam_search=profile.ocr_decoder == "beam",
                logger=self._logger,
            )
            self.lpd.warmup(1)
            self.ocr.warmup(1)
            self.lpr_cascade = LprCascade(
                self.lpd,
                self.ocr,
                trigger_cfg=profile.lpr_trigger,
                voting_cfg=profile.lpr_voting,
                cam_id=self._cam_cfg.camera_id,
                logger=self._logger,
            )
            if profile.async_lpr:
                self._async_lpr = AsyncLprWorker(self.lpr_cascade)
            lpr_async_tag = "|lpr_async=1" if self._async_lpr is not None else ""
            lpr_desc = (
                f"|lpd={lpd_runner.backend_name}|ocr={ocr_runner.backend_name}{lpr_async_tag}"
            )
        else:
            lpr_desc = "|lpr=disabled"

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
        self._confirmed_plate_track_ids: set[int] = set()
        self._last_frame_idx = 0
        self._latencies_ms: list[float] = []
        self._active_backend_desc = f"veh={veh_runner.backend_name}{lpr_desc}"
        self._closed = False

    def _resolve_stage_models(
        self,
    ) -> dict[Literal["vehicle", "lpd", "ocr"], tuple[str, EdgeRuntimeBackend]]:
        stages: dict[Literal["vehicle", "lpd", "ocr"], tuple[str, EdgeRuntimeBackend]] = {
            "vehicle": (
                self._profile.vehicle_model_path,
                self._profile.vehicle_backend or self._profile.backend,
            ),
            "lpd": (
                self._profile.lpd_model_path,
                self._profile.lpd_backend or self._profile.backend,
            ),
            "ocr": (
                self._profile.ocr_model_path,
                self._profile.ocr_backend or self._profile.backend,
            ),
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
        self._last_frame_idx = max(self._last_frame_idx, int(frame_idx))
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

        if self.lpr_cascade is None:
            plate_states: dict[int, TrackPlateState] = {}
        elif self._async_lpr is not None:
            if did_detect or not self._profile.run_lpr_on_detect_only:
                self._async_lpr.submit(frame_bgr, tracks, frame_idx=frame_idx)
            plate_states = self._async_lpr.latest_states()
        elif did_detect or not self._profile.run_lpr_on_detect_only:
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
        for tid, st in plate_states.items():
            if st.status == "CONFIRMED" and st.plate_text:
                self._confirmed_plate_track_ids.add(int(tid))
        confirmed_count = len(self._confirmed_plate_track_ids)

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

        if self._hub is not None and (frame_idx % self._hud_publish_stride == 0):
            jpeg_bytes: bytes | None = None
            should_encode = self._encode_hud_jpeg and (
                not self._skip_hud_when_idle or self._hub.has_viewers
            )
            if should_encode:
                _, jpeg_bytes = encode_hud_jpeg(
                    frame_bgr,
                    camera_cfg=self._cam_cfg,
                    tracks=tracks,
                    plate_states=plate_states,
                    analytics=analytics,
                    fps=inst_fps,
                    did_detect=did_detect,
                )
            self._hub.publish(
                telemetry=snap,
                flow_totals=analytics.flow_totals,
                jpeg_bytes=jpeg_bytes,
            )

        return (analytics, snap)

    def close(self) -> None:
        """Stop background workers cleanly so cascade metrics are safe to summarize."""
        if self._closed:
            return
        self._closed = True
        if self._async_lpr is not None:
            self._async_lpr.wait_idle(timeout_sec=1.5)
            final_states = self._async_lpr.latest_states()
            for tid, st in final_states.items():
                if st.status == "CONFIRMED" and st.plate_text:
                    self._confirmed_plate_track_ids.add(int(tid))
            if self.store is not None and final_states:
                self.store.upsert_confirmed_plates(
                    self._cam_cfg.camera_id, final_states, frame_idx=self._last_frame_idx
                )
            self._async_lpr.close()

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
            "lpr_summary": (
                self.lpr_cascade.summary_metrics()
                if self.lpr_cascade is not None
                else {"enabled": False}
            ),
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
    hud_publish_stride: int = 1,
    skip_hud_when_idle: bool = False,
    on_frame: Callable[[AnalyticsFrameResult, TelemetrySnapshot], None] | None = None,
    logger: StructuredLogger | None = None,
) -> dict[str, Any]:
    """Convenience runner executing EdgeTrafficPipeline over a video file or RTSP stream."""
    from traffic_vn.runtime.ingest import create_video_source

    log = logger or get_logger("edge_runner")
    cam_cfg = load_camera_config(profile.camera_config_path)
    owns_store = store is None
    frames_processed = 0
    with contextlib.ExitStack() as stack:
        src = create_video_source(
            source_uri,
            ingest_kind=profile.ingest_kind,
            target_width=profile.target_width,
            target_height=profile.target_height,
            cam_id=cam_cfg.camera_id,
            logger=log,
        )
        stack.callback(src.close)

        if owns_store:
            active_store = stack.enter_context(SQLiteEventStore(profile.db_path))
        else:
            assert store is not None
            active_store = store

        rerun_sink: RerunTrafficSink | None = None
        if profile.rerun_rrd_path:
            rerun_sink = RerunTrafficSink(
                profile.rerun_rrd_path, image_stride=profile.rerun_image_stride
            )
            stack.callback(rerun_sink.close)

        pipeline = EdgeTrafficPipeline(
            profile,
            frame_width=src.width,
            frame_height=src.height,
            effective_fps=src.fps,
            store=active_store,
            rerun_sink=rerun_sink,
            hub=hub,
            encode_hud_jpeg=encode_hud_jpeg,
            hud_publish_stride=hud_publish_stride,
            skip_hud_when_idle=skip_hud_when_idle,
            logger=log,
        )
        stack.callback(pipeline.close)

        for vf in src:
            if max_frames is not None and vf.frame_idx >= max_frames:
                break
            res, snap = pipeline.process_frame(vf.frame_bgr, frame_idx=vf.frame_idx, ts_ms=vf.ts_ms)
            frames_processed += 1
            if on_frame is not None:
                on_frame(res, snap)

        pipeline.close()
        summary = pipeline.build_summary(frames_processed=frames_processed)
        summary["ingest_active_kind"] = src.active_kind
    return summary
