"""VN Traffic Proxy Metrics evaluation harness on real IMG_0578/IMG_0577 clips."""

from __future__ import annotations

import argparse
import json
import math
import resource
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES  # noqa: E402
from traffic_vn.detectors.base import BaseDetector  # noqa: E402
from traffic_vn.schemas import Detection, ProxyMetricsReport, TrackerConfig, TrackState  # noqa: E402
from traffic_vn.tracking.factory import create_tracker  # noqa: E402


@dataclass(slots=True)
class _TrackLifecycle:
    track_id: int
    first_frame: int
    first_xyxy: tuple[float, float, float, float]
    last_xyxy: tuple[float, float, float, float]
    max_age: int


def _git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
        return proc.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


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
    # Linux ru_maxrss is in KiB
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def compute_proxy_metrics(
    *,
    per_frame_detections: Sequence[Sequence[Detection]],
    per_frame_tracks: Sequence[Sequence[TrackState]],
    frame_wh: tuple[int, int],
    warmup_frames: int = 15,
    det_latencies_ms: Sequence[float] = (),
    track_latencies_ms: Sequence[float] = (),
    peak_vram_mb: float = 0.0,
    peak_rss_mb: float = 0.0,
    param_count: int = 0,
    onnx_size_mb: float = 0.0,
) -> dict[str, Any]:
    """Compute VN traffic proxy metrics (excluding warmup_frames and long stationary stops)."""
    w, h = float(frame_wh[0]), float(frame_wh[1])
    lifecycles: dict[int, _TrackLifecycle] = {}

    for frame_tracks in per_frame_tracks:
        for trk in frame_tracks:
            lc = lifecycles.get(trk.track_id)
            if lc is None:
                lifecycles[trk.track_id] = _TrackLifecycle(
                    track_id=trk.track_id,
                    first_frame=trk.frame_idx,
                    first_xyxy=trk.xyxy,
                    last_xyxy=trk.xyxy,
                    max_age=trk.age_frames,
                )
            else:
                lc.last_xyxy = trk.xyxy
                if trk.age_frames > lc.max_age:
                    lc.max_age = trk.age_frames

    interior_new = 0
    short_ghosts = 0
    stationary_short_ghosts = 0
    x_min, x_max = 0.05 * w, 0.95 * w
    y_min, y_max = 0.05 * h, 0.95 * h

    for lc in lifecycles.values():
        fx1, fy1, fx2, fy2 = lc.first_xyxy
        fcx = 0.5 * (fx1 + fx2)
        fcy = 0.5 * (fy1 + fy2)
        if lc.first_frame >= warmup_frames and (x_min <= fcx <= x_max and y_min <= fcy <= y_max):
            interior_new += 1

        if lc.max_age < 5:
            short_ghosts += 1

        lx1, ly1, lx2, ly2 = lc.last_xyxy
        lcx = 0.5 * (lx1 + lx2)
        lcy = 0.5 * (ly1 + ly2)
        disp = math.hypot(lcx - fcx, lcy - fcy)
        if lc.max_age < 10 and disp < 10.0:
            stationary_short_ghosts += 1

    total_frames = len(per_frame_tracks)
    eval_frames = (total_frames - warmup_frames) if total_frames > warmup_frames else total_frames
    frag_rate = (interior_new / max(1, eval_frames)) * 1000.0
    total_tracks = len(lifecycles)

    class_dist: Counter[str] = Counter({name: 0 for name in CANONICAL_CLASSES.values()})
    det_ge_025 = 0
    det_low_band = 0
    for frame_dets in per_frame_detections:
        for det in frame_dets:
            if det.conf >= 0.25:
                det_ge_025 += 1
                class_dist[det.class_name] += 1
                if det.conf < 0.55:
                    det_low_band += 1

    total_det_sec = max(1e-9, sum(det_latencies_ms) / 1000.0)
    total_trk_sec = max(1e-9, sum(track_latencies_ms) / 1000.0)
    e2e_sec = max(1e-9, total_det_sec + total_trk_sec)

    return {
        "total_frames": total_frames,
        "total_confirmed_tracks": total_tracks,
        "track_fragmentation_rate_per_1k_frames": round(frag_rate, 3),
        "short_track_ghost_ratio": round(short_ghosts / max(1, total_tracks), 4),
        "stationary_short_ghost_ratio": round(stationary_short_ghosts / max(1, total_tracks), 4),
        "low_conf_detection_ratio": round(det_low_band / max(1, det_ge_025), 4),
        "detections_ge_025": det_ge_025,
        "class_distribution": dict(class_dist),
        "runtime_perf": {
            "fps": round(total_frames / e2e_sec, 2),
            "det_latency_p50_ms": round(float(np.percentile(det_latencies_ms, 50)), 3)
            if det_latencies_ms
            else 0.0,
            "det_latency_p95_ms": round(float(np.percentile(det_latencies_ms, 95)), 3)
            if det_latencies_ms
            else 0.0,
            "track_latency_p95_ms": round(float(np.percentile(track_latencies_ms, 95)), 3)
            if track_latencies_ms
            else 0.0,
            "peak_vram_mb": round(peak_vram_mb, 2),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "param_count": param_count,
            "onnx_size_mb": round(onnx_size_mb, 4),
        },
    }


def _probe_clip_stream(clip_path: Path) -> tuple[float, tuple[int, int]]:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open clip: {clip_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, (w, h)


def _iter_clip_frames(
    clip_path: Path,
    *,
    max_frames: int | None = None,
    step: int = 1,
) -> Iterator[tuple[int, int, np.ndarray]]:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open clip: {clip_path}")
    orig_idx = 0
    sampled_idx = 0
    try:
        while max_frames is None or orig_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if orig_idx % step == 0:
                yield sampled_idx, orig_idx, frame
                sampled_idx += 1
            orig_idx += 1
    finally:
        cap.release()


def _run_detector_and_tracker(
    detector: BaseDetector,
    clip_path: Path,
    *,
    frame_wh: tuple[int, int],
    native_fps: float,
    target_fps: float | None,
    onnx_size_mb: float,
    max_frames: int | None = None,
    tracker_kind: Literal["baseline_bytetrack", "cbiou_nsa", "perspective_cbiou_nsa"] = (
        "baseline_bytetrack"
    ),
) -> dict[str, Any]:
    step = 1 if target_fps is None else max(1, round(native_fps / target_fps))
    effective_fps = native_fps if target_fps is None else native_fps / step

    detector.warmup(5)
    vram_before = _sample_vram_mb()

    det_lat_ms: list[float] = []
    trk_lat_ms: list[float] = []
    per_frame_dets: list[list[Detection]] = []
    per_frame_tracks: list[list[TrackState]] = []

    tracker = create_tracker(TrackerConfig(kind=tracker_kind), effective_fps=effective_fps)
    peak_vram = vram_before

    for sampled_idx, orig_idx, frame in _iter_clip_frames(
        clip_path, max_frames=max_frames, step=step
    ):
        t0 = time.perf_counter()
        dets = detector.predict(frame)
        det_lat_ms.append((time.perf_counter() - t0) * 1000.0)

        ts_ms = round(orig_idx * 1000.0 / max(1.0, native_fps))
        t1 = time.perf_counter()
        tracks = tracker.update(dets, frame_idx=sampled_idx, ts_ms=ts_ms, frame_wh=frame_wh)
        trk_lat_ms.append((time.perf_counter() - t1) * 1000.0)

        per_frame_dets.append(dets)
        per_frame_tracks.append(tracks)
        if sampled_idx % 50 == 0:
            peak_vram = max(peak_vram, _sample_vram_mb())

    peak_vram = max(peak_vram, _sample_vram_mb())
    return compute_proxy_metrics(
        per_frame_detections=per_frame_dets,
        per_frame_tracks=per_frame_tracks,
        frame_wh=frame_wh,
        warmup_frames=15,
        det_latencies_ms=det_lat_ms,
        track_latencies_ms=trk_lat_ms,
        peak_vram_mb=peak_vram,
        peak_rss_mb=_peak_rss_mb(),
        param_count=detector.param_count,
        onnx_size_mb=onnx_size_mb,
    )


def main(argv: Sequence[str] | None = None) -> int:
    from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
    from traffic_vn.detectors.yolo_adapter import YOLO11nDetector

    parser = argparse.ArgumentParser(description="Run VN Traffic Proxy Metrics baseline.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/prepared/vn_clips/manifest.json"),
    )
    parser.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--onnx", type=Path, default=Path("models/yolo11n.onnx"))
    parser.add_argument(
        "--class-mode",
        choices=["auto", "coco", "canonical"],
        default="auto",
    )
    parser.add_argument(
        "--tracker",
        choices=["baseline_bytetrack", "cbiou_nsa", "perspective_cbiou_nsa"],
        default="baseline_bytetrack",
    )
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("eval/results/M1_vn_proxy_baseline.json"),
    )
    args = parser.parse_args(argv)

    allowed_splits = set(args.splits)
    clips = [
        c
        for c in json.loads(args.manifest.read_text(encoding="utf-8"))
        if c.get("split") in allowed_splits
    ]
    pt_det = YOLO11nDetector(weights=args.weights, device="cuda:0", class_mode=args.class_mode)
    if not args.onnx.is_file():
        pt_det.export_onnx(args.onnx)
    onnx_mb = args.onnx.stat().st_size / (1024.0 * 1024.0)
    onnx_cpu_det = OnnxNanoDetector(
        args.onnx, providers=["CPUExecutionProvider"], class_mode=args.class_mode
    )

    runs: dict[str, dict[str, Any]] = {}
    for clip in clips:
        clip_id = str(clip["clip_id"])
        clip_path = args.manifest.parent / f"{clip_id}.mp4"
        fps, frame_wh = _probe_clip_stream(clip_path)

        runs[f"{clip_id}_gpu_native"] = _run_detector_and_tracker(
            pt_det,
            clip_path,
            frame_wh=frame_wh,
            native_fps=fps,
            target_fps=None,
            onnx_size_mb=onnx_mb,
            max_frames=args.max_frames,
            tracker_kind=args.tracker,
        )
        runs[f"{clip_id}_gpu_10fps"] = _run_detector_and_tracker(
            pt_det,
            clip_path,
            frame_wh=frame_wh,
            native_fps=fps,
            target_fps=10.0,
            onnx_size_mb=onnx_mb,
            max_frames=args.max_frames,
            tracker_kind=args.tracker,
        )
        runs[f"{clip_id}_onnx_cpu_10fps"] = _run_detector_and_tracker(
            onnx_cpu_det,
            clip_path,
            frame_wh=frame_wh,
            native_fps=fps,
            target_fps=10.0,
            onnx_size_mb=onnx_mb,
            max_frames=args.max_frames,
            tracker_kind=args.tracker,
        )

    report = ProxyMetricsReport(
        git_sha=_git_sha(),
        created_at_iso=datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        runs=runs,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
