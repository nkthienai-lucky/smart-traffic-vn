"""M5 Benchmark Suite: Dual-Profile Edge Matrix (GPU TRT FP16/INT8 vs CPU OpenVINO/ORT) + Soak."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from traffic_vn.analytics.homography import load_camera_config  # noqa: E402
from traffic_vn.runtime.ingest import create_video_source  # noqa: E402
from traffic_vn.runtime.pipeline import (  # noqa: E402
    EdgeTrafficPipeline,
    _peak_rss_mb,
    _sample_vram_mb,
    run_edge_pipeline_on_source,
)
from traffic_vn.runtime.rerun_sink import RerunTrafficSink  # noqa: E402
from traffic_vn.runtime.storage import SQLiteEventStore  # noqa: E402
from traffic_vn.schemas import EdgeProfileConfig, MotionGateConfig  # noqa: E402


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


def _artifact_bundle_mb(paths: Sequence[Path]) -> float:
    total = 0
    for p in paths:
        if p.is_file():
            total += p.stat().st_size
            if p.suffix.lower() == ".xml":
                bin_p = p.with_suffix(".bin")
                if bin_p.is_file():
                    total += bin_p.stat().st_size
    return round(total / (1024.0 * 1024.0), 3)


def _run_profile_clip(
    profile: EdgeProfileConfig,
    clip_path: Path,
    *,
    max_frames: int,
    model_paths_for_size: Sequence[Path],
) -> dict[str, Any]:
    res = run_edge_pipeline_on_source(profile, clip_path, max_frames=max_frames)
    res["bundle_size_mb"] = _artifact_bundle_mb(model_paths_for_size)
    return res


def run_soak_test(
    *,
    clip_path: Path,
    camera_cfg_path: Path,
    work_dir: Path,
    total_frames: int = 1800,
) -> dict[str, Any]:
    """Run continuous 1,800-frame GPU TRT FP16 + WAL + Rerun soak test checking RSS/VRAM drift."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    db_path = work_dir / "soak_events.db"
    rrd_path = work_dir / "soak_trace.rrd"
    profile = EdgeProfileConfig(
        profile_name="m5_soak_gpu_fp16",
        backend="trt_fp16",
        ingest_kind="nvdec",
        detect_stride=1,
        run_lpr_on_detect_only=True,
        motion_gate=MotionGateConfig(enabled=False),
        camera_config_path=str(camera_cfg_path),
        vehicle_model_path="models/trt/yolo11n_vn_e1.fp16.engine",
        lpd_model_path="models/trt/lpd_pose_4corner.fp16.engine",
        ocr_model_path="models/trt/lpr_ocr_nano.fp16.engine",
        db_path=str(db_path),
        telemetry_interval_frames=30,
        rerun_rrd_path=str(rrd_path),
        rerun_image_stride=4,
    )
    cam_cfg = load_camera_config(camera_cfg_path)

    probe_src = create_video_source(clip_path, ingest_kind="nvdec", cam_id=cam_cfg.camera_id)
    w, h, fps = probe_src.width, probe_src.height, probe_src.fps
    probe_src.close()

    store = SQLiteEventStore(db_path)
    sink = RerunTrafficSink(rrd_path, app_id="smart_traffic_soak", image_stride=4)
    pipeline = EdgeTrafficPipeline(
        profile,
        frame_width=w,
        frame_height=h,
        effective_fps=fps,
        store=store,
        rerun_sink=sink,
    )

    checkpoints: dict[str, dict[str, Any]] = {}
    checkpoint_targets = {300, 900, total_frames}
    global_idx = 0
    ingest_kind_used = ""
    t_start = time.perf_counter()

    try:
        while global_idx < total_frames:
            src = create_video_source(clip_path, ingest_kind="nvdec", cam_id=cam_cfg.camera_id)
            with src:
                for vf in src:
                    if global_idx >= total_frames:
                        break
                    ts_ms = round(global_idx * 1000.0 / max(1.0, fps))
                    _, snap = pipeline.process_frame(
                        vf.frame_bgr, frame_idx=global_idx, ts_ms=ts_ms
                    )
                    global_idx += 1
                    ingest_kind_used = src.active_kind
                    if global_idx in checkpoint_targets:
                        checkpoints[str(global_idx)] = {
                            "effective_fps": snap.effective_fps,
                            "latency_p95_ms": snap.latency_p95_ms,
                            "rss_mb": round(_peak_rss_mb(), 2),
                            "vram_mb": round(_sample_vram_mb(), 2),
                            "active_tracks": snap.active_tracks,
                            "total_violations": snap.total_violations,
                        }
    finally:
        sink.close()
        journal_mode = store.query_journal_mode()
        row_counts = store.row_counts()
        store.close()

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    rss_300 = float(checkpoints.get("300", {}).get("rss_mb", 0.0))
    rss_end = float(checkpoints.get(str(total_frames), {}).get("rss_mb", 0.0))
    summary = pipeline.build_summary(frames_processed=global_idx)
    rrd_size_mb = (
        round(rrd_path.stat().st_size / (1024.0 * 1024.0), 3) if rrd_path.is_file() else 0.0
    )

    return {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "clip": str(clip_path),
        "frames_completed": global_idx,
        "elapsed_sec": elapsed_sec,
        "ingest_active_kind": ingest_kind_used,
        "overall_effective_fps": summary["effective_fps"],
        "overall_latency_p95_ms": summary["latency_p95_ms"],
        "checkpoints": checkpoints,
        "rss_drift_300_to_end_mb": round(rss_end - rss_300, 2),
        "db_journal_mode": journal_mode,
        "db_row_counts": row_counts,
        "rrd_size_mb": rrd_size_mb,
        "flow_totals": summary["flow_totals"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark M5 GPU TRT vs CPU OpenVINO + Soak Test."
    )
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--soak-frames", type=int, default=1800)
    parser.add_argument("--skip-soak", action="store_true")
    parser.add_argument(
        "--out-bench-json",
        type=Path,
        default=Path("eval/results/M5_edge_profiles_benchmark.json"),
    )
    parser.add_argument(
        "--out-soak-json",
        type=Path,
        default=Path("eval/results/M5_soak_test.json"),
    )
    args = parser.parse_args(argv)

    work_dir = Path("runs/m5_bench")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    clips = [
        (
            "vid1908_img0578_1080p",
            Path("data/prepared/vn_clips/vid1908_img0578_val_01.mp4"),
            Path("configs/cameras/vid1908_img0578.yaml"),
        ),
        (
            "vid2107_113031_4k",
            Path("data/prepared/vn_clips/vid2107_113031_test_01.mp4"),
            Path("configs/cameras/vid2107_113031.yaml"),
        ),
    ]

    fp16_paths = [
        Path("models/trt/yolo11n_vn_e1.fp16.engine"),
        Path("models/trt/lpd_pose_4corner.fp16.engine"),
        Path("models/trt/lpr_ocr_nano.fp16.engine"),
    ]
    int8_paths = [
        Path("models/trt/yolo11n_vn_e1.int8.engine"),
        Path("models/trt/lpd_pose_4corner.int8.engine"),
        Path("models/trt/lpr_ocr_nano.int8.engine"),
    ]
    ov_paths = [
        Path("models/openvino/yolo11n_vn_e1.xml"),
        Path("models/openvino/lpd_pose_4corner.xml"),
        Path("models/openvino/lpr_ocr_nano.xml"),
    ]
    onnx_paths = [
        Path("models/yolo11n_vn_e1.onnx"),
        Path("models/lpd_pose_4corner.onnx"),
        Path("models/lpr_ocr_nano.onnx"),
    ]

    bench_results: dict[str, dict[str, Any]] = {}
    for clip_key, clip_path, cam_yaml in clips:
        per_clip: dict[str, Any] = {}

        # 1. Profile A GPU: NVDEC + TensorRT FP16
        prof_fp16 = EdgeProfileConfig(
            profile_name="profile_a_gpu_trt_fp16",
            backend="trt_fp16",
            ingest_kind="nvdec",
            detect_stride=1,
            motion_gate=MotionGateConfig(enabled=False),
            camera_config_path=str(cam_yaml),
            vehicle_model_path=str(fp16_paths[0]),
            lpd_model_path=str(fp16_paths[1]),
            ocr_model_path=str(fp16_paths[2]),
            db_path=str(work_dir / f"{clip_key}_fp16.db"),
        )
        per_clip["profile_a_gpu_trt_fp16"] = _run_profile_clip(
            prof_fp16, clip_path, max_frames=args.max_frames, model_paths_for_size=fp16_paths
        )

        # 2. Profile A-INT8 (Precision Gated CV_MODEL_004)
        prof_int8 = EdgeProfileConfig(
            profile_name="profile_a_gpu_trt_int8_gated",
            backend="trt_int8",
            ingest_kind="nvdec",
            detect_stride=1,
            motion_gate=MotionGateConfig(enabled=False),
            camera_config_path=str(cam_yaml),
            vehicle_model_path=str(int8_paths[0]),
            lpd_model_path=str(int8_paths[1]),
            ocr_model_path=str(int8_paths[2]),
            fallback_fp16_paths={
                "vehicle": str(fp16_paths[0]),
                "lpd": str(fp16_paths[1]),
                "ocr": str(fp16_paths[2]),
            },
            precision_gate_report_path="eval/results/M5_precision_gate_int8.json",
            db_path=str(work_dir / f"{clip_key}_int8.db"),
        )
        per_clip["profile_a_gpu_trt_int8_gated"] = _run_profile_clip(
            prof_int8, clip_path, max_frames=args.max_frames, model_paths_for_size=int8_paths
        )

        # 3. Profile B CPU: OpenVINO IR + Adaptive Stride=3 + MotionGate (1280x720)
        prof_ov = EdgeProfileConfig(
            profile_name="profile_b_cpu_openvino_stride3",
            backend="openvino_cpu",
            ingest_kind="opencv",
            target_width=1280,
            target_height=720,
            detect_stride=3,
            motion_gate=MotionGateConfig(enabled=True, hold_frames=8, max_skip_frames=15),
            camera_config_path=str(cam_yaml),
            vehicle_model_path=str(ov_paths[0]),
            lpd_model_path=str(ov_paths[1]),
            ocr_model_path=str(ov_paths[2]),
            db_path=str(work_dir / f"{clip_key}_ov.db"),
        )
        per_clip["profile_b_cpu_openvino_stride3"] = _run_profile_clip(
            prof_ov, clip_path, max_frames=args.max_frames, model_paths_for_size=ov_paths
        )

        # 4. Profile B CPU comparison: ONNX Runtime CPU + Adaptive Stride=3 (1280x720)
        prof_ort = prof_ov.model_copy(
            update={
                "profile_name": "profile_b_cpu_onnx_stride3",
                "backend": "onnx_cpu",
                "vehicle_model_path": str(onnx_paths[0]),
                "lpd_model_path": str(onnx_paths[1]),
                "ocr_model_path": str(onnx_paths[2]),
                "db_path": str(work_dir / f"{clip_key}_ort.db"),
            }
        )
        per_clip["profile_b_cpu_onnx_stride3"] = _run_profile_clip(
            prof_ort, clip_path, max_frames=args.max_frames, model_paths_for_size=onnx_paths
        )

        bench_results[clip_key] = per_clip

    bench_report = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "max_frames_per_clip": args.max_frames,
        "clips": bench_results,
    }
    args.out_bench_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_bench_json.write_text(json.dumps(bench_report, indent=2), encoding="utf-8")

    out_summary: dict[str, str] = {"benchmark": str(args.out_bench_json)}
    if not args.skip_soak:
        soak_rep = run_soak_test(
            clip_path=Path("data/prepared/vn_clips/vid1908_img0578_val_01.mp4"),
            camera_cfg_path=Path("configs/cameras/vid1908_img0578.yaml"),
            work_dir=Path("runs/m5_soak"),
            total_frames=args.soak_frames,
        )
        args.out_soak_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_soak_json.write_text(json.dumps(soak_rep, indent=2), encoding="utf-8")
        out_summary["soak_test"] = str(args.out_soak_json)

    print(json.dumps(out_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
