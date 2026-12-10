"""Comprehensive V2 Upgrade Benchmark: Detector E1 vs V2, Rust Tracker Parity, & 4-Stream B=4."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np  # noqa: E402

from eval.bench_visdrone_b0 import (  # noqa: E402
    _evaluate_trackeval,
    _read_seqinfo,
    prepare_subsampled_visdrone_gt,
)
from eval.det_metrics import evaluate_yolo_val_split  # noqa: E402
from eval.proxy_metrics import (  # noqa: E402
    _iter_clip_frames,
    _probe_clip_stream,
    compute_proxy_metrics,
)
from traffic_vn.analytics.homography import load_camera_config  # noqa: E402
from traffic_vn.analytics.pipeline import TrafficAnalyticsEngine  # noqa: E402
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector  # noqa: E402
from traffic_vn.lpr.async_worker import AsyncLprWorker  # noqa: E402
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector  # noqa: E402
from traffic_vn.lpr.ocr_onnx_adapter import OnnxPlateOcr  # noqa: E402
from traffic_vn.lpr.pipeline import LprCascade  # noqa: E402
from traffic_vn.runtime.backends import (  # noqa: E402
    TensorRunner,
    create_tensor_runner,
    load_edge_profile,
)
from traffic_vn.runtime.ingest import create_video_source  # noqa: E402
from traffic_vn.runtime.pipeline import (  # noqa: E402
    _sample_vram_mb,
    run_edge_pipeline_on_source,
)
from traffic_vn.runtime.storage import SQLiteEventStore  # noqa: E402
from traffic_vn.schemas import (  # noqa: E402
    Detection,
    PerspectiveTrackerConfig,
    TrackState,
)
from traffic_vn.tracking.perspective_tracker import PerspectiveCBIoUTracker  # noqa: E402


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


def _make_detector(engine_path: Path, name: str) -> OnnxNanoDetector:
    runner = create_tensor_runner(engine_path, "trt_fp16")
    det = OnnxNanoDetector(
        runner=runner,
        model_name=name,
        conf_floor=0.15,
        iou_thres=0.60,
        conf_floor_by_class={0: 0.16, 1: 0.18, 2: 0.18, 3: 0.18, 4: 0.12, 5: 0.15},
        class_mode="canonical",
        traffic_postprocess=True,
        suppress_riders=False,
    )
    det.warmup(2)
    return det


def _make_tracker_cfg(mode: str, *, fps: float) -> PerspectiveTrackerConfig:
    if mode == "old_py":
        return PerspectiveTrackerConfig(
            high_conf=0.55,
            conf_low=0.15,
            activation_thres=0.55,
            cross_class_matching=False,
            use_rust_core=False,
            lost_track_buffer_sec=2.0,
            effective_fps=fps,
        )
    if mode == "v2_py":
        return PerspectiveTrackerConfig(
            use_rust_core=False,
            effective_fps=fps,
        )
    if mode == "v2_rs":
        return PerspectiveTrackerConfig(
            use_rust_core=True,
            effective_fps=fps,
        )
    raise ValueError(f"Unknown tracker mode: {mode}")


def _run_clip_tracker_mode(
    dets_all: Sequence[Sequence[Detection]],
    det_lat_ms: Sequence[float],
    *,
    fps: float,
    frame_wh: tuple[int, int],
    mode: str,
) -> tuple[dict[str, Any], list[list[TrackState]]]:
    cfg = _make_tracker_cfg(mode, fps=fps)
    tracker = PerspectiveCBIoUTracker(cfg)
    if mode == "v2_rs":
        assert tracker._rust_core is not None, "Expected Rust tracker core to be active"

    trk_lat_ms: list[float] = []
    per_frame_tracks: list[list[TrackState]] = []
    lifespan_by_id: dict[int, int] = {}
    det_counts = [len(d) for d in dets_all]
    trk_counts: list[int] = []

    for fi, dets in enumerate(dets_all):
        ts_ms = round(fi * 1000.0 / max(1.0, fps))
        t0 = time.perf_counter()
        tracks = tracker.update(dets, frame_idx=fi, ts_ms=ts_ms, frame_wh=frame_wh)
        trk_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        per_frame_tracks.append(tracks)
        trk_counts.append(len(tracks))
        for tr in tracks:
            lifespan_by_id[tr.track_id] = lifespan_by_id.get(tr.track_id, 0) + 1

    proxy = compute_proxy_metrics(
        per_frame_detections=dets_all,
        per_frame_tracks=per_frame_tracks,
        frame_wh=frame_wh,
        warmup_frames=15,
        det_latencies_ms=det_lat_ms,
        track_latencies_ms=trk_lat_ms,
    )
    unique_ids = len(lifespan_by_id)
    short_15 = sum(1 for v in lifespan_by_id.values() if v <= 15)
    summary = {
        "det_mean": round(float(np.mean(det_counts)), 2) if det_counts else 0.0,
        "det_max": max(det_counts) if det_counts else 0,
        "trk_mean": round(float(np.mean(trk_counts)), 2) if trk_counts else 0.0,
        "trk_max": max(trk_counts) if trk_counts else 0,
        "unique_confirmed_ids": unique_ids,
        "short_tracks_le_15f": short_15,
        "short_tracks_ratio": round(short_15 / max(1, unique_ids), 4),
        "trk_mean_ms": round(float(np.mean(trk_lat_ms[15:] or trk_lat_ms)), 3),
        "trk_p95_ms": round(float(np.percentile(trk_lat_ms[15:] or trk_lat_ms, 95)), 3),
        "proxy_metrics": proxy,
    }
    return summary, per_frame_tracks


def _check_track_parity(
    a_frames: Sequence[Sequence[TrackState]],
    b_frames: Sequence[Sequence[TrackState]],
) -> dict[str, Any]:
    total_a = sum(len(x) for x in a_frames)
    exact_ids = 0
    mismatches = 0
    max_bbox_diff = 0.0
    for fa, fb in zip(a_frames, b_frames, strict=True):
        if len(fa) != len(fb):
            mismatches += 1
            continue
        ma = {t.track_id: t for t in fa}
        mb = {t.track_id: t for t in fb}
        for tid, ta in ma.items():
            tb = mb.get(tid)
            if tb is None or ta.class_id != tb.class_id:
                mismatches += 1
                continue
            exact_ids += 1
            max_bbox_diff = max(
                max_bbox_diff,
                max(abs(x - y) for x, y in zip(ta.xyxy, tb.xyxy, strict=True)),
            )
    return {
        "total_outputs": total_a,
        "exact_id_match_rate": round(exact_ids / max(1, total_a), 6),
        "mismatches": mismatches,
        "max_abs_bbox_diff": float(f"{max_bbox_diff:.3e}"),
    }


def _eval_visdrone_detector_and_trackers(
    visdrone_dir: Path,
    detector: OnnxNanoDetector,
    *,
    frame_step: int,
) -> dict[str, Any]:
    import cv2

    seqs = [
        p.name
        for p in sorted(visdrone_dir.iterdir())
        if p.is_dir() and (p / "seqinfo.ini").is_file()
    ]
    seq_dets: dict[str, list[list[Detection]]] = {}
    seq_meta: dict[str, tuple[float, tuple[int, int]]] = {}
    det_ms_total = 0.0
    total_raw_frames = 0

    for seq in seqs:
        seq_dir = visdrone_dir / seq
        orig_fps, _ = _read_seqinfo(seq_dir)
        img_paths = sorted((seq_dir / "img1").glob("*.jpg"))
        sampled_paths = img_paths[::frame_step]
        first = cv2.imread(str(sampled_paths[0]))
        assert first is not None
        fh, fw = first.shape[:2]
        seq_meta[seq] = (orig_fps / frame_step, (fw, fh))
        preds_seq: list[list[Detection]] = []
        for idx in range(0, len(sampled_paths), 4):
            batch_imgs = []
            for p in sampled_paths[idx : idx + 4]:
                im = cv2.imread(str(p))
                assert im is not None
                batch_imgs.append(im)
            t0 = time.perf_counter()
            batch_preds = detector.predict_batch(batch_imgs)
            det_ms_total += (time.perf_counter() - t0) * 1000.0
            preds_seq.extend(batch_preds)
        seq_dets[seq] = preds_seq
        total_raw_frames += len(sampled_paths)

    results: dict[str, Any] = {
        "num_seqs": len(seqs),
        "num_frames": total_raw_frames,
        "det_ms_total": round(det_ms_total, 2),
        "trackers": {},
    }
    with tempfile.TemporaryDirectory() as tmp_gt, tempfile.TemporaryDirectory() as tmp_out:
        gt_dir = Path(tmp_gt)
        out_root = Path(tmp_out)
        prepare_subsampled_visdrone_gt(visdrone_dir, gt_dir, frame_step=frame_step)
        py_outputs: dict[str, list[list[TrackState]]] = {}
        rs_outputs: dict[str, list[list[TrackState]]] = {}

        for mode in ("old_py", "v2_py", "v2_rs"):
            trk_dir = out_root / mode
            trk_dir.mkdir(parents=True, exist_ok=True)
            trk_ms = 0.0
            for seq in seqs:
                eff_fps, frame_wh = seq_meta[seq]
                tracker = PerspectiveCBIoUTracker(_make_tracker_cfg(mode, fps=eff_fps))
                lines: list[str] = []
                seq_out: list[list[TrackState]] = []
                for fid, dets in enumerate(seq_dets[seq], start=1):
                    ts_ms = round((fid - 1) * 1000.0 / max(1.0, eff_fps))
                    t0 = time.perf_counter()
                    tracks = tracker.update(dets, frame_idx=fid - 1, ts_ms=ts_ms, frame_wh=frame_wh)
                    trk_ms += (time.perf_counter() - t0) * 1000.0
                    seq_out.append(tracks)
                    for tr in tracks:
                        x1, y1, x2, y2 = tr.xyxy
                        lines.append(
                            f"{fid},{tr.track_id},{x1:.2f},{y1:.2f},"
                            f"{x2 - x1:.2f},{y2 - y1:.2f},{tr.conf:.4f},-1,-1,-1"
                        )
                (trk_dir / f"{seq}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                )
                if mode == "v2_py":
                    py_outputs[seq] = seq_out
                elif mode == "v2_rs":
                    rs_outputs[seq] = seq_out

            m = _evaluate_trackeval(gt_dir, out_root, mode, seqs)
            m["tracker_ms_total"] = round(trk_ms, 2)
            m["tracker_ms_per_frame"] = round(trk_ms / max(1, total_raw_frames), 4)
            results["trackers"][mode] = m

        flat_py = [t for s in seqs for t in py_outputs[s]]
        flat_rs = [t for s in seqs for t in rs_outputs[s]]
        results["rust_vs_python_parity"] = _check_track_parity(flat_py, flat_rs)
    return results


class _LockedTensorRunner:
    """Thread-safe TensorRunner proxy so concurrent stream workers share 1 TRT engine."""

    def __init__(self, inner: TensorRunner) -> None:
        self._inner = inner
        self._lock = threading.Lock()

    @property
    def backend_name(self) -> str:
        return self._inner.backend_name

    @property
    def input_name(self) -> str:
        return self._inner.input_name

    @property
    def output_name(self) -> str:
        return self._inner.output_name

    @property
    def input_shape(self) -> tuple[int | None, ...]:
        return self._inner.input_shape

    @property
    def output_shape(self) -> tuple[int | None, ...]:
        return self._inner.output_shape

    @property
    def param_count(self) -> int | None:
        return self._inner.param_count

    def infer(self, batch: np.ndarray) -> np.ndarray:
        with self._lock:
            return self._inner.infer(batch)


def _bench_4stream_batched(
    *,
    clip_path: Path,
    camera_config: Path,
    v2_engine: Path,
    max_frames: int = 240,
) -> dict[str, Any]:
    prof = load_edge_profile("configs/edge_nano_gpu.yaml")
    cam_cfg = load_camera_config(camera_config)

    src = create_video_source(
        clip_path,
        ingest_kind=prof.ingest_kind,
        target_width=1280,
        target_height=720,
        cam_id=cam_cfg.camera_id,
    )
    frames: list[np.ndarray] = []
    with src:
        for vf in src:
            frames.append(vf.frame_bgr)
            if len(frames) >= max_frames:
                break
    fw, fh, fps = src.width, src.height, src.fps

    detector = _make_detector(v2_engine, v2_engine.stem)
    # Warm up B=4 TRT shape
    detector.predict_batch([frames[0]] * 4)

    # Share one LPD + one OCR TRT engine across all 4 async workers to avoid 8x VRAM/context bloat
    shared_lpd = OnnxLpdPoseDetector(
        runner=_LockedTensorRunner(
            create_tensor_runner(prof.lpd_model_path, "trt_fp16", hard_cap=3_000_000)
        ),
        model_name=Path(prof.lpd_model_path).stem,
    )
    shared_ocr = OnnxPlateOcr(
        runner=_LockedTensorRunner(
            create_tensor_runner(prof.ocr_model_path, "trt_fp16", hard_cap=2_000_000)
        )
    )
    shared_lpd.warmup(1)
    shared_ocr.warmup(1)
    cascades = [LprCascade(shared_lpd, shared_ocr, cam_id=f"cam_{i}") for i in range(4)]
    workers = [AsyncLprWorker(c) for c in cascades]
    trackers = [PerspectiveCBIoUTracker(_make_tracker_cfg("v2_rs", fps=fps)) for _ in range(4)]
    engines = [TrafficAnalyticsEngine(cam_cfg, frame_width=fw, frame_height=fh) for _ in range(4)]

    batch_ms: list[float] = []
    confirmed_ids: list[set[int]] = [set() for _ in range(4)]
    t_wall0 = time.perf_counter()
    try:
        for fi, fr in enumerate(frames):
            ts_ms = round(fi * 1000.0 / max(1.0, fps))
            t0 = time.perf_counter()
            batch_frames = [fr, fr, fr, fr]
            dets_4 = detector.predict_batch(batch_frames)
            for si in range(4):
                trks = trackers[si].update(dets_4[si], frame_idx=fi, ts_ms=ts_ms, frame_wh=(fw, fh))
                workers[si].submit(fr, trks, frame_idx=fi)
                pstates = workers[si].latest_states()
                for tid, st in pstates.items():
                    if st.status == "CONFIRMED" and st.plate_text:
                        confirmed_ids[si].add(int(tid))
                engines[si].process_frame(trks, pstates, frame_idx=fi, ts_ms=ts_ms)
            batch_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        for w in workers:
            w.close()

    wall_sec = max(1e-6, time.perf_counter() - t_wall0)
    n_frames = len(frames)
    frames.clear()
    gc.collect()
    warm = batch_ms[10:] if len(batch_ms) > 10 else batch_ms
    mean_batch_ms = float(np.mean(warm)) if warm else 0.0
    p95_batch_ms = float(np.percentile(warm, 95)) if warm else 0.0
    return {
        "streams": 4,
        "frames_per_stream": n_frames,
        "total_frames_processed": 4 * n_frames,
        "wall_sec": round(wall_sec, 3),
        "aggregate_fps": round(4.0 * n_frames / wall_sec, 2),
        "per_stream_fps": round(n_frames / wall_sec, 2),
        "batch4_mean_ms": round(mean_batch_ms, 3),
        "batch4_p95_ms": round(p95_batch_ms, 3),
        "async_lpr_errors": [str(w.last_error) if w.last_error else None for w in workers],
        "confirmed_plates_per_stream": [len(s) for s in confirmed_ids],
        "peak_vram_mb": round(_sample_vram_mb(), 2),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark V2 Detector + Rust Tracker + Async LPR."
    )
    parser.add_argument(
        "--e1-engine", type=Path, default=Path("models/trt/yolo11n_vn_e1.fp16.engine")
    )
    parser.add_argument(
        "--v2-engine", type=Path, default=Path("models/trt/yolo11n_vn_v2.fp16.engine")
    )
    parser.add_argument("--val-dataset", type=Path, default=Path("data/prepared/vn_vehicle_v2"))
    parser.add_argument(
        "--visdrone-dir",
        type=Path,
        default=Path("../edge-mtmc-tracker/data/prepared/visdrone_mot/val"),
    )
    parser.add_argument(
        "--dense-clip",
        type=Path,
        default=Path("runs/demo/clip_dense_105650_58s_83s.mp4"),
    )
    parser.add_argument(
        "--camera-config",
        type=Path,
        default=Path("configs/cameras/vid2107_105650.yaml"),
    )
    parser.add_argument("--dense-frames", type=int, default=300)
    parser.add_argument("--visdrone-step", type=int, default=3)
    parser.add_argument("--skip-visdrone", action="store_true")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("eval/results/M7_v2_upgrade_benchmark.json"),
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    e1_det = _make_detector(args.e1_engine, "yolo11n_vn_e1")
    v2_det = _make_detector(args.v2_engine, "yolo11n_vn_v2")
    e1_ap = OnnxNanoDetector(
        runner=e1_det._runner, model_name="yolo11n_vn_e1", class_mode="canonical"
    )
    v2_ap = OnnxNanoDetector(
        runner=v2_det._runner, model_name="yolo11n_vn_v2", class_mode="canonical"
    )

    silver_val = {
        "eval_010_070": {
            "E1": evaluate_yolo_val_split(args.val_dataset, e1_ap, split="val"),
            "V2": evaluate_yolo_val_split(args.val_dataset, v2_ap, split="val"),
        },
        "runtime_020_045": {
            "E1": evaluate_yolo_val_split(args.val_dataset, e1_det, split="val"),
            "V2": evaluate_yolo_val_split(args.val_dataset, v2_det, split="val"),
        },
    }

    visdrone_eval: dict[str, Any] | None = None
    if not args.skip_visdrone and args.visdrone_dir.is_dir():
        visdrone_eval = {
            "frame_step": args.visdrone_step,
            "E1": _eval_visdrone_detector_and_trackers(
                args.visdrone_dir, e1_det, frame_step=args.visdrone_step
            ),
            "V2": _eval_visdrone_detector_and_trackers(
                args.visdrone_dir, v2_det, frame_step=args.visdrone_step
            ),
        }

    # Dense clip 300-frame tracker ablation on E1 vs V2
    fps, frame_wh = _probe_clip_stream(args.dense_clip)
    dense_frames = [
        fr for _, _, fr in _iter_clip_frames(args.dense_clip, max_frames=args.dense_frames, step=1)
    ]
    dense_ablation: dict[str, Any] = {}
    for det_key, det_obj in (("E1", e1_det), ("V2", v2_det)):
        dets_cached: list[list[Detection]] = []
        det_lat: list[float] = []
        for fr in dense_frames:
            t0 = time.perf_counter()
            dets_cached.append(det_obj.predict(fr))
            det_lat.append((time.perf_counter() - t0) * 1000.0)
        modes_out: dict[str, Any] = {}
        seq_map: dict[str, list[list[TrackState]]] = {}
        for mode in ("old_py", "v2_py", "v2_rs"):
            m_sum, trk_seqs = _run_clip_tracker_mode(
                dets_cached, det_lat, fps=fps, frame_wh=frame_wh, mode=mode
            )
            modes_out[mode] = m_sum
            seq_map[mode] = trk_seqs
        modes_out["rust_vs_python_parity"] = _check_track_parity(seq_map["v2_py"], seq_map["v2_rs"])
        modes_out["det_mean_ms"] = round(float(np.mean(det_lat[15:] or det_lat)), 3)
        dense_ablation[det_key] = modes_out
    del dense_frames
    gc.collect()

    # 1-stream E2E profiles with LPR ON (Async vs Sync comparison + stride=1 & stride=2)
    base_prof = load_edge_profile("configs/edge_nano_gpu.yaml")
    stream_1_runs: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp_db:
        for tag, upd in (
            ("v2_sync_lpr_s1", {"enable_lpr": True, "async_lpr": False, "detect_stride": 1}),
            ("v2_async_lpr_s1", {"enable_lpr": True, "async_lpr": True, "detect_stride": 1}),
            ("v2_async_lpr_s2", {"enable_lpr": True, "async_lpr": True, "detect_stride": 2}),
        ):
            prof = base_prof.model_copy(
                update={
                    "vehicle_model_path": str(args.v2_engine),
                    "camera_config_path": str(args.camera_config),
                    "target_width": 1280,
                    "target_height": 720,
                    "rerun_rrd_path": None,
                    "db_path": str(Path(tmp_db) / f"{tag}.db"),
                    **upd,
                }
            )
            store = SQLiteEventStore(prof.db_path)
            try:
                stream_1_runs[tag] = run_edge_pipeline_on_source(
                    prof, args.dense_clip, max_frames=args.dense_frames, store=store
                )
            finally:
                store.close()

    batched_4stream = _bench_4stream_batched(
        clip_path=args.dense_clip,
        camera_config=args.camera_config,
        v2_engine=args.v2_engine,
        max_frames=240,
    )

    payload = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "silver_val": silver_val,
        "visdrone": visdrone_eval,
        "dense_clip_300f": dense_ablation,
        "e2e_1stream_lpr_on": stream_1_runs,
        "e2e_4stream_batched_lpr_on": batched_4stream,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
