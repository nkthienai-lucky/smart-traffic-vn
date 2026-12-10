"""M2 Ablation Suite: Detector (B0 vs E1) and 3-way Tracker across VisDrone & VN Proxy."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np  # noqa: E402

from eval.bench_visdrone_b0 import (  # noqa: E402
    _detect_sequence_frames,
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
from traffic_vn.detectors.base import BaseDetector  # noqa: E402
from traffic_vn.schemas import Detection, TrackerConfig, TrackState  # noqa: E402
from traffic_vn.tracking.factory import create_tracker  # noqa: E402

_TRACKER_KINDS: tuple[Literal["baseline_bytetrack", "cbiou_nsa", "perspective_cbiou_nsa"], ...] = (
    "baseline_bytetrack",
    "cbiou_nsa",
    "perspective_cbiou_nsa",
)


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


def _run_visdrone_tracker_on_cached_dets(
    seqs: list[str],
    seq_dets: dict[str, list[list[Detection]]],
    seq_meta: dict[str, tuple[float, tuple[int, int]]],
    gt_dir: Path,
    *,
    frame_step: int,
    tracker_kind: Literal["baseline_bytetrack", "cbiou_nsa", "perspective_cbiou_nsa"],
    run_label: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp_out:
        out_root = Path(tmp_out)
        trk_dir = out_root / run_label
        trk_dir.mkdir(parents=True, exist_ok=True)

        trk_ms = 0.0
        total_frames = 0
        for seq in seqs:
            orig_fps, frame_wh = seq_meta[seq]
            eff_fps = orig_fps / frame_step
            tracker = create_tracker(TrackerConfig(kind=tracker_kind), effective_fps=eff_fps)
            sampled = seq_dets[seq][::frame_step]
            lines: list[str] = []
            for new_fid, dets in enumerate(sampled, start=1):
                ts_ms = round((new_fid - 1) * 1000.0 / eff_fps)
                t0 = time.perf_counter()
                tracks = tracker.update(dets, frame_idx=new_fid - 1, ts_ms=ts_ms, frame_wh=frame_wh)
                trk_ms += (time.perf_counter() - t0) * 1000.0
                for tr in tracks:
                    x1, y1, x2, y2 = tr.xyxy
                    lines.append(
                        f"{new_fid},{tr.track_id},{x1:.2f},{y1:.2f},"
                        f"{x2 - x1:.2f},{y2 - y1:.2f},{tr.conf:.4f},-1,-1,-1"
                    )
            total_frames += len(sampled)
            (trk_dir / f"{seq}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )

        metrics = _evaluate_trackeval(gt_dir, out_root, run_label, seqs)
        metrics["num_frames"] = total_frames
        metrics["tracker_ms"] = round(trk_ms, 2)
        return metrics


def _collect_clip_detections(
    detector: BaseDetector,
    clip_path: Path,
    max_frames: int,
) -> tuple[list[list[Detection]], list[float], float, tuple[int, int]]:
    fps, frame_wh = _probe_clip_stream(clip_path)
    detector.warmup(3)
    dets_all: list[list[Detection]] = []
    det_lat_ms: list[float] = []
    for _, _, frame in _iter_clip_frames(clip_path, max_frames=max_frames, step=1):
        t0 = time.perf_counter()
        preds = detector.predict(frame)
        det_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        dets_all.append(preds)
    return dets_all, det_lat_ms, fps, frame_wh


def _eval_vn_proxy_from_cached(
    *,
    dets_all: Sequence[Sequence[Detection]],
    det_lat_ms: Sequence[float],
    native_fps: float,
    frame_wh: tuple[int, int],
    target_fps: float | None,
    tracker_kind: Literal["baseline_bytetrack", "cbiou_nsa", "perspective_cbiou_nsa"],
    param_count: int,
    onnx_size_mb: float,
) -> dict[str, Any]:
    step = 1 if target_fps is None else max(1, round(native_fps / target_fps))
    eff_fps = native_fps if target_fps is None else native_fps / step
    tracker = create_tracker(TrackerConfig(kind=tracker_kind), effective_fps=eff_fps)

    sampled_dets = dets_all[::step]
    sampled_lat = det_lat_ms[::step]
    trk_lat_ms: list[float] = []
    per_frame_tracks: list[list[TrackState]] = []

    for sampled_idx, dets in enumerate(sampled_dets):
        orig_idx = sampled_idx * step
        ts_ms = round(orig_idx * 1000.0 / max(1.0, native_fps))
        t0 = time.perf_counter()
        tracks = tracker.update(dets, frame_idx=sampled_idx, ts_ms=ts_ms, frame_wh=frame_wh)
        trk_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        per_frame_tracks.append(tracks)

    return compute_proxy_metrics(
        per_frame_detections=sampled_dets,
        per_frame_tracks=per_frame_tracks,
        frame_wh=frame_wh,
        warmup_frames=15,
        det_latencies_ms=sampled_lat,
        track_latencies_ms=trk_lat_ms,
        param_count=param_count,
        onnx_size_mb=onnx_size_mb,
    )


def main(argv: Sequence[str] | None = None) -> int:
    from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector

    parser = argparse.ArgumentParser(description="Run M2 detector and tracker ablation benchmarks.")
    parser.add_argument("--b0-onnx", type=Path, default=Path("models/yolo11n.onnx"))
    parser.add_argument("--e1-onnx", type=Path, default=Path("models/yolo11n_vn_e1.onnx"))
    parser.add_argument("--vehicle-ft-dir", type=Path, default=Path("data/prepared/vn_vehicle_ft"))
    parser.add_argument(
        "--clips-manifest", type=Path, default=Path("data/prepared/vn_clips/manifest.json")
    )
    parser.add_argument(
        "--visdrone-dir",
        type=Path,
        default=Path("../edge-mtmc-tracker/data/prepared/visdrone_mot/val"),
    )
    parser.add_argument("--max-proxy-frames", type=int, default=300)
    parser.add_argument(
        "--out-det-json",
        type=Path,
        default=Path("eval/results/M2_detector_ablation.json"),
    )
    parser.add_argument(
        "--out-trk-json",
        type=Path,
        default=Path("eval/results/M2_tracker_ablation.json"),
    )
    args = parser.parse_args(argv)

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    b0_det = OnnxNanoDetector(args.b0_onnx, providers=providers, class_mode="coco")
    e1_det = OnnxNanoDetector(args.e1_onnx, providers=providers, class_mode="canonical")

    detectors: dict[str, tuple[OnnxNanoDetector, float]] = {
        "B0_yolo11n_zeroshot": (b0_det, round(args.b0_onnx.stat().st_size / (1024.0 * 1024.0), 4)),
        "E1_yolo11n_vn_ft": (e1_det, round(args.e1_onnx.stat().st_size / (1024.0 * 1024.0), 4)),
    }

    seqs = [
        p.name
        for p in sorted(args.visdrone_dir.iterdir())
        if p.is_dir() and (p / "seqinfo.ini").is_file()
    ]
    clips = [
        c
        for c in json.loads(args.clips_manifest.read_text(encoding="utf-8"))
        if c.get("split") in {"val", "test"}
    ]

    det_ablation: dict[str, Any] = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "models": {},
    }
    trk_ablation: dict[str, Any] = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "visdrone": {},
        "vn_proxy": {},
    }

    with tempfile.TemporaryDirectory() as tmp_gt_root:
        gt_15_dir = Path(tmp_gt_root) / "visdrone_15fps"
        gt_10_dir = Path(tmp_gt_root) / "visdrone_10fps"
        prepare_subsampled_visdrone_gt(args.visdrone_dir, gt_15_dir, frame_step=2)
        prepare_subsampled_visdrone_gt(args.visdrone_dir, gt_10_dir, frame_step=3)

        fps_modes: tuple[tuple[str, int, Path], ...] = (
            ("30fps", 1, args.visdrone_dir),
            ("15fps", 2, gt_15_dir),
            ("10fps", 3, gt_10_dir),
        )

        for det_key, (det_obj, onnx_mb) in detectors.items():
            silver_val = evaluate_yolo_val_split(args.vehicle_ft_dir, det_obj, split="val")

            # Cache VisDrone detections once per detector
            seq_dets: dict[str, list[list[Detection]]] = {}
            seq_meta: dict[str, tuple[float, tuple[int, int]]] = {}
            det_obj.warmup(3)
            for seq in seqs:
                seq_dir = args.visdrone_dir / seq
                orig_fps, _ = _read_seqinfo(seq_dir)
                s_dets, _, frame_wh = _detect_sequence_frames(seq_dir, det_obj, batch_size=1)
                seq_dets[seq] = s_dets
                seq_meta[seq] = (orig_fps, frame_wh)

            vis_res: dict[str, Any] = {}
            for kind in _TRACKER_KINDS:
                vis_res[kind] = {}
                for fps_name, step, gt_dir in fps_modes:
                    vis_res[kind][fps_name] = _run_visdrone_tracker_on_cached_dets(
                        seqs,
                        seq_dets,
                        seq_meta,
                        gt_dir,
                        frame_step=step,
                        tracker_kind=kind,
                        run_label=f"{det_key}_{kind}_{fps_name}",
                    )
            trk_ablation["visdrone"][det_key] = vis_res

            # Cache VN clip detections once per detector
            vn_proxy_res: dict[str, Any] = {}
            clip_proxy_summary: dict[str, Any] = {}
            for clip in clips:
                cid = str(clip["clip_id"])
                split_tag = str(clip["split"])
                clip_path = args.clips_manifest.parent / f"{cid}.mp4"
                c_dets, c_lats, c_fps, c_wh = _collect_clip_detections(
                    det_obj, clip_path, max_frames=args.max_proxy_frames
                )
                vn_proxy_res[cid] = {"split": split_tag}
                for kind in _TRACKER_KINDS:
                    vn_proxy_res[cid][f"{kind}_30fps"] = _eval_vn_proxy_from_cached(
                        dets_all=c_dets,
                        det_lat_ms=c_lats,
                        native_fps=c_fps,
                        frame_wh=c_wh,
                        target_fps=None,
                        tracker_kind=kind,
                        param_count=det_obj.param_count,
                        onnx_size_mb=onnx_mb,
                    )
                    vn_proxy_res[cid][f"{kind}_10fps"] = _eval_vn_proxy_from_cached(
                        dets_all=c_dets,
                        det_lat_ms=c_lats,
                        native_fps=c_fps,
                        frame_wh=c_wh,
                        target_fps=10.0,
                        tracker_kind=kind,
                        param_count=det_obj.param_count,
                        onnx_size_mb=onnx_mb,
                    )
                clip_proxy_summary[cid] = vn_proxy_res[cid]["baseline_bytetrack_30fps"]

            trk_ablation["vn_proxy"][det_key] = vn_proxy_res
            det_ablation["models"][det_key] = {
                "param_count": det_obj.param_count,
                "onnx_size_mb": onnx_mb,
                "silver_val": silver_val,
                "visdrone_deta_30fps": vis_res["baseline_bytetrack"]["30fps"]["DetA"],
                "visdrone_hota_30fps": vis_res["baseline_bytetrack"]["30fps"]["HOTA"],
                "vn_proxy_baseline_tracker": clip_proxy_summary,
                "mean_vn_low_conf_ratio": round(
                    float(
                        np.mean(
                            [v["low_conf_detection_ratio"] for v in clip_proxy_summary.values()]
                        )
                    ),
                    4,
                ),
            }

    args.out_det_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_det_json.write_text(json.dumps(det_ablation, indent=2), encoding="utf-8")
    args.out_trk_json.write_text(json.dumps(trk_ablation, indent=2), encoding="utf-8")
    out_summary = {
        "det_ablation": str(args.out_det_json),
        "trk_ablation": str(args.out_trk_json),
    }
    print(json.dumps(out_summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
