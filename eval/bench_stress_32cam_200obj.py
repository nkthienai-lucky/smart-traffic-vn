"""30s (900 frames/cam) Benchmark: 32 Distinct Scenes + >200 Objects/Cam Crowd Stress."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from traffic_vn.detectors.base import _fast_detection  # noqa: E402
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector  # noqa: E402
from traffic_vn.runtime.multicam import (  # noqa: E402
    MultiCamEdgeOrchestrator,
    MultiCamFrameHub,
    load_multicam_profile,
    run_multicam_edge_pipeline,
)
from traffic_vn.runtime.sharded_multicam import build_shard_profiles  # noqa: E402
from traffic_vn.schemas import Detection, MultiCamProfileConfig  # noqa: E402


def _make_dense_grid_arrays(
    tick: int, needed: int, w: int = 832, h: int = 480
) -> tuple[np.ndarray, np.ndarray]:
    """Generate `needed` smoothly moving boxes as `(boxes_f32 [N,5], classes_i64 [N])`."""
    if needed <= 0:
        return np.empty((0, 5), dtype=np.float32), np.empty((0,), dtype=np.int64)
    cols = 22
    phase = tick % 60
    step = phase if phase < 30 else (60 - phase)
    dx = step * 0.65
    dy = step * 0.35
    idx = np.arange(needed, dtype=np.float32)
    rows = idx // cols
    cidx = idx % cols
    x1 = np.minimum(float(w - 30), 8.0 + cidx * 36.5 + dx)
    y1 = np.minimum(float(h - 30), 36.0 + rows * 36.0 + dy)
    boxes = np.empty((needed, 5), dtype=np.float32)
    boxes[:, 0] = x1
    boxes[:, 1] = y1
    boxes[:, 2] = x1 + 26.0
    boxes[:, 3] = y1 + 28.0
    boxes[:, 4] = 0.86
    classes = np.zeros((needed,), dtype=np.int64)
    return boxes, classes


def _make_dense_grid_dets(tick: int, needed: int, w: int = 832, h: int = 480) -> list[Detection]:
    """Generate `needed` smoothly moving non-overlapping boxes inside (w, h)."""
    cols = 22
    phase = tick % 60
    step = phase if phase < 30 else (60 - phase)
    dx = step * 0.65
    dy = step * 0.35
    out: list[Detection] = []
    for idx in range(needed):
        r = idx // cols
        c = idx % cols
        x1 = min(float(w - 30), 8.0 + c * 36.5 + dx)
        y1 = min(float(h - 30), 36.0 + r * 36.0 + dy)
        out.append(
            _fast_detection(
                (x1, y1, x1 + 26.0, y1 + 28.0),
                0.86,
                0,
                "motorbike",
            )
        )
    return out


def _stress_shard_worker(payload: dict[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
    import cv2

    cv2.setNumThreads(1)
    cfg = MultiCamProfileConfig.model_validate(payload["profile"])
    min_obj = int(payload.get("min_objects_per_cam", 0))
    max_frames = int(payload["max_frames"])

    peak_tracks_per_cam = 0
    last_tracks_per_cam = 0

    if min_obj > 0:
        orig_predict_batch = OnnxNanoDetector.predict_batch
        call_tick = 0

        def _padded_predict_batch(
            self: Any, frames_bgr: Any, **kwargs: Any
        ) -> list[list[Detection]]:
            nonlocal call_tick
            call_tick += 1
            res = orig_predict_batch(self, frames_bgr, **kwargs)
            w = int(cfg.target_width or 832)
            h = int(cfg.target_height or 480)
            padded: list[list[Detection]] = []
            for dets in res:
                if len(dets) < min_obj:
                    extra = _make_dense_grid_dets(call_tick, min_obj - len(dets), w=w, h=h)
                    padded.append(list(dets) + extra)
                else:
                    padded.append(dets)
            return padded

        OnnxNanoDetector.predict_batch = _padded_predict_batch  # type: ignore[method-assign]

        orig_predict_batch_packed = getattr(OnnxNanoDetector, "predict_batch_packed", None)
        if callable(orig_predict_batch_packed):

            def _padded_predict_batch_packed(
                self: Any, frames_bgr: Any, **kwargs: Any
            ) -> tuple[np.ndarray, np.ndarray, list[int]]:
                nonlocal call_tick
                call_tick += 1
                boxes, classes, offsets = orig_predict_batch_packed(self, frames_bgr, **kwargs)
                w = int(cfg.target_width or 832)
                h = int(cfg.target_height or 480)
                new_b: list[np.ndarray] = []
                new_c: list[np.ndarray] = []
                new_offsets: list[int] = [0]
                total = 0
                for b_i in range(len(offsets) - 1):
                    s0, s1 = offsets[b_i], offsets[b_i + 1]
                    if s1 > s0:
                        new_b.append(boxes[s0:s1])
                        new_c.append(classes[s0:s1])
                        total += s1 - s0
                    need = min_obj - (s1 - s0)
                    if need > 0:
                        eb, ec = _make_dense_grid_arrays(call_tick, need, w=w, h=h)
                        new_b.append(eb)
                        new_c.append(ec)
                        total += need
                    new_offsets.append(total)
                if total == 0:
                    return (
                        np.empty((0, 5), dtype=np.float32),
                        np.empty((0,), dtype=np.int64),
                        new_offsets,
                    )
                return np.concatenate(new_b, axis=0), np.concatenate(new_c, axis=0), new_offsets

            OnnxNanoDetector.predict_batch_packed = _padded_predict_batch_packed  # type: ignore[method-assign]

    orig_process_batch = MultiCamEdgeOrchestrator.process_batch

    def _tracked_process_batch(self: Any, frames_by_cam: Any, **kwargs: Any) -> Any:
        nonlocal peak_tracks_per_cam, last_tracks_per_cam
        out = orig_process_batch(self, frames_by_cam, **kwargs)
        if out:
            counts = [int(snap.active_tracks) for _, snap in out.values()]
            if counts:
                peak_tracks_per_cam = max(peak_tracks_per_cam, max(counts))
                last_tracks_per_cam = round(sum(counts) / len(counts))
        return out

    MultiCamEdgeOrchestrator.process_batch = _tracked_process_batch  # type: ignore[method-assign]

    # Attach MultiCamFrameHub (without JPEG) so overlay_cams + kinematics run identically to UI.
    hub = MultiCamFrameHub([s.camera_id for s in cfg.streams])
    summary = run_multicam_edge_pipeline(
        cfg,
        max_frames=max_frames,
        multi_hub=hub,
        encode_hud_jpeg=False,
        async_hud=False,
        async_reid=bool(cfg.enable_reid_mtmc),
        skip_hud_when_idle=True,
        prefetch_ingest=True,
        shared_nvdec=True,
        zero_copy_nvdec=True,
        loop_sources=True,
        stagger_detect=True,
        analytics_on_detect_only=True,
    )
    summary["peak_tracks_per_cam"] = peak_tracks_per_cam
    summary["final_avg_tracks_per_cam"] = last_tracks_per_cam
    return summary


def _run_topology(
    cfg: MultiCamProfileConfig,
    *,
    label: str,
    num_shards: int,
    max_frames: int,
    min_objects_per_cam: int,
) -> dict[str, Any]:
    shards = build_shard_profiles(cfg, num_shards)
    payloads = [
        {
            "profile": sp.model_dump(),
            "max_frames": max_frames,
            "min_objects_per_cam": min_objects_per_cam,
        }
        for sp in shards
    ]
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ctx.Pool(processes=len(payloads)) as pool:
        shard_summaries = pool.map(_stress_shard_worker, payloads)
    wall_sec = max(1e-6, time.perf_counter() - t0)
    total_streams = len(cfg.streams)
    total_frames = sum(int(s.get("total_frames_processed", 0)) for s in shard_summaries)
    steady_agg = sum(float(s.get("aggregate_fps", 0.0)) for s in shard_summaries)
    wall_agg = total_frames / wall_sec
    peak_vram = max((float(s.get("peak_vram_mb", 0.0)) for s in shard_summaries), default=0.0)
    total_rss = sum(float(s.get("peak_rss_mb", 0.0)) for s in shard_summaries)
    peak_obj_cam = max((int(s.get("peak_tracks_per_cam", 0)) for s in shard_summaries), default=0)
    avg_obj_cam = round(
        sum(int(s.get("final_avg_tracks_per_cam", 0)) for s in shard_summaries)
        / max(1, len(shard_summaries)),
        1,
    )
    return {
        "run_label": label,
        "num_shards": num_shards,
        "total_streams": total_streams,
        "frames_per_cam": max_frames,
        "min_objects_per_cam_target": min_objects_per_cam,
        "peak_tracks_per_cam_observed": peak_obj_cam,
        "final_avg_tracks_per_cam": avg_obj_cam,
        "est_total_concurrent_tracks": round(avg_obj_cam * total_streams),
        "total_frames_processed": total_frames,
        "wall_sec": round(wall_sec, 3),
        "wall_aggregate_fps": round(wall_agg, 2),
        "steady_aggregate_fps": round(steady_agg, 2),
        "steady_per_stream_fps": round(steady_agg / max(1, total_streams), 2),
        "peak_vram_mb": round(peak_vram, 2),
        "sum_shard_rss_mb": round(total_rss, 2),
        "shards": shard_summaries,
    }


def _isolated_run(args: dict[str, Any]) -> dict[str, Any]:
    cfg = load_multicam_profile(args["cfg_path"])
    return _run_topology(
        cfg,
        label=str(args["label"]),
        num_shards=int(args["num_shards"]),
        max_frames=int(args["max_frames"]),
        min_objects_per_cam=int(args["min_objects_per_cam"]),
    )


def _proc_entry(out_file: str, args: dict[str, Any]) -> None:
    try:
        res = _isolated_run(args)
        Path(out_file).write_text(json.dumps({"status": "ok", "res": res}), encoding="utf-8")
    except Exception as exc:
        Path(out_file).write_text(
            json.dumps({"status": "err", "error": f"{type(exc).__name__}: {exc}"}),
            encoding="utf-8",
        )


def main() -> int:
    cfg_path = "configs/edge_multicam_32cam_scale.yaml"
    runs_spec = (
        ("A_2x16_32distinct_30s_real", 2, 900, 0),
        ("B_2x16_32distinct_30s_220obj", 2, 900, 220),
        ("B_4x8_32distinct_30s_220obj", 4, 900, 220),
        ("B_6shards_32distinct_30s_220obj", 6, 900, 220),
    )
    results: list[dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp_dir:
        for run_idx, (label, n_shards, frames_per_cam, min_obj) in enumerate(runs_spec):
            if run_idx > 0:
                time.sleep(2.0)
            print(
                f"=== Running {label} "
                f"(shards={n_shards}, frames/cam={frames_per_cam}, min_obj={min_obj}) ===",
                flush=True,
            )
            out_file = Path(tmp_dir) / f"{label}.json"
            proc = ctx.Process(
                target=_proc_entry,
                args=(
                    str(out_file),
                    {
                        "cfg_path": cfg_path,
                        "label": label,
                        "num_shards": n_shards,
                        "max_frames": frames_per_cam,
                        "min_objects_per_cam": min_obj,
                    },
                ),
                daemon=False,
            )
            proc.start()
            proc.join(timeout=240.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5.0)
                raise RuntimeError(f"{label} timed out after 240s")
            if proc.exitcode != 0 or not out_file.is_file():
                raise RuntimeError(f"{label} exited with code {proc.exitcode}")
            payload = json.loads(out_file.read_text(encoding="utf-8"))
            if payload.get("status") != "ok":
                raise RuntimeError(f"{label} failed: {payload.get('error')}")
            res = payload["res"]
            results.append(res)
            agg = res["steady_aggregate_fps"]
            per_c = res["steady_per_stream_fps"]
            wall_s = res["wall_sec"]
            wall_agg = res["wall_aggregate_fps"]
            pk_t = res["peak_tracks_per_cam_observed"]
            tot_t = res["est_total_concurrent_tracks"]
            print(
                f"  -> steady={agg} agg ({per_c}/cam) "
                f"| wall={wall_s}s ({wall_agg} agg) "
                f"| peak_trk/cam={pk_t} (total~{tot_t}) "
                f"| vram={res['peak_vram_mb']} MiB | rss={res['sum_shard_rss_mb']} MiB",
                flush=True,
            )

    out_path = Path("eval/results/stress_32cam_200obj_rtx5060.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"runs": results}, indent=2), encoding="utf-8")
    print(f"Saved report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
