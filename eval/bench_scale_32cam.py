"""Phase B 32-Camera Scale Benchmark: High-Batch TRT INT8/FP16 + Optimized Sharded E2E."""

from __future__ import annotations

import json
import multiprocessing as mp
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.det_metrics import evaluate_yolo_val_split  # noqa: E402
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector  # noqa: E402
from traffic_vn.runtime.backends import create_tensor_runner  # noqa: E402
from traffic_vn.runtime.multicam import load_multicam_profile  # noqa: E402
from traffic_vn.runtime.sharded_multicam import run_sharded_multicam_pipeline  # noqa: E402
from traffic_vn.schemas import EdgeRuntimeBackend  # noqa: E402


def _bench_trt_engine(
    engine_path: Path,
    backend: EdgeRuntimeBackend,
    batches: tuple[int, ...] = (1, 4, 8, 11, 16, 32),
) -> list[dict[str, Any]]:
    runner = create_tensor_runner(engine_path, backend, hard_cap=3_000_000)
    results: list[dict[str, Any]] = []
    try:
        for bs in batches:
            x = np.zeros((bs, 3, 480, 832), dtype=np.float32)
            for _ in range(3):
                runner.infer(x)
            lats_ms: list[float] = []
            for _ in range(25):
                t0 = time.perf_counter()
                runner.infer(x)
                lats_ms.append((time.perf_counter() - t0) * 1000.0)
            mean_ms = float(statistics.mean(lats_ms))
            p95_ms = float(sorted(lats_ms)[int(len(lats_ms) * 0.95)])
            results.append(
                {
                    "batch_size": bs,
                    "mean_ms": round(mean_ms, 3),
                    "p95_ms": round(p95_ms, 3),
                    "throughput_img_s": round((bs * 1000.0) / mean_ms, 1),
                }
            )
    finally:
        close_fn = getattr(runner, "close", None)
        if callable(close_fn):
            close_fn()
    return results


def _eval_precision(
    engine_path: Path, backend: EdgeRuntimeBackend, dataset_dir: Path
) -> dict[str, Any]:
    runner = create_tensor_runner(engine_path, backend, hard_cap=3_000_000)
    try:
        det = OnnxNanoDetector(
            runner=runner,
            model_name=engine_path.stem,
            imgsz=(480, 832),
            conf_floor=0.001,
            iou_thres=0.70,
            class_mode="canonical",
            traffic_postprocess=False,
            suppress_riders=False,
        )
        return dict(evaluate_yolo_val_split(dataset_dir, det, split="val"))
    finally:
        close_fn = getattr(runner, "close", None)
        if callable(close_fn):
            close_fn()


def _proc_entry(q: Any, fn: Any, args: tuple[Any, ...]) -> None:
    try:
        q.put(("ok", fn(*args)))
    except Exception as exc:
        q.put(("err", f"{type(exc).__name__}: {exc}"))


def _run_isolated(ctx: Any, fn: Any, *args: Any) -> Any:
    """Run `fn(*args)` in a non-daemonic child process so nestedPools & CUDA isolate cleanly."""
    q = ctx.Queue(maxsize=1)
    proc = ctx.Process(target=_proc_entry, args=(q, fn, args), daemon=False)
    proc.start()
    status, payload = q.get()
    proc.join(timeout=10.0)
    if proc.exitcode != 0 or status != "ok":
        raise RuntimeError(str(payload))
    return payload


def _run_trt_and_precision_child(_: None = None) -> dict[str, Any]:
    """Run Benchmarks 1 & 2 in an isolated child process so parent retains 0 MB VRAM."""
    fp16_engine = Path("models/trt/yolo11n_vn_v4_b32.fp16.engine")
    int8_engine = Path("models/trt/yolo11n_vn_v4_b32.int8.engine")
    val_dir = Path("data/prepared/vn_vehicle_ft")

    fp16_tp = _bench_trt_engine(fp16_engine, "trt_fp16")
    int8_tp = _bench_trt_engine(int8_engine, "trt_int8")
    fp16_acc = _eval_precision(fp16_engine, "trt_fp16", val_dir)
    int8_acc = _eval_precision(int8_engine, "trt_int8", val_dir)
    return {
        "fp16_tp": fp16_tp,
        "int8_tp": int8_tp,
        "fp16_acc": fp16_acc,
        "int8_acc": int8_acc,
    }


def _run_e2e_child(
    cfg_dict: dict[str, Any], n_shards: int, d_stride: int, reid_on: bool, zero_copy: bool
) -> dict[str, Any]:
    cfg = load_multicam_profile("configs/edge_multicam_32cam_scale.yaml").model_validate(cfg_dict)
    return run_sharded_multicam_pipeline(
        cfg,
        num_shards=n_shards,
        max_frames=180,
        stagger_detect=True,
        analytics_on_detect_only=True,
        enable_reid_mtmc=reid_on,
        detect_stride=d_stride,
        zero_copy_nvdec=zero_copy,
    )


def main() -> int:
    fp16_engine = Path("models/trt/yolo11n_vn_v4_b32.fp16.engine")
    int8_engine = Path("models/trt/yolo11n_vn_v4_b32.int8.engine")
    if not fp16_engine.is_file() or not int8_engine.is_file():
        raise FileNotFoundError("Missing b32 engines under models/trt/ — run ops/export_nano.py")

    print("=== 1 & 2. Isolated TRT Throughput Sweep + Silver-Val Precision Check ===", flush=True)
    ctx = mp.get_context("spawn")
    p12 = _run_isolated(ctx, _run_trt_and_precision_child, None)

    fp16_tp = p12["fp16_tp"]
    int8_tp = p12["int8_tp"]
    fp16_acc = p12["fp16_acc"]
    int8_acc = p12["int8_acc"]
    fp16_map50 = float(fp16_acc.get("map50", fp16_acc.get("mAP50", 0.0)))
    int8_map50 = float(int8_acc.get("map50", int8_acc.get("mAP50", 0.0)))
    map50_drop = fp16_map50 - int8_map50
    use_int8 = map50_drop <= 0.03
    print("FP16:", fp16_tp, flush=True)
    print("INT8:", int8_tp, flush=True)
    print(
        f"FP16 mAP50={fp16_map50:.4f}, INT8 mAP50={int8_map50:.4f}, drop={map50_drop:+.4f}",
        flush=True,
    )

    cfg = load_multicam_profile("configs/edge_multicam_32cam_scale.yaml")

    print(
        "=== 3. 32-Camera Zero-Copy Scaling Sweep (180 frames/cam = 5,760 frames/run) ===",
        flush=True,
    )
    e2e_runs: list[dict[str, Any]] = []
    sweep = (
        ("1x32_zerocopy_stride4_reid", 1, 4, True, True),
        ("2x16_zerocopy_stride4_reid", 2, 4, True, True),
        ("4x8_zerocopy_stride4_reid", 4, 4, True, True),
        ("2x16_zerocopy_stride3_reid", 2, 3, True, True),
        ("1x32_zerocopy_stride3_reid", 1, 3, True, True),
    )
    cfg_dict = cfg.model_dump()
    for label, n_shards, d_stride, reid_on, zero_copy in sweep:
        print(f"Running {label}...", flush=True)
        try:
            res = _run_isolated(
                ctx, _run_e2e_child, cfg_dict, n_shards, d_stride, reid_on, zero_copy
            )
            res["run_label"] = label
            res["zero_copy_nvdec"] = zero_copy
            e2e_runs.append(res)
            print(
                f"  -> steady={res['steady_aggregate_fps']} agg "
                f"({res['steady_per_stream_fps']}/cam) "
                f"wall={res['wall_aggregate_fps']} ({res['wall_sec']}s) "
                f"vram={res['peak_vram_mb']} MiB rss={res['sum_shard_rss_mb']} MiB",
                flush=True,
            )
        except Exception as exc:
            print(f"  -> FAILED {label}: {exc}", flush=True)
            e2e_runs.append(
                {
                    "run_label": label,
                    "num_shards": n_shards,
                    "zero_copy_nvdec": zero_copy,
                    "error": str(exc),
                }
            )

    report = {
        "trt_throughput_fp16": fp16_tp,
        "trt_throughput_int8": int8_tp,
        "precision_fp16": fp16_acc,
        "precision_int8": int8_acc,
        "int8_gate_pass_le_3pct_drop": use_int8,
        "e2e_32cam_runs": e2e_runs,
    }
    out_path = Path("eval/results/scale_32cam_rtx5060.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
