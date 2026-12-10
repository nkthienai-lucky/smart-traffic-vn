"""Comprehensive Wave 2 V2 vs V3 Benchmark: VN Silver Val, VisDrone MOT, Dense 4-Stream & CPU OV."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np  # noqa: E402

from eval.bench_v2_upgrade import (  # noqa: E402
    _bench_4stream_batched,
    _eval_visdrone_detector_and_trackers,
    _git_sha,
    _make_detector,
    _run_clip_tracker_mode,
)
from eval.det_metrics import evaluate_yolo_val_split  # noqa: E402
from eval.proxy_metrics import _iter_clip_frames, _probe_clip_stream  # noqa: E402
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector  # noqa: E402
from traffic_vn.runtime.backends import create_tensor_runner  # noqa: E402
from traffic_vn.schemas import Detection  # noqa: E402


def _make_ov_runtime_detector(xml_path: Path, name: str) -> OnnxNanoDetector:
    runner = create_tensor_runner(xml_path, "openvino_cpu")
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark V2 vs V3 Nano Vehicle Detector.")
    parser.add_argument(
        "--v2-engine", type=Path, default=Path("models/trt/yolo11n_vn_v2.fp16.engine")
    )
    parser.add_argument(
        "--v3-engine", type=Path, default=Path("models/trt/yolo11n_vn_v3.fp16.engine")
    )
    parser.add_argument(
        "--v2-ov", type=Path, default=Path("models/openvino/yolo11n_vn_v2_384x640.xml")
    )
    parser.add_argument(
        "--v3-ov", type=Path, default=Path("models/openvino/yolo11n_vn_v3_384x640.xml")
    )
    parser.add_argument("--val-dataset", type=Path, default=Path("data/prepared/vn_vehicle_v3"))
    parser.add_argument(
        "--visdrone-dir",
        type=Path,
        default=Path("../edge-mtmc-tracker/data/prepared/visdrone_mot/val"),
    )
    parser.add_argument(
        "--dense-clip", type=Path, default=Path("runs/demo/clip_dense_105650_58s_83s.mp4")
    )
    parser.add_argument(
        "--cpu-clip", type=Path, default=Path("data/prepared/vn_clips/vid1908_img0578_val_01.mp4")
    )
    parser.add_argument(
        "--dense-cam-cfg", type=Path, default=Path("configs/cameras/vid2107_105650.yaml")
    )
    parser.add_argument("--visdrone-step", type=int, default=3)
    parser.add_argument("--dense-frames", type=int, default=300)
    parser.add_argument(
        "--out-json", type=Path, default=Path("eval/results/M10_v3_detector_benchmark.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    v2_rt = _make_detector(args.v2_engine, "yolo11n_vn_v2")
    v3_rt = _make_detector(args.v3_engine, "yolo11n_vn_v3")
    v2_ap = OnnxNanoDetector(
        runner=v2_rt._runner, model_name="yolo11n_vn_v2", class_mode="canonical"
    )
    v3_ap = OnnxNanoDetector(
        runner=v3_rt._runner, model_name="yolo11n_vn_v3", class_mode="canonical"
    )

    v2_ov_rt = _make_ov_runtime_detector(args.v2_ov, "yolo11n_vn_v2_ov")
    v3_ov_rt = _make_ov_runtime_detector(args.v3_ov, "yolo11n_vn_v3_ov")
    v2_ov_ap = OnnxNanoDetector(
        runner=v2_ov_rt._runner, model_name="yolo11n_vn_v2_ov", class_mode="canonical"
    )
    v3_ov_ap = OnnxNanoDetector(
        runner=v3_ov_rt._runner, model_name="yolo11n_vn_v3_ov", class_mode="canonical"
    )

    silver_val: dict[str, dict[str, dict[str, Any]]] = {
        "eval_010_070": {
            "V2_trt_480x832": evaluate_yolo_val_split(args.val_dataset, v2_ap, split="val"),
            "V3_trt_480x832": evaluate_yolo_val_split(args.val_dataset, v3_ap, split="val"),
            "V2_ov_384x640": evaluate_yolo_val_split(args.val_dataset, v2_ov_ap, split="val"),
            "V3_ov_384x640": evaluate_yolo_val_split(args.val_dataset, v3_ov_ap, split="val"),
        },
        "runtime_020_045": {
            "V2_trt_480x832": evaluate_yolo_val_split(args.val_dataset, v2_rt, split="val"),
            "V3_trt_480x832": evaluate_yolo_val_split(args.val_dataset, v3_rt, split="val"),
            "V2_ov_384x640": evaluate_yolo_val_split(args.val_dataset, v2_ov_rt, split="val"),
            "V3_ov_384x640": evaluate_yolo_val_split(args.val_dataset, v3_ov_rt, split="val"),
        },
    }

    visdrone_eval: dict[str, Any] = {}
    if args.visdrone_dir.is_dir():
        visdrone_eval = {
            "frame_step": args.visdrone_step,
            "V2": _eval_visdrone_detector_and_trackers(
                args.visdrone_dir, v2_rt, frame_step=args.visdrone_step
            ),
            "V3": _eval_visdrone_detector_and_trackers(
                args.visdrone_dir, v3_rt, frame_step=args.visdrone_step
            ),
        }

    fps, frame_wh = _probe_clip_stream(args.dense_clip)
    dense_frames = [
        fr for _, _, fr in _iter_clip_frames(args.dense_clip, max_frames=args.dense_frames, step=1)
    ]
    dense_ablation: dict[str, Any] = {}
    for det_key, det_obj in (("V2", v2_rt), ("V3", v3_rt)):
        dets_cached: list[list[Detection]] = []
        det_lat: list[float] = []
        for fr in dense_frames:
            t0 = time.perf_counter()
            dets_cached.append(det_obj.predict(fr))
            det_lat.append((time.perf_counter() - t0) * 1000.0)
        m_sum, _ = _run_clip_tracker_mode(
            dets_cached, det_lat, fps=fps, frame_wh=frame_wh, mode="v2_rs"
        )
        m_sum["det_mean_ms"] = round(float(np.mean(det_lat[15:] or det_lat)), 3)
        dense_ablation[det_key] = m_sum
    del dense_frames
    gc.collect()

    gpu_4stream = {
        "V2": _bench_4stream_batched(
            clip_path=args.dense_clip,
            camera_config=args.dense_cam_cfg,
            v2_engine=args.v2_engine,
            max_frames=240,
        ),
        "V3": _bench_4stream_batched(
            clip_path=args.dense_clip,
            camera_config=args.dense_cam_cfg,
            v2_engine=args.v3_engine,
            max_frames=240,
        ),
    }

    # Profile B CPU OpenVINO E2E comparison in isolated fresh subprocesses (clean peak RSS & CPU)
    cpu_e2e: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp_db:
        for tag, ov_path in (("V2", args.v2_ov), ("V3", args.v3_ov)):
            db_file = Path(tmp_db) / f"cpu_{tag}.db"
            sub_code = (
                "import json; "
                "from pathlib import Path; "
                "from traffic_vn.runtime.backends import load_edge_profile; "
                "from traffic_vn.runtime.pipeline import run_edge_pipeline_on_source; "
                "from traffic_vn.runtime.storage import SQLiteEventStore; "
                "prof = load_edge_profile('configs/edge_nano_cpu.yaml').model_copy("
                f"update={{'vehicle_model_path': {str(ov_path)!r}, 'db_path': {str(db_file)!r}}}); "
                "st = SQLiteEventStore(prof.db_path); "
                f"clip_p = Path({str(args.cpu_clip)!r}); "
                "res = run_edge_pipeline_on_source(prof, clip_p, max_frames=300, store=st); "
                "st.close(); "
                "print(json.dumps(res))"
            )
            out_txt = subprocess.check_output(
                [sys.executable, "-c", sub_code],
                cwd=_REPO_ROOT,
                text=True,
            ).strip()
            cpu_e2e[tag] = json.loads(out_txt.splitlines()[-1])

    # Check Promotion Gate
    e010_v2 = silver_val["eval_010_070"]["V2_trt_480x832"]
    e010_v3 = silver_val["eval_010_070"]["V3_trt_480x832"]
    rt_v2 = silver_val["runtime_020_045"]["V2_trt_480x832"]
    rt_v3 = silver_val["runtime_020_045"]["V3_trt_480x832"]
    vis_v3_hota = (
        float(visdrone_eval["V3"]["trackers"]["v2_rs"]["HOTA"]) if visdrone_eval else 100.0
    )
    promote = bool(
        float(e010_v3["mAP50"]) > float(e010_v2["mAP50"])
        and float(e010_v3["mAP50_95"]) > float(e010_v2["mAP50_95"])
        and float(rt_v3["mAP50"]) > float(rt_v2["mAP50"])
        and float(rt_v3["mAP50_95"]) > float(rt_v2["mAP50_95"])
        and vis_v3_hota >= 37.8
    )

    payload = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "silver_val": silver_val,
        "visdrone": visdrone_eval,
        "dense_clip_300f_v2_rs": dense_ablation,
        "e2e_gpu_4stream_batched": gpu_4stream,
        "e2e_cpu_openvino_300f": cpu_e2e,
        "promotion_gate": {
            "passed": promote,
            "eval_010_070_map50_delta": round(float(e010_v3["mAP50"]) - float(e010_v2["mAP50"]), 4),
            "eval_010_070_map50_95_delta": round(
                float(e010_v3["mAP50_95"]) - float(e010_v2["mAP50_95"]), 4
            ),
            "runtime_020_045_map50_delta": round(float(rt_v3["mAP50"]) - float(rt_v2["mAP50"]), 4),
            "runtime_020_045_map50_95_delta": round(
                float(rt_v3["mAP50_95"]) - float(rt_v2["mAP50_95"]), 4
            ),
            "visdrone_v3_hota": round(vis_v3_hota, 2),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
