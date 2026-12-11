"""M11 Wave 3 Benchmark Suite: OCR v2 Ablation, CPU/OpenVINO/Tracker Tuning, & Multi-Cam MTMC."""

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
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from eval.bench_m3_lpr import _eval_lpr_ablation  # noqa: E402
from eval.bench_v2_upgrade import _make_detector  # noqa: E402
from eval.bench_v3_upgrade import _make_ov_runtime_detector  # noqa: E402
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
from traffic_vn.api.app import create_app  # noqa: E402
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector  # noqa: E402
from traffic_vn.runtime.multicam import (  # noqa: E402
    MultiCamFrameHub,
    load_multicam_profile,
    run_multicam_edge_pipeline,
)
from traffic_vn.runtime.storage import SQLiteEventStore  # noqa: E402
from traffic_vn.schemas import Detection, PerspectiveTrackerConfig, TrackState  # noqa: E402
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


def _run_cpu_profile_subprocess(
    *,
    profile_path: Path,
    clip_path: Path,
    cam_cfg_path: Path,
    ov_xml_path: Path,
    max_frames: int,
) -> dict[str, Any]:
    """Run Profile B CPU in a clean subprocess so peak RSS is isolated and uncontaminated."""
    code = f"""
import json
from pathlib import Path
from traffic_vn.runtime.backends import load_edge_profile
from traffic_vn.runtime.pipeline import run_edge_pipeline_on_source
from traffic_vn.runtime.storage import SQLiteEventStore

cfg = load_edge_profile({str(profile_path)!r})
cfg = cfg.model_copy(update={{
    "camera_config_path": {str(cam_cfg_path)!r},
    "vehicle_model_path": {str(ov_xml_path)!r},
    "db_path": "/tmp/m11_cpu_bench_{ov_xml_path.stem}_{clip_path.stem}.db",
    "rerun_rrd_path": None,
}})
p = Path(cfg.db_path)
if p.exists():
    p.unlink()
store = SQLiteEventStore(cfg.db_path)
try:
    res = run_edge_pipeline_on_source(cfg, {str(clip_path)!r}, max_frames={max_frames}, store=store)
    res["db_confirmed_plates"] = store.row_counts()["confirmed_plates"]
finally:
    store.close()
    p.unlink(missing_ok=True)
print("M11_CPU_JSON:" + json.dumps(res))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("M11_CPU_JSON:"):
            return dict(json.loads(line[len("M11_CPU_JSON:") :]))
    raise RuntimeError(f"Missing M11_CPU_JSON in subprocess stdout: {proc.stdout[-500:]}")


def _eval_tracker_sweep(
    *,
    visdrone_dir: Path,
    v3_engine: Path,
    dense_clip: Path,
    dense_frames_n: int,
    step: int = 3,
) -> dict[str, Any]:
    det = _make_detector(v3_engine, "yolo11n_vn_v3")
    dense_fps, dense_wh = _probe_clip_stream(dense_clip)
    dense_frames = [
        fr for _, _, fr in _iter_clip_frames(dense_clip, max_frames=dense_frames_n, step=1)
    ]
    dense_dets: list[list[Detection]] = []
    det_lat: list[float] = []
    for fr in dense_frames:
        t0 = time.perf_counter()
        dense_dets.append(det.predict(fr))
        det_lat.append((time.perf_counter() - t0) * 1000.0)

    # Pre-run VisDrone detections once so sweep only measures tracker sensitivity cleanly.
    seq_dirs = [
        p for p in sorted(visdrone_dir.iterdir()) if p.is_dir() and (p / "seqinfo.ini").is_file()
    ]
    seqs = [p.name for p in seq_dirs]
    vd_dets: dict[str, tuple[float, tuple[int, int], list[list[Detection]]]] = {}
    for seq_dir in seq_dirs:
        seq_fps, _ = _read_seqinfo(seq_dir)
        eff_fps = seq_fps / float(step)
        img_paths = sorted((seq_dir / "img1").glob("*.jpg"))[::step]
        if not img_paths:
            raise FileNotFoundError(f"No .jpg images in {seq_dir / 'img1'}")
        first = cv2.imread(str(img_paths[0]))
        if first is None:
            raise RuntimeError(f"Failed reading {img_paths[0]}")
        fh, fw = first.shape[:2]
        seq_dets: list[list[Detection]] = []
        for idx in range(0, len(img_paths), 4):
            batch_imgs: list[Any] = []
            for p in img_paths[idx : idx + 4]:
                im = cv2.imread(str(p))
                if im is None:
                    raise RuntimeError(f"Failed reading {p}")
                batch_imgs.append(im)
            seq_dets.extend(det.predict_batch(batch_imgs))
        vd_dets[seq_dir.name] = (eff_fps, (fw, fh), seq_dets)

    sweep_configs = [
        ("baseline_060_055", 0.60, 0.55),
        ("tuned_065_058", 0.65, 0.58),
    ]
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="m11_vd_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        sub_gt_root = tmp_root / "gt"
        out_root = tmp_root / "out"
        prepare_subsampled_visdrone_gt(visdrone_dir, sub_gt_root, frame_step=step)
        for label, fconf, athres in sweep_configs:
            # Dense clip
            trk = PerspectiveCBIoUTracker(
                PerspectiveTrackerConfig(
                    fast_confirm_conf=fconf,
                    activation_thres=athres,
                    use_rust_core=True,
                    effective_fps=dense_fps,
                )
            )
            per_fr: list[list[TrackState]] = []
            lifespans: dict[int, int] = {}
            trk_lat: list[float] = []
            for fi, dlist in enumerate(dense_dets):
                ts_ms = round(fi * 1000.0 / max(1.0, dense_fps))
                t0 = time.perf_counter()
                trks = trk.update(dlist, frame_idx=fi, ts_ms=ts_ms, frame_wh=dense_wh)
                trk_lat.append((time.perf_counter() - t0) * 1000.0)
                per_fr.append(trks)
                for t in trks:
                    lifespans[t.track_id] = lifespans.get(t.track_id, 0) + 1
            proxy = compute_proxy_metrics(
                per_frame_detections=dense_dets,
                per_frame_tracks=per_fr,
                frame_wh=dense_wh,
                warmup_frames=15,
                det_latencies_ms=det_lat,
                track_latencies_ms=trk_lat,
            )

            # VisDrone MOT-val
            pred_dir = out_root / label
            pred_dir.mkdir(parents=True, exist_ok=True)
            for seq_name, (eff_fps, s_wh, seq_dets) in vd_dets.items():
                vd_trk = PerspectiveCBIoUTracker(
                    PerspectiveTrackerConfig(
                        fast_confirm_conf=fconf,
                        activation_thres=athres,
                        use_rust_core=True,
                        effective_fps=eff_fps,
                    )
                )
                lines: list[str] = []
                for fi, dlist in enumerate(seq_dets, start=1):
                    ts_ms = round((fi - 1) * 1000.0 / max(1.0, eff_fps))
                    trks = vd_trk.update(dlist, frame_idx=fi - 1, ts_ms=ts_ms, frame_wh=s_wh)
                    for t in trks:
                        x1, y1, x2, y2 = t.xyxy
                        lines.append(
                            f"{fi},{t.track_id},{x1:.2f},{y1:.2f},"
                            f"{max(1.0, x2 - x1):.2f},{max(1.0, y2 - y1):.2f},"
                            f"{t.conf:.4f},-1,-1,-1\n"
                        )
                (pred_dir / f"{seq_name}.txt").write_text("".join(lines), encoding="utf-8")
            vd_metrics = _evaluate_trackeval(sub_gt_root, out_root, label, seqs)
            results[label] = {
                "fast_confirm_conf": fconf,
                "activation_thres": athres,
                "visdrone": vd_metrics,
                "dense_clip": {
                    "unique_confirmed_ids": len(lifespans),
                    "short_tracks_le_15f": sum(1 for v in lifespans.values() if v <= 15),
                    "frag_rate_per_1k": proxy["track_fragmentation_rate_per_1k_frames"],
                    "short_track_ghost_ratio": proxy["short_track_ghost_ratio"],
                },
            }
    return results


def _run_multicam_e2e(profile_path: Path, max_frames: int) -> dict[str, Any]:
    cfg = load_multicam_profile(profile_path)
    tmp_db = Path(f"/tmp/m11_multicam_e2e_{max_frames}.db")
    if tmp_db.exists():
        tmp_db.unlink()
    cfg = cfg.model_copy(update={"db_path": str(tmp_db)})
    store = SQLiteEventStore(cfg.db_path)
    multi_hub = MultiCamFrameHub([s.camera_id for s in cfg.streams])
    try:
        summary = run_multicam_edge_pipeline(
            cfg,
            max_frames=max_frames,
            store=store,
            multi_hub=multi_hub,
            encode_hud_jpeg=True,
        )
        app = create_app(store, multi_hub=multi_hub)
        client = TestClient(app)
        cams_resp = client.get("/api/v1/cameras")
        gl_resp = client.get("/api/v1/global-tracks?limit=50")
        pl_resp = client.get("/api/v1/plates?limit=50")
        an_resp = client.get("/api/v1/plate-anomalies?limit=50")
        with client.stream("GET", "/api/v1/grid.mjpeg?max_frames=1") as gstream:
            grid_ok = gstream.status_code == 200 and (b"--frame" in gstream.read())
        row_counts = store.row_counts()
        return {
            "summary": summary,
            "row_counts": row_counts,
            "api_checks": {
                "cameras_status": cams_resp.status_code,
                "cameras_count": len(cams_resp.json().get("cameras", [])),
                "global_tracks_status": gl_resp.status_code,
                "global_tracks_total": gl_resp.json().get("total", 0),
                "plates_status": pl_resp.status_code,
                "plates_total": pl_resp.json().get("total", 0),
                "anomalies_status": an_resp.status_code,
                "grid_mjpeg_ok": grid_ok,
            },
        }
    finally:
        store.close()
        tmp_db.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run M11 Wave 3 benchmarks.")
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--skip-tuning", action="store_true")
    parser.add_argument("--skip-multicam", action="store_true")
    parser.add_argument("--multicam-frames", type=int, default=300)
    args = parser.parse_args(list(argv) if argv is not None else None)

    sha = _git_sha()
    now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")

    if not args.skip_ocr:
        ocr_ab = _eval_lpr_ablation(
            Path("data/prepared/lpr"),
            Path("models/lpr_ocr_raw_baseline.onnx"),
            Path("models/lpr_ocr_nano_v2.onnx"),
            Path("models/lpd_pose_4corner.onnx"),
        )
        ocr_ab["model_evaluated"] = "models/lpr_ocr_nano_v2.onnx"
        out_ocr = Path("eval/results/M11_ocr_v2_ablation.json")
        out_ocr.write_text(json.dumps(ocr_ab, indent=2), encoding="utf-8")
        print("Saved", out_ocr, flush=True)

    if not args.skip_tuning:
        val_dir = Path("data/prepared/vn_vehicle_v3")
        ov_384 = Path("models/openvino/yolo11n_vn_v3_384x640.xml")
        ov_480 = Path("models/openvino/yolo11n_vn_v3_480x832.xml")
        ov_det_compare: dict[str, Any] = {}
        for tag, xml_p in (("ov_384x640", ov_384), ("ov_480x832", ov_480)):
            if not xml_p.is_file():
                continue
            rt_det = _make_ov_runtime_detector(xml_p, f"v3_{tag}")
            ap_det = OnnxNanoDetector(runner=rt_det._runner, model_name=tag, class_mode="canonical")
            ov_det_compare[tag] = {
                "eval_010_070": evaluate_yolo_val_split(val_dir, ap_det, split="val"),
                "runtime_020_045": evaluate_yolo_val_split(val_dir, rt_det, split="val"),
                "cpu_img0578": _run_cpu_profile_subprocess(
                    profile_path=Path("configs/edge_nano_cpu.yaml"),
                    clip_path=Path("data/prepared/vn_clips/vid1908_img0578_val_01.mp4"),
                    cam_cfg_path=Path("configs/cameras/vid1908_img0578.yaml"),
                    ov_xml_path=xml_p,
                    max_frames=300,
                ),
                "cpu_img0577": _run_cpu_profile_subprocess(
                    profile_path=Path("configs/edge_nano_cpu.yaml"),
                    clip_path=Path("data/prepared/vn_clips/vid1908_img0577_test_01.mp4"),
                    cam_cfg_path=Path("configs/cameras/vid1908_img0577.yaml"),
                    ov_xml_path=xml_p,
                    max_frames=300,
                ),
            }

        tracker_sweep = _eval_tracker_sweep(
            visdrone_dir=Path("../edge-mtmc-tracker/data/prepared/visdrone_mot/val"),
            v3_engine=Path("models/trt/yolo11n_vn_v3.fp16.engine"),
            dense_clip=Path("runs/demo/clip_dense_105650_58s_83s.mp4"),
            dense_frames_n=300,
        )
        tuning_doc = {
            "schema_version": "1.0",
            "git_sha": sha,
            "created_at_iso": now_iso,
            "openvino_resolution_compare": ov_det_compare,
            "tracker_sensitivity_sweep": tracker_sweep,
        }
        out_tune = Path("eval/results/M11_cpu_and_ov_tuning.json")
        out_tune.write_text(json.dumps(tuning_doc, indent=2), encoding="utf-8")
        print("Saved", out_tune, flush=True)

    if not args.skip_multicam:
        mc_doc = {
            "schema_version": "1.0",
            "git_sha": sha,
            "created_at_iso": now_iso,
            **_run_multicam_e2e(Path("configs/edge_multicam_gpu.yaml"), args.multicam_frames),
        }
        out_mc = Path("eval/results/M11_multicam_live_e2e.json")
        out_mc.write_text(json.dumps(mc_doc, indent=2), encoding="utf-8")
        print("Saved", out_mc, flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
