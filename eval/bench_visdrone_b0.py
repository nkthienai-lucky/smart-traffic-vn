"""Anchor VisDrone2019-MOT-val B0 benchmark at native 30 FPS and simulated 10 FPS."""

from __future__ import annotations

import argparse
import configparser
import json
import shutil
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
import numpy as np  # noqa: E402

from traffic_vn.detectors.base import BaseDetector  # noqa: E402
from traffic_vn.schemas import Detection  # noqa: E402
from traffic_vn.tracking.baseline_bytetrack import BaselineByteTrack  # noqa: E402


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


def _read_seqinfo(seq_dir: Path) -> tuple[float, int]:
    ini_path = seq_dir / "seqinfo.ini"
    if not ini_path.is_file():
        raise FileNotFoundError(f"Missing seqinfo.ini: {ini_path}")
    parser = configparser.ConfigParser()
    parser.read(ini_path, encoding="utf-8")
    seq_sec = parser["Sequence"]
    return float(seq_sec.get("frameRate", "30")), int(seq_sec["seqLength"])


def prepare_subsampled_visdrone_gt(
    src_val_dir: Path,
    dst_dir: Path,
    *,
    frame_step: int = 3,
) -> list[str]:
    """Subsample VisDrone GT every frame_step frames and re-index frame IDs to 1..M."""
    seqs = [
        p.name
        for p in sorted(src_val_dir.iterdir())
        if p.is_dir() and (p / "seqinfo.ini").is_file()
    ]
    if not seqs:
        raise FileNotFoundError(f"No VisDrone sequences found in {src_val_dir}")

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    for seq in seqs:
        src_seq = src_val_dir / seq
        orig_fps, orig_len = _read_seqinfo(src_seq)
        sampled_orig_frames = list(range(1, orig_len + 1, frame_step))
        frame_map = {orig_f: new_f for new_f, orig_f in enumerate(sampled_orig_frames, start=1)}

        dst_seq = dst_dir / seq
        (dst_seq / "gt").mkdir(parents=True, exist_ok=True)

        parser = configparser.ConfigParser()
        parser.optionxform = str  # type: ignore[assignment]
        parser.read(src_seq / "seqinfo.ini", encoding="utf-8")
        parser["Sequence"]["frameRate"] = f"{orig_fps / frame_step:.4f}"
        parser["Sequence"]["seqLength"] = str(len(sampled_orig_frames))
        with (dst_seq / "seqinfo.ini").open("w", encoding="utf-8") as fh:
            parser.write(fh, space_around_delimiters=False)

        gt_lines: list[str] = []
        src_gt = src_seq / "gt" / "gt.txt"
        for line in src_gt.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split(",")
            orig_f = int(float(parts[0]))
            if orig_f in frame_map:
                parts[0] = str(frame_map[orig_f])
                gt_lines.append(",".join(parts))

        (dst_seq / "gt" / "gt.txt").write_text(
            "\n".join(gt_lines) + ("\n" if gt_lines else ""),
            encoding="utf-8",
        )
    return seqs


def _detect_sequence_frames(
    seq_dir: Path,
    detector: BaseDetector,
    *,
    batch_size: int = 8,
) -> tuple[list[list[Detection]], float, tuple[int, int]]:
    img_dir = seq_dir / "img1"
    img_paths = sorted(img_dir.glob("*.jpg"))
    if not img_paths:
        raise FileNotFoundError(f"No .jpg images in {img_dir}")

    first = cv2.imread(str(img_paths[0]))
    if first is None:
        raise RuntimeError(f"Failed reading image {img_paths[0]}")
    fh, fw = first.shape[:2]

    all_dets: list[list[Detection]] = []
    det_ms = 0.0
    for idx in range(0, len(img_paths), batch_size):
        chunk_paths = img_paths[idx : idx + batch_size]
        imgs = []
        for p in chunk_paths:
            im = cv2.imread(str(p))
            if im is None:
                raise RuntimeError(f"Failed reading image {p}")
            imgs.append(im)
        t0 = time.perf_counter()
        preds = detector.predict_batch(imgs)
        det_ms += (time.perf_counter() - t0) * 1000.0
        all_dets.extend(preds)
    return all_dets, det_ms, (fw, fh)


def _evaluate_trackeval(
    gt_dir: Path,
    tracker_out_root: Path,
    tracker_name: str,
    seqs: list[str],
) -> dict[str, Any]:
    from eval.trackeval_shim import import_trackeval
    from eval.visdrone_dataset import VisDroneMot2DBox

    te, _ = import_trackeval()
    eval_dataset = VisDroneMot2DBox(
        {
            "SKIP_SPLIT_FOL": True,
            "GT_FOLDER": str(gt_dir),
            "TRACKERS_FOLDER": str(tracker_out_root),
            "TRACKERS_TO_EVAL": [tracker_name],
            "TRACKER_SUB_FOLDER": "",
            "SEQ_INFO": {seq: None for seq in seqs},
            "DO_PREPROC": True,
            "CLASSES_TO_EVAL": ["pedestrian"],
            "PRINT_CONFIG": False,
        }
    )
    evaluator = te.Evaluator(
        {
            "USE_PARALLEL": False,
            "PLOT_CURVES": False,
            "PRINT_RESULTS": False,
            "PRINT_CONFIG": False,
            "TIME_PROGRESS": False,
            "OUTPUT_SUMMARY": False,
            "OUTPUT_DETAILED": False,
            "LOG_ON_ERROR": None,
        }
    )
    metrics = [
        te.metrics.HOTA(),
        te.metrics.CLEAR({"PRINT_CONFIG": False}),
        te.metrics.Identity({"PRINT_CONFIG": False}),
    ]
    output_res, output_msg = evaluator.evaluate([eval_dataset], metrics)
    status = output_msg["VisDroneMot2DBox"][tracker_name]
    if status != "Success":
        raise RuntimeError(f"TrackEval failed: {status}")

    raw = output_res["VisDroneMot2DBox"][tracker_name]["COMBINED_SEQ"]["pedestrian"]
    return {
        "HOTA": round(float(np.mean(raw["HOTA"]["HOTA"])) * 100.0, 2),
        "DetA": round(float(np.mean(raw["HOTA"]["DetA"])) * 100.0, 2),
        "AssA": round(float(np.mean(raw["HOTA"]["AssA"])) * 100.0, 2),
        "IDF1": round(float(raw["Identity"]["IDF1"]) * 100.0, 2),
        "MOTA": round(float(raw["CLEAR"]["MOTA"]) * 100.0, 2),
        "IDSW": int(raw["CLEAR"]["IDSW"]),
        "Frag": int(raw["CLEAR"]["Frag"]),
    }


def _run_tracker_mode(
    seqs: list[str],
    seq_dets: dict[str, list[list[Detection]]],
    seq_meta: dict[str, tuple[float, tuple[int, int]]],
    gt_dir: Path,
    *,
    frame_step: int,
    tracker_name: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp_out:
        out_root = Path(tmp_out)
        trk_dir = out_root / tracker_name
        trk_dir.mkdir(parents=True, exist_ok=True)

        trk_ms = 0.0
        total_frames = 0
        for seq in seqs:
            orig_fps, frame_wh = seq_meta[seq]
            eff_fps = orig_fps / frame_step
            tracker = BaselineByteTrack(effective_fps=eff_fps)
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
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )

        metrics = _evaluate_trackeval(gt_dir, out_root, tracker_name, seqs)
        metrics["num_frames"] = total_frames
        metrics["tracker_ms"] = round(trk_ms, 2)
        return metrics


def main(argv: Sequence[str] | None = None) -> int:
    from traffic_vn.detectors.yolo_adapter import YOLO11nDetector

    parser = argparse.ArgumentParser(
        description="Benchmark YOLO11n + BaselineByteTrack on VisDrone."
    )
    parser.add_argument(
        "--val-dir",
        type=Path,
        default=Path("../edge-mtmc-tracker/data/prepared/visdrone_mot/val"),
    )
    parser.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("eval/results/M1_visdrone_b0.json"),
    )
    args = parser.parse_args(argv)

    seqs = [
        p.name
        for p in sorted(args.val_dir.iterdir())
        if p.is_dir() and (p / "seqinfo.ini").is_file()
    ]
    if not seqs:
        raise FileNotFoundError(f"No sequences found in {args.val_dir}")

    detector = YOLO11nDetector(weights=args.weights, device="cuda:0")
    detector.warmup(3)

    seq_dets: dict[str, list[list[Detection]]] = {}
    seq_meta: dict[str, tuple[float, tuple[int, int]]] = {}
    total_det_ms = 0.0
    for seq in seqs:
        seq_dir = args.val_dir / seq
        orig_fps, _ = _read_seqinfo(seq_dir)
        dets, det_ms, frame_wh = _detect_sequence_frames(seq_dir, detector)
        seq_dets[seq] = dets
        seq_meta[seq] = (orig_fps, frame_wh)
        total_det_ms += det_ms

    native_metrics = _run_tracker_mode(
        seqs,
        seq_dets,
        seq_meta,
        args.val_dir,
        frame_step=1,
        tracker_name="b0_native_30fps",
    )

    with tempfile.TemporaryDirectory() as tmp_gt:
        gt_10fps_dir = Path(tmp_gt) / "visdrone_10fps"
        prepare_subsampled_visdrone_gt(args.val_dir, gt_10fps_dir, frame_step=3)
        sim10_metrics = _run_tracker_mode(
            seqs,
            seq_dets,
            seq_meta,
            gt_10fps_dir,
            frame_step=3,
            tracker_name="b0_simulated_10fps",
        )

    payload = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "dataset": str(args.val_dir),
        "detector": {
            "model": detector.model_name,
            "param_count": detector.param_count,
            "backend": detector.backend,
            "total_detector_ms_native": round(total_det_ms, 2),
        },
        "modes": {
            "native_30fps": native_metrics,
            "simulated_10fps": sim10_metrics,
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
