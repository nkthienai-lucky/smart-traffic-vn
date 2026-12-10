"""4-gate ONNX parity verifier comparing YOLO11nDetector vs OnnxNanoDetector."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from traffic_vn.schemas import Detection  # noqa: E402


@dataclass(frozen=True, slots=True)
class ParitySummary:
    """4-gate parity summary between reference PyTorch detector and candidate ONNX detector."""

    total_ref: int
    total_cand: int
    matched: int
    matched_recall: float
    matched_precision: float
    class_agreement: float
    mean_matched_iou: float
    passed: bool


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


def evaluate_parity(
    ref_batches: Sequence[Sequence[Detection]],
    cand_batches: Sequence[Sequence[Detection]],
    *,
    iou_match_thres: float = 0.50,
    min_class_agreement: float = 0.995,
) -> ParitySummary:
    """Compute 4-gate parity metrics across matched frames."""
    total_ref = 0
    total_cand = 0
    matched = 0
    same_class = 0
    ious: list[float] = []

    for refs, cands in zip(ref_batches, cand_batches, strict=True):
        total_ref += len(refs)
        total_cand += len(cands)
        if not refs or not cands:
            continue

        r_boxes = np.asarray([d.xyxy for d in refs], dtype=np.float64)
        c_boxes = np.asarray([d.xyxy for d in cands], dtype=np.float64)
        iou_mat = _box_iou_matrix(r_boxes, c_boxes)
        rows, cols = linear_sum_assignment(-iou_mat)
        for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
            iou_val = float(iou_mat[r, c])
            if iou_val >= iou_match_thres:
                matched += 1
                ious.append(iou_val)
                if refs[r].class_id == cands[c].class_id:
                    same_class += 1

    if total_ref == 0 and total_cand == 0:
        return ParitySummary(0, 0, 0, 1.0, 1.0, 1.0, 1.0, True)

    recall = matched / total_ref if total_ref > 0 else 0.0
    precision = matched / total_cand if total_cand > 0 else 0.0
    cls_agree = same_class / matched if matched > 0 else 0.0
    mean_iou = float(np.mean(ious)) if ious else 0.0
    passed = (
        recall >= 0.98
        and precision >= 0.98
        and cls_agree >= min_class_agreement
        and mean_iou >= 0.98
    )
    return ParitySummary(
        total_ref=total_ref,
        total_cand=total_cand,
        matched=matched,
        matched_recall=recall,
        matched_precision=precision,
        class_agreement=cls_agree,
        mean_matched_iou=mean_iou,
        passed=passed,
    )


def _sample_video_frames(clip_path: Path, max_frames: int = 50) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video clip for parity check: {clip_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames
    step = max(1, total // max_frames)
    frames: list[np.ndarray] = []
    idx = 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            frames.append(frame)
        idx += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"Zero frames read from {clip_path}")
    return frames


def main(argv: Sequence[str] | None = None) -> int:
    from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
    from traffic_vn.detectors.yolo_adapter import YOLO11nDetector

    parser = argparse.ArgumentParser(description="Verify 4-gate PyTorch vs ONNX detector parity.")
    parser.add_argument(
        "--clip",
        type=Path,
        default=Path("data/prepared/vn_clips/vid1908_img0578_val_01.mp4"),
    )
    parser.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--onnx", type=Path, default=Path("models/yolo11n.onnx"))
    parser.add_argument("--num-frames", type=int, default=50)
    parser.add_argument(
        "--class-mode",
        choices=["auto", "coco", "canonical"],
        default="auto",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("eval/results/M1_onnx_parity.json"),
    )
    args = parser.parse_args(argv)

    frames = _sample_video_frames(args.clip, max_frames=args.num_frames)
    pt_det = YOLO11nDetector(
        weights=args.weights,
        device="cuda:0",
        class_mode=args.class_mode,
    )
    if not args.onnx.is_file():
        pt_det.export_onnx(args.onnx)

    pt_det.warmup(2)
    ref_preds = [pt_det.predict(f) for f in frames]

    try:
        git_sha = (
            subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=True,
            ).stdout.strip()
            or "unknown"
        )
    except (OSError, subprocess.SubprocessError):
        git_sha = "unknown"

    report: dict[str, object] = {
        "schema_version": "1.0",
        "git_sha": git_sha,
        "frames_evaluated": len(frames),
        "param_count": pt_det.param_count,
        "onnx_size_mb": round(args.onnx.stat().st_size / (1024.0 * 1024.0), 4),
        "providers": {},
    }

    all_passed = True
    providers_out: dict[str, object] = {}
    for prov in ("CPUExecutionProvider", "CUDAExecutionProvider"):
        onnx_det = OnnxNanoDetector(
            args.onnx,
            providers=[prov],
            class_mode=args.class_mode,
        )
        onnx_det.warmup(2)
        cand_preds = [onnx_det.predict(f) for f in frames]
        summary = evaluate_parity(ref_preds, cand_preds)
        providers_out[onnx_det.backend] = asdict(summary)
        if not summary.passed:
            all_passed = False

    report["providers"] = providers_out
    report["all_passed"] = all_passed
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
