"""4-gate box + 4-corner keypoint ONNX parity verifier for Nano LPD."""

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

from eval.check_detector_parity import _box_iou_matrix  # noqa: E402
from traffic_vn.detectors.budget import NANO_ONNX_MAX_MB, NANO_PARAM_HARD_CAP  # noqa: E402
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector  # noqa: E402
from traffic_vn.lpr.lpd_yolo_adapter import YOLO11nPoseLpdDetector  # noqa: E402
from traffic_vn.schemas import PlateDetection  # noqa: E402


@dataclass(frozen=True, slots=True)
class LpdParitySummary:
    """Box 4-gate parity + 4-corner Euclidean keypoint parity summary."""

    total_ref: int
    total_cand: int
    matched: int
    matched_recall: float
    matched_precision: float
    class_agreement: float
    mean_matched_iou: float
    mean_kpt_err_px: float
    passed: bool


def evaluate_lpd_parity(
    ref_batches: Sequence[Sequence[PlateDetection]],
    cand_batches: Sequence[Sequence[PlateDetection]],
    *,
    iou_match_thres: float = 0.50,
    min_class_agreement: float = 0.995,
    max_kpt_err_px: float = 1.5,
) -> LpdParitySummary:
    """Evaluate 4-gate box parity plus corner Euclidean error across matched plate detections."""
    total_ref = 0
    total_cand = 0
    matched = 0
    same_class = 0
    ious: list[float] = []
    kpt_errs: list[float] = []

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
            if iou_val < iou_match_thres:
                continue
            matched += 1
            ious.append(iou_val)
            if refs[r].plate_class == cands[c].plate_class:
                same_class += 1
            rc, cc = refs[r].corners_px, cands[c].corners_px
            if rc is not None and cc is not None:
                dists = np.linalg.norm(
                    np.asarray(rc, dtype=np.float64) - np.asarray(cc, dtype=np.float64),
                    axis=1,
                )
                kpt_errs.append(float(np.mean(dists)))

    if total_ref == 0 and total_cand == 0:
        return LpdParitySummary(0, 0, 0, 1.0, 1.0, 1.0, 1.0, 0.0, True)

    recall = matched / total_ref if total_ref > 0 else 0.0
    precision = matched / total_cand if total_cand > 0 else 0.0
    cls_agree = same_class / matched if matched > 0 else 0.0
    mean_iou = float(np.mean(ious)) if ious else 0.0
    mean_kpt = float(np.mean(kpt_errs)) if kpt_errs else 0.0
    passed = (
        recall >= 0.98
        and precision >= 0.98
        and cls_agree >= min_class_agreement
        and mean_iou >= 0.98
        and mean_kpt <= max_kpt_err_px
    )
    return LpdParitySummary(
        total_ref=total_ref,
        total_cand=total_cand,
        matched=matched,
        matched_recall=recall,
        matched_precision=precision,
        class_agreement=cls_agree,
        mean_matched_iou=mean_iou,
        mean_kpt_err_px=mean_kpt,
        passed=passed,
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check PyTorch vs ONNX parity for 4-corner LPD.")
    parser.add_argument("--weights", type=Path, default=Path("models/lpd_pose_4corner.pt"))
    parser.add_argument("--onnx", type=Path, default=Path("models/lpd_pose_4corner.onnx"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/prepared/lpd/images/val"))
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument(
        "--out-json", type=Path, default=Path("eval/results/M3_lpd_onnx_parity.json")
    )
    args = parser.parse_args(argv)

    img_paths = sorted(
        p
        for p in args.images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".png", ".jpeg"}
    )[: args.limit]
    frames = [im for p in img_paths if (im := cv2.imread(str(p))) is not None]
    if not frames:
        raise FileNotFoundError(f"No readable images in {args.images_dir}")

    pt_det = YOLO11nPoseLpdDetector(args.weights, device="cpu")
    pt_det.warmup(2)
    ref_batches = pt_det.predict_batch(frames)

    providers_report: dict[str, dict[str, object]] = {}
    all_passed = True
    for ep in ("CPUExecutionProvider", "CUDAExecutionProvider"):
        ox_det = OnnxLpdPoseDetector(args.onnx, providers=[ep])
        ox_det.warmup(2)
        cand_batches = ox_det.predict_batch(frames)
        summary = evaluate_lpd_parity(ref_batches, cand_batches)
        providers_report[ox_det.backend] = asdict(summary)
        if not summary.passed:
            all_passed = False

    size_mb = round(args.onnx.stat().st_size / (1024.0 * 1024.0), 4)
    report = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "images_evaluated": len(frames),
        "param_count": pt_det.param_count,
        "onnx_size_mb": size_mb,
        "within_budget": pt_det.param_count <= NANO_PARAM_HARD_CAP and size_mb <= NANO_ONNX_MAX_MB,
        "providers": providers_report,
        "all_passed": all_passed,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
