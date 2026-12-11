"""PyTorch vs ONNX parity verifier for NanoPlateCRNN OCR reader."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from traffic_vn.lpr.ctc_decode import _softmax, ctc_greedy_decode_with_probs  # noqa: E402
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector  # noqa: E402
from traffic_vn.lpr.ocr_model import build_ocr_model  # noqa: E402
from traffic_vn.lpr.ocr_onnx_adapter import OnnxPlateOcr, prepare_ocr_input_chw  # noqa: E402
from traffic_vn.lpr.rectify import preprocess_lpr_crop, rectify_lpr_crop_with_lpd  # noqa: E402
from traffic_vn.runtime.backends import create_tensor_runner  # noqa: E402
from traffic_vn.schemas import LprCropSample  # noqa: E402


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
    parser = argparse.ArgumentParser(description="Verify PyTorch vs ONNX parity for NanoPlateCRNN.")
    parser.add_argument("--weights", type=Path, default=Path("models/lpr_ocr_nano.pt"))
    parser.add_argument("--onnx", type=Path, default=Path("models/lpr_ocr_nano.onnx"))
    parser.add_argument("--trt-engine", type=Path, default=None)
    parser.add_argument("--arch", choices=["auto", "v1", "v2"], default="auto")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/prepared/lpr"))
    parser.add_argument("--lpd-onnx", type=Path, default=Path("models/lpd_pose_4corner.onnx"))
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument(
        "--out-json", type=Path, default=Path("eval/results/M3_ocr_onnx_parity.json")
    )
    args = parser.parse_args(argv)

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
    preprocess: Literal["rectify_4corner", "split_2line", "raw_resize"] = ckpt.get(
        "preprocess", "rectify_4corner"
    )
    resolved_arch: Literal["v1", "v2"] = (
        ckpt.get("arch", "v1") if args.arch == "auto" else args.arch
    )
    pt_model = build_ocr_model(resolved_arch).eval()
    pt_model.load_state_dict(ckpt["model_state"])
    lpd = (
        OnnxLpdPoseDetector(
            args.lpd_onnx,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            conf_floor=0.15,
        )
        if preprocess == "rectify_4corner"
        else None
    )
    if lpd is not None:
        lpd.warmup(2)

    raw_manifest = json.loads((args.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    val_samples = [
        LprCropSample.model_validate(item) for item in raw_manifest if item.get("split") == "val"
    ][: args.limit]
    if not val_samples:
        raise FileNotFoundError(f"No LPR val samples found under {args.dataset_dir}")

    crops: list[np.ndarray] = []
    pt_logits: list[np.ndarray] = []
    pt_texts: list[str] = []
    with torch.no_grad():
        for s in val_samples:
            bgr = cv2.imread(str(args.dataset_dir / s.image_relpath))
            if bgr is None:
                continue
            if preprocess == "rectify_4corner" and lpd is not None:
                pre, _ = rectify_lpr_crop_with_lpd(bgr, lpd.predict)
            else:
                est: Literal[1, 2] = 2 if s.estimated_lines == 2 else 1
                pre_mode: Literal["split_2line", "raw_resize"] = (
                    "raw_resize" if preprocess == "raw_resize" else "split_2line"
                )
                pre = preprocess_lpr_crop(bgr, est, mode=pre_mode)
            crops.append(pre)
            chw = prepare_ocr_input_chw(pre)
            logits = pt_model(torch.from_numpy(chw[None, ...])).numpy()[0]
            txt, _, _ = ctc_greedy_decode_with_probs(logits)
            pt_logits.append(logits)
            pt_texts.append(txt)

    providers_report: dict[str, dict[str, object]] = {}
    all_passed = True
    runners_to_check: list[OnnxPlateOcr] = [
        OnnxPlateOcr(args.onnx, providers=[ep])
        for ep in ("CPUExecutionProvider", "CUDAExecutionProvider")
    ]
    if args.trt_engine is not None and args.trt_engine.is_file():
        runners_to_check.append(
            OnnxPlateOcr(runner=create_tensor_runner(args.trt_engine, "trt_fp16"))
        )

    for ox_ocr in runners_to_check:
        ox_ocr.warmup(2)
        exact_matches = 0
        max_diff = 0.0
        mean_diffs: list[float] = []
        max_prob_diff = 0.0
        for pre, pt_lg, pt_txt in zip(crops, pt_logits, pt_texts, strict=True):
            ox_lg = ox_ocr.predict_raw_logits(pre)
            ox_txt, _, _ = ctc_greedy_decode_with_probs(ox_lg)
            if ox_txt == pt_txt:
                exact_matches += 1
            logit_abs = np.abs(ox_lg - pt_lg)
            mean_diffs.append(float(np.mean(logit_abs)))
            diff = float(np.max(logit_abs))
            if diff > max_diff:
                max_diff = diff
            prob_diff = float(np.max(np.abs(_softmax(ox_lg) - _softmax(pt_lg))))
            if prob_diff > max_prob_diff:
                max_prob_diff = prob_diff
        agree = exact_matches / max(1, len(crops))
        mean_diff = float(np.mean(mean_diffs)) if mean_diffs else 0.0
        passed = agree >= 0.995 and mean_diff <= 5e-3 and max_prob_diff <= 2e-2
        if not passed:
            all_passed = False
        providers_report[ox_ocr.backend] = {
            "exact_text_agreement": round(agree, 6),
            "mean_abs_logit_diff": round(mean_diff, 6),
            "max_prob_diff": round(max_prob_diff, 6),
            "max_abs_logit_diff": round(max_diff, 6),
            "passed": passed,
        }

    report = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "arch": resolved_arch,
        "crops_evaluated": len(crops),
        "preprocess": preprocess,
        "param_count": sum(int(p.numel()) for p in pt_model.parameters()),
        "onnx_size_mb": round(args.onnx.stat().st_size / (1024.0 * 1024.0), 4),
        "providers": providers_report,
        "all_passed": all_passed,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
