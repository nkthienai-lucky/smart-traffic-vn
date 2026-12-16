"""M3 Ablation Suite: LPD, 2-Line + Tilt OCR, Temporal Voting, and VN LPR Proxy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from eval.check_detector_parity import _box_iou_matrix  # noqa: E402
from eval.det_metrics import evaluate_yolo_val_split  # noqa: E402
from eval.proxy_metrics import (  # noqa: E402
    _iter_clip_frames,
    _peak_rss_mb,
    _probe_clip_stream,
    _sample_vram_mb,
)
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector  # noqa: E402
from traffic_vn.lpr.grammar import VN_OCR_ALPHABET, is_valid_vn_plate  # noqa: E402
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector  # noqa: E402
from traffic_vn.lpr.ocr_onnx_adapter import OnnxPlateOcr  # noqa: E402
from traffic_vn.lpr.pipeline import LprCascade  # noqa: E402
from traffic_vn.lpr.rectify import (  # noqa: E402
    compute_plate_quality,
    preprocess_lpr_crop,
    rectify_lpr_crop_with_lpd,
    warp_plate_4corner,
)
from traffic_vn.lpr.voting import TemporalPlateVoter  # noqa: E402
from traffic_vn.schemas import (  # noqa: E402
    ClipManifestItem,
    LprCropSample,
    TemporalVotingConfig,
)
from traffic_vn.tracking.factory import create_tracker  # noqa: E402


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


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(preds: Sequence[str], refs: Sequence[str]) -> float:
    """Compute micro Character Error Rate across aligned prediction/reference sequences."""
    total_edits = 0
    total_chars = 0
    for pred, ref in zip(preds, refs, strict=True):
        total_edits += _levenshtein(pred, ref)
        total_chars += len(ref)
    if total_chars == 0:
        return 0.0
    return total_edits / float(total_chars)


def _eval_lpd_ablation(
    lpd_dir: Path,
    box_onnx: Path,
    pose_onnx: Path,
) -> dict[str, Any]:
    lpd_names = {0: "LpD", 1: "LpV"}
    img_dir = lpd_dir / "images" / "val"
    lbl_dir = lpd_dir / "labels" / "val"
    val_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg"})
    bench_paths = val_paths[:200]

    models_out: dict[str, Any] = {}
    for label, onnx_path in (("lpd_box_baseline", box_onnx), ("lpd_pose_4corner", pose_onnx)):
        gpu_det = OnnxLpdPoseDetector(
            onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        ap_metrics = evaluate_yolo_val_split(lpd_dir, gpu_det, split="val", class_names=lpd_names)

        # Normalized 4-corner Euclidean error (normalized by GT bbox diagonal) for pose model
        corner_errs: list[float] = []
        gpu_lat: list[float] = []
        for img_path in bench_paths:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            h, w = frame.shape[:2]
            t0 = time.perf_counter()
            preds = gpu_det.predict(frame)
            gpu_lat.append((time.perf_counter() - t0) * 1000.0)
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                continue
            gt_boxes: list[np.ndarray] = []
            gt_kpts: list[np.ndarray] = []
            for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = ln.split()
                if len(parts) < 17:
                    continue
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
                gt_boxes.append(
                    np.array(
                        [
                            (cx - 0.5 * bw) * w,
                            (cy - 0.5 * bh) * h,
                            (cx + 0.5 * bw) * w,
                            (cy + 0.5 * bh) * h,
                        ],
                        dtype=np.float64,
                    )
                )
                pts = np.array(
                    [
                        [float(parts[5 + 3 * k]) * w, float(parts[5 + 3 * k + 1]) * h]
                        for k in range(4)
                    ],
                    dtype=np.float64,
                )
                gt_kpts.append(pts)
            if gt_boxes and preds:
                p_arr = np.asarray([d.xyxy for d in preds], dtype=np.float64)
                g_arr = np.asarray(gt_boxes, dtype=np.float64)
                iou = _box_iou_matrix(g_arr, p_arr)
                rows, cols = linear_sum_assignment(-iou)
                for g_i, p_i in zip(rows.tolist(), cols.tolist(), strict=True):
                    if iou[g_i, p_i] >= 0.50 and preds[p_i].corners_px is not None:
                        diag = float(
                            np.hypot(g_arr[g_i, 2] - g_arr[g_i, 0], g_arr[g_i, 3] - g_arr[g_i, 1])
                        )
                        pk = np.asarray(preds[p_i].corners_px, dtype=np.float64)
                        err = float(np.mean(np.linalg.norm(pk - gt_kpts[g_i], axis=1))) / max(
                            diag, 1.0
                        )
                        corner_errs.append(err)

        cpu_det = OnnxLpdPoseDetector(onnx_path, providers=["CPUExecutionProvider"])
        cpu_det.warmup(2)
        cpu_lat: list[float] = []
        for img_path in bench_paths[:60]:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            t0 = time.perf_counter()
            cpu_det.predict(frame)
            cpu_lat.append((time.perf_counter() - t0) * 1000.0)

        models_out[label] = {
            "param_count": gpu_det.param_count,
            "onnx_size_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 4),
            "metrics": ap_metrics,
            "mean_corner_err_norm": round(float(np.mean(corner_errs)), 5) if corner_errs else None,
            "gpu_latency_p50_ms": round(float(np.percentile(gpu_lat, 50)), 3) if gpu_lat else 0.0,
            "gpu_latency_p95_ms": round(float(np.percentile(gpu_lat, 95)), 3) if gpu_lat else 0.0,
            "cpu_latency_p95_ms": round(float(np.percentile(cpu_lat, 95)), 3) if cpu_lat else 0.0,
        }

    return {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "val_images": len(val_paths),
        "models": models_out,
    }


def _score_ocr_list(
    preds: Sequence[str], refs: Sequence[str], lines: Sequence[int]
) -> dict[str, Any]:
    total = max(1, len(refs))
    exact_all = sum(p == r for p, r in zip(preds, refs, strict=True)) / float(total)
    valid_rate = sum(is_valid_vn_plate(p) for p in preds) / float(total)
    idx_1 = [i for i, ln in enumerate(lines) if ln == 1]
    idx_2 = [i for i, ln in enumerate(lines) if ln == 2]
    em_1 = sum(preds[i] == refs[i] for i in idx_1) / float(len(idx_1)) if idx_1 else 0.0
    em_2 = sum(preds[i] == refs[i] for i in idx_2) / float(len(idx_2)) if idx_2 else 0.0
    return {
        "samples": len(refs),
        "exact_match": round(exact_all, 4),
        "exact_match_1line": round(em_1, 4),
        "exact_match_2line": round(em_2, 4),
        "cer": round(compute_cer(preds, refs), 4),
        "vn_regex_valid_rate": round(valid_rate, 4),
    }


def split_val_indices_by_plate(
    train_texts: Sequence[str], val_texts: Sequence[str]
) -> tuple[list[int], list[int]]:
    """Return `(seen, disjoint)` val row indices by whether the plate string occurs in train."""
    train_set = set(train_texts)
    seen = [i for i, t in enumerate(val_texts) if t in train_set]
    disjoint = [i for i, t in enumerate(val_texts) if t not in train_set]
    return seen, disjoint


def evaluate_ocr_static(
    lpr_dir: Path,
    *,
    ocr_onnx: Path,
    lpd_onnx: Path,
    providers: Sequence[str],
    plate_disjoint: bool,
    decoders: Sequence[str] = ("beam",),
) -> dict[str, Any]:
    """Score one OCR ONNX model on the static LPR val split (4-corner rectify + VN grammar).

    With `plate_disjoint`, also report val rows whose plate string is absent from train and the
    complementary rows. The split was used for checkpoint selection, so no subset is a test set.

    Every decoder in `decoders` ("beam" = width 10, "greedy") sees the same rectified crops. The
    call order alternates per row, and latency covers one full `OnnxPlateOcr.predict` call
    (preprocess, inference, CTC decode, grammar); LPD and rectification are excluded.
    """
    manifest_path = lpr_dir / "manifest.json"
    manifest = [
        LprCropSample.model_validate(item)
        for item in json.loads(manifest_path.read_text(encoding="utf-8"))
    ]
    train_texts = [s.plate_text_norm for s in manifest if s.split == "train"]
    val_samples = [s for s in manifest if s.split == "val"]
    refs = [s.plate_text_norm for s in val_samples]
    lines = [int(s.estimated_lines) for s in val_samples]

    lpd = OnnxLpdPoseDetector(lpd_onnx, providers=providers, conf_floor=0.15)
    lpd.warmup(2)
    ocr_by_decoder = {
        name: OnnxPlateOcr(ocr_onnx, providers=providers, use_beam_search=name == "beam")
        for name in decoders
    }
    for ocr in ocr_by_decoder.values():
        ocr.warmup(2)

    heights: list[int] = []
    preds: dict[str, list[str]] = {name: [] for name in ocr_by_decoder}
    latency_ms: dict[str, list[float]] = {name: [] for name in ocr_by_decoder}
    for row, sample in enumerate(val_samples):
        bgr = cv2.imread(str(lpr_dir / sample.image_relpath))
        if bgr is None:
            raise FileNotFoundError(f"Unreadable val image: {lpr_dir / sample.image_relpath}")
        heights.append(int(bgr.shape[0]))
        rectified, _ = rectify_lpr_crop_with_lpd(bgr, lpd.predict)
        order = list(ocr_by_decoder)
        if row % 2:
            order.reverse()
        for name in order:
            t0 = time.perf_counter()
            text = ocr_by_decoder[name].predict(rectified).corrected_text
            latency_ms[name].append((time.perf_counter() - t0) * 1000.0)
            preds[name].append(text)

    all_idx = list(range(len(val_samples)))
    groups: dict[str, list[int]] = {"all": all_idx}
    if plate_disjoint:
        seen, disjoint = split_val_indices_by_plate(train_texts, refs)
        groups["plate_disjoint"] = disjoint
        groups["plate_seen_in_train"] = seen
    for name, idx in list(groups.items()):
        groups[f"{name}_h20"] = [i for i in idx if heights[i] >= 20]

    per_decoder: dict[str, Any] = {}
    for name, texts in preds.items():
        lat = latency_ms[name]
        per_decoder[name] = {
            "predict_latency_ms": {
                "samples": len(lat),
                "mean": round(float(np.mean(lat)), 3),
                "p50": round(float(np.percentile(lat, 50)), 3),
                "p95": round(float(np.percentile(lat, 95)), 3),
            },
            "subsets": {
                group: _score_ocr_list(
                    [texts[i] for i in idx], [refs[i] for i in idx], [lines[i] for i in idx]
                )
                for group, idx in groups.items()
            },
        }
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "split": "data/prepared/lpr val (also used for OCR checkpoint selection)",
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "ocr_onnx": str(ocr_onnx),
        "lpd_onnx": str(lpd_onnx),
        "providers": list(providers),
        "cpu_count": os.cpu_count(),
        "loadavg_at_end": [round(v, 2) for v in os.getloadavg()],
        "preprocess": "rectify_4corner",
        "prediction": "corrected_text (CTC decode + VN grammar)",
        "train_rows": len(train_texts),
        "val_rows": len(val_samples),
        "decoders": per_decoder,
    }
    if len(preds) == 2:
        first, second = list(preds)
        ok_a = [p == r for p, r in zip(preds[first], refs, strict=True)]
        ok_b = [p == r for p, r in zip(preds[second], refs, strict=True)]
        pairs = list(zip(ok_a, ok_b, strict=True))
        report["paired"] = {
            "decoders": [first, second],
            "samples": len(refs),
            "same_prediction": sum(
                a == b for a, b in zip(preds[first], preds[second], strict=True)
            ),
            "both_correct": sum(a and b for a, b in pairs),
            "only_first_correct": sum(a and not b for a, b in pairs),
            "only_second_correct": sum(b and not a for a, b in pairs),
            "neither_correct": sum(not a and not b for a, b in pairs),
        }
    return report


def _eval_lpr_ablation(
    lpr_dir: Path,
    raw_ocr_onnx: Path,
    split_ocr_onnx: Path,
    pose_lpd_onnx: Path,
) -> dict[str, Any]:
    raw_manifest = json.loads((lpr_dir / "manifest.json").read_text(encoding="utf-8"))
    val_samples = [
        LprCropSample.model_validate(item) for item in raw_manifest if item.get("split") == "val"
    ]
    refs = [s.plate_text_norm for s in val_samples]
    est_lines = [s.estimated_lines for s in val_samples]
    raw_bgrs = [cv2.imread(str(lpr_dir / s.image_relpath)) for s in val_samples]

    raw_ocr = OnnxPlateOcr(
        raw_ocr_onnx, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    split_ocr = OnnxPlateOcr(
        split_ocr_onnx, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    split_ocr_cpu = OnnxPlateOcr(split_ocr_onnx, providers=["CPUExecutionProvider"])
    raw_ocr.warmup(2)
    split_ocr.warmup(2)
    split_ocr_cpu.warmup(2)

    lpd_pose = OnnxLpdPoseDetector(
        pose_lpd_onnx,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        conf_floor=0.15,
    )
    lpd_pose.warmup(2)

    raw_preds: list[str] = []
    split_raw_preds: list[str] = []
    split_corr_preds: list[str] = []
    heights: list[int] = []
    gpu_lat: list[float] = []
    cpu_lat: list[float] = []

    for idx, (bgr, ln) in enumerate(zip(raw_bgrs, est_lines, strict=True)):
        if bgr is None:
            raw_preds.append("")
            split_raw_preds.append("")
            split_corr_preds.append("")
            heights.append(0)
            continue
        heights.append(int(bgr.shape[0]))
        est: Literal[1, 2] = 2 if ln == 2 else 1
        pre_raw = preprocess_lpr_crop(bgr, est, mode="raw_resize")
        raw_preds.append(raw_ocr.predict(pre_raw).raw_text)

        pre_rect, _ = rectify_lpr_crop_with_lpd(bgr, lpd_pose.predict)
        t0 = time.perf_counter()
        res_split = split_ocr.predict(pre_rect)
        gpu_lat.append((time.perf_counter() - t0) * 1000.0)
        split_raw_preds.append(res_split.raw_text)
        split_corr_preds.append(res_split.corrected_text)

        if idx < 200:
            t1 = time.perf_counter()
            split_ocr_cpu.predict(pre_rect)
            cpu_lat.append((time.perf_counter() - t1) * 1000.0)

    h20_idx = [i for i, h_val in enumerate(heights) if h_val >= 20]
    h20_refs = [refs[i] for i in h20_idx]
    h20_lines = [est_lines[i] for i in h20_idx]

    # Perspective Tilt Stress-Test (+-25 deg on 416x416 road-gray canvas with real Pose LPD)
    tilt_rng = np.random.default_rng(42)
    stress_indices = list(range(0, len(val_samples), max(1, len(val_samples) // 250)))[:250]
    axis_preds: list[str] = []
    warp_preds: list[str] = []
    stress_refs: list[str] = []
    stress_lines: list[int] = []
    lpd_hits = 0

    for idx in stress_indices:
        bgr = raw_bgrs[idx]
        s = val_samples[idx]
        if bgr is None:
            continue
        est = 2 if s.estimated_lines == 2 else 1
        stress_refs.append(s.plate_text_norm)
        stress_lines.append(est)

        # Normalize base plate size nicely inside center of 416x416 road-gray canvas
        target_pw = 160 if est == 1 else 140
        target_ph = 48 if est == 1 else 104
        plate_resized = cv2.resize(bgr, (target_pw, target_ph), interpolation=cv2.INTER_CUBIC)
        src_pts = np.array(
            [[0, 0], [target_pw - 1, 0], [target_pw - 1, target_ph - 1], [0, target_ph - 1]],
            dtype=np.float32,
        )
        angle_rad = float(np.deg2rad(tilt_rng.uniform(-25.0, 25.0)))
        cx, cy = 208.0, 208.0
        rot = np.array(
            [[np.cos(angle_rad), -np.sin(angle_rad)], [np.sin(angle_rad), np.cos(angle_rad)]],
            dtype=np.float32,
        )
        centered = src_pts - np.array([target_pw * 0.5, target_ph * 0.5], dtype=np.float32)
        skew = tilt_rng.uniform(-6.0, 6.0, size=(4, 2)).astype(np.float32)
        dst_pts = (centered @ rot.T) + np.array([cx, cy], dtype=np.float32) + skew
        canvas = np.full((416, 416, 3), 114, dtype=np.uint8)
        mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped_plate = cv2.warpPerspective(
            plate_resized,
            mat,
            (416, 416),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(114, 114, 114),
        )
        mask = cv2.warpPerspective(
            np.full((target_ph, target_pw), 255, dtype=np.uint8), mat, (416, 416)
        )
        canvas[mask > 0] = warped_plate[mask > 0]

        det_plates = lpd_pose.predict(canvas)
        if not det_plates:
            axis_preds.append("")
            warp_preds.append("")
            continue
        lpd_hits += 1
        det_p = det_plates[0]
        bx1, by1, bx2, by2 = (int(round(v)) for v in det_p.xyxy)
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(416, bx2), min(416, by2)
        axis_crop = canvas[by1:by2, bx1:bx2]
        if axis_crop.size > 0 and min(axis_crop.shape[:2]) >= 8:
            pre_axis = preprocess_lpr_crop(axis_crop, 1, mode="raw_resize")
            axis_preds.append(raw_ocr.predict(pre_axis).corrected_text)
        else:
            axis_preds.append("")

        corners = det_p.corners_px or (
            (float(bx1), float(by1)),
            (float(bx2), float(by1)),
            (float(bx2), float(by2)),
            (float(bx1), float(by2)),
        )
        try:
            rect = warp_plate_4corner(canvas, corners, det_p.plate_class)
            warp_preds.append(split_ocr.predict(rect).corrected_text)
        except Exception:
            warp_preds.append("")

    # Multi-Frame Track Voting Stress-Test (7 noisy frames/track)
    vote_rng = np.random.default_rng(77)
    sf_vote_preds: list[str] = []
    tv_vote_preds: list[str] = []
    vote_refs: list[str] = []
    vote_lines: list[int] = []
    voter_flips = 0
    voter_cfg = TemporalVotingConfig(min_valid_votes=3, min_lock_weight=1.4, consensus_min=0.60)
    for idx in stress_indices:
        bgr = raw_bgrs[idx]
        s = val_samples[idx]
        if bgr is None:
            continue
        est = 2 if s.estimated_lines == 2 else 1
        base_pre, _ = rectify_lpr_crop_with_lpd(bgr, lpd_pose.predict)
        voter = TemporalPlateVoter(voter_cfg)
        first_pred = ""
        for k in range(7):
            noisy = base_pre.copy().astype(np.float32)
            blur_k = 3 if k % 2 == 0 else 5
            if k >= 4:
                noisy = cv2.GaussianBlur(noisy, (blur_k, blur_k), sigmaX=1.2)
            gain = float(vote_rng.uniform(0.65, 1.35))
            noisy = np.clip(noisy * gain + float(vote_rng.uniform(-25.0, 25.0)), 0.0, 255.0).astype(
                np.uint8
            )
            ocr_res, probs = split_ocr.predict_with_probs(noisy)
            if k == 0:
                first_pred = ocr_res.corrected_text
            q = compute_plate_quality(noisy, float(vote_rng.uniform(0.65, 0.95)))
            voter.add_observation(
                1,
                raw_text=ocr_res.raw_text,
                corrected_text=ocr_res.corrected_text,
                char_probs=probs,
                quality_weight=max(0.05, q),
                is_valid_vn_regex=ocr_res.is_valid_vn_regex,
            )
        final_st = voter.get_state(1)
        sf_vote_preds.append(first_pred)
        tv_vote_preds.append((final_st.plate_text or first_pred) if final_st else first_pred)
        if final_st is not None:
            voter_flips += final_st.flip_count
        vote_refs.append(s.plate_text_norm)
        vote_lines.append(est)

    return {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "alphabet_size": len(VN_OCR_ALPHABET),
        "static_val": {
            "raw_resize_baseline": _score_ocr_list(raw_preds, refs, est_lines),
            "rectify_4corner_raw_ctc": _score_ocr_list(split_raw_preds, refs, est_lines),
            "rectify_4corner_plus_vn_grammar": _score_ocr_list(split_corr_preds, refs, est_lines),
            "readable_h20": {
                "raw_resize_baseline": _score_ocr_list(
                    [raw_preds[i] for i in h20_idx], h20_refs, h20_lines
                ),
                "rectify_4corner_raw_ctc": _score_ocr_list(
                    [split_raw_preds[i] for i in h20_idx], h20_refs, h20_lines
                ),
                "rectify_4corner_plus_vn_grammar": _score_ocr_list(
                    [split_corr_preds[i] for i in h20_idx], h20_refs, h20_lines
                ),
            },
            "gpu_latency_p50_ms": round(float(np.percentile(gpu_lat, 50)), 3) if gpu_lat else 0.0,
            "gpu_latency_p95_ms": round(float(np.percentile(gpu_lat, 95)), 3) if gpu_lat else 0.0,
            "cpu_latency_p95_ms": round(float(np.percentile(cpu_lat, 95)), 3) if cpu_lat else 0.0,
            "param_count": split_ocr.param_count,
            "onnx_size_mb": round(split_ocr_onnx.stat().st_size / (1024.0 * 1024.0), 4),
        },
        "perspective_tilt_stress_25deg": {
            "lpd_detection_rate": round(lpd_hits / max(1, len(stress_refs)), 4),
            "axis_crop_plus_ocr": _score_ocr_list(axis_preds, stress_refs, stress_lines),
            "four_corner_warp_plus_split_ocr": _score_ocr_list(
                warp_preds, stress_refs, stress_lines
            ),
        },
        "temporal_voting_noisy_track_stress": {
            "single_frame": _score_ocr_list(sf_vote_preds, vote_refs, vote_lines),
            "quality_weighted_temporal_voting": {
                **_score_ocr_list(tv_vote_preds, vote_refs, vote_lines),
                "mean_flip_rate": round(voter_flips / max(1, len(vote_refs)), 4),
            },
        },
    }


def _eval_vn_lpr_proxy(
    clips_manifest: Path,
    veh_onnx: Path,
    lpd_onnx: Path,
    ocr_onnx: Path,
    *,
    max_frames: int = 300,
) -> dict[str, Any]:
    clips_dir = clips_manifest.parent
    raw_clips = json.loads(clips_manifest.read_text(encoding="utf-8"))
    eval_clips = [
        ClipManifestItem.model_validate(item)
        for item in raw_clips
        if item.get("split") in {"val", "test"}
    ]

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    det = OnnxNanoDetector(veh_onnx, providers=providers, class_mode="canonical")
    lpd = OnnxLpdPoseDetector(lpd_onnx, providers=providers)
    ocr = OnnxPlateOcr(ocr_onnx, providers=providers)
    det.warmup(2)
    lpd.warmup(2)
    ocr.warmup(2)

    runs_out: dict[str, Any] = {}
    for clip in eval_clips:
        clip_path = clips_dir / f"{clip.clip_id}.mp4"
        fps, frame_wh = _probe_clip_stream(clip_path)
        tracker = create_tracker(None, effective_fps=fps)
        cascade = LprCascade(lpd, ocr, cam_id=clip.clip_id)

        e2e_lat_ms: list[float] = []
        n_frames = 0
        for _, f_idx, frame in _iter_clip_frames(clip_path, max_frames=max_frames, step=1):
            ts_ms = round(f_idx * 1000.0 / max(1.0, fps))
            t0 = time.perf_counter()
            dets = det.predict(frame)
            tracks = tracker.update(dets, frame_idx=f_idx, ts_ms=ts_ms, frame_wh=frame_wh)
            cascade.process_frame(frame, tracks, frame_idx=f_idx)
            e2e_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            n_frames += 1

        warm = e2e_lat_ms[15:] if len(e2e_lat_ms) > 15 else e2e_lat_ms
        mean_ms = float(np.mean(warm)) if warm else 0.0
        runs_out[clip.clip_id] = {
            "split": clip.split,
            "frames": n_frames,
            **cascade.summary_metrics(),
            "e2e_fps": round(1000.0 / mean_ms, 2) if mean_ms > 0.0 else 0.0,
            "e2e_p95_ms": round(float(np.percentile(warm, 95)), 3) if warm else 0.0,
            "peak_vram_mb": round(_sample_vram_mb(), 2),
            "peak_rss_mb": round(_peak_rss_mb(), 2),
        }

    return {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "clips": runs_out,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run full M3 LPD + OCR + VN LPR Proxy ablations.")
    parser.add_argument("--lpd-dir", type=Path, default=Path("data/prepared/lpd"))
    parser.add_argument("--lpr-dir", type=Path, default=Path("data/prepared/lpr"))
    parser.add_argument(
        "--clips-manifest", type=Path, default=Path("data/prepared/vn_clips/manifest.json")
    )
    parser.add_argument("--veh-onnx", type=Path, default=Path("models/yolo11n_vn_e1.onnx"))
    parser.add_argument("--lpd-box-onnx", type=Path, default=Path("models/lpd_box_baseline.onnx"))
    parser.add_argument("--lpd-pose-onnx", type=Path, default=Path("models/lpd_pose_4corner.onnx"))
    parser.add_argument(
        "--ocr-raw-onnx", type=Path, default=Path("models/lpr_ocr_raw_baseline.onnx")
    )
    parser.add_argument("--ocr-split-onnx", type=Path, default=Path("models/lpr_ocr_nano.onnx"))
    parser.add_argument(
        "--out-lpd-json", type=Path, default=Path("eval/results/M3_lpd_ablation.json")
    )
    parser.add_argument(
        "--out-lpr-json", type=Path, default=Path("eval/results/M3_lpr_ablation.json")
    )
    parser.add_argument(
        "--out-proxy-json", type=Path, default=Path("eval/results/M3_vn_lpr_proxy.json")
    )
    parser.add_argument(
        "--ocr-static-out",
        type=Path,
        default=None,
        help="Only run the static OCR val evaluation and write its report to this new file.",
    )
    parser.add_argument("--ocr-static-onnx", type=Path, default=Path("models/lpr_ocr_nano_v2.onnx"))
    parser.add_argument(
        "--plate-disjoint",
        action="store_true",
        help="With --ocr-static-out: also score val rows whose plate string is absent from train.",
    )
    parser.add_argument(
        "--ocr-decoders",
        default="beam",
        help="With --ocr-static-out: comma-separated CTC decoders to score (beam, greedy).",
    )
    parser.add_argument(
        "--cpu", action="store_true", help="With --ocr-static-out: CPUExecutionProvider only."
    )
    args = parser.parse_args(argv)

    if args.plate_disjoint and args.ocr_static_out is None:
        parser.error("--plate-disjoint requires --ocr-static-out")
    if args.ocr_static_out is not None:
        decoder_names = tuple(d.strip() for d in args.ocr_decoders.split(",") if d.strip())
        if not decoder_names or set(decoder_names) - {"beam", "greedy"}:
            parser.error("--ocr-decoders accepts beam, greedy, or both")
        if args.ocr_static_out.exists():
            parser.error(f"{args.ocr_static_out} exists; choose a new artifact path")
        providers = (
            ["CPUExecutionProvider"]
            if args.cpu
            else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        static_rep = evaluate_ocr_static(
            args.lpr_dir,
            ocr_onnx=args.ocr_static_onnx,
            lpd_onnx=args.lpd_pose_onnx,
            providers=providers,
            plate_disjoint=args.plate_disjoint,
            decoders=decoder_names,
        )
        args.ocr_static_out.parent.mkdir(parents=True, exist_ok=True)
        args.ocr_static_out.write_text(json.dumps(static_rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(static_rep, indent=2))
        return 0

    lpd_rep = _eval_lpd_ablation(args.lpd_dir, args.lpd_box_onnx, args.lpd_pose_onnx)
    args.out_lpd_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_lpd_json.write_text(json.dumps(lpd_rep, indent=2), encoding="utf-8")

    lpr_rep = _eval_lpr_ablation(
        args.lpr_dir, args.ocr_raw_onnx, args.ocr_split_onnx, args.lpd_pose_onnx
    )
    args.out_lpr_json.write_text(json.dumps(lpr_rep, indent=2), encoding="utf-8")

    proxy_rep = _eval_vn_lpr_proxy(
        args.clips_manifest, args.veh_onnx, args.lpd_pose_onnx, args.ocr_split_onnx
    )
    args.out_proxy_json.write_text(json.dumps(proxy_rep, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "lpd_ablation": str(args.out_lpd_json),
                "lpr_ablation": str(args.out_lpr_json),
                "vn_lpr_proxy": str(args.out_proxy_json),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
