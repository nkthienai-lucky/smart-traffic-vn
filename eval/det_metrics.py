"""Pure NumPy COCO 101-point AP evaluator for BaseDetector predictions vs YOLO labels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES
from traffic_vn.detectors.base import BaseDetector

_IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10, dtype=np.float64)
_RECALL_POINTS = np.linspace(0.0, 1.0, 101, dtype=np.float64)


def _compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    ix1, iy1 = np.maximum(ax1, bx1), np.maximum(ay1, by1)
    ix2, iy2 = np.minimum(ax2, bx2), np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


def _ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    if len(recalls) == 0:
        return 0.0
    p_env = precisions.astype(np.float64, copy=True)
    for i in range(len(p_env) - 2, -1, -1):
        p_env[i] = max(p_env[i], p_env[i + 1])
    indices = np.searchsorted(recalls, _RECALL_POINTS, side="left")
    vals = np.where(indices < len(p_env), p_env[np.minimum(indices, len(p_env) - 1)], 0.0)
    return float(np.mean(vals))


def compute_coco_ap(
    ground_truths: Sequence[Sequence[tuple[int, tuple[float, float, float, float]]]],
    predictions: Sequence[Sequence[Any]],
    *,
    class_names: Mapping[int, str] | None = None,
) -> dict[str, object]:
    """Compute COCO mAP50, mAP50-95, and per-class AP50 from XYXY pixel boxes."""
    if len(ground_truths) != len(predictions):
        raise ValueError("ground_truths and predictions must have equal image counts")

    active_classes = class_names if class_names is not None else CANONICAL_CLASSES
    name_to_id = {name: cid for cid, name in active_classes.items()}
    per_class_ap50: dict[str, float] = {}
    ap50_vals: list[float] = []
    ap50_95_vals: list[float] = []

    for cid, cname in active_classes.items():
        gt_by_img: dict[int, np.ndarray] = {}
        total_gt = 0
        pred_records: list[tuple[float, int, np.ndarray]] = []

        for img_idx, (gt_list, det_list) in enumerate(zip(ground_truths, predictions, strict=True)):
            c_gts = [box for g_cid, box in gt_list if g_cid == cid]
            if c_gts:
                gt_by_img[img_idx] = np.asarray(c_gts, dtype=np.float64)
                total_gt += len(c_gts)
            for d in det_list:
                d_cid = getattr(d, "class_id", None)
                if d_cid is None:
                    p_cls = getattr(d, "plate_class", None)
                    d_cid = name_to_id.get(str(p_cls), -1)
                if int(d_cid) == cid:
                    box_arr = np.asarray(d.xyxy, dtype=np.float64)
                    pred_records.append((float(d.conf), img_idx, box_arr))

        if total_gt == 0:
            continue

        pred_records.sort(key=lambda r: -r[0])
        aps_across_iou: list[float] = []

        for iou_thr in _IOU_THRESHOLDS:
            matched_flags: dict[int, np.ndarray] = {
                img_idx: np.zeros(len(arr), dtype=bool) for img_idx, arr in gt_by_img.items()
            }
            tp = np.zeros(len(pred_records), dtype=np.float64)
            fp = np.zeros(len(pred_records), dtype=np.float64)

            for p_idx, (_, img_idx, p_box) in enumerate(pred_records):
                gt_arr = gt_by_img.get(img_idx)
                if gt_arr is None or len(gt_arr) == 0:
                    fp[p_idx] = 1.0
                    continue
                ious = _compute_iou_matrix(p_box[None, :], gt_arr)[0]
                avail_ious = np.where(matched_flags[img_idx], -1.0, ious)
                best_gt = int(np.argmax(avail_ious))
                if avail_ious[best_gt] >= iou_thr:
                    matched_flags[img_idx][best_gt] = True
                    tp[p_idx] = 1.0
                else:
                    fp[p_idx] = 1.0

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recalls = tp_cum / float(total_gt)
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
            aps_across_iou.append(_ap_101(recalls, precisions))

        ap50 = aps_across_iou[0]
        ap50_95 = float(np.mean(aps_across_iou))
        per_class_ap50[cname] = round(ap50, 4)
        ap50_vals.append(ap50)
        ap50_95_vals.append(ap50_95)

    return {
        "mAP50": round(float(np.mean(ap50_vals)), 4) if ap50_vals else 0.0,
        "mAP50_95": round(float(np.mean(ap50_95_vals)), 4) if ap50_95_vals else 0.0,
        "mAP50_motorbike": per_class_ap50.get("motorbike", 0.0),
        "per_class_ap50": per_class_ap50,
    }


def evaluate_yolo_val_split(
    dataset_dir: Path,
    detector: BaseDetector | Any,
    *,
    split: str = "val",
    class_names: Mapping[int, str] | None = None,
) -> dict[str, object]:
    """Run detector over a YOLO image/label split and compute Silver-Val COCO AP."""
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    img_paths = sorted(
        p
        for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".png", ".jpeg"}
    )
    if not img_paths:
        raise FileNotFoundError(f"No images found under {img_dir}")

    gt_all: list[list[tuple[int, tuple[float, float, float, float]]]] = []
    pred_all: list[list[Any]] = []
    detector.warmup(2)

    for img_path in img_paths:
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise RuntimeError(f"Failed reading image {img_path}")
        h, w = frame.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        gt_boxes: list[tuple[int, tuple[float, float, float, float]]] = []
        if lbl_path.is_file():
            for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                parts = ln.split()
                cid = int(parts[0])
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
                x1 = (cx - 0.5 * bw) * w
                y1 = (cy - 0.5 * bh) * h
                x2 = (cx + 0.5 * bw) * w
                y2 = (cy + 0.5 * bh) * h
                gt_boxes.append((cid, (x1, y1, x2, y2)))
        gt_all.append(gt_boxes)
        pred_all.append(list(detector.predict(frame)))

    return compute_coco_ap(gt_all, pred_all, class_names=class_names)
