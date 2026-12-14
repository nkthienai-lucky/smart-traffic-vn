"""Build Dual-Teacher WBF + Rare-Class/Hard-Case V3 dataset with 2-stage curriculum lists."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import yaml

from traffic_vn.data_centric.hard_case_miner import _frame_phash
from traffic_vn.data_centric.hash_utils import cross_hamming_match, hex_hashes_to_uint8
from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES, COCO_TO_CANONICAL
from traffic_vn.data_centric.teacher_labeler import load_teacher_yolo
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import ClipManifestItem

_RARE_CLASS_IDS: frozenset[int] = frozenset({2, 3, 4})  # bus, truck, bicycle


def agnostic_nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    iou_thr: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse overlapping cross-class WBF duplicates to the highest-confidence prediction."""
    if len(boxes) <= 1:
        return (
            np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            np.asarray(scores, dtype=np.float32).reshape(-1),
            np.asarray(labels, dtype=np.int64).reshape(-1),
        )
    boxes_f = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores_f = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels_i = np.asarray(labels, dtype=np.int64).reshape(-1)
    order = np.argsort(-scores_f, kind="mergesort")
    areas = np.maximum(0.0, boxes_f[:, 2] - boxes_f[:, 0]) * np.maximum(
        0.0, boxes_f[:, 3] - boxes_f[:, 1]
    )
    keep: list[int] = []
    for idx in order.tolist():
        if keep:
            kept_arr = boxes_f[keep]
            ix1 = np.maximum(kept_arr[:, 0], boxes_f[idx, 0])
            iy1 = np.maximum(kept_arr[:, 1], boxes_f[idx, 1])
            ix2 = np.minimum(kept_arr[:, 2], boxes_f[idx, 2])
            iy2 = np.minimum(kept_arr[:, 3], boxes_f[idx, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            union = np.maximum(1e-12, areas[keep] + areas[idx] - inter)
            if float(np.max(inter / union)) >= iou_thr:
                continue
        keep.append(idx)
    keep_arr = np.asarray(keep, dtype=np.int64)
    return (
        np.asarray(boxes_f[keep_arr], dtype=np.float32),
        np.asarray(scores_f[keep_arr], dtype=np.float32),
        labels_i[keep_arr],
    )


def wbf_fuse_boxes(
    boxes_list: Sequence[np.ndarray],
    scores_list: Sequence[np.ndarray],
    labels_list: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    *,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.20,
    conf_type: Literal["avg", "max"] = "avg",
    post_nms_iou_thr: float | None = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted Boxes Fusion (pure NumPy) across heterogeneous teacher/TTA predictions.

    Inputs contain normalized `[x1, y1, x2, y2]` coordinates in `[0, 1]`.
    Returns `(fused_boxes (K, 4), fused_scores (K,), fused_labels (K,))`.
    """
    n_models = len(boxes_list)
    if n_models == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )
    if len(scores_list) != n_models or len(labels_list) != n_models:
        raise ValueError("boxes_list, scores_list, and labels_list must share the same length")

    w_arr = (
        [max(0.0, float(w)) for w in weights]
        if weights is not None
        else [1.0 for _ in range(n_models)]
    )
    if len(w_arr) != n_models:
        raise ValueError(f"weights length {len(w_arr)} != models length {n_models}")
    weight_sum = max(1e-6, float(sum(w_arr)))

    # Collect filtered boxes grouped by canonical class label
    per_cls: dict[int, list[tuple[float, float, int, np.ndarray]]] = {}
    for m_idx, (b_raw, s_raw, l_raw) in enumerate(
        zip(boxes_list, scores_list, labels_list, strict=True)
    ):
        wm = w_arr[m_idx]
        if wm <= 0.0 or len(b_raw) == 0:
            continue
        boxes = np.asarray(b_raw, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(s_raw, dtype=np.float64).reshape(-1)
        labels = np.asarray(l_raw, dtype=np.int64).reshape(-1)
        for box, sc, cid in zip(boxes, scores, labels, strict=True):
            if not np.all(np.isfinite(box)) or not np.isfinite(sc) or sc < skip_box_thr:
                continue
            x1, y1, x2, y2 = (
                float(max(0.0, min(1.0, box[0]))),
                float(max(0.0, min(1.0, box[1]))),
                float(max(0.0, min(1.0, box[2]))),
                float(max(0.0, min(1.0, box[3]))),
            )
            if x2 <= x1 or y2 <= y1:
                continue
            per_cls.setdefault(int(cid), []).append(
                (float(sc), float(sc) * wm, m_idx, np.array([x1, y1, x2, y2], dtype=np.float64))
            )

    out_boxes: list[np.ndarray] = []
    out_scores: list[float] = []
    out_labels: list[int] = []

    for cid, dets in sorted(per_cls.items()):
        dets.sort(key=lambda item: item[1], reverse=True)
        # Cluster state: [sum_weighted_box (4,), sum_w_score, best_raw_score, model_scores_dict]
        clusters: list[list[Any]] = []
        rep_boxes: list[np.ndarray] = []

        for raw_sc, w_sc, m_idx, box in dets:
            best_idx = -1
            best_iou = -1.0
            if rep_boxes:
                rep_mat = np.stack(rep_boxes, axis=0)
                ix1 = np.maximum(rep_mat[:, 0], box[0])
                iy1 = np.maximum(rep_mat[:, 1], box[1])
                ix2 = np.minimum(rep_mat[:, 2], box[2])
                iy2 = np.minimum(rep_mat[:, 3], box[3])
                inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                area_rep = np.maximum(0.0, rep_mat[:, 2] - rep_mat[:, 0]) * np.maximum(
                    0.0, rep_mat[:, 3] - rep_mat[:, 1]
                )
                area_b = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
                union = np.maximum(1e-12, area_rep + area_b - inter)
                ious = inter / union
                cand_idx = int(np.argmax(ious))
                best_iou = float(ious[cand_idx])
                if best_iou >= iou_thr:
                    best_idx = cand_idx

            if best_idx < 0:
                clusters.append([box * w_sc, w_sc, raw_sc, {m_idx: w_sc}])
                rep_boxes.append(box.copy())
            else:
                cl = clusters[best_idx]
                cl[0] = cl[0] + box * w_sc
                cl[1] += w_sc
                cl[2] = max(float(cl[2]), raw_sc)
                model_scores: dict[int, float] = cl[3]
                model_scores[m_idx] = max(model_scores.get(m_idx, 0.0), w_sc)
                rep_boxes[best_idx] = cl[0] / max(1e-12, float(cl[1]))

        for cl, avg_box in zip(clusters, rep_boxes, strict=True):
            if conf_type == "max":
                conf = min(1.0, float(cl[2]))
            else:
                model_scores_map: dict[int, float] = cl[3]
                conf = min(1.0, float(sum(model_scores_map.values())) / weight_sum)
            out_boxes.append(avg_box)
            out_scores.append(conf)
            out_labels.append(cid)

    if not out_boxes:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    order = np.argsort(-np.asarray(out_scores, dtype=np.float64), kind="mergesort")
    boxes_arr = np.asarray(out_boxes, dtype=np.float32)[order]
    scores_arr = np.asarray(out_scores, dtype=np.float32)[order]
    labels_arr = np.asarray(out_labels, dtype=np.int64)[order]
    if post_nms_iou_thr is not None:
        boxes_arr, scores_arr, labels_arr = agnostic_nms_boxes(
            boxes_arr, scores_arr, labels_arr, iou_thr=post_nms_iou_thr
        )
    return boxes_arr, scores_arr, labels_arr


def _symlink_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, timeout=5)
        return out.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _write_yolo_labels(path: Path, rows: Sequence[tuple[int, float, float, float, float]]) -> None:
    lines = [f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cid, cx, cy, bw, bh in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _extract_canonical_norm_preds(
    res: object,
    *,
    img_w: int,
    img_h: int,
    min_box_px: float = 8.0,
    flipped_x: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b = getattr(res, "boxes", None)
    if b is None or len(b) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )
    xyxy = b.xyxy.detach().cpu().numpy()
    conf = b.conf.detach().cpu().numpy()
    cls_ids = b.cls.detach().cpu().numpy().astype(int)

    boxes_out: list[list[float]] = []
    scores_out: list[float] = []
    labels_out: list[int] = []
    inv_w, inv_h = 1.0 / float(max(1, img_w)), 1.0 / float(max(1, img_h))

    for box, sc, raw_c in zip(xyxy, conf, cls_ids, strict=True):
        cid = COCO_TO_CANONICAL.get(int(raw_c))
        if cid is None:
            continue
        x1 = max(0.0, min(float(img_w), float(box[0])))
        y1 = max(0.0, min(float(img_h), float(box[1])))
        x2 = max(0.0, min(float(img_w), float(box[2])))
        y2 = max(0.0, min(float(img_h), float(box[3])))
        if (x2 - x1) < min_box_px or (y2 - y1) < min_box_px:
            continue
        nx1, ny1, nx2, ny2 = x1 * inv_w, y1 * inv_h, x2 * inv_w, y2 * inv_h
        if flipped_x:
            nx1, nx2 = max(0.0, 1.0 - nx2), min(1.0, 1.0 - nx1)
        if nx2 <= nx1 or ny2 <= ny1:
            continue
        boxes_out.append([nx1, ny1, nx2, ny2])
        scores_out.append(float(sc))
        labels_out.append(int(cid))

    if not boxes_out:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )
    return (
        np.asarray(boxes_out, dtype=np.float32),
        np.asarray(scores_out, dtype=np.float32),
        np.asarray(labels_out, dtype=np.int64),
    )


def _predict_dual_teacher_wbf_batch(
    frames_bgr: Sequence[np.ndarray],
    *,
    teacher_x: Any,
    teacher_l: Any,
    device: str = "0",
    imgsz: int = 1280,
    fused_conf_thr: float = 0.22,
) -> list[list[tuple[int, float, float, float, float]]]:
    """Run 3-pass ensemble (YOLO11x + YOLO11x-hflip + YOLO11l) + WBF on a frame batch."""
    if not frames_bgr:
        return []
    flipped = [np.ascontiguousarray(fr[:, ::-1, :]) for fr in frames_bgr]
    preds_x = teacher_x.predict(
        source=list(frames_bgr),
        imgsz=imgsz,
        conf=0.20,
        iou=0.60,
        agnostic_nms=False,
        max_det=500,
        half=True,
        device=device,
        verbose=False,
    )
    preds_x_flip = teacher_x.predict(
        source=flipped,
        imgsz=imgsz,
        conf=0.20,
        iou=0.60,
        agnostic_nms=False,
        max_det=500,
        half=True,
        device=device,
        verbose=False,
    )
    preds_l = teacher_l.predict(
        source=list(frames_bgr),
        imgsz=imgsz,
        conf=0.20,
        iou=0.60,
        agnostic_nms=False,
        max_det=500,
        half=True,
        device=device,
        verbose=False,
    )

    batch_rows: list[list[tuple[int, float, float, float, float]]] = []
    for fr, rx, rxf, rl in zip(frames_bgr, preds_x, preds_x_flip, preds_l, strict=True):
        fh, fw = fr.shape[:2]
        bx, sx, lx = _extract_canonical_norm_preds(rx, img_w=fw, img_h=fh)
        bxf, sxf, lxf = _extract_canonical_norm_preds(rxf, img_w=fw, img_h=fh, flipped_x=True)
        bl, sl, ll = _extract_canonical_norm_preds(rl, img_w=fw, img_h=fh)

        fb, fs, fl = wbf_fuse_boxes(
            [bx, bxf, bl],
            [sx, sxf, sl],
            [lx, lxf, ll],
            weights=[1.3, 1.1, 1.0],
            iou_thr=0.55,
            skip_box_thr=0.20,
        )
        rows: list[tuple[int, float, float, float, float]] = []
        for box, sc, cid in zip(fb, fs, fl, strict=True):
            if float(sc) < fused_conf_thr:
                continue
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            cw, ch = x2 - x1, y2 - y1
            if cw <= 0.0 or ch <= 0.0:
                continue
            rows.append((int(cid), x1 + 0.5 * cw, y1 + 0.5 * ch, cw, ch))
        batch_rows.append(rows)
    return batch_rows


def _hash_image_sha_and_phash(img_path: Path) -> tuple[str, str]:
    if not img_path.is_file():
        raise AppError(ErrorCode.CV_DATA_001, f"Missing image during V3 leakage check: {img_path}")
    sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
    im = cv2.imread(str(img_path))
    if im is None:
        raise AppError(
            ErrorCode.CV_DATA_001, f"Unreadable image during V3 leakage check: {img_path}"
        )
    return sha, _frame_phash(im)


def validate_v3_zero_leakage(
    train_relpaths: Sequence[str],
    *,
    val_image_names: Sequence[str],
    clips: Sequence[ClipManifestItem],
    dataset_dir: Path | None = None,
    val_dir: Path | None = None,
    max_phash_dist: int = 4,
) -> None:
    """Fail-closed check ensuring zero held-out val/test clip, SHA-256, or pHash leakage."""
    val_set = {Path(v).name for v in val_image_names}
    non_train_ids = {c.clip_id for c in clips if c.split != "train"}
    non_train_sessions = {c.session_id for c in clips if c.split != "train"}

    for rel in train_relpaths:
        name = Path(rel).name
        if name in val_set:
            raise AppError(ErrorCode.CV_DATA_001, f"Val image leaked into train: {rel}")
        for blocked in non_train_ids | non_train_sessions:
            if blocked in name:
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"Non-train clip identifier {blocked!r} leaked into train item {rel!r}",
                )

    if dataset_dir is None and val_dir is None:
        return

    base_dir = dataset_dir if dataset_dir is not None else Path(".")
    eff_val_dir = val_dir if val_dir is not None else (base_dir / "images" / "val")
    unique_val_paths = [eff_val_dir / Path(v).name for v in dict.fromkeys(val_image_names)]
    unique_train_rels = list(dict.fromkeys(train_relpaths))
    if not unique_val_paths or not unique_train_rels:
        return

    val_shas: set[str] = set()
    val_phashes: list[str] = []
    for vp in unique_val_paths:
        v_sha, v_ph = _hash_image_sha_and_phash(vp)
        val_shas.add(v_sha)
        val_phashes.append(v_ph)
    val_ph_arr = hex_hashes_to_uint8(val_phashes, num_bytes=8)

    train_phashes: list[str] = []
    for rel in unique_train_rels:
        tp = base_dir / rel
        t_sha, t_ph = _hash_image_sha_and_phash(tp)
        if t_sha in val_shas:
            raise AppError(
                ErrorCode.CV_DATA_001,
                f"SHA-256 leakage between V3 train and val: {rel}",
            )
        train_phashes.append(t_ph)

    train_ph_arr = hex_hashes_to_uint8(train_phashes, num_bytes=8)
    hit = cross_hamming_match(train_ph_arr, val_ph_arr, max_dist=max_phash_dist)
    if hit is not None:
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"pHash leakage (dist<={max_phash_dist}) between V3 train and val: "
            f"{unique_train_rels[hit]}",
        )


def _count_label_file(lbl_path: Path) -> Counter[int]:
    counts: Counter[int] = Counter()
    if not lbl_path.is_file():
        return counts
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) >= 5:
            counts[int(parts[0])] += 1
    return counts


def prepare_v3_dataset(
    *,
    v2_dir: Path = Path("data/prepared/vn_vehicle_v2"),
    out_dir: Path = Path("data/prepared/vn_vehicle_v3"),
    heldout_val_dir: Path = Path("data/prepared/vn_vehicle_ft"),
    clips_dir: Path = Path("data/prepared/vn_clips"),
    yolo11x_weights: str = "models/yolo11x.pt",
    yolo11l_weights: str = "models/yolo11l.pt",
    device: str = "0",
    max_new_vn_frames: int = 600,
    mine_step: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """Build Dual-Teacher WBF + Rare-Class/Hard-Case V3 dataset with 2-stage curriculum lists."""
    manifest_path = clips_dir / "manifest.json"
    if not manifest_path.is_file():
        raise AppError(ErrorCode.CV_DATA_001, f"Missing clips manifest: {manifest_path}")
    clips = [
        ClipManifestItem.model_validate(item)
        for item in json.loads(manifest_path.read_text(encoding="utf-8"))
    ]
    train_clips = [c for c in clips if c.split == "train"]
    if not train_clips:
        raise AppError(ErrorCode.CV_DATA_001, "No split==train clips in manifest.json")

    images_train = out_dir / "images" / "train"
    labels_train = out_dir / "labels" / "train"
    images_val = out_dir / "images" / "val"
    labels_val = out_dir / "labels" / "val"
    for d in (images_train, labels_train, images_val, labels_val):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Exact 191 held-out VN val frames/labels (zero-leakage continuity with E1 & V2)
    val_src_imgs = sorted((heldout_val_dir / "images" / "val").glob("*"))
    if not val_src_imgs:
        raise AppError(ErrorCode.CV_DATA_001, f"Empty val images in {heldout_val_dir}")
    for src_im in val_src_imgs:
        _symlink_or_copy(src_im, images_val / src_im.name)
        src_lbl = heldout_val_dir / "labels" / "val" / f"{src_im.stem}.txt"
        if src_lbl.is_file():
            _symlink_or_copy(src_lbl, labels_val / src_lbl.name)

    # 2. Reuse VisDrone (vd_*) & COCO rare-class (coco_*) assets from vn_vehicle_v2
    v2_imgs_train = v2_dir / "images" / "train"
    v2_lbls_train = v2_dir / "labels" / "train"
    vd_paths: list[str] = []
    coco_paths: list[str] = []
    vd_counts: Counter[int] = Counter()
    coco_counts: Counter[int] = Counter()

    for img_p in sorted(v2_imgs_train.glob("*")):
        lbl_p = v2_lbls_train / f"{img_p.stem}.txt"
        if img_p.name.startswith("vd_"):
            _symlink_or_copy(img_p, images_train / img_p.name)
            if lbl_p.is_file():
                _symlink_or_copy(lbl_p, labels_train / lbl_p.name)
                vd_counts.update(_count_label_file(lbl_p))
            vd_paths.append(f"./images/train/{img_p.name}")
        elif img_p.name.startswith("coco_"):
            _symlink_or_copy(img_p, images_train / img_p.name)
            if lbl_p.is_file():
                _symlink_or_copy(lbl_p, labels_train / lbl_p.name)
                coco_counts.update(_count_label_file(lbl_p))
            coco_paths.append(f"./images/train/{img_p.name}")

    # Load Dual Teachers once on GPU
    teacher_x = load_teacher_yolo(yolo11x_weights)
    teacher_l = load_teacher_yolo(yolo11l_weights)

    # 3. Re-label all existing 1,331 vn_*.jpg frames using 3-pass Dual-Teacher WBF
    existing_vn_imgs = sorted(p for p in v2_imgs_train.glob("vn_*.jpg"))
    vn_relabeled_paths: list[str] = []
    vn_rare_paths: list[str] = []
    vn_counts: Counter[int] = Counter()
    existing_phashes: list[str] = []
    seen_clip_frames: set[tuple[str, int]] = set()

    batch_sz = 8
    for s in range(0, len(existing_vn_imgs), batch_sz):
        chunk_paths = existing_vn_imgs[s : s + batch_sz]
        loaded_imgs: list[tuple[Path, np.ndarray]] = []
        for p in chunk_paths:
            im = cv2.imread(str(p))
            if im is None:
                continue
            loaded_imgs.append((p, im))
            existing_phashes.append(_frame_phash(im))
            # Parse vn_<clip_id>_<f_idx>.jpg
            stem_parts = p.stem.rsplit("_", 1)
            if len(stem_parts) == 2 and stem_parts[0].startswith("vn_") and stem_parts[1].isdigit():
                seen_clip_frames.add((stem_parts[0][3:], int(stem_parts[1])))

        preds_batch = _predict_dual_teacher_wbf_batch(
            [im for _, im in loaded_imgs],
            teacher_x=teacher_x,
            teacher_l=teacher_l,
            device=device,
        )
        for (src_p, _), rows in zip(loaded_imgs, preds_batch, strict=True):
            if not rows:
                continue
            _symlink_or_copy(src_p, images_train / src_p.name)
            _write_yolo_labels(labels_train / f"{src_p.stem}.txt", rows)
            rel = f"./images/train/{src_p.name}"
            vn_relabeled_paths.append(rel)
            has_rare = False
            for r in rows:
                vn_counts[r[0]] += 1
                if r[0] in _RARE_CLASS_IDS:
                    has_rare = True
            if has_rare:
                vn_rare_paths.append(rel)

    print(
        f"[V3 Dataset] WBF re-labeled {len(vn_relabeled_paths)}/{len(existing_vn_imgs)} VN frames "
        f"(rare_frames={len(vn_rare_paths)})",
        flush=True,
    )

    # 4. Mine up to max_new_vn_frames additional frames strictly from split==train clips
    ref_phash_arr = hex_hashes_to_uint8(existing_phashes, num_bytes=8) if existing_phashes else None
    cand_pool: list[
        tuple[
            ClipManifestItem, int, np.ndarray, list[tuple[int, float, float, float, float]], float
        ]
    ] = []

    for clip in train_clips:
        if clip.split != "train":
            raise AppError(ErrorCode.CV_DATA_001, f"Non-train clip guard: {clip.clip_id}")
        vid_path = clips_dir / f"{clip.clip_id}.mp4"
        cap = cv2.VideoCapture(str(vid_path))
        if not cap.isOpened():
            raise AppError(ErrorCode.CV_INGEST_001, f"Cannot open train clip: {vid_path}")

        buf_frames: list[tuple[int, np.ndarray]] = []
        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if f_idx % max(1, mine_step) == 0 and (clip.clip_id, f_idx) not in seen_clip_frames:
                ph = _frame_phash(frame)
                is_dup = False
                if ref_phash_arr is not None:
                    q_arr = hex_hashes_to_uint8([ph], num_bytes=8)
                    if cross_hamming_match(q_arr, ref_phash_arr, max_dist=1) is not None:
                        is_dup = True
                if not is_dup:
                    buf_frames.append((f_idx, frame))
                    new_row = hex_hashes_to_uint8([ph], num_bytes=8)
                    ref_phash_arr = (
                        new_row if ref_phash_arr is None else np.vstack([ref_phash_arr, new_row])
                    )
                if len(buf_frames) >= batch_sz:
                    b_preds = _predict_dual_teacher_wbf_batch(
                        [fr for _, fr in buf_frames],
                        teacher_x=teacher_x,
                        teacher_l=teacher_l,
                        device=device,
                    )
                    for (bf_idx, bf_im), rows in zip(buf_frames, b_preds, strict=True):
                        if not rows:
                            continue
                        rare_cnt = sum(1 for r in rows if r[0] in _RARE_CLASS_IDS)
                        if rare_cnt > 0 or len(rows) >= 45:
                            priority = float(rare_cnt * 10 + len(rows))
                            save_im = (
                                cv2.resize(bf_im, (1920, 1080), interpolation=cv2.INTER_AREA)
                                if (bf_im.shape[1], bf_im.shape[0]) != (1920, 1080)
                                else bf_im
                            )
                            cand_pool.append((clip, bf_idx, save_im, rows, priority))
                    buf_frames.clear()
            f_idx += 1

        if buf_frames:
            b_preds = _predict_dual_teacher_wbf_batch(
                [fr for _, fr in buf_frames],
                teacher_x=teacher_x,
                teacher_l=teacher_l,
                device=device,
            )
            for (bf_idx, bf_im), rows in zip(buf_frames, b_preds, strict=True):
                if not rows:
                    continue
                rare_cnt = sum(1 for r in rows if r[0] in _RARE_CLASS_IDS)
                if rare_cnt > 0 or len(rows) >= 45:
                    priority = float(rare_cnt * 10 + len(rows))
                    save_im = (
                        cv2.resize(bf_im, (1920, 1080), interpolation=cv2.INTER_AREA)
                        if (bf_im.shape[1], bf_im.shape[0]) != (1920, 1080)
                        else bf_im
                    )
                    cand_pool.append((clip, bf_idx, save_im, rows, priority))
        cap.release()

    # Keep highest-value rare/dense frames up to max_new_vn_frames
    cand_pool.sort(key=lambda item: (-item[4], item[0].clip_id, item[1]))
    chosen_new = cand_pool[: max(0, int(max_new_vn_frames))]
    vn_mined_paths: list[str] = []
    for clip, bf_idx, save_im, rows, _ in chosen_new:
        stem = f"vn_wbf_{clip.clip_id}_{bf_idx:05d}"
        out_im = images_train / f"{stem}.jpg"
        cv2.imwrite(str(out_im), save_im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        _write_yolo_labels(labels_train / f"{stem}.txt", rows)
        rel = f"./images/train/{stem}.jpg"
        vn_mined_paths.append(rel)
        has_rare = False
        for r in rows:
            vn_counts[r[0]] += 1
            if r[0] in _RARE_CLASS_IDS:
                has_rare = True
        if has_rare:
            vn_rare_paths.append(rel)

    print(
        f"[V3 Dataset] Mined {len(vn_mined_paths)} additional high-value VN frames "
        f"(total VN rare_frames={len(vn_rare_paths)})",
        flush=True,
    )

    # 5. Assemble 2-Stage curriculum lists & fail-closed zero-leakage validation
    vn_all_paths = vn_relabeled_paths + vn_mined_paths
    rng = random.Random(seed)
    vd_sorted = sorted(vd_paths)
    vd_anchor_n = max(1, int(round(0.20 * len(vd_sorted)))) if vd_sorted else 0
    vd_anchor = rng.sample(vd_sorted, min(vd_anchor_n, len(vd_sorted))) if vd_anchor_n > 0 else []

    train_stage1 = (
        list(vd_paths) + list(coco_paths) * 2 + list(vn_all_paths) * 2 + list(vn_rare_paths) * 2
    )
    train_stage2 = (
        list(vn_all_paths) * 3 + list(vn_rare_paths) * 3 + list(coco_paths) * 2 + list(vd_anchor)
    )

    val_names = [p.name for p in val_src_imgs]
    validate_v3_zero_leakage(
        train_stage1, val_image_names=val_names, clips=clips, dataset_dir=out_dir
    )
    validate_v3_zero_leakage(
        train_stage2, val_image_names=val_names, clips=clips, dataset_dir=out_dir
    )

    (out_dir / "train_stage1.txt").write_text("\n".join(train_stage1) + "\n", encoding="utf-8")
    (out_dir / "train_stage2.txt").write_text("\n".join(train_stage2) + "\n", encoding="utf-8")

    for stage_idx, txt_name in ((1, "train_stage1.txt"), (2, "train_stage2.txt")):
        yaml_payload = {
            "path": str(out_dir.resolve()),
            "train": txt_name,
            "val": "images/val",
            "names": dict(CANONICAL_CLASSES),
        }
        (out_dir / f"dataset_stage{stage_idx}.yaml").write_text(
            yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8"
        )

    total_counts = vd_counts + coco_counts + vn_counts
    audit: dict[str, Any] = {
        "schema_version": "1.0",
        "dataset_name": "vn_vehicle_v3",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "teachers": {
            "yolo11x": {"weights": yolo11x_weights, "weight": 1.3},
            "yolo11x_hflip_tta": {"weights": yolo11x_weights, "weight": 1.1},
            "yolo11l": {"weights": yolo11l_weights, "weight": 1.0},
            "wbf_iou_thr": 0.55,
            "wbf_skip_box_thr": 0.20,
            "post_wbf_agnostic_nms_iou_thr": 0.80,
            "fused_conf_thr": 0.22,
        },
        "unique_images": {
            "visdrone_train": len(vd_paths),
            "coco_rare_train": len(coco_paths),
            "vn_wbf_relabeled": len(vn_relabeled_paths),
            "vn_wbf_mined_new": len(vn_mined_paths),
            "vn_wbf_total": len(vn_all_paths),
            "vn_rare_frames": len(vn_rare_paths),
            "vn_heldout_val": len(val_src_imgs),
        },
        "curriculum_epoch_samples": {
            "stage1": len(train_stage1),
            "stage2": len(train_stage2),
            "stage2_visdrone_anchor": len(vd_anchor),
        },
        "zero_leakage_verified": True,
        "box_counts_total": {CANONICAL_CLASSES[k]: int(v) for k, v in sorted(total_counts.items())},
        "box_counts_by_source": {
            "visdrone": {CANONICAL_CLASSES[k]: int(v) for k, v in sorted(vd_counts.items())},
            "coco_rare": {CANONICAL_CLASSES[k]: int(v) for k, v in sorted(coco_counts.items())},
            "vn_wbf_all": {CANONICAL_CLASSES[k]: int(v) for k, v in sorted(vn_counts.items())},
        },
    }
    (out_dir / "audit_report.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Dual-Teacher WBF + Rare-Class V3 training dataset."
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-new-vn-frames", type=int, default=600)
    parser.add_argument("--mine-step", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    rep = prepare_v3_dataset(
        device=args.device,
        max_new_vn_frames=args.max_new_vn_frames,
        mine_step=args.mine_step,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
