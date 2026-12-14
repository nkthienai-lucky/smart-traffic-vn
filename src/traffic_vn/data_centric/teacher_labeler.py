"""Offline high-accuracy Teacher pseudo-labeling and 100-frame Spot-Check contact sheet."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES, COCO_TO_CANONICAL
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import DatasetAuditReport, MinedFrameItem, TeacherLabelConfig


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


def _build_spot_check_sheet(
    samples: list[tuple[Path, list[tuple[int, float, float, float, float]]]],
    out_path: Path,
    *,
    seed: int = 42,
    max_items: int = 100,
) -> None:
    if not samples:
        return
    rng = random.Random(seed)
    chosen = rng.sample(samples, min(max_items, len(samples)))
    tile_w, tile_h = 320, 180
    cols = 10
    rows = max(1, (len(chosen) + cols - 1) // cols)
    canvas = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)

    for idx, (img_path, boxes) in enumerate(chosen):
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        tile = cv2.resize(im, (tile_w, tile_h))
        for cid, cx, cy, bw, bh in boxes:
            x1 = max(0, int((cx - 0.5 * bw) * tile_w))
            y1 = max(0, int((cy - 0.5 * bh) * tile_h))
            x2 = min(tile_w - 1, int((cx + 0.5 * bw) * tile_w))
            y2 = min(tile_h - 1, int((cy + 0.5 * bh) * tile_h))
            cv2.rectangle(tile, (x1, y1), (x2, y2), (0, 220, 80), 1)
            cv2.putText(
                tile,
                CANONICAL_CLASSES.get(cid, str(cid))[:4],
                (x1, max(10, y1 + 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (0, 255, 255),
                1,
            )
        r, c = divmod(idx, cols)
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def load_teacher_yolo(weights_path: str) -> object:
    """Load an offline Ultralytics Teacher model (isolated from Edge runtime)."""
    from ultralytics.models import YOLO

    return YOLO(weights_path)


def _nms_classwise(
    boxes: np.ndarray,
    scores: np.ndarray,
    cids: np.ndarray,
    iou_thres: float = 0.55,
) -> list[int]:
    if len(boxes) == 0:
        return []
    nms_boxes = np.column_stack(
        [
            boxes[:, 0],
            boxes[:, 1],
            boxes[:, 2] - boxes[:, 0],
            boxes[:, 3] - boxes[:, 1],
        ]
    ).tolist()
    kept = cv2.dnn.NMSBoxesBatched(
        nms_boxes,
        scores.astype(float).tolist(),
        cids.astype(int).tolist(),
        score_threshold=0.01,
        nms_threshold=iou_thres,
    )
    if len(kept) == 0:
        return []
    return [int(i) for i in np.asarray(kept, dtype=np.int64).reshape(-1).tolist()]


def teacher_predict_multiscale(
    teacher: object,
    frame_bgr: np.ndarray,
    *,
    device: str = "0",
) -> list[tuple[int, float, float, float, float]]:
    """Run Teacher YOLO global (1536) + 2x1 top-half tiles (960) and merge via class-wise NMS."""
    ih, iw = frame_bgr.shape[:2]
    all_boxes: list[list[float]] = []
    all_scores: list[float] = []
    all_cids: list[int] = []

    def _collect(res: object, ox: float, oy: float) -> None:
        b = getattr(res, "boxes", None)
        if b is None or len(b) == 0:
            return
        xyxy = b.xyxy.detach().cpu().numpy()
        conf = b.conf.detach().cpu().numpy()
        cls_ids = b.cls.detach().cpu().numpy().astype(int)
        for box, c, raw_c in zip(xyxy, conf, cls_ids, strict=True):
            cid = COCO_TO_CANONICAL.get(int(raw_c))
            if cid is None:
                continue
            x1 = max(0.0, min(float(iw), float(box[0]) + ox))
            y1 = max(0.0, min(float(ih), float(box[1]) + oy))
            x2 = max(0.0, min(float(iw), float(box[2]) + ox))
            y2 = max(0.0, min(float(ih), float(box[3]) + oy))
            if (x2 - x1) < 10.0 or (y2 - y1) < 10.0:
                continue
            all_boxes.append([x1, y1, x2, y2])
            all_scores.append(float(c))
            all_cids.append(int(cid))

    res_g = teacher.predict(  # type: ignore[attr-defined]
        source=frame_bgr,
        imgsz=1536,
        conf=0.25,
        iou=0.55,
        agnostic_nms=False,
        max_det=500,
        device=device,
        verbose=False,
    )[0]
    _collect(res_g, 0.0, 0.0)

    tile_h = min(ih, int(round(0.62 * ih)))
    tile_w = min(iw, int(round(0.56 * iw)))
    tile_starts_x = (0, max(0, iw - tile_w))
    tiles = [frame_bgr[0:tile_h, sx : sx + tile_w] for sx in tile_starts_x]
    res_tiles = teacher.predict(  # type: ignore[attr-defined]
        source=tiles,
        imgsz=960,
        conf=0.28,
        iou=0.55,
        agnostic_nms=False,
        max_det=300,
        device=device,
        verbose=False,
    )
    for res_t, sx in zip(res_tiles, tile_starts_x, strict=True):
        _collect(res_t, float(sx), 0.0)

    if not all_boxes:
        return []
    boxes_np = np.asarray(all_boxes, dtype=np.float32)
    scores_np = np.asarray(all_scores, dtype=np.float32)
    cids_np = np.asarray(all_cids, dtype=np.int64)
    keep = _nms_classwise(boxes_np, scores_np, cids_np, iou_thres=0.55)

    out: list[tuple[int, float, float, float, float]] = []
    for idx in keep:
        x1, y1, x2, y2 = boxes_np[idx].tolist()
        cw, ch = x2 - x1, y2 - y1
        cx = (x1 + 0.5 * cw) / float(iw)
        cy = (y1 + 0.5 * ch) / float(ih)
        nw = cw / float(iw)
        nh = ch / float(ih)
        out.append((int(cids_np[idx]), cx, cy, nw, nh))
    return out


def label_mined_images(
    dataset_dir: Path,
    cfg: TeacherLabelConfig | None = None,
) -> DatasetAuditReport:
    """Run offline Teacher YOLO model on mined train/val images and emit YOLO dataset."""
    from ultralytics.models import YOLO

    config = cfg or TeacherLabelConfig()
    manifest_path = dataset_dir / "mining_manifest.json"
    if not manifest_path.is_file():
        raise AppError(ErrorCode.CV_DATA_001, f"Missing mining_manifest.json in {dataset_dir}")

    items = [
        MinedFrameItem.model_validate(raw)
        for raw in json.loads(manifest_path.read_text(encoding="utf-8"))
    ]
    for item in items:
        if item.split not in {"train", "val"}:
            raise AppError(ErrorCode.CV_DATA_001, f"Invalid split in mining_manifest: {item.split}")

    weights_path = Path(config.weights)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    teacher = YOLO(str(weights_path))

    class_counts: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    empty_items: list[tuple[MinedFrameItem, Path]] = []
    labeled_items: list[
        tuple[MinedFrameItem, Path, list[tuple[int, float, float, float, float]]]
    ] = []

    batch_size = 8
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        img_paths = [dataset_dir / it.image_relpath for it in chunk]
        preds = teacher.predict(
            source=[str(p) for p in img_paths],
            imgsz=config.imgsz,
            conf=config.conf_thres,
            iou=config.iou_thres,
            half=config.half,
            device=config.device,
            verbose=False,
        )
        for item, _img_path, res in zip(chunk, img_paths, preds, strict=True):
            orig_shape = getattr(res, "orig_shape", None)
            if orig_shape is None:
                continue
            im_h, im_w = int(orig_shape[0]), int(orig_shape[1])
            boxes = getattr(res, "boxes", None)
            frame_labels: list[tuple[int, float, float, float, float]] = []
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.detach().cpu().numpy()
                cls_arr = boxes.cls.detach().cpu().numpy().astype(int)
                for box, raw_cls in zip(xyxy_arr, cls_arr, strict=True):
                    cid = COCO_TO_CANONICAL.get(int(raw_cls))
                    if cid is None:
                        continue
                    x1 = max(0.0, min(float(im_w), float(box[0])))
                    y1 = max(0.0, min(float(im_h), float(box[1])))
                    x2 = max(0.0, min(float(im_w), float(box[2])))
                    y2 = max(0.0, min(float(im_h), float(box[3])))
                    bw_px = x2 - x1
                    bh_px = y2 - y1
                    if bw_px < config.min_box_px or bh_px < config.min_box_px:
                        rejected["tiny_box_lt_8px"] += 1
                        continue
                    cx = ((x1 + x2) * 0.5) / float(im_w)
                    cy = ((y1 + y2) * 0.5) / float(im_h)
                    nw = bw_px / float(im_w)
                    nh = bh_px / float(im_h)
                    frame_labels.append((cid, cx, cy, nw, nh))
                    class_counts[CANONICAL_CLASSES[cid]] += 1

            lbl_rel = Path("labels") / item.split / (Path(item.image_relpath).stem + ".txt")
            lbl_path = dataset_dir / lbl_rel
            lbl_path.parent.mkdir(parents=True, exist_ok=True)
            if frame_labels:
                labeled_items.append((item, lbl_path, frame_labels))
            else:
                empty_items.append((item, lbl_path))

    kept_empty: list[tuple[MinedFrameItem, Path]] = []
    dropped_empty: list[tuple[MinedFrameItem, Path]] = []
    for split_name in ("train", "val"):
        split_labeled_cnt = sum(1 for item, _, _ in labeled_items if item.split == split_name)
        split_empty = [
            (item, lbl_path) for item, lbl_path in empty_items if item.split == split_name
        ]
        max_split_empty = int(split_labeled_cnt * config.max_empty_fraction)
        kept_empty.extend(split_empty[:max_split_empty])
        dropped_empty.extend(split_empty[max_split_empty:])
    rejected["excess_empty_frames"] += len(dropped_empty)

    kept_manifest: list[MinedFrameItem] = []
    spot_samples: list[tuple[Path, list[tuple[int, float, float, float, float]]]] = []

    for item, lbl_path, frame_labels in labeled_items:
        lines = [
            f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}" for cid, cx, cy, nw, nh in frame_labels
        ]
        lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        kept_manifest.append(item)
        split_counts[item.split] += 1
        spot_samples.append((dataset_dir / item.image_relpath, frame_labels))

    for item, lbl_path in kept_empty:
        lbl_path.write_text("", encoding="utf-8")
        kept_manifest.append(item)
        split_counts[item.split] += 1

    for item, lbl_path in dropped_empty:
        img_p = dataset_dir / item.image_relpath
        img_p.unlink(missing_ok=True)
        lbl_path.unlink(missing_ok=True)

    manifest_path.write_text(
        json.dumps([m.model_dump(mode="json") for m in kept_manifest], indent=2),
        encoding="utf-8",
    )

    dataset_yaml: dict[str, Any] = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": dict(CANONICAL_CLASSES),
    }
    (dataset_dir / "dataset.yaml").write_text(
        yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8"
    )

    _build_spot_check_sheet(spot_samples, dataset_dir / "spot_check_100.jpg")

    report = DatasetAuditReport(
        dataset_name="vn_vehicle_ft",
        git_sha=_git_sha(),
        created_at_iso=datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        split_counts=dict(split_counts),
        rejected_counts=dict(rejected),
        details={
            "teacher_weights": config.weights,
            "teacher_imgsz": config.imgsz,
            "class_counts": dict(class_counts),
            "spot_check_sheet": "spot_check_100.jpg",
        },
    )
    (dataset_dir / "audit_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    return report


def export_vn_deep_train(
    *,
    clips_dir: Path = Path("data/prepared/vn_clips"),
    out_dir: Path = Path("data/prepared/vn_vehicle_v2"),
    teacher_weights: str = "models/yolo11x.pt",
    frames_per_clip: int = 450,
    device: str = "0",
) -> dict[str, object]:
    """Sample diverse frames strictly from split==train VN clips and label with YOLO11x."""
    from traffic_vn.data_centric.hard_case_miner import _frame_phash
    from traffic_vn.data_centric.hash_utils import cross_hamming_match, hex_hashes_to_uint8
    from traffic_vn.schemas import ClipManifestItem

    manifest_path = clips_dir / "manifest.json"
    raw_clips = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = [ClipManifestItem.model_validate(item) for item in raw_clips]
    train_clips = [c for c in clips if c.split == "train"]
    if not train_clips:
        raise AppError(ErrorCode.CV_DATA_001, "No train clips in vn_clips/manifest.json")

    images_train_dir = out_dir / "images" / "train"
    labels_train_dir = out_dir / "labels" / "train"
    images_train_dir.mkdir(parents=True, exist_ok=True)
    labels_train_dir.mkdir(parents=True, exist_ok=True)

    teacher = load_teacher_yolo(teacher_weights)
    kept_phashes: list[str] = []
    rel_paths: list[str] = []
    cls_counts: Counter[int] = Counter()

    for clip in train_clips:
        if clip.split != "train":
            raise AppError(ErrorCode.CV_DATA_001, f"Non-train clip guard: {clip.clip_id}")
        vid_path = clips_dir / f"{clip.clip_id}.mp4"
        cap = cv2.VideoCapture(str(vid_path))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 2700
        step = max(2, total_f // max(1, frames_per_clip))
        taken = 0
        f_idx = 0
        while taken < frames_per_clip:
            ok, frame = cap.read()
            if not ok:
                break
            if f_idx % step == 0:
                ph = _frame_phash(frame)
                is_dup = False
                if kept_phashes:
                    arr_ref = hex_hashes_to_uint8(kept_phashes, num_bytes=8)
                    arr_q = hex_hashes_to_uint8([ph], num_bytes=8)
                    if cross_hamming_match(arr_q, arr_ref, max_dist=2) is not None:
                        is_dup = True
                if not is_dup:
                    rows = teacher_predict_multiscale(teacher, frame, device=device)
                    if rows:
                        kept_phashes.append(ph)
                        stem = f"vn_{clip.clip_id}_{f_idx:05d}"
                        out_img = images_train_dir / f"{stem}.jpg"
                        save_im = (
                            cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)
                            if (frame.shape[1], frame.shape[0]) != (1920, 1080)
                            else frame
                        )
                        cv2.imwrite(str(out_img), save_im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                        lines = [
                            f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                            for cid, cx, cy, bw, bh in rows
                        ]
                        (labels_train_dir / f"{stem}.txt").write_text(
                            "\n".join(lines) + "\n", encoding="utf-8"
                        )
                        rel_paths.append(f"./images/train/{stem}.jpg")
                        for r in rows:
                            cls_counts[r[0]] += 1
                        taken += 1
            f_idx += 1
        cap.release()

    meta: dict[str, object] = {
        "rel_paths": rel_paths,
        "class_counts": {CANONICAL_CLASSES[k]: int(v) for k, v in sorted(cls_counts.items())},
    }
    (out_dir / "vn_deep_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run offline Teacher pseudo-labeling.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/prepared/vn_vehicle_ft"))
    parser.add_argument("--weights", type=str, default="models/yolo11l.pt")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--vn-deep-out", type=Path, default=None)
    parser.add_argument("--clips-dir", type=Path, default=Path("data/prepared/vn_clips"))
    parser.add_argument("--vn-frames-per-clip", type=int, default=450)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args(argv)

    if args.vn_deep_out is not None:
        summary = export_vn_deep_train(
            clips_dir=args.clips_dir,
            out_dir=args.vn_deep_out,
            teacher_weights=args.weights,
            frames_per_clip=args.vn_frames_per_clip,
            device=args.device,
        )
        print(json.dumps(summary, indent=2))
        return 0

    cfg = TeacherLabelConfig(weights=args.weights, imgsz=args.imgsz)
    report = label_mined_images(args.dataset_dir, cfg)
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
