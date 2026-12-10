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


def label_mined_images(
    dataset_dir: Path,
    cfg: TeacherLabelConfig | None = None,
) -> DatasetAuditReport:
    """Run offline Teacher YOLO model on mined train/val images and emit YOLO dataset."""
    from ultralytics import YOLO  # type: ignore[attr-defined]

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

    max_empty = int(len(labeled_items) * config.max_empty_fraction)
    kept_empty = empty_items[:max_empty]
    dropped_empty = empty_items[max_empty:]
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run offline Teacher pseudo-labeling.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/prepared/vn_vehicle_ft"))
    parser.add_argument("--weights", type=str, default="models/yolo11l.pt")
    parser.add_argument("--imgsz", type=int, default=1280)
    args = parser.parse_args(argv)

    cfg = TeacherLabelConfig(weights=args.weights, imgsz=args.imgsz)
    report = label_mined_images(args.dataset_dir, cfg)
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
