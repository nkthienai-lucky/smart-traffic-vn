"""Build multi-source balanced V2 training dataset (VisDrone + COCO rare classes + VN YOLO11x)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import yaml

from traffic_vn.data_centric.qa_gate import verify_clips_manifest
from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES, CANONICAL_NAME_TO_ID
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import ClipManifestItem

# VisDrone-DET category -> canonical 6-class ID
_VISDRONE_TO_CANONICAL: dict[int, int] = {
    1: 5,  # pedestrian -> person
    2: 5,  # people -> person
    3: 4,  # bicycle -> bicycle
    4: 1,  # car -> car
    5: 1,  # van -> car
    6: 3,  # truck -> truck
    9: 2,  # bus -> bus
    10: 0,  # motor -> motorbike
}

# COCO annotation category_id (1-indexed) -> canonical 6-class ID
_COCO_ANN_TO_CANONICAL: dict[int, int] = {
    1: 5,  # person -> person
    2: 4,  # bicycle -> bicycle
    3: 1,  # car -> car
    4: 0,  # motorcycle -> motorbike
    6: 2,  # bus -> bus
    8: 3,  # truck -> truck
}

_COCO_RARE_KEEP_CATS: frozenset[int] = frozenset({2, 4, 6, 8})  # bicycle, moto, bus, truck
_VISDRONE_TRICYCLE_CATS: frozenset[int] = frozenset({7, 8})  # tricycle, awning-tricycle
TricyclePolicy = Literal["mask", "map_motorbike", "skip_image", "ignore"]


def _symlink_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        import shutil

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


def _prepare_visdrone_train(
    visdrone_root: Path,
    images_train_dir: Path,
    labels_train_dir: Path,
    *,
    tricycle_policy: TricyclePolicy = "mask",
) -> tuple[list[str], Counter[int]]:
    img_dir = visdrone_root / "images"
    ann_dir = visdrone_root / "annotations"
    if not img_dir.is_dir() or not ann_dir.is_dir():
        raise AppError(ErrorCode.CV_DATA_001, f"Missing VisDrone train dirs in {visdrone_root}")

    cls_counts: Counter[int] = Counter()
    rel_paths: list[str] = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        ann_path = ann_dir / f"{img_path.stem}.txt"
        if not ann_path.is_file():
            continue
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        rows: list[tuple[int, float, float, float, float]] = []
        tricycle_boxes: list[tuple[int, int, int, int]] = []
        has_tricycle = False
        for ln in ann_path.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split(",")
            if len(parts) < 6:
                continue
            bx, by, bw, bh = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
            score = int(parts[4])
            raw_cat = int(parts[5])
            if raw_cat in _VISDRONE_TRICYCLE_CATS:
                if tricycle_policy == "map_motorbike":
                    if score == 0:
                        continue
                    cid: int | None = 0
                else:
                    has_tricycle = True
                    tx1 = max(0, min(iw, int(round(bx))))
                    ty1 = max(0, min(ih, int(round(by))))
                    tx2 = max(0, min(iw, int(round(bx + bw))))
                    ty2 = max(0, min(ih, int(round(by + bh))))
                    if tx2 > tx1 and ty2 > ty1:
                        tricycle_boxes.append((tx1, ty1, tx2, ty2))
                    continue
            else:
                if score == 0:
                    continue
                cid = _VISDRONE_TO_CANONICAL.get(raw_cat)
            if cid is None:
                continue
            x1 = max(0.0, min(float(iw), bx))
            y1 = max(0.0, min(float(ih), by))
            x2 = max(0.0, min(float(iw), bx + bw))
            y2 = max(0.0, min(float(ih), by + bh))
            cw, ch = x2 - x1, y2 - y1
            if cw < 4.0 or ch < 4.0:
                continue
            cx = (x1 + 0.5 * cw) / float(iw)
            cy = (y1 + 0.5 * ch) / float(ih)
            nw = cw / float(iw)
            nh = ch / float(ih)
            rows.append((cid, cx, cy, nw, nh))
            cls_counts[cid] += 1

        if tricycle_policy == "skip_image" and has_tricycle:
            continue
        if not rows:
            continue
        out_name = f"vd_{img_path.name}"
        dst_img = images_train_dir / out_name
        if tricycle_policy == "mask" and tricycle_boxes:
            if dst_img.exists() or dst_img.is_symlink():
                dst_img.unlink()
            masked_im = im.copy()
            for tx1, ty1, tx2, ty2 in tricycle_boxes:
                masked_im[ty1:ty2, tx1:tx2] = 114
            cv2.imwrite(str(dst_img), masked_im)
        else:
            _symlink_or_copy(img_path, dst_img)
        _write_yolo_labels(labels_train_dir / f"vd_{img_path.stem}.txt", rows)
        rel_paths.append(f"./images/train/{out_name}")
    return rel_paths, cls_counts


def _prepare_coco_rare_train(
    coco_root: Path,
    images_train_dir: Path,
    labels_train_dir: Path,
    *,
    coco_split: str = "train2017",
) -> tuple[list[str], Counter[int]]:
    if coco_split not in {"train2017", "val2017"}:
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"Unsupported coco_split={coco_split!r}; expected 'train2017' or 'val2017'.",
        )
    ann_json = coco_root / "annotations" / f"instances_{coco_split}.json"
    img_dir = coco_root / coco_split
    if not ann_json.is_file() or not img_dir.is_dir():
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"Missing COCO {coco_split} files in {coco_root} "
            f"(expected {ann_json} and {img_dir}; "
            "pass coco_split='val2017' explicitly to use val2017)",
        )

    raw = json.loads(ann_json.read_text(encoding="utf-8"))
    img_meta = {int(im["id"]): im for im in raw["images"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    has_rare_img: set[int] = set()
    for ann in raw["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        cat_id = int(ann["category_id"])
        if cat_id not in _COCO_ANN_TO_CANONICAL:
            continue
        iid = int(ann["image_id"])
        anns_by_img.setdefault(iid, []).append(ann)
        if cat_id in _COCO_RARE_KEEP_CATS:
            has_rare_img.add(iid)

    cls_counts: Counter[int] = Counter()
    rel_paths: list[str] = []
    for iid in sorted(has_rare_img):
        meta = img_meta.get(iid)
        if meta is None:
            continue
        fname = str(meta["file_name"])
        src_img = img_dir / fname
        if not src_img.is_file():
            continue
        iw, ih = float(meta["width"]), float(meta["height"])
        rows: list[tuple[int, float, float, float, float]] = []
        for ann in anns_by_img.get(iid, []):
            bx, by, bw, bh = [float(v) for v in ann["bbox"]]
            cid = _COCO_ANN_TO_CANONICAL[int(ann["category_id"])]
            x1 = max(0.0, min(iw, bx))
            y1 = max(0.0, min(ih, by))
            x2 = max(0.0, min(iw, bx + bw))
            y2 = max(0.0, min(ih, by + bh))
            cw, ch = x2 - x1, y2 - y1
            if cw < 6.0 or ch < 6.0:
                continue
            rows.append((cid, (x1 + 0.5 * cw) / iw, (y1 + 0.5 * ch) / ih, cw / iw, ch / ih))
            cls_counts[cid] += 1
        if not rows:
            continue
        out_name = f"coco_{src_img.name}"
        _symlink_or_copy(src_img, images_train_dir / out_name)
        _write_yolo_labels(labels_train_dir / f"coco_{src_img.stem}.txt", rows)
        rel_paths.append(f"./images/train/{out_name}")
    return rel_paths, cls_counts


def _prepare_vn_deep_train(
    out_dir: Path,
    *,
    clips_dir: Path = Path("data/prepared/vn_clips"),
    teacher_weights: str = "models/yolo11x.pt",
    frames_per_clip: int = 450,
    device: str = "0",
    blocked_clip_tokens: set[str] | None = None,
) -> tuple[list[str], Counter[int]]:
    manifest_json = out_dir / "vn_deep_manifest.json"
    if not manifest_json.is_file():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "traffic_vn.data_centric.teacher_labeler",
                "--vn-deep-out",
                str(out_dir),
                "--clips-dir",
                str(clips_dir),
                "--weights",
                teacher_weights,
                "--vn-frames-per-clip",
                str(frames_per_clip),
                "--device",
                device,
            ],
            check=True,
        )
    meta = json.loads(manifest_json.read_text(encoding="utf-8"))
    rel_paths = [str(p) for p in meta["rel_paths"]]
    if blocked_clip_tokens:
        for rel in rel_paths:
            name = Path(rel).name
            for blocked in blocked_clip_tokens:
                if blocked in name:
                    raise AppError(
                        ErrorCode.CV_DATA_001,
                        f"Non-train clip identifier {blocked!r} leaked into "
                        f"vn_deep train item {rel!r}",
                    )
    counts: Counter[int] = Counter()
    for name, val in meta["class_counts"].items():
        cid = CANONICAL_NAME_TO_ID.get(name)
        if cid is not None:
            counts[cid] = int(val)
    return rel_paths, counts


def prepare_v2_dataset(
    *,
    out_dir: Path = Path("data/prepared/vn_vehicle_v2"),
    visdrone_dir: Path = Path("data/raw/visdrone_det/VisDrone2019-DET-train"),
    coco_dir: Path = Path("data/raw/coco_train2017"),
    coco_split: str = "train2017",
    clips_dir: Path = Path("data/prepared/vn_clips"),
    heldout_val_dir: Path = Path("data/prepared/vn_vehicle_ft"),
    teacher_weights: str = "models/yolo11x.pt",
    vn_frames_per_clip: int = 450,
    tricycle_policy: TricyclePolicy = "mask",
    device: str = "0",
) -> dict[str, object]:
    """Assemble VisDrone + COCO rare classes + deep VN teacher-labeled V2 dataset."""
    clips_manifest_path = clips_dir / "manifest.json"
    if not clips_manifest_path.is_file():
        raise AppError(ErrorCode.CV_DATA_001, f"Missing clips manifest: {clips_manifest_path}")
    clips = [
        ClipManifestItem.model_validate(item)
        for item in json.loads(clips_manifest_path.read_text(encoding="utf-8"))
    ]
    verify_clips_manifest(clips)
    if not any(c.split == "train" for c in clips):
        raise AppError(ErrorCode.CV_DATA_001, f"No split=='train' clips in {clips_manifest_path}")
    blocked_tokens = {c.clip_id for c in clips if c.split != "train"} | {
        c.session_id for c in clips if c.split != "train"
    }

    images_train = out_dir / "images" / "train"
    labels_train = out_dir / "labels" / "train"
    images_val = out_dir / "images" / "val"
    labels_val = out_dir / "labels" / "val"
    images_train.mkdir(parents=True, exist_ok=True)
    labels_train.mkdir(parents=True, exist_ok=True)
    images_val.mkdir(parents=True, exist_ok=True)
    labels_val.mkdir(parents=True, exist_ok=True)

    # Mirror exact 191 held-out VN val frames/labels for apples-to-apples E1 vs V2 comparison
    val_src_imgs = sorted((heldout_val_dir / "images" / "val").glob("*"))
    if not val_src_imgs:
        raise AppError(ErrorCode.CV_DATA_001, f"Empty val images in {heldout_val_dir}")
    for src_im in val_src_imgs:
        _symlink_or_copy(src_im, images_val / src_im.name)
        src_lbl = heldout_val_dir / "labels" / "val" / f"{src_im.stem}.txt"
        if src_lbl.is_file():
            _symlink_or_copy(src_lbl, labels_val / src_lbl.name)

    vd_paths, vd_counts = _prepare_visdrone_train(
        visdrone_dir, images_train, labels_train, tricycle_policy=tricycle_policy
    )
    coco_paths, coco_counts = _prepare_coco_rare_train(
        coco_dir, images_train, labels_train, coco_split=coco_split
    )
    vn_paths, vn_counts = _prepare_vn_deep_train(
        out_dir,
        clips_dir=clips_dir,
        teacher_weights=teacher_weights,
        frames_per_clip=vn_frames_per_clip,
        device=device,
        blocked_clip_tokens=blocked_tokens,
    )

    # Repeat VN domain frames 2x and COCO rare frames 2x in train.txt for domain+class balance
    train_list = list(vd_paths) + list(coco_paths) * 2 + list(vn_paths) * 2
    train_txt = out_dir / "train.txt"
    train_txt.write_text("\n".join(train_list) + "\n", encoding="utf-8")

    dataset_yaml = out_dir / "dataset.yaml"
    yaml_payload = {
        "path": str(out_dir.resolve()),
        "train": "train.txt",
        "val": "images/val",
        "names": dict(CANONICAL_CLASSES),
    }
    dataset_yaml.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")

    total_counts = vd_counts + coco_counts + vn_counts
    audit = {
        "schema_version": "1.0",
        "dataset_name": "vn_vehicle_v2",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "teacher_weights": teacher_weights,
        "coco_split": coco_split,
        "tricycle_policy": tricycle_policy,
        "clips_verified": len(clips),
        "unique_images": {
            "visdrone_train": len(vd_paths),
            "coco_rare_train": len(coco_paths),
            "vn_deep_train": len(vn_paths),
            "vn_heldout_val": len(val_src_imgs),
        },
        "epoch_samples_in_train_txt": len(train_list),
        "box_counts_total": {CANONICAL_CLASSES[k]: int(v) for k, v in sorted(total_counts.items())},
        "box_counts_by_source": {
            "visdrone": {CANONICAL_CLASSES[k]: int(v) for k, v in sorted(vd_counts.items())},
            "coco_rare": {CANONICAL_CLASSES[k]: int(v) for k, v in sorted(coco_counts.items())},
            "vn_deep": {CANONICAL_CLASSES[k]: int(v) for k, v in sorted(vn_counts.items())},
        },
    }
    (out_dir / "audit_report.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare multi-source V2 training dataset.")
    parser.add_argument("--vn-frames-per-clip", type=int, default=450)
    parser.add_argument("--teacher-weights", default="models/yolo11x.pt")
    parser.add_argument("--coco-dir", type=Path, default=Path("data/raw/coco_train2017"))
    parser.add_argument("--coco-split", default="train2017", choices=["train2017", "val2017"])
    parser.add_argument("--clips-dir", type=Path, default=Path("data/prepared/vn_clips"))
    parser.add_argument(
        "--tricycle-policy",
        default="mask",
        choices=["mask", "map_motorbike", "skip_image", "ignore"],
    )
    parser.add_argument("--device", default="0")
    args = parser.parse_args(argv)
    report = prepare_v2_dataset(
        coco_dir=args.coco_dir,
        coco_split=args.coco_split,
        clips_dir=args.clips_dir,
        vn_frames_per_clip=args.vn_frames_per_clip,
        teacher_weights=args.teacher_weights,
        tricycle_policy=args.tricycle_policy,
        device=args.device,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
