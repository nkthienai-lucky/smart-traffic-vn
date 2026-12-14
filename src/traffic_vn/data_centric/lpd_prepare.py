"""Prepare and QA 4-corner LPD dataset (duydieunguyen/licenseplates) for YOLO-Pose."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import imagehash
import yaml
from PIL import Image, UnidentifiedImageError

from traffic_vn.data_centric.hash_utils import hex_hashes_to_uint8, pairwise_hamming_pairs
from traffic_vn.data_centric.polygon_utils import PolygonValidationError, normalize_polygon_label
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import DatasetAuditReport, PlateCornerSample, SplitName

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_DEFAULT_CLASS_MAP = {0: "LpD", 1: "LpV"}
_PHASH_MAX_DIST = 4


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


def _compute_image_hashes(img_path: Path) -> tuple[str, str]:
    sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        phash = str(imagehash.phash(rgb, hash_size=8))
    return sha, phash


def _hamming_hex(h1: str, h2: str) -> int:
    return int(imagehash.hex_to_hash(h1) - imagehash.hex_to_hash(h2))


def _resolve_class_map(raw_dir: Path) -> dict[int, str]:
    for yaml_name in ("dataset.yaml", "data.yaml"):
        for candidate in raw_dir.rglob(yaml_name):
            data = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
            names = data.get("names")
            mapping: dict[int, str] = {}
            if isinstance(names, list):
                for idx, name in enumerate(names):
                    norm = _normalize_lpd_class_name(str(name))
                    if norm is not None:
                        mapping[idx] = norm
            elif isinstance(names, dict):
                for idx, name in names.items():
                    norm = _normalize_lpd_class_name(str(name))
                    if norm is not None:
                        mapping[int(idx)] = norm
            if mapping:
                return mapping
    return dict(_DEFAULT_CLASS_MAP)


def _normalize_lpd_class_name(name: str) -> str | None:
    low = name.strip().lower()
    if low in {"lpd", "1-line", "1line", "lp_d"}:
        return "LpD"
    if low in {"lpv", "2-line", "2line", "lp_v"}:
        return "LpV"
    return None


def _discover_image_label_pairs(raw_dir: Path) -> list[tuple[SplitName, Path, Path | None]]:
    """Discover images and matching YOLO label files across train/val/valid/test."""
    split_aliases: dict[str, SplitName] = {
        "train": "train",
        "val": "val",
        "valid": "val",
        "test": "test",
    }
    discovered: list[tuple[SplitName, Path, Path | None]] = []

    for img_path in sorted(raw_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in _IMAGE_EXTS:
            continue
        rel_parts = [p.lower() for p in img_path.relative_to(raw_dir).parts]
        split: SplitName = "train"
        for part in rel_parts[:-1]:
            if part in split_aliases:
                split = split_aliases[part]
                break

        lbl_path = _find_matching_label(img_path, raw_dir)
        discovered.append((split, img_path, lbl_path))
    return discovered


def _find_matching_label(img_path: Path, raw_dir: Path) -> Path | None:
    same_dir = img_path.with_suffix(".txt")
    if same_dir.is_file():
        return same_dir

    parts = list(img_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            candidate_parts = list(parts)
            candidate_parts[idx] = "labels"
            candidate = Path(*candidate_parts).with_suffix(".txt")
            if candidate.is_file():
                return candidate

    parent_labels = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    if parent_labels.is_file():
        return parent_labels

    # Last fallback: search under same split if unique
    for candidate in raw_dir.rglob(f"{img_path.stem}.txt"):
        if candidate.is_file() and candidate.name not in {"classes.txt", "README.txt"}:
            return candidate
    return None


def _cluster_samples(
    items: list[dict[str, Any]],
    phash_max_dist: int = _PHASH_MAX_DIST,
) -> list[list[dict[str, Any]]]:
    """Group items into connected components by sha256 exact match or pHash distance."""
    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    sha_seen: dict[str, int] = {}
    for i, it in enumerate(items):
        sha = str(it["sha256"])
        if sha in sha_seen:
            union(i, sha_seen[sha])
        else:
            sha_seen[sha] = i

    hash_arr = hex_hashes_to_uint8([str(it["phash"]) for it in items], num_bytes=8)
    for i, j in pairwise_hamming_pairs(hash_arr, phash_max_dist):
        union(i, j)

    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i, it in enumerate(items):
        groups[find(i)].append(it)
    return list(groups.values())


def prepare_lpd_dataset(
    raw_dir: Path,
    prepared_dir: Path,
    *,
    val_ratio: float = 0.30,
    seed: int = 42,
    max_phash_dist: int = _PHASH_MAX_DIST,
) -> DatasetAuditReport:
    """Normalize LPD polygons to 4 CW corners, deduplicate across splits, and export YOLO-Pose."""
    if not raw_dir.is_dir():
        raise AppError(ErrorCode.CV_DATA_001, f"Raw LPD directory missing: {raw_dir}")

    class_map = _resolve_class_map(raw_dir)
    pairs = _discover_image_label_pairs(raw_dir)
    if not pairs:
        raise AppError(ErrorCode.CV_DATA_001, f"No images found in raw LPD directory: {raw_dir}")

    rejected: Counter[str] = Counter()
    valid_records: list[dict[str, Any]] = []

    for split, img_path, lbl_path in pairs:
        if lbl_path is None or not lbl_path.is_file():
            rejected["missing_label"] += 1
            continue
        try:
            sha, phash = _compute_image_hashes(img_path)
        except (OSError, UnidentifiedImageError):
            rejected["corrupt_image"] += 1
            continue

        lines = [
            ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        if not lines:
            rejected["empty_label"] += 1
            continue

        annotations: list[dict[str, Any]] = []
        for ln in lines:
            tokens = ln.split()
            if len(tokens) < 9:
                rejected["too_few_vertices"] += 1
                continue
            try:
                raw_cls = int(float(tokens[0]))
            except ValueError:
                rejected["invalid_class"] += 1
                continue
            plate_cls = class_map.get(raw_cls)
            if plate_cls is None:
                rejected["unknown_class"] += 1
                continue

            coord_floats_raw = tokens[1:]
            if len(coord_floats_raw) % 2 != 0:
                rejected["odd_coord_count"] += 1
                continue
            try:
                vals = [float(v) for v in coord_floats_raw]
            except ValueError:
                rejected["non_numeric_coord"] += 1
                continue
            pts = [(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
            try:
                norm = normalize_polygon_label(pts)
            except PolygonValidationError as exc:
                rejected[exc.reason] += 1
                continue

            cls_out_id = 0 if plate_cls == "LpD" else 1
            annotations.append(
                {
                    "cls_id": cls_out_id,
                    "plate_class": plate_cls,
                    "bbox": norm.bbox_xywh_norm,
                    "corners": norm.corners_cw,
                }
            )

        if not annotations:
            continue

        valid_records.append(
            {
                "orig_split": split,
                "img_path": img_path,
                "sha256": sha,
                "phash": phash,
                "annotations": annotations,
            }
        )

    if not valid_records:
        raise AppError(ErrorCode.CV_DATA_001, f"Zero valid LPD samples after QA in {raw_dir}")

    has_val = any(rec["orig_split"] == "val" for rec in valid_records)
    clusters = _cluster_samples(valid_records, phash_max_dist=max_phash_dist)
    assigned_records: list[dict[str, Any]] = []

    if has_val:
        for cluster in clusters:
            splits_in_cluster = {rec["orig_split"] for rec in cluster}
            if "train" in splits_in_cluster:
                keep = next(rec for rec in cluster if rec["orig_split"] == "train")
                keep["final_split"] = "train"
                assigned_records.append(keep)
                dropped = len(cluster) - 1
                if dropped > 0:
                    rejected["cross_or_intra_split_duplicate"] += dropped
            else:
                keep = cluster[0]
                keep["final_split"] = keep["orig_split"]
                assigned_records.append(keep)
                if len(cluster) > 1:
                    rejected["intra_split_duplicate"] += len(cluster) - 1
    else:
        rng = random.Random(seed)
        cluster_indices = list(range(len(clusters)))
        rng.shuffle(cluster_indices)
        val_count = max(1, round(len(clusters) * val_ratio))
        val_set = set(cluster_indices[:val_count])
        for idx, cluster in enumerate(clusters):
            target_split: SplitName = "val" if idx in val_set else "train"
            keep = cluster[0]
            keep["final_split"] = target_split
            assigned_records.append(keep)
            if len(cluster) > 1:
                rejected["intra_split_duplicate"] += len(cluster) - 1

    if prepared_dir.exists():
        shutil.rmtree(prepared_dir)
    prepared_dir.mkdir(parents=True, exist_ok=True)

    split_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    manifest_items: list[dict[str, Any]] = []

    for idx, rec in enumerate(assigned_records):
        final_split: SplitName = rec["final_split"]
        src_img: Path = rec["img_path"]
        out_name = f"{idx:06d}_{src_img.stem}{src_img.suffix.lower()}"
        img_rel = Path("images") / final_split / out_name
        lbl_rel = Path("labels") / final_split / f"{idx:06d}_{src_img.stem}.txt"

        (prepared_dir / img_rel).parent.mkdir(parents=True, exist_ok=True)
        (prepared_dir / lbl_rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_img, prepared_dir / img_rel)

        yolo_lines: list[str] = []
        for ann in rec["annotations"]:
            cx, cy, w, h = ann["bbox"]
            c = ann["corners"]
            kp_str = " ".join(f"{pt[0]:.6f} {pt[1]:.6f} 2" for pt in c)
            yolo_lines.append(f"{ann['cls_id']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {kp_str}")
            class_counts[ann["plate_class"]] += 1

        (prepared_dir / lbl_rel).write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
        first_ann = rec["annotations"][0]
        sample = PlateCornerSample(
            image_relpath=img_rel.as_posix(),
            split=final_split,
            plate_class=first_ann["plate_class"],
            bbox_xywh_norm=first_ann["bbox"],
            corners_norm=first_ann["corners"],
            phash=rec["phash"],
            sha256=rec["sha256"],
        )
        entry = sample.model_dump(mode="json")
        entry["annotations"] = [
            {
                "cls_id": int(ann["cls_id"]),
                "plate_class": ann["plate_class"],
                "bbox_xywh_norm": list(ann["bbox"]),
                "corners_norm": [list(pt) for pt in ann["corners"]],
            }
            for ann in rec["annotations"]
        ]
        manifest_items.append(entry)
        split_counts[final_split] += 1

    dataset_yaml: dict[str, Any] = {
        "path": str(prepared_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "kpt_shape": [4, 3],
        "flip_idx": [1, 0, 3, 2],
        "names": {0: "LpD", 1: "LpV"},
    }
    if split_counts.get("test", 0) > 0:
        dataset_yaml["test"] = "images/test"

    (prepared_dir / "dataset.yaml").write_text(
        yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8"
    )
    (prepared_dir / "manifest.json").write_text(
        json.dumps(manifest_items, indent=2), encoding="utf-8"
    )

    split_mode = "source" if has_val else f"clustered_{1 - val_ratio:.0%}/{val_ratio:.0%}"
    report = DatasetAuditReport(
        dataset_name="lpd",
        git_sha=_git_sha(),
        created_at_iso=datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        split_counts=dict(split_counts),
        rejected_counts=dict(rejected),
        details={
            "class_counts": dict(class_counts),
            "source_split_mode": split_mode,
        },
    )
    (prepared_dir / "audit_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    return report
