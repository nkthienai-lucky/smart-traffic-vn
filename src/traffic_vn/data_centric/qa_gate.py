"""Pure read-only Dataset QA Gate verifier raising CV_DATA_001 on leakage or gaps."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import yaml
from PIL import Image, UnidentifiedImageError

from traffic_vn.data_centric.hash_utils import (
    _POPCOUNT_LUT,
    cross_hamming_match,
    hex_hashes_to_uint8,
)
from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.lpr.grammar import VN_OCR_ALPHABET
from traffic_vn.schemas import (
    ClipManifestItem,
    LprCropSample,
    MinedFrameItem,
    PlateCornerSample,
)

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_PLATE_CORNER_FIELDS = frozenset(PlateCornerSample.model_fields)
_VN_OCR_ALPHABET_SET = frozenset(VN_OCR_ALPHABET)


def _load_json_list(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise AppError(ErrorCode.CV_DATA_001, f"Missing required manifest file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise AppError(ErrorCode.CV_DATA_001, f"Manifest must be a JSON list: {path}")
    return data


def verify_lpd_manifest(samples: Sequence[PlateCornerSample]) -> None:
    """Verify LPD splits are non-empty and free of sha256/pHash(8x8) cross-split leaks."""
    by_split: dict[str, list[PlateCornerSample]] = {"train": [], "val": [], "test": []}
    for s in samples:
        by_split[s.split].append(s)

    if not by_split["train"] or not by_split["val"]:
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"LPD split empty: train={len(by_split['train'])}, val={len(by_split['val'])}",
        )

    for split_a, split_b in (("train", "val"), ("train", "test"), ("val", "test")):
        samples_a = by_split[split_a]
        samples_b = by_split[split_b]
        if not samples_a or not samples_b:
            continue
        shas_a = {s.sha256 for s in samples_a if s.sha256}
        for s in samples_b:
            if s.sha256 and s.sha256 in shas_a:
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"LPD sha256 leakage between {split_a} and {split_b}: {s.image_relpath}",
                )
        ph_a = hex_hashes_to_uint8([s.phash for s in samples_a], num_bytes=8)
        ph_b = hex_hashes_to_uint8([s.phash for s in samples_b], num_bytes=8)
        hit = cross_hamming_match(ph_b, ph_a, max_dist=2)
        if hit is not None:
            leaked = samples_b[hit]
            raise AppError(
                ErrorCode.CV_DATA_001,
                f"LPD pHash leak (dist<=2) {split_a} vs {split_b}: {leaked.image_relpath}",
            )


def verify_lpr_manifest(
    samples: Sequence[LprCropSample],
    *,
    max_phash16_dist: int = 14,
    max_dhash16_dist: int = 14,
) -> None:
    """Verify LPR splits are non-empty and free of sha256 or (pHash16 & dHash16) leaks."""
    by_split: dict[str, list[LprCropSample]] = {"train": [], "val": [], "test": []}
    for s in samples:
        by_split[s.split].append(s)

    if not by_split["train"] or not by_split["val"]:
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"LPR split empty: train={len(by_split['train'])}, val={len(by_split['val'])}",
        )

    for split_a, split_b in (("train", "val"), ("train", "test"), ("val", "test")):
        samples_a = by_split[split_a]
        samples_b = by_split[split_b]
        if not samples_a or not samples_b:
            continue
        shas_a = {s.sha256 for s in samples_a}
        for s in samples_b:
            if s.sha256 in shas_a:
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"LPR sha256 leakage between {split_a} and {split_b}: {s.image_relpath}",
                )
        ph_a = hex_hashes_to_uint8([s.phash16 for s in samples_a], num_bytes=32)
        dh_a = hex_hashes_to_uint8([s.dhash16 for s in samples_a], num_bytes=32)
        ph_b = hex_hashes_to_uint8([s.phash16 for s in samples_b], num_bytes=32)
        dh_b = hex_hashes_to_uint8([s.dhash16 for s in samples_b], num_bytes=32)
        chunk_size = 256
        for start in range(0, len(samples_b), chunk_size):
            end = min(len(samples_b), start + chunk_size)
            ph_d = _POPCOUNT_LUT[ph_b[start:end, None, :] ^ ph_a[None, :, :]].sum(axis=2)
            dh_d = _POPCOUNT_LUT[dh_b[start:end, None, :] ^ dh_a[None, :, :]].sum(axis=2)
            hits = np.where(
                np.any((ph_d <= max_phash16_dist) & (dh_d <= max_dhash16_dist), axis=1)
            )[0]
            if len(hits) > 0:
                leaked = samples_b[start + int(hits[0])]
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"LPR hash leak {split_a} vs {split_b}: {leaked.image_relpath}",
                )


def verify_clips_manifest(
    clips: Sequence[ClipManifestItem],
    *,
    min_gap_sec: float = 600.0,
) -> None:
    """Verify VN clips have no cross-split session overlap and >= min_gap_sec per source file."""
    if not clips:
        raise AppError(ErrorCode.CV_DATA_001, "VN clips manifest is empty")

    session_splits: dict[str, set[str]] = {}
    by_file: dict[str, list[ClipManifestItem]] = {}

    for clip in clips:
        session_splits.setdefault(clip.session_id, set()).add(clip.split)
        if len(session_splits[clip.session_id]) > 1:
            raise AppError(
                ErrorCode.CV_DATA_001,
                f"Session leakage across splits for session_id={clip.session_id!r}",
            )
        by_file.setdefault(clip.source_file_id, []).append(clip)

    for file_id, group in by_file.items():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            a = group[i]
            start_a, end_a = a.start_sec, a.start_sec + a.duration_sec
            for j in range(i + 1, len(group)):
                b = group[j]
                start_b, end_b = b.start_sec, b.start_sec + b.duration_sec
                gap = max(start_a, start_b) - min(end_a, end_b)
                if gap < min_gap_sec:
                    raise AppError(
                        ErrorCode.CV_DATA_001,
                        f"Clip temporal overlap/insufficient gap ({gap:.2f}s < {min_gap_sec:.2f}s) "
                        f"on source_file_id={file_id}: {a.clip_id} vs {b.clip_id}",
                    )


def _resolve_split_images(
    raw_entry: object,
    dataset_root: Path,
    yaml_dir: Path,
    split_name: str,
) -> list[Path]:
    """Resolve YOLO dataset.yaml split entry (dir, .txt manifest, or list) to unique images."""
    entries = raw_entry if isinstance(raw_entry, list) else [raw_entry]
    resolved_paths: list[Path] = []
    seen: set[Path] = set()

    def _add_image(img_path: Path) -> None:
        if not img_path.is_file():
            raise AppError(
                ErrorCode.CV_DATA_001, f"Missing image in {split_name} split: {img_path}"
            )
        canon = img_path.resolve()
        if canon not in seen:
            seen.add(canon)
            resolved_paths.append(img_path)

    for item in entries:
        cand_raw = Path(str(item))
        if cand_raw.is_absolute():
            cand = cand_raw
        elif (dataset_root / cand_raw).exists():
            cand = dataset_root / cand_raw
        elif (yaml_dir / cand_raw).exists():
            cand = yaml_dir / cand_raw
        else:
            cand = dataset_root / cand_raw

        if cand.is_file() and cand.suffix.lower() == ".txt":
            for raw_ln in cand.read_text(encoding="utf-8").splitlines():
                ln = raw_ln.strip()
                if not ln:
                    continue
                img_p = Path(ln)
                if img_p.is_absolute():
                    _add_image(img_p)
                elif (dataset_root / img_p).exists():
                    _add_image(dataset_root / img_p)
                elif (cand.parent / img_p).exists():
                    _add_image(cand.parent / img_p)
                else:
                    _add_image(dataset_root / img_p)
        elif cand.is_dir():
            for f in sorted(cand.rglob("*")):
                if f.is_file() and f.suffix.lower() in _IMAGE_EXTS:
                    _add_image(f)
        elif cand.is_file() and cand.suffix.lower() in _IMAGE_EXTS:
            _add_image(cand)
        else:
            raise AppError(
                ErrorCode.CV_DATA_001,
                f"Invalid or missing {split_name} split source: {cand}",
            )

    return resolved_paths


def _resolve_yolo_label_path(
    img_path: Path, dataset_root: Path, split_name: str
) -> tuple[Path, bool]:
    """Locate the YOLO label file for an image and report if a labels directory exists."""
    parts = list(img_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            lbl_parts = list(parts)
            lbl_parts[idx] = "labels"
            cand = Path(*lbl_parts).with_suffix(".txt")
            labels_dir_exists = cand.parent.is_dir() or (dataset_root / "labels").is_dir()
            return cand, labels_dir_exists

    root_lbl = dataset_root / "labels" / split_name / f"{img_path.stem}.txt"
    if root_lbl.is_file() or (dataset_root / "labels" / split_name).is_dir():
        return root_lbl, True
    if (dataset_root / "labels").is_dir():
        flat_lbl = dataset_root / "labels" / f"{img_path.stem}.txt"
        return flat_lbl, True
    return img_path.with_suffix(".txt"), False


def _parse_valid_class_ids(raw_cfg: dict[str, Any]) -> set[int]:
    names = raw_cfg.get("names")
    if isinstance(names, list):
        return set(range(len(names)))
    if isinstance(names, dict):
        try:
            return {int(k) for k in names}
        except (TypeError, ValueError) as exc:
            raise AppError(ErrorCode.CV_DATA_001, "Invalid names mapping in dataset.yaml") from exc
    return set(CANONICAL_CLASSES.keys())


def _stem_matches_identifier(stem: str, identifier: str) -> bool:
    if not identifier:
        return False
    pattern = rf"(?<![a-zA-Z0-9]){re.escape(identifier)}(?![a-zA-Z0-9])"
    return re.search(pattern, stem) is not None


def _compute_sha_and_phash8(img_path: Path) -> tuple[str, str]:
    try:
        sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            if rgb.size[0] <= 0 or rgb.size[1] <= 0:
                raise OSError("Zero-sized image")
            phash = str(imagehash.phash(rgb, hash_size=8))
    except (OSError, UnidentifiedImageError) as exc:
        raise AppError(
            ErrorCode.CV_DATA_001, f"Corrupt/unreadable image {img_path}: {exc}"
        ) from exc
    return sha, phash


def verify_vehicle_dataset(
    dataset_yaml: Path | str,
    clips_manifest: Path | str | None = None,
    *,
    max_phash_dist: int = 4,
    strict_cross_split: bool = True,
) -> dict[str, Any]:
    """Verify YOLO vehicle dataset splits, cross-split SHA/pHash isolation, labels, and clips."""
    yaml_path = Path(dataset_yaml)
    if not yaml_path.is_file():
        raise AppError(ErrorCode.CV_DATA_001, f"Missing dataset YAML: {yaml_path}")

    loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise AppError(ErrorCode.CV_DATA_001, f"Dataset YAML must be a mapping: {yaml_path}")
    raw_cfg: dict[str, Any] = loaded

    raw_root = raw_cfg.get("path")
    if raw_root is not None:
        root_cand = Path(str(raw_root))
        dataset_root = root_cand if root_cand.is_absolute() else (yaml_path.parent / root_cand)
    else:
        dataset_root = yaml_path.parent

    if "train" not in raw_cfg or "val" not in raw_cfg:
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"Dataset YAML missing required 'train'/'val' entries: {yaml_path}",
        )

    split_images: dict[str, list[Path]] = {
        "train": _resolve_split_images(raw_cfg["train"], dataset_root, yaml_path.parent, "train"),
        "val": _resolve_split_images(raw_cfg["val"], dataset_root, yaml_path.parent, "val"),
    }
    if not split_images["train"] or not split_images["val"]:
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"Vehicle dataset split empty: train={len(split_images['train'])}, "
            f"val={len(split_images['val'])}",
        )
    if raw_cfg.get("test") is not None:
        split_images["test"] = _resolve_split_images(
            raw_cfg["test"], dataset_root, yaml_path.parent, "test"
        )
        if not split_images["test"]:
            raise AppError(ErrorCode.CV_DATA_001, "Vehicle dataset 'test' split is empty")

    valid_cids = _parse_valid_class_ids(raw_cfg)
    split_hashes: dict[str, list[tuple[Path, str, str]]] = {}
    total_boxes = 0

    for split_name, imgs in split_images.items():
        entries: list[tuple[Path, str, str]] = []
        for img_path in imgs:
            sha, ph = _compute_sha_and_phash8(img_path)
            entries.append((img_path, sha, ph))

            lbl_path, lbl_dir_exists = _resolve_yolo_label_path(img_path, dataset_root, split_name)
            if not lbl_path.is_file():
                if lbl_dir_exists:
                    raise AppError(ErrorCode.CV_DATA_001, f"Missing YOLO label file: {lbl_path}")
                continue
            for raw_ln in lbl_path.read_text(encoding="utf-8").splitlines():
                ln = raw_ln.strip()
                if not ln:
                    continue
                parts = ln.split()
                if len(parts) != 5:
                    raise AppError(ErrorCode.CV_DATA_001, f"Malformed YOLO label in {lbl_path}")
                try:
                    cid = int(parts[0])
                    cx, cy, nw, nh = (float(v) for v in parts[1:5])
                except ValueError as exc:
                    raise AppError(
                        ErrorCode.CV_DATA_001, f"Non-numeric YOLO label in {lbl_path}"
                    ) from exc
                if cid not in valid_cids:
                    raise AppError(ErrorCode.CV_DATA_001, f"Invalid class_id={cid} in {lbl_path}")
                if not all(math.isfinite(v) for v in (cx, cy, nw, nh)) or not (
                    0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0
                ):
                    raise AppError(ErrorCode.CV_DATA_001, f"Out-of-bounds box in {lbl_path}")
                total_boxes += 1
        split_hashes[split_name] = entries

    if strict_cross_split:
        for split_a, split_b in (("train", "val"), ("train", "test"), ("val", "test")):
            list_a = split_hashes.get(split_a, [])
            list_b = split_hashes.get(split_b, [])
            if not list_a or not list_b:
                continue
            shas_a = {sha for _, sha, _ in list_a}
            for img_b, sha_b, _ in list_b:
                if sha_b in shas_a:
                    raise AppError(
                        ErrorCode.CV_DATA_001,
                        f"Vehicle dataset sha256 leak {split_a} vs {split_b}: {img_b}",
                    )
            ph_a = hex_hashes_to_uint8([ph for _, _, ph in list_a], num_bytes=8)
            ph_b = hex_hashes_to_uint8([ph for _, _, ph in list_b], num_bytes=8)
            hit = cross_hamming_match(ph_b, ph_a, max_dist=max_phash_dist)
            if hit is not None:
                leaked_img = list_b[hit][0]
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"Vehicle dataset pHash leak (dist<={max_phash_dist}) "
                    f"{split_a} vs {split_b}: {leaked_img}",
                )

    clips_path = Path(clips_manifest) if clips_manifest is not None else None
    if clips_path is not None and clips_path.is_file():
        clip_items = [ClipManifestItem.model_validate(c) for c in _load_json_list(clips_path)]
        session_splits_manifest: dict[str, set[str]] = {}
        for c in clip_items:
            session_splits_manifest.setdefault(c.session_id, set()).add(c.split)
            if len(session_splits_manifest[c.session_id]) > 1:
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"Session leakage in clips manifest for session_id={c.session_id!r}",
                )

        # Check image filenames against clips/sessions assigned to OTHER splits
        for split_name, imgs in split_images.items():
            other_ids = {
                ident
                for c in clip_items
                if c.split != split_name
                for ident in (c.clip_id, c.session_id)
            }
            for img_path in imgs:
                stem = img_path.stem
                for blocked in other_ids:
                    if _stem_matches_identifier(stem, blocked):
                        raise AppError(
                            ErrorCode.CV_DATA_001,
                            f"Clip/session identifier {blocked!r} leaked into "
                            f"{split_name} image {img_path.name}",
                        )

        mining_manifest = dataset_root / "mining_manifest.json"
        if mining_manifest.is_file():
            mined = [MinedFrameItem.model_validate(it) for it in _load_json_list(mining_manifest)]
            mined_sessions: dict[str, set[str]] = {}
            for it in mined:
                mined_sessions.setdefault(it.split, set()).add(it.session_id)
                expected_split = session_splits_manifest.get(it.session_id)
                if expected_split and it.split not in expected_split:
                    raise AppError(
                        ErrorCode.CV_DATA_001,
                        f"Session {it.session_id!r} split={it.split} conflicts with clips manifest",
                    )
            for s_a, s_b in (("train", "val"), ("train", "test"), ("val", "test")):
                overlap = mined_sessions.get(s_a, set()) & mined_sessions.get(s_b, set())
                if overlap:
                    raise AppError(
                        ErrorCode.CV_DATA_001,
                        f"Session overlap between {s_a} and {s_b}: {sorted(overlap)}",
                    )

    return {
        "dataset_yaml": str(yaml_path),
        "split_counts": {k: len(v) for k, v in split_images.items()},
        "total_images": sum(len(v) for v in split_images.values()),
        "label_boxes": total_boxes,
        "strict_cross_split": strict_cross_split,
    }


def verify_vehicle_ft_dataset(
    dataset_dir: Path,
    *,
    clips_manifest: Path | None = None,
    min_box_px: float = 8.0,
) -> int:
    """Verify M2 vn_vehicle_ft dataset has zero session/pHash/test leakage and valid labels."""
    manifest_path = dataset_dir / "mining_manifest.json"
    if not manifest_path.is_file():
        yaml_path = dataset_dir / "dataset.yaml"
        if yaml_path.is_file():
            summary = verify_vehicle_dataset(
                yaml_path, clips_manifest=clips_manifest, max_phash_dist=2
            )
            return int(summary["total_images"])
        raise AppError(ErrorCode.CV_DATA_001, f"Missing required manifest file: {manifest_path}")

    raw_items = _load_json_list(manifest_path)
    items = [MinedFrameItem.model_validate(it) for it in raw_items]

    by_split: dict[str, list[MinedFrameItem]] = {"train": [], "val": []}
    for it in items:
        by_split[it.split].append(it)
    if not by_split["train"] or not by_split["val"]:
        n_tr, n_val = len(by_split["train"]), len(by_split["val"])
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"vn_vehicle_ft split empty: train={n_tr}, val={n_val}",
        )

    train_sessions = {it.session_id for it in by_split["train"]}
    val_sessions = {it.session_id for it in by_split["val"]}
    overlap = train_sessions & val_sessions
    if overlap:
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"Session overlap between vn_vehicle_ft train and val: {sorted(overlap)}",
        )

    if clips_manifest is not None and clips_manifest.is_file():
        clip_items = [ClipManifestItem.model_validate(c) for c in _load_json_list(clips_manifest)]
        test_sessions = {c.session_id for c in clip_items if c.split == "test"}
        test_leak = (train_sessions | val_sessions) & test_sessions
        if test_leak:
            raise AppError(
                ErrorCode.CV_DATA_001,
                f"Hold-out test session leaked into vn_vehicle_ft: {sorted(test_leak)}",
            )

    train_shas = {it.sha256 for it in by_split["train"]}
    train_ph = hex_hashes_to_uint8([it.phash for it in by_split["train"]], num_bytes=8)
    for it in by_split["val"]:
        if it.sha256 in train_shas:
            raise AppError(
                ErrorCode.CV_DATA_001,
                f"vn_vehicle_ft sha256 leakage train vs val: {it.image_relpath}",
            )
    val_ph = hex_hashes_to_uint8([it.phash for it in by_split["val"]], num_bytes=8)
    hit = cross_hamming_match(val_ph, train_ph, max_dist=2)
    if hit is not None:
        leaked_path = by_split["val"][hit].image_relpath
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"vn_vehicle_ft pHash leak (dist<=2) train vs val: {leaked_path}",
        )

    # Validate label geometry if labels directory has been generated
    labels_root = dataset_dir / "labels"
    if labels_root.is_dir():
        for it in items:
            img_path = dataset_dir / it.image_relpath
            if not img_path.is_file():
                raise AppError(ErrorCode.CV_DATA_001, f"Missing mined image: {img_path}")
            lbl_path = labels_root / it.split / f"{Path(it.image_relpath).stem}.txt"
            if not lbl_path.is_file():
                raise AppError(ErrorCode.CV_DATA_001, f"Missing teacher label file: {lbl_path}")
            with Image.open(img_path) as im:
                im_w, im_h = im.size
            for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                parts = ln.split()
                if len(parts) != 5:
                    raise AppError(ErrorCode.CV_DATA_001, f"Malformed YOLO label in {lbl_path}")
                cid = int(parts[0])
                cx, cy, nw, nh = (float(v) for v in parts[1:])
                if cid not in CANONICAL_CLASSES:
                    raise AppError(ErrorCode.CV_DATA_001, f"Invalid class_id={cid} in {lbl_path}")
                if not (
                    0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0
                ):
                    raise AppError(ErrorCode.CV_DATA_001, f"Out-of-bounds box in {lbl_path}")
                if nw * im_w < min_box_px - 1e-3 or nh * im_h < min_box_px - 1e-3:
                    raise AppError(
                        ErrorCode.CV_DATA_001, f"Tiny box < {min_box_px}px in {lbl_path}"
                    )
    return len(items)


def verify_lpd_dataset(dataset_dir: Path) -> list[PlateCornerSample]:
    """Verify prepared LPD manifest, dataset.yaml, images, and 17-column pose labels on disk."""
    raw_lpd = _load_json_list(dataset_dir / "manifest.json")
    samples: list[PlateCornerSample] = []
    for item in raw_lpd:
        if not isinstance(item, dict):
            raise AppError(ErrorCode.CV_DATA_001, "LPD manifest entries must be JSON objects")
        filtered = {k: v for k, v in item.items() if k in _PLATE_CORNER_FIELDS}
        sample = PlateCornerSample.model_validate(filtered)
        if "annotations" in item:
            anns = item["annotations"]
            if not isinstance(anns, list) or not anns:
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"LPD manifest entry has empty/invalid annotations: {sample.image_relpath}",
                )
        samples.append(sample)

    verify_lpd_manifest(samples)

    if not (dataset_dir / "dataset.yaml").is_file():
        raise AppError(ErrorCode.CV_DATA_001, f"Missing dataset.yaml in {dataset_dir}")

    labels_root = dataset_dir / "labels"
    for s in samples:
        img_path = dataset_dir / s.image_relpath
        if not img_path.is_file():
            raise AppError(ErrorCode.CV_DATA_001, f"Missing prepared LPD image: {img_path}")
        lbl_path = labels_root / s.split / f"{Path(s.image_relpath).stem}.txt"
        if not lbl_path.is_file():
            raise AppError(ErrorCode.CV_DATA_001, f"Missing prepared LPD label: {lbl_path}")
        lines = [ln for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise AppError(ErrorCode.CV_DATA_001, f"Empty prepared LPD label: {lbl_path}")
        for ln in lines:
            parts = ln.split()
            if len(parts) != 17:
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"Malformed 17-col YOLO-Pose label in {lbl_path}",
                )
            try:
                cls_id = int(parts[0])
                vals = [float(v) for v in parts[1:17]]
            except ValueError as exc:
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"Non-numeric 17-col YOLO-Pose label in {lbl_path}",
                ) from exc
            if cls_id not in (0, 1):
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"Invalid LPD class_id={cls_id} in {lbl_path}",
                )
            if not all(math.isfinite(v) for v in vals):
                raise AppError(ErrorCode.CV_DATA_001, f"Non-finite LPD label coords in {lbl_path}")
            cx, cy, w, h = vals[0:4]
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                raise AppError(ErrorCode.CV_DATA_001, f"Invalid LPD box coords in {lbl_path}")
            kp_vals = vals[4:]
            for k_idx in range(4):
                kx, ky, vis = kp_vals[3 * k_idx], kp_vals[3 * k_idx + 1], kp_vals[3 * k_idx + 2]
                if not (0.0 <= kx <= 1.0 and 0.0 <= ky <= 1.0 and vis == 2.0):
                    raise AppError(
                        ErrorCode.CV_DATA_001,
                        f"Invalid LPD keypoint {k_idx} in {lbl_path}",
                    )
    return samples


def verify_lpr_dataset(dataset_dir: Path) -> list[LprCropSample]:
    """Verify prepared LPR manifest and crop images on disk."""
    raw_lpr = _load_json_list(dataset_dir / "manifest.json")
    samples = [LprCropSample.model_validate(item) for item in raw_lpr]
    verify_lpr_manifest(samples)
    for s in samples:
        if not s.plate_text_norm or any(ch not in _VN_OCR_ALPHABET_SET for ch in s.plate_text_norm):
            raise AppError(
                ErrorCode.CV_DATA_001,
                f"Invalid LPR plate_text_norm={s.plate_text_norm!r} for {s.image_relpath}",
            )
        img_path = dataset_dir / s.image_relpath
        if not img_path.is_file():
            raise AppError(ErrorCode.CV_DATA_001, f"Missing prepared LPR crop: {img_path}")
    return samples


def run_qa_gate(
    *,
    lpd_dir: Path | None = Path("data/prepared/lpd"),
    lpr_dir: Path | None = Path("data/prepared/lpr"),
    clips_manifest: Path | None = Path("data/prepared/vn_clips/manifest.json"),
    vehicle_ft_dir: Path | None = Path("data/prepared/vn_vehicle_ft"),
    require_m2: bool = False,
    min_gap_sec: float = 600.0,
) -> dict[str, int]:
    """Run read-only QA checks on enabled prepared datasets."""
    summary: dict[str, int] = {}
    if lpd_dir is not None:
        lpd_samples = verify_lpd_dataset(lpd_dir)
        summary["lpd_samples"] = len(lpd_samples)

    if lpr_dir is not None:
        lpr_samples = verify_lpr_dataset(lpr_dir)
        summary["lpr_samples"] = len(lpr_samples)

    if clips_manifest is not None:
        raw_clips = _load_json_list(clips_manifest)
        clip_items = [ClipManifestItem.model_validate(item) for item in raw_clips]
        verify_clips_manifest(clip_items, min_gap_sec=min_gap_sec)
        summary["vn_clips"] = len(clip_items)

    if vehicle_ft_dir is not None and (
        require_m2 or (vehicle_ft_dir / "mining_manifest.json").is_file()
    ):
        summary["vn_vehicle_ft_samples"] = verify_vehicle_ft_dataset(
            vehicle_ft_dir, clips_manifest=clips_manifest
        )

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pure read-only Dataset QA Gate.")
    parser.add_argument("--all", action="store_true", help="Verify LPD, LPR, VN clips & M2 FT.")
    parser.add_argument("--require-m2", action="store_true", help="Require vn_vehicle_ft QA.")
    parser.add_argument("--lpd-dir", type=Path, default=Path("data/prepared/lpd"))
    parser.add_argument("--lpr-dir", type=Path, default=Path("data/prepared/lpr"))
    parser.add_argument(
        "--clips-manifest", type=Path, default=Path("data/prepared/vn_clips/manifest.json")
    )
    parser.add_argument("--vehicle-ft-dir", type=Path, default=Path("data/prepared/vn_vehicle_ft"))
    parser.add_argument("--min-gap-sec", type=float, default=600.0)
    args = parser.parse_args(argv)

    summary = run_qa_gate(
        lpd_dir=args.lpd_dir,
        lpr_dir=args.lpr_dir,
        clips_manifest=args.clips_manifest,
        vehicle_ft_dir=args.vehicle_ft_dir,
        require_m2=args.require_m2,
        min_gap_sec=args.min_gap_sec,
    )
    print(json.dumps({"status": "PASS", "summary": summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
