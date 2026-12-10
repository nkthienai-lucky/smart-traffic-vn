"""Pure read-only Dataset QA Gate verifier raising CV_DATA_001 on leakage or gaps."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from traffic_vn.data_centric.hash_utils import (
    _POPCOUNT_LUT,
    cross_hamming_match,
    hex_hashes_to_uint8,
)
from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import (
    ClipManifestItem,
    LprCropSample,
    MinedFrameItem,
    PlateCornerSample,
)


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

    train_shas = {s.sha256 for s in by_split["train"] if s.sha256}
    train_phashes = hex_hashes_to_uint8([s.phash for s in by_split["train"]], num_bytes=8)

    for split_name in ("val", "test"):
        split_samples = by_split[split_name]
        if not split_samples:
            continue
        for s in split_samples:
            if s.sha256 and s.sha256 in train_shas:
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"LPD sha256 leakage between train and {split_name}: {s.image_relpath}",
                )
        split_phashes = hex_hashes_to_uint8([s.phash for s in split_samples], num_bytes=8)
        hit = cross_hamming_match(split_phashes, train_phashes, max_dist=2)
        if hit is not None:
            leaked = split_samples[hit]
            raise AppError(
                ErrorCode.CV_DATA_001,
                f"LPD pHash leak (dist<=2) train vs {split_name}: {leaked.image_relpath}",
            )


def verify_lpr_manifest(samples: Sequence[LprCropSample]) -> None:
    """Verify LPR splits are non-empty and free of sha256 or (pHash16<=4 & dHash16<=4) leaks."""
    by_split: dict[str, list[LprCropSample]] = {"train": [], "val": [], "test": []}
    for s in samples:
        by_split[s.split].append(s)

    if not by_split["train"] or not by_split["val"]:
        raise AppError(
            ErrorCode.CV_DATA_001,
            f"LPR split empty: train={len(by_split['train'])}, val={len(by_split['val'])}",
        )

    train_shas = {s.sha256 for s in by_split["train"]}
    train_ph = hex_hashes_to_uint8([s.phash16 for s in by_split["train"]], num_bytes=32)
    train_dh = hex_hashes_to_uint8([s.dhash16 for s in by_split["train"]], num_bytes=32)

    for split_name in ("val", "test"):
        split_samples = by_split[split_name]
        if not split_samples:
            continue
        for s in split_samples:
            if s.sha256 in train_shas:
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"LPR sha256 leakage between train and {split_name}: {s.image_relpath}",
                )
        split_ph = hex_hashes_to_uint8([s.phash16 for s in split_samples], num_bytes=32)
        split_dh = hex_hashes_to_uint8([s.dhash16 for s in split_samples], num_bytes=32)
        chunk_size = 256
        for start in range(0, len(split_samples), chunk_size):
            end = min(len(split_samples), start + chunk_size)
            ph_d = _POPCOUNT_LUT[split_ph[start:end, None, :] ^ train_ph[None, :, :]].sum(axis=2)
            dh_d = _POPCOUNT_LUT[split_dh[start:end, None, :] ^ train_dh[None, :, :]].sum(axis=2)
            hits = np.where(np.any((ph_d <= 4) & (dh_d <= 4), axis=1))[0]
            if len(hits) > 0:
                leaked = split_samples[start + int(hits[0])]
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"LPR hash leak train vs {split_name}: {leaked.image_relpath}",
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


def verify_vehicle_ft_dataset(
    dataset_dir: Path,
    *,
    clips_manifest: Path | None = None,
    min_box_px: float = 8.0,
) -> int:
    """Verify M2 vn_vehicle_ft dataset has zero session/pHash/test leakage and valid labels."""
    manifest_path = dataset_dir / "mining_manifest.json"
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
    samples = [PlateCornerSample.model_validate(item) for item in raw_lpd]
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
            if len(parts) != 17 or int(parts[0]) not in (0, 1):
                raise AppError(
                    ErrorCode.CV_DATA_001,
                    f"Malformed 17-col YOLO-Pose label in {lbl_path}",
                )
            vals = [float(v) for v in parts[1:5]]
            if not (
                0.0 <= vals[0] <= 1.0 and 0.0 <= vals[1] <= 1.0 and vals[2] > 0.0 and vals[3] > 0.0
            ):
                raise AppError(ErrorCode.CV_DATA_001, f"Invalid LPD box coords in {lbl_path}")
    return samples


def verify_lpr_dataset(dataset_dir: Path) -> list[LprCropSample]:
    """Verify prepared LPR manifest and crop images on disk."""
    raw_lpr = _load_json_list(dataset_dir / "manifest.json")
    samples = [LprCropSample.model_validate(item) for item in raw_lpr]
    verify_lpr_manifest(samples)
    for s in samples:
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
