"""QA, VN regex validation, and multi-hash deduplication for VN LPR OCR dataset."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
from PIL import Image, UnidentifiedImageError

from traffic_vn.data_centric.hash_utils import _POPCOUNT_LUT, hex_hashes_to_uint8
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import DatasetAuditReport, LprCropSample, SplitName

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_PHASH16_MAX_DIST = 4
_DHASH16_MAX_DIST = 4

# Civil & common special VN plate patterns per Circular 24/2023 & 79/2024 (after stripping - / .)
_VN_PLATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^[0-9]{2}[A-Z][0-9]{4,5}$"),  # Civil car: 30H12345
    re.compile(r"^[0-9]{2}[A-Z][A-Z0-9][0-9]{4,5}$"),  # Motorbike/2-letter: 59Y173281, 60CD00016
    re.compile(r"^[0-9]{2}MĐ[0-9][0-9]{4,5}$"),  # Electric motorbike: 60MĐ101657
    re.compile(r"^[0-9]{2}(?:LD|KT|NG|NN|QT|CV|DA|MK|MD|TD|HC)[0-9]{4,5}$"),
    re.compile(r"^[0-9]{2}(?:NG|NN|QT|CV)[0-9]{5,7}$"),
    re.compile(
        r"^(?:AA|AB|AC|AD|AT|AV|BB|BC|BH|BK|BL|BP|BT|BV|CA|CB|CH|CM|CP|CR|"
        r"DB|HA|HB|HC|HD|HE|HH|HL|HN|HQ|HT|KA|KB|KC|KD|KH|KP|KT|KV|LA|LB|LD|"
        r"LK|LP|LS|LT|PA|PB|PC|PH|PK|PM|PP|PQ|PT|PX|PY|QA|QB|QH|QK|QM|QP|QT|"
        r"TC|TH|TK|TM|TR|TT|VB|VC|VK|VT)[0-9]{4,5}$"
    ),
)


def normalize_plate_text(raw: str) -> str:
    """Uppercase and strip separators (-, ., spaces) while preserving Đ."""
    cleaned = re.sub(r"[^A-Z0-9Đ]", "", raw.strip().upper())
    return cleaned


def is_valid_vn_plate(norm_text: str) -> bool:
    """Check normalized plate text against Vietnamese license plate grammar."""
    return any(pat.fullmatch(norm_text) is not None for pat in _VN_PLATE_PATTERNS)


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


def _split_from_path(rel_parts: tuple[str, ...]) -> SplitName:
    lowered = [p.lower() for p in rel_parts]
    for p in lowered:
        if p in {"val", "valid"}:
            return "val"
        if p == "test":
            return "test"
    return "train"


def _discover_lpr_entries(raw_dir: Path) -> list[tuple[SplitName, Path, str]]:
    """Discover (split, image_path, raw_label_text) from manifests or sidecar files."""
    entries: list[tuple[SplitName, Path, str]] = []
    seen_imgs: set[Path] = set()

    # 1. Check CSV / TSV / TXT manifest files (e.g., labels.csv, train.txt, gt.txt)
    for ann_file in sorted(raw_dir.rglob("*")):
        if not ann_file.is_file() or ann_file.suffix.lower() not in {".csv", ".tsv", ".txt"}:
            continue
        if ann_file.with_suffix(".jpg").is_file() or ann_file.with_suffix(".png").is_file():
            continue
        text = ann_file.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            continue

        if ann_file.suffix.lower() == ".csv":
            reader = csv.reader(lines)
            rows = list(reader)
            if rows and any(h.lower() in {"filename", "image", "img", "path"} for h in rows[0]):
                rows = rows[1:]
        else:
            rows = [
                ln.split("\t", 1) if "\t" in ln else re.split(r"[,;]+|\s+", ln.strip(), maxsplit=1)
                for ln in lines
            ]

        base_split = _split_from_path(ann_file.relative_to(raw_dir).parts)
        for row in rows:
            if len(row) < 2:
                continue
            rel_img, label = row[0].strip(), row[1].strip()
            candidate = ann_file.parent / rel_img
            if not candidate.is_file():
                candidate = ann_file.parent.parent / rel_img
            if not candidate.is_file():
                candidate = raw_dir / rel_img
            if candidate.is_file() and candidate.suffix.lower() in _IMAGE_EXTS:
                resolved = candidate.resolve()
                if resolved not in seen_imgs:
                    seen_imgs.add(resolved)
                    img_split = _split_from_path(candidate.relative_to(raw_dir).parts)
                    final_split = img_split if img_split != "train" else base_split
                    entries.append((final_split, candidate, label))

    # 2. Sidecar .txt files or filename prefix fallback
    for img_path in sorted(raw_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in _IMAGE_EXTS:
            continue
        resolved = img_path.resolve()
        if resolved in seen_imgs:
            continue
        sidecar = img_path.with_suffix(".txt")
        if sidecar.is_file():
            raw_txt = sidecar.read_text(encoding="utf-8", errors="ignore").strip()
            label = raw_txt.splitlines()[0].strip() if raw_txt else ""
        else:
            # Support datasets where stem encodes plate like 59A12345_001.jpg or 59A-123.45.png
            stem = img_path.stem
            label = stem.split("_")[0] if "_" in stem else stem
        seen_imgs.add(resolved)
        entries.append((_split_from_path(img_path.relative_to(raw_dir).parts), img_path, label))

    return entries


def _compute_lpr_signatures(img_path: Path) -> tuple[str, str, str, float]:
    raw_bytes = img_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w <= 0 or h <= 0:
            raise OSError("Zero-sized image")
        ph16 = str(imagehash.phash(rgb, hash_size=16))
        dh16 = str(imagehash.dhash(rgb, hash_size=16))
        aspect = float(w / h)
    return sha, ph16, dh16, aspect


def _cluster_lpr_records(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    n = len(records)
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
    for i, r in enumerate(records):
        sha = str(r["sha256"])
        if sha in sha_seen:
            union(i, sha_seen[sha])
        else:
            sha_seen[sha] = i

    ph_arr = hex_hashes_to_uint8([str(r["phash16"]) for r in records], num_bytes=32)
    dh_arr = hex_hashes_to_uint8([str(r["dhash16"]) for r in records], num_bytes=32)
    chunk_size = 256
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        ph_dist = _POPCOUNT_LUT[ph_arr[start:end, None, :] ^ ph_arr[None, start:, :]].sum(axis=2)
        dh_dist = _POPCOUNT_LUT[dh_arr[start:end, None, :] ^ dh_arr[None, start:, :]].sum(axis=2)
        rows, cols = np.where((ph_dist <= _PHASH16_MAX_DIST) & (dh_dist <= _DHASH16_MAX_DIST))
        for r_idx, c_idx in zip(rows.tolist(), cols.tolist(), strict=True):
            i = start + r_idx
            j = start + c_idx
            if i < j:
                union(i, j)

    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i, r in enumerate(records):
        groups[find(i)].append(r)
    return list(groups.values())


def prepare_lpr_dataset(
    raw_dir: Path,
    prepared_dir: Path,
    *,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> DatasetAuditReport:
    """QA and multi-hash deduplicate VN LPR OCR crops without merging distinct plates."""
    if not raw_dir.is_dir():
        raise AppError(ErrorCode.CV_DATA_001, f"Raw LPR directory missing: {raw_dir}")

    entries = _discover_lpr_entries(raw_dir)
    if not entries:
        raise AppError(ErrorCode.CV_DATA_001, f"No LPR image entries found in {raw_dir}")

    rejected: Counter[str] = Counter()
    records: list[dict[str, Any]] = []

    for split, img_path, raw_label in entries:
        norm_text = normalize_plate_text(raw_label)
        if not norm_text:
            rejected["empty_plate_text"] += 1
            continue
        try:
            sha, ph16, dh16, aspect = _compute_lpr_signatures(img_path)
        except (OSError, UnidentifiedImageError):
            rejected["corrupt_image"] += 1
            continue

        records.append(
            {
                "orig_split": split,
                "img_path": img_path,
                "plate_text_raw": raw_label,
                "plate_text_norm": norm_text,
                "is_valid_vn_regex": is_valid_vn_plate(norm_text),
                "estimated_lines": 2 if aspect < 2.2 else 1,
                "aspect_ratio": aspect,
                "sha256": sha,
                "phash16": ph16,
                "dhash16": dh16,
            }
        )

    if not records:
        raise AppError(ErrorCode.CV_DATA_001, f"Zero valid LPR records in {raw_dir}")

    clusters = _cluster_lpr_records(records)
    label_conflicts: list[dict[str, Any]] = []
    dropped_duplicates: list[str] = []
    deduped_clusters: list[list[dict[str, Any]]] = []

    for cluster in clusters:
        distinct_texts = {r["plate_text_norm"] for r in cluster}
        if len(distinct_texts) > 1:
            rejected["label_conflict"] += len(cluster)
            label_conflicts.append(
                {
                    "sha256": cluster[0]["sha256"],
                    "texts": sorted(distinct_texts),
                    "files": [str(r["img_path"]) for r in cluster],
                }
            )
            continue
        deduped_clusters.append(cluster)

    if not deduped_clusters:
        raise AppError(ErrorCode.CV_DATA_001, "All LPR records failed QA / had label conflicts")

    has_val = any(r["orig_split"] == "val" for cl in deduped_clusters for r in cl)
    kept_records: list[dict[str, Any]] = []

    if has_val:
        for cluster in deduped_clusters:
            splits = {r["orig_split"] for r in cluster}
            if "train" in splits:
                winner = next(r for r in cluster if r["orig_split"] == "train")
                winner["final_split"] = "train"
                kept_records.append(winner)
                for r in cluster:
                    if r is not winner:
                        dropped_duplicates.append(r["img_path"].name)
                        rejected["duplicate_drop"] += 1
            else:
                winner = cluster[0]
                winner["final_split"] = winner["orig_split"]
                kept_records.append(winner)
                for r in cluster[1:]:
                    dropped_duplicates.append(r["img_path"].name)
                    rejected["duplicate_drop"] += 1
    else:
        rng = random.Random(seed)
        indices = list(range(len(deduped_clusters)))
        rng.shuffle(indices)
        val_count = max(1, round(len(deduped_clusters) * val_ratio))
        val_set = set(indices[:val_count])
        for idx, cluster in enumerate(deduped_clusters):
            target_split: SplitName = "val" if idx in val_set else "train"
            winner = cluster[0]
            winner["final_split"] = target_split
            kept_records.append(winner)
            for r in cluster[1:]:
                dropped_duplicates.append(r["img_path"].name)
                rejected["duplicate_drop"] += 1

    if prepared_dir.exists():
        shutil.rmtree(prepared_dir)
    prepared_dir.mkdir(parents=True, exist_ok=True)

    split_counts: Counter[str] = Counter()
    line_counts: Counter[str] = Counter()
    regex_valid_count = 0
    alphabet: set[str] = set()
    manifest_items: list[dict[str, Any]] = []

    for idx, rec in enumerate(kept_records):
        final_split: SplitName = rec["final_split"]
        src_img: Path = rec["img_path"]
        rel_path = Path("images") / final_split / f"{idx:06d}_{src_img.name}"
        dst_img = prepared_dir / rel_path
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_img, dst_img)

        norm_text = str(rec["plate_text_norm"])
        alphabet.update(norm_text)
        if rec["is_valid_vn_regex"]:
            regex_valid_count += 1
        line_counts[f"{rec['estimated_lines']}_line"] += 1
        split_counts[final_split] += 1

        sample = LprCropSample(
            image_relpath=rel_path.as_posix(),
            split=final_split,
            plate_text_raw=rec["plate_text_raw"],
            plate_text_norm=norm_text,
            is_valid_vn_regex=bool(rec["is_valid_vn_regex"]),
            estimated_lines=rec["estimated_lines"],
            aspect_ratio=float(rec["aspect_ratio"]),
            sha256=rec["sha256"],
            phash16=rec["phash16"],
            dhash16=rec["dhash16"],
        )
        manifest_items.append(sample.model_dump(mode="json"))

    (prepared_dir / "manifest.json").write_text(
        json.dumps(manifest_items, indent=2), encoding="utf-8"
    )

    total_kept = len(kept_records)
    report = DatasetAuditReport(
        dataset_name="lpr",
        git_sha=_git_sha(),
        created_at_iso=datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        split_counts=dict(split_counts),
        rejected_counts=dict(rejected),
        details={
            "alphabet": "".join(sorted(alphabet)),
            "vn_regex_valid_rate": round(regex_valid_count / total_kept, 4) if total_kept else 0.0,
            "line_distribution": dict(line_counts),
            "label_conflicts": label_conflicts,
            "dropped_duplicates_count": len(dropped_duplicates),
            "dropped_duplicates_sample": dropped_duplicates[:50],
        },
    )
    (prepared_dir / "audit_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    return report
