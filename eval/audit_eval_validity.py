"""Recompute the facts behind the evaluation-validity disclosures in STATUS.md. CPU only.

- vehicle Gold-Val: overlap with the v4 early-stopping split and with the teacher's labels
- OCR val: plate strings shared with train
- CityFlow S02: GT pixel displacement, from which the 60 px tracklet filter was chosen
- 32-cam stress run: wall-clock FPS next to the steady FPS, read from the committed artifact
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from eval.bench_m3_lpr import split_val_indices_by_plate  # noqa: E402


def _files(directory: Path, suffixes: frozenset[str]) -> dict[str, Path]:
    return {p.name: p for p in sorted(directory.iterdir()) if p.suffix.lower() in suffixes}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _boxes(path: Path) -> Counter[tuple[float, ...]]:
    out: Counter[tuple[float, ...]] = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            out[(float(parts[0]), *(round(float(v), 4) for v in parts[1:5]))] += 1
    return out


def compare_label_dirs(labels: Path, reference: Path) -> dict[str, int]:
    """Compare two YOLO label dirs; a box is unchanged if class and xywh (4 dp) match in-file."""
    mine = _files(labels, frozenset({".txt"}))
    ref = _files(reference, frozenset({".txt"}))
    identical = boxes = unchanged = 0
    for name, path in mine.items():
        own = _boxes(path)
        boxes += sum(own.values())
        if name in ref:
            identical += _sha256(path) == _sha256(ref[name])
            unchanged += sum((own & _boxes(ref[name])).values())
    return {
        "files": len(mine),
        "byte_identical_files": identical,
        "boxes": boxes,
        "reference_boxes": sum(sum(_boxes(p).values()) for p in ref.values()),
        "boxes_unchanged": unchanged,
    }


def gt_pixel_displacement_stats(gt_files: Sequence[Path], *, frame_step: int) -> dict[str, Any]:
    """First-to-last bottom-center displacement of each (camera, id) GT track, in pixels."""
    multi: list[float] = []
    single = 0
    for gt_file in gt_files:
        tracks: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
        for line in gt_file.read_text(encoding="utf-8").splitlines():
            parts = line.split(",")
            if len(parts) < 6:
                continue
            frame, tid = int(parts[0]), int(parts[1])
            if (frame - 1) % frame_step:
                continue
            x, y, w, h = (float(v) for v in parts[2:6])
            tracks[tid].append((frame, x + 0.5 * w, y + h))
        for points in tracks.values():
            points.sort()
            if len(points) < 2:
                single += 1
            else:
                (_, x0, y0), (_, x1, y1) = points[0], points[-1]
                multi.append(math.hypot(x1 - x0, y1 - y0))
    return {
        "frame_step": frame_step,
        "tracks": single + len(multi),
        "single_frame_tracks": single,
        "multi_frame_tracks": len(multi),
        "multi_frame_min_px": round(float(np.min(multi)), 1) if multi else None,
        "multi_frame_p50_px": round(float(np.percentile(multi, 50)), 1) if multi else None,
    }


def throughput_rows(runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "run_label": run["run_label"],
            "streams": run["total_streams"],
            "frames": run["total_frames_processed"],
            "wall_sec": run["wall_sec"],
            "steady_aggregate_fps": run["steady_aggregate_fps"],
            "steady_per_stream_fps": round(run["steady_aggregate_fps"] / run["total_streams"], 2),
            "wall_aggregate_fps": run["wall_aggregate_fps"],
            "wall_per_stream_fps": round(run["wall_aggregate_fps"] / run["total_streams"], 2),
            "synthetic_detection_padding_to": run["min_objects_per_cam_target"],
        }
        for run in runs
    ]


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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=Path("data/prepared"))
    parser.add_argument(
        "--cityflow-s02", type=Path, default=Path("data/raw/cityflow/validation/S02")
    )
    parser.add_argument(
        "--stress-json", type=Path, default=Path("eval/results/wave3_stress_32cam_rtx5060.json")
    )
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out_json.exists():
        parser.error(f"{args.out_json} exists; choose a new artifact path")

    prepared: Path = args.prepared_dir
    gold = prepared / "vn_vehicle_gold_val"
    v4 = prepared / "vn_vehicle_v4"
    image_suffixes = frozenset({".jpg", ".jpeg", ".png"})
    gold_images = _files(gold / "images" / "val", image_suffixes)
    v4_images = _files(v4 / "images" / "val", image_suffixes)

    manifest = json.loads((prepared / "lpr" / "manifest.json").read_text(encoding="utf-8"))
    train_texts = [r["plate_text_norm"] for r in manifest if r["split"] == "train"]
    val_texts = [r["plate_text_norm"] for r in manifest if r["split"] == "val"]
    seen, disjoint = split_val_indices_by_plate(train_texts, val_texts)

    gt_files = sorted(args.cityflow_s02.glob("c0*/gt/gt.txt"))
    if not gt_files:
        parser.error(f"No GT files under {args.cityflow_s02}")

    report = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "vehicle_gold_val": {
            "early_stopping_data_yaml": str(v4 / "dataset_v4.yaml"),
            "gold_vs_v4_val_labels": compare_label_dirs(
                gold / "labels" / "val", v4 / "labels" / "val"
            ),
            "gold_vs_v4_val_images": {
                "files": len(gold_images),
                "byte_identical_files": sum(
                    name in v4_images and _sha256(p) == _sha256(v4_images[name])
                    for name, p in gold_images.items()
                ),
            },
            "gold_vs_teacher_labels": {
                "reference": str(prepared / "vn_vehicle_ft" / "labels" / "val"),
                **compare_label_dirs(
                    gold / "labels" / "val", prepared / "vn_vehicle_ft" / "labels" / "val"
                ),
            },
        },
        "ocr_val": {
            "train_rows": len(train_texts),
            "val_rows": len(val_texts),
            "val_rows_with_plate_string_in_train": len(seen),
            "val_rows_plate_disjoint": len(disjoint),
        },
        "cityflow_s02_gt": {
            "gt_files": len(gt_files),
            "pixel_displacement": gt_pixel_displacement_stats(gt_files, frame_step=2),
        },
        "stress_32cam": {
            "source_artifact": str(args.stress_json),
            "source_artifact_sha256": _sha256(args.stress_json),
            "steady_definition": (
                "sum over shards of streams / mean process_batch duration (last 300 batches "
                "minus 10); excludes ingest wait and work outside that timer"
            ),
            "wall_definition": "total frames / wall time of the whole run incl. process startup",
            "runs": throughput_rows(
                json.loads(args.stress_json.read_text(encoding="utf-8"))["runs"]
            ),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
