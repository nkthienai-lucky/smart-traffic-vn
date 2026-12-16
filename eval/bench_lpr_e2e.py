"""Score end-to-end license plate output against human-filled track labels.

Input is the pack written by `eval.prepare_lpr_e2e_pack`: a `labels.csv` whose `gt_plate` column a
human has filled, and the `predictions.csv` next to it. Per track, `gt_plate` is a plate string,
`UNREADABLE` or `NO_PLATE`.

Metrics, each with a 95% Wilson score interval:

- track_recall: readable tracks for which the pipeline confirmed any plate / readable tracks
- precision: confirmed plates equal to the label / confirmed plates on readable + NO_PLATE tracks
- exact_match: readable tracks whose confirmed plate equals the label / readable tracks

Confirmed plates on UNREADABLE tracks have no reference and are only counted. Strings are compared
after `normalize_plate_text` (case and separators ignored). The interval treats tracks as
independent; tracks from one clip, or fragments of one vehicle, are not, so read it as optimistic.
Plate strings are not written to the report.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from traffic_vn.lpr.grammar import normalize_plate_text  # noqa: E402

UNREADABLE = "UNREADABLE"
NO_PLATE = "NO_PLATE"
_PLATE_CHARS = re.compile(r"[A-Za-z0-9ĐđÐ .\-]+")
_Z_95 = 1.959963984540054


def wilson_interval(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for `k` successes out of `n` trials (`n > 0`)."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"Need 0 <= k <= n and n > 0, got k={k}, n={n}")
    p = k / n
    z2 = _Z_95 * _Z_95
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = _Z_95 * math.sqrt(p * (1.0 - p) / n + z2 / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _ratio(k: int, n: int) -> dict[str, Any]:
    if n == 0:
        return {"k": k, "n": n, "value": None, "ci95": None}
    lo, hi = wilson_interval(k, n)
    return {"k": k, "n": n, "value": round(k / n, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def _read_rows(path: Path, required: set[str]) -> dict[tuple[str, str], dict[str, str]]:
    # utf-8-sig: spreadsheet apps commonly add a BOM when the labeler saves the sheet.
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        rows: dict[tuple[str, str], dict[str, str]] = {}
        for row in reader:
            key = (row["clip_id"], row["track_id"])
            if key in rows:
                raise ValueError(f"{path}: duplicate row for {key[0]} track {key[1]}")
            rows[key] = row
    return rows


def _metrics(items: Sequence[tuple[str, bool, str]]) -> dict[str, Any]:
    """`items` holds `(label, confirmed, normalized prediction)` for labeled tracks."""
    readable = [(gt, conf, pred) for gt, conf, pred in items if gt not in {UNREADABLE, NO_PLATE}]
    correct = sum(conf and pred == gt for gt, conf, pred in readable)
    confirmed_readable = sum(conf for _, conf, _ in readable)
    confirmed_no_plate = sum(conf for gt, conf, _ in items if gt == NO_PLATE)
    return {
        "track_recall": _ratio(confirmed_readable, len(readable)),
        "precision": _ratio(correct, confirmed_readable + confirmed_no_plate),
        "exact_match": _ratio(correct, len(readable)),
        "confirmed_on_unreadable": sum(conf for gt, conf, _ in items if gt == UNREADABLE),
    }


def score(
    labels_csv: Path, predictions_csv: Path, *, allow_partial: bool = False
) -> dict[str, Any]:
    labels = _read_rows(labels_csv, {"clip_id", "track_id", "gt_plate"})
    preds = _read_rows(predictions_csv, {"clip_id", "track_id", "lpr_status", "pred_plate"})
    if labels.keys() != preds.keys():
        raise ValueError(
            f"{labels_csv} and {predictions_csv} do not cover the same tracks "
            f"({len(labels.keys() - preds.keys())} only in labels, "
            f"{len(preds.keys() - labels.keys())} only in predictions)"
        )

    by_clip: dict[str, list[tuple[str, bool, str]]] = {}
    counts = {"total": len(labels), "readable": 0, "unreadable": 0, "no_plate": 0, "unlabeled": 0}
    for (clip_id, track_id), row in labels.items():
        raw = (row["gt_plate"] or "").strip()
        if not raw:
            counts["unlabeled"] += 1
            continue
        if raw.upper() in {UNREADABLE, NO_PLATE}:
            gt = raw.upper()
            counts["unreadable" if gt == UNREADABLE else "no_plate"] += 1
        else:
            gt = normalize_plate_text(raw)
            if not _PLATE_CHARS.fullmatch(raw) or not any(c.isdigit() for c in gt):
                raise ValueError(
                    f"{clip_id} track {track_id}: gt_plate {raw!r} is not a plate string, "
                    f"{UNREADABLE} or {NO_PLATE}"
                )
            counts["readable"] += 1
        pred = preds[(clip_id, track_id)]
        by_clip.setdefault(clip_id, []).append(
            (gt, pred["lpr_status"] == "CONFIRMED", normalize_plate_text(pred["pred_plate"] or ""))
        )

    if counts["unlabeled"] and not allow_partial:
        raise ValueError(
            f"{counts['unlabeled']} row(s) have no gt_plate. Finish labeling, or pass "
            "--allow-partial to score the labeled subset (it may be a biased subset)."
        )
    return {
        "rows": counts,
        "partial": bool(counts["unlabeled"]),
        "interval": "95% Wilson score, tracks treated as independent",
        "overall": _metrics([item for items in by_clip.values() for item in items]),
        "per_clip": {clip: _metrics(items) for clip, items in sorted(by_clip.items())},
    }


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
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--labels", type=Path, required=True, help="Human-filled labels.csv")
    parser.add_argument(
        "--predictions", type=Path, default=None, help="Default: predictions.csv next to --labels"
    )
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args(argv)
    if args.out_json.exists():
        parser.error(f"{args.out_json} exists; choose a new artifact path")

    predictions = args.predictions or args.labels.parent / "predictions.csv"
    try:
        scored = score(args.labels, predictions, allow_partial=args.allow_partial)
    except ValueError as exc:
        parser.error(str(exc))
    meta_path = args.labels.parent / "pack_meta.json"
    report = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "labels_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        "predictions_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
        "pack": json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None,
        **scored,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
