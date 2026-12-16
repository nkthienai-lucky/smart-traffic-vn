"""A/B the OCR CTC decoder (beam-10 vs greedy) end to end on the val/test VN clips.

Reports confirmed-plate counts, cross-decoder agreement and pipeline FPS. There is no plate
ground truth here: agreement says whether the two decoders confirm the same strings, not whether
those strings are correct. Plate strings themselves are never written to the artifact.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from traffic_vn.runtime.backends import load_edge_profile  # noqa: E402
from traffic_vn.runtime.pipeline import run_edge_pipeline_on_source  # noqa: E402
from traffic_vn.runtime.storage import SQLiteEventStore  # noqa: E402
from traffic_vn.schemas import ClipManifestItem, OcrDecoderKind  # noqa: E402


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
    parser.add_argument("--profile", type=Path, default=Path("configs/edge_nano_gpu.yaml"))
    parser.add_argument(
        "--clips-manifest", type=Path, default=Path("data/prepared/vn_clips/manifest.json")
    )
    parser.add_argument("--camera-config-dir", type=Path, default=Path("configs/cameras"))
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--sync-lpr",
        action="store_true",
        help="Run LPR inline. Async LPR drops work depending on timing, which confounds counts.",
    )
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out_json.exists():
        parser.error(f"{args.out_json} exists; choose a new artifact path")

    base = load_edge_profile(args.profile)
    clips = [
        item
        for item in (
            ClipManifestItem.model_validate(raw)
            for raw in json.loads(args.clips_manifest.read_text(encoding="utf-8"))
        )
        if item.split in {"val", "test"}
    ]
    decoders: tuple[OcrDecoderKind, ...] = get_args(OcrDecoderKind)

    clips_out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="ocr_decoder_ab_") as tmp:
        for clip in clips:
            camera_prefix = "_".join(clip.clip_id.split("_")[:2])
            runs: list[dict[str, Any]] = []
            agreement: list[dict[str, int]] = []
            for repeat in range(args.repeats):
                plates: dict[str, Counter[str]] = {}
                order = decoders if repeat % 2 == 0 else decoders[::-1]
                for decoder in order:
                    profile = base.model_copy(
                        update={
                            "ocr_decoder": decoder,
                            "camera_config_path": str(
                                args.camera_config_dir / f"{camera_prefix}.yaml"
                            ),
                            "async_lpr": base.async_lpr and not args.sync_lpr,
                            "rerun_rrd_path": None,
                        }
                    )
                    db_path = Path(tmp) / f"{clip.clip_id}_{decoder}_{repeat}.db"
                    with SQLiteEventStore(db_path) as store:
                        t0 = time.perf_counter()
                        summary = run_edge_pipeline_on_source(
                            profile,
                            args.clips_manifest.parent / f"{clip.clip_id}.mp4",
                            max_frames=args.max_frames,
                            store=store,
                        )
                        wall_sec = time.perf_counter() - t0
                        rows = store.query_plates(limit=100_000)
                    plates[decoder] = Counter(str(row["plate_text"]) for row in rows)
                    runs.append(
                        {
                            "repeat": repeat,
                            "decoder": decoder,
                            "frames": summary["frames"],
                            "effective_fps": summary["effective_fps"],
                            "latency_p95_ms": summary["latency_p95_ms"],
                            "wall_sec_incl_model_load": round(wall_sec, 3),
                            "confirmed_plate_rows": len(rows),
                            "lpr_summary": summary["lpr_summary"],
                        }
                    )
                    print(json.dumps({"clip": clip.clip_id, **runs[-1]}), flush=True)
                agreement.append(
                    {
                        "repeat": repeat,
                        "beam": sum(plates["beam"].values()),
                        "greedy": sum(plates["greedy"].values()),
                        "in_both": sum((plates["beam"] & plates["greedy"]).values()),
                    }
                )
            clips_out[clip.clip_id] = {
                "split": clip.split,
                "runs": runs,
                "plate_agreement": agreement,
            }

    report = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "profile": str(args.profile),
        "backend": base.backend,
        "async_lpr": base.async_lpr and not args.sync_lpr,
        "max_frames_per_clip": args.max_frames,
        "repeats": args.repeats,
        "cpu_count": os.cpu_count(),
        "clips": clips_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
