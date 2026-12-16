"""Build a human labeling pack for end-to-end license plate accuracy on the val/test VN clips.

Runs the edge pipeline over each clip with synchronous LPR and writes, under `--out-dir`:

- `crops/<clip_id>/t<track>_vehicle.jpg` (and `_plate.jpg` when LPD finds a plate in it)
- `labels.csv`: one row per vehicle track with an empty `gt_plate` column, for a human to fill
- `predictions.csv`: what the pipeline output per track; do not open it while labeling
- `INSTRUCTIONS.txt`: what the labeler has to do
- `pack_meta.json`: git SHA, profile, clip list, and per-clip counts of excluded tracks

By default every vehicle track gets a row, however short, including tracks on which LPR never
fired: dropping short tracks would hide false plates confirmed on them (inflating precision), and
dropping LPR-less tracks would inflate recall. `--min-frames` above 1 excludes short tracks and
`pack_meta.json` records how many, and how many of those were confirmed.

Fill `gt_plate` with the plate as read from the images (separators optional), `UNREADABLE` if a
plate is there but cannot be read, or `NO_PLATE` if the track has no plate or is not a vehicle.
`plate_crop` was cut out by the pipeline's own LPD model, so check it against `vehicle_crop` first:
it can show another vehicle's plate or something that is not a plate. Then score with
`python -m eval.bench_lpr_e2e`. The pack contains real plates: keep it out of git (the default
output directory is under the gitignored `data/`).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from traffic_vn.runtime.backends import load_edge_profile  # noqa: E402
from traffic_vn.runtime.ingest import create_video_source  # noqa: E402
from traffic_vn.runtime.pipeline import EdgeTrafficPipeline  # noqa: E402
from traffic_vn.schemas import (  # noqa: E402
    ClipManifestItem,
    EdgeProfileConfig,
    TrackPlateState,
    TrackState,
)

# motorbike, car, bus, truck: the classes the LPR trigger is allowed to fire on
_PLATE_BEARING_CLASS_IDS = frozenset({0, 1, 2, 3})

_INSTRUCTIONS = """\
Fill the gt_plate column of labels.csv. One row is one vehicle track. Do not open predictions.csv
until you are done, and do not copy anything from model output.

For each row, write exactly one of:
  the plate as you read it   e.g. 51F-123.45 (case, spaces, dots and dashes are ignored)
  UNREADABLE                 this vehicle has a plate, but you cannot read it from the images
  NO_PLATE                   no plate on this vehicle, or the track is not a vehicle

vehicle_crop is the largest detected box of the track; label what belongs to that vehicle.
plate_crop, when present, was selected by the pipeline's own LPD model. It is a zoom aid and part
of the system under test, so check it against vehicle_crop before reading it: it can show a
neighbouring vehicle's plate or something that is not a plate. An empty plate_crop does not mean
NO_PLATE.
"""

PlateCropper = Callable[[np.ndarray], np.ndarray | None]


@dataclass(slots=True)
class CollectedTrack:
    track_id: int
    class_id: int
    n_frames: int
    best_frame: int
    best_area: int
    crop: np.ndarray
    lpr_status: str = "NONE"
    pred_plate: str = ""


class TrackCollector:
    """Accumulates the largest detected crop and the final LPR outcome of each vehicle track."""

    def __init__(self, *, min_frames: int = 1) -> None:
        self._min_frames = int(min_frames)
        self._tracks: dict[int, CollectedTrack] = {}
        self._non_plate_class_tids: set[int] = set()
        self._confirmed_tids: set[int] = set()

    def observe(
        self,
        frame_bgr: np.ndarray,
        tracks: Sequence[TrackState],
        plate_states: Mapping[int, TrackPlateState],
        frame_idx: int,
    ) -> None:
        img_h, img_w = frame_bgr.shape[:2]
        for tr in tracks:
            if tr.time_since_update > 0:
                continue
            if tr.class_id not in _PLATE_BEARING_CLASS_IDS:
                self._non_plate_class_tids.add(int(tr.track_id))
                continue
            x1, y1 = max(0, int(tr.xyxy[0])), max(0, int(tr.xyxy[1]))
            x2, y2 = min(img_w, int(tr.xyxy[2])), min(img_h, int(tr.xyxy[3]))
            if x2 <= x1 or y2 <= y1:
                continue
            area = (x2 - x1) * (y2 - y1)
            tid = int(tr.track_id)
            seen = self._tracks.get(tid)
            if seen is None:
                self._tracks[tid] = CollectedTrack(
                    track_id=tid,
                    class_id=int(tr.class_id),
                    n_frames=1,
                    best_frame=int(frame_idx),
                    best_area=area,
                    crop=frame_bgr[y1:y2, x1:x2].copy(),
                )
                continue
            seen.n_frames += 1
            if area > seen.best_area:
                seen.best_area = area
                seen.best_frame = int(frame_idx)
                seen.class_id = int(tr.class_id)
                seen.crop = frame_bgr[y1:y2, x1:x2].copy()

        for raw_tid, state in plate_states.items():
            if state.status == "CONFIRMED":
                self._confirmed_tids.add(int(raw_tid))
            seen = self._tracks.get(int(raw_tid))
            # CONFIRMED is sticky, matching how the pipeline counts confirmed tracks.
            if seen is None or seen.lpr_status == "CONFIRMED" and state.status != "CONFIRMED":
                continue
            seen.lpr_status = state.status
            seen.pred_plate = (state.plate_text or "") if state.status == "CONFIRMED" else ""

    def finalize(self) -> list[CollectedTrack]:
        return [t for _, t in sorted(self._tracks.items()) if t.n_frames >= self._min_frames]

    def exclusions(self) -> dict[str, int]:
        """Counts of tracks the pipeline produced that get no row in the labeling sheet."""
        short = {tid for tid, t in self._tracks.items() if t.n_frames < self._min_frames}
        return {
            "short_tracks": len(short),
            "short_tracks_confirmed": len(short & self._confirmed_tids),
            "non_plate_class_tracks": len(self._non_plate_class_tids - self._tracks.keys()),
            "confirmed_without_vehicle_crop": len(self._confirmed_tids - self._tracks.keys()),
        }


def write_pack(
    out_dir: Path,
    tracks_by_clip: Mapping[str, Sequence[CollectedTrack]],
    *,
    meta: Mapping[str, Any],
    plate_cropper: PlateCropper | None,
) -> None:
    labels_path = out_dir / "labels.csv"
    if labels_path.exists():
        raise FileExistsError(f"{labels_path} exists and may hold human labels; use a new out dir")

    label_rows: list[list[str]] = []
    pred_rows: list[list[str]] = []
    for clip_id, tracks in tracks_by_clip.items():
        crop_dir = out_dir / "crops" / clip_id
        crop_dir.mkdir(parents=True, exist_ok=True)
        for tr in tracks:
            stem = f"t{tr.track_id:05d}"
            vehicle_rel = f"crops/{clip_id}/{stem}_vehicle.jpg"
            if not cv2.imwrite(str(out_dir / vehicle_rel), tr.crop):
                raise OSError(f"Failed writing {out_dir / vehicle_rel}")
            plate_rel = ""
            plate = plate_cropper(tr.crop) if plate_cropper is not None else None
            if plate is not None:
                plate_rel = f"crops/{clip_id}/{stem}_plate.jpg"
                if not cv2.imwrite(str(out_dir / plate_rel), plate):
                    raise OSError(f"Failed writing {out_dir / plate_rel}")
            label_rows.append([clip_id, str(tr.track_id), vehicle_rel, plate_rel, ""])
            pred_rows.append([clip_id, str(tr.track_id), tr.lpr_status, tr.pred_plate])

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        out_dir / "predictions.csv", ["clip_id", "track_id", "lpr_status", "pred_plate"], pred_rows
    )
    (out_dir / "INSTRUCTIONS.txt").write_text(_INSTRUCTIONS, encoding="utf-8")
    (out_dir / "pack_meta.json").write_text(
        json.dumps(dict(meta), indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(
        labels_path, ["clip_id", "track_id", "vehicle_crop", "plate_crop", "gt_plate"], label_rows
    )


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


class _CascadeTap:
    """Forwards to the pipeline's LprCascade and keeps the tracks and states of the last call."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.tracks: list[TrackState] = []
        self.states: dict[int, TrackPlateState] = {}

    def process_frame(
        self, frame_bgr: np.ndarray, tracks: Sequence[TrackState], frame_idx: int
    ) -> dict[int, TrackPlateState]:
        self.tracks = list(tracks)
        self.states = dict(self._inner.process_frame(frame_bgr, tracks, frame_idx=frame_idx))
        return self.states

    def prune_stale_tracks(
        self, active_track_ids: set[int], *, frame_idx: int
    ) -> dict[int, TrackPlateState]:
        self.tracks = []
        self.states = dict(self._inner.prune_stale_tracks(active_track_ids, frame_idx=frame_idx))
        return self.states

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _collect_clip(
    profile: EdgeProfileConfig,
    clip_path: Path,
    *,
    min_frames: int,
    max_frames: int | None,
) -> tuple[TrackCollector, PlateCropper]:
    collector = TrackCollector(min_frames=min_frames)
    src = create_video_source(
        clip_path,
        ingest_kind=profile.ingest_kind,
        target_width=profile.target_width,
        target_height=profile.target_height,
    )
    try:
        pipe = EdgeTrafficPipeline(
            profile, frame_width=src.width, frame_height=src.height, effective_fps=src.fps
        )
        if pipe.lpr_cascade is None or pipe.lpd is None:
            raise SystemExit("The profile must have enable_lpr: true")
        tap = _CascadeTap(pipe.lpr_cascade)
        pipe.lpr_cascade = tap  # type: ignore[assignment]
        try:
            for vf in src:
                if max_frames is not None and vf.frame_idx >= max_frames:
                    break
                pipe.process_frame(vf.frame_bgr, frame_idx=vf.frame_idx, ts_ms=vf.ts_ms)
                collector.observe(vf.frame_bgr, tap.tracks, tap.states, vf.frame_idx)
                tap.tracks = []
        finally:
            pipe.close()
    finally:
        src.close()

    lpd = pipe.lpd

    def crop_plate(vehicle_bgr: np.ndarray) -> np.ndarray | None:
        plates = lpd.predict(vehicle_bgr)
        if not plates:
            return None
        # Native resolution with some margin; the OCR's 160x40 warp is too small to label from.
        img_h, img_w = vehicle_bgr.shape[:2]
        x1, y1, x2, y2 = plates[0].xyxy
        mx, my = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
        x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
        x2, y2 = min(img_w, int(x2 + mx)), min(img_h, int(y2 + my))
        return vehicle_bgr[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else None

    return collector, crop_plate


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
    parser.add_argument("--profile", type=Path, default=Path("configs/edge_nano_gpu.yaml"))
    parser.add_argument(
        "--clips-manifest", type=Path, default=Path("data/prepared/vn_clips/manifest.json")
    )
    parser.add_argument("--camera-config-dir", type=Path, default=Path("configs/cameras"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/labeling/lpr_e2e"))
    parser.add_argument("--min-frames", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None, help="Per clip; default: all")
    args = parser.parse_args(argv)
    if (args.out_dir / "labels.csv").exists():
        parser.error(f"{args.out_dir}/labels.csv exists and may hold human labels")

    base = load_edge_profile(args.profile)
    clips = [
        item
        for item in (
            ClipManifestItem.model_validate(raw)
            for raw in json.loads(args.clips_manifest.read_text(encoding="utf-8"))
        )
        if item.split in {"val", "test"}
    ]

    tracks_by_clip: dict[str, list[CollectedTrack]] = {}
    exclusions_by_clip: dict[str, dict[str, int]] = {}
    cropper: PlateCropper | None = None
    with tempfile.TemporaryDirectory(prefix="lpr_e2e_pack_") as tmp:
        for clip in clips:
            camera_prefix = "_".join(clip.clip_id.split("_")[:2])
            profile = base.model_copy(
                update={
                    "async_lpr": False,
                    "rerun_rrd_path": None,
                    "db_path": str(Path(tmp) / f"{clip.clip_id}.db"),
                    "camera_config_path": str(args.camera_config_dir / f"{camera_prefix}.yaml"),
                }
            )
            collector, cropper = _collect_clip(
                profile,
                args.clips_manifest.parent / f"{clip.clip_id}.mp4",
                min_frames=args.min_frames,
                max_frames=args.max_frames,
            )
            tracks = collector.finalize()
            tracks_by_clip[clip.clip_id] = tracks
            exclusions_by_clip[clip.clip_id] = collector.exclusions()
            print(f"{clip.clip_id}: {len(tracks)} vehicle tracks", flush=True)

    write_pack(
        args.out_dir,
        tracks_by_clip,
        meta={
            "git_sha": _git_sha(),
            "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "profile": str(args.profile),
            "backend": base.backend,
            "ocr_decoder": base.ocr_decoder,
            "async_lpr": False,
            "min_frames": args.min_frames,
            "max_frames": args.max_frames,
            "clips": {c: len(t) for c, t in tracks_by_clip.items()},
            "exclusions": exclusions_by_clip,
        },
        plate_cropper=cropper,
    )
    print(f"wrote {args.out_dir}/labels.csv; fill gt_plate, then run eval.bench_lpr_e2e")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
