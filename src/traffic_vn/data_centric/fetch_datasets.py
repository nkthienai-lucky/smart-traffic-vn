"""Orchestrate M1/M2 dataset downloads, clip slicing, preparation, and QA verification."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml

from traffic_vn.data_centric.drive_ingest import download_drive_file, slice_clip
from traffic_vn.data_centric.kaggle_ingest import download_kaggle_dataset
from traffic_vn.data_centric.lpd_prepare import prepare_lpd_dataset
from traffic_vn.data_centric.lpr_prepare import prepare_lpr_dataset
from traffic_vn.data_centric.qa_gate import run_qa_gate
from traffic_vn.logging_utils import get_logger


def _upsert_clip_manifest(
    manifest_path: Path, new_items: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(existing, list):
            for entry in existing:
                if isinstance(entry, dict) and "clip_id" in entry:
                    merged[str(entry["clip_id"])] = entry
    for item in new_items:
        merged[str(item["clip_id"])] = item
    ordered = [merged[k] for k in sorted(merged)]
    manifest_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    return ordered


def _process_drive_clips(
    drive_cfg: dict[str, Any],
    *,
    force: bool = False,
    download_mode: Literal["auto", "http", "gdrive"] = "auto",
    delete_raw_after_slice: bool = False,
) -> list[dict[str, Any]]:
    logger = get_logger("fetch_datasets")
    default_folder = str(drive_cfg.get("folder_name", "VID_2107"))
    clips_dir = Path("data/prepared/vn_clips")
    clips_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in drive_cfg["clips"]:
        grouped[str(item["source_file_id"])].append(item)

    new_manifest_items: list[dict[str, Any]] = []
    for file_id, group_items in grouped.items():
        first = group_items[0]
        folder_name = str(first.get("source_folder", default_folder))
        src_name = str(first["source_filename"])
        raw_video = Path("data/raw/drive") / folder_name / src_name

        # Skip downloading if every target clip already exists and force is False
        all_clips_exist = all(
            (clips_dir / f"{it['clip_id']}.mp4").is_file()
            and (clips_dir / f"{it['clip_id']}.mp4").stat().st_size > 0
            for it in group_items
        )
        if not all_clips_exist or force:
            logger.info(f"Downloading Drive video {src_name} ({file_id}) mode={download_mode}")
            download_drive_file(file_id, raw_video, force=force, download_mode=download_mode)

        for item in group_items:
            clip_id = str(item["clip_id"])
            dst_clip = clips_dir / f"{clip_id}.mp4"
            logger.info(f"Slicing clip {clip_id} -> {dst_clip}")
            manifest_item = slice_clip(
                raw_video,
                dst_clip,
                clip_id=clip_id,
                source_folder=folder_name,
                source_file_id=file_id,
                session_id=str(item["session_id"]),
                split=item["split"],
                start_sec=float(item["start_sec"]),
                duration_sec=float(item["duration_sec"]),
                force=force,
            )
            new_manifest_items.append(manifest_item.model_dump(mode="json"))

        if delete_raw_after_slice and raw_video.is_file():
            logger.info(f"Removing raw video after verified slicing: {raw_video}")
            raw_video.unlink()

    manifest_path = clips_dir / "manifest.json"
    return _upsert_clip_manifest(manifest_path, new_manifest_items)


def run_fetch(
    config_path: Path,
    *,
    profile: Literal["m1-smoke", "m2-corpus", "all"] = "m1-smoke",
    force: bool = False,
    download_mode: Literal["auto", "http", "gdrive"] = "auto",
    delete_raw_after_slice: bool = False,
) -> dict[str, Any]:
    """Download configured Drive & Kaggle datasets, prepare splits, and verify QA gate."""
    logger = get_logger("fetch_datasets")
    cfg = dict(yaml.safe_load(config_path.read_text(encoding="utf-8")) or {})
    drive_cfg = cfg["drive"]
    min_gap_sec = float(drive_cfg.get("min_gap_sec", 600.0))

    all_clips = _process_drive_clips(
        drive_cfg,
        force=force,
        download_mode=download_mode,
        delete_raw_after_slice=delete_raw_after_slice,
    )
    clips_manifest_path = Path("data/prepared/vn_clips/manifest.json")

    result: dict[str, Any] = {"clips": len(all_clips), "profile": profile}
    lpd_default = Path("data/prepared/lpd")
    lpr_default = Path("data/prepared/lpr")
    lpd_prep: Path | None = lpd_default
    lpr_prep: Path | None = lpr_default

    if "kaggle" in cfg and profile in {"m1-smoke", "all"}:
        kaggle_cfg = cfg["kaggle"]
        lpd_cfg = kaggle_cfg["lpd"]
        lpd_raw = Path(lpd_cfg["raw_dir"])
        lpd_out = Path(lpd_cfg["prepared_dir"])
        logger.info(f"Fetching Kaggle LPD {lpd_cfg['slug']}")
        download_kaggle_dataset(str(lpd_cfg["slug"]), lpd_raw, force=force)
        lpd_report = prepare_lpd_dataset(lpd_raw, lpd_out)
        lpd_prep = lpd_out

        lpr_cfg = kaggle_cfg["lpr"]
        lpr_raw = Path(lpr_cfg["raw_dir"])
        lpr_out = Path(lpr_cfg["prepared_dir"])
        logger.info(f"Fetching Kaggle LPR {lpr_cfg['slug']}")
        download_kaggle_dataset(str(lpr_cfg["slug"]), lpr_raw, force=force)
        lpr_report = prepare_lpr_dataset(lpr_raw, lpr_out)
        lpr_prep = lpr_out
        result["lpd_splits"] = lpd_report.split_counts
        result["lpr_splits"] = lpr_report.split_counts
    else:
        if not (lpd_default / "manifest.json").is_file():
            lpd_prep = None
        if not (lpr_default / "manifest.json").is_file():
            lpr_prep = None

    qa_summary = run_qa_gate(
        lpd_dir=lpd_prep,
        lpr_dir=lpr_prep,
        clips_manifest=clips_manifest_path,
        min_gap_sec=min_gap_sec,
    )
    result["qa_summary"] = qa_summary
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and prepare M1/M2 datasets.")
    parser.add_argument("--profile", choices=["m1-smoke", "m2-corpus", "all"], default="m1-smoke")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--download-mode", choices=["auto", "http", "gdrive"], default="auto")
    parser.add_argument("--delete-raw-after-slice", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    cfg_path = args.config
    if cfg_path is None:
        cfg_path = (
            Path("configs/datasets/m2_sources.yaml")
            if args.profile == "m2-corpus"
            else Path("configs/datasets/m1_sources.yaml")
        )

    result = run_fetch(
        cfg_path,
        profile=args.profile,
        force=args.force,
        download_mode=args.download_mode,
        delete_raw_after_slice=args.delete_raw_after_slice,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
