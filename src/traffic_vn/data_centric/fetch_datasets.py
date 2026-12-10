"""Orchestrate M1 dataset downloads, clip slicing, preparation, and QA verification."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from traffic_vn.data_centric.drive_ingest import download_drive_file, slice_clip
from traffic_vn.data_centric.kaggle_ingest import download_kaggle_dataset
from traffic_vn.data_centric.lpd_prepare import prepare_lpd_dataset
from traffic_vn.data_centric.lpr_prepare import prepare_lpr_dataset
from traffic_vn.data_centric.qa_gate import run_qa_gate
from traffic_vn.logging_utils import get_logger


def run_m1_fetch(config_path: Path, *, force: bool = False) -> dict[str, Any]:
    """Download locked M1 Drive & Kaggle datasets, prepare splits, and verify QA gate."""
    logger = get_logger("fetch_datasets")
    cfg = dict(yaml.safe_load(config_path.read_text(encoding="utf-8")) or {})

    drive_cfg = cfg["drive"]
    folder_name = str(drive_cfg["folder_name"])
    min_gap_sec = float(drive_cfg.get("min_gap_sec", 600.0))

    raw_drive_dir = Path("data/raw/drive") / folder_name
    clips_dir = Path("data/prepared/vn_clips")
    clips_dir.mkdir(parents=True, exist_ok=True)

    clip_manifest: list[dict[str, Any]] = []
    for item in drive_cfg["clips"]:
        src_name = str(item["source_filename"])
        file_id = str(item["source_file_id"])
        raw_video = raw_drive_dir / src_name
        logger.info(f"Downloading Drive video {src_name} ({file_id})")
        download_drive_file(file_id, raw_video, force=force)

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
        clip_manifest.append(manifest_item.model_dump(mode="json"))

    clips_manifest_path = clips_dir / "manifest.json"
    clips_manifest_path.write_text(json.dumps(clip_manifest, indent=2), encoding="utf-8")

    kaggle_cfg = cfg["kaggle"]
    lpd_cfg = kaggle_cfg["lpd"]
    lpd_raw = Path(lpd_cfg["raw_dir"])
    lpd_prep = Path(lpd_cfg["prepared_dir"])
    logger.info(f"Fetching Kaggle LPD {lpd_cfg['slug']}")
    download_kaggle_dataset(str(lpd_cfg["slug"]), lpd_raw, force=force)
    lpd_report = prepare_lpd_dataset(lpd_raw, lpd_prep)

    lpr_cfg = kaggle_cfg["lpr"]
    lpr_raw = Path(lpr_cfg["raw_dir"])
    lpr_prep = Path(lpr_cfg["prepared_dir"])
    logger.info(f"Fetching Kaggle LPR {lpr_cfg['slug']}")
    download_kaggle_dataset(str(lpr_cfg["slug"]), lpr_raw, force=force)
    lpr_report = prepare_lpr_dataset(lpr_raw, lpr_prep)

    qa_summary = run_qa_gate(
        lpd_dir=lpd_prep,
        lpr_dir=lpr_prep,
        clips_manifest=clips_manifest_path,
        min_gap_sec=min_gap_sec,
    )
    return {
        "clips": len(clip_manifest),
        "lpd_splits": lpd_report.split_counts,
        "lpr_splits": lpr_report.split_counts,
        "qa_summary": qa_summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and prepare M1 datasets.")
    parser.add_argument("--profile", choices=["m1-smoke"], default="m1-smoke")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/datasets/m1_sources.yaml"),
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    result = run_m1_fetch(args.config, force=args.force)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
