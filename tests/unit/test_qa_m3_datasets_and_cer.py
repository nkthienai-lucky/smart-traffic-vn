"""Unit tests for M3 on-disk LPD/LPR QA gates, 2-class AP metrics, and CER calculation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from eval.bench_m3_lpr import compute_cer
from eval.det_metrics import compute_coco_ap
from traffic_vn.data_centric.qa_gate import verify_lpd_dataset, verify_lpr_dataset
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import LprCropSample, PlateCornerSample, PlateDetection


def _write_dummy_img(path: Path, fill: int = 150) -> tuple[str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((64, 64, 3), fill, dtype=np.uint8)
    cv2.imwrite(str(path), img)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return sha, "0f0f0f0f0f0f0f0f"


def test_verify_lpd_and_lpr_datasets_on_disk(tmp_path: Path) -> None:
    lpd_dir = tmp_path / "lpd"
    sha_tr, ph_tr = _write_dummy_img(lpd_dir / "images" / "train" / "a.png", fill=100)
    sha_va, _ = _write_dummy_img(lpd_dir / "images" / "val" / "b.png", fill=200)
    (lpd_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (lpd_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
    pose_line = "1 0.5 0.5 0.4 0.3 0.3 0.35 2 0.7 0.35 2 0.7 0.65 2 0.3 0.65 2\n"
    (lpd_dir / "labels" / "train" / "a.txt").write_text(pose_line, encoding="utf-8")
    (lpd_dir / "labels" / "val" / "b.txt").write_text(pose_line, encoding="utf-8")
    (lpd_dir / "dataset.yaml").write_text(
        yaml.safe_dump({"names": {0: "LpD", 1: "LpV"}}), encoding="utf-8"
    )
    samples = [
        PlateCornerSample(
            image_relpath="images/train/a.png",
            split="train",
            plate_class="LpV",
            bbox_xywh_norm=(0.5, 0.5, 0.4, 0.3),
            corners_norm=((0.3, 0.35), (0.7, 0.35), (0.7, 0.65), (0.3, 0.65)),
            phash=ph_tr,
            sha256=sha_tr,
        ),
        PlateCornerSample(
            image_relpath="images/val/b.png",
            split="val",
            plate_class="LpV",
            bbox_xywh_norm=(0.5, 0.5, 0.4, 0.3),
            corners_norm=((0.3, 0.35), (0.7, 0.35), (0.7, 0.65), (0.3, 0.65)),
            phash="aaaaaaaaaaaaaaaa",
            sha256=sha_va,
        ),
    ]
    (lpd_dir / "manifest.json").write_text(
        json.dumps([s.model_dump(mode="json") for s in samples]), encoding="utf-8"
    )
    assert len(verify_lpd_dataset(lpd_dir)) == 2

    # Missing label triggers CV_DATA_001
    (lpd_dir / "labels" / "val" / "b.txt").unlink()
    with pytest.raises(AppError) as err_lpd:
        verify_lpd_dataset(lpd_dir)
    assert err_lpd.value.code == ErrorCode.CV_DATA_001

    # On-disk LPR dataset check
    lpr_dir = tmp_path / "lpr"
    lpr_sha_t, _ = _write_dummy_img(lpr_dir / "images" / "train" / "t.jpg", fill=120)
    lpr_sha_v, _ = _write_dummy_img(lpr_dir / "images" / "val" / "v.jpg", fill=220)
    lpr_samples = [
        LprCropSample(
            image_relpath="images/train/t.jpg",
            split="train",
            plate_text_raw="30H-123.45",
            plate_text_norm="30H12345",
            is_valid_vn_regex=True,
            estimated_lines=1,
            aspect_ratio=3.0,
            sha256=lpr_sha_t,
            phash16="0" * 64,
            dhash16="0" * 64,
        ),
        LprCropSample(
            image_relpath="images/val/v.jpg",
            split="val",
            plate_text_raw="59X1-23456",
            plate_text_norm="59X123456",
            is_valid_vn_regex=True,
            estimated_lines=2,
            aspect_ratio=1.3,
            sha256=lpr_sha_v,
            phash16="f" * 64,
            dhash16="f" * 64,
        ),
    ]
    (lpr_dir / "manifest.json").write_text(
        json.dumps([s.model_dump(mode="json") for s in lpr_samples]), encoding="utf-8"
    )
    assert len(verify_lpr_dataset(lpr_dir)) == 2


def test_cer_and_2class_lpd_coco_ap() -> None:
    assert compute_cer(["30H12345", "59X1234S"], ["30H12345", "59X12345"]) == pytest.approx(
        1.0 / 16.0
    )
    assert compute_cer(["", "abc"], ["", "abc"]) == 0.0

    gt = [[(1, (10.0, 10.0, 60.0, 50.0))]]
    pred = [[PlateDetection(xyxy=(10.0, 10.0, 60.0, 50.0), conf=0.9, plate_class="LpV")]]
    ap = compute_coco_ap(gt, pred, class_names={0: "LpD", 1: "LpV"})
    assert ap["mAP50"] == pytest.approx(1.0)
