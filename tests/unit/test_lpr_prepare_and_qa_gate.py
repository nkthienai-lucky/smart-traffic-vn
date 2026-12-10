"""Unit tests for LPR preparation, VN regex, multi-hash dedup, and read-only QA gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from traffic_vn.data_centric.lpr_prepare import (
    is_valid_vn_plate,
    normalize_plate_text,
    prepare_lpr_dataset,
)
from traffic_vn.data_centric.qa_gate import (
    verify_clips_manifest,
    verify_lpd_manifest,
    verify_lpr_manifest,
)
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import ClipManifestItem, LprCropSample, PlateCornerSample


def _draw_plate_img(path: Path, text: str, size: tuple[int, int] = (140, 44)) -> None:
    img = Image.new("RGB", size, color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    # Draw distinct pixel patterns per character so pHash16/dHash16 differ realistically
    for idx, ch in enumerate(text):
        x = 6 + idx * 14
        h = (ord(ch) * 17) % 24 + 8
        draw.rectangle((x, 6, x + 10, 6 + h), fill=(20, 20, 20))
    img.save(path)


def test_vn_plate_normalization_and_regex() -> None:
    assert normalize_plate_text(" 59a-123.45 ") == "59A12345"
    assert normalize_plate_text("60MĐ1 01657") == "60MĐ101657"
    assert is_valid_vn_plate("59A12345")
    assert is_valid_vn_plate("29A123456")
    assert is_valid_vn_plate("59AA12345")
    assert is_valid_vn_plate("60MĐ101657")
    assert is_valid_vn_plate("30H12345")
    assert is_valid_vn_plate("BT5581")
    assert not is_valid_vn_plate("INVALID99")
    assert not is_valid_vn_plate("5912345")


def test_prepare_lpr_supports_nested_labels_txt_layout(tmp_path: Path) -> None:
    raw = tmp_path / "raw_lpr_nested"
    ds_root = raw / "lp_ocr_dataset_vi"
    (ds_root / "imgs" / "train").mkdir(parents=True)
    (ds_root / "imgs" / "val").mkdir(parents=True)
    (ds_root / "labels").mkdir(parents=True)

    _draw_plate_img(ds_root / "imgs" / "train" / "car_1.jpg", "51G46455")
    _draw_plate_img(ds_root / "imgs" / "val" / "type3_1.jpg", "60MD101657", size=(96, 72))
    (ds_root / "labels" / "train.txt").write_text(
        "imgs/train/car_1.jpg\t51G 46455\n", encoding="utf-8"
    )
    (ds_root / "labels" / "val.txt").write_text(
        "imgs/val/type3_1.jpg\t60MĐ1 01657\n", encoding="utf-8"
    )

    prep = tmp_path / "prep_nested"
    report = prepare_lpr_dataset(raw, prep)
    assert report.split_counts == {"train": 1, "val": 1}
    assert report.details["vn_regex_valid_rate"] == 1.0


def test_prepare_lpr_preserves_distinct_similar_plates_and_flags_conflict(tmp_path: Path) -> None:
    raw = tmp_path / "raw_lpr"
    (raw / "train").mkdir(parents=True)
    (raw / "val").mkdir(parents=True)

    # Distinct plates differing by 1 character MUST both survive
    _draw_plate_img(raw / "train" / "p1.png", "59A12345")
    _draw_plate_img(raw / "val" / "p2.png", "59A12346")
    _draw_plate_img(raw / "train" / "p3.png", "30H88888", size=(96, 72))  # 2-line aspect

    # Same exact image with conflicting labels -> must be flagged as label_conflict
    dup_img = np.full((44, 140, 3), 120, dtype=np.uint8)
    dup_img[:, :70] = 20
    Image.fromarray(dup_img).save(raw / "train" / "conflict_a.png")
    Image.fromarray(dup_img).save(raw / "train" / "conflict_b.png")

    (raw / "train" / "labels.csv").write_text(
        "filename,text\n"
        "p1.png,59A-123.45\n"
        "p3.png,30H-888.88\n"
        "conflict_a.png,51G-111.11\n"
        "conflict_b.png,51G-222.22\n",
        encoding="utf-8",
    )
    (raw / "val" / "labels.csv").write_text(
        "filename,text\np2.png,59A-123.46\n",
        encoding="utf-8",
    )

    prep = tmp_path / "prep_lpr"
    report = prepare_lpr_dataset(raw, prep)

    assert report.split_counts == {"train": 2, "val": 1}
    assert report.rejected_counts["label_conflict"] == 2
    assert len(report.details["label_conflicts"]) == 1
    assert report.details["line_distribution"]["1_line"] >= 1
    assert report.details["line_distribution"]["2_line"] == 1


def test_qa_gate_raises_cv_data_001_on_empty_leak_or_gap_violation() -> None:
    with pytest.raises(AppError) as empty_err:
        verify_lpd_manifest([])
    assert empty_err.value.code == ErrorCode.CV_DATA_001

    p_train = PlateCornerSample(
        image_relpath="images/train/1.jpg",
        split="train",
        plate_class="LpD",
        bbox_xywh_norm=(0.5, 0.5, 0.2, 0.1),
        corners_norm=((0.4, 0.45), (0.6, 0.45), (0.6, 0.55), (0.4, 0.55)),
        phash="0000000000000000",
        sha256="a" * 64,
    )
    p_val_leak = p_train.model_copy(
        update={"split": "val", "image_relpath": "images/val/1.jpg", "sha256": "b" * 64}
    )
    with pytest.raises(AppError) as lpd_leak:
        verify_lpd_manifest([p_train, p_val_leak])
    assert lpd_leak.value.code == ErrorCode.CV_DATA_001

    lpr_train = LprCropSample(
        image_relpath="images/train/1.png",
        split="train",
        plate_text_raw="59A12345",
        plate_text_norm="59A12345",
        is_valid_vn_regex=True,
        estimated_lines=1,
        aspect_ratio=3.0,
        sha256="c" * 64,
        phash16="0" * 64,
        dhash16="0" * 64,
    )
    lpr_val_leak = lpr_train.model_copy(
        update={"split": "val", "image_relpath": "images/val/1.png"}
    )
    with pytest.raises(AppError) as lpr_leak:
        verify_lpr_manifest([lpr_train, lpr_val_leak])
    assert lpr_leak.value.code == ErrorCode.CV_DATA_001

    clip1 = ClipManifestItem(
        clip_id="c1",
        source_folder="VID_1908",
        source_file_id="f1",
        source_filename="a.mp4",
        session_id="s1",
        split="train",
        start_sec=0.0,
        duration_sec=60.0,
        fps=30.0,
        width=640,
        height=360,
        sha256="1" * 64,
    )
    clip2_bad_gap = clip1.model_copy(
        update={
            "clip_id": "c2",
            "session_id": "s2",
            "split": "val",
            "start_sec": 300.0,  # gap = 300 - 60 = 240s < 600s
        }
    )
    with pytest.raises(AppError) as gap_err:
        verify_clips_manifest([clip1, clip2_bad_gap], min_gap_sec=600.0)
    assert gap_err.value.code == ErrorCode.CV_DATA_001
