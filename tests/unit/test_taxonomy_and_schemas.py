"""Unit tests for ErrorCode, canonical taxonomy, and strict Pydantic schemas."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES, COCO_TO_CANONICAL, map_coco_class
from traffic_vn.errors import ERROR_META, AppError, ErrorCode
from traffic_vn.schemas import (
    ClipManifestItem,
    DatasetAuditReport,
    Detection,
    LprCropSample,
    PlateCornerSample,
    ProxyMetricsReport,
    TrackState,
)


def test_error_registry_covers_all_codes() -> None:
    for code in ErrorCode:
        assert code in ERROR_META
    err = AppError(ErrorCode.CV_DATA_001, "leak detected", {"split": "val"})
    assert "[CV_DATA_001]" in str(err)
    assert err.meta.severity == "P1"


def test_taxonomy_coco_mapping() -> None:
    assert len(CANONICAL_CLASSES) == 6
    assert map_coco_class(3) == 0  # motorcycle -> motorbike
    assert map_coco_class(2) == 1  # car -> car
    assert map_coco_class(5) == 2  # bus -> bus
    assert map_coco_class(7) == 3  # truck -> truck
    assert map_coco_class(1) == 4  # bicycle -> bicycle
    assert map_coco_class(0) == 5  # person -> person
    assert map_coco_class(99) is None
    assert set(COCO_TO_CANONICAL.values()) == set(CANONICAL_CLASSES.keys())


def test_detection_schema_enforces_geometry_class_and_extra_forbid() -> None:
    det = Detection(
        xyxy=(10.0, 20.0, 50.0, 80.0),
        conf=0.85,
        class_id=0,
        class_name="motorbike",
    )
    assert det.class_id == 0

    with pytest.raises(ValidationError):
        Detection(
            xyxy=(10.0, 20.0, 50.0, 80.0),
            conf=0.85,
            class_id=0,
            class_name="motorbike",
            unexpected="boom",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        Detection(xyxy=(50.0, 20.0, 10.0, 80.0), conf=0.85, class_id=0, class_name="motorbike")

    with pytest.raises(ValidationError):
        Detection(xyxy=(math.nan, 20.0, 50.0, 80.0), conf=0.85, class_id=0, class_name="motorbike")

    with pytest.raises(ValidationError):
        Detection(xyxy=(10.0, 20.0, 50.0, 80.0), conf=0.85, class_id=9, class_name="motorbike")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Detection(xyxy=(10.0, 20.0, 50.0, 80.0), conf=0.85, class_id=0, class_name="car")


def test_other_schemas_validate_cleanly() -> None:
    trk = TrackState(
        track_id=1,
        frame_idx=0,
        ts_ms=0,
        xyxy=(1.0, 2.0, 10.0, 20.0),
        conf=0.7,
        class_id=1,
        age_frames=1,
        time_since_update=0,
    )
    assert trk.track_id == 1

    plate = PlateCornerSample(
        image_relpath="images/train/001.jpg",
        split="train",
        plate_class="LpV",
        bbox_xywh_norm=(0.5, 0.5, 0.2, 0.15),
        corners_norm=((0.4, 0.425), (0.6, 0.425), (0.6, 0.575), (0.4, 0.575)),
        phash="0123456789abcdef",
    )
    assert plate.plate_class == "LpV"

    lpr = LprCropSample(
        image_relpath="train/a.png",
        split="train",
        plate_text_raw="59A-123.45",
        plate_text_norm="59A12345",
        is_valid_vn_regex=True,
        estimated_lines=1,
        aspect_ratio=3.1,
        sha256="a" * 64,
        phash16="0" * 64,
        dhash16="0" * 64,
    )
    assert lpr.is_valid_vn_regex

    clip = ClipManifestItem(
        clip_id="vid1908_0578_val_01",
        source_folder="VID_1908",
        source_file_id="1TW7ZnmMuHx2syMIKGz9DUy_tfuKW4Gn9",
        source_filename="HD_1.920 x 1.080_IMG_0578.MOV",
        session_id="vid1908_img0578",
        split="val",
        start_sec=0.0,
        duration_sec=60.0,
        fps=30.0,
        width=1920,
        height=1080,
        sha256="b" * 64,
    )
    assert clip.width == 1920

    audit = DatasetAuditReport(
        dataset_name="lpd",
        git_sha="abc1234",
        created_at_iso="2026-12-10T00:00:00Z",
        split_counts={"train": 10, "val": 5},
        rejected_counts={"non_convex_polygon": 1},
    )
    assert audit.schema_version == "1.0"

    proxy = ProxyMetricsReport(
        git_sha="abc1234",
        created_at_iso="2026-12-10T00:00:00Z",
        runs={},
    )
    assert proxy.lpr_regex_valid_rate is None
    assert proxy.speed_plausibility is None
