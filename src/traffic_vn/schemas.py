"""Strict Pydantic v2 schemas and refinement types for traffic_vn."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES

CanonicalClassId = Literal[0, 1, 2, 3, 4, 5]
CanonicalClassName = Literal["motorbike", "car", "bus", "truck", "bicycle", "person"]
SplitName = Literal["train", "val", "test"]
NormalizedCoord = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
ConfScore = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]

CornerPair = tuple[NormalizedCoord, NormalizedCoord]
Corners4 = tuple[CornerPair, CornerPair, CornerPair, CornerPair]
BBoxXyxy = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
BBoxXywhNorm = tuple[NormalizedCoord, NormalizedCoord, NormalizedCoord, NormalizedCoord]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _validate_xyxy(xyxy: BBoxXyxy) -> None:
    x1, y1, x2, y2 = xyxy
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"Invalid bounding box xyxy={xyxy}: requires x1 < x2 and y1 < y2")


class Detection(_StrictModel):
    """Canonical single-frame object detection."""

    xyxy: BBoxXyxy
    conf: ConfScore
    class_id: CanonicalClassId
    class_name: CanonicalClassName

    @model_validator(mode="after")
    def _check_geometry_and_class(self) -> Detection:
        _validate_xyxy(self.xyxy)
        expected_name = CANONICAL_CLASSES[int(self.class_id)]
        if self.class_name != expected_name:
            raise ValueError(
                f"class_name={self.class_name!r} does not match class_id={self.class_id} "
                f"(expected {expected_name!r})"
            )
        return self


class TrackState(_StrictModel):
    """Single-camera active track state emitted per frame."""

    track_id: PositiveInt
    frame_idx: NonNegativeInt
    ts_ms: NonNegativeInt
    xyxy: BBoxXyxy
    conf: ConfScore
    class_id: CanonicalClassId
    age_frames: NonNegativeInt
    time_since_update: NonNegativeInt

    @model_validator(mode="after")
    def _check_geometry(self) -> TrackState:
        _validate_xyxy(self.xyxy)
        return self


class PlateCornerSample(_StrictModel):
    """Normalized 4-corner LPD sample ready for YOLO-Pose export."""

    image_relpath: str
    split: SplitName
    plate_class: Literal["LpD", "LpV"]
    bbox_xywh_norm: BBoxXywhNorm
    corners_norm: Corners4
    phash: str
    sha256: str = ""


class LprCropSample(_StrictModel):
    """Normalized LPR OCR crop sample with multi-hash deduplication signatures."""

    image_relpath: str
    split: SplitName
    plate_text_raw: str
    plate_text_norm: str
    is_valid_vn_regex: bool
    estimated_lines: Literal[1, 2]
    aspect_ratio: PositiveFloat
    sha256: str
    phash16: str
    dhash16: str


class ClipManifestItem(_StrictModel):
    """Prepared VN traffic video clip metadata tracked across splits."""

    clip_id: str
    source_folder: str
    source_file_id: str
    source_filename: str
    session_id: str
    split: SplitName
    start_sec: NonNegativeFloat
    duration_sec: PositiveFloat
    fps: PositiveFloat
    width: PositiveInt
    height: PositiveInt
    sha256: str


class DatasetAuditReport(_StrictModel):
    """Audit summary emitted by LPD/LPR preparation pipelines."""

    schema_version: str = "1.0"
    dataset_name: str
    git_sha: str
    created_at_iso: str
    split_counts: dict[str, int]
    rejected_counts: dict[str, int] = Field(default_factory=dict)
    details: dict[str, Any] = Field(default_factory=dict)


class ProxyMetricsReport(_StrictModel):
    """VN traffic proxy benchmark report (LPR/Speed nullable in M1)."""

    schema_version: str = "1.0"
    git_sha: str
    created_at_iso: str
    runs: dict[str, dict[str, Any]]
    lpr_regex_valid_rate: float | None = None
    lpr_consensus_flip_rate: float | None = None
    speed_plausibility: dict[str, Any] | None = None
