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


class MinedFrameItem(_StrictModel):
    """Single mined train/val frame entry tracked in mining_manifest.json."""

    image_relpath: str
    split: Literal["train", "val"]
    clip_id: str
    source_file_id: str
    session_id: str
    frame_idx: NonNegativeInt
    timestamp_sec: NonNegativeFloat
    score: NonNegativeFloat
    sampling_reason: Literal["hard", "uniform"]
    sha256: str
    phash: str


class MinerConfig(_StrictModel):
    """Configuration for HardCaseMiner active learning frame selection."""

    sample_step: PositiveInt = 5
    min_frame_gap: PositiveInt = 15
    phash_min_dist: NonNegativeInt = 3
    alpha_low_conf: NonNegativeFloat = 1.0
    beta_track_break: NonNegativeFloat = 3.0
    gamma_dense_motorbike: NonNegativeFloat = 1.5
    hard_fraction: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)] = 0.70
    max_train_frames: PositiveInt = 1200
    max_val_frames: PositiveInt = 300


class TeacherLabelConfig(_StrictModel):
    """Configuration for offline Teacher pseudo-labeling."""

    weights: str = "models/yolo11l.pt"
    imgsz: PositiveInt = 1280
    conf_thres: ConfScore = 0.35
    iou_thres: ConfScore = 0.60
    min_box_px: PositiveFloat = 8.0
    max_empty_fraction: Annotated[float, Field(ge=0.0, le=0.2, allow_inf_nan=False)] = 0.05
    half: bool = True
    device: str = "cuda:0"


class VehicleTrainConfig(_StrictModel):
    """Configuration for fine-tuning Nano Vehicle Detector (E1)."""

    base_weights: str = "models/yolo11n.pt"
    dataset_yaml: str = "data/prepared/vn_vehicle_ft/dataset.yaml"
    imgsz: PositiveInt = 640
    epochs: PositiveInt = 50
    batch: PositiveInt = 16
    amp: bool = True
    close_mosaic: NonNegativeInt = 10
    lr0: PositiveFloat = 0.005
    seed: NonNegativeInt = 42
    device: str = "0"
    workers: NonNegativeInt = 4
    project: str = "runs/m2_vehicle_ft"
    name: str = "yolo11n_vn_e1"
    out_pt: str = "models/yolo11n_vn_e1.pt"
    out_onnx: str = "models/yolo11n_vn_e1.onnx"


class PerspectiveTrackerConfig(_StrictModel):
    """Configuration for Perspective-Aware C-BIoU + NSA Kalman tracker."""

    high_conf: ConfScore = 0.55
    conf_low: ConfScore = 0.15
    activation_thres: ConfScore = 0.55
    min_consecutive_frames: PositiveInt = 3
    lost_track_buffer_sec: PositiveFloat = 2.0
    effective_fps: PositiveFloat = 30.0
    beta_1: NonNegativeFloat = 0.15
    b_base: NonNegativeFloat = 0.35
    min_biou_s1: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.20
    min_biou_s2: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.15
    min_biou_s3: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.20
    size_ratio_max: Annotated[float, Field(ge=1.0, allow_inf_nan=False)] | None = 2.5
    perspective_enabled: bool = True
    y_horizon: NormalizedCoord = 0.15
    y_near: NormalizedCoord = 0.95
    direction_gate_enabled: bool = True
    min_direction_speed_px: NonNegativeFloat = 2.0
    max_direction_angle_deg: Annotated[float, Field(gt=0.0, le=180.0, allow_inf_nan=False)] = 120.0
    use_nsa_kalman: bool = True
    nsa_alpha_min: PositiveFloat = 0.15
    nsa_alpha_max: PositiveFloat = 4.0
    coasting_velocity_damping: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.5

    @model_validator(mode="after")
    def _check_perspective_bounds(self) -> PerspectiveTrackerConfig:
        if self.y_horizon >= self.y_near:
            raise ValueError(
                f"Requires 0.0 <= y_horizon < y_near <= 1.0, got {self.y_horizon}, {self.y_near}"
            )
        if self.nsa_alpha_max < self.nsa_alpha_min:
            raise ValueError(
                f"nsa_alpha_max ({self.nsa_alpha_max}) must be >= "
                f"nsa_alpha_min ({self.nsa_alpha_min})"
            )
        return self


class TrackerConfig(_StrictModel):
    """Top-level factory configuration selecting baseline, C-BIoU+NSA, or Perspective tracker."""

    kind: Literal["baseline_bytetrack", "cbiou_nsa", "perspective_cbiou_nsa"] = (
        "perspective_cbiou_nsa"
    )
    params: PerspectiveTrackerConfig = Field(default_factory=PerspectiveTrackerConfig)
