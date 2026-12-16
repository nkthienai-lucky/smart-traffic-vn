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
FinitePositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
FiniteNonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
Point2D = tuple[FiniteFloat, FiniteFloat]

CornerPair = tuple[NormalizedCoord, NormalizedCoord]
Corners4 = tuple[CornerPair, CornerPair, CornerPair, CornerPair]
PixelCornerPair = tuple[FiniteFloat, FiniteFloat]
PixelCorners4 = tuple[PixelCornerPair, PixelCornerPair, PixelCornerPair, PixelCornerPair]
PlateClass = Literal["LpD", "LpV"]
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
    hits: NonNegativeInt | None = None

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
    optimizer: str = "SGD"
    close_mosaic: NonNegativeInt = 10
    lr0: PositiveFloat = 0.005
    cos_lr: bool = False
    mosaic: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)] = 1.0
    copy_paste: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)] = 0.0
    mixup: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)] = 0.0
    patience: PositiveInt = 100
    export_imgsz_hw: tuple[PositiveInt, PositiveInt] | None = None
    dynamic_export: bool = False
    seed: NonNegativeInt = 42
    device: str = "0"
    workers: NonNegativeInt = 4
    project: str = "runs/m2_vehicle_ft"
    name: str = "yolo11n_vn_e1"
    out_pt: str = "models/yolo11n_vn_e1.pt"
    out_onnx: str = "models/yolo11n_vn_e1.onnx"


class PerspectiveTrackerConfig(_StrictModel):
    """Configuration for Perspective-Aware C-BIoU + NSA Kalman tracker."""

    high_conf: ConfScore = 0.45
    conf_low: ConfScore = 0.16
    activation_thres: ConfScore = 0.55
    min_consecutive_frames: PositiveInt = 3
    instant_confirm_conf: ConfScore = 0.90
    fast_confirm_conf: ConfScore = 0.60
    tentative_max_miss: NonNegativeInt = 1
    stage3_max_tsu: PositiveInt = 5
    ocm_weight: NonNegativeFloat = 0.18
    lost_vel_damping: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.90
    enable_oru: bool = True
    lost_track_buffer_sec: PositiveFloat = 2.0
    effective_fps: PositiveFloat = 30.0
    beta_1: NonNegativeFloat = 0.15
    b_base: NonNegativeFloat = 0.35
    min_biou_s1: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.20
    min_biou_s2: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.15
    min_biou_s3: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.20
    cross_class_matching: bool = True
    cross_class_min_biou: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.25
    use_rust_core: bool = True
    size_ratio_max: Annotated[float, Field(ge=1.0, allow_inf_nan=False)] | None = 2.5
    spawn_overlap_iou_max: ConfScore = 0.45
    dup_track_iou_thres: ConfScore = 0.50
    dup_track_nested_iou: ConfScore = 0.35
    dup_track_nested_iomin: ConfScore = 0.85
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


class PlateDetection(_StrictModel):
    """Detected license plate (box + optional 4 CW pixel corners)."""

    xyxy: BBoxXyxy
    conf: ConfScore
    plate_class: PlateClass
    corners_px: PixelCorners4 | None = None

    @model_validator(mode="after")
    def _check_box(self) -> PlateDetection:
        _validate_xyxy(self.xyxy)
        return self


class OcrReadResult(_StrictModel):
    """Single-frame LPR OCR decode and Vietnamese plate grammar result."""

    raw_text: str
    corrected_text: str
    conf: ConfScore
    is_valid_vn_regex: bool
    char_probs_shape: tuple[NonNegativeInt, NonNegativeInt]


class TrackPlateState(_StrictModel):
    """Per-track temporal voting state for license plate recognition."""

    track_id: NonNegativeInt
    status: Literal["PENDING", "CONFIRMED", "UNCONFIRMED"]
    plate_text: str | None = None
    conf: ConfScore = 0.0
    attempts: NonNegativeInt = 0
    valid_votes: NonNegativeInt = 0
    consensus_ratio: ConfScore = 0.0
    flip_count: NonNegativeInt = 0
    locked: bool = False


class LpdTrainConfig(_StrictModel):
    """Configuration for offline Nano LPD training (4-corner pose or box baseline)."""

    mode: Literal["pose", "box"] = "pose"
    base_weights: str = "models/yolo11n-pose.pt"
    dataset_yaml: str = "data/prepared/lpd/dataset.yaml"
    imgsz: PositiveInt = 416
    epochs: PositiveInt = 80
    batch: PositiveInt = 32
    amp: bool = True
    lr0: PositiveFloat = 0.01
    seed: NonNegativeInt = 42
    device: str = "0"
    workers: NonNegativeInt = 4
    project: str = "runs/m3_lpd"
    name: str = "lpd_pose_4corner"
    out_pt: str = "models/lpd_pose_4corner.pt"
    out_onnx: str = "models/lpd_pose_4corner.onnx"


class OcrTrainConfig(_StrictModel):
    """Configuration for offline NanoPlateCRNN CTC OCR training."""

    dataset_dir: str = "data/prepared/lpr"
    preprocess: Literal["rectify_4corner", "split_2line", "raw_resize"] = "rectify_4corner"
    arch: Literal["v1", "v2"] = "v1"
    lpd_onnx: str = "models/lpd_pose_4corner.onnx"
    out_w: PositiveInt = 160
    out_h: PositiveInt = 40
    epochs: PositiveInt = 90
    batch: PositiveInt = 64
    lr0: PositiveFloat = 0.0025
    weight_decay: NonNegativeFloat = 0.0001
    synth_pretrain_samples: NonNegativeInt = 0
    synth_pretrain_epochs: NonNegativeInt = 0
    strong_augment: bool = False
    ema_decay: Annotated[float, Field(ge=0.0, lt=1.0, allow_inf_nan=False)] = 0.0
    seed: NonNegativeInt = 42
    device: str = "cuda:0"
    workers: NonNegativeInt = 4
    out_pt: str = "models/lpr_ocr_nano.pt"
    out_onnx: str = "models/lpr_ocr_nano.onnx"


class LprTriggerConfig(_StrictModel):
    """Lazy Best-Zone trigger thresholds avoiding redundant LPD+OCR calls."""

    eligible_class_ids: tuple[CanonicalClassId, ...] = (0, 1, 2, 3)
    roi_x_min: NormalizedCoord = 0.02
    roi_x_max: NormalizedCoord = 0.98
    roi_y_min: NormalizedCoord = 0.40
    roi_y_max: NormalizedCoord = 0.995
    min_moto_w_px: PositiveFloat = 40.0
    min_moto_h_px: PositiveFloat = 52.0
    min_moto_w_frac: Annotated[float, Field(ge=0.0, le=0.5, allow_inf_nan=False)] = 0.022
    min_moto_h_frac: Annotated[float, Field(ge=0.0, le=0.5, allow_inf_nan=False)] = 0.032
    min_four_wheel_w_px: PositiveFloat = 48.0
    min_four_wheel_h_px: PositiveFloat = 36.0
    min_four_wheel_w_frac: Annotated[float, Field(ge=0.0, le=0.5, allow_inf_nan=False)] = 0.045
    min_four_wheel_h_frac: Annotated[float, Field(ge=0.0, le=0.5, allow_inf_nan=False)] = 0.035
    min_crop_sharpness: NonNegativeFloat = 15.0
    cooldown_frames: NonNegativeInt = 2
    max_lpr_attempts: PositiveInt = 7
    max_candidates_per_frame: PositiveInt = 2


class TemporalVotingConfig(_StrictModel):
    """Quality-weighted temporal plate voting & hysteresis lock parameters."""

    min_valid_votes: PositiveInt = 3
    min_lock_weight: PositiveFloat = 1.1
    consensus_min: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.65
    fast_lock_enabled: bool = False
    fast_lock_min_votes: PositiveInt = 2
    fast_lock_min_conf: ConfScore = 0.88
    fast_lock_min_weight: PositiveFloat = 0.60
    fast_lock_consensus_min: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.95
    max_lpr_attempts: PositiveInt = 7
    stale_grace_frames: NonNegativeInt = 60
    crop_pad_frac: Annotated[float, Field(ge=0.0, le=0.35, allow_inf_nan=False)] = 0.08
    min_plate_area_px: PositiveFloat = 64.0


def _polygon_area(points: list[CornerPair]) -> float:
    """Compute unsigned shoelace area for a polygon of normalized coordinates."""
    if len(points) < 3:
        return 0.0
    total = 0.0
    for idx, (x1, y1) in enumerate(points):
        x2, y2 = points[(idx + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) * 0.5


CalibrationMode = Literal["surveyed_ground_truth", "approximate_urban_lane_3_5m", "synthetic_gt"]
SpeedRejectReason = Literal[
    "behind_horizon",
    "outside_roi",
    "far_field_jacobian",
    "coasting",
    "insufficient_window",
    "implausible_speed",
]
ViolationType = Literal["WRONG_WAY", "WRONG_LANE", "ILLEGAL_STOP", "OVERSPEED"]
ViolationFsmState = Literal["IDLE", "SUSPECT", "CONFIRMED", "RESOLVED"]


class HomographyCorrespondence(_StrictModel):
    """Normalized image coordinate to ground-plane metric (meters) correspondence."""

    image_norm: CornerPair
    world_m: Point2D


class CountingLineConfig(_StrictModel):
    """Oriented virtual counting line configuration in normalized image space."""

    line_id: str = Field(min_length=1)
    p1_norm: CornerPair
    p2_norm: CornerPair
    in_label: str = Field(default="in", min_length=1)
    out_label: str = Field(default="out", min_length=1)
    countable_classes: tuple[CanonicalClassId, ...] = Field(default=(0, 1, 2, 3, 4), min_length=1)
    cooldown_sec: FinitePositiveFloat = 3.0
    min_step_px: FiniteNonNegativeFloat = 1.0

    @model_validator(mode="after")
    def _validate_line(self) -> CountingLineConfig:
        if self.p1_norm == self.p2_norm:
            raise ValueError(f"Counting line {self.line_id!r} requires p1_norm != p2_norm")
        if self.in_label == self.out_label:
            raise ValueError(
                f"Counting line {self.line_id!r} requires distinct in_label and out_label"
            )
        return self


class LaneZoneConfig(_StrictModel):
    """Traffic lane polygon and rule constraints in normalized image coordinates."""

    zone_id: str = Field(min_length=1)
    polygon_norm: list[CornerPair] = Field(min_length=3)
    allowed_classes: tuple[CanonicalClassId, ...] = Field(default=(0, 1, 2, 3, 4), min_length=1)
    allowed_direction_world: Point2D | None = None
    speed_limit_kmh: FinitePositiveFloat | None = None

    @model_validator(mode="after")
    def _validate_lane(self) -> LaneZoneConfig:
        if _polygon_area(self.polygon_norm) <= 1e-6:
            raise ValueError(f"LaneZone {self.zone_id!r} polygon has degenerate area <= 1e-6")
        if self.allowed_direction_world is not None:
            dx, dy = self.allowed_direction_world
            if (dx * dx + dy * dy) ** 0.5 <= 1e-6:
                raise ValueError(
                    f"LaneZone {self.zone_id!r} allowed_direction_world must be non-zero"
                )
        return self


class NoStopZoneConfig(_StrictModel):
    """No-stop/no-parking polygon in normalized image coordinates."""

    zone_id: str = Field(min_length=1)
    polygon_norm: list[CornerPair] = Field(min_length=3)
    applicable_classes: tuple[CanonicalClassId, ...] = Field(default=(0, 1, 2, 3), min_length=1)
    dwell_threshold_sec: FinitePositiveFloat = 5.0

    @model_validator(mode="after")
    def _validate_no_stop(self) -> NoStopZoneConfig:
        if _polygon_area(self.polygon_norm) <= 1e-6:
            raise ValueError(f"NoStopZone {self.zone_id!r} polygon has degenerate area <= 1e-6")
        return self


class SpeedConfig(_StrictModel):
    """Sliding-window Homography speed estimation and far-field guard configuration."""

    window_sec: FinitePositiveFloat = 1.2
    min_window_sec: FinitePositiveFloat = 0.4
    min_samples: Annotated[int, Field(ge=2)] = 5
    min_pair_dt_sec: FinitePositiveFloat = 0.20
    max_meters_per_pixel: FinitePositiveFloat = 0.35
    max_plausible_kmh: Annotated[float, Field(gt=0.0, le=160.0, allow_inf_nan=False)] = 140.0

    @model_validator(mode="after")
    def _validate_window_bounds(self) -> SpeedConfig:
        if self.min_window_sec > self.window_sec:
            raise ValueError(
                f"min_window_sec ({self.min_window_sec}) must be <= window_sec ({self.window_sec})"
            )
        if self.min_pair_dt_sec > self.window_sec:
            raise ValueError(
                f"min_pair_dt_sec ({self.min_pair_dt_sec}) must be <= ({self.window_sec})"
            )
        return self


class ViolationRulesConfig(_StrictModel):
    """Anti-False-Alarm Violation FSM thresholds and hysteresis parameters."""

    wrong_way_min_angle_deg: Annotated[float, Field(gt=0.0, le=180.0, allow_inf_nan=False)] = 135.0
    wrong_way_min_frames: PositiveInt = 5
    wrong_way_min_dist_m: FinitePositiveFloat = 2.5
    wrong_way_window_sec: FinitePositiveFloat = 5.0
    wrong_lane_min_sec: FinitePositiveFloat = 1.5
    wrong_lane_min_frames: PositiveInt = 5
    illegal_stop_max_kmh: FiniteNonNegativeFloat = 2.0
    illegal_stop_max_drift_m: FinitePositiveFloat = 1.0
    illegal_stop_min_frames: PositiveInt = 5
    overspeed_tolerance_kmh: FiniteNonNegativeFloat = 5.0
    overspeed_min_frames: PositiveInt = 5
    overspeed_applicable_classes: tuple[CanonicalClassId, ...] = Field(
        default=(0, 1, 2, 3), min_length=1
    )
    lane_applicable_classes: tuple[CanonicalClassId, ...] = Field(
        default=(0, 1, 2, 3, 4), min_length=1
    )
    suspect_grace_misses: NonNegativeInt = 1
    resolve_grace_frames: PositiveInt = 5


class CameraCalibrationConfig(_StrictModel):
    """Full M4 per-camera Homography, speed ROI, counting lines, and violation rules config."""

    camera_id: str = Field(min_length=1)
    calibration_mode: CalibrationMode = "approximate_urban_lane_3_5m"
    reference_width: PositiveInt
    reference_height: PositiveInt
    correspondences: list[HomographyCorrespondence] = Field(min_length=4)
    max_cond_number: FinitePositiveFloat = 1e4
    max_reproj_rmse_m: FinitePositiveFloat = 0.5
    speed_roi_norm: list[CornerPair] = Field(default_factory=list)
    default_speed_limit_kmh: FinitePositiveFloat = 60.0
    track_stale_sec: FinitePositiveFloat = 2.0
    speed: SpeedConfig = Field(default_factory=SpeedConfig)
    violations: ViolationRulesConfig = Field(default_factory=ViolationRulesConfig)
    counting_lines: list[CountingLineConfig] = Field(default_factory=list)
    lane_zones: list[LaneZoneConfig] = Field(default_factory=list)
    no_stop_zones: list[NoStopZoneConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_camera_config(self) -> CameraCalibrationConfig:
        if self.speed_roi_norm:
            if len(self.speed_roi_norm) < 3:
                raise ValueError("speed_roi_norm must be empty or contain at least 3 vertices")
            if _polygon_area(self.speed_roi_norm) <= 1e-6:
                raise ValueError("speed_roi_norm polygon has degenerate area <= 1e-6")

        line_ids = [line.line_id for line in self.counting_lines]
        if len(line_ids) != len(set(line_ids)):
            raise ValueError(f"Duplicate line_id in counting_lines for {self.camera_id!r}")

        lane_ids = [zone.zone_id for zone in self.lane_zones]
        if len(lane_ids) != len(set(lane_ids)):
            raise ValueError(f"Duplicate zone_id in lane_zones for {self.camera_id!r}")

        stop_ids = [zone.zone_id for zone in self.no_stop_zones]
        if len(stop_ids) != len(set(stop_ids)):
            raise ValueError(f"Duplicate zone_id in no_stop_zones for {self.camera_id!r}")
        return self


class SpeedSample(_StrictModel):
    """Per-track Homography speed estimation and far-field guard output."""

    track_id: PositiveInt
    frame_idx: NonNegativeInt
    ts_ms: NonNegativeInt
    world_xy_m: Point2D | None = None
    meters_per_pixel: FiniteNonNegativeFloat | None = None
    in_speed_roi: bool
    speed_kmh: FiniteNonNegativeFloat | None = None
    rejected_reason: SpeedRejectReason | None = None


class FlowCountEvent(_StrictModel):
    """Single directional vehicle line-crossing event."""

    camera_id: str
    line_id: str
    direction: str
    track_id: PositiveInt
    class_id: CanonicalClassId
    class_name: CanonicalClassName
    frame_idx: NonNegativeInt
    ts_ms: NonNegativeInt
    footpoint_px: Point2D


class ViolationEvent(_StrictModel):
    """Confirmed traffic violation event emitted once per FSM confirmation episode."""

    event_id: str
    camera_id: str
    track_id: PositiveInt
    violation_type: ViolationType
    rule_id: str
    class_id: CanonicalClassId
    class_name: CanonicalClassName
    plate_text: str | None = None
    speed_kmh: FiniteNonNegativeFloat | None = None
    world_xy_m: Point2D | None = None
    bbox_xyxy: BBoxXyxy
    frame_idx: NonNegativeInt
    ts_ms: NonNegativeInt
    evidence: dict[str, Any] = Field(default_factory=dict)


class ViolationPlateUpdate(_StrictModel):
    """Late plate attachment update when LPR confirms after a violation already emitted."""

    event_id: str
    camera_id: str
    track_id: PositiveInt
    plate_text: str
    frame_idx: NonNegativeInt
    ts_ms: NonNegativeInt


class AnalyticsFrameResult(_StrictModel):
    """Complete M4 analytics output for a single frame."""

    camera_id: str
    frame_idx: NonNegativeInt
    ts_ms: NonNegativeInt
    speeds: dict[int, SpeedSample]
    new_flow_events: list[FlowCountEvent]
    new_violations: list[ViolationEvent]
    plate_updates: list[ViolationPlateUpdate]
    flow_totals: dict[str, dict[str, dict[str, int]]]
    active_fsm_states: dict[str, ViolationFsmState]


EdgeRuntimeBackend = Literal[
    "onnx_cuda",
    "onnx_cpu",
    "trt_fp16",
    "trt_fp32",
    "trt_int8",
    "openvino_cpu",
]
VideoIngestKind = Literal["opencv", "nvdec", "ffmpeg_cpu", "ffmpeg_vaapi", "ffmpeg_qsv"]


class MotionGateConfig(_StrictModel):
    """Lightweight frame-differencing gate skipping AI detection on static scenes."""

    enabled: bool = True
    downscale_width: Annotated[int, Field(ge=16)] = 160
    downscale_height: Annotated[int, Field(ge=16)] = 90
    pixel_diff_threshold: Annotated[int, Field(ge=1, le=255)] = 18
    min_changed_ratio: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)] = 0.004
    hold_frames: NonNegativeInt = 8
    max_skip_frames: PositiveInt = 15


OcrDecoderKind = Literal["beam", "greedy"]


class EdgeProfileConfig(_StrictModel):
    """Dual-profile Edge deployment configuration (Profile A GPU vs Profile B CPU/NPU)."""

    profile_name: str = Field(min_length=1)
    backend: EdgeRuntimeBackend
    vehicle_backend: EdgeRuntimeBackend | None = None
    lpd_backend: EdgeRuntimeBackend | None = None
    ocr_backend: EdgeRuntimeBackend | None = None
    ingest_kind: VideoIngestKind = "opencv"
    target_width: PositiveInt | None = None
    target_height: PositiveInt | None = None
    detect_stride: PositiveInt = 1
    enable_lpr: bool = True
    async_lpr: bool = False
    ocr_decoder: OcrDecoderKind = "beam"
    run_lpr_on_detect_only: bool = True
    lpr_trigger: LprTriggerConfig | None = None
    lpr_voting: TemporalVotingConfig | None = None
    motion_gate: MotionGateConfig = Field(default_factory=MotionGateConfig)
    camera_config_path: str = Field(min_length=1)
    vehicle_model_path: str = Field(min_length=1)
    lpd_model_path: str = Field(min_length=1)
    ocr_model_path: str = Field(min_length=1)
    fallback_fp16_paths: dict[Literal["vehicle", "lpd", "ocr"], str] = Field(default_factory=dict)
    precision_gate_report_path: str | None = None
    db_path: str = Field(default="runs/edge_events.db", min_length=1)
    telemetry_interval_frames: PositiveInt = 15
    rerun_rrd_path: str | None = None
    rerun_image_stride: PositiveInt = 2

    @model_validator(mode="after")
    def _validate_target_dimensions(self) -> EdgeProfileConfig:
        if (self.target_width is None) != (self.target_height is None):
            raise ValueError("target_width and target_height must both be set or both None")
        if self.target_width is not None and self.target_height is not None:
            if (
                self.target_width < self.motion_gate.downscale_width
                or self.target_height < self.motion_gate.downscale_height
            ):
                raise ValueError("target resolution must be >= motion_gate downscale resolution")
            if self.ingest_kind in {"nvdec", "ffmpeg_cpu", "ffmpeg_vaapi", "ffmpeg_qsv"} and (
                self.target_width % 2 != 0 or self.target_height % 2 != 0
            ):
                raise ValueError(
                    f"{self.ingest_kind} target resolution must use even width and height"
                )
        return self


class TelemetrySnapshot(_StrictModel):
    """Periodic live telemetry emitted by EdgeTrafficPipeline and stored in SQLite WAL."""

    ts_iso: str = Field(min_length=1)
    profile_name: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    frame_idx: NonNegativeInt
    detector_runs: NonNegativeInt
    motion_skipped_frames: NonNegativeInt
    effective_fps: FiniteNonNegativeFloat
    latency_p95_ms: FiniteNonNegativeFloat
    active_tracks: NonNegativeInt
    confirmed_plates: NonNegativeInt
    total_violations: NonNegativeInt
    peak_vram_mb: FiniteNonNegativeFloat
    peak_rss_mb: FiniteNonNegativeFloat


class PrecisionGateRecord(_StrictModel):
    """Per-model INT8 vs FP32 precision gate verdict enforcing CV_MODEL_004."""

    stage: Literal["vehicle", "lpd", "ocr"]
    metric_name: str = Field(min_length=1)
    fp32_metric: FiniteFloat
    fp16_metric: FiniteFloat | None = None
    int8_metric: FiniteFloat
    drop: FiniteFloat
    max_allowed_drop: FinitePositiveFloat = 0.015
    passed: bool
    selected_backend: Literal["trt_int8", "trt_fp16"]
    calibration_split: Literal["train"] = "train"
    engine_size_mb: FinitePositiveFloat
    onnx_path: str = Field(min_length=1)
    engine_path: str = Field(min_length=1)


class PrecisionGateReport(_StrictModel):
    """Summary precision gate report across all 3 Nano models."""

    schema_version: str = "1.0"
    git_sha: str = Field(min_length=1)
    created_at_iso: str = Field(min_length=1)
    calibration_split: Literal["train"] = "train"
    records: list[PrecisionGateRecord]
    all_passed: bool


class ReidConfig(_StrictModel):
    """Configuration for All-Nano OSNet-AIN x0.5 Dual-Part Re-ID & Lazy Quality Gate."""

    input_hw: tuple[PositiveInt, PositiveInt] = (256, 192)
    emb_dim: PositiveInt = 512
    max_keyframes_per_track: PositiveInt = 6
    min_area_motorbike_px: FinitePositiveFloat = 600.0
    min_area_vehicle_px: FinitePositiveFloat = 1200.0
    max_occlusion_iou: ConfScore = 0.45
    max_border_truncation: ConfScore = 0.25
    viewpoint_angle_deg: Annotated[float, Field(gt=0.0, le=180.0, allow_inf_nan=False)] = 35.0
    aspect_ratio_shift: FinitePositiveFloat = 0.25
    alt_proto_cos_thres: ConfScore = 0.72
    alt_proto_min_quality: ConfScore = 0.60
    sharpness_ref: FinitePositiveFloat = 180.0


def _default_d_max_nominal() -> dict[CanonicalClassName, FinitePositiveFloat]:
    return {
        "motorbike": 2.2,
        "bicycle": 2.2,
        "person": 2.2,
        "car": 4.5,
        "bus": 7.0,
        "truck": 7.0,
    }


def _default_d_max_occluded() -> dict[CanonicalClassName, FinitePositiveFloat]:
    return {
        "motorbike": 3.5,
        "bicycle": 3.5,
        "person": 3.5,
        "car": 6.5,
        "bus": 9.5,
        "truck": 9.5,
    }


class MtmcConfig(_StrictModel):
    """Configuration for Multi-Modal LPR + Visual Re-ID + ST Graph MTMC association."""

    d_max_nominal_m: dict[CanonicalClassName, FinitePositiveFloat] = Field(
        default_factory=_default_d_max_nominal
    )
    d_max_occluded_m: dict[CanonicalClassName, FinitePositiveFloat] = Field(
        default_factory=_default_d_max_occluded
    )
    window_sec: FinitePositiveFloat = 120.0
    tau_visual: ConfScore = 0.19
    tau_fuzzy_ocr: ConfScore = 0.38
    min_plate_vis_sanity: ConfScore = 0.30
    clone_vis_ceiling: ConfScore = 0.25
    use_rust_gallery: bool = True
    approximate_gallery_search: bool = False
    alpha_qe: FinitePositiveFloat = 3.0
    qe_min_quality: ConfScore = 0.65
    offline_k1: PositiveInt = 20
    offline_k2: PositiveInt = 6
    offline_lambda: ConfScore = 0.30


class GlobalTrackLink(_StrictModel):
    """Cross-camera MTMC assignment link for a local camera tracklet."""

    global_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    track_id: NonNegativeInt
    class_name: CanonicalClassName
    plate_text: str | None = None
    match_tier: Literal["NEW", "TIER1_PLATE", "TIER1_5_FUZZY_OCR", "TIER2_VISUAL_ST"]
    match_cost: FiniteNonNegativeFloat
    visual_sim: Annotated[float, Field(ge=-1.0, le=1.0, allow_inf_nan=False)]
    st_penalty: ConfScore
    first_seen_ms: NonNegativeInt
    last_seen_ms: NonNegativeInt


class PlateAnomalyEvent(_StrictModel):
    """Duplicate-plate clone or physically impossible cross-camera teleportation alert."""

    anomaly_id: str = Field(min_length=1)
    plate_text: str = Field(min_length=1)
    cam_a: str = Field(min_length=1)
    track_a: NonNegativeInt
    cam_b: str = Field(min_length=1)
    track_b: NonNegativeInt
    ts_a_ms: NonNegativeInt
    ts_b_ms: NonNegativeInt
    reason: str = Field(min_length=1)
    visual_sim: Annotated[float, Field(ge=-1.0, le=1.0, allow_inf_nan=False)]


class CameraStreamSpec(_StrictModel):
    """Single camera input binding in a MultiCamProfileConfig."""

    camera_id: str = Field(min_length=1)
    source_uri: str = Field(min_length=1)
    camera_config_path: str = Field(min_length=1)


class CameraTransitionSpec(_StrictModel):
    """Directed cross-camera transit window prior."""

    from_cam: str = Field(min_length=1)
    to_cam: str = Field(min_length=1)
    t_min_ms: NonNegativeInt = 1000
    t_max_ms: PositiveInt = 60000
    mu_ms: PositiveFloat = 10000.0
    sigma_ms: PositiveFloat = 5000.0
    distance_m: NonNegativeFloat = 0.0


class MultiCamProfileConfig(_StrictModel):
    """Multi-camera live MTMC Edge pipeline configuration."""

    profile_name: str = Field(min_length=1)
    backend: EdgeRuntimeBackend = "trt_fp16"
    ingest_kind: VideoIngestKind = "nvdec"
    target_width: PositiveInt | None = None
    target_height: PositiveInt | None = None
    detect_stride: PositiveInt = 1
    motion_gate: MotionGateConfig | None = None
    enable_lpr: bool = True
    async_lpr: bool = True
    ocr_decoder: OcrDecoderKind = "beam"
    enable_reid_mtmc: bool = True
    reid_sync_interval_frames: PositiveInt = 15
    vehicle_backend: EdgeRuntimeBackend | None = None
    lpd_backend: EdgeRuntimeBackend | None = None
    ocr_backend: EdgeRuntimeBackend | None = None
    reid_backend: EdgeRuntimeBackend | None = None
    vehicle_model_path: str = Field(min_length=1)
    lpd_model_path: str = Field(min_length=1)
    ocr_model_path: str = Field(min_length=1)
    reid_model_path: str = Field(min_length=1)
    db_path: str = Field(default="runs/multicam_events.db", min_length=1)
    telemetry_interval_frames: PositiveInt = 15
    lpr_trigger: LprTriggerConfig | None = None
    lpr_voting: TemporalVotingConfig | None = None
    streams: list[CameraStreamSpec] = Field(min_length=1)
    transitions: list[CameraTransitionSpec] = Field(default_factory=list)
    mtmc: MtmcConfig = Field(default_factory=MtmcConfig)
    reid: ReidConfig = Field(default_factory=ReidConfig)

    @model_validator(mode="after")
    def _validate_multicam_profile(self) -> MultiCamProfileConfig:
        if (self.target_width is None) != (self.target_height is None):
            raise ValueError("target_width and target_height must both be set or both None")
        if (
            self.target_width is not None
            and self.target_height is not None
            and self.ingest_kind in {"nvdec", "ffmpeg_cpu", "ffmpeg_vaapi", "ffmpeg_qsv"}
            and (self.target_width % 2 != 0 or self.target_height % 2 != 0)
        ):
            raise ValueError(f"{self.ingest_kind} target resolution must use even width and height")

        seen_cams: set[str] = set()
        for stream in self.streams:
            if stream.camera_id in seen_cams:
                raise ValueError(f"Duplicate camera_id in streams: {stream.camera_id!r}")
            seen_cams.add(stream.camera_id)

        for transition in self.transitions:
            if transition.from_cam not in seen_cams or transition.to_cam not in seen_cams:
                raise ValueError(
                    f"Transition {transition.from_cam!r} -> {transition.to_cam!r} "
                    "references unknown camera_id"
                )
        return self


class CalibrationValidateRequest(_StrictModel):
    """Interactive 4-point ground-plane homography validation payload."""

    image_wh: tuple[PositiveInt, PositiveInt]
    points: list[HomographyCorrespondence] = Field(min_length=4, max_length=128)
    max_meters_per_pixel: FinitePositiveFloat = 0.35
