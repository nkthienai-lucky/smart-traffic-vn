"""Offline fine-tuning of All-Nano Vehicle Detector (E1) with pre-train QA & parity export."""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from traffic_vn.data_centric.qa_gate import verify_vehicle_dataset
from traffic_vn.detectors.budget import check_nano_budget
from traffic_vn.detectors.yolo_adapter import YOLO11nDetector
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import VehicleTrainConfig


def train_vehicle_detector(
    cfg: VehicleTrainConfig,
    *,
    clips_manifest: Path | None = Path("data/prepared/vn_clips/manifest.json"),
    rect: bool | None = None,
    cos_lr: bool | None = None,
    copy_paste: float | None = None,
) -> dict[str, object]:
    """Verify dataset QA, fine-tune YOLO11n on local GPU, and export canonical 6-class ONNX."""
    from ultralytics.models import YOLO

    dataset_yaml_path = Path(cfg.dataset_yaml)
    if not dataset_yaml_path.is_file():
        raise AppError(ErrorCode.CV_DATA_001, f"Missing dataset.yaml: {dataset_yaml_path}")

    verify_vehicle_dataset(dataset_yaml_path, clips_manifest=clips_manifest)

    eff_rect = bool(getattr(cfg, "rect", False)) if rect is None else rect
    eff_cos_lr = cfg.cos_lr if cos_lr is None else cos_lr
    eff_copy_paste = cfg.copy_paste if copy_paste is None else copy_paste

    project_dir = Path(cfg.project).resolve()
    model = YOLO(cfg.base_weights)
    model.train(
        data=str(dataset_yaml_path.resolve()),
        imgsz=cfg.imgsz,
        epochs=cfg.epochs,
        batch=cfg.batch,
        amp=cfg.amp,
        optimizer=cfg.optimizer,
        close_mosaic=cfg.close_mosaic,
        lr0=cfg.lr0,
        cos_lr=eff_cos_lr,
        rect=eff_rect,
        mosaic=cfg.mosaic,
        copy_paste=eff_copy_paste,
        mixup=cfg.mixup,
        patience=cfg.patience,
        seed=cfg.seed,
        device=cfg.device,
        workers=cfg.workers,
        project=str(project_dir),
        name=cfg.name,
        exist_ok=True,
        deterministic=True,
    )

    best_pt = project_dir / cfg.name / "weights" / "best.pt"
    if not best_pt.is_file():
        raise AppError(ErrorCode.CV_MODEL_001, f"Training finished without best.pt at {best_pt}")

    out_pt = Path(cfg.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_pt)

    det = YOLO11nDetector(weights=out_pt, device="cpu", class_mode="canonical")
    export_sz: int | tuple[int, int] = (
        cfg.export_imgsz_hw if cfg.export_imgsz_hw is not None else cfg.imgsz
    )
    out_onnx = det.export_onnx(
        Path(cfg.out_onnx),
        imgsz=export_sz,
        opset=17,
        simplify=True,
        dynamic=cfg.dynamic_export,
    )
    check_nano_budget(det.param_count, out_onnx)

    return {
        "out_pt": str(out_pt),
        "out_onnx": str(out_onnx),
        "param_count": det.param_count,
        "onnx_size_mb": round(out_onnx.stat().st_size / (1024.0 * 1024.0), 4),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11n VN Vehicle Detector (E1).")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train/yolo11n_vn_e1.yaml"),
    )
    parser.add_argument(
        "--rect",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override rectangular training batches.",
    )
    parser.add_argument(
        "--cos-lr",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override cosine LR scheduler.",
    )
    parser.add_argument(
        "--copy-paste",
        type=float,
        default=None,
        help="Override copy-paste augmentation probability.",
    )
    args = parser.parse_args(argv)

    raw_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if not isinstance(raw_cfg, dict):
        raise AppError(ErrorCode.CV_DATA_001, f"Invalid vehicle config YAML: {args.config}")
    extra_kwargs: dict[str, Any] = {}
    if "rect" in raw_cfg and "rect" not in VehicleTrainConfig.model_fields:
        extra_kwargs["rect"] = bool(raw_cfg.pop("rect"))
    if args.rect is not None:
        extra_kwargs["rect"] = bool(args.rect)
    if args.cos_lr is not None:
        extra_kwargs["cos_lr"] = bool(args.cos_lr)
    if args.copy_paste is not None:
        extra_kwargs["copy_paste"] = float(args.copy_paste)
    cfg = VehicleTrainConfig.model_validate(raw_cfg)
    summary = train_vehicle_detector(cfg, **extra_kwargs)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
