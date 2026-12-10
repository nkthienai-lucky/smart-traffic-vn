"""Offline fine-tuning of All-Nano Vehicle Detector (E1) with pre-train QA & parity export."""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import yaml

from traffic_vn.data_centric.qa_gate import verify_vehicle_ft_dataset
from traffic_vn.detectors.budget import check_nano_budget
from traffic_vn.detectors.yolo_adapter import YOLO11nDetector
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import VehicleTrainConfig


def train_vehicle_detector(
    cfg: VehicleTrainConfig,
    *,
    clips_manifest: Path | None = Path("data/prepared/vn_clips/manifest.json"),
) -> dict[str, object]:
    """Verify dataset QA, fine-tune YOLO11n on local GPU, and export canonical 6-class ONNX."""
    from ultralytics import YOLO  # type: ignore[attr-defined]

    dataset_yaml_path = Path(cfg.dataset_yaml)
    if not dataset_yaml_path.is_file():
        raise AppError(ErrorCode.CV_DATA_001, f"Missing dataset.yaml: {dataset_yaml_path}")

    if dataset_yaml_path.parent.name == "vn_vehicle_ft":
        verify_vehicle_ft_dataset(dataset_yaml_path.parent, clips_manifest=clips_manifest)
    else:
        raw_ds = yaml.safe_load(dataset_yaml_path.read_text(encoding="utf-8")) or {}
        val_rel = raw_ds.get("val", "images/val")
        val_dir = dataset_yaml_path.parent / str(val_rel)
        if not val_dir.is_dir() or not any(val_dir.iterdir()):
            raise AppError(ErrorCode.CV_DATA_001, f"Empty val split in {val_dir}")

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
        cos_lr=cfg.cos_lr,
        mosaic=cfg.mosaic,
        copy_paste=cfg.copy_paste,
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
    args = parser.parse_args(argv)

    raw_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    cfg = VehicleTrainConfig.model_validate(raw_cfg)
    summary = train_vehicle_detector(cfg)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
