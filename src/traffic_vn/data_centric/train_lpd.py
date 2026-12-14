"""Offline training for 4-corner Nano LPD (YOLO11n-pose) and Box-Only LPD Baseline."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from traffic_vn.data_centric.qa_gate import verify_lpd_dataset
from traffic_vn.detectors.budget import check_nano_budget, count_onnx_params
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import LpdTrainConfig


def _build_lpd_box_view(src_dir: Path, view_dir: Path) -> Path:
    """Atomically build 5-column box-only YOLO view symlinking verified LPD images."""
    tmp_dir = view_dir.parent / f".{view_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        src_imgs = (src_dir / "images" / split).resolve()
        dst_img_dir = tmp_dir / "images" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        for img_file in sorted(src_imgs.iterdir()):
            if not img_file.is_file():
                continue
            dst_file = dst_img_dir / img_file.name
            try:
                os.link(img_file, dst_file)
            except OSError:
                shutil.copy2(img_file, dst_file)

        src_lbl_dir = src_dir / "labels" / split
        dst_lbl_dir = tmp_dir / "labels" / split
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)
        for lbl_file in sorted(src_lbl_dir.glob("*.txt")):
            out_lines: list[str] = []
            for ln in lbl_file.read_text(encoding="utf-8").splitlines():
                parts = ln.split()
                if len(parts) >= 5:
                    out_lines.append(" ".join(parts[:5]))
            (dst_lbl_dir / lbl_file.name).write_text(
                "\n".join(out_lines) + ("\n" if out_lines else ""),
                encoding="utf-8",
            )

    yaml_payload = {
        "path": str(view_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "LpD", 1: "LpV"},
    }
    (tmp_dir / "dataset.yaml").write_text(yaml.safe_dump(yaml_payload, sort_keys=False))

    if view_dir.exists():
        shutil.rmtree(view_dir)
    tmp_dir.replace(view_dir)
    return view_dir / "dataset.yaml"


def train_lpd_detector(
    cfg: LpdTrainConfig,
    *,
    src_lpd_dir: Path = Path("data/prepared/lpd"),
    degrees: float | None = None,
    perspective: float | None = None,
    cos_lr: bool | None = None,
    close_mosaic: int | None = None,
) -> dict[str, object]:
    """Verify prepared LPD dataset on disk, fine-tune YOLO11n(-pose), and export ONNX."""
    from ultralytics.models import YOLO

    verify_lpd_dataset(src_lpd_dir)

    if cfg.mode == "box":
        dataset_yaml_path = _build_lpd_box_view(src_lpd_dir, Path(cfg.dataset_yaml).parent)
    else:
        dataset_yaml_path = Path(cfg.dataset_yaml)
        if not dataset_yaml_path.is_file():
            raise AppError(ErrorCode.CV_DATA_001, f"Missing LPD dataset.yaml: {dataset_yaml_path}")

    eff_degrees = float(getattr(cfg, "degrees", 15.0)) if degrees is None else float(degrees)
    eff_perspective = (
        float(getattr(cfg, "perspective", 0.0005)) if perspective is None else float(perspective)
    )
    eff_cos_lr = bool(getattr(cfg, "cos_lr", True)) if cos_lr is None else bool(cos_lr)
    eff_close_mosaic = (
        int(getattr(cfg, "close_mosaic", 10)) if close_mosaic is None else int(close_mosaic)
    )

    project_dir = Path(cfg.project).resolve()
    base_weights = Path(cfg.base_weights)
    base_weights.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(base_weights))
    model.train(
        data=str(dataset_yaml_path.resolve()),
        imgsz=cfg.imgsz,
        epochs=cfg.epochs,
        batch=cfg.batch,
        amp=cfg.amp,
        lr0=cfg.lr0,
        cos_lr=eff_cos_lr,
        degrees=eff_degrees,
        perspective=eff_perspective,
        close_mosaic=eff_close_mosaic,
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
        raise AppError(ErrorCode.CV_MODEL_001, f"LPD training finished without best.pt: {best_pt}")

    out_pt = Path(cfg.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_pt)

    export_model = YOLO(str(out_pt))
    inner = getattr(export_model, "model", None)
    if inner is None:
        raise AppError(ErrorCode.CV_MODEL_001, f"Loaded empty LPD model from {out_pt}")
    pt_params = sum(int(p.numel()) for p in inner.parameters())
    check_nano_budget(pt_params)

    exported_str = export_model.export(
        format="onnx",
        imgsz=cfg.imgsz,
        opset=17,
        simplify=True,
        dynamic=False,
        half=False,
    )
    exported_path = Path(str(exported_str))
    out_onnx = Path(cfg.out_onnx)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != out_onnx.resolve():
        shutil.move(str(exported_path), str(out_onnx))

    onnx_params = count_onnx_params(out_onnx)
    check_nano_budget(onnx_params, out_onnx)

    return {
        "mode": cfg.mode,
        "out_pt": str(out_pt),
        "out_onnx": str(out_onnx),
        "pt_params": pt_params,
        "onnx_params": onnx_params,
        "onnx_size_mb": round(out_onnx.stat().st_size / (1024.0 * 1024.0), 4),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Nano 4-Corner LPD or Box Baseline.")
    parser.add_argument("--config", type=Path, default=Path("configs/train/lpd_pose_yolo11n.yaml"))
    parser.add_argument("--degrees", type=float, default=None)
    parser.add_argument("--perspective", type=float, default=None)
    parser.add_argument("--cos-lr", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--close-mosaic", type=int, default=None)
    args = parser.parse_args(argv)
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise AppError(ErrorCode.CV_DATA_001, f"Invalid LPD config YAML: {args.config}")
    extra_train_kwargs: dict[str, Any] = {}
    for key in ("degrees", "perspective", "cos_lr", "close_mosaic"):
        if key in raw and key not in LpdTrainConfig.model_fields:
            extra_train_kwargs[key] = raw.pop(key)
    if args.degrees is not None:
        extra_train_kwargs["degrees"] = float(args.degrees)
    if args.perspective is not None:
        extra_train_kwargs["perspective"] = float(args.perspective)
    if args.cos_lr is not None:
        extra_train_kwargs["cos_lr"] = bool(args.cos_lr)
    if args.close_mosaic is not None:
        extra_train_kwargs["close_mosaic"] = int(args.close_mosaic)
    cfg = LpdTrainConfig.model_validate(raw)
    summary = train_lpd_detector(cfg, **extra_train_kwargs)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
