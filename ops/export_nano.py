"""All-Nano edge export CLI: TensorRT 10.x FP16/INT8 (CV_MODEL_004 gated) & OpenVINO IR."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from cv_edge_sdk.export.precision_gate import evaluate_precision_gate  # noqa: E402
from cv_edge_sdk.inference.runner import sha256_file as _sha256_file  # noqa: E402

from eval.det_metrics import evaluate_yolo_val_split  # noqa: E402
from traffic_vn.data_centric.taxonomy import CANONICAL_CLASSES  # noqa: E402
from traffic_vn.detectors.budget import count_onnx_params  # noqa: E402
from traffic_vn.detectors.onnx_adapter import (  # noqa: E402
    OnnxNanoDetector,
    letterbox_square,
)
from traffic_vn.errors import ErrorCode  # noqa: E402
from traffic_vn.logging_utils import StructuredLogger, get_logger  # noqa: E402
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector  # noqa: E402
from traffic_vn.lpr.ocr_onnx_adapter import (  # noqa: E402
    OnnxPlateOcr,
    prepare_ocr_input_chw,
)
from traffic_vn.lpr.rectify import rectify_lpr_crop_with_lpd  # noqa: E402
from traffic_vn.runtime.backends import (  # noqa: E402
    create_tensor_runner,
    normalize_tensor_shape,
)
from traffic_vn.schemas import (  # noqa: E402
    LprCropSample,
    PrecisionGateRecord,
    PrecisionGateReport,
)

try:
    import tensorrt as _trt_mod

    _CalibratorBase: Any = _trt_mod.IInt8EntropyCalibrator2
except ImportError:  # pragma: no cover
    _CalibratorBase = object


def _git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
        return proc.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class _ArrayCalibrator(_CalibratorBase):  # type: ignore[misc]
    """Deterministic TensorRT II8EntropyCalibrator2 fed strictly from train-split batches."""

    def __init__(
        self,
        batches: Sequence[np.ndarray],
        *,
        cache_path: Path,
    ) -> None:
        super().__init__()
        self._batches = list(batches)
        self._cache_path = cache_path
        self._idx = 0
        self._device_buf: Any = None

    def get_batch_size(self) -> int:
        return int(self._batches[0].shape[0]) if self._batches else 1

    def get_batch(self, names: Sequence[str]) -> list[int] | None:
        import torch

        if self._idx >= len(self._batches):
            return None
        arr = np.ascontiguousarray(self._batches[self._idx], dtype=np.float32)
        self._idx += 1
        self._device_buf = torch.from_numpy(arr).to(device="cuda:0", dtype=torch.float32)
        return [int(self._device_buf.data_ptr()) for _ in names]

    def read_calibration_cache(self) -> bytes | None:
        if self._cache_path.is_file():
            return self._cache_path.read_bytes()
        return None

    def write_calibration_cache(self, cache: bytes) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_bytes(bytes(cache))


def _prepare_detection_calib_batches(
    train_img_dir: Path,
    *,
    imgsz: int,
    max_images: int,
    seed: int,
) -> list[np.ndarray]:
    paths = sorted(
        p for p in train_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not paths:
        raise FileNotFoundError(f"No calibration images found under {train_img_dir}")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(paths), size=min(max_images, len(paths)), replace=False)
    batches: list[np.ndarray] = []
    for i in sorted(idx.tolist()):
        bgr = cv2.imread(str(paths[i]))
        if bgr is None:
            continue
        padded, _, _, _ = letterbox_square(bgr, new_shape=imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        batches.append(np.ascontiguousarray(chw[None, ...], dtype=np.float32))
    return batches


def _prepare_ocr_calib_batches(
    lpr_dir: Path,
    lpd_onnx: Path,
    *,
    max_images: int,
    seed: int,
) -> list[np.ndarray]:
    manifest = lpr_dir / "manifest.json"
    items = [
        LprCropSample.model_validate(x)
        for x in json.loads(manifest.read_text(encoding="utf-8"))
        if x.get("split") == "train"
    ]
    if not items:
        raise FileNotFoundError(f"No LPR train samples found in {manifest}")
    lpd = OnnxLpdPoseDetector(lpd_onnx, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    lpd.warmup(1)

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(items), size=min(max_images, len(items)), replace=False)
    batches: list[np.ndarray] = []
    for i in sorted(idx.tolist()):
        bgr = cv2.imread(str(lpr_dir / items[i].image_relpath))
        if bgr is None or min(bgr.shape[:2]) < 4:
            continue
        rect, _ = rectify_lpr_crop_with_lpd(bgr, lpd.predict)
        chw = prepare_ocr_input_chw(rect, out_wh=(160, 40))
        batches.append(np.ascontiguousarray(chw[None, ...], dtype=np.float32))
    return batches


def build_trt_engine(
    onnx_path: Path,
    out_engine: Path,
    *,
    precision: Literal["fp32", "fp16", "int8"],
    calibrator: _ArrayCalibrator | None = None,
    workspace_bytes: int = 1 << 30,
    min_batch: int = 1,
    opt_batch: int = 1,
    max_batch: int = 4,
    imgsz_hw: tuple[int, int] | None = None,
    fp32_from_layer_substring: str | None = None,
) -> Path:
    """Compile a static/dynamic ONNX model into a TensorRT 10.x FP32/FP16/INT8 CUDA engine."""
    import tensorrt as trt

    out_engine.parent.mkdir(parents=True, exist_ok=True)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT ONNX parse failed for {onnx_path}: {errs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)

    in_tensor = network.get_input(0)
    in_shape = normalize_tensor_shape(tuple(in_tensor.shape))
    if any(d is None for d in in_shape):
        profile = builder.create_optimization_profile()
        c_dim = 3 if in_shape[1] is None else int(in_shape[1])
        h_dim = (
            int(imgsz_hw[0])
            if imgsz_hw is not None
            else (640 if in_shape[2] is None else int(in_shape[2]))
        )
        w_dim = (
            int(imgsz_hw[1])
            if imgsz_hw is not None
            else (640 if in_shape[3] is None else int(in_shape[3]))
        )
        profile.set_shape(
            in_tensor.name,
            (min_batch, c_dim, h_dim, w_dim),
            (opt_batch, c_dim, h_dim, w_dim),
            (max_batch, c_dim, h_dim, w_dim),
        )
        config.add_optimization_profile(profile)

    if precision == "fp32":
        config.clear_flag(trt.BuilderFlag.TF32)
    elif precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
        if fp32_from_layer_substring is not None:
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            fp32_compute_types = {
                trt.LayerType.MATRIX_MULTIPLY,
                trt.LayerType.CONVOLUTION,
                trt.LayerType.ELEMENTWISE,
                trt.LayerType.ACTIVATION,
                trt.LayerType.UNARY,
                trt.LayerType.NORMALIZATION,
                trt.LayerType.REDUCE,
                trt.LayerType.SCALE,
                trt.LayerType.SOFTMAX,
            }
            needle = fp32_from_layer_substring.lower()
            in_fp32_tail = False
            for idx in range(network.num_layers):
                layer = network.get_layer(idx)
                if needle in layer.name.lower():
                    in_fp32_tail = True
                if not (in_fp32_tail or layer.type == trt.LayerType.NORMALIZATION):
                    continue
                if layer.type not in fp32_compute_types or layer.num_inputs <= 0:
                    continue
                in0 = layer.get_input(0)
                if in0 is None or in0.dtype != trt.DataType.FLOAT:
                    continue
                layer.precision = trt.DataType.FLOAT
                for out_idx in range(layer.num_outputs):
                    out_t = layer.get_output(out_idx)
                    if out_t is not None and out_t.dtype == trt.DataType.FLOAT:
                        layer.set_output_type(out_idx, trt.DataType.FLOAT)
    elif precision == "int8":
        # TensorRT 10.16 on Blackwell sm_120 hits MyelinCheckException with FP16+INT8;
        # keep pure INT8 (with FP32 fallback for unsupported layers), matching Project 1.
        config.set_flag(trt.BuilderFlag.INT8)
        if calibrator is None:
            raise ValueError("INT8 TensorRT build requires an entropy calibrator")
        config.int8_calibrator = calibrator

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed building {precision} engine for {onnx_path}")
    out_engine.write_bytes(bytes(serialized))

    out_tensor = network.get_output(0)
    meta = {
        "onnx_path": str(onnx_path),
        "onnx_sha256": _sha256_file(onnx_path),
        "param_count": count_onnx_params(onnx_path),
        "precision": precision,
        "fp32_from_layer_substring": fp32_from_layer_substring,
        "tensorrt_version": str(trt.__version__),
        "input_name": str(in_tensor.name),
        "input_shape": list(in_shape),
        "output_name": str(out_tensor.name),
        "output_shape": list(normalize_tensor_shape(tuple(out_tensor.shape))),
        "imgsz_hw": ([int(imgsz_hw[0]), int(imgsz_hw[1])] if imgsz_hw is not None else None),
        "calibration_split": "train" if precision == "int8" else None,
        "engine_size_mb": round(out_engine.stat().st_size / (1024.0 * 1024.0), 4),
    }
    meta_path = out_engine.with_name(f"{out_engine.name}.meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_engine


def export_openvino_ir(onnx_path: Path, out_xml: Path) -> Path:
    """Convert ONNX model cleanly to OpenVINO FP32 IR (.xml/.bin) with budget metadata."""
    import openvino as ov

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    model = ov.convert_model(str(onnx_path))
    ov.save_model(model, str(out_xml), compress_to_fp16=False)
    meta = {
        "onnx_path": str(onnx_path),
        "onnx_sha256": _sha256_file(onnx_path),
        "param_count": count_onnx_params(onnx_path),
        "precision": "fp32",
        "openvino_version": str(ov.__version__),
    }
    out_xml.with_name(f"{out_xml.name}.meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return out_xml


def _eval_ocr_exact_match(
    lpr_dir: Path,
    ocr_path: Path,
    backend: Literal["onnx_cuda", "trt_fp16", "trt_int8"],
    *,
    rectified_cache: list[tuple[np.ndarray, str]],
) -> float:
    runner = create_tensor_runner(ocr_path, backend, hard_cap=2_000_000)
    ocr = OnnxPlateOcr(runner=runner)
    ocr.warmup(1)
    hits = 0
    for rect_bgr, gt in rectified_cache:
        pred = ocr.predict(rect_bgr).corrected_text
        if pred == gt:
            hits += 1
    return round(hits / float(max(1, len(rectified_cache))), 4)


def run_precision_gate(
    *,
    vn_ft_dir: Path,
    lpd_dir: Path,
    lpr_dir: Path,
    models: dict[Literal["vehicle", "lpd", "ocr"], dict[str, Path]],
    out_json: Path,
    max_drop: float = 0.015,
    logger: StructuredLogger | None = None,
) -> PrecisionGateReport:
    """Run strict CV_MODEL_004 INT8 vs ONNX FP32 validation gate across all 3 Nano models."""
    log = logger or get_logger("export_nano")
    records: list[PrecisionGateRecord] = []

    def _gate_record(
        stage: Literal["vehicle", "lpd", "ocr"],
        metric_name: str,
        eval_fn: Callable[[Path, Literal["onnx_cuda", "trt_fp16", "trt_int8"]], float],
    ) -> PrecisionGateRecord:
        paths = models[stage]
        fp32_m = eval_fn(paths["onnx"], "onnx_cuda")
        fp16_m = eval_fn(paths["fp16"], "trt_fp16") if paths["fp16"].is_file() else None
        int8_m = eval_fn(paths["int8"], "trt_int8")
        gate = evaluate_precision_gate(
            model_name=stage,
            fp32_score=fp32_m,
            candidate_score=int8_m,
            metric_name=metric_name,
            max_drop=max_drop,
        )
        raw_drop = gate.metrics[0].drop
        drop = 999.0 if not np.isfinite(raw_drop) else round(float(raw_drop), 4)
        passed = bool(np.isfinite(raw_drop) and drop <= max_drop)
        selected: Literal["trt_int8", "trt_fp16"] = "trt_int8" if passed else "trt_fp16"
        if not passed:
            log.warning(
                f"CV_MODEL_004 Precision Gate rejected INT8 for {stage}: "
                f"fp32={fp32_m:.4f}, int8={int8_m:.4f}, drop={drop:.4f} > {max_drop}",
                error_code=ErrorCode.CV_MODEL_004.value,
            )
        return PrecisionGateRecord(
            stage=stage,
            metric_name=metric_name,
            fp32_metric=fp32_m,
            fp16_metric=fp16_m,
            int8_metric=int8_m,
            drop=drop,
            max_allowed_drop=max_drop,
            passed=passed,
            selected_backend=selected,
            engine_size_mb=round(paths["int8"].stat().st_size / (1024.0 * 1024.0), 4),
            onnx_path=str(paths["onnx"]),
            engine_path=str(paths["int8"]),
        )

    def _eval_veh(path: Path, backend: Literal["onnx_cuda", "trt_fp16", "trt_int8"]) -> float:
        runner = create_tensor_runner(path, backend, hard_cap=3_000_000)
        det = OnnxNanoDetector(runner=runner, class_mode="canonical")
        res = evaluate_yolo_val_split(vn_ft_dir, det, split="val", class_names=CANONICAL_CLASSES)
        val = res["mAP50"]
        assert isinstance(val, (int, float))
        return float(val)

    def _eval_lpd(path: Path, backend: Literal["onnx_cuda", "trt_fp16", "trt_int8"]) -> float:
        runner = create_tensor_runner(path, backend, hard_cap=3_000_000)
        det = OnnxLpdPoseDetector(runner=runner)
        res = evaluate_yolo_val_split(lpd_dir, det, split="val", class_names={0: "LpD", 1: "LpV"})
        val = res["mAP50"]
        assert isinstance(val, (int, float))
        return float(val)

    # Pre-rectify val LPR crops once using FP32 LPD so OCR Precision Gate isolates OCR quantization.
    lpr_manifest = [
        LprCropSample.model_validate(x)
        for x in json.loads((lpr_dir / "manifest.json").read_text(encoding="utf-8"))
        if x.get("split") == "val"
    ]
    fp32_lpd = OnnxLpdPoseDetector(
        models["lpd"]["onnx"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    fp32_lpd.warmup(1)
    rectified_val_cache: list[tuple[np.ndarray, str]] = []
    for sample in lpr_manifest:
        bgr = cv2.imread(str(lpr_dir / sample.image_relpath))
        if bgr is None or min(bgr.shape[:2]) < 4:
            continue
        rect, _ = rectify_lpr_crop_with_lpd(bgr, fp32_lpd.predict)
        rectified_val_cache.append((rect, sample.plate_text_norm))

    def _eval_ocr(path: Path, backend: Literal["onnx_cuda", "trt_fp16", "trt_int8"]) -> float:
        return _eval_ocr_exact_match(lpr_dir, path, backend, rectified_cache=rectified_val_cache)

    records.append(_gate_record("vehicle", "mAP50", _eval_veh))
    records.append(_gate_record("lpd", "mAP50", _eval_lpd))
    records.append(_gate_record("ocr", "ExactMatch", _eval_ocr))

    report = PrecisionGateReport(
        git_sha=_git_sha(),
        created_at_iso=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        records=records,
        all_passed=all(r.passed for r in records),
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export Nano models to TensorRT & OpenVINO IR.")
    parser.add_argument(
        "--target",
        choices=["trt_fp16", "trt_int8", "openvino", "all"],
        default="all",
    )
    parser.add_argument("--max-calib", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-gate-json",
        type=Path,
        default=Path("eval/results/M5_precision_gate_int8.json"),
    )
    args = parser.parse_args(argv)

    veh_onnx = Path("models/yolo11n_vn_e1.onnx")
    lpd_onnx = Path("models/lpd_pose_4corner.onnx")
    ocr_onnx = Path("models/lpr_ocr_nano.onnx")
    vn_ft_dir = Path("data/prepared/vn_vehicle_ft")
    lpd_dir = Path("data/prepared/lpd")
    lpr_dir = Path("data/prepared/lpr")

    trt_dir = Path("models/trt")
    ov_dir = Path("models/openvino")

    model_map: dict[Literal["vehicle", "lpd", "ocr"], dict[str, Path]] = {
        "vehicle": {
            "onnx": veh_onnx,
            "fp16": trt_dir / "yolo11n_vn_e1.fp16.engine",
            "int8": trt_dir / "yolo11n_vn_e1.int8.engine",
            "ov": ov_dir / "yolo11n_vn_e1.xml",
        },
        "lpd": {
            "onnx": lpd_onnx,
            "fp16": trt_dir / "lpd_pose_4corner.fp16.engine",
            "int8": trt_dir / "lpd_pose_4corner.int8.engine",
            "ov": ov_dir / "lpd_pose_4corner.xml",
        },
        "ocr": {
            "onnx": ocr_onnx,
            "fp16": trt_dir / "lpr_ocr_nano.fp16.engine",
            "int8": trt_dir / "lpr_ocr_nano.int8.engine",
            "ov": ov_dir / "lpr_ocr_nano.xml",
        },
    }

    summary: dict[str, Any] = {}
    if args.target in {"openvino", "all"}:
        summary["openvino"] = {}
        for stage, paths in model_map.items():
            summary["openvino"][stage] = str(export_openvino_ir(paths["onnx"], paths["ov"]))

    if args.target in {"trt_fp16", "all"}:
        summary["trt_fp16"] = {}
        for stage, paths in model_map.items():
            summary["trt_fp16"][stage] = str(
                build_trt_engine(paths["onnx"], paths["fp16"], precision="fp16")
            )

    if args.target in {"trt_int8", "all"}:
        summary["trt_int8"] = {}
        calib_specs: list[
            tuple[Literal["vehicle", "lpd", "ocr"], Callable[[], list[np.ndarray]]]
        ] = [
            (
                "vehicle",
                lambda: _prepare_detection_calib_batches(
                    vn_ft_dir / "images" / "train",
                    imgsz=640,
                    max_images=args.max_calib,
                    seed=args.seed,
                ),
            ),
            (
                "lpd",
                lambda: _prepare_detection_calib_batches(
                    lpd_dir / "images" / "train",
                    imgsz=416,
                    max_images=args.max_calib,
                    seed=args.seed,
                ),
            ),
            (
                "ocr",
                lambda: _prepare_ocr_calib_batches(
                    lpr_dir,
                    lpd_onnx,
                    max_images=args.max_calib,
                    seed=args.seed,
                ),
            ),
        ]
        for stage, batch_loader in calib_specs:
            paths = model_map[stage]
            sha_prefix = _sha256_file(paths["onnx"])[:12]
            cache_file = (
                trt_dir / f"{stage}_{sha_prefix}_train_n{args.max_calib}_s{args.seed}.calib"
            )
            batches = [] if cache_file.is_file() else batch_loader()
            calibrator = _ArrayCalibrator(batches, cache_path=cache_file)
            summary["trt_int8"][stage] = str(
                build_trt_engine(
                    paths["onnx"], paths["int8"], precision="int8", calibrator=calibrator
                )
            )

        gate = run_precision_gate(
            vn_ft_dir=vn_ft_dir,
            lpd_dir=lpd_dir,
            lpr_dir=lpr_dir,
            models=model_map,
            out_json=args.out_gate_json,
        )
        summary["precision_gate_report"] = str(args.out_gate_json)
        summary["precision_gate_all_passed"] = gate.all_passed

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
