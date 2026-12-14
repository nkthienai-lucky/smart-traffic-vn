"""Regression tests for M12 ops/export_nano.py fixes, shell scripts, and precision gate."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import ops.export_nano as export_nano

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _touch_dummy_models(tmp_path: Path) -> dict[str, dict[str, Path]]:
    models_dir = tmp_path / "models"
    trt_dir = models_dir / "trt"
    models_dir.mkdir(parents=True)
    trt_dir.mkdir(parents=True)

    stage_files = {
        "vehicle": ("yolo11n_vn_v3.onnx", 1024, 256 * 1024, 512 * 1024),
        "lpd": ("lpd_pose_4corner.onnx", 1024, 128 * 1024, 384 * 1024),
        "ocr": ("lpr_ocr_nano_v2.onnx", 1024, 192 * 1024, 320 * 1024),
    }
    out: dict[str, dict[str, Path]] = {}
    for stage, (onnx_name, sz_onnx, sz_fp16, sz_int8) in stage_files.items():
        stem = Path(onnx_name).stem
        p_onnx = models_dir / onnx_name
        p_fp16 = trt_dir / f"{stem}.fp16.engine"
        p_int8 = trt_dir / f"{stem}.int8.engine"
        p_onnx.write_bytes(b"x" * sz_onnx)
        p_fp16.write_bytes(b"y" * sz_fp16)
        p_int8.write_bytes(b"z" * sz_int8)
        out[stage] = {"onnx": p_onnx, "fp16": p_fp16, "int8": p_int8}
    return out


def _setup_gate_fakes(
    monkeypatch: pytest.MonkeyPatch,
    scores: dict[tuple[str, str], float],
) -> None:
    class _FakeLpd:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def warmup(self, iters: int = 1) -> None:
            return None

        def predict(self, img: np.ndarray) -> list[object]:
            return []

    class _FakeVeh:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

    def _fake_runner(path: Path, backend: str, **kwargs: object) -> tuple[Path, str]:
        return (path, backend)

    def _fake_eval_yolo(
        data_dir: Path,
        det: object,
        *,
        split: str = "val",
        class_names: dict[int, str],
    ) -> dict[str, float]:
        stage = "lpd" if "LpD" in class_names.values() else "vehicle"
        backend = det._backend  # type: ignore[attr-defined]
        return {"mAP50": scores[(stage, backend)]}

    class _FakeVehWithBackend(_FakeVeh):
        def __init__(self, runner: tuple[Path, str], **kwargs: object) -> None:
            super().__init__()
            self._backend = runner[1]

    class _FakeLpdWithBackend(_FakeLpd):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__()
            runner = kwargs.get("runner")
            self._backend = runner[1] if isinstance(runner, tuple) else "onnx_cuda"

    def _fake_eval_ocr(
        ocr_path: Path,
        backend: str,
        *,
        rectified_cache: list[tuple[np.ndarray, str]],
    ) -> float:
        return scores[("ocr", backend)]

    monkeypatch.setattr(export_nano, "create_tensor_runner", _fake_runner)
    monkeypatch.setattr(export_nano, "OnnxNanoDetector", _FakeVehWithBackend)
    monkeypatch.setattr(export_nano, "OnnxLpdPoseDetector", _FakeLpdWithBackend)
    monkeypatch.setattr(export_nano, "evaluate_yolo_val_split", _fake_eval_yolo)
    monkeypatch.setattr(export_nano, "_eval_ocr_exact_match", _fake_eval_ocr)


def test_precision_gate_rejects_001504_drop_and_reports_fp16_fallback_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_map = _touch_dummy_models(tmp_path)
    lpr_dir = tmp_path / "lpr"
    lpr_dir.mkdir()
    (lpr_dir / "manifest.json").write_text("[]", encoding="utf-8")

    # vehicle: raw_drop = 0.50000 - 0.48496 = 0.01504 > 0.015 (rounds to 0.015 at 4 decimals!).
    # Must FAIL because gate.passed from evaluate_precision_gate() is trusted directly.
    scores = {
        ("vehicle", "onnx_cuda"): 0.50000,
        ("vehicle", "trt_fp16"): 0.49990,
        ("vehicle", "trt_int8"): 0.48496,
        ("lpd", "onnx_cuda"): 0.98000,
        ("lpd", "trt_fp16"): 0.97950,
        ("lpd", "trt_int8"): 0.97500,
        ("ocr", "onnx_cuda"): 0.72000,
        ("ocr", "trt_fp16"): 0.71900,
        ("ocr", "trt_int8"): 0.71000,
    }
    _setup_gate_fakes(monkeypatch, scores)

    out_json = tmp_path / "gate.json"
    report = export_nano.run_precision_gate(
        vn_ft_dir=tmp_path / "vn_ft",
        lpd_dir=tmp_path / "lpd",
        lpr_dir=lpr_dir,
        models=model_map,  # type: ignore[arg-type]
        out_json=out_json,
        max_drop=0.015,
    )
    assert out_json.is_file()
    assert report.all_passed is False

    by_stage = {r.stage: r for r in report.records}
    veh = by_stage["vehicle"]
    assert veh.passed is False
    assert veh.selected_backend == "trt_fp16"
    assert veh.drop > 0.015
    assert veh.engine_path == str(model_map["vehicle"]["fp16"])
    expected_fp16_mb = round(model_map["vehicle"]["fp16"].stat().st_size / (1024.0 * 1024.0), 4)
    assert veh.engine_size_mb == pytest.approx(expected_fp16_mb)

    lpd = by_stage["lpd"]
    assert lpd.passed is True
    assert lpd.selected_backend == "trt_int8"
    assert lpd.engine_path == str(model_map["lpd"]["int8"])


def test_precision_gate_all_pass_when_within_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_map = _touch_dummy_models(tmp_path)
    lpr_dir = tmp_path / "lpr"
    lpr_dir.mkdir()
    (lpr_dir / "manifest.json").write_text("[]", encoding="utf-8")

    scores = {
        ("vehicle", "onnx_cuda"): 0.600,
        ("vehicle", "trt_fp16"): 0.599,
        ("vehicle", "trt_int8"): 0.590,
        ("lpd", "onnx_cuda"): 0.980,
        ("lpd", "trt_fp16"): 0.980,
        ("lpd", "trt_int8"): 0.975,
        ("ocr", "onnx_cuda"): 0.720,
        ("ocr", "trt_fp16"): 0.719,
        ("ocr", "trt_int8"): 0.712,
    }
    _setup_gate_fakes(monkeypatch, scores)

    report = export_nano.run_precision_gate(
        vn_ft_dir=tmp_path / "vn_ft",
        lpd_dir=tmp_path / "lpd",
        lpr_dir=lpr_dir,
        models=model_map,  # type: ignore[arg-type]
        out_json=tmp_path / "gate_pass.json",
        max_drop=0.015,
    )
    assert report.all_passed is True
    assert all(r.selected_backend == "trt_int8" for r in report.records)


def test_export_nano_cli_trt_fp32_overrides_and_strict_gate_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    veh_onnx = custom_dir / "veh_custom.onnx"
    lpd_onnx = custom_dir / "lpd_custom.onnx"
    ocr_onnx = custom_dir / "ocr_custom.onnx"
    reid_onnx = custom_dir / "reid_custom.onnx"
    for p in (veh_onnx, lpd_onnx, ocr_onnx, reid_onnx):
        p.write_bytes(b"onnx")

    built: list[tuple[Path, Path, str, tuple[int, int] | None, int]] = []

    def _fake_build(
        onnx_path: Path,
        out_engine: Path,
        *,
        precision: str,
        calibrator: object = None,
        workspace_bytes: int = 1 << 30,
        min_batch: int = 1,
        opt_batch: int = 1,
        max_batch: int = 4,
        imgsz_hw: tuple[int, int] | None = None,
        fp32_from_layer_substring: str | None = None,
    ) -> Path:
        built.append((onnx_path, out_engine, precision, imgsz_hw, max_batch))
        out_engine.parent.mkdir(parents=True, exist_ok=True)
        out_engine.write_bytes(b"engine")
        return out_engine

    monkeypatch.setattr(export_nano, "build_trt_engine", _fake_build)
    monkeypatch.setattr(export_nano, "_sha256_file", lambda p: "0" * 64)

    rc_fp32 = export_nano.main(
        [
            "--target",
            "trt_fp32",
            "--vehicle-onnx",
            str(veh_onnx),
            "--lpd-onnx",
            str(lpd_onnx),
            "--ocr-onnx",
            str(ocr_onnx),
            "--reid-onnx",
            str(reid_onnx),
            "--imgsz-hw",
            "480x832",
        ]
    )
    assert rc_fp32 == 0
    summary_fp32 = json.loads(capsys.readouterr().out)
    assert set(summary_fp32["trt_fp32"]) == {"vehicle", "lpd", "ocr", "reid"}
    assert built[0] == (veh_onnx, Path("models/trt/veh_custom.fp32.engine"), "fp32", (480, 832), 4)
    assert built[3] == (
        reid_onnx,
        Path("models/trt/reid_custom.fp32.engine"),
        "fp32",
        (256, 192),
        32,
    )

    # Pre-seed calibration cache files so main() does not need dataset images on disk
    for stage in ("vehicle", "lpd", "ocr"):
        (tmp_path / f"models/trt/{stage}_000000000000_train_n4_s42.calib").write_bytes(b"c")

    def _fake_gate(**kwargs: Any) -> Any:
        return SimpleNamespace(all_passed=False)

    monkeypatch.setattr(export_nano, "run_precision_gate", _fake_gate)
    rc_strict = export_nano.main(
        [
            "--target",
            "trt_int8",
            "--max-calib",
            "4",
            "--seed",
            "42",
            "--vehicle-onnx",
            str(veh_onnx),
            "--lpd-onnx",
            str(lpd_onnx),
            "--ocr-onnx",
            str(ocr_onnx),
            "--strict-gate",
        ]
    )
    assert rc_strict == 2
    summary_int8 = json.loads(capsys.readouterr().out)
    assert summary_int8["precision_gate_all_passed"] is False


def test_array_calibrator_multi_input_validation_and_parse_imgsz_hw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert export_nano.parse_imgsz_hw("480x832") == (480, 832)
    assert export_nano.parse_imgsz_hw("384,640") == (384, 640)
    assert export_nano.parse_imgsz_hw(None) is None
    with pytest.raises(ValueError, match="HxW"):
        export_nano.parse_imgsz_hw("480")

    class _FakeTensor:
        def __init__(self, ptr: int) -> None:
            self._ptr = ptr

        def to(self, **kwargs: object) -> _FakeTensor:
            return self

        def data_ptr(self) -> int:
            return self._ptr

    ptr_counter = [1000]

    def _fake_from_numpy(arr: np.ndarray) -> _FakeTensor:
        ptr_counter[0] += 1
        return _FakeTensor(ptr_counter[0])

    fake_torch = SimpleNamespace(from_numpy=_fake_from_numpy, float32="float32")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    single_cal = export_nano._ArrayCalibrator(
        [np.zeros((1, 3, 8, 8), dtype=np.float32)],
        cache_path=tmp_path / "single.calib",
    )
    with pytest.raises(ValueError, match="input count mismatch"):
        single_cal.get_batch(["images_a", "images_b"])

    multi_cal = export_nano._ArrayCalibrator(
        [[np.zeros((1, 3, 8, 8), dtype=np.float32), np.ones((1, 3, 8, 8), dtype=np.float32)]],
        cache_path=tmp_path / "multi.calib",
    )
    ptrs = multi_cal.get_batch(["images_a", "images_b"])
    assert ptrs is not None and len(ptrs) == 2 and ptrs[0] != ptrs[1]
    assert multi_cal.get_batch(["images_a", "images_b"]) is None


def test_ops_shell_scripts_syntax_and_no_shell_injection() -> None:
    scripts = [
        _REPO_ROOT / "ops" / "run_demo.sh",
        _REPO_ROOT / "ops" / "run_multicam_demo.sh",
        _REPO_ROOT / "ops" / "verify.sh",
    ]
    for script in scripts:
        proc = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"bash -n failed for {script}: {proc.stderr}"

    for demo_script in (
        _REPO_ROOT / "ops" / "run_demo.sh",
        _REPO_ROOT / "ops" / "run_multicam_demo.sh",
    ):
        text = demo_script.read_text(encoding="utf-8")
        assert "sys.argv" in text
        py_body = text.split('python -c "', 1)[1].rsplit('"', 1)[0]
        assert "${PROFILE_CFG}" not in py_body
        assert "${VIDEO_SRC}" not in py_body
        assert "${HOST}" not in py_body
        assert "${PORT}" not in py_body
