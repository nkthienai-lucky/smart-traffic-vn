"""AST guardrail tests enforcing AGPL-3.0 ultralytics isolation and headless cv2.imshow ban."""

from __future__ import annotations

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ALLOWED_ULTRALYTICS = {
    "src/traffic_vn/detectors/yolo_adapter.py",
    "src/traffic_vn/data_centric/teacher_labeler.py",
    "src/traffic_vn/data_centric/train_vehicle.py",
    "src/traffic_vn/data_centric/train_lpd.py",
    "src/traffic_vn/lpr/lpd_yolo_adapter.py",
}
_FORBIDDEN_OFFLINE_TRAIN_CONSUMERS = (
    "detectors/",
    "tracking/",
    "lpr/",
    "analytics/",
    "runtime/",
    "eval/",
    "tests/",
)


def _iter_python_files() -> list[Path]:
    files: list[Path] = []
    for base in ("src", "eval", "tests"):
        root = _REPO_ROOT / base
        if root.is_dir():
            files.extend(sorted(root.rglob("*.py")))
    return files


def test_ultralytics_and_imshow_import_boundaries() -> None:
    for py_file in _iter_python_files():
        rel = py_file.relative_to(_REPO_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ultralytics" or alias.name.startswith("ultralytics."):
                        assert rel in _ALLOWED_ULTRALYTICS, (
                            f"Disallowed ultralytics import in {rel}"
                        )
                    if (
                        (
                            rel.startswith("src/traffic_vn/lpr/")
                            and rel != "src/traffic_vn/lpr/ocr_model.py"
                        )
                        or rel.startswith("src/traffic_vn/analytics/")
                    ) and (alias.name == "torch" or alias.name.startswith("torch.")):
                        raise AssertionError(f"Runtime module must not import torch: {rel}")
                    if rel.startswith(
                        tuple(f"src/traffic_vn/{p}" for p in _FORBIDDEN_OFFLINE_TRAIN_CONSUMERS)
                    ) or rel.startswith(("eval/", "tests/")):
                        assert "teacher_labeler" not in alias.name
                        assert "train_vehicle" not in alias.name
                        assert "train_lpd" not in alias.name
                        if rel not in {"eval/check_lpd_parity.py", "eval/bench_m3_lpr.py"}:
                            assert "lpd_yolo_adapter" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "ultralytics" or mod.startswith("ultralytics."):
                    assert rel in _ALLOWED_ULTRALYTICS, f"Disallowed ultralytics import in {rel}"
                if (
                    (
                        rel.startswith("src/traffic_vn/lpr/")
                        and rel != "src/traffic_vn/lpr/ocr_model.py"
                    )
                    or rel.startswith("src/traffic_vn/analytics/")
                ) and (
                    mod == "torch" or mod.startswith("torch.") or mod == "traffic_vn.lpr.ocr_model"
                ):
                    raise AssertionError(
                        f"Runtime module must not import torch/ocr_model: {rel} imports {mod}"
                    )
                if (
                    "teacher_labeler" in mod
                    or "train_vehicle" in mod
                    or "train_lpd" in mod
                    or "lpd_yolo_adapter" in mod
                ):
                    is_allowed_importer = (
                        (
                            rel.startswith("src/traffic_vn/data_centric/")
                            and "lpd_yolo_adapter" not in mod
                        )
                        or rel == "tests/unit/test_drive_http_and_miner.py"
                        or (
                            "lpd_yolo_adapter" in mod
                            and rel in {"eval/check_lpd_parity.py", "eval/bench_m3_lpr.py"}
                        )
                    )
                    assert is_allowed_importer, f"Offline module imported in {rel}: {mod}"
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "cv2"
                and node.attr == "imshow"
            ):
                raise AssertionError(f"cv2.imshow is banned everywhere, found in {rel}")
