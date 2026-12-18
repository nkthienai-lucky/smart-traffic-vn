"""Regression: any ZeroCopyNvdecMultiSource open failure must fall back, not abort the run.

cv-edge-sdk v0.7.0 changed the NVDEC open failure from a raw ``PyNvVCException`` /
``RuntimeError`` to ``AppError(CV_INGEST_001)`` (``AppError`` is not a ``RuntimeError``).
``run_multicam_edge_pipeline`` must treat both identically. No CUDA is needed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from cv_edge_sdk.observability import AppError

import traffic_vn.runtime.multicam as multicam
import traffic_vn.runtime.nvdec_zero_copy as zc_mod
from traffic_vn.schemas import CameraStreamSpec, MultiCamProfileConfig

_CAM = "cam_fb"


class _StubOrchestrator:
    def __init__(self, *_: Any, **__: Any) -> None:
        self.processed = 0

    def process_batch(self, frames_by_cam: Any) -> dict[str, Any]:
        self.processed += 1
        return {}

    def close(self) -> dict[str, Any]:
        return {"total_frames_processed": self.processed}


def _profile(tmp_path: Path) -> MultiCamProfileConfig:
    clip = tmp_path / "tiny.mp4"
    fourcc: int = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(clip), fourcc, 30.0, (160, 120))
    for _ in range(4):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()
    return MultiCamProfileConfig(
        profile_name="zc_open_fail",
        backend="trt_fp16",
        ingest_kind="opencv",
        target_width=160,
        target_height=120,
        detect_stride=1,
        enable_lpr=False,
        async_lpr=False,
        enable_reid_mtmc=False,
        vehicle_model_path="v.engine",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.onnx",
        db_path=str(tmp_path / "fb.db"),
        streams=[
            CameraStreamSpec(
                camera_id=_CAM,
                source_uri=str(clip),
                camera_config_path="configs/cameras/vid1908_img0578.yaml",
            )
        ],
    )


def test_app_error_is_not_runtime_error() -> None:
    """Pins the premise: a narrow ``except RuntimeError`` would NOT catch the v0.7.0 error."""
    exc = AppError("CV_INGEST_001", "open failed")
    assert isinstance(exc, Exception)
    assert not isinstance(exc, RuntimeError)


@pytest.mark.parametrize(
    "exc",
    [
        AppError("CV_INGEST_001", "NVDEC source open failed"),
        RuntimeError("PyNvVCException: cannot open"),
    ],
    ids=["app_error_cv_ingest_001", "runtime_error"],
)
def test_zero_copy_open_failure_falls_back_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    def _boom(*_: Any, **__: Any) -> Any:
        raise exc

    monkeypatch.setattr(zc_mod, "ZeroCopyNvdecMultiSource", _boom)
    monkeypatch.setattr(zc_mod, "is_pynvvideocodec_available", lambda: True)
    monkeypatch.setattr(multicam, "MultiCamEdgeOrchestrator", _StubOrchestrator)

    summary = multicam.run_multicam_edge_pipeline(
        _profile(tmp_path),
        max_frames=2,
        encode_hud_jpeg=False,
        async_hud=False,
        async_reid=False,
        zero_copy_nvdec=True,
        disable_local_store=True,
    )
    assert summary["total_frames_processed"] == 2
