"""The OCR CTC decoder is selectable from edge and multicam profiles; default stays beam."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import traffic_vn.runtime.multicam as multicam
import traffic_vn.runtime.pipeline as pipeline
from traffic_vn.schemas import CameraStreamSpec, EdgeProfileConfig, MultiCamProfileConfig

_CAM_CFG = "configs/cameras/vid1908_img0578.yaml"


def _edge(**overrides: Any) -> EdgeProfileConfig:
    return EdgeProfileConfig(
        profile_name="decoder_unit",
        backend="onnx_cpu",
        camera_config_path=_CAM_CFG,
        vehicle_model_path="v.onnx",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        **overrides,
    )


def _multi(**overrides: Any) -> MultiCamProfileConfig:
    return MultiCamProfileConfig(
        profile_name="decoder_unit",
        backend="onnx_cpu",
        ingest_kind="opencv",
        enable_reid_mtmc=False,
        vehicle_model_path="v.onnx",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.onnx",
        streams=[CameraStreamSpec(camera_id="c0", source_uri="x.mp4", camera_config_path=_CAM_CFG)],
        **overrides,
    )


@pytest.mark.parametrize("factory", [_edge, _multi], ids=["edge", "multicam"])
def test_default_decoder_is_beam(factory: Any) -> None:
    assert factory().ocr_decoder == "beam"


@pytest.mark.parametrize("factory", [_edge, _multi], ids=["edge", "multicam"])
def test_unknown_decoder_is_rejected(factory: Any) -> None:
    with pytest.raises(ValidationError):
        factory(ocr_decoder="viterbi")


@pytest.mark.parametrize(
    "path", sorted(Path("configs").glob("edge_*.yaml")), ids=lambda p: str(p.stem)
)
def test_shipped_profiles_still_use_beam(path: Path) -> None:
    from traffic_vn.runtime.backends import load_edge_profile

    cfg = (
        multicam.load_multicam_profile(path) if "multicam" in path.stem else load_edge_profile(path)
    )
    assert cfg.ocr_decoder == "beam"


class _Captured(Exception):
    def __init__(self, kwargs: dict[str, Any]) -> None:
        super().__init__("captured")
        self.kwargs = kwargs


def _capture_ocr(*_: Any, **kwargs: Any) -> Any:
    raise _Captured(kwargs)


class _Stub:
    backend_name = "stub"

    def __init__(self, *_: Any, **__: Any) -> None:
        pass

    def warmup(self, *_: Any) -> None:
        pass


def _patch_models(monkeypatch: pytest.MonkeyPatch, module: Any) -> None:
    monkeypatch.setattr(module, "create_tensor_runner", lambda *a, **kw: _Stub())
    monkeypatch.setattr(module, "OnnxNanoDetector", _Stub)
    monkeypatch.setattr(module, "OnnxLpdPoseDetector", _Stub)
    monkeypatch.setattr(module, "OnnxPlateOcr", _capture_ocr)


@pytest.mark.parametrize(("decoder", "use_beam"), [("beam", True), ("greedy", False)])
def test_edge_pipeline_passes_decoder_to_ocr(
    monkeypatch: pytest.MonkeyPatch, decoder: str, use_beam: bool
) -> None:
    _patch_models(monkeypatch, pipeline)
    with pytest.raises(_Captured) as exc:
        pipeline.EdgeTrafficPipeline(
            _edge(ocr_decoder=decoder), frame_width=832, frame_height=480, effective_fps=30.0
        )
    assert exc.value.kwargs["use_beam_search"] is use_beam


@pytest.mark.parametrize(("decoder", "use_beam"), [("beam", True), ("greedy", False)])
def test_multicam_orchestrator_passes_decoder_to_ocr(
    monkeypatch: pytest.MonkeyPatch, decoder: str, use_beam: bool
) -> None:
    _patch_models(monkeypatch, multicam)
    with pytest.raises(_Captured) as exc:
        multicam.MultiCamEdgeOrchestrator(
            _multi(ocr_decoder=decoder),
            frame_wh_by_cam={"c0": (832, 480)},
            fps_by_cam={"c0": 30.0},
        )
    assert exc.value.kwargs["use_beam_search"] is use_beam
