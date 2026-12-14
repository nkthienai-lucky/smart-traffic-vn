"""Unit tests for M11: NanoPlateCRNNv2, synth plates, fast-lock, and Live Multi-Cam MTMC."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from traffic_vn.api.app import create_app
from traffic_vn.data_centric.synth_vn_plates import generate_synthetic_vn_plates
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
from traffic_vn.lpr.grammar import VN_OCR_ALPHABET, is_valid_vn_plate
from traffic_vn.lpr.voting import TemporalPlateVoter
from traffic_vn.reid.embedder import NanoReIDEmbedder
from traffic_vn.runtime.multicam import (
    MultiCamEdgeOrchestrator,
    MultiCamFrameHub,
    load_multicam_profile,
)
from traffic_vn.runtime.storage import SQLiteEventStore
from traffic_vn.schemas import (
    CameraStreamSpec,
    CameraTransitionSpec,
    MtmcConfig,
    MultiCamProfileConfig,
    TemporalVotingConfig,
)


class _FakeMultiDetRunner:
    """Deterministic TensorRunner outputting 1 car per stream at distinct positions."""

    backend_name = "fake_cpu"
    input_name = "images"
    output_name = "output0"
    input_shape = (None, 3, 480, 832)
    output_shape = (None, 10, 8400)
    param_count = 1_000_000

    def infer(self, batch: np.ndarray) -> np.ndarray:
        b = int(batch.shape[0])
        out = np.zeros((b, 10, 8400), dtype=np.float32)
        for i in range(b):
            # Place a high-conf car (class_id=1 -> idx 5) moving slightly across frames
            out[i, 0, 0] = 416.0
            out[i, 1, 0] = 280.0
            out[i, 2, 0] = 160.0
            out[i, 3, 0] = 120.0
            out[i, 5, 0] = 0.92
        return out


class _FakeLpdRunner:
    backend_name = "fake_cpu"
    input_name = "images"
    output_name = "output0"
    input_shape = (1, 3, 416, 416)
    output_shape = (1, 18, 3549)
    param_count = 1_000_000

    def infer(self, batch: np.ndarray) -> np.ndarray:
        out = np.zeros((batch.shape[0], 18, 3549), dtype=np.float32)
        # 1-line LpD (ch 4) centered in 416x416 crop with visibility=2.0
        out[0, 0, 0] = 208.0
        out[0, 1, 0] = 208.0
        out[0, 2, 0] = 160.0
        out[0, 3, 0] = 60.0
        out[0, 4, 0] = 0.95
        pts = [(128.0, 178.0), (288.0, 178.0), (288.0, 238.0), (128.0, 238.0)]
        for k, (px, py) in enumerate(pts):
            out[0, 6 + 3 * k, 0] = px
            out[0, 7 + 3 * k, 0] = py
            out[0, 8 + 3 * k, 0] = 2.0
        return out


class _FakeOcrRunner:
    backend_name = "fake_cpu"
    input_name = "images"
    output_name = "logits"
    input_shape = (1, 3, 40, 160)
    output_shape = (1, 40, 38)
    param_count = 1_000_000

    def __init__(self, plate_text: str = "30H12345") -> None:
        self._plate = plate_text

    def infer(self, batch: np.ndarray) -> np.ndarray:
        logits = np.full((batch.shape[0], 40, 38), -8.0, dtype=np.float32)
        logits[:, :, 0] = 6.0  # blank default
        for idx, ch in enumerate(self._plate):
            t = 2 + idx * 4
            c_idx = VN_OCR_ALPHABET.index(ch) + 1
            logits[:, t : t + 2, 0] = -8.0
            logits[:, t : t + 2, c_idx] = 8.0
        return logits


class _FakeReidRunner:
    backend_name = "fake_cpu"
    input_name = "images"
    output_name = "embedding"
    input_shape = (None, 3, 256, 192)
    output_shape = (None, 512)
    param_count = 1_000_000

    def __init__(self, base_vec: np.ndarray) -> None:
        self._vec = base_vec / max(1e-9, float(np.linalg.norm(base_vec)))

    def infer(self, batch: np.ndarray) -> np.ndarray:
        b = int(batch.shape[0])
        out = np.repeat(self._vec[None, :], b, axis=0).astype(np.float32)
        return out


def test_ocr_v2_budget_and_onnx_export(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")  # torch ships only with the `gpu` extra
    from traffic_vn.lpr.ocr_model import NanoPlateCRNNv2, build_ocr_model, export_ocr_onnx

    model = build_ocr_model("v2")
    assert isinstance(model, NanoPlateCRNNv2)
    params = sum(int(p.numel()) for p in model.parameters())
    assert 1_000_000 < params <= 2_000_000

    out = model(torch.zeros(2, 3, 40, 160))
    assert tuple(out.shape) == (2, 40, 1 + len(VN_OCR_ALPHABET))

    onnx_path = export_ocr_onnx(model, tmp_path / "ocr_v2.onnx", simplify=False)
    assert onnx_path.is_file()
    meta_path = tmp_path / "ocr_v2.onnx.meta.json"
    assert meta_path.is_file()
    assert '"arch": "v2"' in meta_path.read_text(encoding="utf-8")


def test_synth_vn_plates_valid_labels_and_shapes() -> None:
    crops, labels = generate_synthetic_vn_plates(24, out_wh=(160, 40), seed=123)
    assert len(crops) == 24
    assert len(labels) == 24
    for crop, lbl in zip(crops, labels, strict=True):
        assert crop.shape == (40, 160, 3)
        assert crop.dtype == np.uint8
        assert is_valid_vn_plate(lbl), f"Invalid generated plate: {lbl!r}"


def test_temporal_voter_fast_lock_respects_conf_and_agreement() -> None:
    cfg = TemporalVotingConfig(
        min_valid_votes=3,
        fast_lock_enabled=True,
        fast_lock_min_votes=2,
        fast_lock_min_conf=0.88,
    )
    voter = TemporalPlateVoter(cfg)

    def _probs_for(text: str, p_main: float) -> np.ndarray:
        arr = np.full((len(text), len(VN_OCR_ALPHABET)), (1.0 - p_main) / 36.0, dtype=np.float32)
        for i, ch in enumerate(text):
            arr[i, VN_OCR_ALPHABET.index(ch)] = p_main
        return arr

    # 2 low-conf reads (0.65 < 0.88) must NOT fast-lock
    s1 = voter.add_observation(
        1,
        raw_text="30H12345",
        corrected_text="30H12345",
        char_probs=_probs_for("30H12345", 0.65),
        quality_weight=0.8,
        is_valid_vn_regex=True,
    )
    s2 = voter.add_observation(
        1,
        raw_text="30H12345",
        corrected_text="30H12345",
        char_probs=_probs_for("30H12345", 0.65),
        quality_weight=0.8,
        is_valid_vn_regex=True,
    )
    assert s1.status == "PENDING"
    assert s2.status == "PENDING"

    # 2 high-conf agreeing reads (>= 0.88) MUST fast-lock
    voter.add_observation(
        2,
        raw_text="59Y173281",
        corrected_text="59Y173281",
        char_probs=_probs_for("59Y173281", 0.94),
        quality_weight=0.75,
        is_valid_vn_regex=True,
    )
    s_fast = voter.add_observation(
        2,
        raw_text="59Y173281",
        corrected_text="59Y173281",
        char_probs=_probs_for("59Y173281", 0.93),
        quality_weight=0.75,
        is_valid_vn_regex=True,
    )
    assert s_fast.status == "CONFIRMED"
    assert s_fast.locked is True
    assert s_fast.plate_text == "59Y173281"

    # 2 high-conf DISAGREEING reads must NOT fast-lock
    voter.add_observation(
        3,
        raw_text="30H12345",
        corrected_text="30H12345",
        char_probs=_probs_for("30H12345", 0.94),
        quality_weight=0.8,
        is_valid_vn_regex=True,
    )
    s_dis = voter.add_observation(
        3,
        raw_text="30H12346",
        corrected_text="30H12346",
        char_probs=_probs_for("30H12346", 0.94),
        quality_weight=0.8,
        is_valid_vn_regex=True,
    )
    assert s_dis.status == "PENDING"


def test_multicam_orchestrator_and_api_routes(tmp_path: Path) -> None:
    db_path = tmp_path / "mc.db"
    store = SQLiteEventStore(db_path)
    multi_hub = MultiCamFrameHub(["cam_a", "cam_b"])

    profile = MultiCamProfileConfig(
        profile_name="test_mc",
        backend="onnx_cpu",
        ingest_kind="opencv",
        enable_lpr=True,
        async_lpr=False,
        enable_reid_mtmc=True,
        reid_sync_interval_frames=2,
        vehicle_model_path="models/yolo11n_vn_v3.onnx",
        lpd_model_path="models/lpd_pose_4corner.onnx",
        ocr_model_path="models/lpr_ocr_nano.onnx",
        reid_model_path="models/osnet_ain_x0_5_vn.onnx",
        db_path=str(db_path),
        streams=[
            CameraStreamSpec(
                camera_id="cam_a",
                source_uri="dummy_a.mp4",
                camera_config_path="configs/cameras/vid1908_img0578.yaml",
            ),
            CameraStreamSpec(
                camera_id="cam_b",
                source_uri="dummy_b.mp4",
                camera_config_path="configs/cameras/vid1908_img0577.yaml",
            ),
        ],
        transitions=[
            CameraTransitionSpec(
                from_cam="cam_a",
                to_cam="cam_b",
                t_min_ms=0,
                t_max_ms=60000,
                mu_ms=5000.0,
                sigma_ms=4000.0,
            )
        ],
        mtmc=MtmcConfig(use_rust_gallery=False),
        lpr_voting=TemporalVotingConfig(fast_lock_enabled=True, min_valid_votes=2),
    )

    det = OnnxNanoDetector(
        runner=_FakeMultiDetRunner(),
        imgsz=(480, 832),
        conf_floor=0.20,
        class_mode="canonical",
    )
    vec = np.ones(512, dtype=np.float32)
    reid = NanoReIDEmbedder(runner=_FakeReidRunner(vec))

    orch = MultiCamEdgeOrchestrator(
        profile,
        frame_wh_by_cam={"cam_a": (1280, 720), "cam_b": (1280, 720)},
        fps_by_cam={"cam_a": 30.0, "cam_b": 30.0},
        store=store,
        multi_hub=multi_hub,
        encode_hud_jpeg=True,
        detector=det,
        lpd_runner=_FakeLpdRunner(),
        ocr_runner=_FakeOcrRunner("30H12345"),
        reid_embedder=reid,
    )

    frame_a = np.full((720, 1280, 3), 120, dtype=np.uint8)
    frame_b = np.full((720, 1280, 3), 140, dtype=np.uint8)
    # Draw crisp texture inside car box so Laplacian sharpness passes
    frame_a[220:340, 560:720] = 200
    frame_a[240:300:4, 580:700] = 20
    frame_b[220:340, 560:720] = 210
    frame_b[240:300:4, 580:700] = 25

    for fi in range(6):
        orch.process_batch(
            {
                "cam_a": (frame_a, fi, fi * 33),
                "cam_b": (frame_b, fi, 1000 + fi * 33),
            }
        )
    summary = orch.close()
    assert summary["total_global_tracks"] >= 1
    assert summary["confirmed_plates_by_cam"]["cam_a"] >= 1
    assert store.row_counts()["global_tracks"] >= 1
    assert store.row_counts()["confirmed_plates"] >= 1

    # Verify grid JPEG was generated and ALL camera tiles rendered (not waiting blanks)
    grid_seq, grid_jpg = multi_hub.get_grid_hub().wait_for_jpeg(0, timeout_sec=0.1)
    assert grid_seq >= 1 and grid_jpg is not None and len(grid_jpg) > 100
    grid_img = cv2.imdecode(np.frombuffer(grid_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert grid_img is not None
    gw = grid_img.shape[1]
    assert float(grid_img[:, : gw // 2].mean()) > 80.0
    assert float(grid_img[:, gw // 2 :].mean()) > 80.0

    app = create_app(store, multi_hub=multi_hub)
    client = TestClient(app)

    cams_res = client.get("/api/v1/cameras")
    assert cams_res.status_code == 200
    cams_data: dict[str, Any] = cams_res.json()
    assert cams_data["mode"] == "multi"
    assert cams_data["cameras"] == ["cam_a", "cam_b"]

    with client.stream("GET", "/api/v1/grid.mjpeg?max_frames=1") as resp:
        assert resp.status_code == 200
        assert b"--frame" in resp.read()

    with client.stream("GET", "/api/v1/cameras/cam_a/stream.mjpeg?max_frames=1") as resp:
        assert resp.status_code == 200
        assert b"--frame" in resp.read()

    assert client.get("/api/v1/cameras/unknown/stream.mjpeg?max_frames=1").status_code == 404

    # Calibration validate endpoint: valid quad + invalid collinear quad
    valid_req = {
        "image_wh": [1280, 720],
        "max_meters_per_pixel": 0.35,
        "points": [
            {"image_norm": [0.25, 0.55], "world_m": [-3.5, 25.0]},
            {"image_norm": [0.75, 0.55], "world_m": [3.5, 25.0]},
            {"image_norm": [0.85, 0.90], "world_m": [3.5, 5.0]},
            {"image_norm": [0.15, 0.90], "world_m": [-3.5, 5.0]},
        ],
    }
    ok_cal = client.post("/api/v1/calibration/validate", json=valid_req)
    assert ok_cal.status_code == 200
    assert ok_cal.json()["valid"] is True

    bad_req = {
        "image_wh": [1280, 720],
        "points": [
            {"image_norm": [0.2, 0.6], "world_m": [0.0, 10.0]},
            {"image_norm": [0.4, 0.6], "world_m": [2.0, 10.0]},
            {"image_norm": [0.6, 0.6], "world_m": [4.0, 10.0]},
            {"image_norm": [0.8, 0.6], "world_m": [6.0, 10.0]},
        ],
    }
    bad_cal = client.post("/api/v1/calibration/validate", json=bad_req)
    assert bad_cal.status_code == 422
    assert bad_cal.json()["error_code"] == "CV_CALIB_001"

    # Verify enable_reid_mtmc=False still prunes stale track metadata when detections disappear
    no_mtmc_profile = profile.model_copy(update={"enable_reid_mtmc": False, "enable_lpr": False})
    orch_nomtmc = MultiCamEdgeOrchestrator(
        no_mtmc_profile,
        frame_wh_by_cam={"cam_a": (1280, 720), "cam_b": (1280, 720)},
        fps_by_cam={"cam_a": 30.0, "cam_b": 30.0},
        detector=det,
        encode_hud_jpeg=False,
    )
    try:
        for fi in range(3):
            orch_nomtmc.process_batch(
                {"cam_a": (frame_a, fi, fi * 33), "cam_b": (frame_b, fi, fi * 33)}
            )
        assert len(orch_nomtmc._track_start_ms) >= 1
        empty_det = OnnxNanoDetector(
            runner=type(
                "_EmptyDetRunner",
                (),
                {
                    "backend_name": "fake_cpu",
                    "input_name": "images",
                    "output_name": "output0",
                    "input_shape": (None, 3, 480, 832),
                    "output_shape": (None, 10, 8400),
                    "param_count": 1_000_000,
                    "warmup": staticmethod(lambda *a, **k: None),
                    "infer": staticmethod(
                        lambda x: np.zeros((x.shape[0], 10, 8400), dtype=np.float32)
                    ),
                },
            )(),
            imgsz=(480, 832),
            conf_floor=0.20,
            class_mode="canonical",
        )
        orch_nomtmc.detector = empty_det
        for fi in range(3, 70):
            orch_nomtmc.process_batch(
                {"cam_a": (frame_a, fi, fi * 33), "cam_b": (frame_b, fi, fi * 33)}
            )
        assert orch_nomtmc._track_start_ms == {}
    finally:
        orch_nomtmc.close()

    # Verify async_hud=True renders mosaic JPEG off the main thread and shuts down cleanly
    async_hub = MultiCamFrameHub(["cam_a", "cam_b"])
    orch_async = MultiCamEdgeOrchestrator(
        profile,
        frame_wh_by_cam={"cam_a": (1280, 720), "cam_b": (1280, 720)},
        fps_by_cam={"cam_a": 30.0, "cam_b": 30.0},
        store=store,
        multi_hub=async_hub,
        encode_hud_jpeg=True,
        async_hud=True,
        detector=det,
        lpd_runner=_FakeLpdRunner(),
        ocr_runner=_FakeOcrRunner("30H12345"),
        reid_embedder=reid,
    )
    for fi in range(4):
        orch_async.process_batch(
            {
                "cam_a": (frame_a, fi, fi * 33),
                "cam_b": (frame_b, fi, 1000 + fi * 33),
            }
        )
    orch_async.close()
    assert orch_async._hud_thread is None
    aseq, ajpg = async_hub.get_grid_hub().wait_for_jpeg(0, timeout_sec=0.5)
    assert aseq >= 1 and ajpg is not None and len(ajpg) > 100

    # Verify async_reid=True + edge_multicam_gpu_realtime.yaml contract
    rt_cfg = load_multicam_profile("configs/edge_multicam_gpu_realtime.yaml")
    assert rt_cfg.target_width == 832 and rt_cfg.target_height == 480
    assert rt_cfg.detect_stride == 3 and rt_cfg.enable_lpr is False
    async_reid_profile = profile.model_copy(
        update={"enable_lpr": False, "async_lpr": False, "reid_sync_interval_frames": 2}
    )
    orch_reid = MultiCamEdgeOrchestrator(
        async_reid_profile,
        frame_wh_by_cam={"cam_a": (832, 480), "cam_b": (832, 480)},
        fps_by_cam={"cam_a": 30.0, "cam_b": 30.0},
        store=store,
        encode_hud_jpeg=False,
        async_reid=True,
        detector=det,
        reid_embedder=reid,
    )
    small_a = cv2.resize(frame_a, (832, 480))
    small_b = cv2.resize(frame_b, (832, 480))
    for fi in range(6):
        orch_reid.process_batch(
            {"cam_a": (small_a, fi, fi * 33), "cam_b": (small_b, fi, 1000 + fi * 33)}
        )
    summary_reid = orch_reid.close()
    assert orch_reid._reid_thread is None
    assert summary_reid["total_global_tracks"] >= 1
    store.close()
