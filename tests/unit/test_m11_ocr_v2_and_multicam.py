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
        use_rust_multicam_engine=False,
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


def test_multicam_overlay_eviction_and_video_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "ov.db"
    store = SQLiteEventStore(db_path)
    hub = MultiCamFrameHub(["cam_a", "cam_b"])

    profile = MultiCamProfileConfig(
        profile_name="test_ov",
        backend="onnx_cpu",
        ingest_kind="opencv",
        enable_lpr=False,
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
        transitions=[],
        mtmc=MtmcConfig(use_rust_gallery=False),
    )

    det = OnnxNanoDetector(
        runner=_FakeMultiDetRunner(),
        imgsz=(480, 832),
        conf_floor=0.20,
        class_mode="canonical",
    )
    reid = NanoReIDEmbedder(runner=_FakeReidRunner(np.ones(512, dtype=np.float32)))
    orch = MultiCamEdgeOrchestrator(
        profile,
        frame_wh_by_cam={"cam_a": (832, 480), "cam_b": (832, 480)},
        fps_by_cam={"cam_a": 30.0, "cam_b": 30.0},
        store=store,
        multi_hub=hub,
        encode_hud_jpeg=True,
        skip_hud_when_idle=True,
        async_hud=False,
        async_reid=False,
        detector=det,
        reid_embedder=reid,
    )

    evict_calls: list[int] = []
    assert orch.associator is not None
    orig_evict = orch.associator.evict_expired

    def _spy_evict(ts_ms: int) -> int:
        evict_calls.append(ts_ms)
        return orig_evict(ts_ms)

    monkeypatch.setattr(orch.associator, "evict_expired", _spy_evict)

    frame_a = np.full((480, 832, 3), 120, dtype=np.uint8)
    frame_b = np.full((480, 832, 3), 140, dtype=np.uint8)
    for fi in range(4):
        orch.process_batch(
            {"cam_a": (frame_a, fi, fi * 33), "cam_b": (frame_b, fi, fi * 33)},
            clip_time_by_cam={"cam_a": fi / 30.0, "cam_b": fi / 30.0},
        )
    orch.close()

    # Periodic gallery eviction ran on cadence flush and overlay published cleanly
    assert len(evict_calls) >= 1
    ov_seq, ov = hub.snapshot_overlay()
    assert ov_seq >= 4
    assert ov["cameras"]["cam_a"]["w"] == 832
    assert ov["cameras"]["cam_a"]["clip_t"] == pytest.approx(3 / 30.0, abs=0.01)
    assert len(ov["cameras"]["cam_a"]["tracks"]) >= 1
    first_trk = ov["cameras"]["cam_a"]["tracks"][0]
    assert len(first_trk) == 10
    assert isinstance(first_trk[8], float) and isinstance(first_trk[9], float)
    assert hub.grid_has_viewers is False

    # Video Plane route + WS overlay without bumping MJPEG grid viewers
    dummy_mp4 = tmp_path / "cam_a.mp4"
    dummy_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
    app = create_app(
        store,
        multi_hub=hub,
        video_sources={"cam_a": dummy_mp4},
        ws_poll_interval_sec=0.01,
    )
    with TestClient(app) as client:
        cams_res = client.get("/api/v1/cameras")
        assert cams_res.status_code == 200
        cams_json = cams_res.json()
        assert cams_json["video_urls"] == {"cam_a": "/api/v1/cameras/cam_a/video.mp4"}

        vid_ok = client.get("/api/v1/cameras/cam_a/video.mp4")
        assert vid_ok.status_code == 200
        assert vid_ok.headers["content-type"].startswith("video/mp4")

        vid_missing = client.get("/api/v1/cameras/unknown/video.mp4")
        assert vid_missing.status_code == 404

        with client.websocket_connect("/ws/live?include_frame=0&include_overlay=1") as ws:
            assert hub.grid_has_viewers is False
            msg = ws.receive_json()
            assert "overlay" in msg
            assert "cam_a" in msg["overlay"]["cameras"]
    assert hub.grid_has_viewers is False
    store.close()


def test_stagger_detect_and_sharded_profile_partition(tmp_path: Path) -> None:
    from traffic_vn.runtime.sharded_multicam import build_shard_profiles, partition_streams

    streams = [
        CameraStreamSpec(
            camera_id=f"cam_{i:02d}",
            source_uri=f"s{i}.mp4",
            camera_config_path="configs/cameras/vid1908_img0578.yaml",
        )
        for i in range(6)
    ]
    buckets = partition_streams(streams, 2)
    assert [len(b) for b in buckets] == [3, 3]
    assert [s.camera_id for s in buckets[0]] == ["cam_00", "cam_01", "cam_02"]
    assert [s.camera_id for s in buckets[1]] == ["cam_03", "cam_04", "cam_05"]

    profile = MultiCamProfileConfig(
        profile_name="scale_test",
        backend="onnx_cpu",
        ingest_kind="opencv",
        detect_stride=3,
        enable_lpr=False,
        async_lpr=False,
        enable_reid_mtmc=False,
        vehicle_model_path="v.onnx",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.onnx",
        db_path=str(tmp_path / "scale.db"),
        streams=streams,
        transitions=[
            CameraTransitionSpec(from_cam="cam_00", to_cam="cam_02", t_min_ms=0, t_max_ms=5000),
            CameraTransitionSpec(from_cam="cam_00", to_cam="cam_01", t_min_ms=0, t_max_ms=5000),
        ],
    )
    shards = build_shard_profiles(profile, 2)
    assert len(shards) == 2
    assert len(shards[0].transitions) == 2
    assert len(shards[1].transitions) == 0
    assert shards[0].db_path.endswith("scale_shard0.db")
    assert shards[1].db_path.endswith("scale_shard1.db")

    class _CountingDetRunner(_FakeMultiDetRunner):
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def infer(self, batch: np.ndarray) -> np.ndarray:
            self.batch_sizes.append(int(batch.shape[0]))
            return super().infer(batch)

    runner = _CountingDetRunner()
    det = OnnxNanoDetector(runner=runner, imgsz=(480, 832), conf_floor=0.20, class_mode="canonical")
    hub = MultiCamFrameHub([s.camera_id for s in streams])
    store = SQLiteEventStore(tmp_path / "stagger.db")
    orch = MultiCamEdgeOrchestrator(
        profile,
        frame_wh_by_cam={s.camera_id: (832, 480) for s in streams},
        fps_by_cam={s.camera_id: 30.0 for s in streams},
        store=store,
        multi_hub=hub,
        encode_hud_jpeg=False,
        stagger_detect=True,
        detector=det,
    )
    fr = np.full((480, 832, 3), 120, dtype=np.uint8)
    for fi in range(6):
        orch.process_batch({s.camera_id: (fr, fi, fi * 33) for s in streams})
    orch.close()
    store.close()
    # Pre-injected detector skips internal warmup; all 6 staggered ticks run 2 of 6 cameras
    assert runner.batch_sizes == [2, 2, 2, 2, 2, 2]

    # analytics_on_detect_only=True runs TrafficAnalyticsEngine only on detect frames
    ana_calls = 0
    orig_process = orch._analytics["cam_00"].process_frame

    def _spy_ana(*args: Any, **kwargs: Any) -> Any:
        nonlocal ana_calls
        ana_calls += 1
        return orig_process(*args, **kwargs)

    cb_events: list[dict[str, Any]] = []
    store_fast = SQLiteEventStore(tmp_path / "fast_ana.db")
    orch_fast = MultiCamEdgeOrchestrator(
        profile,
        frame_wh_by_cam={s.camera_id: (832, 480) for s in streams},
        fps_by_cam={s.camera_id: 30.0 for s in streams},
        store=store_fast,
        multi_hub=None,
        encode_hud_jpeg=False,
        stagger_detect=False,
        analytics_on_detect_only=True,
        overlay_callback=cb_events.append,
        detector=det,
        use_rust_multicam_engine=False,
    )
    orch_fast._analytics["cam_00"].process_frame = _spy_ana  # type: ignore[method-assign]
    for fi in range(6):
        res = orch_fast.process_batch({s.camera_id: (fr, fi, fi * 33) for s in streams})
        assert "cam_00" in res
    orch_fast.close()
    store_fast.close()
    # stride=3 over frames 0..5 detects on frames 0 and 3 -> exactly 2 analytics calls
    assert ana_calls == 2
    assert len(cb_events) == 6
    assert "cam_00" in cb_events[-1]["cameras"]
    assert "shard_agg_fps" in cb_events[-1]

    from traffic_vn.runtime.ingest import build_shared_nvdec_command

    cmd = build_shared_nvdec_command(
        ["a.mp4", "b.mp4", "c.mp4"],
        target_width=832,
        target_height=480,
        loop_sources=True,
    )
    assert cmd.count("-init_hw_device") == 1
    assert cmd.count("-stream_loop") == 3
    fc_idx = cmd.index("-filter_complex")
    assert "vstack=inputs=3[out]" in cmd[fc_idx + 1]
    assert "scale_cuda=832:480:format=nv12:interp_algo=bilinear" in cmd[fc_idx + 1]

    rtsp_cmd = build_shared_nvdec_command(
        ["rtsp://127.0.0.1:8554/cam_01"],
        target_width=832,
        target_height=480,
        loop_sources=True,
    )
    assert "-stream_loop" not in rtsp_cmd
    rtsp_idx = rtsp_cmd.index("-rtsp_transport")
    assert rtsp_cmd[rtsp_idx + 1] == "tcp"


def test_zero_copy_cuda_dispatch_crop_reid_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CUDA tensor dispatch, tiny-crop-only ReID extraction, and zero_copy_nvdec fallback."""
    from traffic_vn.runtime import nvdec_zero_copy
    from traffic_vn.runtime.multicam import run_multicam_edge_pipeline

    class _FakeCudaFrame:
        is_cuda = True

        def __init__(
            self,
            arr: np.ndarray,
            *,
            is_full: bool = True,
            stats: dict[str, int] | None = None,
        ) -> None:
            self._arr = arr
            self._is_full = is_full
            self.stats: dict[str, int] = stats if stats is not None else {"full": 0, "crop": 0}

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(int(d) for d in self._arr.shape)

        @property
        def ndim(self) -> int:
            return int(self._arr.ndim)

        def __getitem__(self, key: Any) -> _FakeCudaFrame:
            sub = self._arr[key]
            return _FakeCudaFrame(sub, is_full=False, stats=self.stats)

        def permute(self, *dims: int) -> _FakeCudaFrame:
            return _FakeCudaFrame(
                np.transpose(self._arr, dims), is_full=self._is_full, stats=self.stats
            )

        def flip(self, axis: int) -> _FakeCudaFrame:
            return _FakeCudaFrame(
                np.flip(self._arr, axis=axis), is_full=self._is_full, stats=self.stats
            )

        def detach(self) -> _FakeCudaFrame:
            return self

        def cpu(self) -> _FakeCudaFrame:
            key = "full" if self._is_full else "crop"
            self.stats[key] += 1
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeCudaDetRunner(_FakeMultiDetRunner):
        def __init__(self) -> None:
            self.cuda_batches: list[int] = []

        def infer_batch_cuda_rgb_letterbox(
            self,
            frames_cuda: Any,
            *,
            imgsz: int | tuple[int, int] = 640,
            conf_floor: float = 0.20,
            iou_thres: float = 0.45,
            max_det: int = 500,
            class_mode: str = "auto",
            pad_value: int = 114,
        ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
            _ = (imgsz, conf_floor, iou_thres, max_det, class_mode, pad_value)
            self.cuda_batches.append(len(frames_cuda))
            out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for _ in frames_cuda:
                boxes = np.array([[300.0, 200.0, 500.0, 360.0]], dtype=np.float32)
                confs = np.array([0.92], dtype=np.float32)
                cids = np.array([1], dtype=np.int64)
                out.append((boxes, confs, cids))
            return out

    cuda_runner = _FakeCudaDetRunner()
    det = OnnxNanoDetector(
        runner=cuda_runner,
        imgsz=(480, 832),
        conf_floor=0.20,
        class_mode="canonical",
    )
    rgb_chw = np.full((3, 480, 832), 140, dtype=np.uint8)
    rgb_chw[:, 210:350, 310:490] = 200
    f_cuda_0 = _FakeCudaFrame(rgb_chw)
    f_cuda_1 = _FakeCudaFrame(rgb_chw)

    det_res = det.predict_batch([f_cuda_0, f_cuda_1])
    assert cuda_runner.cuda_batches == [2]
    assert len(det_res) == 2
    assert len(det_res[0]) == 1

    class _FakeReidEmbedder:
        def __init__(self) -> None:
            self.crop_shapes: list[tuple[int, ...]] = []

        def predict_batch(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
            for c in crops_bgr:
                self.crop_shapes.append(tuple(int(d) for d in c.shape))
            out = np.zeros((len(crops_bgr), 512), dtype=np.float32)
            if len(crops_bgr) > 0:
                out[:, 0] = 1.0
            return out

    streams = [
        CameraStreamSpec(
            camera_id=f"cam_{i:02d}",
            source_uri=f"unused_{i}.mp4",
            camera_config_path="configs/cameras/vid1908_img0578.yaml",
        )
        for i in range(2)
    ]
    profile = MultiCamProfileConfig(
        profile_name="zc_unit",
        backend="onnx_cpu",
        ingest_kind="nvdec",
        target_width=832,
        target_height=480,
        detect_stride=1,
        enable_lpr=False,
        async_lpr=False,
        enable_reid_mtmc=True,
        vehicle_model_path="v.onnx",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.onnx",
        db_path=str(tmp_path / "zc.db"),
        streams=streams,
        transitions=[
            CameraTransitionSpec(from_cam="cam_00", to_cam="cam_01", t_min_ms=0, t_max_ms=5000)
        ],
    )
    reid_emb = _FakeReidEmbedder()
    store = SQLiteEventStore(tmp_path / "zc_orch.db")
    orch = MultiCamEdgeOrchestrator(
        profile,
        frame_wh_by_cam={s.camera_id: (832, 480) for s in streams},
        fps_by_cam={s.camera_id: 30.0 for s in streams},
        store=store,
        encode_hud_jpeg=False,
        async_hud=False,
        async_reid=False,
        detector=det,
        reid_embedder=reid_emb,  # type: ignore[arg-type]
    )
    orch.process_batch({"cam_00": (f_cuda_0, 0, 0), "cam_01": (f_cuda_1, 0, 0)})
    orch.close()
    store.close()
    # Confirm full CUDA frame never crossed to CPU, only tiny cropped patches for Re-ID!
    assert f_cuda_0.stats["full"] == 0
    assert f_cuda_1.stats["full"] == 0
    assert f_cuda_0.stats["crop"] >= 1
    assert f_cuda_1.stats["crop"] >= 1
    assert len(reid_emb.crop_shapes) >= 1
    assert all(sh[0] < 480 and sh[1] < 832 for sh in reid_emb.crop_shapes)

    # Zero-copy availability guard + fallback inside run_multicam_edge_pipeline
    import importlib.util as _importlib_util

    import traffic_vn.runtime.multicam as _multicam_mod

    monkeypatch.setattr(_importlib_util, "find_spec", lambda name: None)
    assert nvdec_zero_copy.is_pynvvideocodec_available() is False
    monkeypatch.setattr(
        _multicam_mod, "create_tensor_runner", lambda *a, **kw: _FakeMultiDetRunner()
    )

    fallback_clip = tmp_path / "tiny_fallback.mp4"
    fourcc_val: int = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(fallback_clip), fourcc_val, 30.0, (160, 120))
    for _ in range(3):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    fb_profile = MultiCamProfileConfig(
        profile_name="zc_fallback",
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
                camera_id="cam_fb",
                source_uri=str(fallback_clip),
                camera_config_path="configs/cameras/vid1908_img0578.yaml",
            )
        ],
    )
    summary = run_multicam_edge_pipeline(
        fb_profile,
        max_frames=2,
        encode_hud_jpeg=False,
        async_hud=False,
        async_reid=False,
        zero_copy_nvdec=True,
    )
    assert summary["total_frames_processed"] == 2


def test_high_density_220obj_and_ws_cams_filter(tmp_path: Path) -> None:
    """Verify >=220 obj/cam detect + stride-skip tracking, pruning, and ?cams= WS filter."""
    from traffic_vn.detectors.base import _fast_detection
    from traffic_vn.schemas import Detection

    class _CrowdDet:
        def __init__(self) -> None:
            self.dets: list[Detection] = [
                _fast_detection(
                    (
                        8.0 + (i % 22) * 36.5,
                        36.0 + (i // 22) * 36.0,
                        34.0 + (i % 22) * 36.5,
                        64.0 + (i // 22) * 36.0,
                    ),
                    0.92,
                    0,
                    "motorbike",
                )
                for i in range(225)
            ]

        def predict_batch(self, frames: Any) -> list[list[Detection]]:
            return [self.dets for _ in frames]

    streams = [
        CameraStreamSpec(
            camera_id=f"cam_{i + 1:02d}",
            source_uri=f"s{i}.mp4",
            camera_config_path="configs/cameras/vid1908_img0578.yaml",
        )
        for i in range(2)
    ]
    profile = MultiCamProfileConfig(
        profile_name="crowd_220",
        backend="onnx_cpu",
        ingest_kind="opencv",
        target_width=832,
        target_height=480,
        detect_stride=4,
        enable_lpr=False,
        async_lpr=False,
        enable_reid_mtmc=False,
        vehicle_model_path="v.onnx",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.onnx",
        db_path=str(tmp_path / "crowd.db"),
        streams=streams,
    )
    det = _CrowdDet()
    hub = MultiCamFrameHub([s.camera_id for s in streams])
    store = SQLiteEventStore(tmp_path / "crowd_orch.db")
    cb_events: list[dict[str, Any]] = []
    orch = MultiCamEdgeOrchestrator(
        profile,
        frame_wh_by_cam={s.camera_id: (832, 480) for s in streams},
        fps_by_cam={s.camera_id: 30.0 for s in streams},
        store=store,
        multi_hub=hub,
        encode_hud_jpeg=False,
        async_hud=False,
        async_reid=False,
        stagger_detect=False,
        analytics_on_detect_only=True,
        overlay_callback=cb_events.append,
        detector=det,  # type: ignore[arg-type]
    )
    fr = np.full((480, 832, 3), 120, dtype=np.uint8)
    for fi in range(10):
        if fi == 4:
            # Drop 25 detections on second detect tick and verify confirmed counts remain valid
            det.dets = det.dets[:200]
        res = orch.process_batch({s.camera_id: (fr, fi, fi * 33) for s in streams})
        if fi <= 3:
            assert res["cam_01"][1].active_tracks == 225
        elif fi >= 4:
            assert res["cam_01"][1].active_tracks >= 200
    assert len(cb_events) == 10
    assert all(ev["shard_active_tracks"] >= 400 for ev in cb_events)

    # Verify /ws/live?include_frame=0&include_overlay=1&cams=cam_01 filters cameras cleanly
    app = create_app(store, multi_hub=hub)
    client = TestClient(app)
    with client.websocket_connect("/ws/live?include_frame=0&include_overlay=1&cams=cam_01") as ws:
        msg = ws.receive_json()
        assert "telemetry" in msg
        assert set(msg["overlay"]["cameras"].keys()) == {"cam_01"}
    orch.close()
    store.close()


def test_grid_proxy_route_camera_lines_and_dirty_cam_seq(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from traffic_vn.api.app import create_app
    from traffic_vn.runtime.multicam import MultiCamFrameHub
    from traffic_vn.runtime.storage import SQLiteEventStore

    main_mp4 = tmp_path / "cam_01_main.mp4"
    grid_mp4 = tmp_path / "cam_01_grid.mp4"
    main_mp4.write_bytes(b"MAIN_MP4_BYTES")
    grid_mp4.write_bytes(b"GRID_MP4_BYTES")

    hub = MultiCamFrameHub(["cam_01", "cam_02"])
    store = SQLiteEventStore(tmp_path / "grid_ws.db")
    hub.publish_overlay(
        {
            "batch": 1,
            "telemetry": {"profile_name": "p", "backend": "b", "effective_fps": 30.0},
            "flow_totals": {},
            "cameras": {
                "cam_01": {
                    "w": 832,
                    "h": 480,
                    "clip_t": 0.1,
                    "fps": 30.0,
                    "tracks": [[1, 0, 10, 10, 50, 50, None, None, 0.0, 0.0]],
                    "lines": [[0, 100, 800, 100, "L1"]],
                },
                "cam_02": {
                    "w": 832,
                    "h": 480,
                    "clip_t": 0.1,
                    "fps": 30.0,
                    "tracks": [],
                    "lines": [[0, 200, 800, 200, "L2"]],
                },
            },
        }
    )
    seq1, cseqs1, filt1 = hub.snapshot_overlay_for_cams({"cam_01"})
    assert seq1 == 1
    assert cseqs1 == {"cam_01": 1}
    assert set(filt1["cameras"].keys()) == {"cam_01"}

    # Updating only cam_02 should NOT advance cam_01 dirty seq
    hub.publish_overlay(
        {
            "batch": 2,
            "cameras": {
                "cam_01": {
                    "w": 832,
                    "h": 480,
                    "clip_t": 0.1,
                    "fps": 30.0,
                    "tracks": [[1, 0, 10, 10, 50, 50, None, None, 0.0, 0.0]],
                },
                "cam_02": {
                    "w": 832,
                    "h": 480,
                    "clip_t": 0.2,
                    "fps": 30.0,
                    "tracks": [],
                },
            },
        }
    )
    seq2, cseqs2, _ = hub.snapshot_overlay_for_cams({"cam_01"})
    assert seq2 == 2
    assert cseqs2["cam_01"] == 1

    app = create_app(
        store,
        multi_hub=hub,
        video_sources={"cam_01": main_mp4},
        grid_video_sources={"cam_01": grid_mp4},
        camera_lines={"cam_01": [[0, 100, 800, 100, "L1"]]},
        ws_poll_interval_sec=0.01,
    )
    with TestClient(app) as client:
        cams = client.get("/api/v1/cameras").json()
        assert cams["camera_lines"]["cam_01"] == [[0, 100, 800, 100, "L1"]]
        assert client.get("/api/v1/cameras/cam_01/video.mp4").content == b"MAIN_MP4_BYTES"
        assert (
            client.get("/api/v1/cameras/cam_01/video.mp4?quality=grid").content == b"GRID_MP4_BYTES"
        )
        with client.websocket_connect(
            "/ws/live?include_frame=0&include_overlay=1&cams=cam_01"
        ) as ws:
            msg = ws.receive_json()
            assert "telemetry" not in msg["overlay"]
            assert "flow_totals" not in msg["overlay"]
            assert "lines" not in msg["overlay"]["cameras"]["cam_01"]
    store.close()


def test_quality_gate_split_parity_and_nv12_rgb_accuracy() -> None:
    import cv2

    from traffic_vn.reid.quality_gate import LazyQualityGate
    from traffic_vn.schemas import ReidConfig, TrackState

    cfg = ReidConfig()
    qg_monolith = LazyQualityGate(cfg)
    qg_split = LazyQualityGate(cfg)
    rng = np.random.default_rng(7)
    frame_bgr = rng.integers(20, 230, size=(480, 832, 3), dtype=np.uint8)
    tracks = [
        TrackState(
            track_id=10,
            frame_idx=0,
            ts_ms=0,
            xyxy=(100.0, 140.0, 220.0, 310.0),
            conf=0.88,
            class_id=1,
            age_frames=1,
            time_since_update=0,
        ),
        TrackState(
            track_id=11,
            frame_idx=0,
            ts_ms=0,
            xyxy=(400.0, 180.0, 480.0, 290.0),
            conf=0.79,
            class_id=0,
            age_frames=1,
            time_since_update=0,
        ),
    ]
    mono = qg_monolith.select(frame_bgr, tracks, frame_idx=0, ts_ms=0, frame_wh=(832, 480))
    survs = qg_split.select_geometry_candidates(tracks, frame_idx=0, ts_ms=0, frame_wh=(832, 480))
    assert len(survs) == len(mono) == 2
    laps = []
    for s in survs:
        patch = cv2.resize(
            frame_bgr[s.iy1 : s.iy2, s.ix1 : s.ix2], (96, 96), interpolation=cv2.INTER_AREA
        )
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        laps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
    split_cands = [
        c for _, c in qg_split.finalize_candidates_with_sharpness(survs, laps, frame_idx=0, ts_ms=0)
    ]
    assert [c.track_id for c in split_cands] == [c.track_id for c in mono]
    assert [c.quality for c in split_cands] == [c.quality for c in mono]
    assert [c.reason for c in split_cands] == [c.reason for c in mono]

    # Verify nv12_to_rgb_chw (PyTorch fallback + CUDA Triton if present) vs OpenCV NV12
    import importlib
    import importlib.util

    if importlib.util.find_spec("torch") is not None:
        torch = importlib.import_module("torch")
        from traffic_vn.runtime.nv12_triton import nv12_to_rgb_chw

        nv12_np = rng.integers(16, 235, size=(72, 64), dtype=np.uint8)
        rgb_cv = cv2.cvtColor(nv12_np, cv2.COLOR_YUV2RGB_NV12).astype(np.float32)
        rgb_t = nv12_to_rgb_chw(torch.from_numpy(nv12_np), scale=1.0, dtype=torch.float32)
        assert float(np.mean(np.abs(rgb_t.numpy().transpose(1, 2, 0) - rgb_cv))) < 2.0
        if torch.cuda.is_available():
            rgb_cu = nv12_to_rgb_chw(
                torch.from_numpy(nv12_np).cuda(), scale=1.0, dtype=torch.float32
            )
            assert float(np.mean(np.abs(rgb_cu.cpu().numpy().transpose(1, 2, 0) - rgb_cv))) < 2.0


def test_sharded_live_coordinator_unifies_cross_shard_mtmc_in_single_store(tmp_path: Path) -> None:
    import threading
    import time

    from traffic_vn.mtmc.associator import TrackletObservation
    from traffic_vn.runtime.multicam import MultiCamEdgeOrchestrator, MultiCamFrameHub
    from traffic_vn.runtime.sharded_multicam import ShardedLiveCoordinator
    from traffic_vn.runtime.storage import SQLiteEventStore
    from traffic_vn.schemas import CameraTransitionSpec, MtmcConfig

    db_path = tmp_path / "unified.db"
    profile = MultiCamProfileConfig(
        profile_name="unified_mtmc",
        backend="onnx_cpu",
        ingest_kind="opencv",
        enable_lpr=False,
        enable_reid_mtmc=True,
        vehicle_model_path="v.onnx",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.onnx",
        db_path=str(db_path),
        streams=[
            CameraStreamSpec(
                camera_id="cam_01",
                source_uri="s1.mp4",
                camera_config_path="configs/cameras/vid1908_img0578.yaml",
            ),
            CameraStreamSpec(
                camera_id="cam_02",
                source_uri="s2.mp4",
                camera_config_path="configs/cameras/vid1908_img0577.yaml",
            ),
        ],
        transitions=[
            CameraTransitionSpec(
                from_cam="cam_01",
                to_cam="cam_02",
                t_min_ms=500,
                t_max_ms=10_000,
                mu_ms=3000.0,
                sigma_ms=1500.0,
                distance_m=50.0,
            )
        ],
        mtmc=MtmcConfig(use_rust_gallery=False),
    )
    hub = MultiCamFrameHub(["cam_01", "cam_02"])
    store = SQLiteEventStore(db_path)
    coord = ShardedLiveCoordinator(profile, multi_hub=hub, store=store, num_shards=2)
    assert coord.associator is not None

    emb = np.zeros(512, dtype=np.float32)
    emb[0] = 1.0
    attr = np.full(16, 1.0 / 16.0, dtype=np.float32)
    obs1 = TrackletObservation(
        uid="cam_01:1",
        camera_id="cam_01",
        track_id=1,
        class_name="car",
        t_start_ms=0,
        t_end_ms=1000,
        emb=emb,
        alt_emb=None,
        part_vis=(1.0, 1.0),
        attr_hist=attr,
        world_xy_m=(0.0, 0.0),
        quality=0.9,
    )
    obs2 = TrackletObservation(
        uid="cam_02:7",
        camera_id="cam_02",
        track_id=7,
        class_name="car",
        t_start_ms=3500,
        t_end_ms=4500,
        emb=emb,
        alt_emb=None,
        part_vis=(1.0, 1.0),
        attr_hist=attr,
        world_xy_m=(50.0, 0.0),
        quality=0.9,
    )
    coord._mtmc_queues[0].put(
        {"obs": [MultiCamEdgeOrchestrator._serialize_obs(obs1)], "evict": True}
    )
    coord._mtmc_queues[1].put(
        {"obs": [MultiCamEdgeOrchestrator._serialize_obs(obs2)], "evict": True}
    )

    th = threading.Thread(target=coord._mtmc_store_loop, daemon=True)
    th.start()
    time.sleep(0.15)
    coord._local_stop.set()
    th.join(timeout=1.5)

    counts = store.row_counts()
    assert counts["global_tracks"] == 1
    assert counts["tracklet_links"] == 2
    assert coord._global_id_map[("cam_01", 1)] == coord._global_id_map[("cam_02", 7)] == "G-00001"
    store.close()


def test_postprocess_traffic_arrays_matches_detection_postprocess() -> None:
    from traffic_vn.detectors.base import (
        postprocess_traffic_arrays,
        postprocess_traffic_detections,
        sanitize_raw_detections,
    )

    boxes = np.array(
        [
            [100.0, 100.0, 200.0, 200.0],
            [101.0, 101.0, 199.0, 199.0],
            [300.0, 120.0, 380.0, 220.0],
            [305.0, 125.0, 375.0, 215.0],
        ],
        dtype=np.float32,
    )
    confs = np.array([0.92, 0.80, 0.78, 0.55], dtype=np.float32)
    cids = np.array([1, 1, 1, 2], dtype=np.int64)
    ref = postprocess_traffic_detections(
        sanitize_raw_detections(boxes, confs, cids, 832, 480),
        same_class_iou_thres=0.60,
        suppress_riders=False,
    )
    packed_b, packed_c = postprocess_traffic_arrays(
        boxes,
        confs,
        cids,
        832,
        480,
        traffic_postprocess=True,
        same_class_iou_thres=0.60,
        suppress_riders=False,
    )
    assert len(packed_b) == len(ref)
    assert packed_c.tolist() == [int(d.class_id) for d in ref]
    for row, det in zip(packed_b.tolist(), ref, strict=True):
        assert np.allclose(row[:4], det.xyxy, atol=1e-4)
        assert abs(row[4] - det.conf) < 1e-5


def test_rust_multicam_engine_parity_with_python_analytics(tmp_path: Path) -> None:
    import yaml

    from traffic_vn.detectors.base import BaseDetector
    from traffic_vn.runtime.multicam import MultiCamEdgeOrchestrator
    from traffic_vn.schemas import Detection

    cam_yaml = tmp_path / "cam_parity.yaml"
    cam_yaml.write_text(
        yaml.safe_dump(
            {
                "camera_id": "cam_p",
                "calibration_mode": "approximate_urban_lane_3_5m",
                "reference_width": 1000,
                "reference_height": 1000,
                "default_speed_limit_kmh": 50.0,
                "correspondences": [
                    {"image_norm": [0.0, 0.0], "world_m": [0.0, 0.0]},
                    {"image_norm": [1.0, 0.0], "world_m": [100.0, 0.0]},
                    {"image_norm": [1.0, 1.0], "world_m": [100.0, 100.0]},
                    {"image_norm": [0.0, 1.0], "world_m": [0.0, 100.0]},
                ],
                "counting_lines": [
                    {
                        "line_id": "L0",
                        "p1_norm": [0.0, 0.25],
                        "p2_norm": [1.0, 0.25],
                        "in_label": "in",
                        "out_label": "out",
                        "countable_classes": [0, 1],
                        "cooldown_sec": 2.0,
                        "min_step_px": 1.0,
                    }
                ],
                "lane_zones": [
                    {
                        "zone_id": "Z0",
                        "polygon_norm": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                        "allowed_classes": [1],
                        "allowed_direction_world": [0.0, -1.0],
                        "speed_limit_kmh": 40.0,
                    }
                ],
                "violations": {
                    "wrong_way_min_frames": 3,
                    "overspeed_min_frames": 3,
                    "wrong_lane_min_frames": 3,
                    "wrong_lane_min_sec": 0.2,
                },
            }
        ),
        encoding="utf-8",
    )

    class _SeqDet(BaseDetector):
        model_name = "seq"
        param_count = 1
        backend = "cpu"

        def __init__(self) -> None:
            self._idx = 0

        def warmup(self, iters: int = 1) -> None:
            return None

        def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
            return []

        def predict_batch(self, frames_bgr: Any, **kwargs: Any) -> list[list[Detection]]:
            f = self._idx
            self._idx += 1
            y2 = 220.0 + f * 20.0
            det = Detection(
                xyxy=(480.0, y2 - 40.0, 520.0, y2), conf=0.90, class_id=0, class_name="motorbike"
            )
            return [[det] for _ in frames_bgr]

    profile = MultiCamProfileConfig(
        profile_name="parity",
        backend="onnx_cpu",
        ingest_kind="opencv",
        detect_stride=1,
        enable_lpr=False,
        enable_reid_mtmc=False,
        vehicle_model_path="v.onnx",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.onnx",
        streams=[
            CameraStreamSpec(
                camera_id="cam_p", source_uri="s.mp4", camera_config_path=str(cam_yaml)
            )
        ],
    )
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
    det_py: Any = _SeqDet()
    orch_py = MultiCamEdgeOrchestrator(
        profile,
        frame_wh_by_cam={"cam_p": (1000, 1000)},
        detector=det_py,
        encode_hud_jpeg=False,
        analytics_on_detect_only=False,
    )
    orch_py._rust_engine = None
    det_rs: Any = _SeqDet()
    orch_rs = MultiCamEdgeOrchestrator(
        profile,
        frame_wh_by_cam={"cam_p": (1000, 1000)},
        detector=det_rs,
        encode_hud_jpeg=False,
        analytics_on_detect_only=False,
    )
    assert orch_rs._rust_engine is not None

    py_flows, rs_flows = 0, 0
    py_viols: list[str] = []
    rs_viols: list[str] = []
    for f in range(10):
        ts = 1000 + f * 100
        res_py = orch_py.process_batch({"cam_p": (frame, f, ts)})["cam_p"][0]
        res_rs = orch_rs.process_batch({"cam_p": (frame, f, ts)})["cam_p"][0]
        py_flows += len(res_py.new_flow_events)
        rs_flows += len(res_rs.new_flow_events)
        py_viols.extend(v.violation_type for v in res_py.new_violations)
        rs_viols.extend(v.violation_type for v in res_rs.new_violations)

    assert py_flows == rs_flows == 1
    assert set(py_viols) == set(rs_viols) == {"WRONG_WAY", "WRONG_LANE", "OVERSPEED"}
    assert orch_py._latest_flows["cam_p"] == orch_rs._latest_flows["cam_p"]
