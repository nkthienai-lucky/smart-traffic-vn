"""Regression unit tests for Milestone M12 runtime, storage, TRT, MTMC, and homography fixes."""

from __future__ import annotations

import importlib
import sys
import tracemalloc
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from traffic_vn.analytics.homography import HomographyProjector
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.mtmc.associator import _compute_masked_jaccard
from traffic_vn.mtmc.topology import CameraProjector
from traffic_vn.reid.embedder import NanoReIDEmbedder
from traffic_vn.runtime import multicam as multicam_mod
from traffic_vn.runtime import pipeline as pipeline_mod
from traffic_vn.runtime.multicam import MultiCamEdgeOrchestrator, run_multicam_edge_pipeline
from traffic_vn.runtime.pipeline import EdgeTrafficPipeline, run_edge_pipeline_on_source
from traffic_vn.runtime.storage import SQLiteEventStore
from traffic_vn.schemas import (
    CameraCalibrationConfig,
    CameraStreamSpec,
    EdgeProfileConfig,
    FlowCountEvent,
    GlobalTrackLink,
    HomographyCorrespondence,
    MtmcConfig,
    MultiCamProfileConfig,
    PlateAnomalyEvent,
    SpeedConfig,
    TelemetrySnapshot,
    TrackPlateState,
    ViolationEvent,
    ViolationPlateUpdate,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CAM_A_YAML = str(_REPO_ROOT / "configs" / "cameras" / "vid1908_img0578.yaml")
_CAM_B_YAML = str(_REPO_ROOT / "configs" / "cameras" / "vid1908_img0577.yaml")


class _ToggleCarDetRunner:
    """Fake detector emitting 1 car while enabled, then 0 detections when disabled."""

    backend_name = "fake_cpu"
    input_name = "images"
    output_name = "output0"
    input_shape = (None, 3, 480, 832)
    output_shape = (None, 10, 8400)
    param_count = 1_000_000

    def __init__(self) -> None:
        self.emit_car = True
        self.batch_calls = 0

    def infer(self, batch: np.ndarray) -> np.ndarray:
        self.batch_calls += 1
        b = int(batch.shape[0])
        out = np.zeros((b, 10, 8400), dtype=np.float32)
        if self.emit_car:
            for i in range(b):
                out[i, 0, 0] = 416.0
                out[i, 1, 0] = 280.0
                out[i, 2, 0] = 160.0
                out[i, 3, 0] = 120.0
                out[i, 5, 0] = 0.92
        return out


class _FakeReidRunner:
    backend_name = "fake_cpu"
    input_name = "images"
    output_name = "embedding"
    input_shape = (None, 3, 256, 192)
    output_shape = (None, 512)
    param_count = 1_000_000

    def __init__(self, vec: np.ndarray) -> None:
        self._vec = vec / max(1e-9, float(np.linalg.norm(vec)))

    def infer(self, batch: np.ndarray) -> np.ndarray:
        return np.repeat(self._vec[None, :], int(batch.shape[0]), axis=0).astype(np.float32)


def _textured_frame(val: int = 130) -> np.ndarray:
    frame = np.full((720, 1280, 3), val, dtype=np.uint8)
    frame[220:340, 560:720] = 205
    frame[240:300:4, 580:700] = 25
    return frame


def test_multicam_exited_track_flushes_to_mtmc_before_pooler_prune(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "exit_flush.db"
    store = SQLiteEventStore(db_path)
    det_runner = _ToggleCarDetRunner()
    det = OnnxNanoDetector(
        runner=det_runner, imgsz=(480, 832), conf_floor=0.20, class_mode="canonical"
    )
    vec = np.ones(512, dtype=np.float32)
    reid = NanoReIDEmbedder(runner=_FakeReidRunner(vec))

    profile = MultiCamProfileConfig(
        profile_name="m12_exit",
        backend="onnx_cpu",
        ingest_kind="opencv",
        enable_lpr=False,
        async_lpr=False,
        enable_reid_mtmc=True,
        reid_sync_interval_frames=200,  # Prevent periodic re-sync before track exits
        vehicle_model_path="models/yolo11n_vn_v3.onnx",
        lpd_model_path="models/lpd_pose_4corner.onnx",
        ocr_model_path="models/lpr_ocr_nano.onnx",
        reid_model_path="models/osnet_ain_x0_5_vn.onnx",
        db_path=str(db_path),
        streams=[
            CameraStreamSpec(camera_id="cam_a", source_uri="a.mp4", camera_config_path=_CAM_A_YAML),
        ],
        mtmc=MtmcConfig(use_rust_gallery=False),
    )

    orch = MultiCamEdgeOrchestrator(
        profile,
        frame_wh_by_cam={"cam_a": (1280, 720)},
        fps_by_cam={"cam_a": 30.0},
        store=store,
        detector=det,
        reid_embedder=reid,
    )
    try:
        assert orch.associator is not None
        seen_batches: list[tuple[int, list[Any]]] = []
        orig_associate_batch = orch.associator.associate_batch

        def _spy_associate(obs_list: Any) -> Any:
            seen_batches.append((orch._batches_processed, list(obs_list)))
            return orig_associate_batch(obs_list)

        monkeypatch.setattr(orch.associator, "associate_batch", _spy_associate)

        frame = _textured_frame()
        # Frames 0..3: track confirms, acquires pooler prototype, syncs once at frame 0/2
        for fi in range(4):
            orch.process_batch({"cam_a": (frame, fi, fi * 33)})
        assert len(orch._track_start_ms) == 1
        batches_before_exit = len(seen_batches)

        # Remove detections so track goes lost and exits before frame 200
        det_runner.emit_car = False
        for fi in range(4, 70):
            orch.process_batch({"cam_a": (frame, fi, fi * 33)})

        assert orch._track_start_ms == {}
        assert len(seen_batches) > batches_before_exit
        exit_obs = seen_batches[-1][1]
        assert len(exit_obs) == 1
        assert exit_obs[0].emb.shape == (512,)
        assert float(np.linalg.norm(exit_obs[0].emb)) > 0.99
    finally:
        orch.close()
        store.close()


def test_multicam_detect_stride_skips_detector_and_uses_predict_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "stride.db"
    det_runner = _ToggleCarDetRunner()
    det = OnnxNanoDetector(
        runner=det_runner, imgsz=(480, 832), conf_floor=0.20, class_mode="canonical"
    )
    profile = MultiCamProfileConfig(
        profile_name="m12_stride",
        backend="onnx_cpu",
        ingest_kind="opencv",
        detect_stride=3,
        enable_lpr=False,
        async_lpr=False,
        enable_reid_mtmc=False,
        vehicle_model_path="models/yolo11n_vn_v3.onnx",
        lpd_model_path="models/lpd_pose_4corner.onnx",
        ocr_model_path="models/lpr_ocr_nano.onnx",
        reid_model_path="models/osnet_ain_x0_5_vn.onnx",
        db_path=str(db_path),
        streams=[
            CameraStreamSpec(camera_id="cam_a", source_uri="a.mp4", camera_config_path=_CAM_A_YAML),
            CameraStreamSpec(camera_id="cam_b", source_uri="b.mp4", camera_config_path=_CAM_B_YAML),
        ],
    )
    orch = MultiCamEdgeOrchestrator(
        profile,
        frame_wh_by_cam={"cam_a": (1280, 720), "cam_b": (1280, 720)},
        fps_by_cam={"cam_a": 30.0, "cam_b": 30.0},
        detector=det,
        use_rust_multicam_engine=False,
    )
    try:
        frame_a = _textured_frame(120)
        frame_b = _textured_frame(140)
        predict_only_calls = 0
        orig_predict_only = orch._trackers["cam_a"].predict_only

        def _spy_predict_only(*args: Any, **kwargs: Any) -> Any:
            nonlocal predict_only_calls
            assert kwargs.get("is_stride_skip") is True
            predict_only_calls += 1
            return orig_predict_only(*args, **kwargs)

        monkeypatch.setattr(orch._trackers["cam_a"], "predict_only", _spy_predict_only)

        snaps = []
        for fi in range(7):
            res = orch.process_batch(
                {"cam_a": (frame_a, fi, fi * 33), "cam_b": (frame_b, fi, fi * 33)}
            )
            snaps.append(res["cam_a"][1])

        # Only frames 0, 3, 6 run the detector; frames 1, 2, 4, 5 skip via predict_only.
        assert det_runner.batch_calls == 3
        assert predict_only_calls == 4
        assert snaps[-1].detector_runs == 3
        assert snaps[1].active_tracks >= 1
    finally:
        orch.close()


def test_multicam_runner_handles_heterogeneous_streams_and_empty_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeFrame:
        def __init__(self, frame_bgr: np.ndarray, idx: int) -> None:
            self.frame_bgr = frame_bgr
            self.frame_idx = idx
            self.ts_ms = idx * 33

    class _FakeSource:
        def __init__(self, n_frames: int) -> None:
            self.width = 1280
            self.height = 720
            self.fps = 30.0
            self.active_kind = "fake"
            self.closed = False
            self._n = n_frames

        def __iter__(self) -> Any:
            fr = _textured_frame()
            for i in range(self._n):
                yield _FakeFrame(fr, i)

        def close(self) -> None:
            self.closed = True

    class _FakeOrch:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.batches: list[list[str]] = []
            self.closed = False

        def process_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
            self.batches.append(sorted(batch.keys()))
            return {}

        def close(self) -> dict[str, Any]:
            self.closed = True
            return {"total_frames_processed": sum(len(b) for b in self.batches)}

    created_orch: list[_FakeOrch] = []

    def _make_orch(*args: Any, **kwargs: Any) -> _FakeOrch:
        o = _FakeOrch(*args, **kwargs)
        created_orch.append(o)
        return o

    monkeypatch.setattr(multicam_mod, "MultiCamEdgeOrchestrator", _make_orch)

    import traffic_vn.runtime.ingest as ingest_mod

    counts = {"a.mp4": [2], "b.mp4": [5]}

    def _fake_create_src(uri: str, **kwargs: Any) -> _FakeSource:
        n = counts[uri].pop(0) if counts[uri] else 0
        return _FakeSource(n)

    monkeypatch.setattr(ingest_mod, "create_video_source", _fake_create_src)

    profile = MultiCamProfileConfig(
        profile_name="m12_stream_len",
        backend="onnx_cpu",
        ingest_kind="opencv",
        enable_lpr=False,
        enable_reid_mtmc=False,
        vehicle_model_path="v.onnx",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.onnx",
        db_path=str(tmp_path / "run.db"),
        streams=[
            CameraStreamSpec(camera_id="cam_a", source_uri="a.mp4", camera_config_path=_CAM_A_YAML),
            CameraStreamSpec(camera_id="cam_b", source_uri="b.mp4", camera_config_path=_CAM_B_YAML),
        ],
    )

    # Without loop_sources: cam_a ends at 2, cam_b continues through 5 frames
    summary = run_multicam_edge_pipeline(profile, loop_sources=False)
    assert summary["total_frames_processed"] == 7
    assert created_orch[-1].batches == [
        ["cam_a", "cam_b"],
        ["cam_a", "cam_b"],
        ["cam_b"],
        ["cam_b"],
        ["cam_b"],
    ]

    # With loop_sources=True and reopened source returning 0 frames: terminates cleanly
    counts = {"a.mp4": [1, 0], "b.mp4": [2, 0]}
    summary2 = run_multicam_edge_pipeline(profile, loop_sources=True)
    assert summary2["total_frames_processed"] == 3
    assert created_orch[-1].closed is True


def test_pipeline_startup_failure_cleans_up_and_close_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    class _FakeSrc:
        width = 640
        height = 360
        fps = 30.0
        active_kind = "fake"

        def __iter__(self) -> Any:
            return iter(())

        def close(self) -> None:
            events.append("src.close")

    class _FakeRerun:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def close(self) -> None:
            events.append("rerun.close")

    import traffic_vn.runtime.ingest as ingest_mod

    monkeypatch.setattr(ingest_mod, "create_video_source", lambda *a, **k: _FakeSrc())
    monkeypatch.setattr(pipeline_mod, "RerunTrafficSink", _FakeRerun)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("model load failure")

    monkeypatch.setattr(pipeline_mod, "EdgeTrafficPipeline", _boom)

    db_path = tmp_path / "fail_startup.db"
    prof = EdgeProfileConfig(
        profile_name="m12_pipe",
        backend="onnx_cpu",
        ingest_kind="opencv",
        enable_lpr=False,
        camera_config_path=_CAM_A_YAML,
        vehicle_model_path="v.onnx",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        db_path=str(db_path),
        rerun_rrd_path=str(tmp_path / "out.rrd"),
    )
    with pytest.raises(RuntimeError, match="model load failure"):
        run_edge_pipeline_on_source(prof, "dummy.mp4")

    # LIFO cleanup closed rerun_sink and src even though EdgeTrafficPipeline.__init__ raised
    assert events == ["rerun.close", "src.close"]

    # Verify EdgeTrafficPipeline.close() is idempotent
    class _FakeAsyncWorker:
        def __init__(self) -> None:
            self.close_calls = 0

        def wait_idle(self, timeout_sec: float = 1.5) -> None:
            pass

        def latest_states(self) -> dict[int, TrackPlateState]:
            return {}

        def close(self) -> None:
            self.close_calls += 1

    p = EdgeTrafficPipeline.__new__(EdgeTrafficPipeline)
    p._closed = False
    fake_worker = _FakeAsyncWorker()
    p._async_lpr = fake_worker  # type: ignore[assignment]
    p.store = None
    p._confirmed_plate_track_ids = set()
    p._last_frame_idx = 0
    p.close()
    p.close()
    assert fake_worker.close_calls == 1


def _dense_masked_jaccard_ref(
    sim_mat: np.ndarray,
    cannot_link: np.ndarray,
    *,
    k1: int = 20,
    k2: int = 6,
    lambda_val: float = 0.30,
) -> np.ndarray:
    n = int(sim_mat.shape[0])
    if n <= 1:
        return np.zeros((n, n), dtype=np.float64)
    orig_dist = np.clip(1.0 - sim_mat.astype(np.float64), 0.0, 2.0)
    orig_dist = np.where(cannot_link, 10.0, orig_dist)
    np.fill_diagonal(orig_dist, 0.0)
    k1_eff = min(max(1, k1), n)
    order = np.argsort(orig_dist, axis=1, kind="mergesort")
    k_recip_list: list[np.ndarray] = []
    for i in range(n):
        fwd = set(order[i, : k1_eff + 1].tolist())
        recip = {
            c for c in fwd if i in set(order[c, : k1_eff + 1].tolist()) and not cannot_link[i, c]
        }
        recip.add(i)
        expanded = set(recip)
        for c in recip:
            half = max(1, round(k1_eff / 2))
            cfwd = set(order[c, : half + 1].tolist())
            crec = {
                q for q in cfwd if c in set(order[q, : half + 1].tolist()) and not cannot_link[c, q]
            }
            if len(crec & recip) >= (2.0 / 3.0) * len(crec):
                expanded.update(crec)
        k_recip_list.append(np.array(sorted(expanded), dtype=np.int64))
    v = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        idx = k_recip_list[i]
        weights = np.exp(-orig_dist[i, idx])
        v[i, idx] = weights / max(1e-12, float(np.sum(weights)))
    k2_eff = min(max(1, k2), n)
    if k2_eff > 1:
        v_qe = np.zeros_like(v)
        for i in range(n):
            nbrs = [int(c) for c in order[i, :k2_eff] if not cannot_link[i, int(c)]]
            v_qe[i] = np.mean(v[nbrs], axis=0) if nbrs else v[i]
        v = v_qe
    min_sum = np.minimum(v[:, None, :], v[None, :, :]).sum(axis=2)
    max_sum = np.maximum(v[:, None, :], v[None, :, :]).sum(axis=2)
    jaccard = 1.0 - (min_sum / np.maximum(1e-12, max_sum))
    norm_orig = orig_dist / max(1e-6, float(np.max(np.where(cannot_link, 0.0, orig_dist))) or 1.0)
    blended = (1.0 - lambda_val) * jaccard + lambda_val * np.clip(norm_orig, 0.0, 1.0)
    blended = 0.5 * (blended + blended.T)
    blended = np.where(cannot_link, 1.0, blended)
    np.fill_diagonal(blended, 0.0)
    return np.clip(blended, 0.0, 1.0)


def test_sparse_masked_jaccard_exact_parity_and_low_memory() -> None:
    rng = np.random.default_rng(42)
    for n, k1, k2 in [(1, 20, 6), (12, 5, 3), (64, 20, 6), (64, 80, 1)]:
        emb = rng.normal(size=(n, 32))
        emb /= np.maximum(1e-9, np.linalg.norm(emb, axis=1, keepdims=True))
        sim = emb @ emb.T
        mask = rng.random((n, n)) < 0.25
        mask = mask | mask.T
        np.fill_diagonal(mask, False)

        got = _compute_masked_jaccard(sim, mask, k1=k1, k2=k2)
        ref = _dense_masked_jaccard_ref(sim, mask, k1=k1, k2=k2)
        assert np.allclose(got, ref, atol=1e-12)

    # All cannot-link except diagonal
    n_cl = 16
    sim_cl = np.ones((n_cl, n_cl), dtype=np.float64)
    mask_cl = np.ones((n_cl, n_cl), dtype=bool)
    np.fill_diagonal(mask_cl, False)
    assert np.allclose(
        _compute_masked_jaccard(sim_cl, mask_cl),
        _dense_masked_jaccard_ref(sim_cl, mask_cl),
        atol=1e-12,
    )

    # Memory bound on N=350 (dense O(N^3) would require ~343MB; O(N^2) uses < 32MB)
    n_big = 350
    emb_big = rng.normal(size=(n_big, 16))
    emb_big /= np.linalg.norm(emb_big, axis=1, keepdims=True)
    sim_big = emb_big @ emb_big.T
    mask_big = np.zeros((n_big, n_big), dtype=bool)
    tracemalloc.start()
    try:
        out_big = _compute_masked_jaccard(sim_big, mask_big, k1=20, k2=6)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert out_big.shape == (n_big, n_big)
    assert peak_bytes < 48 * 1024 * 1024


def _make_pinhole_calib(*, max_mpp: float = 0.25) -> CameraCalibrationConfig:
    w, h = 1920, 1080
    k_mat = np.array([[1200.0, 0.0, 0.5 * w], [0.0, 1200.0, 0.45 * h], [0.0, 0.0, 1.0]])
    pitch = np.deg2rad(16.0)
    r_mat = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -np.sin(pitch), -np.cos(pitch)],
            [0.0, np.cos(pitch), -np.sin(pitch)],
        ]
    )
    t_vec = -r_mat @ np.array([5.25, -4.0, 7.5])
    h_w2i = k_mat @ np.column_stack([r_mat[:, 0], r_mat[:, 1], t_vec])
    corrs = []
    for wx, wy in [(0.0, 8.0), (10.5, 8.0), (0.0, 40.0), (10.5, 40.0)]:
        p = h_w2i @ np.array([wx, wy, 1.0])
        corrs.append(
            HomographyCorrespondence(
                image_norm=(float(p[0] / p[2]) / w, float(p[1] / p[2]) / h),
                world_m=(wx, wy),
            )
        )
    return CameraCalibrationConfig(
        camera_id="m12_scaled",
        calibration_mode="synthetic_gt",
        reference_width=w,
        reference_height=h,
        correspondences=corrs,
        speed=SpeedConfig(max_meters_per_pixel=max_mpp),
    )


def test_homography_and_topology_scaled_jacobian() -> None:
    cfg = _make_pinhole_calib(max_mpp=0.10)
    proj_1080 = HomographyProjector(cfg, frame_width=1920, frame_height=1080)
    proj_360 = HomographyProjector(cfg, frame_width=640, frame_height=360)

    # Valid road point: ~0.061 m/px at 1080p -> ~0.184 m/px (> 0.10!) at 360p
    nx, ny = 0.5, 0.50
    w_1080, mpp_1080, _, rej_1080 = proj_1080.evaluate_point(nx * 1920.0, ny * 1080.0)
    w_360, mpp_360, _, rej_360 = proj_360.evaluate_point(nx * 640.0, ny * 360.0)

    assert w_1080 is not None and w_360 is not None
    assert mpp_1080 is not None and mpp_360 is not None
    assert mpp_1080 < 0.10 < mpp_360
    assert abs(mpp_360 - 3.0 * mpp_1080) < 1e-6
    assert rej_1080 is None
    assert rej_360 is None  # No false far_field_jacobian at 640x360!

    # Far-field point still rejected identically at both resolutions
    _, _, _, far_1080 = proj_1080.evaluate_point(0.5 * 1920.0, 0.38 * 1080.0)
    _, _, _, far_360 = proj_360.evaluate_point(0.5 * 640.0, 0.38 * 360.0)
    assert far_1080 == "far_field_jacobian"
    assert far_360 == "far_field_jacobian"

    # Matching CameraProjector reference_wh scaling in mtmc/topology.py
    cam_proj_360 = CameraProjector(
        proj_360.matrix,
        image_wh=(640, 360),
        reference_wh=(1920, 1080),
        max_meters_per_pixel=0.10,
    )
    assert cam_proj_360.project_point(nx * 640.0, ny * 360.0) is not None
    assert cam_proj_360.project_point(0.5 * 640.0, 0.38 * 360.0) is None


def test_sqlite_store_transactions_indexes_batch_query_count_and_closed(tmp_path: Path) -> None:
    db_path = tmp_path / "m12_store.db"
    store = SQLiteEventStore(db_path)
    try:
        # 1. Verify all 5 secondary indexes exist
        idx_rows = store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        ).fetchall()
        idx_names = {str(r["name"]) for r in idx_rows}
        expected_indexes = {
            "idx_tracklet_links_gid_seen",
            "idx_global_tracks_last_seen",
            "idx_violations_ts_frame",
            "idx_confirmed_plates_frame",
            "idx_flow_events_line_dir_cls",
        }
        assert expected_indexes.issubset(idx_names)

        # 2. Verify atomic rollback when multi-statement upsert_global_track_links fails
        store._conn.execute(
            """
            CREATE TEMP TRIGGER abort_second_insert
            BEFORE INSERT ON tracklet_links
            BEGIN
                SELECT RAISE(ABORT, 'injected trigger failure');
            END;
            """
        )
        link_fail = GlobalTrackLink(
            global_id="G-FAIL",
            camera_id="cam_a",
            track_id=1,
            class_name="car",
            plate_text="30H99999",
            match_tier="NEW",
            match_cost=0.0,
            visual_sim=1.0,
            st_penalty=0.0,
            first_seen_ms=100,
            last_seen_ms=200,
        )
        with pytest.raises(Exception, match="injected trigger failure"):
            store.upsert_global_track_links([link_fail])
        assert store._conn.in_transaction is False
        assert store.count_table("global_tracks") == 0
        assert store.count_table("tracklet_links") == 0
        store._conn.execute("DROP TRIGGER abort_second_insert")

        # 3. Populate data across all tables and verify count_table() + non-N+1 query_global_tracks
        links: list[GlobalTrackLink] = []
        for g_idx in range(10):
            gid = f"G-{g_idx:05d}"
            links.append(
                GlobalTrackLink(
                    global_id=gid,
                    camera_id="cam_a",
                    track_id=g_idx + 1,
                    class_name="car",
                    plate_text=None,
                    match_tier="NEW",
                    match_cost=0.0,
                    visual_sim=1.0,
                    st_penalty=0.0,
                    first_seen_ms=1000 + g_idx * 10,
                    last_seen_ms=2000 + g_idx * 10,
                )
            )
            links.append(
                GlobalTrackLink(
                    global_id=gid,
                    camera_id="cam_b",
                    track_id=g_idx + 101,
                    class_name="car",
                    plate_text=None,
                    match_tier="TIER2_VISUAL_ST",
                    match_cost=0.2,
                    visual_sim=0.85,
                    st_penalty=0.1,
                    first_seen_ms=3000 + g_idx * 10,
                    last_seen_ms=4000 + g_idx * 10,
                )
            )
        store.upsert_global_track_links(links)
        store.record_telemetry(
            TelemetrySnapshot(
                ts_iso="2026-12-14T00:00:00Z",
                profile_name="p",
                backend="onnx_cpu",
                camera_id="cam_a",
                frame_idx=0,
                detector_runs=1,
                motion_skipped_frames=0,
                effective_fps=30.0,
                latency_p95_ms=5.0,
                active_tracks=1,
                confirmed_plates=1,
                total_violations=1,
                peak_vram_mb=0.0,
                peak_rss_mb=100.0,
            )
        )
        store.record_flow_events(
            [
                FlowCountEvent(
                    camera_id="cam_a",
                    line_id="l1",
                    direction="in",
                    track_id=1,
                    class_id=1,
                    class_name="car",
                    frame_idx=1,
                    ts_ms=33,
                    footpoint_px=(100.0, 200.0),
                )
            ]
        )
        store.record_violations(
            [
                ViolationEvent(
                    event_id="v1",
                    camera_id="cam_a",
                    track_id=1,
                    violation_type="OVERSPEED",
                    rule_id="r1",
                    class_id=1,
                    class_name="car",
                    bbox_xyxy=(10.0, 10.0, 50.0, 50.0),
                    frame_idx=2,
                    ts_ms=66,
                )
            ]
        )
        store.apply_plate_updates(
            [
                ViolationPlateUpdate(
                    event_id="v1",
                    camera_id="cam_a",
                    track_id=1,
                    plate_text="30H12345",
                    frame_idx=3,
                    ts_ms=99,
                )
            ]
        )
        store.upsert_confirmed_plates(
            "cam_a",
            {
                1: TrackPlateState(
                    track_id=1,
                    status="CONFIRMED",
                    plate_text="30H12345",
                    conf=0.95,
                    valid_votes=3,
                    consensus_ratio=1.0,
                    locked=True,
                )
            },
            frame_idx=3,
        )
        store.record_plate_anomalies(
            [
                PlateAnomalyEvent(
                    anomaly_id="a1",
                    plate_text="30H12345",
                    cam_a="cam_a",
                    track_a=1,
                    cam_b="cam_b",
                    track_b=2,
                    ts_a_ms=100,
                    ts_b_ms=150,
                    reason="impossible_transit",
                    visual_sim=0.1,
                )
            ]
        )

        # Trace SQL statements for query_global_tracks to prove no N+1 query
        traced_sql: list[str] = []
        store._conn.set_trace_callback(traced_sql.append)
        try:
            gtracks = store.query_global_tracks(limit=10)
        finally:
            store._conn.set_trace_callback(None)

        select_sqls = [s for s in traced_sql if s.lstrip().upper().startswith("SELECT")]
        assert len(select_sqls) == 2
        assert len(gtracks) == 10
        assert all(len(g["tracklets"]) == 2 for g in gtracks)
        assert (
            gtracks[0]["tracklets"][0]["first_seen_ms"]
            < gtracks[0]["tracklets"][1]["first_seen_ms"]
        )

        assert store.count_table("telemetry") == 1
        assert store.count_table("flow_events") == 1
        assert store.count_table("violations") == 1
        assert store.count_table("confirmed_plates") == 1
        assert store.count_table("global_tracks") == 10
        assert store.count_table("tracklet_links") == 20
        assert store.count_table("plate_anomalies") == 1
        with pytest.raises(ValueError, match="Unsupported table name"):
            store.count_table(
                "users; DROP TABLE violations"  # type: ignore[arg-type]
            )
    finally:
        store.close()

    # 4. Closed store raises AppError(CV_API_001) on reads and writes
    for fn in (
        lambda: store.query_telemetry(),
        lambda: store.query_flow(),
        lambda: store.query_plates(),
        lambda: store.query_violations(),
        lambda: store.query_global_tracks(),
        lambda: store.query_plate_anomalies(),
        lambda: store.count_table("telemetry"),
        lambda: store.row_counts(),
        lambda: store.record_flow_events([]),
        lambda: store.record_violations([]),
        lambda: store.upsert_global_track_links([]),
    ):
        with pytest.raises(AppError) as exc_info:
            fn()
        assert exc_info.value.code == ErrorCode.CV_API_001


def test_trt_tensor_runner_lock_shape_check_fp16_oom_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build minimal fake tensorrt / torch / torchvision modules to test TrtTensorRunner on CPU CI
    fake_trt = types.ModuleType("tensorrt")

    class _FakeDtype:
        FLOAT = "FLOAT"
        HALF = "HALF"
        INT32 = "INT32"
        INT8 = "INT8"
        BOOL = "BOOL"

    class _FakeIOMode:
        INPUT = "INPUT"
        OUTPUT = "OUTPUT"

    class _FakeContext:
        def __init__(self) -> None:
            self.set_shape_return = True
            self.execute_ok = True
            self.raise_oom = False
            self.addrs: dict[str, int] = {}

        def set_input_shape(self, name: str, shape: tuple[int, ...]) -> bool:
            return self.set_shape_return

        def get_tensor_shape(self, name: str) -> tuple[int, ...]:
            return (1, 10, 8400)

        def set_tensor_address(self, name: str, ptr: int) -> None:
            self.addrs[name] = ptr

        def execute_async_v3(self, stream_handle: int = 0) -> bool:
            _ = stream_handle
            if self.raise_oom:
                raise RuntimeError("CUDA out of memory")
            return self.execute_ok

    class _FakeEngine:
        num_io_tensors = 2

        def __init__(self, in_dtype: str = "HALF") -> None:
            self._ctx = _FakeContext()
            self._in_dtype = in_dtype

        def get_tensor_name(self, idx: int) -> str:
            return "images" if idx == 0 else "output0"

        def get_tensor_mode(self, name: str) -> str:
            return _FakeIOMode.INPUT if name == "images" else _FakeIOMode.OUTPUT

        def get_tensor_shape(self, name: str) -> tuple[int | None, ...]:
            return (None, 3, 64, 64) if name == "images" else (None, 10, 8400)

        def get_tensor_dtype(self, name: str) -> str:
            return self._in_dtype if name == "images" else _FakeDtype.FLOAT

        def create_execution_context(self) -> _FakeContext:
            return self._ctx

    class _FakeRuntime:
        def __init__(self, logger: Any) -> None:
            self._engine = _FakeEngine()

        def deserialize_cuda_engine(self, data: bytes) -> _FakeEngine:
            return self._engine

    fake_trt.DataType = _FakeDtype  # type: ignore[attr-defined]
    fake_trt.TensorIOMode = _FakeIOMode  # type: ignore[attr-defined]
    fake_trt.Runtime = _FakeRuntime  # type: ignore[attr-defined]
    fake_trt.Logger = type("Logger", (), {"WARNING": 0, "__init__": lambda self, *a: None})  # type: ignore[attr-defined]

    class _FakeTensor:
        def __init__(
            self,
            shape: tuple[int, ...],
            *,
            dtype: Any = "float32",
            device: Any = "cpu",
            pin_memory: bool = False,
            data: np.ndarray | None = None,
        ) -> None:
            self.shape = tuple(shape)
            self.dtype = dtype
            self.device = device
            self._pin_memory = pin_memory
            self.is_cuda = str(device) != "cpu"
            self.copied_non_blocking: list[tuple[bool, bool, Any]] = []
            np_dt = np.float16 if dtype == "float16" else np.float32
            self._arr = (
                data
                if data is not None
                else np.zeros(self.shape, dtype=np.uint8 if dtype == "uint8" else np_dt)
            )

        def copy_(self, src: _FakeTensor, non_blocking: bool = False) -> _FakeTensor:
            self.copied_non_blocking.append((non_blocking, src._pin_memory, src.dtype))
            self._arr = np.asarray(src._arr, dtype=self._arr.dtype)
            return self

        def to(
            self,
            device: Any = None,
            dtype: Any = None,
            non_blocking: bool = False,
        ) -> _FakeTensor:
            out = _FakeTensor(
                self.shape,
                dtype=dtype or self.dtype,
                device=device or self.device,
                pin_memory=False,
                data=np.asarray(self._arr),
            )
            out.copied_non_blocking.append((non_blocking, self._pin_memory, out.dtype))
            return out

        def pin_memory(self) -> _FakeTensor:
            return _FakeTensor(
                self.shape,
                dtype=self.dtype,
                device=self.device,
                pin_memory=True,
                data=self._arr,
            )

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def data_ptr(self) -> int:
            return id(self)

        def record_stream(self, _stream: Any) -> None:
            pass

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.int32 = "int32"  # type: ignore[attr-defined]
    fake_torch.int8 = "int8"  # type: ignore[attr-defined]
    fake_torch.uint8 = "uint8"  # type: ignore[attr-defined]
    fake_torch.bool = "bool"  # type: ignore[attr-defined]
    fake_torch.long = "int64"  # type: ignore[attr-defined]
    fake_torch.device = lambda d: d  # type: ignore[attr-defined]
    fake_torch.empty = lambda shape, dtype="float32", device="cpu", pin_memory=False: _FakeTensor(  # type: ignore[attr-defined]
        shape, dtype=dtype, device=device, pin_memory=pin_memory
    )
    fake_torch.full = lambda shape, val, dtype="float32", device="cpu": _FakeTensor(  # type: ignore[attr-defined]
        shape, dtype=dtype, device=device
    )
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr.shape, dtype=str(arr.dtype), data=arr)  # type: ignore[attr-defined]

    class _FakeStream:
        cuda_stream = 1234

        def __init__(self, device: Any = None) -> None:
            pass

        def synchronize(self) -> None:
            pass

        def wait_stream(self, _other: Any) -> None:
            pass

        def __enter__(self) -> _FakeStream:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    empty_cache_calls = 0

    def _empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        Stream=_FakeStream,
        current_stream=lambda dev=None: _FakeStream(dev),
        stream=lambda s: s,
        empty_cache=_empty_cache,
    )
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]

    fake_tv = types.ModuleType("torchvision")
    fake_tv_ops = types.ModuleType("torchvision.ops")
    fake_tv_ops.batched_nms = lambda *a, **k: None  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torchvision", fake_tv)
    monkeypatch.setitem(sys.modules, "torchvision.ops", fake_tv_ops)
    sys.modules.pop("traffic_vn.runtime.trt_backend", None)
    trt_mod = importlib.import_module("traffic_vn.runtime.trt_backend")

    eng_path = tmp_path / "dummy.engine"
    eng_path.write_bytes(b"TRT")

    try:
        runner = trt_mod.TrtTensorRunner(eng_path)
        assert hasattr(runner, "_lock")
        assert runner._engine_path == eng_path

        # 1. FP16 engine uses pinned host buffer + non_blocking=True DMA via SDK runner
        out = runner.infer(np.ones((1, 3, 64, 64), dtype=np.float32))
        assert out.shape == (1, 10, 8400)
        assert runner._host_in is not None
        assert runner._host_in._pin_memory is True
        assert runner._host_out is not None
        assert runner._host_out._pin_memory is True
        assert runner._host_out.copied_non_blocking[-1][0] is True

        # Static channel mismatch raises CV_MODEL_002 cleanly
        with pytest.raises(AppError) as exc_bad_ch:
            runner.infer(np.ones((1, 4, 64, 64), dtype=np.float32))
        assert exc_bad_ch.value.code == ErrorCode.CV_MODEL_002

        # 2. set_input_shape returning False raises CV_MODEL_002
        runner._sdk._last_dynamic_shape = None
        runner._context.set_shape_return = False
        with pytest.raises(AppError) as exc_shape:
            runner.infer(np.ones((1, 3, 64, 64), dtype=np.float32))
        assert exc_shape.value.code == ErrorCode.CV_MODEL_002

        with pytest.raises(AppError) as exc_lb:
            runner.infer_bgr_letterbox(np.zeros((64, 64, 3), dtype=np.uint8), imgsz=64)
        assert exc_lb.value.code == ErrorCode.CV_MODEL_002

        runner._sdk._last_dynamic_shape = None
        with pytest.raises(AppError) as exc_blb:
            runner.infer_batch_bgr_letterbox([np.zeros((64, 64, 3), dtype=np.uint8)], imgsz=64)
        assert exc_blb.value.code == ErrorCode.CV_MODEL_002

        # 3. CUDA OOM clears cached GPU buffers and calls torch.cuda.empty_cache()
        runner._context.set_shape_return = True
        runner._context.raise_oom = True
        assert len(runner._buffers) > 0
        caches_before = empty_cache_calls
        with pytest.raises(AppError) as exc_oom:
            runner.infer(np.ones((1, 3, 64, 64), dtype=np.float32))
        assert exc_oom.value.code == ErrorCode.CV_MODEL_002
        assert exc_oom.value.details["cuda_oom"] is True
        assert runner._buffers == {}
        assert empty_cache_calls == caches_before + 1

        # 4. Idempotent close() releases TRT objects & blocks subsequent infer()
        runner.close()
        runner.close()
        assert runner._sdk._context is None
        assert runner._sdk._engine is None
        assert runner._sdk._runtime is None
        with pytest.raises(AppError) as exc_closed:
            runner.infer(np.ones((1, 3, 64, 64), dtype=np.float32))
        assert exc_closed.value.code == ErrorCode.CV_MODEL_002
    finally:
        sys.modules.pop("traffic_vn.runtime.trt_backend", None)


def test_track_state_hits_overlay_parity(tmp_path: Path) -> None:
    """Verify Issue #30 Part 2: overlay callback treats raw_opt and tracks_opt hits identically."""
    from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
    from traffic_vn.runtime.multicam import MultiCamEdgeOrchestrator
    from traffic_vn.schemas import TrackState
    from traffic_vn.tracking.perspective_tracker import PerspectiveCBIoUTracker

    rows = [
        (7, (10.0, 20.0, 50.0, 60.0), 0.9, 1, 12, 0, 4),
        (8, (15.0, 25.0, 55.0, 65.0), 0.25, 0, 5, 0, 1),  # age=5>=2, hits=1<2, conf=0.25<0.30
    ]
    states = PerspectiveCBIoUTracker.rows_to_track_states(rows, frame_idx=10, ts_ms=333)
    assert len(states) == 2
    assert states[0].age_frames == 12 and states[0].hits == 4
    assert states[1].age_frames == 5 and states[1].hits == 1

    legacy_rows = [(8, (15.0, 25.0, 55.0, 65.0), 0.8, 0, 5, 0)]
    legacy_states = PerspectiveCBIoUTracker.rows_to_track_states(
        legacy_rows, frame_idx=10, ts_ms=333
    )
    assert legacy_states[0].hits is None

    # Exercise MultiCamEdgeOrchestrator overlay filter on raw_opt vs tracks_opt with same track:
    det = OnnxNanoDetector(runner=_ToggleCarDetRunner(), imgsz=(480, 832), class_mode="canonical")
    ov_captured: list[dict[str, Any]] = []
    prof = MultiCamProfileConfig(
        profile_name="hits_parity",
        backend="onnx_cpu",
        ingest_kind="opencv",
        detect_stride=2,
        enable_lpr=False,
        enable_reid_mtmc=False,
        vehicle_model_path="v.onnx",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.onnx",
        db_path=str(tmp_path / "p.db"),
        streams=[
            CameraStreamSpec(camera_id="cam_a", source_uri="a.mp4", camera_config_path=_CAM_A_YAML)
        ],
    )
    orch = MultiCamEdgeOrchestrator(
        prof,
        frame_wh_by_cam={"cam_a": (1280, 720)},
        fps_by_cam={"cam_a": 30.0},
        detector=det,
        encode_hud_jpeg=False,
        async_hud=False,
        analytics_on_detect_only=True,
        use_rust_multicam_engine=False,
        overlay_callback=ov_captured.append,
    )
    try:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Frame 0 (tracks_opt): track 7 kept, track 8 filtered (hits=1 < 2, conf=0.25)
        orch._trackers["cam_a"].update = lambda *a, **kw: states  # type: ignore[method-assign]
        orch.process_batch({"cam_a": (frame, 0, 0)})
        tracks_kept = [t[0] for t in ov_captured[-1]["cameras"]["cam_a"]["tracks"]]
        assert tracks_kept == [7]

        # Frame 1 (detect=False -> raw_opt): exact same filtering parity on predict_only_raw
        orch._trackers["cam_a"].predict_only_raw = lambda *a, **kw: rows  # type: ignore[method-assign]
        orch.process_batch({"cam_a": (frame, 1, 33)})
        raw_kept = [t[0] for t in ov_captured[-1]["cameras"]["cam_a"]["tracks"]]
        assert raw_kept == [7] == tracks_kept

        # Frame 2 (detect=True, legacy TrackState hits=None): falls back to age_frames=5 >= 2
        legacy_fallback = [
            TrackState(
                track_id=8,
                frame_idx=2,
                ts_ms=66,
                xyxy=(15.0, 25.0, 55.0, 65.0),
                conf=0.25,
                class_id=0,
                age_frames=5,
                time_since_update=0,
                hits=None,
            )
        ]
        orch._trackers["cam_a"].update = lambda *a, **kw: legacy_fallback  # type: ignore[method-assign]
        orch.process_batch({"cam_a": (frame, 2, 66)})
        fallback_kept = [t[0] for t in ov_captured[-1]["cameras"]["cam_a"]["tracks"]]
        assert fallback_kept == [8]
    finally:
        orch.close()
