"""Unit tests verifying Wave 4B cv-edge-sdk v0.5.0 retrofit & CPU Stage 4 optimizations."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import cv_edge_sdk
import numpy as np
import pytest

from traffic_vn.mtmc.associator import (
    OnlineMtmcAssociator,
    TrackletObservation,
    _sync_world_pair,
)
from traffic_vn.mtmc.topology import SpatioTemporalGraph
from traffic_vn.reid.embedder import NanoReIDEmbedder
from traffic_vn.reid.quality_gate import (
    LazyQualityGate,
    _batch_box_occlusion_stats,
    _box_occlusion_stats,
)
from traffic_vn.runtime.storage import SQLiteEventStore
from traffic_vn.schemas import (
    FlowCountEvent,
    GlobalTrackLink,
    MtmcConfig,
    TelemetrySnapshot,
    TrackPlateState,
    TrackState,
    ViolationEvent,
    ViolationPlateUpdate,
)


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    v /= float(np.linalg.norm(v))
    return v


def test_sdk_v050_pin_and_sync_world_pair_two_pointer() -> None:
    assert tuple(int(p) for p in cv_edge_sdk.__version__.split(".")) >= (0, 5, 0)

    a = TrackletObservation(
        uid="a:1",
        camera_id="a",
        track_id=1,
        class_name="car",
        t_start_ms=0,
        t_end_ms=2000,
        emb=_unit_vec(1),
        world_samples=((300, (1.0, 2.0)), (100, (0.0, 0.0)), (900, (5.0, 6.0))),
    )
    b = TrackletObservation(
        uid="b:2",
        camera_id="b",
        track_id=2,
        class_name="car",
        t_start_ms=0,
        t_end_ms=2000,
        emb=_unit_vec(2),
        world_samples=((850, (9.0, 8.0)), (450, (3.0, 4.0))),
    )
    wa, wb = _sync_world_pair(a, b, max_dt_ms=100)
    assert wa == (5.0, 6.0)
    assert wb == (9.0, 8.0)

    wa_none, wb_none = _sync_world_pair(a, b, max_dt_ms=10)
    assert wa_none is None and wb_none is None


def test_associator_ok_merge_and_cross_track_batch_search() -> None:
    topo = SpatioTemporalGraph(cameras={"c1", "c2"}, overlap_pairs=set(), transitions={})
    assoc = OnlineMtmcAssociator(
        topo,
        MtmcConfig(use_rust_gallery=False, approximate_gallery_search=True),
    )
    gal = MagicMock()
    gal.lookup_by_plate.return_value = []
    gal.search_batch.return_value = [[], [], []]
    assoc._gallery = gal

    obs1 = TrackletObservation(
        uid="c1:1",
        camera_id="c1",
        track_id=1,
        class_name="car",
        t_start_ms=0,
        t_end_ms=500,
        emb=_unit_vec(10),
        alt_emb=_unit_vec(11),
    )
    obs2 = TrackletObservation(
        uid="c2:2",
        camera_id="c2",
        track_id=2,
        class_name="car",
        t_start_ms=100,
        t_end_ms=600,
        emb=_unit_vec(12),
    )
    links = assoc.associate_batch([obs1, obs2])
    assert len(links) == 2
    assert gal.search_batch.call_count == 1
    assert gal.search_batch.call_args.kwargs["approximate"] is True
    assert len(gal.search_batch.call_args[0][0]) == 3

    gid1 = assoc._uid_to_gid["c1:1"]
    gid2 = assoc._uid_to_gid["c2:2"]
    assert assoc._merge_global_ids(gid1, gid2, reason="TIER2_VISUAL_ST") is True
    assert assoc._uid_to_gid["c1:1"] == gid2
    assert assoc._uid_to_gid["c2:2"] == gid2


def test_batch_box_occlusion_stats_parity_and_cv16s_sharpness() -> None:
    rng = np.random.default_rng(3)
    boxes = np.array(
        [
            [10.0, 20.0, 110.0, 140.0],
            [40.0, 60.0, 150.0, 180.0],
            [200.0, 100.0, 290.0, 220.0],
            [15.0, 25.0, 95.0, 130.0],
        ],
        dtype=np.float64,
    )
    b_ious, b_low, b_up = _batch_box_occlusion_stats(boxes)
    for idx in range(len(boxes)):
        s_iou, s_low, s_up = _box_occlusion_stats(idx, boxes)
        assert b_ious[idx] == pytest.approx(s_iou, abs=1e-9)
        assert b_low[idx] == pytest.approx(s_low, abs=1e-9)
        assert b_up[idx] == pytest.approx(s_up, abs=1e-9)

    gate = LazyQualityGate()
    frame = rng.integers(0, 255, size=(300, 400, 3), dtype=np.uint8)
    tracks = [
        TrackState(
            track_id=1,
            frame_idx=0,
            ts_ms=0,
            xyxy=(20.0, 20.0, 200.0, 200.0),
            conf=0.9,
            class_id=2,
            age_frames=1,
            time_since_update=0,
        )
    ]
    cands = gate.select(frame, tracks, frame_idx=0, ts_ms=0)
    assert len(cands) == 1
    assert cands[0].quality > 0.0


def test_nano_reid_embedder_uses_u8_nhwc_fast_path() -> None:
    runner = MagicMock()
    runner.param_count = 100_000
    runner.input_shape = (None, 3, 256, 192)
    runner.output_shape = (None, 512)
    runner.backend_name = "openvino:CPU"
    runner.infer_batch_u8_nhwc.side_effect = lambda ch, **_kw: np.ones(
        (len(ch), 512), dtype=np.float32
    )

    embedder = NanoReIDEmbedder(runner=runner, max_batch_size=2)
    crops = [np.zeros((100, 80, 3), dtype=np.uint8) for _ in range(3)]
    out = embedder.predict_batch(crops)
    assert out.shape == (3, 512)
    assert runner.infer_batch_u8_nhwc.call_count == 2
    runner.infer.assert_not_called()


def test_sqlite_store_batch_coalescing_and_tracklet_cache(tmp_path: Path) -> None:
    db_path = tmp_path / "batch_wal.db"
    store = SQLiteEventStore(db_path)
    traced_sql: list[str] = []
    store._write_conn.set_trace_callback(traced_sql.append)

    flow = FlowCountEvent(
        camera_id="c0",
        line_id="L1",
        direction="in",
        track_id=1,
        class_id=2,
        class_name="car",
        frame_idx=1,
        ts_ms=33,
        footpoint_px=(100.0, 200.0),
    )
    viol = ViolationEvent(
        event_id="ev1",
        camera_id="c0",
        track_id=1,
        violation_type="OVERSPEED",
        rule_id="r1",
        class_id=2,
        class_name="car",
        speed_kmh=65.0,
        world_xy_m=(1.0, 2.0),
        bbox_xyxy=(10.0, 10.0, 50.0, 50.0),
        frame_idx=1,
        ts_ms=33,
        evidence={},
    )
    pup = ViolationPlateUpdate(
        event_id="ev1",
        camera_id="c0",
        track_id=1,
        plate_text="30A12345",
        frame_idx=1,
        ts_ms=33,
    )
    pst = {
        1: TrackPlateState(
            track_id=1,
            status="CONFIRMED",
            plate_text="30A12345",
            conf=0.95,
            valid_votes=3,
            consensus_ratio=1.0,
            locked=True,
        )
    }
    snap = TelemetrySnapshot(
        ts_iso="2026-01-01T00:00:00Z",
        profile_name="cpu",
        backend="openvino_cpu",
        camera_id="c0",
        frame_idx=1,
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

    traced_sql.clear()
    store.record_batch_events(
        flow_events=[flow],
        violations=[viol],
        plate_updates=[pup],
        confirmed_plates_by_cam=[("c0", pst, 1)],
        telemetry_snaps=[snap],
    )
    commits = [s for s in traced_sql if "COMMIT" in s.upper()]
    assert len(commits) == 1
    assert store.row_counts()["flow_events"] == 1
    assert store.row_counts()["violations"] == 1

    # Cache hit skips SELECT global_id FROM tracklet_links on second upsert.
    lk = GlobalTrackLink(
        global_id="g1",
        camera_id="c0",
        track_id=1,
        class_name="car",
        match_tier="NEW",
        match_cost=0.0,
        visual_sim=1.0,
        st_penalty=0.0,
        first_seen_ms=0,
        last_seen_ms=100,
    )
    traced_sql.clear()
    store.upsert_global_track_links([lk])
    first_selects = [s for s in traced_sql if "SELECT global_id FROM tracklet_links" in s]
    assert len(first_selects) == 1

    traced_sql.clear()
    store.upsert_global_track_links([lk.model_copy(update={"last_seen_ms": 200})])
    second_selects = [s for s in traced_sql if "SELECT global_id FROM tracklet_links" in s]
    assert len(second_selects) == 0
    store.close()


def test_reid_worker_loop_has_no_30ms_sleep() -> None:
    from traffic_vn.runtime.multicam import MultiCamEdgeOrchestrator

    orch = MultiCamEdgeOrchestrator.__new__(MultiCamEdgeOrchestrator)
    orch._reid_event = threading.Event()
    orch._reid_lock = threading.Lock()
    orch._reid_stop = threading.Event()
    orch._pending_reid_job = MagicMock(
        frames_by_cam={},
        per_cam_tracks={},
        per_cam_plates={},
        per_cam_analytics={},
        did_detect_by_cam={},
        batch_num=1,
        ready_event=None,
    )
    orch._logger = MagicMock()
    done = threading.Event()

    def _run_step(*_a: Any, **_kw: Any) -> None:
        done.set()
        orch._reid_stop.set()

    orch._run_reid_mtmc_step = _run_step  # type: ignore[method-assign]
    orch._reid_event.set()
    t0 = time.perf_counter()
    orch._reid_worker_loop()
    assert done.is_set()
    assert (time.perf_counter() - t0) < 0.025
