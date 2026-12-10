"""Unit tests for LPR-Fused Multi-Modal MTMC, ST Topology, Duplicate-Plate Guard & API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from traffic_vn.data_centric.taxonomy import normalize_canonical_class_name
from traffic_vn.mtmc.associator import (
    OfflineMtmcAssociator,
    OnlineMtmcAssociator,
    TrackletObservation,
)
from traffic_vn.mtmc.ocr_fusion import class_compatibility_penalty, vn_ocr_confusion_distance
from traffic_vn.mtmc.topology import (
    CameraProjector,
    SpatioTemporalGraph,
    TransitionEdge,
    ZoneTransitionEdge,
)
from traffic_vn.runtime.storage import SQLiteEventStore
from traffic_vn.schemas import MtmcConfig, TrackPlateState


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _make_topology() -> SpatioTemporalGraph:
    return SpatioTemporalGraph(
        cameras={"C1", "C2", "C3"},
        overlap_pairs={("C1", "C2"), ("C2", "C1")},
        transitions={
            ("C1", "C3"): TransitionEdge(
                "C1", "C3", t_min_ms=3000, t_max_ms=25000, mu_ms=8000, sigma_ms=4000
            ),
            ("C2", "C3"): TransitionEdge(
                "C2", "C3", t_min_ms=2000, t_max_ms=20000, mu_ms=7000, sigma_ms=4000
            ),
        },
        zone_transitions={
            ("C1", "exit_north", "C3", "entry_south"): ZoneTransitionEdge(
                "C1",
                "exit_north",
                "C3",
                "entry_south",
                road_distance_m=80.0,
                v_min_kmh=10.0,
                v_max_kmh=60.0,
                red_light_sec=20.0,
            )
        },
        cfg=MtmcConfig(),
    )


def test_taxonomy_normalization_ocr_confusion_and_class_compat() -> None:
    assert normalize_canonical_class_name("motorcycle") == "motorbike"
    assert normalize_canonical_class_name("Car") == "car"

    assert vn_ocr_confusion_distance("59A-123.45", "59A12345") == 0.0
    assert abs(vn_ocr_confusion_distance("59Y173281", "59Y1732B1") - 0.35) < 1e-6
    assert abs(vn_ocr_confusion_distance("59A12345", "59A12346") - 1.0) < 1e-6

    assert class_compatibility_penalty("motorbike", "motorcycle") == 0.0
    assert class_compatibility_penalty("car", "truck") == 0.05
    assert class_compatibility_penalty("motorbike", "bicycle") == 0.15
    assert class_compatibility_penalty("motorbike", "car") is None
    assert class_compatibility_penalty("person", "car") is None


def test_st_graph_class_adaptive_overlap_jacobian_and_zone_transitions() -> None:
    topo = _make_topology()
    # 3.8m overlap distance passes for car (d_max=4.5m) but rejects motorbike (d_max=2.2m)
    res_car = topo.check_pair(
        cam_a="C1",
        t_start_a=100,
        t_end_a=1000,
        class_a="car",
        world_xy_a=(10.0, 20.0),
        cam_b="C2",
        t_start_b=200,
        t_end_b=1100,
        class_b="car",
        world_xy_b=(13.8, 20.0),
    )
    res_moto = topo.check_pair(
        cam_a="C1",
        t_start_a=100,
        t_end_a=1000,
        class_a="motorbike",
        world_xy_a=(10.0, 20.0),
        cam_b="C2",
        t_start_b=200,
        t_end_b=1100,
        class_b="motorbike",
        world_xy_b=(13.8, 20.0),
    )
    assert res_car.allowed is True
    assert res_moto.allowed is False

    # Zone transition edge respects congestion dynamic speed
    z_ok = topo.check_pair(
        cam_a="C1",
        t_start_a=0,
        t_end_a=1000,
        class_a="car",
        exit_zone_a="exit_north",
        cam_b="C3",
        t_start_b=12000,
        t_end_b=14000,
        class_b="car",
        entry_zone_b="entry_south",
        live_speed_kmh=25.0,
    )
    assert z_ok.allowed is True and z_ok.reason == "zone_transit_ok"

    # Negative projective sign H ~ -H canonicalizes cleanly in CameraProjector
    h_neg = np.array([[-0.01, 0.0, 10.0], [0.0, -0.01, 20.0], [0.0, 0.0, -1.0]])
    proj = CameraProjector(h_neg, image_wh=(1280, 720), max_meters_per_pixel=0.5)
    pt = proj.project_point(640.0, 500.0)
    assert pt is not None


def test_online_mtmc_tier1_plate_fuzzy_ocr_clone_guard_and_offline_hac() -> None:
    topo = _make_topology()
    assoc = OnlineMtmcAssociator(topo, MtmcConfig(use_rust_gallery=True))

    v_car1 = _unit_vec(1)
    v_car2 = _unit_vec(2)
    v_moto = _unit_vec(3)

    # 1. Visual link followed by retroactive merge when confirmed plate matches
    o1 = TrackletObservation(
        uid="C1:1",
        camera_id="C1",
        track_id=1,
        class_name="motorbike",
        t_start_ms=0,
        t_end_ms=2000,
        emb=v_moto,
        plate_state=TrackPlateState(
            track_id=1,
            status="CONFIRMED",
            plate_text="59Y173281",
            conf=0.95,
            valid_votes=4,
            consensus_ratio=1.0,
            locked=True,
        ),
    )
    l1 = assoc.associate(o1)
    assert l1.match_tier == "NEW"

    # C3 arrives later with 1-char confusion OCR typo ("8" -> "B") + perturbed vector
    v_moto_noisy = _norm(v_moto * 0.8 + _unit_vec(4) * 0.6)
    o3 = TrackletObservation(
        uid="C3:5",
        camera_id="C3",
        track_id=5,
        class_name="motorbike",
        t_start_ms=9000,
        t_end_ms=11000,
        emb=v_moto_noisy,
        plate_state=TrackPlateState(
            track_id=5,
            status="CONFIRMED",
            plate_text="59Y1732B1",
            conf=0.90,
            valid_votes=3,
            consensus_ratio=1.0,
            locked=True,
        ),
    )
    l3 = assoc.associate(o3)
    assert l3.global_id == l1.global_id
    assert l3.match_tier == "TIER1_5_FUZZY_OCR"

    # 2. Duplicate-Plate Anomaly Guard: impossible simultaneous/short dt on non-overlapping C1 vs C3
    o1_car = TrackletObservation(
        uid="C1:10",
        camera_id="C1",
        track_id=10,
        class_name="car",
        t_start_ms=20000,
        t_end_ms=22000,
        emb=v_car1,
        plate_state=TrackPlateState(
            track_id=10,
            status="CONFIRMED",
            plate_text="51G99999",
            conf=0.97,
            valid_votes=5,
            consensus_ratio=1.0,
            locked=True,
        ),
    )
    l_car1 = assoc.associate(o1_car)

    o3_clone = TrackletObservation(
        uid="C3:22",
        camera_id="C3",
        track_id=22,
        class_name="car",
        t_start_ms=22100,  # dt = 100ms < t_min_ms = 3000ms!
        t_end_ms=24000,
        emb=v_car2,
        plate_state=TrackPlateState(
            track_id=22,
            status="CONFIRMED",
            plate_text="51G99999",
            conf=0.96,
            valid_votes=4,
            consensus_ratio=1.0,
            locked=True,
        ),
    )
    l_clone = assoc.associate(o3_clone)
    assert l_clone.global_id != l_car1.global_id
    assert len(assoc.anomalies) == 1 and assoc.anomalies[0].plate_text == "51G99999"

    # 3. Offline Masked k-Reciprocal HAC links compatible pair & separates clone
    off = OfflineMtmcAssociator(topo, MtmcConfig())
    links = off.cluster([o1, o3, o1_car, o3_clone], dist_threshold=0.55)
    gid_by_key = {(lk.camera_id, lk.track_id): lk.global_id for lk in links}
    assert gid_by_key[("C1", 1)] == gid_by_key[("C3", 5)]
    assert gid_by_key[("C1", 10)] != gid_by_key[("C3", 22)]


def _norm(v: np.ndarray) -> np.ndarray:
    return np.asarray(v / np.linalg.norm(v), dtype=np.float32)


def test_sqlite_mtmc_tables_and_api_endpoints(tmp_path: Path) -> None:
    from traffic_vn.api.app import create_app

    topo = _make_topology()
    assoc = OnlineMtmcAssociator(topo, MtmcConfig())
    o1 = TrackletObservation(
        uid="C1:1",
        camera_id="C1",
        track_id=1,
        class_name="car",
        t_start_ms=100,
        t_end_ms=900,
        emb=_unit_vec(11),
    )
    o3 = TrackletObservation(
        uid="C3:2",
        camera_id="C3",
        track_id=2,
        class_name="car",
        t_start_ms=7000,
        t_end_ms=8000,
        emb=_unit_vec(11),
    )
    links = [assoc.associate(o1), assoc.associate(o3)]
    assert links[0].global_id == links[1].global_id

    store = SQLiteEventStore(tmp_path / "mtmc.db")
    try:
        store.upsert_global_track_links(links)
        app = create_app(store, camera_id="mtmc_node")
        client = TestClient(app)
        gt = client.get("/api/v1/global-tracks").json()
        assert gt["total"] == 1
        assert len(gt["items"][0]["tracklets"]) == 2
        pa = client.get("/api/v1/plate-anomalies").json()
        assert pa["total"] == 0
    finally:
        store.close()


def test_online_associator_prevents_same_camera_temporal_overlap_merge() -> None:
    topo = _make_topology()
    assoc = OnlineMtmcAssociator(topo, MtmcConfig())
    v = _unit_vec(7)

    o_c1 = TrackletObservation(
        uid="C1:1",
        camera_id="C1",
        track_id=1,
        class_name="car",
        t_start_ms=100,
        t_end_ms=900,
        emb=v,
    )
    o_c3_a = TrackletObservation(
        uid="C3:10",
        camera_id="C3",
        track_id=10,
        class_name="car",
        t_start_ms=6000,
        t_end_ms=7000,
        emb=v,
    )
    o_c3_b = TrackletObservation(
        uid="C3:11",
        camera_id="C3",
        track_id=11,
        class_name="car",
        t_start_ms=6200,
        t_end_ms=7200,
        emb=v,
    )

    l_c1 = assoc.associate(o_c1)
    l_c3_a = assoc.associate(o_c3_a)
    l_c3_b = assoc.associate(o_c3_b)

    assert l_c3_a.global_id == l_c1.global_id
    assert l_c3_b.global_id != l_c1.global_id


def test_sqlite_orphan_global_tracks_pruned_and_dynamic_reid_chunks_over_32(tmp_path: Path) -> None:
    from traffic_vn.reid.embedder import NanoReIDEmbedder
    from traffic_vn.schemas import GlobalTrackLink

    # 1. Orphan global_tracks pruned when tracklet moves to keeper GID
    store = SQLiteEventStore(tmp_path / "orphan.db")
    try:
        l1 = GlobalTrackLink(
            global_id="G-00001",
            camera_id="C1",
            track_id=1,
            class_name="car",
            match_tier="NEW",
            match_cost=0.0,
            visual_sim=1.0,
            st_penalty=0.0,
            first_seen_ms=0,
            last_seen_ms=100,
        )
        l2 = GlobalTrackLink(
            global_id="G-00002",
            camera_id="C3",
            track_id=2,
            class_name="car",
            match_tier="NEW",
            match_cost=0.0,
            visual_sim=1.0,
            st_penalty=0.0,
            first_seen_ms=5000,
            last_seen_ms=5100,
        )
        store.upsert_global_track_links([l1, l2])
        assert store.row_counts()["global_tracks"] == 2
        store.upsert_global_track_links([l2.model_copy(update={"global_id": "G-00001"})])
        assert store.row_counts()["global_tracks"] == 1
    finally:
        store.close()

    # 2. Dynamic-batch NanoReIDEmbedder chunks >32 crops safely
    class _DynRunner:
        backend_name = "mock_dyn_trt"
        param_count = 1_000_000
        input_shape = (None, 3, 256, 192)
        output_shape = (None, 512)

        def __init__(self) -> None:
            self.seen_batches: list[int] = []

        def infer(self, batch: np.ndarray) -> np.ndarray:
            self.seen_batches.append(int(batch.shape[0]))
            out = np.ones((int(batch.shape[0]), 512), dtype=np.float32)
            return out

    runner = _DynRunner()
    emb = NanoReIDEmbedder(runner=runner, hard_cap=3_000_000, max_batch_size=32)  # type: ignore[arg-type]
    crops = [np.zeros((64, 48, 3), dtype=np.uint8) for _ in range(40)]
    res = emb.predict_batch(crops)
    assert res.shape == (40, 512)
    assert runner.seen_batches == [32, 8]
