"""Regression unit tests for Milestone M13 MTMC, QualityGate, Topology, and ONNX upgrades."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

from traffic_vn.detectors.onnx_adapter import decode_yolo_onnx_output
from traffic_vn.detectors.rtdetr_onnx_adapter import OnnxEndToEndNanoDetector
from traffic_vn.lpr.lpd_onnx_adapter import decode_lpd_onnx_output
from traffic_vn.mtmc.associator import OnlineMtmcAssociator, TrackletObservation
from traffic_vn.mtmc.topology import SpatioTemporalGraph, TransitionEdge
from traffic_vn.reid.quality_gate import LazyQualityGate
from traffic_vn.schemas import MtmcConfig, ReidConfig, TrackState


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _ortho_pair(dim: int = 512) -> tuple[np.ndarray, np.ndarray]:
    a = np.zeros(dim, dtype=np.float32)
    a[:256] = 1.0
    a /= np.linalg.norm(a)
    b = np.zeros(dim, dtype=np.float32)
    b[256:] = 1.0
    b /= np.linalg.norm(b)
    return a, b


def _make_topology() -> SpatioTemporalGraph:
    return SpatioTemporalGraph(
        cameras={"C1", "C2", "C3"},
        overlap_pairs={("C1", "C2"), ("C2", "C1")},
        transitions={
            ("C1", "C3"): TransitionEdge(
                "C1", "C3", t_min_ms=2000, t_max_ms=25000, mu_ms=8000, sigma_ms=4000
            ),
            ("C2", "C3"): TransitionEdge(
                "C2", "C3", t_min_ms=2000, t_max_ms=20000, mu_ms=7000, sigma_ms=4000
            ),
        },
        cfg=MtmcConfig(),
    )


def test_sequential_same_camera_relink_and_overlap_guard() -> None:
    topo = _make_topology()
    assoc = OnlineMtmcAssociator(topo, MtmcConfig(use_rust_gallery=False))
    v = _unit_vec(17)

    o_t1 = TrackletObservation(
        uid="C1:10",
        camera_id="C1",
        track_id=10,
        class_name="car",
        t_start_ms=1000,
        t_end_ms=3000,
        emb=v,
    )
    o_t2_seq = TrackletObservation(
        uid="C1:11",
        camera_id="C1",
        track_id=11,
        class_name="car",
        t_start_ms=4500,  # gap after occlusion -> sequential same-camera re-link
        t_end_ms=6500,
        emb=v,
    )
    o_t3_overlap = TrackletObservation(
        uid="C1:12",
        camera_id="C1",
        track_id=12,
        class_name="car",
        t_start_ms=5000,  # overlaps o_t2_seq in C1 -> must stay separate
        t_end_ms=7000,
        emb=v,
    )

    l1 = assoc.associate(o_t1)
    l2 = assoc.associate(o_t2_seq)
    l3 = assoc.associate(o_t3_overlap)

    assert l2.global_id == l1.global_id
    assert l2.match_tier == "TIER2_VISUAL_ST"
    assert l3.global_id != l1.global_id
    assert l3.match_tier == "NEW"


def test_alt_emb_retrieval_top_k_and_no_ema_penalty() -> None:
    topo = _make_topology()
    assoc = OnlineMtmcAssociator(topo, MtmcConfig(use_rust_gallery=False))
    v_front, v_rear = _ortho_pair()

    # Target enters on C1 with front-view emb + rear-view alt_emb; EMA prototype is v_front.
    target = TrackletObservation(
        uid="C1:1",
        camera_id="C1",
        track_id=1,
        class_name="car",
        t_start_ms=0,
        t_end_ms=2000,
        emb=v_front,
        alt_emb=v_rear,
        quality=0.90,
    )
    l_target = assoc.associate(target)

    # Insert >24 distractors sharing a weak positive alignment with v_rear to exceed old top_k=24
    # while staying orthogonal to v_front.
    for i in range(30):
        d_vec = np.zeros(512, dtype=np.float32)
        d_vec[256 + i] = 0.99
        d_vec[300 + i] = 0.14
        d_vec /= np.linalg.norm(d_vec)
        assoc.associate(
            TrackletObservation(
                uid=f"C1:{100 + i}",
                camera_id="C1",
                track_id=100 + i,
                class_name="car",
                t_start_ms=100,
                t_end_ms=1500,
                emb=d_vec,
            )
        )

    # C3 sees the vehicle from a rear viewpoint: emb is orthogonal to v_front, alt_emb is v_rear.
    # Without max(sim, sim_ema) + alt_emb search, sim_ema=0.0 would halve 1.0 -> 0.50 and fail!
    v_side = np.zeros(512, dtype=np.float32)
    v_side[128:192] = 1.0
    v_side /= np.linalg.norm(v_side)
    q_c3 = TrackletObservation(
        uid="C3:2",
        camera_id="C3",
        track_id=2,
        class_name="car",
        t_start_ms=7000,
        t_end_ms=9000,
        emb=v_side,
        alt_emb=v_rear,
    )
    l_c3 = assoc.associate(q_c3)
    assert l_c3.global_id == l_target.global_id
    assert l_c3.visual_sim >= 0.99


def test_intra_batch_simultaneous_birth_dedup_and_same_cam_guard() -> None:
    topo = _make_topology()
    assoc = OnlineMtmcAssociator(topo, MtmcConfig(use_rust_gallery=True))
    v = _unit_vec(23)

    obs_c1 = TrackletObservation(
        uid="C1:1",
        camera_id="C1",
        track_id=1,
        class_name="car",
        t_start_ms=100,
        t_end_ms=1100,
        emb=v,
        world_xy_m=(10.0, 20.0),
    )
    obs_c2 = TrackletObservation(
        uid="C2:2",
        camera_id="C2",
        track_id=2,
        class_name="car",
        t_start_ms=150,
        t_end_ms=1150,
        emb=v,
        world_xy_m=(10.5, 20.2),
    )
    obs_c2_overlap = TrackletObservation(
        uid="C2:3",
        camera_id="C2",
        track_id=3,
        class_name="car",
        t_start_ms=200,
        t_end_ms=1200,
        emb=v,
        world_xy_m=(10.6, 20.2),
    )

    links = assoc.associate_batch([obs_c1, obs_c2, obs_c2_overlap])
    assert links[0].global_id == links[1].global_id
    assert links[2].global_id != links[0].global_id


def test_rerank_recent_window_merges_fragmented_gids_respecting_st_and_window() -> None:
    topo = _make_topology()
    assoc = OnlineMtmcAssociator(topo, MtmcConfig(use_rust_gallery=False, tau_visual=0.14))

    v_base = _unit_vec(41)
    v_noise = _unit_vec(42)
    # Cos sim ~0.85 -> c_vis = 0.65*(1-0.85) + 0.035 + 0.25*0.08 ~ 0.153 > tau_visual=0.14
    # so online associate creates fragmented GIDs, then rerank_recent_window merges them.
    v_close = v_base * 0.85 + v_noise * float(np.sqrt(1.0 - 0.85**2))
    v_close /= np.linalg.norm(v_close)

    # Stale GID far outside window_sec (120s) and 15s rerank window should not be merged
    l_stale = assoc.associate(
        TrackletObservation(
            uid="C1:1",
            camera_id="C1",
            track_id=1,
            class_name="car",
            t_start_ms=0,
            t_end_ms=1000,
            emb=v_base,
        )
    )

    # Recent fragmented pair inside window
    l_a = assoc.associate(
        TrackletObservation(
            uid="C1:10",
            camera_id="C1",
            track_id=10,
            class_name="car",
            t_start_ms=200_000,
            t_end_ms=202_000,
            emb=v_base,
        )
    )
    l_b = assoc.associate(
        TrackletObservation(
            uid="C3:20",
            camera_id="C3",
            track_id=20,
            class_name="car",
            t_start_ms=208_000,
            t_end_ms=210_000,
            emb=v_close,
        )
    )
    # Overlapping track on C1 (same time as l_a) -> must NOT merge into l_a/l_b
    l_overlap = assoc.associate(
        TrackletObservation(
            uid="C1:11",
            camera_id="C1",
            track_id=11,
            class_name="car",
            t_start_ms=200_200,
            t_end_ms=202_200,
            emb=v_base,
        )
    )
    # Unrelated vehicle -> must NOT merge
    l_other = assoc.associate(
        TrackletObservation(
            uid="C2:30",
            camera_id="C2",
            track_id=30,
            class_name="car",
            t_start_ms=201_000,
            t_end_ms=202_500,
            emb=_unit_vec(99),
        )
    )

    assert l_a.global_id != l_b.global_id
    merged = assoc.rerank_recent_window(now_ms=210_500, window_ms=15_000)
    assert (l_b.global_id, l_a.global_id) in merged
    assert assoc._uid_to_gid["C3:20"] == l_a.global_id
    assert assoc._uid_to_gid["C1:11"] != l_a.global_id
    assert l_overlap.global_id != l_a.global_id
    assert l_other.global_id != l_a.global_id
    assert l_stale.global_id != l_a.global_id


def test_quality_gate_soft_ceiling_allows_near_field_and_exit_roi_upgrades() -> None:
    gate = LazyQualityGate(ReidConfig(max_keyframes_per_track=2, min_area_vehicle_px=1200.0))

    # Build a synthetic frame: top region blurry/uniform, bottom region textured & sharp
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    for y in range(360, 720, 4):
        frame[y : y + 2, :, :] = 230
    for x in range(0, 1280, 4):
        frame[360:, x : x + 2, 0] = 20

    reasons: list[str] = []
    # Frames 0..15: far-field small blurry boxes burn initial max_keyframes_per_track=2
    for fi in range(16):
        box = (580.0, 100.0 + fi * 2.0, 622.0, 134.0 + fi * 2.0)  # ~1428 px^2
        trk = TrackState(
            track_id=7,
            frame_idx=fi,
            ts_ms=fi * 33,
            xyxy=box,
            conf=0.55,
            class_id=1,
            age_frames=fi + 1,
            time_since_update=0,
        )
        reasons.extend(c.reason for c in gate.select(frame, [trk], frame_idx=fi, ts_ms=fi * 33))

    # Frames 16..35: near-field large sharp box -> QUALITY_REFRESH allowed (> best_quality + 0.08)
    for fi in range(16, 36):
        box = (500.0, 420.0, 720.0, 580.0)  # 220x160 = 35200 px^2 in sharp zone
        trk = TrackState(
            track_id=7,
            frame_idx=fi,
            ts_ms=fi * 33,
            xyxy=box,
            conf=0.95,
            class_id=1,
            age_frames=fi + 1,
            time_since_update=0,
        )
        reasons.extend(c.reason for c in gate.select(frame, [trk], frame_idx=fi, ts_ms=fi * 33))

    # Frame 45: near exit ROI border -> EXIT_ROI allowed up to 2 * max_keyframes_per_track = 4
    exit_trk = TrackState(
        track_id=7,
        frame_idx=45,
        ts_ms=45 * 33,
        xyxy=(500.0, 540.0, 720.0, 700.0),  # y2=700 >= 720 - 0.06*720 = 676.8
        conf=0.95,
        class_id=1,
        age_frames=46,
        time_since_update=0,
    )
    reasons.extend(c.reason for c in gate.select(frame, [exit_trk], frame_idx=45, ts_ms=45 * 33))

    assert "QUALITY_REFRESH" in reasons
    assert "EXIT_ROI" in reasons
    assert 2 < len(reasons) <= 4


def test_topology_symmetric_cross_class_distance_and_min_quasi_overlap() -> None:
    topo = SpatioTemporalGraph(
        cameras={"C1", "C2", "C3"},
        overlap_pairs={("C1", "C2"), ("C2", "C1")},
        transitions={
            ("C1", "C3"): TransitionEdge(
                "C1", "C3", t_min_ms=5000, t_max_ms=25000, mu_ms=8000, sigma_ms=4000
            ),
            ("C3", "C1"): TransitionEdge(
                "C3", "C1", t_min_ms=500, t_max_ms=25000, mu_ms=8000, sigma_ms=4000
            ),
        },
        cfg=MtmcConfig(),
    )

    # 1. Cross-class overlap distance: car (4.5m) vs truck (7.0m) at 5.5m must be symmetric
    res_ct = topo.check_pair(
        cam_a="C1",
        t_start_a=0,
        t_end_a=1000,
        class_a="car",
        world_xy_a=(0.0, 0.0),
        cam_b="C2",
        t_start_b=100,
        t_end_b=1100,
        class_b="truck",
        world_xy_b=(5.5, 0.0),
    )
    res_tc = topo.check_pair(
        cam_a="C2",
        t_start_a=100,
        t_end_a=1100,
        class_a="truck",
        world_xy_a=(5.5, 0.0),
        cam_b="C1",
        t_start_b=0,
        t_end_b=1000,
        class_b="car",
        world_xy_b=(0.0, 0.0),
    )
    assert res_ct == res_tc
    assert res_ct.allowed is True

    # 2. Quasi-overlap uses min(e.t_min_ms) across bidirectional edges (min(5000, 500) <= 2000)
    q_ab = topo.check_pair(
        cam_a="C1",
        t_start_a=0,
        t_end_a=1000,
        class_a="car",
        cam_b="C3",
        t_start_b=500,
        t_end_b=1500,
        class_b="car",
    )
    q_ba = topo.check_pair(
        cam_a="C3",
        t_start_a=500,
        t_end_a=1500,
        class_a="car",
        cam_b="C1",
        t_start_b=0,
        t_end_b=1000,
        class_b="car",
    )
    assert q_ab == q_ba
    assert q_ab.allowed is True
    assert q_ab.reason == "quasi_overlap_transit"


def test_onnx_lpd_and_rtdetr_filter_nonfinite_negative_boxes_and_agnostic_nms(
    tmp_path: Path,
) -> None:
    # 1. YOLO ONNX decoder: NaN/Inf/negative w,h/score>1 filtered before OpenCV NMS; agnostic_nms
    yolo_t = np.zeros((1, 10, 10), dtype=np.float32)
    yolo_t[0, :4, 0] = [np.nan, 320.0, 60.0, 80.0]
    yolo_t[0, 4 + 1, 0] = 0.90
    yolo_t[0, :4, 1] = [320.0, np.inf, 60.0, 80.0]
    yolo_t[0, 4 + 1, 1] = 0.90
    yolo_t[0, :4, 2] = [320.0, 320.0, -20.0, 80.0]
    yolo_t[0, 4 + 1, 2] = 0.90
    yolo_t[0, :4, 3] = [320.0, 320.0, 60.0, 80.0]
    yolo_t[0, 4 + 1, 3] = np.inf
    yolo_t[0, :4, 4] = [320.0, 320.0, 60.0, 80.0]
    yolo_t[0, 4 + 1, 4] = 1.50
    # Valid overlapping person + motorbike
    yolo_t[0, :4, 5] = [300.0, 300.0, 80.0, 140.0]
    yolo_t[0, 4 + 5, 5] = 0.90
    yolo_t[0, :4, 6] = [302.0, 305.0, 78.0, 135.0]
    yolo_t[0, 4 + 0, 6] = 0.78

    dets_batched = decode_yolo_onnx_output(
        yolo_t, orig_wh=(640, 640), scale=1.0, pad_left=0.0, pad_top=0.0, iou_thres=0.45
    )
    assert sorted(int(d.class_id) for d in dets_batched) == [0, 5]

    dets_agnostic = decode_yolo_onnx_output(
        yolo_t,
        orig_wh=(640, 640),
        scale=1.0,
        pad_left=0.0,
        pad_top=0.0,
        iou_thres=0.45,
        agnostic_nms=True,
    )
    assert len(dets_agnostic) == 1
    assert dets_agnostic[0].class_id == 5

    # 2. LPD ONNX decoder: NaN/Inf/negative box dimensions filtered cleanly before cv2.dnn.NMSBoxes
    lpd_t = np.zeros((1, 6, 6), dtype=np.float32)
    lpd_t[0, :4, 0] = [200.0, 200.0, np.nan, 40.0]
    lpd_t[0, 4 + 1, 0] = 0.95
    lpd_t[0, :4, 1] = [200.0, 200.0, 100.0, -10.0]
    lpd_t[0, 4 + 1, 1] = 0.92
    lpd_t[0, :4, 2] = [200.0, 200.0, 100.0, 40.0]
    lpd_t[0, 4 + 1, 2] = np.nan
    lpd_t[0, :4, 3] = [208.0, 208.0, 120.0, 80.0]
    lpd_t[0, 4 + 1, 3] = 0.88
    lpd_dets = decode_lpd_onnx_output(
        lpd_t, orig_wh=(200, 100), scale=2.08, pad_left=0.0, pad_top=104.0
    )
    assert len(lpd_dets) == 1
    assert lpd_dets[0].plate_class == "LpV"

    # 3. RT-DETR E2E adapter: non-finite logits/boxes sanitized; nanmin/nanmax avoids false sigmoid
    boxes = np.array(
        [
            [0.5, 0.5, 0.2, 0.2],
            [0.5, 0.5, 0.2, 0.2],
            [0.5, 0.5, 0.2, 0.2],
            [np.nan, 0.5, 0.2, 0.2],
        ],
        dtype=np.float32,
    )
    scores = np.array(
        [
            [0.0, 0.82, 0.0, 0.0, 0.0, 0.0],
            [np.inf, 0.1, 0.0, 0.0, 0.0, 0.0],
            [np.nan, 0.9, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.85, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    merged = np.concatenate([boxes, scores], axis=1)[None, ...]  # (1, 4, 10)
    onnx_path = tmp_path / "rtdetr_nan.onnx"
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])
    out = helper.make_tensor_value_info("preds", TensorProto.FLOAT, list(merged.shape))
    node = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["preds"],
        value=helper.make_tensor(
            "c_preds", TensorProto.FLOAT, list(merged.shape), merged.flatten().tolist()
        ),
    )
    model = helper.make_model(
        helper.make_graph([node], "rtdetr_nan", [inp], [out]),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 9
    onnx.save(model, str(onnx_path))

    det = OnnxEndToEndNanoDetector(onnx_path, providers=["CPUExecutionProvider"])
    preds = det.predict(np.zeros((480, 640, 3), dtype=np.uint8))
    assert len(preds) == 1
    assert preds[0].class_name == "car"
    assert np.isclose(preds[0].conf, 0.82, atol=1e-5)

    # All-NaN logits must return [] with zero RuntimeWarnings
    all_nan = np.full((1, 2, 10), np.nan, dtype=np.float32)
    nan_path = tmp_path / "rtdetr_all_nan.onnx"
    out_nan = helper.make_tensor_value_info("preds", TensorProto.FLOAT, list(all_nan.shape))
    node_nan = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["preds"],
        value=helper.make_tensor(
            "c_nan", TensorProto.FLOAT, list(all_nan.shape), all_nan.flatten().tolist()
        ),
    )
    model_nan = helper.make_model(
        helper.make_graph([node_nan], "rtdetr_all_nan", [inp], [out_nan]),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model_nan.ir_version = 9
    onnx.save(model_nan, str(nan_path))
    det_nan = OnnxEndToEndNanoDetector(nan_path, providers=["CPUExecutionProvider"])
    assert det_nan.predict(np.zeros((480, 640, 3), dtype=np.uint8)) == []
