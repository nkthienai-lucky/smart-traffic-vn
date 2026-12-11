"""Unit tests for All-Nano Re-ID primitives, Lab attributes, Quality Gate, and Rust SIMD Gallery."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from traffic_vn.errors import ErrorCode
from traffic_vn.mtmc.gallery import StreamingVectorGallery
from traffic_vn.reid.attributes import (
    bhattacharyya_distance,
    decode_attr_b64,
    encode_attr_b64,
    extract_lab_color_descriptor,
)
from traffic_vn.reid.embedder import (
    NanoReIDEmbedder,
    decode_embedding_f16_b64,
    detect_embedding_collapse,
    encode_embedding_f16_b64,
)
from traffic_vn.reid.pooling import DualPrototypePooler, part_aware_cosine_sim
from traffic_vn.reid.quality_gate import LazyQualityGate
from traffic_vn.schemas import ReidConfig, TrackState


def test_osnet_ain_dual_part_param_budget_and_output_norm() -> None:
    torch = pytest.importorskip("torch")  # torch ships only with the `gpu` extra
    from traffic_vn.reid.osnet_model import OSNetAinDualPart, count_model_parameters

    model = OSNetAinDualPart(num_classes=50).eval()
    params = count_model_parameters(model)
    assert params <= 3_000_000
    x = torch.randn(3, 3, 256, 192, dtype=torch.float32)
    with torch.no_grad():
        emb, fg, fu, fl = model.extract_branches(x)
    assert emb.shape == (3, 512)
    assert fg.shape == (3, 256)
    assert fu.shape == (3, 128)
    assert fl.shape == (3, 128)
    assert torch.allclose(emb.norm(dim=1), torch.ones(3), atol=1e-5)


def test_nano_reid_embedder_ort_and_openvino_parity(tmp_path: Path) -> None:
    onnx_path = tmp_path / "tiny_reid.onnx"
    conv_w = helper.make_tensor(
        "W", TensorProto.FLOAT, [64, 3, 3, 3], np.linspace(-0.05, 0.05, 64 * 27, dtype=np.float32)
    )
    fc_w = helper.make_tensor(
        "FC", TensorProto.FLOAT, [64, 512], np.linspace(-0.03, 0.03, 64 * 512, dtype=np.float32)
    )
    graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["w"], value=conv_w),
            helper.make_node("Constant", [], ["fc"], value=fc_w),
            helper.make_node("Conv", ["images", "w"], ["f"], pads=[1, 1, 1, 1]),
            helper.make_node("GlobalAveragePool", ["f"], ["p"]),
            helper.make_node("Flatten", ["p"], ["s"], axis=1),
            helper.make_node("MatMul", ["s", "fc"], ["embeddings"]),
        ],
        "tiny_reid",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [None, 3, 64, 48])],
        [helper.make_tensor_value_info("embeddings", TensorProto.FLOAT, [None, 512])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.save(model, str(onnx_path))

    emb_ort = NanoReIDEmbedder(onnx_path, backend="onnx_cpu", input_hw=(64, 48))
    emb_ov = NanoReIDEmbedder(onnx_path, backend="openvino_cpu", input_hw=(64, 48))
    rng = np.random.default_rng(13)
    crops = [rng.integers(0, 256, size=(80, 60, 3), dtype=np.uint8) for _ in range(4)]

    v_ort = emb_ort.predict_batch(crops)
    v_ov = emb_ov.predict_batch(crops)
    assert v_ort.shape == v_ov.shape == (4, 512)
    cos = (v_ort * v_ov).sum(axis=1)
    assert float(np.min(cos)) > 0.9999

    b64 = encode_embedding_f16_b64(v_ort[0])
    decoded = decode_embedding_f16_b64(b64)
    assert float(np.dot(decoded, v_ort[0])) > 0.999
    assert detect_embedding_collapse(np.repeat(v_ort[:1], 4, axis=0)) is True


def test_lab_color_attributes_quality_gate_and_dual_prototype_pooling() -> None:
    blue = np.zeros((64, 48, 3), dtype=np.uint8)
    blue[:, :, 0] = 220
    red = np.zeros((64, 48, 3), dtype=np.uint8)
    red[:, :, 2] = 220
    hb = extract_lab_color_descriptor(blue)
    hr = extract_lab_color_descriptor(red)
    assert bhattacharyya_distance(hb, hb) < 1e-5
    assert bhattacharyya_distance(hb, hr) > 0.35
    hb_rt = decode_attr_b64(encode_attr_b64(hb))
    assert bhattacharyya_distance(hb, hb_rt) < 0.02

    gate = LazyQualityGate(ReidConfig(max_keyframes_per_track=4))
    rng = np.random.default_rng(9)
    frame = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    reasons: list[str] = []
    # Track 1 moves forward, turns 90 deg, and approaches border -> fires BIRTH + VIEWPOINT_SHIFT
    for fi in range(40):
        if fi < 15:
            x, y = 300.0 + fi * 12.0, 280.0
        else:
            x, y = 480.0, 280.0 + (fi - 15) * 14.0
        trk = TrackState(
            track_id=1,
            frame_idx=fi,
            ts_ms=fi * 33,
            xyxy=(x, y, x + 70.0, y + 110.0),
            conf=0.88,
            class_id=0,
            age_frames=fi + 1,
            time_since_update=0,
        )
        cands = gate.select(frame, [trk], frame_idx=fi, ts_ms=fi * 33)
        reasons.extend(c.reason for c in cands)
    assert "TRACK_BIRTH" in reasons
    assert "VIEWPOINT_SHIFT" in reasons
    assert gate.skip_ratio >= 0.85

    # Occlusion-aware dual prototype pooling
    pooler = DualPrototypePooler(ReidConfig(alt_proto_cos_thres=0.72, alt_proto_min_quality=0.60))
    v_front = np.zeros(512, dtype=np.float32)
    v_front[:384] = 1.0
    v_front /= np.linalg.norm(v_front)
    v_side = np.zeros(512, dtype=np.float32)
    v_side[384:] = 1.0
    v_side /= np.linalg.norm(v_side)
    pooler.add_observation(1, v_front, quality=0.85, part_vis=(1.0, 0.9), attr_hist=hb)
    proto = pooler.add_observation(1, v_side, quality=0.80, part_vis=(1.0, 0.2), attr_hist=hb)
    assert proto.alt_emb is not None

    # Heavy lower occlusion: differing [384:512] must not collapse global+upper match
    q_occ = v_front.copy()
    q_occ[384:] = -0.3
    q_occ /= np.linalg.norm(q_occ)
    sim_raw = float(np.dot(q_occ, v_front))
    sim_occ = part_aware_cosine_sim(q_occ, v_front, part_vis_q=(1.0, 0.15), part_vis_p=(1.0, 0.90))
    assert sim_occ > 0.85 and sim_occ > sim_raw + 0.40


def test_rust_simd_vs_python_vector_gallery_exact_parity() -> None:
    assert ErrorCode.CV_REID_001.value == "CV_REID_001"
    g_rs = StreamingVectorGallery(dim=512, use_rust=True)
    g_py = StreamingVectorGallery(dim=512, use_rust=False)
    assert g_rs.uses_rust is True
    assert g_py.uses_rust is False

    rng = np.random.default_rng(101)
    for i in range(40):
        e = rng.normal(size=512).astype(np.float32)
        alt = rng.normal(size=512).astype(np.float32) if i % 2 == 0 else None
        pv = (1.0, 0.20 if i % 5 == 0 else 0.95)
        plate = f"59Y1{1000 + i}" if i % 4 == 0 else None
        for g in (g_rs, g_py):
            g.upsert(
                f"cam_{i % 3}:t{i}",
                f"G-{i // 3}",
                f"C{(i % 3) + 1}",
                "motorbike" if i % 2 == 0 else "car",
                i * 200,
                i * 200 + 800,
                e,
                alt_emb=alt,
                part_vis=pv,
                plate_text=plate,
            )

    assert len(g_rs) == len(g_py) == 40
    q = rng.normal(size=512).astype(np.float32)
    hits_rs = g_rs.search(
        q,
        exclude_cam="C1",
        allowed_classes=["motorbike", "car"],
        top_k=8,
        query_part_vis=(1.0, 0.25),
    )
    hits_py = g_py.search(
        q,
        exclude_cam="C1",
        allowed_classes=["motorbike", "car"],
        top_k=8,
        query_part_vis=(1.0, 0.25),
    )
    assert [h.uid for h in hits_rs] == [h.uid for h in hits_py]
    assert max(abs(a.sim - b.sim) for a, b in zip(hits_rs, hits_py, strict=True)) < 1e-5

    assert g_rs.update_global_id("G-0", "G-999") == g_py.update_global_id("G-0", "G-999")
    assert len(g_rs.lookup_by_plate("59Y11004")) == len(g_py.lookup_by_plate("59Y11004")) == 1
    assert g_rs.evict_older_than(2500) == g_py.evict_older_than(2500)
    assert len(g_rs) == len(g_py)
