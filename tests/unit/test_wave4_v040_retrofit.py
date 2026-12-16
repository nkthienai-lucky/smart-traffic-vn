"""Unit tests verifying Wave 4 / cv-edge-sdk v0.4.0 retrofit in smart-traffic-vn."""

from __future__ import annotations

import threading
import time
import types
import uuid
from pathlib import Path
from typing import Any

import cv_edge_sdk
import numpy as np
import pytest
from cv_edge_sdk.runtime import OverlayHub, ShmLatestSlot

from traffic_vn.errors import AppError as TrafficAppError
from traffic_vn.mtmc.associator import OnlineMtmcAssociator, TrackletObservation
from traffic_vn.mtmc.gallery import PythonVectorGallery, StreamingVectorGallery
from traffic_vn.mtmc.topology import SpatioTemporalGraph
from traffic_vn.runtime.multicam import MultiCamFrameHub
from traffic_vn.runtime.sharded_multicam import ShardedLiveCoordinator
from traffic_vn.runtime.storage import SQLiteEventStore
from traffic_vn.schemas import CameraStreamSpec, MtmcConfig, MultiCamProfileConfig


def test_sdk_v040_and_streaming_gallery_search_batch() -> None:
    assert tuple(int(p) for p in cv_edge_sdk.__version__.split(".")) >= (0, 4, 0)
    rng = np.random.default_rng(42)
    dim = 64
    vecs = rng.normal(size=(6, dim)).astype(np.float32)

    g_rust = StreamingVectorGallery(dim=dim, use_rust=True)
    g_py = PythonVectorGallery(dim=dim)
    for i in range(6):
        g_rust.upsert(f"u{i}", f"G-{i}", f"cam{i % 2}", "car", i * 100, i * 100 + 50, vecs[i])
        g_py.upsert(f"u{i}", f"G-{i}", f"cam{i % 2}", "car", i * 100, i * 100 + 50, vecs[i])

    batches_r = g_rust.search_batch([vecs[0], vecs[3]], top_k=2, approximate=False)
    batches_p = g_py.search_batch([vecs[0], vecs[3]], top_k=2)
    assert [h.uid for h in batches_r[0]] == [h.uid for h in batches_p[0]]
    assert batches_r[0][0].uid == "u0"
    assert batches_r[1][0].uid == "u3"

    batches_i8 = g_rust.search_batch(np.stack([vecs[0], vecs[3]]), top_k=1, approximate=True)
    assert batches_i8[0][0].uid == "u0"
    assert batches_i8[1][0].uid == "u3"


def test_online_mtmc_associator_uses_real_gallery_search_batch_for_dual_emb() -> None:
    topo = SpatioTemporalGraph(cameras={"cam1", "cam2"}, overlap_pairs=set(), transitions={})
    assoc = OnlineMtmcAssociator(topo, MtmcConfig(use_rust_gallery=True))
    dim = 512
    v1 = np.zeros(dim, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(dim, dtype=np.float32)
    v2[1] = 1.0

    other = TrackletObservation(
        uid="cam2:9",
        camera_id="cam2",
        track_id=9,
        class_name="car",
        t_start_ms=10,
        t_end_ms=90,
        emb=v2,
        alt_emb=None,
    )
    assoc._obs_by_uid[other.uid] = other
    assoc._gallery.upsert(other.uid, "G-9", "cam2", "car", 10, 90, other.emb)

    query = TrackletObservation(
        uid="cam1:1",
        camera_id="cam1",
        track_id=1,
        class_name="car",
        t_start_ms=0,
        t_end_ms=100,
        emb=v1,
        alt_emb=v2,
    )
    cands = assoc._collect_candidates(query)
    assert [c.uid for c in cands] == ["cam2:9"]


def test_sqlite_event_store_tuned_wal_pragmas_and_checkpoint(tmp_path: Path) -> None:
    db_path = tmp_path / "wave4_events.db"
    with SQLiteEventStore(db_path) as store:
        assert store.query_journal_mode() == "wal"
        row_temp = store._write_conn.execute("PRAGMA temp_store;").fetchone()
        row_cache = store._write_conn.execute("PRAGMA cache_size;").fetchone()
        assert row_temp is not None and int(row_temp[0]) == 2
        assert row_cache is not None and int(row_cache[0]) == -16384
        ckpt = store.checkpoint("PASSIVE")
        assert len(ckpt) == 3
        with pytest.raises(TrafficAppError):
            store.checkpoint("INVALID")  # type: ignore[arg-type]


def test_sharded_coordinator_shm_overlay_seq_and_active_track_gid(tmp_path: Path) -> None:
    profile = MultiCamProfileConfig(
        profile_name="wave4_shm",
        backend="onnx_cpu",
        ingest_kind="opencv",
        enable_lpr=False,
        enable_reid_mtmc=False,
        vehicle_model_path="v.onnx",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.onnx",
        db_path=str(tmp_path / "sharded.db"),
        streams=[
            CameraStreamSpec(
                camera_id="cam_01",
                source_uri="s1.mp4",
                camera_config_path="configs/cameras/vid1908_img0578.yaml",
            )
        ],
    )
    hub = MultiCamFrameHub(["cam_01"])
    coord = ShardedLiveCoordinator(profile, multi_hub=hub, num_shards=1, overlay_shm_bytes=32_768)
    shm_name = f"tvn_test_{uuid.uuid4().hex[:10]}"
    shm_writer = ShmLatestSlot(shm_name, slot_bytes=32_768, create=True)
    shm_reader = ShmLatestSlot(shm_name, slot_bytes=32_768, create=False)
    try:
        coord._overlay_shms = [shm_reader]
        coord._overlay_shm_seqs = [0]
        coord._global_id_map[("cam_01", 7)] = "G-00077"
        th = threading.Thread(target=coord._merger_loop, daemon=True)
        th.start()
        # Newer SHM seq=2 must NOT be overwritten by stale queue seq=1
        shm_writer.write_json(
            {
                "_ov_seq": 2,
                "shard_agg_fps": 30.0,
                "shard_p95_ms": 2.5,
                "shard_active_tracks": 1,
                "flow_totals": {},
                "cameras": {"cam_01": {"tracks": [[7, 10, 20, 50, 80, 0, ""]]}},
            }
        )
        coord._shard_queues[0].put(
            (
                0,
                {
                    "_ov_seq": 1,
                    "shard_agg_fps": 12.0,
                    "shard_p95_ms": 9.9,
                    "shard_active_tracks": 1,
                    "flow_totals": {},
                    "cameras": {"cam_01": {"tracks": [[7, 0, 0, 1, 1, 0, ""]]}},
                },
            )
        )
        time.sleep(0.08)
        coord._local_stop.set()
        th.join(timeout=1.5)
        ov_hub = OverlayHub()
        assert hasattr(ov_hub, "publish")
        _, snap = hub.snapshot_overlay()
        cams: dict[str, Any] = snap.get("cameras", {})
        assert cams["cam_01"]["tracks"][0][6] == "G-00077"
        assert cams["cam_01"]["tracks"][0][1:5] == [10, 20, 50, 80]
    finally:
        shm_writer.close()
        shm_writer.unlink()
        coord.stop()


def test_embedder_predict_batch_cuda_crops_gpu_static_batch_and_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from traffic_vn.reid.embedder import NanoReIDEmbedder

    class _FakeTensor:
        def __init__(self, arr: np.ndarray, device: str = "cuda:0") -> None:
            self.arr = np.asarray(arr, dtype=np.float32)
            self.device = device

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(int(d) for d in self.arr.shape)

        @property
        def ndim(self) -> int:
            return self.arr.ndim

        @property
        def dtype(self) -> Any:
            return np.float32

        def view(self, *s: int) -> _FakeTensor:
            return _FakeTensor(self.arr.reshape(*s), self.device)

        def to(self, *, dtype: Any = None, device: Any = None) -> _FakeTensor:
            return _FakeTensor(self.arr, self.device)

        def contiguous(self) -> _FakeTensor:
            return _FakeTensor(np.ascontiguousarray(self.arr), self.device)

        def expand(self, *sizes: int) -> _FakeTensor:
            target = tuple(s if s != -1 else self.arr.shape[i] for i, s in enumerate(sizes))
            return _FakeTensor(np.broadcast_to(self.arr, target).copy(), self.device)

        def unsqueeze(self, dim: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self.arr, dim), self.device)

        def norm(self, *, p: int = 2, dim: int = 1, keepdim: bool = True) -> _FakeTensor:
            n = np.linalg.norm(self.arr, axis=dim, keepdims=keepdim)
            return _FakeTensor(n, self.device)

        def __getitem__(self, item: Any) -> _FakeTensor:
            return _FakeTensor(self.arr[item], self.device)

        def __truediv__(self, other: Any) -> _FakeTensor:
            rhs = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.arr / rhs, self.device)

        def __sub__(self, other: Any) -> _FakeTensor:
            rhs = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.arr - rhs, self.device)

        def __gt__(self, val: float) -> _FakeTensor:
            return _FakeTensor((self.arr > val).astype(np.float32), self.device)

    fake_torch = types.SimpleNamespace(
        float32=np.float32,
        tensor=lambda vals, dtype=None, device="cpu": _FakeTensor(np.array(vals), str(device)),
        empty=lambda shape, dtype=None, device="cpu": _FakeTensor(np.empty(shape), str(device)),
        ones_like=lambda t: _FakeTensor(np.ones_like(t.arr), t.device),
        where=lambda cond, a, b: _FakeTensor(np.where(cond.arr > 0, a.arr, b.arr), a.device),
        cat=lambda seq, dim=0: _FakeTensor(np.concatenate([x.arr for x in seq], axis=dim)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    seen_batches: list[int] = []

    class _StaticRunner:
        backend_name = "trt_fp16"
        param_count = 100
        input_shape = (2, 3, 256, 192)
        output_shape = (2, 16)
        _input_dtype = np.float32

        def infer_cuda_tensor_gpu(self, t: _FakeTensor) -> _FakeTensor:
            seen_batches.append(int(t.shape[0]))
            out = np.ones((int(t.shape[0]), 16), dtype=np.float32) * 2.0
            return _FakeTensor(out, t.device)

    emb = NanoReIDEmbedder(runner=_StaticRunner())  # type: ignore[arg-type]
    empty_out = emb.predict_batch_cuda_crops_gpu(_FakeTensor(np.zeros((0, 3, 256, 192))))
    assert empty_out.shape == (0, 16)

    out3 = emb.predict_batch_cuda_crops_gpu(_FakeTensor(np.full((3, 3, 256, 192), 128.0)))
    assert seen_batches == [2, 2]
    assert out3.shape == (3, 16)
    np.testing.assert_allclose(np.linalg.norm(out3.arr, axis=1), np.ones(3), atol=1e-5)
