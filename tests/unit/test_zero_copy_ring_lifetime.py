"""Regression tests: zero-copy NVDEC ring slots must outlive every consumer of their views.

The fake source reproduces the slot policy of ``cv_edge_sdk`` v0.6.0
``ZeroCopyNvdecMultiSource``: batch ``n`` is written into ``ring[n % ring_slots]`` and the
returned frames are views into that slot. No CUDA or torch is needed.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import traffic_vn.runtime.multicam as multicam
import traffic_vn.runtime.nvdec_zero_copy as zc_mod
from traffic_vn.schemas import CameraStreamSpec, MultiCamProfileConfig

_CAM = "cam_00"


class _FakeCudaArray(np.ndarray):
    """NumPy view that passes for a CUDA tensor in the runtime's duck-typed checks."""

    is_cuda = True

    def clone(self) -> _FakeCudaArray:
        return self.copy()

    def cpu(self) -> np.ndarray:
        return np.asarray(self)


class _FakeRingSource:
    is_cuda_zero_copy = True
    last: _FakeRingSource | None = None
    total_batches = 12

    def __init__(self, streams: Any, *, ring_slots: int = 3, **_: Any) -> None:
        self.ring_slots = int(ring_slots)
        self._ring = [np.full((4, 4), -1, dtype=np.int64) for _ in range(self.ring_slots)]
        self.width_by_cam = {_CAM: (832, 480)}
        self.fps_by_cam = {_CAM: 30.0}
        self.last_ready_event: Any | None = None
        self._cond = threading.Condition()
        self.reads = 0
        self.allowed = self.total_batches
        self.closed = False
        _FakeRingSource.last = self

    def read_batch(self, **_: Any) -> tuple[dict[str, Any], dict[str, float]] | None:
        with self._cond:
            self._cond.wait_for(
                lambda: self.closed or self.reads >= self.total_batches or self.reads < self.allowed
            )
            if self.closed or self.reads >= self.total_batches:
                return None
            n = self.reads
            slot = self._ring[n % self.ring_slots]
            slot[...] = n
            self.reads = n + 1
            self._cond.notify_all()
        return {_CAM: slot.view(_FakeCudaArray)}, {_CAM: n / 30.0}

    def allow(self, upto: int) -> None:
        with self._cond:
            self.allowed = upto
            self._cond.notify_all()

    def wait_reads(self, target: int, timeout: float = 5.0) -> bool:
        with self._cond:
            return bool(self._cond.wait_for(lambda: self.reads >= target, timeout=timeout))

    def close(self) -> None:
        with self._cond:
            self.closed = True
            self._cond.notify_all()


def _profile(tmp_path: Path) -> MultiCamProfileConfig:
    return MultiCamProfileConfig(
        profile_name="zc_ring_unit",
        backend="trt_fp16",
        ingest_kind="nvdec",
        target_width=832,
        target_height=480,
        detect_stride=1,
        enable_lpr=False,
        async_lpr=False,
        enable_reid_mtmc=False,
        vehicle_model_path="v.engine",
        lpd_model_path="l.onnx",
        ocr_model_path="o.onnx",
        reid_model_path="r.onnx",
        db_path=str(tmp_path / "ring.db"),
        streams=[
            CameraStreamSpec(
                camera_id=_CAM,
                source_uri="unused.mp4",
                camera_config_path="configs/cameras/vid1908_img0578.yaml",
            )
        ],
    )


class _StubOrchestrator:
    hook: Any = None

    def __init__(self, *_: Any, **__: Any) -> None:
        self.processed = 0

    def process_batch(self, frames_by_cam: Any) -> dict[str, Any]:
        frame, batch_idx, _ = frames_by_cam[_CAM]
        _StubOrchestrator.hook(frame, int(batch_idx))
        self.processed += 1
        return {}

    def close(self) -> dict[str, Any]:
        return {"total_frames_processed": self.processed}


@pytest.fixture
def _patched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(zc_mod, "ZeroCopyNvdecMultiSource", _FakeRingSource)
    monkeypatch.setattr(zc_mod, "is_pynvvideocodec_available", lambda: True)
    monkeypatch.setattr(multicam, "MultiCamEdgeOrchestrator", _StubOrchestrator)


@pytest.mark.usefixtures("_patched")
def test_batch_in_use_survives_maximum_producer_read_ahead(tmp_path: Path) -> None:
    """Blocking prefetch: hold each batch until the producer is as far ahead as it can get."""
    total = _FakeRingSource.total_batches
    queue_depth = 2
    seen: list[tuple[int, int, int]] = []

    def hook(frame: Any, batch_idx: int) -> None:
        src = _FakeRingSource.last
        assert src is not None
        # held batch + `queue_depth` queued batches + one read batch blocked in `put`
        target = min(total, batch_idx + queue_depth + 2)
        assert src.wait_reads(target), f"producer stalled at {src.reads}, expected {target}"
        time.sleep(0.05)
        seen.append((batch_idx, int(frame[0, 0]), src.reads - batch_idx))

    _StubOrchestrator.hook = hook
    multicam.run_multicam_edge_pipeline(
        _profile(tmp_path),
        encode_hud_jpeg=False,
        async_hud=False,
        async_reid=False,
        zero_copy_nvdec=True,
        disable_local_store=True,
    )

    assert [b for b, _, _ in seen] == list(range(total))
    # Pins the premise of the slot count: the producer really does get depth + 2 deep, no deeper.
    assert max(live for _, _, live in seen) == queue_depth + 2
    overwritten = [(b, got) for b, got, _ in seen if got != b]
    assert overwritten == [], f"(batch, content seen while in use): {overwritten}"


@pytest.mark.usefixtures("_patched")
def test_batch_in_use_survives_drop_oldest_producer_lapping_the_ring(tmp_path: Path) -> None:
    """Drop-oldest prefetch never blocks the producer, so no finite ring size is enough."""
    checked: list[tuple[int, int]] = []

    def hook(frame: Any, batch_idx: int) -> None:
        src = _FakeRingSource.last
        assert src is not None
        if not checked:
            target = batch_idx + 2 * src.ring_slots + 1
            assert target < src.total_batches
            src.allow(target)
            assert src.wait_reads(target), f"producer stalled at {src.reads}, expected {target}"
            checked.append((batch_idx, int(frame[0, 0])))
            src.allow(src.total_batches)

    _StubOrchestrator.hook = hook
    orig_init = _FakeRingSource.__init__

    def gated_init(self: _FakeRingSource, *a: Any, **kw: Any) -> None:
        orig_init(self, *a, **kw)
        self.allowed = 1

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_FakeRingSource, "__init__", gated_init)
        multicam.run_multicam_edge_pipeline(
            _profile(tmp_path),
            encode_hud_jpeg=False,
            async_hud=False,
            async_reid=False,
            zero_copy_nvdec=True,
            drop_oldest_ingest=True,
            disable_local_store=True,
        )

    assert checked == [(0, 0)]


class _FakeReidEmbedder:
    def predict_batch(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        return np.zeros((len(crops_bgr), 512), dtype=np.float32)


class _EmptyDetector:
    def predict_batch(self, frames: Any, **_: Any) -> list[list[Any]]:
        return [[] for _ in frames]


@pytest.mark.parametrize("use_rust", [False, True], ids=["python", "rust"])
def test_async_reid_job_does_not_alias_ring_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_rust: bool
) -> None:
    """The async Re-ID worker reads frames after process_batch returns and the slot is reused."""
    started, release = threading.Event(), threading.Event()
    observed: list[int] = []

    def slow_reid_step(self: Any, frames_by_cam: Any, *_: Any, **__: Any) -> None:
        started.set()
        assert release.wait(timeout=5.0)
        observed.append(int(frames_by_cam[_CAM][0][0, 0, 0]))

    monkeypatch.setattr(multicam.MultiCamEdgeOrchestrator, "_run_reid_mtmc_step", slow_reid_step)
    profile = _profile(tmp_path).model_copy(
        update={"enable_reid_mtmc": True, "backend": "onnx_cpu"}
    )
    orch = multicam.MultiCamEdgeOrchestrator(
        profile,
        frame_wh_by_cam={_CAM: (832, 480)},
        fps_by_cam={_CAM: 30.0},
        async_reid=True,
        detector=_EmptyDetector(),  # type: ignore[arg-type]
        reid_embedder=_FakeReidEmbedder(),  # type: ignore[arg-type]
        use_rust_multicam_engine=use_rust,
    )
    assert (orch._rust_engine is not None) is use_rust
    slot = np.full((3, 480, 832), 7, dtype=np.uint8)
    try:
        orch.process_batch({_CAM: (slot.view(_FakeCudaArray), 0, 0)})
        assert started.wait(timeout=5.0), "async Re-ID job was never scheduled"
        slot[...] = 9  # the producer recycles the slot for a later batch
    finally:
        release.set()
        orch.close()

    assert observed[:1] == [7]


def test_own_cuda_frames_fences_the_copy_on_both_sides() -> None:
    calls: list[str] = []

    class _Event:
        def synchronize(self) -> None:
            calls.append("event.synchronize")

    class _Frame:
        is_cuda = True

        def clone(self) -> _Frame:
            calls.append("clone")
            return _Frame()

        def reshape(self, *_: int) -> _Frame:
            return self

        def __getitem__(self, _: object) -> _Frame:
            return self

        def cpu(self) -> None:
            calls.append("cpu")

    host = np.zeros(2)
    out = multicam._own_cuda_frames({"a": _Frame(), "b": _Frame(), "c": host, "d": None}, _Event())
    assert calls == ["event.synchronize", "clone", "clone", "cpu"]
    assert out["c"] is host and out["d"] is None


class _RecordingLogger:
    def __init__(self) -> None:
        self.errors: list[str] = []

    def error(self, msg: str, *_: Any, **__: Any) -> None:
        self.errors.append(msg)

    def warning(self, *_: Any, **__: Any) -> None:
        pass

    def info(self, *_: Any, **__: Any) -> None:
        pass


@pytest.mark.usefixtures("_patched")
def test_reader_failure_is_logged_and_raised_instead_of_looking_like_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def out_of_memory(self: Any) -> Any:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(_FakeCudaArray, "clone", out_of_memory)
    _StubOrchestrator.hook = lambda frame, batch_idx: None
    logger = _RecordingLogger()

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        multicam.run_multicam_edge_pipeline(
            _profile(tmp_path),
            encode_hud_jpeg=False,
            async_hud=False,
            async_reid=False,
            zero_copy_nvdec=True,
            drop_oldest_ingest=True,
            disable_local_store=True,
            logger=logger,  # type: ignore[arg-type]
        )

    assert len(logger.errors) == 1
    assert "CUDA out of memory" in logger.errors[0]


@pytest.mark.parametrize("use_rust", [False, True], ids=["python", "rust"])
@pytest.mark.parametrize("off_by", ["frame_idx", "stagger_phase"])
def test_async_reid_job_copies_only_cameras_due_for_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_rust: bool, off_by: str
) -> None:
    copied: list[int] = []

    def counting_clone(self: _FakeCudaArray) -> _FakeCudaArray:
        copied.append(int(self.flat[0]))
        return self.copy()

    monkeypatch.setattr(_FakeCudaArray, "clone", counting_clone)
    monkeypatch.setattr(
        multicam.MultiCamEdgeOrchestrator, "_run_reid_mtmc_step", lambda *a, **kw: None
    )
    base = _profile(tmp_path)
    second = base.streams[0].model_copy(update={"camera_id": "cam_01"})
    profile = base.model_copy(
        update={
            "enable_reid_mtmc": True,
            "backend": "onnx_cpu",
            "streams": [base.streams[0], second],
        }
    )
    orch = multicam.MultiCamEdgeOrchestrator(
        profile,
        frame_wh_by_cam={_CAM: (832, 480), "cam_01": (832, 480)},
        fps_by_cam={_CAM: 30.0, "cam_01": 30.0},
        async_reid=True,
        reid_extract_stride=2,
        stagger_detect=off_by == "stagger_phase",
        detector=_EmptyDetector(),  # type: ignore[arg-type]
        reid_embedder=_FakeReidEmbedder(),  # type: ignore[arg-type]
        use_rust_multicam_engine=use_rust,
    )
    orch._cam_detect_phase = {_CAM: 0, "cam_01": 1 if off_by == "stagger_phase" else 0}
    second_fi = 1 if off_by == "frame_idx" else 0

    def frame(fill: int) -> Any:
        return np.full((3, 480, 832), fill, dtype=np.uint8).view(_FakeCudaArray)

    try:
        orch.process_batch({_CAM: (frame(10), 0, 0), "cam_01": (frame(20), second_fi, 0)})
    finally:
        orch.close()

    assert copied == [10]


def _run_two_cameras(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frames_before_failure: dict[str, int]
) -> tuple[dict[str, Any], dict[str, int], _RecordingLogger]:
    """Run cam_00 + cam_01 (20 frames each); listed cameras raise after the given frame count."""
    import traffic_vn.runtime.ingest as ingest

    class _Source:
        width, height, fps = 64, 48, 30.0

        def __init__(self, cam_id: str) -> None:
            self._fails_at = frames_before_failure.get(cam_id)

        def __iter__(self) -> Any:
            for i in range(20):
                if i == self._fails_at:
                    raise RuntimeError("decoder died mid-stream")
                yield ingest.VideoFrame(i, i * 33, np.zeros((48, 64, 3), dtype=np.uint8))

        def close(self) -> None:
            pass

    delivered: dict[str, int] = {}

    class _Orchestrator(_StubOrchestrator):
        def process_batch(self, frames_by_cam: Any) -> dict[str, Any]:
            for cid in frames_by_cam:
                delivered[cid] = delivered.get(cid, 0) + 1
            self.processed += 1
            return {}

    monkeypatch.setattr(ingest, "create_video_source", lambda uri, **kw: _Source(kw["cam_id"]))
    monkeypatch.setattr(multicam, "MultiCamEdgeOrchestrator", _Orchestrator)
    base = _profile(tmp_path)
    second = base.streams[0].model_copy(update={"camera_id": "cam_01"})
    profile = base.model_copy(
        update={
            "backend": "onnx_cpu",
            "ingest_kind": "opencv",
            "streams": [base.streams[0], second],
        }
    )
    logger = _RecordingLogger()
    summary = multicam.run_multicam_edge_pipeline(
        profile,
        encode_hud_jpeg=False,
        async_hud=False,
        async_reid=False,
        prefetch_ingest=True,
        disable_local_store=True,
        logger=logger,  # type: ignore[arg-type]
    )
    return summary, delivered, logger


def test_one_failed_camera_is_dropped_and_reported_while_the_other_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary, delivered, logger = _run_two_cameras(tmp_path, monkeypatch, {"cam_01": 3})

    assert delivered == {"cam_00": 20, "cam_01": 3}
    assert summary["failed_cameras"] == {"cam_01": "RuntimeError: decoder died mid-stream"}
    assert logger.errors == [
        "Ingest reader for cam_01 failed: RuntimeError: decoder died mid-stream"
    ]


def test_run_raises_when_every_camera_reader_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RuntimeError, match="decoder died mid-stream"):
        _run_two_cameras(tmp_path, monkeypatch, {"cam_00": 2, "cam_01": 3})


def test_clean_run_reports_no_failed_cameras(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary, delivered, logger = _run_two_cameras(tmp_path, monkeypatch, {})

    assert delivered == {"cam_00": 20, "cam_01": 20}
    assert summary["failed_cameras"] == {}
    assert logger.errors == []
