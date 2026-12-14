"""Unit tests for M5 MotionGate, SQLite WAL EventStore, Stride Tracker, and LPR Pruning."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector
from traffic_vn.lpr.ocr_onnx_adapter import OnnxPlateOcr
from traffic_vn.lpr.pipeline import LprCascade
from traffic_vn.runtime.motion_gate import MotionGate
from traffic_vn.runtime.storage import SQLiteEventStore
from traffic_vn.schemas import (
    Detection,
    FlowCountEvent,
    MotionGateConfig,
    TelemetrySnapshot,
    TrackPlateState,
    ViolationEvent,
    ViolationPlateUpdate,
)
from traffic_vn.tracking.factory import create_tracker


def test_motion_gate_warmup_skip_hysteresis_and_refresh() -> None:
    cfg = MotionGateConfig(
        enabled=True,
        downscale_width=64,
        downscale_height=48,
        pixel_diff_threshold=15,
        min_changed_ratio=0.05,
        hold_frames=2,
        max_skip_frames=3,
    )
    gate = MotionGate(cfg)
    bg = np.full((96, 128, 3), 40, dtype=np.uint8)
    moved = bg.copy()
    moved[10:70, 20:100] = 220

    # Frame 0: warmup opens gate + sets hold_remaining=2
    assert gate.step(bg).should_detect is True
    assert gate.step(bg).reason == "hysteresis_hold"
    assert gate.step(bg).reason == "hysteresis_hold"

    # Next 3 static frames skip (consecutive_skipped goes 1, 2, 3), 4th forces periodic_refresh.
    assert gate.step(bg).should_detect is False
    assert gate.step(bg).should_detect is False
    assert gate.step(bg).should_detect is False
    dec_refresh = gate.step(bg)
    assert dec_refresh.should_detect is True
    assert dec_refresh.reason == "periodic_refresh"

    # Sudden motion immediately opens gate.
    dec_motion = gate.step(moved)
    assert dec_motion.should_detect is True
    assert dec_motion.reason == "motion"


def test_sqlite_wal_store_idempotency_and_late_plate_update(tmp_path: Path) -> None:
    db_path = tmp_path / "events.db"
    store = SQLiteEventStore(db_path)
    try:
        assert store.query_journal_mode().lower() == "wal"

        flow = FlowCountEvent(
            camera_id="cam1",
            line_id="l1",
            direction="away_from_cam",
            track_id=7,
            class_id=0,
            class_name="motorbike",
            frame_idx=12,
            ts_ms=400,
            footpoint_px=(200.0, 300.0),
        )
        # Re-inserting same flow event must remain idempotent via UNIQUE constraint.
        store.record_flow_events([flow])
        store.record_flow_events([flow])
        flow_res = store.query_flow()
        assert flow_res["totals"]["l1"]["away_from_cam"]["motorbike"] == 1
        assert len(flow_res["recent"]) == 1

        vio = ViolationEvent(
            event_id="cam1_OVERSPEED_t7_ep1",
            camera_id="cam1",
            track_id=7,
            violation_type="OVERSPEED",
            rule_id="overspeed",
            class_id=0,
            class_name="motorbike",
            plate_text=None,
            speed_kmh=72.5,
            world_xy_m=(3.0, 12.0),
            bbox_xyxy=(180.0, 220.0, 220.0, 300.0),
            frame_idx=15,
            ts_ms=500,
            evidence={"limit": 50.0},
        )
        store.record_violations([vio])
        store.apply_plate_updates(
            [
                ViolationPlateUpdate(
                    event_id="cam1_OVERSPEED_t7_ep1",
                    camera_id="cam1",
                    track_id=7,
                    plate_text="29A12345",
                    frame_idx=24,
                    ts_ms=800,
                )
            ]
        )
        # Re-recording original un-plated violation must preserve attached plate_text.
        store.record_violations([vio])
        vios = store.query_violations()
        assert len(vios) == 1
        assert vios[0]["plate_text"] == "29A12345"

        store.upsert_confirmed_plates(
            "cam1",
            {
                7: TrackPlateState(
                    track_id=7,
                    status="CONFIRMED",
                    plate_text="29A12345",
                    conf=0.92,
                    valid_votes=3,
                    consensus_ratio=1.0,
                    locked=True,
                )
            },
            frame_idx=24,
        )
        plates = store.query_plates()
        assert len(plates) == 1 and plates[0]["plate_text"] == "29A12345"
        assert plates[0]["updated_frame_idx"] == 24

        # Unchanged plate state at a later frame must perform zero SQLite writes.
        changes_before = store._conn.total_changes
        store.upsert_confirmed_plates(
            "cam1",
            {
                7: TrackPlateState(
                    track_id=7,
                    status="CONFIRMED",
                    plate_text="29A12345",
                    conf=0.92,
                    valid_votes=3,
                    consensus_ratio=1.0,
                    locked=True,
                )
            },
            frame_idx=50,
        )
        assert store._conn.total_changes == changes_before
        assert store.query_plates()[0]["updated_frame_idx"] == 24

        # Changed vote count / conf must persist the new update cleanly.
        store.upsert_confirmed_plates(
            "cam1",
            {
                7: TrackPlateState(
                    track_id=7,
                    status="CONFIRMED",
                    plate_text="29A12345",
                    conf=0.95,
                    valid_votes=4,
                    consensus_ratio=1.0,
                    locked=True,
                )
            },
            frame_idx=60,
        )
        assert store._conn.total_changes > changes_before
        assert store.query_plates()[0]["updated_frame_idx"] == 60

        for idx in range(3):
            store.record_telemetry(
                TelemetrySnapshot(
                    ts_iso=datetime.now(UTC).isoformat(),
                    profile_name="test_prof",
                    backend="openvino_cpu",
                    camera_id="cam1",
                    frame_idx=idx * 10,
                    detector_runs=idx + 1,
                    motion_skipped_frames=0,
                    effective_fps=25.0 + idx,
                    latency_p95_ms=12.0,
                    active_tracks=2,
                    confirmed_plates=1,
                    total_violations=1,
                    peak_vram_mb=0.0,
                    peak_rss_mb=256.0,
                )
            )
        tels = store.query_telemetry(limit=2)
        assert len(tels) == 2
        assert tels[0]["frame_idx"] == 20
    finally:
        store.close()


def test_adaptive_stride_preserves_tentative_tracks_until_confirmation() -> None:
    tracker = create_tracker(None, effective_fps=30.0)
    # Use conf in [activation_thres, fast_confirm_conf) so track requires 3 hits across skips.
    det = Detection(xyxy=(100.0, 200.0, 160.0, 300.0), conf=0.58, class_id=1, class_name="car")

    # Frame 0 detect (hits=1), frames 1 & 2 stride skip, frame 3 detect (hits=2),
    # frames 4 & 5 stride skip, frame 6 detect (hits=3 -> confirms!).
    assert tracker.update([det], frame_idx=0, ts_ms=0, frame_wh=(1280, 720)) == []
    assert tracker.predict_only(1, 33, frame_wh=(1280, 720), is_stride_skip=True) == []
    assert tracker.predict_only(2, 66, frame_wh=(1280, 720), is_stride_skip=True) == []
    assert tracker.update([det], frame_idx=3, ts_ms=100, frame_wh=(1280, 720)) == []
    assert tracker.predict_only(4, 133, frame_wh=(1280, 720), is_stride_skip=True) == []
    assert tracker.predict_only(5, 166, frame_wh=(1280, 720), is_stride_skip=True) == []
    confirmed = tracker.update([det], frame_idx=6, ts_ms=200, frame_wh=(1280, 720))
    assert len(confirmed) == 1
    assert confirmed[0].time_since_update == 0

    # Stride skip on confirmed track keeps time_since_update == 0 so analytics keeps running.
    interp = tracker.predict_only(7, 233, frame_wh=(1280, 720), is_stride_skip=True)
    assert len(interp) == 1
    assert interp[0].time_since_update == 0


def test_lpr_cascade_prune_stale_tracks_works_on_skipped_frames(tmp_path: Path) -> None:
    # Build dummy minimal valid ONNX runners via synthetic helper from existing modules
    import onnx
    from onnx import TensorProto, helper

    lpd_path = tmp_path / "lpd.onnx"
    ocr_path = tmp_path / "ocr.onnx"

    lpd_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Constant",
                    inputs=[],
                    outputs=["output0"],
                    value=helper.make_tensor(
                        "v", TensorProto.FLOAT, [1, 18, 1], np.zeros(18, dtype=np.float32)
                    ),
                )
            ],
            "lpd_g",
            [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 416, 416])],
            [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 18, 1])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=10,
    )
    ocr_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Constant",
                    inputs=[],
                    outputs=["logits"],
                    value=helper.make_tensor(
                        "v", TensorProto.FLOAT, [1, 40, 38], np.zeros(40 * 38, dtype=np.float32)
                    ),
                )
            ],
            "ocr_g",
            [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 40, 160])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 40, 38])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=10,
    )
    onnx.save(lpd_model, str(lpd_path))
    onnx.save(ocr_model, str(ocr_path))

    lpd = OnnxLpdPoseDetector(lpd_path, providers=["CPUExecutionProvider"])
    ocr = OnnxPlateOcr(ocr_path, providers=["CPUExecutionProvider"])
    cascade = LprCascade(lpd, ocr, cam_id="unit_cam")

    cascade._voter.record_attempt(42, cam_id="unit_cam", frame_id=1)
    assert 42 in cascade.prune_stale_tracks({42}, frame_idx=2)
    assert 42 in cascade.prune_stale_tracks(set(), frame_idx=3)  # retained during grace window
    assert cascade.prune_stale_tracks(set(), frame_idx=65) == {}  # evicted after >60 grace frames


def test_sqlite_store_preserves_transaction_atomicity(tmp_path: Path) -> None:
    store = SQLiteEventStore(tmp_path / "tx_atomicity.db")
    try:
        assert store._conn.isolation_level is None
        try:
            with store._db.transaction():
                store._db.execute(
                    "INSERT INTO flow_events("
                    "camera_id, line_id, direction, track_id, class_id, "
                    "class_name, frame_idx, ts_ms, footpoint_x, footpoint_y"
                    ") VALUES ('c1', 'l1', 'in', 1, 0, 'motorbike', 1, 0, 10.0, 20.0)"
                )
                assert store._conn.in_transaction
                raise RuntimeError("simulated mid-transaction failure")
        except RuntimeError:
            pass
        assert not store._conn.in_transaction
        row = store._conn.execute(
            "SELECT track_id FROM flow_events WHERE camera_id = 'c1'"
        ).fetchone()
        assert row is None
    finally:
        store.close()
