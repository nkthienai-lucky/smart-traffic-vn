"""Unit tests verifying Wave 3 Stage 3 Rust FFI & CMC retrofit in smart-traffic-vn."""

from __future__ import annotations

import numpy as np
from cv_edge_sdk.tracking.cbiou import linear_match
from cv_edge_sdk.tracking.tracker import RustMultiCamEngine, UnifiedTracker, UnifiedTrackerConfig


def test_wave3_sdk_rust_lsap_and_update_arrays_available() -> None:
    """Verify updated cv_edge_sdk + cv_edge_sdk_rs expose solve_lsap and update_arrays."""
    import cv_edge_sdk_rs

    assert hasattr(cv_edge_sdk_rs, "solve_lsap")
    assert hasattr(RustMultiCamEngine, "step_batch_packed_arrays")

    cost = np.array([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0]], dtype=np.float64)
    assert linear_match(cost, max_cost=3.0) == [(0, 1), (1, 0)]

    trk = UnifiedTracker(UnifiedTrackerConfig(instant_confirm_conf=0.5), backend="rust")
    tids, xyxy, confs, cids, ages, tsus, hits, feet, occ = trk.update_arrays(
        np.array([[10.0, 20.0, 50.0, 80.0]], dtype=np.float32),
        np.array([0.9], dtype=np.float32),
        np.array([0], dtype=np.int64),
        0,
        0,
        frame_wh=(640, 480),
    )
    assert tids.tolist() == [1]
    assert xyxy.shape == (1, 4)
    assert confs.shape == (1,)
    assert cids.tolist() == [0]
    assert ages.tolist() == [1]
    assert tsus.tolist() == [0]
    assert hits.tolist() == [1]
    assert feet.shape == (1, 2)
    assert occ.tolist() == [False]


def test_multicam_process_batch_rust_packed_arrays_overlay_unpack() -> None:
    """Verify _process_batch_rust uses step_batch_packed_arrays cleanly when available."""
    import threading
    from unittest.mock import MagicMock, patch

    from traffic_vn.runtime.multicam import MultiCamEdgeOrchestrator

    orch = MultiCamEdgeOrchestrator.__new__(MultiCamEdgeOrchestrator)
    orch._profile = MagicMock(detect_stride=1, profile_name="p", backend="onnx_cpu")
    orch._stagger_detect = False
    orch._cam_detect_phase = {}
    orch._gpu_motion_gate = None
    orch._cam_order = ["cam0"]
    orch._last_frame_idx_by_cam = {}
    orch._motion_skipped_by_cam = {"cam0": 0}
    orch._rust_cam_index = {"cam0": 0}
    orch._reid_extract_stride = 1
    orch._detector_runs = 0
    orch._analytics_on_detect_only = False
    orch._multi_hub = None
    orch._overlay_callback = MagicMock()
    orch.reid_embedder = None
    orch.store = None
    orch._external_mtmc_callback = None
    orch._total_violations_by_cam = {"cam0": 0}
    orch._last_analytics_by_cam = {}
    orch._latest_flows = {"cam0": {}}
    orch._async_reid = False
    orch._reid_thread = None
    orch._track_global_ids = {"cam0": {7: "g_7"}}
    orch._global_id_lock = threading.Lock()
    orch._frame_wh = {"cam0": (1280, 720)}
    orch._cam_lines_overlay = {}
    orch._last_overlay_cam_by_cam = {}
    orch._last_snap_by_cam = {}
    orch._last_tel_dump = {}
    orch._batch_latencies_ms = []
    orch._wall_batch_latencies_ms = []
    orch._last_batch_wall_ts = None
    orch._batches_processed = 0
    orch._total_frames_processed = 0
    orch._confirmed_plates = {}
    orch._plate_state_lock = threading.Lock()
    orch.detector = MagicMock()
    orch.detector.predict_batch_packed.return_value = (
        np.zeros((0, 5), dtype=np.float32),
        np.zeros((0,), dtype=np.int64),
        [0, 0],
    )
    orch._trackers = {"cam0": MagicMock()}
    orch._analytics = {"cam0": MagicMock()}

    mock_engine = MagicMock()
    mock_engine.step_batch_packed_arrays.return_value = (
        [1],
        np.array([[7, 2, 10, 20, 50, 80, 42]], dtype=np.int64),
        np.array([[3.0, -1.0, 12.5, 44.0]], dtype=np.float32),
        np.array([True], dtype=bool),
        [0, 1],
        [[]],
        [[]],
        [None],
    )
    orch._rust_engine = mock_engine

    with patch.object(orch, "_run_reid_mtmc_step", MagicMock()):
        res = orch._process_batch_rust(
            {"cam0": (np.zeros((48, 64, 3), dtype=np.uint8), 0, 33)},
            cam_ids=["cam0"],
            clip_time_by_cam={"cam0": 0.033},
            ready_event=None,
            t0=0.0,
        )
    assert "cam0" in res
    mock_engine.step_batch_packed_arrays.assert_called_once()
    ov_entry = orch._last_overlay_cam_by_cam["cam0"]
    assert ov_entry["tracks"] == [[7, 2, 10, 20, 50, 80, "g_7", 42, 3.0, -1.0]]
    assert isinstance(ov_entry["tracks"][0][8], float)

    # Multi-cam mixed empty/non-empty slice + spd_i == -1 -> None + M == 0
    orch._cam_order = ["cam0", "cam1"]
    orch._rust_cam_index = {"cam0": 0, "cam1": 1}
    orch._motion_skipped_by_cam = {"cam0": 0, "cam1": 0}
    orch._latest_flows = {"cam0": {}, "cam1": {}}
    orch._frame_wh = {"cam0": (1280, 720), "cam1": (1280, 720)}
    orch._track_global_ids = {"cam0": {}, "cam1": {}}
    orch._trackers = {"cam0": MagicMock(), "cam1": MagicMock()}
    orch._analytics = {"cam0": MagicMock(), "cam1": MagicMock()}

    mock_engine.step_batch_packed_arrays.return_value = (
        [0, 1],
        np.array([[9, 1, 1, 2, 3, 4, -1]], dtype=np.int64),
        np.array([[0.0, 2.0, 0.0, 0.0]], dtype=np.float32),
        np.array([False], dtype=bool),
        [0, 0, 1],
        [[], []],
        [[], []],
        [None, None],
    )
    with patch.object(orch, "_run_reid_mtmc_step", MagicMock()):
        orch._process_batch_rust(
            {
                "cam0": (np.zeros((48, 64, 3), dtype=np.uint8), 1, 66),
                "cam1": (np.zeros((48, 64, 3), dtype=np.uint8), 1, 66),
            },
            cam_ids=["cam0", "cam1"],
            clip_time_by_cam={"cam0": 0.066, "cam1": 0.066},
            ready_event=None,
            t0=0.0,
        )
    assert orch._last_overlay_cam_by_cam["cam0"]["tracks"] == []
    assert orch._last_overlay_cam_by_cam["cam1"]["tracks"] == [
        [9, 1, 1, 2, 3, 4, None, None, 0.0, 2.0]
    ]

    # M == 0 empty arrays + fallback to step_batch_packed when arrays API is absent
    from types import SimpleNamespace

    legacy_engine = SimpleNamespace(
        step_batch_packed=MagicMock(return_value=[(0, [], [], [], None), (0, [], [], [], None)])
    )
    orch._rust_engine = legacy_engine
    with patch.object(orch, "_run_reid_mtmc_step", MagicMock()):
        orch._process_batch_rust(
            {
                "cam0": (np.zeros((48, 64, 3), dtype=np.uint8), 2, 99),
                "cam1": (np.zeros((48, 64, 3), dtype=np.uint8), 2, 99),
            },
            cam_ids=["cam0", "cam1"],
            clip_time_by_cam={"cam0": 0.099, "cam1": 0.099},
            ready_event=None,
            t0=0.0,
        )
    legacy_engine.step_batch_packed.assert_called_once()
