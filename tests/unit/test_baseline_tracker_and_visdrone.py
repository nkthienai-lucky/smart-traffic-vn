"""Unit tests for BaselineByteTrack, proxy metrics, and VisDrone 10 FPS GT subsampling."""

from __future__ import annotations

import configparser
from pathlib import Path

from eval.bench_visdrone_b0 import prepare_subsampled_visdrone_gt
from eval.proxy_metrics import compute_proxy_metrics
from traffic_vn.schemas import Detection, TrackState
from traffic_vn.tracking.baseline_bytetrack import BaselineByteTrack


def _det(x1: float, y1: float, x2: float, y2: float, conf: float, cid: int = 0) -> Detection:
    names = {0: "motorbike", 1: "car", 2: "bus", 3: "truck", 4: "bicycle", 5: "person"}
    return Detection(xyxy=(x1, y1, x2, y2), conf=conf, class_id=cid, class_name=names[cid])  # type: ignore[arg-type]


def test_bytetrack_per_class_matching_fps_buffer_and_predict_only() -> None:
    trk_30 = BaselineByteTrack(effective_fps=30.0, lost_track_buffer_sec=2.0)
    assert trk_30.lost_track_buffer_frames == 60

    trk_10 = BaselineByteTrack(effective_fps=10.0, lost_track_buffer_sec=2.0)
    assert trk_10.lost_track_buffer_frames == 20

    # Overlapping motorbike (0) and car (1) stay separate tracks (per-class matching)
    for f in range(4):
        d_moto = _det(100.0 + f * 2, 100.0, 150.0 + f * 2, 180.0, 0.80, cid=0)
        d_car = _det(100.0 + f * 2, 100.0, 150.0 + f * 2, 180.0, 0.80, cid=1)
        active = trk_30.update([d_moto, d_car], frame_idx=f, ts_ms=f * 33, frame_wh=(640, 480))

    assert len(active) == 2
    assert {t.class_id for t in active} == {0, 1}

    # predict_only advances tracks safely with valid clamped xyxy inside frame bounds
    for f in range(4, 12):
        pred_tracks = trk_30.predict_only(frame_idx=f, ts_ms=f * 33, frame_wh=(640, 480))
        assert len(pred_tracks) == 2
        for pt in pred_tracks:
            x1, y1, x2, y2 = pt.xyxy
            assert 0.0 <= x1 < x2 <= 640.0
            assert 0.0 <= y1 < y2 <= 480.0


def test_proxy_metrics_ignores_warmup_and_stationary_long_stops() -> None:
    # Track 1: stationary vehicle present from frame 0 to 29 (30 frames) -> NOT a ghost!
    # Track 2: brief 3-frame ghost appearing inside interior ROI at frame 20 -> ghost & frag!
    per_frame_tracks: list[list[TrackState]] = []
    per_frame_dets: list[list[Detection]] = []
    for f in range(30):
        frame_trks = [
            TrackState(
                track_id=1,
                frame_idx=f,
                ts_ms=f * 33,
                xyxy=(300.0, 200.0, 360.0, 280.0),
                conf=0.85,
                class_id=0,
                age_frames=f + 1,
                time_since_update=0,
            )
        ]
        if 20 <= f <= 22:
            frame_trks.append(
                TrackState(
                    track_id=2,
                    frame_idx=f,
                    ts_ms=f * 33,
                    xyxy=(500.0, 300.0, 540.0, 350.0),
                    conf=0.60,
                    class_id=0,
                    age_frames=f - 19,
                    time_since_update=0,
                )
            )
        per_frame_tracks.append(frame_trks)
        per_frame_dets.append(
            [_det(300.0, 200.0, 360.0, 280.0, 0.85), _det(10.0, 10.0, 30.0, 30.0, 0.40)]
        )

    metrics = compute_proxy_metrics(
        per_frame_detections=per_frame_dets,
        per_frame_tracks=per_frame_tracks,
        frame_wh=(1000, 1000),
        warmup_frames=15,
    )
    assert metrics["total_confirmed_tracks"] == 2
    # Only track 2 was born after warmup=15 inside interior ROI -> 1 / 15 * 1000 = 66.667
    assert metrics["track_fragmentation_rate_per_1k_frames"] == 66.667
    # Only track 2 has age < 5 -> 0.5; stationary track 1 (age=30 >= 10) is NOT penalized
    assert metrics["short_track_ghost_ratio"] == 0.5
    assert metrics["stationary_short_ghost_ratio"] == 0.5
    assert metrics["low_conf_detection_ratio"] == 0.5


def test_prepare_subsampled_visdrone_gt_reindexes_frames_and_seqinfo(tmp_path: Path) -> None:
    src = tmp_path / "visdrone_val"
    seq = src / "uav_test_seq"
    (seq / "gt").mkdir(parents=True)
    (seq / "seqinfo.ini").write_text(
        "[Sequence]\nname=uav_test_seq\nimDir=img1\nframeRate=30\nseqLength=10\n",
        encoding="utf-8",
    )
    # Frames 1..10 -> sampled at step=3 gives frames 1, 4, 7, 10 -> re-indexed to 1, 2, 3, 4
    gt_rows = [f"{f},1,10,20,30,40,1,1,1" for f in range(1, 11)]
    (seq / "gt" / "gt.txt").write_text("\n".join(gt_rows) + "\n", encoding="utf-8")

    dst = tmp_path / "visdrone_10fps"
    seqs = prepare_subsampled_visdrone_gt(src, dst, frame_step=3)
    assert seqs == ["uav_test_seq"]

    parser = configparser.ConfigParser()
    parser.read(dst / "uav_test_seq" / "seqinfo.ini", encoding="utf-8")
    assert parser["Sequence"]["seqLength"] == "4"
    assert float(parser["Sequence"]["frameRate"]) == 10.0

    new_lines = (dst / "uav_test_seq" / "gt" / "gt.txt").read_text(encoding="utf-8").splitlines()
    assert [ln.split(",")[0] for ln in new_lines] == ["1", "2", "3", "4"]
