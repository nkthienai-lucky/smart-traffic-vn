"""M4 Benchmark & Replay Suite: Synthetic GT Speed/FSM Eval + 4-Clip VN Live Replay."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np  # noqa: E402

from eval.proxy_metrics import (  # noqa: E402
    _iter_clip_frames,
    _peak_rss_mb,
    _probe_clip_stream,
    _sample_vram_mb,
)
from traffic_vn.analytics.homography import HomographyProjector, load_camera_config  # noqa: E402
from traffic_vn.analytics.pipeline import TrafficAnalyticsEngine  # noqa: E402
from traffic_vn.analytics.speed import SlidingWindowSpeedEstimator  # noqa: E402
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector  # noqa: E402
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector  # noqa: E402
from traffic_vn.lpr.ocr_onnx_adapter import OnnxPlateOcr  # noqa: E402
from traffic_vn.lpr.pipeline import LprCascade  # noqa: E402
from traffic_vn.schemas import (  # noqa: E402
    CameraCalibrationConfig,
    ClipManifestItem,
    CountingLineConfig,
    HomographyCorrespondence,
    LaneZoneConfig,
    NoStopZoneConfig,
    SpeedConfig,
    TrackPlateState,
    TrackState,
    ViolationRulesConfig,
)
from traffic_vn.tracking.factory import create_tracker  # noqa: E402


def _git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
        return proc.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _make_pinhole_benchmark_camera() -> tuple[CameraCalibrationConfig, np.ndarray]:
    width, height = 1920, 1080
    fx, fy = 1200.0, 1200.0
    cx, cy = width * 0.5, height * 0.45
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    pitch_rad = np.deg2rad(16.0)
    r_mat = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -np.sin(pitch_rad), -np.cos(pitch_rad)],
            [0.0, np.cos(pitch_rad), -np.sin(pitch_rad)],
        ],
        dtype=np.float64,
    )
    t_vec = -r_mat @ np.array([5.25, -4.0, 7.5], dtype=np.float64)
    h_w2i = k_mat @ np.column_stack([r_mat[:, 0], r_mat[:, 1], t_vec])

    corrs = []
    for wx, wy in ((0.0, 8.0), (10.5, 8.0), (0.0, 40.0), (10.5, 40.0)):
        p = h_w2i @ np.array([wx, wy, 1.0], dtype=np.float64)
        u, v = float(p[0] / p[2]), float(p[1] / p[2])
        corrs.append(
            HomographyCorrespondence(
                image_norm=(u / float(width), v / float(height)),
                world_m=(wx, wy),
            )
        )
    cfg = CameraCalibrationConfig(
        camera_id="synthetic_pinhole",
        calibration_mode="synthetic_gt",
        reference_width=width,
        reference_height=height,
        correspondences=corrs,
    )
    return cfg, h_w2i


def _project_track(
    h_w2i: np.ndarray,
    *,
    track_id: int,
    wx: float,
    wy: float,
    frame_idx: int,
    ts_ms: int,
    jitter_u: float,
    jitter_v: float,
    class_id: int = 1,
) -> TrackState:
    p = h_w2i @ np.array([wx, wy, 1.0], dtype=np.float64)
    u = float(p[0] / p[2]) + jitter_u
    v = float(p[1] / p[2]) + jitter_v
    return TrackState(
        track_id=track_id,
        frame_idx=frame_idx,
        ts_ms=ts_ms,
        xyxy=(u - 25.0, max(0.0, v - 50.0), u + 25.0, v),
        conf=0.92,
        class_id=class_id,  # type: ignore[arg-type]
        age_frames=frame_idx + 1,
        time_since_update=0,
    )


def _run_synthetic_speed_eval() -> dict[str, Any]:
    cfg, h_w2i = _make_pinhole_benchmark_camera()
    proj = HomographyProjector(cfg, frame_width=1920, frame_height=1080)

    speeds_kmh = (20.0, 40.0, 60.0, 80.0, 100.0)
    fps_values = (10, 15, 30)
    grid_results: list[dict[str, Any]] = []
    all_abs_errors: list[float] = []

    for fps in fps_values:
        for true_kmh in speeds_kmh:
            estimator = SlidingWindowSpeedEstimator(proj, cfg.speed)
            rng = np.random.default_rng(seed=2026 + fps * 100 + int(true_kmh))
            speed_mps = true_kmh / 3.6
            dt_s = 1.0 / float(fps)
            errs: list[float] = []
            max_frames = max(12, int(round(1.8 * fps)))
            for f in range(max_frames):
                t_s = f * dt_s
                wy = 6.0 + speed_mps * t_s
                if wy > 36.0:
                    break
                ju, jv = np.clip(rng.normal(0.0, 1.5, size=2), -2.5, 2.5)
                tr = _project_track(
                    h_w2i,
                    track_id=1,
                    wx=5.25,
                    wy=wy,
                    frame_idx=f,
                    ts_ms=round(t_s * 1000.0),
                    jitter_u=float(ju),
                    jitter_v=float(jv),
                )
                sample = estimator.update(tr)
                if sample.speed_kmh is not None:
                    err = abs(sample.speed_kmh - true_kmh)
                    errs.append(err)
                    all_abs_errors.append(err)
            grid_results.append(
                {
                    "fps": fps,
                    "true_kmh": true_kmh,
                    "samples": len(errs),
                    "mae_kmh": round(float(np.mean(errs)), 3) if errs else 0.0,
                    "rmse_kmh": round(float(np.sqrt(np.mean(np.square(errs)))), 3) if errs else 0.0,
                }
            )

    # Far-field uncertainty guard ablation (y=220..260m with +-2px jitter at 15 FPS).
    rng_ff = np.random.default_rng(seed=99)
    raw_unguarded_speeds: list[float] = []
    guard_on_estimator = SlidingWindowSpeedEstimator(proj, cfg.speed)
    guard_on_rejected = 0
    guard_on_over_160 = 0
    prev_world: tuple[int, float, float] | None = None

    for f in range(30):
        t_ms = round(f * (1000.0 / 15.0))
        wy = 225.0 + (40.0 / 3.6) * (t_ms / 1000.0)
        ju, jv = rng_ff.normal(0.0, 2.0, size=2)
        tr = _project_track(
            h_w2i,
            track_id=50,
            wx=5.25,
            wy=wy,
            frame_idx=f,
            ts_ms=t_ms,
            jitter_u=float(ju),
            jitter_v=float(jv),
        )
        u, v = proj.footpoint_from_xyxy(tr.xyxy)
        w_pt = proj.pixel_to_world(u, v)
        if w_pt is not None:
            if prev_world is not None and t_ms > prev_world[0]:
                dist = float(np.hypot(w_pt[0] - prev_world[1], w_pt[1] - prev_world[2]))
                raw_v = (dist / ((t_ms - prev_world[0]) / 1000.0)) * 3.6
                raw_unguarded_speeds.append(raw_v)
            prev_world = (t_ms, w_pt[0], w_pt[1])

        sample = guard_on_estimator.update(tr)
        if sample.speed_kmh is None:
            guard_on_rejected += 1
        elif sample.speed_kmh > 160.0:
            guard_on_over_160 += 1

    return {
        "overall_near_field_mae_kmh": round(float(np.mean(all_abs_errors)), 3),
        "overall_near_field_rmse_kmh": round(float(np.sqrt(np.mean(np.square(all_abs_errors)))), 3),
        "worst_cell_mae_kmh": round(max(r["mae_kmh"] for r in grid_results), 3),
        "grid": grid_results,
        "far_field_guard_ablation": {
            "frames_tested": 30,
            "unguarded_naive_max_kmh": round(max(raw_unguarded_speeds, default=0.0), 2),
            "unguarded_phantom_over_160_count": sum(1 for v in raw_unguarded_speeds if v > 160.0),
            "guarded_rejected_count": guard_on_rejected,
            "guarded_emitted_over_160_count": guard_on_over_160,
        },
    }


def _run_synthetic_fsm_eval() -> dict[str, Any]:
    cfg = CameraCalibrationConfig(
        camera_id="synth_fsm",
        calibration_mode="synthetic_gt",
        reference_width=1000,
        reference_height=1000,
        correspondences=[
            HomographyCorrespondence(image_norm=(0.0, 1.0), world_m=(0.0, 0.0)),
            HomographyCorrespondence(image_norm=(1.0, 1.0), world_m=(10.0, 0.0)),
            HomographyCorrespondence(image_norm=(0.0, 0.0), world_m=(0.0, 10.0)),
            HomographyCorrespondence(image_norm=(1.0, 0.0), world_m=(10.0, 10.0)),
        ],
        default_speed_limit_kmh=50.0,
        speed=SpeedConfig(
            window_sec=1.0,
            min_window_sec=0.25,
            min_samples=4,
            min_pair_dt_sec=0.10,
            max_meters_per_pixel=0.5,
            max_plausible_kmh=140.0,
        ),
        violations=ViolationRulesConfig(
            wrong_way_min_angle_deg=135.0,
            wrong_way_min_frames=5,
            wrong_way_min_dist_m=2.0,
            wrong_lane_min_sec=0.8,
            wrong_lane_min_frames=5,
            illegal_stop_max_kmh=2.0,
            illegal_stop_max_drift_m=0.8,
            illegal_stop_min_frames=5,
            overspeed_tolerance_kmh=5.0,
            overspeed_min_frames=5,
            suspect_grace_misses=1,
            resolve_grace_frames=3,
        ),
        counting_lines=[
            CountingLineConfig(
                line_id="l1",
                p1_norm=(0.1, 0.5),
                p2_norm=(0.9, 0.5),
                in_label="toward_cam",
                out_label="away_from_cam",
                cooldown_sec=2.0,
            )
        ],
        lane_zones=[
            LaneZoneConfig(
                zone_id="car_left",
                polygon_norm=[(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)],
                allowed_classes=(1, 2, 3),
                allowed_direction_world=(0.0, 1.0),
                speed_limit_kmh=25.0,
            )
        ],
        no_stop_zones=[
            NoStopZoneConfig(
                zone_id="ns_right",
                polygon_norm=[(0.6, 0.1), (0.95, 0.1), (0.95, 0.9), (0.6, 0.9)],
                applicable_classes=(1, 2, 3),
                dwell_threshold_sec=1.5,
            )
        ],
    )
    engine = TrafficAnalyticsEngine(cfg, frame_width=1000, frame_height=1000)

    def mk(tid: int, cx: float, by: float, cls_id: int, f_idx: int, ts_ms: int) -> TrackState:
        return TrackState(
            track_id=tid,
            frame_idx=f_idx,
            ts_ms=ts_ms,
            xyxy=(cx - 20.0, max(0.0, by - 40.0), cx + 20.0, by),
            conf=0.9,
            class_id=cls_id,  # type: ignore[arg-type]
            age_frames=f_idx + 1,
            time_since_update=0,
        )

    emitted: list[tuple[int, str]] = []
    # Run 20 frames at 100ms (ts = 0..1900ms):
    # - Track 1 (pos WRONG_WAY): car moving +y_px (down = -Y world) across 8 frames -> WRONG_WAY
    # - Track 2 (neg jitter): car moving +Y with 2 jitter frames -> 0 violations
    # - Track 3 (pos WRONG_LANE + OVERSPEED): motorbike 95 px/100ms (34.2 km/h) -> both rules
    # - Track 4 (pos ILLEGAL_STOP): truck parked at (750, 500) for 1.8s -> ILLEGAL_STOP
    # - Track 5 (neg brief stop): car parked only frames 0..4 (0.4s) then leaves -> 0 violations
    for f in range(20):
        ts = f * 100
        tracks: list[TrackState] = []
        if f < 10:
            tracks.append(mk(1, 250.0, 150.0 + f * 50.0, 1, f, ts))  # WRONG_WAY (downward)
            tracks.append(mk(3, 250.0, 950.0 - f * 95.0, 0, f, ts))  # WRONG_LANE + OVERSPEED
        tracks.append(mk(4, 750.0, 500.0, 3, f, ts))  # ILLEGAL_STOP
        # Track 2 legal + brief 2-frame jitter at f=3,4
        y2 = 900.0 - f * 30.0
        if f in (3, 4):
            y2 += 40.0
        tracks.append(mk(2, 350.0, y2, 1, f, ts))
        # Track 5 brief stop then exits
        x5 = 750.0 if f < 5 else 200.0
        tracks.append(mk(5, x5, 650.0, 1, f, ts))

        plates = {1: TrackPlateState(track_id=1, status="CONFIRMED", plate_text="30H12345")}
        res = engine.process_frame(tracks, plate_states=plates, frame_idx=f, ts_ms=ts)
        for ev in res.new_violations:
            emitted.append((ev.track_id, ev.violation_type))

    expected = {(1, "WRONG_WAY"), (3, "WRONG_LANE"), (3, "OVERSPEED"), (4, "ILLEGAL_STOP")}
    observed = set(emitted)
    tp = len(expected & observed)
    fp = len(observed - expected) + max(0, len(emitted) - len(observed))
    fn = len(expected - observed)
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "expected_events": sorted(f"t{tid}:{vt}" for tid, vt in expected),
        "observed_events": sorted(f"t{tid}:{vt}" for tid, vt in emitted),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "false_alarm_rate": round(1.0 - prec, 4),
        "flow_totals": engine.line_counter.totals_snapshot(),
    }


def _clip_id_to_yaml(clip_id: str, config_dir: Path) -> Path:
    prefix = "_".join(clip_id.split("_")[:2])
    yaml_path = config_dir / f"{prefix}.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Camera config not found for clip {clip_id}: {yaml_path}")
    return yaml_path


def _run_vn_replay(
    *,
    clips_manifest: Path,
    camera_config_dir: Path,
    veh_onnx: Path,
    lpd_onnx: Path,
    ocr_onnx: Path,
    max_frames: int,
) -> dict[str, Any]:
    clips_dir = clips_manifest.parent
    raw_clips = json.loads(clips_manifest.read_text(encoding="utf-8"))
    eval_clips = [
        ClipManifestItem.model_validate(item)
        for item in raw_clips
        if item.get("split") in {"val", "test"}
    ]

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    det = OnnxNanoDetector(
        veh_onnx,
        providers=providers,
        conf_floor=0.20,
        iou_thres=0.45,
        class_mode="canonical",
        traffic_postprocess=True,
    )
    lpd = OnnxLpdPoseDetector(lpd_onnx, providers=providers)
    ocr = OnnxPlateOcr(ocr_onnx, providers=providers)
    det.warmup(2)
    lpd.warmup(2)
    ocr.warmup(2)

    clips_report: dict[str, Any] = {}
    for clip in eval_clips:
        clip_path = clips_dir / f"{clip.clip_id}.mp4"
        cam_cfg = load_camera_config(_clip_id_to_yaml(clip.clip_id, camera_config_dir))
        fps, frame_wh = _probe_clip_stream(clip_path)
        tracker = create_tracker(None, effective_fps=fps)
        cascade = LprCascade(lpd, ocr, cam_id=cam_cfg.camera_id)
        engine = TrafficAnalyticsEngine(cam_cfg, frame_width=frame_wh[0], frame_height=frame_wh[1])

        all_speeds_kmh: list[float] = []
        rejected_counts: dict[str, int] = {}
        over_160_count = 0
        violations_by_type: dict[str, int] = {}
        confirmed_plates_on_violations = 0
        late_plate_updates = 0
        analytics_ms: list[float] = []
        e2e_ms: list[float] = []
        n_frames = 0
        latest_flow_totals: dict[str, dict[str, dict[str, int]]] = {}

        for _, f_idx, frame in _iter_clip_frames(clip_path, max_frames=max_frames, step=1):
            ts_ms = round(f_idx * 1000.0 / max(1.0, fps))
            t0_e2e = time.perf_counter()
            dets = det.predict(frame)
            tracks = tracker.update(dets, frame_idx=f_idx, ts_ms=ts_ms, frame_wh=frame_wh)
            plate_states = cascade.process_frame(frame, tracks, frame_idx=f_idx)
            t0_ana = time.perf_counter()
            ana_res = engine.process_frame(tracks, plate_states, frame_idx=f_idx, ts_ms=ts_ms)
            ana_dur = (time.perf_counter() - t0_ana) * 1000.0
            e2e_dur = (time.perf_counter() - t0_e2e) * 1000.0

            analytics_ms.append(ana_dur)
            e2e_ms.append(e2e_dur)
            latest_flow_totals = ana_res.flow_totals
            n_frames += 1

            for sample in ana_res.speeds.values():
                if sample.speed_kmh is not None:
                    all_speeds_kmh.append(sample.speed_kmh)
                    if sample.speed_kmh > 160.0:
                        over_160_count += 1
                elif sample.rejected_reason is not None:
                    rejected_counts[sample.rejected_reason] = (
                        rejected_counts.get(sample.rejected_reason, 0) + 1
                    )

            for ev in ana_res.new_violations:
                violations_by_type[ev.violation_type] = (
                    violations_by_type.get(ev.violation_type, 0) + 1
                )
                if ev.plate_text is not None:
                    confirmed_plates_on_violations += 1
            late_plate_updates += len(ana_res.plate_updates)

        warm_e2e = e2e_ms[15:] if len(e2e_ms) > 15 else e2e_ms
        mean_e2e = float(np.mean(warm_e2e)) if warm_e2e else 0.0
        clips_report[clip.clip_id] = {
            "camera_id": cam_cfg.camera_id,
            "calibration_mode": cam_cfg.calibration_mode,
            "split": clip.split,
            "frames": n_frames,
            "cond_norm": round(engine.projector.cond_norm, 2),
            "reproj_rmse_m": round(engine.projector.reproj_rmse_m, 4),
            "valid_speed_samples": len(all_speeds_kmh),
            "speed_p50_kmh": round(float(np.percentile(all_speeds_kmh, 50)), 2)
            if all_speeds_kmh
            else 0.0,
            "speed_p95_kmh": round(float(np.percentile(all_speeds_kmh, 95)), 2)
            if all_speeds_kmh
            else 0.0,
            "speed_max_kmh": round(max(all_speeds_kmh), 2) if all_speeds_kmh else 0.0,
            "implausible_speed_over_160_count": over_160_count,
            "rejected_counts": rejected_counts,
            "flow_totals": latest_flow_totals,
            "violations_by_type": violations_by_type,
            "confirmed_plates_on_violations": confirmed_plates_on_violations,
            "late_plate_updates": late_plate_updates,
            "analytics_avg_ms_per_frame": round(float(np.mean(analytics_ms)), 3)
            if analytics_ms
            else 0.0,
            "analytics_p95_ms": round(float(np.percentile(analytics_ms, 95)), 3)
            if analytics_ms
            else 0.0,
            "e2e_fps": round(1000.0 / mean_e2e, 2) if mean_e2e > 0.0 else 0.0,
            "peak_vram_mb": round(_sample_vram_mb(), 2),
            "peak_rss_mb": round(_peak_rss_mb(), 2),
        }

    return {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "calibration_note": (
            "approximate_urban_lane_3_5m — approximate visual calibration, not laser GT"
        ),
        "clips": clips_report,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run M4 Synthetic Speed/FSM & VN Replay suite.")
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument(
        "--clips-manifest", type=Path, default=Path("data/prepared/vn_clips/manifest.json")
    )
    parser.add_argument("--camera-config-dir", type=Path, default=Path("configs/cameras"))
    parser.add_argument("--veh-onnx", type=Path, default=Path("models/yolo11n_vn_e1.onnx"))
    parser.add_argument("--lpd-onnx", type=Path, default=Path("models/lpd_pose_4corner.onnx"))
    parser.add_argument("--ocr-onnx", type=Path, default=Path("models/lpr_ocr_nano.onnx"))
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument(
        "--out-synth-json",
        type=Path,
        default=Path("eval/results/M4_speed_and_fsm_synthetic_eval.json"),
    )
    parser.add_argument(
        "--out-replay-json",
        type=Path,
        default=Path("eval/results/M4_vn_analytics_replay.json"),
    )
    args = parser.parse_args(argv)

    synth_rep = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "speed_benchmark": _run_synthetic_speed_eval(),
        "fsm_and_counting_benchmark": _run_synthetic_fsm_eval(),
    }
    args.out_synth_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_synth_json.write_text(json.dumps(synth_rep, indent=2), encoding="utf-8")

    summary: dict[str, str] = {"synthetic_eval": str(args.out_synth_json)}
    if not args.synthetic_only:
        replay_rep = _run_vn_replay(
            clips_manifest=args.clips_manifest,
            camera_config_dir=args.camera_config_dir,
            veh_onnx=args.veh_onnx,
            lpd_onnx=args.lpd_onnx,
            ocr_onnx=args.ocr_onnx,
            max_frames=args.max_frames,
        )
        args.out_replay_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_replay_json.write_text(json.dumps(replay_rep, indent=2), encoding="utf-8")
        summary["vn_replay"] = str(args.out_replay_json)

    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
