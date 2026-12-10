"""M6 Full 4-Clip E2E Verification: Dual Hardware Profiles + WAL + Rerun + FastAPI REST/WS."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from fastapi.testclient import TestClient  # noqa: E402

from traffic_vn.api.app import create_app  # noqa: E402
from traffic_vn.runtime.pipeline import LiveFrameHub, run_edge_pipeline_on_source  # noqa: E402
from traffic_vn.runtime.storage import SQLiteEventStore  # noqa: E402
from traffic_vn.schemas import (  # noqa: E402
    AnalyticsFrameResult,
    ClipManifestItem,
    EdgeProfileConfig,
    MotionGateConfig,
    TelemetrySnapshot,
)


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


def _camera_yaml_for_clip(clip_id: str, cam_dir: Path) -> Path:
    prefix = "_".join(clip_id.split("_")[:2])
    path = cam_dir / f"{prefix}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Camera config not found for {clip_id}: {path}")
    return path


def _verify_single_run(
    profile: EdgeProfileConfig,
    clip_path: Path,
    *,
    max_frames: int,
    expect_rrd: bool,
) -> dict[str, Any]:
    store = SQLiteEventStore(profile.db_path)
    hub = LiveFrameHub()
    max_observed_speed = 0.0
    over_160 = 0

    def _track_speeds(res: AnalyticsFrameResult, _snap: TelemetrySnapshot) -> None:
        nonlocal max_observed_speed, over_160
        for sample in res.speeds.values():
            if sample.speed_kmh is not None:
                if sample.speed_kmh > max_observed_speed:
                    max_observed_speed = sample.speed_kmh
                if sample.speed_kmh > 160.0:
                    over_160 += 1

    try:
        summary = run_edge_pipeline_on_source(
            profile,
            clip_path,
            max_frames=max_frames,
            store=store,
            hub=hub,
            encode_hud_jpeg=True,
            on_frame=_track_speeds,
        )
        app = create_app(
            store,
            hub=hub,
            camera_id=str(summary["camera_id"]),
            ws_poll_interval_sec=0.05,
        )
        client = TestClient(app)

        assert client.get("/").status_code == 200
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["db_mode"].lower() == "wal"

        tel = client.get("/api/v1/telemetry").json()
        flow = client.get("/api/v1/flow").json()
        plates = client.get("/api/v1/plates").json()
        vios = client.get("/api/v1/violations").json()
        assert len(tel["items"]) >= 1

        with client.websocket_connect("/ws/live") as ws:
            ws_msg = ws.receive_json()
            assert ws_msg["telemetry"] is not None
            assert isinstance(ws_msg["frame_jpeg_b64"], str)
            assert len(ws_msg["frame_jpeg_b64"]) > 100

        rrd_size_mb = 0.0
        if expect_rrd and profile.rerun_rrd_path is not None:
            rrd_file = Path(profile.rerun_rrd_path)
            assert rrd_file.is_file() and rrd_file.stat().st_size > 0
            rrd_size_mb = round(rrd_file.stat().st_size / (1024.0 * 1024.0), 3)

        assert over_160 == 0, f"Detected {over_160} implausible speeds > 160 km/h"
        return {
            **summary,
            "max_observed_speed_kmh": round(max_observed_speed, 2),
            "implausible_speed_over_160_count": over_160,
            "db_journal_mode": health["db_mode"],
            "db_row_counts": health["rows"],
            "api_plates_count": len(plates["items"]),
            "api_violations_count": len(vios["items"]),
            "api_flow_totals": flow["totals"],
            "ws_jpeg_verified": True,
            "rrd_size_mb": rrd_size_mb,
            "passed": True,
        }
    finally:
        store.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run M6 Full 4-Clip E2E Verification.")
    parser.add_argument(
        "--clips-manifest", type=Path, default=Path("data/prepared/vn_clips/manifest.json")
    )
    parser.add_argument("--camera-config-dir", type=Path, default=Path("configs/cameras"))
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--keep-artifacts", action="store_true")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("eval/results/M6_e2e_verification.json"),
    )
    args = parser.parse_args(argv)

    work_dir = Path("runs/m6_e2e")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    clips_dir = args.clips_manifest.parent
    raw_clips = json.loads(args.clips_manifest.read_text(encoding="utf-8"))
    eval_clips = [
        ClipManifestItem.model_validate(item)
        for item in raw_clips
        if item.get("split") in {"val", "test"}
    ]

    results: dict[str, dict[str, Any]] = {}
    all_passed = True

    try:
        for clip in eval_clips:
            clip_path = clips_dir / f"{clip.clip_id}.mp4"
            cam_yaml = _camera_yaml_for_clip(clip.clip_id, args.camera_config_dir)

            gpu_prof = EdgeProfileConfig(
                profile_name="m6_profile_a_gpu_fp16",
                backend="trt_fp16",
                ingest_kind="nvdec",
                detect_stride=1,
                motion_gate=MotionGateConfig(enabled=False),
                camera_config_path=str(cam_yaml),
                vehicle_model_path="models/trt/yolo11n_vn_e1.fp16.engine",
                lpd_model_path="models/trt/lpd_pose_4corner.fp16.engine",
                ocr_model_path="models/trt/lpr_ocr_nano.fp16.engine",
                db_path=str(work_dir / f"{clip.clip_id}_gpu.db"),
                telemetry_interval_frames=30,
                rerun_rrd_path=str(work_dir / f"{clip.clip_id}_gpu.rrd"),
                rerun_image_stride=5,
            )
            cpu_prof = EdgeProfileConfig(
                profile_name="m6_profile_b_cpu_openvino",
                backend="openvino_cpu",
                ingest_kind="opencv",
                target_width=1280,
                target_height=720,
                detect_stride=3,
                motion_gate=MotionGateConfig(enabled=True, hold_frames=8, max_skip_frames=15),
                camera_config_path=str(cam_yaml),
                vehicle_model_path="models/openvino/yolo11n_vn_e1.xml",
                lpd_model_path="models/openvino/lpd_pose_4corner.xml",
                ocr_model_path="models/openvino/lpr_ocr_nano.xml",
                db_path=str(work_dir / f"{clip.clip_id}_cpu.db"),
                telemetry_interval_frames=30,
                rerun_rrd_path=None,
            )

            gpu_res = _verify_single_run(
                gpu_prof, clip_path, max_frames=args.max_frames, expect_rrd=True
            )
            cpu_res = _verify_single_run(
                cpu_prof, clip_path, max_frames=args.max_frames, expect_rrd=False
            )
            results[clip.clip_id] = {
                "split": clip.split,
                "profile_a_gpu": gpu_res,
                "profile_b_cpu": cpu_res,
            }
            if not (gpu_res["passed"] and cpu_res["passed"]):
                all_passed = False
    finally:
        if not args.keep_artifacts and work_dir.exists():
            shutil.rmtree(work_dir)

    report = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "max_frames_per_clip": args.max_frames,
        "all_passed": all_passed,
        "clips": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"out_json": str(args.out_json), "all_passed": all_passed}))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
