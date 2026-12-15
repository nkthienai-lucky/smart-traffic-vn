"""Live multi-stream RTSP Soak Test through MediaMTX + ShardedLiveCoordinator."""

from __future__ import annotations

import contextlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from traffic_vn.runtime.multicam import MultiCamFrameHub  # noqa: E402
from traffic_vn.runtime.sharded_multicam import ShardedLiveCoordinator  # noqa: E402
from traffic_vn.runtime.storage import SQLiteEventStore  # noqa: E402
from traffic_vn.schemas import MultiCamProfileConfig  # noqa: E402


def _query_gpu_vram_mb() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5.0,
    )
    return float(out.strip().splitlines()[0].strip())


def _wait_rtsp_ready(urls: list[str], *, timeout_sec: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_sec
    pending = set(urls)
    while pending and time.monotonic() < deadline:
        for url in list(pending):
            cap = cv2.VideoCapture(url)
            try:
                ok, frame = cap.read()
                if ok and frame is not None:
                    pending.discard(url)
            finally:
                cap.release()
        if pending:
            time.sleep(0.5)
    if pending:
        raise RuntimeError(
            f"RTSP streams did not become readable within {timeout_sec}s: {sorted(pending)}"
        )


def run_soak(
    *,
    num_cams: int = 8,
    num_shards: int = 2,
    duration_sec: float = 60.0,
    warmup_sec: float = 12.0,
    rtsp_base: str = "rtsp://127.0.0.1:8554",
    out_path: Path = Path("eval/results/rtsp_mediamtx_soak_rtx5060.json"),
) -> dict[str, Any]:
    """Publish N live TCP RTSP streams into MediaMTX and soak-test NVDEC + TRT + MTMC."""
    base_raw = yaml.safe_load(
        Path("configs/edge_multicam_32cam_scale.yaml").read_text(encoding="utf-8")
    )
    proxy_dir = Path("runs/video_proxy_32distinct")
    db_path = Path("runs/rtsp_soak_events.db")
    if db_path.exists():
        db_path.unlink()
    for suf in ("-wal", "-shm"):
        p_extra = Path(f"{db_path}{suf}")
        if p_extra.exists():
            p_extra.unlink()

    streams_cfg: list[dict[str, Any]] = []
    rtsp_urls: list[str] = []
    publishers: list[subprocess.Popen[bytes]] = []
    base_streams = base_raw["streams"]

    try:
        for idx in range(num_cams):
            src_info = base_streams[idx]
            cid = str(src_info["camera_id"])
            src_mp4 = proxy_dir / f"{cid}.mp4"
            if not src_mp4.is_file():
                raise FileNotFoundError(f"Missing proxy clip: {src_mp4}")
            rtsp_url = f"{rtsp_base.rstrip('/')}/{cid}"
            rtsp_urls.append(rtsp_url)
            streams_cfg.append(
                {
                    "camera_id": cid,
                    "source_uri": rtsp_url,
                    "camera_config_path": src_info["camera_config_path"],
                }
            )
            pub = subprocess.Popen(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-re",
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(src_mp4),
                    "-c",
                    "copy",
                    "-f",
                    "rtsp",
                    "-rtsp_transport",
                    "tcp",
                    rtsp_url,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            publishers.append(pub)

        _wait_rtsp_ready(rtsp_urls, timeout_sec=25.0)
        vram_before_mb = _query_gpu_vram_mb()

        base_raw["profile_name"] = "rtsp_mediamtx_soak"
        base_raw["streams"] = streams_cfg
        base_raw["transitions"] = []
        base_raw["db_path"] = str(db_path)
        profile = MultiCamProfileConfig.model_validate(base_raw)

        samples: list[dict[str, Any]] = []
        store = SQLiteEventStore(db_path)
        coord: ShardedLiveCoordinator | None = None
        counts: dict[str, int] = {}
        try:
            hub = MultiCamFrameHub([s.camera_id for s in profile.streams])
            coord = ShardedLiveCoordinator(
                profile,
                multi_hub=hub,
                store=store,
                num_shards=num_shards,
                stagger_detect=True,
                analytics_on_detect_only=True,
                zero_copy_nvdec=False,
            )
            coord.start()
            t_start = time.monotonic()
            while True:
                elapsed = time.monotonic() - t_start
                if elapsed >= duration_sec:
                    break
                time.sleep(2.0)
                _, ov = hub.snapshot_overlay()
                tel = (ov or {}).get("telemetry") or {}
                vram_mb = _query_gpu_vram_mb()
                samples.append(
                    {
                        "t_sec": round(time.monotonic() - t_start, 2),
                        "agg_fps": float(tel.get("effective_fps", 0.0) or 0.0),
                        "p95_ms": float(tel.get("latency_p95_ms", 0.0) or 0.0),
                        "active_tracks": int(tel.get("active_tracks", 0) or 0),
                        "vram_mb": vram_mb,
                        "rss_mb": float(tel.get("peak_rss_mb", 0.0) or 0.0),
                    }
                )
        finally:
            if coord is not None:
                with contextlib.suppress(Exception):
                    coord.stop()
            with contextlib.suppress(Exception):
                counts = store.row_counts()
            with contextlib.suppress(Exception):
                store.close()

        steady = [s for s in samples if s["t_sec"] >= warmup_sec and s["agg_fps"] > 0.0]
        if not steady:
            steady = [s for s in samples if s["agg_fps"] > 0.0]
        if not steady:
            raise RuntimeError(f"No valid telemetry samples recorded during soak: {samples}")

        pub_dead = sum(1 for p in publishers if p.poll() is not None)
        mid_idx = len(steady) // 2
        vram_early = statistics.median(s["vram_mb"] for s in steady[: max(1, mid_idx)])
        vram_late = statistics.median(s["vram_mb"] for s in steady[mid_idx:])
        result: dict[str, Any] = {
            "num_cams": num_cams,
            "num_shards": num_shards,
            "duration_sec": duration_sec,
            "warmup_sec": warmup_sec,
            "sample_count": len(samples),
            "steady_sample_count": len(steady),
            "steady_agg_fps_mean": round(statistics.mean(s["agg_fps"] for s in steady), 2),
            "steady_per_cam_fps_mean": round(
                statistics.mean(s["agg_fps"] for s in steady) / float(num_cams), 2
            ),
            "steady_p95_ms_median": round(statistics.median(s["p95_ms"] for s in steady), 3),
            "steady_active_tracks_mean": round(
                statistics.mean(s["active_tracks"] for s in steady), 1
            ),
            "vram_before_mb": round(vram_before_mb, 2),
            "vram_early_median_mb": round(vram_early, 2),
            "vram_late_median_mb": round(vram_late, 2),
            "vram_drift_mb": round(vram_late - vram_early, 2),
            "peak_vram_mb": round(max(s["vram_mb"] for s in steady), 2),
            "peak_rss_mb": round(max(s["rss_mb"] for s in steady), 2),
            "publisher_exits_unexpected": pub_dead,
            "sqlite_row_counts": counts,
            "samples": samples,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        for pub in publishers:
            with contextlib.suppress(Exception):
                pub.terminate()
        for pub in publishers:
            try:
                pub.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(Exception):
                    pub.kill()
                with contextlib.suppress(Exception):
                    pub.wait(timeout=1.0)
            except Exception:
                pass


def main() -> int:
    res = run_soak()
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
