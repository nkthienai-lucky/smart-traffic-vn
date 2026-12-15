#!/usr/bin/env bash
set -euo pipefail

# Run Multi-Camera Batched GPU MTMC Pipeline + Live Grid Dashboard (http://127.0.0.1:8000/)
PROFILE_CFG="${1:-configs/edge_multicam_gpu_realtime.yaml}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

if [[ -x ".venv/bin/python" ]]; then
  export PATH="$PWD/.venv/bin:$PATH"
elif command -v uv >/dev/null 2>&1; then
  PY_DIR="$(uv run --no-sync python -c 'import os, sys; print(os.path.dirname(sys.executable))')"
  export PATH="$PY_DIR:$PATH"
fi

exec python -c "
import concurrent.futures, os, pathlib, shutil, subprocess, sys, threading, cv2, uvicorn
from traffic_vn.analytics.homography import load_camera_config
from traffic_vn.api.app import create_app
from traffic_vn.runtime.multicam import MultiCamFrameHub, load_multicam_profile, run_multicam_edge_pipeline
from traffic_vn.runtime.nvdec_zero_copy import is_pynvvideocodec_available
from traffic_vn.runtime.sharded_multicam import ShardedLiveCoordinator
from traffic_vn.runtime.storage import SQLiteEventStore

def _transcode_proxy(ffmpeg_bin: str, src: pathlib.Path, dst: pathlib.Path, w: int, h: int, *, grid_mode: bool = False) -> None:
    tmp_dst = dst.parent / f'.{dst.stem}.tmp.mp4'
    g_arg = '15' if grid_mode else '30'
    bf_args = ['-bf', '0'] if grid_mode else []
    gpu_cmd = [
        ffmpeg_bin, '-y', '-hide_banner', '-loglevel', 'error',
        '-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda',
        '-i', str(src),
        '-vf', f'scale_cuda={w}:{h}:format=nv12:interp_algo=bilinear',
        '-c:v', 'h264_nvenc', '-preset', 'p1', '-cq', '30' if grid_mode else '28',
        '-g', g_arg, *bf_args, '-an', '-movflags', '+faststart', str(tmp_dst),
    ]
    res = subprocess.run(gpu_cmd, check=False)
    if res.returncode != 0:
        cpu_cmd = [
            ffmpeg_bin, '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(src),
            '-vf', f'scale={w}:{h},format=yuv420p',
            '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '30' if grid_mode else '28',
            '-g', g_arg, *bf_args, '-an', '-movflags', '+faststart', str(tmp_dst),
        ]
        res = subprocess.run(cpu_cmd, check=False)
    if res.returncode == 0 and tmp_dst.is_file():
        tmp_dst.replace(dst)

def _ensure_browser_proxies(cfg) -> tuple[dict[str, str], dict[str, str]]:
    proxy_dir = pathlib.Path('runs/video_proxy')
    grid_dir = pathlib.Path('runs/video_proxy_32distinct_grid')
    proxy_dir.mkdir(parents=True, exist_ok=True)
    grid_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which('ffmpeg')
    w = int(cfg.target_width or 832)
    h = int(cfg.target_height or 480)
    proxies: dict[str, str] = {}
    grid_jobs: list[tuple[str, pathlib.Path, pathlib.Path]] = []
    for s in cfg.streams:
        src = pathlib.Path(s.source_uri)
        if not src.is_file():
            continue
        if src.parent.name.startswith('video_proxy'):
            proxies[s.camera_id] = str(src)
        else:
            dst = proxy_dir / f'{s.camera_id}.mp4'
            if ffmpeg_bin and (not dst.is_file() or dst.stat().st_mtime < src.stat().st_mtime):
                print(f'[proxy] transcoding {s.camera_id} ({w}x{h} H.264)...', flush=True)
                _transcode_proxy(ffmpeg_bin, src, dst, w, h, grid_mode=False)
            if dst.is_file():
                proxies[s.camera_id] = str(dst)
        main_src = pathlib.Path(proxies.get(s.camera_id, str(src)))
        if ffmpeg_bin and main_src.is_file():
            gdst = grid_dir / f'{s.camera_id}.mp4'
            if not gdst.is_file() or gdst.stat().st_mtime < main_src.stat().st_mtime:
                grid_jobs.append((s.camera_id, main_src, gdst))
    if ffmpeg_bin and grid_jobs:
        print(f'[proxy] building {len(grid_jobs)} lightweight 416x240 (-g 15 -bf 0) grid proxies...', flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_transcode_proxy, ffmpeg_bin, msrc, gdst, 416, 240, grid_mode=True) for _, msrc, gdst in grid_jobs]
            for fut in futs:
                fut.result()
    grid_proxies: dict[str, str] = {}
    for cid in proxies:
        gdst = grid_dir / f'{cid}.mp4'
        if gdst.is_file():
            grid_proxies[cid] = str(gdst)
    return proxies, grid_proxies

def _build_camera_lines(cfg) -> dict[str, list[list]]:
    w = float(cfg.target_width or 832)
    h = float(cfg.target_height or 480)
    out: dict[str, list[list]] = {}
    for s in cfg.streams:
        try:
            ccfg = load_camera_config(s.camera_config_path)
            out[s.camera_id] = [
                [
                    round(float(ln.p1_norm[0]) * w, 1),
                    round(float(ln.p1_norm[1]) * h, 1),
                    round(float(ln.p2_norm[0]) * w, 1),
                    round(float(ln.p2_norm[1]) * h, 1),
                    ln.line_id,
                ]
                for ln in ccfg.counting_lines
            ]
        except Exception:
            out[s.camera_id] = []
    return out

profile_cfg, host, port_str = sys.argv[1:4]
port = int(port_str)
cfg = load_multicam_profile(profile_cfg)
large_fleet = len(cfg.streams) > 4
if large_fleet:
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'threads;1')
    cv2.setNumThreads(1)
proxy_map, grid_proxy_map = _ensure_browser_proxies(cfg)
cam_lines_map = _build_camera_lines(cfg)
if proxy_map:
    cfg = cfg.model_copy(
        update={
            'streams': [
                s.model_copy(update={'source_uri': proxy_map[s.camera_id]})
                if s.camera_id in proxy_map
                else s
                for s in cfg.streams
            ]
        }
    )
store = SQLiteEventStore(cfg.db_path)
multi_hub = MultiCamFrameHub([s.camera_id for s in cfg.streams], grid_wh=(960, 540))
app = create_app(
    store,
    multi_hub=multi_hub,
    video_sources=proxy_map,
    grid_video_sources=grid_proxy_map,
    camera_lines=cam_lines_map,
)

t = threading.Thread(
    target=lambda: uvicorn.run(app, host=host, port=port, log_level='warning'),
    daemon=True,
)
t.start()
print(f'Multi-Cam Dashboard listening at http://{host}:{port}/', flush=True)
try:
    if large_fleet:
        if is_pynvvideocodec_available() and cfg.backend in {'trt_fp16', 'trt_int8'}:
            opt_shards = 4 if len(cfg.streams) > 16 else 2
        else:
            opt_shards = 4
        coord = ShardedLiveCoordinator(
            cfg,
            multi_hub=multi_hub,
            store=store,
            num_shards=opt_shards,
            stagger_detect=True,
            analytics_on_detect_only=True,
        )
        coord.start()
        try:
            coord.wait()
        finally:
            coord.stop()
    else:
        print(
            run_multicam_edge_pipeline(
                cfg,
                store=store,
                multi_hub=multi_hub,
                encode_hud_jpeg=True,
                hud_publish_stride=1,
                async_hud=False,
                async_reid=True,
                skip_hud_when_idle=True,
                prefetch_ingest=True,
                realtime_clock=True,
                loop_sources=True,
                stagger_detect=True,
                analytics_on_detect_only=False,
                pace_fps=30.0,
            ),
            flush=True,
        )
finally:
    store.close()
" "$PROFILE_CFG" "$HOST" "$PORT"
