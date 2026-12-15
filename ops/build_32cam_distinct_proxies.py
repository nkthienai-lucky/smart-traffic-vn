"""Build 32 visually distinct 30s 832x480@30fps H.264 clips from dense 4K 101121 & 105650 videos."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True, slots=True)
class SceneSpec:
    """Source slice specification for one camera stream."""

    src_path: str
    start_sec: float
    duration_sec: float
    camera_cfg_path: str
    label: str
    crop_filter: str | None = None


_SRC_101121_A = "data/prepared/vn_clips/vid2107_101121_train_01.mp4"
_SRC_101121_B = "data/prepared/vn_clips/vid2107_101121_train_02.mp4"
_SRC_105650 = "data/prepared/vn_clips/vid2107_105650_val_01.mp4"
_CFG_105650 = "configs/cameras/vid2107_105650.yaml"

# Subtle 4K sub-crops (from 3840x2160) keep full road sharpness at 832x480 while varying angles.
_CROP_WIDE: str | None = None
_CROP_CENTER = "crop=2560:1476:640:480"
_CROP_LEFT = "crop=2496:1440:0:520"
_CROP_RIGHT = "crop=2496:1440:1344:520"


def _build_scene_specs() -> tuple[SceneSpec, ...]:
    sources = (_SRC_101121_A, _SRC_105650, _SRC_101121_B)
    offsets = (0.0, 6.0, 12.0, 18.0, 24.0, 30.0, 36.0, 42.0, 48.0, 54.0, 60.0)
    crops = (_CROP_WIDE, _CROP_CENTER, _CROP_LEFT, _CROP_RIGHT)
    specs: list[SceneSpec] = []
    for i in range(32):
        src = sources[i % len(sources)]
        off = offsets[(i // len(sources)) % len(offsets)]
        crop = crops[(i // len(sources) + i) % len(crops)]
        specs.append(
            SceneSpec(
                src_path=src,
                start_sec=off,
                duration_sec=30.0,
                camera_cfg_path=_CFG_105650,
                label=f"{Path(src).stem}_{int(off)}s_v{i % len(crops)}",
                crop_filter=crop,
            )
        )
    return tuple(specs)


DISTINCT_32_SCENES: tuple[SceneSpec, ...] = _build_scene_specs()


def _transcode_one(args: tuple[int, SceneSpec, Path, str, bool]) -> tuple[str, int, float, str]:
    idx, spec, out_dir, ffmpeg_bin, force = args
    cam_id = f"cam_{idx + 1:02d}"
    dst = out_dir / f"{cam_id}.mp4"
    tmp_dst = out_dir / f".{cam_id}.tmp.mp4"
    src = Path(spec.src_path)
    if not src.is_file():
        raise FileNotFoundError(f"Missing source video for {cam_id}: {src}")

    if force or not dst.is_file() or dst.stat().st_size < 10_000:
        if spec.crop_filter is None:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{spec.start_sec:.2f}",
                "-hwaccel",
                "cuda",
                "-hwaccel_output_format",
                "cuda",
                "-i",
                str(src),
                "-t",
                f"{spec.duration_sec:.2f}",
                "-r",
                "30",
                "-vf",
                "scale_cuda=832:480:format=nv12:interp_algo=bilinear",
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p1",
                "-cq",
                "28",
                "-g",
                "30",
                "-an",
                "-movflags",
                "+faststart",
                str(tmp_dst),
            ]
        else:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{spec.start_sec:.2f}",
                "-hwaccel",
                "cuda",
                "-i",
                str(src),
                "-t",
                f"{spec.duration_sec:.2f}",
                "-r",
                "30",
                "-vf",
                f"{spec.crop_filter},scale=832:480,format=nv12",
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p1",
                "-cq",
                "28",
                "-g",
                "30",
                "-an",
                "-movflags",
                "+faststart",
                str(tmp_dst),
            ]
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            vf_cpu = (
                f"{spec.crop_filter},scale=832:480,format=yuv420p"
                if spec.crop_filter
                else "scale=832:480,format=yuv420p"
            )
            cpu_cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{spec.start_sec:.2f}",
                "-i",
                str(src),
                "-t",
                f"{spec.duration_sec:.2f}",
                "-r",
                "30",
                "-vf",
                vf_cpu,
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "28",
                "-g",
                "30",
                "-an",
                "-movflags",
                "+faststart",
                str(tmp_dst),
            ]
            res = subprocess.run(cpu_cmd, check=False)
        if res.returncode != 0 or not tmp_dst.is_file():
            raise RuntimeError(f"FFmpeg failed for {cam_id} ({spec.src_path})")
        tmp_dst.replace(dst)

    cap = cv2.VideoCapture(str(dst))
    try:
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w != 832 or h != 480 or n_frames < 850:
            raise RuntimeError(f"Invalid output {dst}: {w}x{h} @ {fps:.1f}fps, {n_frames} frames")
    finally:
        cap.release()
    digest = hashlib.sha256(dst.read_bytes()).hexdigest()[:12]
    return cam_id, n_frames, round(n_frames / max(1.0, fps), 2), digest


def main() -> int:
    force = "--force" in sys.argv[1:]
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found in PATH")
    out_dir = Path("runs/video_proxy_32distinct")
    out_dir.mkdir(parents=True, exist_ok=True)
    assert len(DISTINCT_32_SCENES) == 32

    tasks = [(i, spec, out_dir, ffmpeg_bin, force) for i, spec in enumerate(DISTINCT_32_SCENES)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_transcode_one, tasks))

    hashes = [r[3] for r in results]
    unique_hashes = len(set(hashes))
    print(
        f"Built {len(results)} distinct 101121/105650 30s clips (unique sha256={unique_hashes}/32):"
    )
    for cam_id, n_frames, dur_s, digest in results:
        print(f"  {cam_id}: {n_frames} frames ({dur_s}s) sha256={digest}")
    if unique_hashes != 32:
        raise RuntimeError(f"Expected 32 unique clips, got {unique_hashes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
