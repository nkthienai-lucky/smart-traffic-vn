"""Google Drive selective download and Apple .MOV/MP4 safe ffmpeg clip slicing."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import scrub_secrets
from traffic_vn.schemas import ClipManifestItem, SplitName


@dataclass(frozen=True, slots=True)
class VideoProbeInfo:
    """Video stream metadata extracted via ffprobe."""

    width: int
    height: int
    avg_fps: float
    r_fps: float
    duration_sec: float
    rotation_deg: int
    is_vfr: bool


def _parse_fraction(raw: str) -> float:
    if "/" in raw:
        num_s, den_s = raw.split("/", 1)
        den = float(den_s)
        return float(num_s) / den if den != 0.0 else 0.0
    return float(raw) if raw else 0.0


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_gdrive_bin() -> str:
    """Locate gdrive CLI binary or raise CV_INGEST_001."""
    override = os.environ.get("GDRIVE_BIN", "").strip()
    if override:
        if Path(override).is_file() or shutil.which(override):
            return override
        raise AppError(
            ErrorCode.CV_INGEST_001,
            f"Configured GDRIVE_BIN not found: {override}",
        )
    resolved = shutil.which("gdrive")
    if not resolved:
        raise AppError(
            ErrorCode.CV_INGEST_001,
            "gdrive CLI not found in PATH (set GDRIVE_BIN or connect gdrive plugin).",
        )
    # Invoke bare "gdrive" when found on PATH so plugin wrappers manage OAuth cleanly.
    return "gdrive"


def _looks_like_html_or_xml(path: Path) -> bool:
    """Return True when a downloaded file begins with an HTML/XML error interstitial."""
    try:
        head = path.read_bytes()[:512].lstrip().lower()
    except OSError:
        return False
    return head.startswith((b"<!doctype", b"<html", b"<?xml", b"<head", b"<body"))


def _download_via_gdown(
    file_id: str,
    tmp_path: Path,
    *,
    max_attempts: int = 3,
    backoff_sec: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    import gdown

    attempts = max(1, max_attempts)
    for attempt in range(attempts):
        if tmp_path.exists():
            tmp_path.unlink()
        try:
            out = gdown.download(id=file_id, output=str(tmp_path), quiet=False)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            if attempt + 1 < attempts:
                sleep_fn(backoff_sec * (2**attempt))
                continue
            raise AppError(
                ErrorCode.CV_INGEST_001,
                f"gdown download failed for file_id={file_id}: {scrub_secrets(exc)}",
            ) from exc

        if out is not None and tmp_path.is_file() and tmp_path.stat().st_size > 0:
            return
        if tmp_path.exists():
            tmp_path.unlink()
        raise AppError(
            ErrorCode.CV_INGEST_001,
            f"gdown returned empty/None output for file_id={file_id}",
        )


def _download_via_gdrive(
    file_id: str,
    tmp_path: Path,
    *,
    gdrive_bin: str | None = None,
    max_attempts: int = 3,
    timeout_sec: float = 600.0,
    backoff_sec: float = 2.0,
    rate_limit_sleep_sec: float = 65.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    cmd_bin = gdrive_bin or resolve_gdrive_bin()
    cmd = [cmd_bin, "readonly", "download", file_id, "--out", str(tmp_path)]
    attempts = max(1, max_attempts)

    for attempt in range(attempts):
        if tmp_path.exists():
            tmp_path.unlink()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            if attempt + 1 < attempts:
                sleep_fn(backoff_sec * (2**attempt))
                continue
            raise AppError(
                ErrorCode.CV_INGEST_001,
                f"gdrive download timed out after {timeout_sec}s for file_id={file_id}",
            ) from exc
        except OSError as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            raise AppError(
                ErrorCode.CV_INGEST_001,
                f"Failed launching gdrive CLI for file_id={file_id}: {scrub_secrets(exc)}",
            ) from exc

        if proc.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
            return

        output = (proc.stderr or "") + "\n" + (proc.stdout or "")
        low = output.lower()
        is_rate_limit = (
            "RATE_LIMIT_EXCEEDED" in output or "rateLimitExceeded" in output or "429" in output
        )
        is_transient = any(
            tok in low
            for tok in ("500", "502", "503", "504", "timeout", "timed out", "connection", "reset")
        )
        if attempt + 1 < attempts:
            if is_rate_limit:
                sleep_fn(rate_limit_sleep_sec)
                continue
            if is_transient:
                sleep_fn(backoff_sec * (2**attempt))
                continue

        if tmp_path.exists():
            tmp_path.unlink()
        err_detail = scrub_secrets(proc.stderr or proc.stdout)
        raise AppError(
            ErrorCode.CV_INGEST_001,
            f"gdrive download failed for file_id={file_id}: {err_detail}",
        )


def download_drive_file(
    file_id: str,
    dest_path: Path,
    *,
    force: bool = False,
    gdrive_bin: str | None = None,
    download_mode: Literal["auto", "http", "gdrive"] = "auto",
    sleep_fn: Callable[[float], None] = time.sleep,
    timeout_sec: float = 600.0,
    probe_timeout_sec: float = 120.0,
) -> Path:
    """Download a Google Drive file via public HTTP (gdown) or gdrive CLI and validate video."""
    if dest_path.is_file() and dest_path.stat().st_size > 0 and not force:
        if not _looks_like_html_or_xml(dest_path):
            try:
                probe_video(dest_path, timeout_sec=probe_timeout_sec)
                return dest_path
            except AppError:
                pass
        dest_path.unlink()

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()

    if download_mode == "http":
        _download_via_gdown(file_id, tmp_path, sleep_fn=sleep_fn)
    elif download_mode == "gdrive":
        _download_via_gdrive(
            file_id, tmp_path, gdrive_bin=gdrive_bin, timeout_sec=timeout_sec, sleep_fn=sleep_fn
        )
    else:
        try:
            _download_via_gdown(file_id, tmp_path, sleep_fn=sleep_fn)
        except AppError:
            _download_via_gdrive(
                file_id,
                tmp_path,
                gdrive_bin=gdrive_bin,
                timeout_sec=timeout_sec,
                sleep_fn=sleep_fn,
            )

    try:
        if _looks_like_html_or_xml(tmp_path):
            raise AppError(
                ErrorCode.CV_INGEST_001,
                f"Downloaded Drive payload is an HTML/XML error page for file_id={file_id}",
            )
        probe_video(tmp_path, timeout_sec=probe_timeout_sec)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    tmp_path.replace(dest_path)
    return dest_path


def probe_video(path: Path, *, timeout_sec: float = 120.0) -> VideoProbeInfo:
    """Inspect video stream width, height, FPS, duration, VFR, and rotation via ffprobe."""
    if not path.is_file():
        raise AppError(ErrorCode.CV_INGEST_001, f"Video file not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,duration:stream_tags=rotate:stream_side_data=rotation",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_sec)
    except subprocess.TimeoutExpired as exc:
        raise AppError(
            ErrorCode.CV_INGEST_001,
            f"ffprobe timed out after {timeout_sec}s for {path}",
        ) from exc
    except OSError as exc:
        raise AppError(
            ErrorCode.CV_INGEST_001,
            f"Failed launching ffprobe for {path}: {scrub_secrets(exc)}",
        ) from exc

    if proc.returncode != 0:
        raise AppError(
            ErrorCode.CV_INGEST_001,
            f"ffprobe failed for {path}: {scrub_secrets(proc.stderr)}",
        )

    try:
        payload: dict[str, Any] = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise AppError(
            ErrorCode.CV_INGEST_001,
            f"Invalid ffprobe JSON output for {path}: {scrub_secrets(exc)}",
        ) from exc

    streams = payload.get("streams") or []
    if not streams:
        raise AppError(ErrorCode.CV_INGEST_001, f"No video stream found in {path}")
    stream = streams[0]

    width = int(stream.get("width", 0))
    height = int(stream.get("height", 0))
    if width <= 0 or height <= 0:
        raise AppError(
            ErrorCode.CV_INGEST_001,
            f"Invalid video dimensions {width}x{height} in {path}",
        )
    avg_fps = _parse_fraction(str(stream.get("avg_frame_rate", "0")))
    r_fps = _parse_fraction(str(stream.get("r_frame_rate", "0")))
    duration_raw = stream.get("duration") or payload.get("format", {}).get("duration") or 0.0
    duration_sec = float(duration_raw)

    rotation_deg = 0
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        rotation_deg = int(float(tags["rotate"])) % 360
    for sd in stream.get("side_data_list") or []:
        if isinstance(sd, dict) and "rotation" in sd:
            rotation_deg = int(float(sd["rotation"])) % 360

    is_vfr = avg_fps <= 0.0 or r_fps <= 0.0 or abs(avg_fps - r_fps) > 0.5
    return VideoProbeInfo(
        width=width,
        height=height,
        avg_fps=avg_fps if avg_fps > 0.0 else r_fps,
        r_fps=r_fps,
        duration_sec=duration_sec,
        rotation_deg=rotation_deg,
        is_vfr=is_vfr,
    )


def _nearest_keyframe_drift_sec(
    path: Path, start_sec: float, *, timeout_sec: float = 120.0
) -> float:
    """Return distance in seconds between start_sec and nearest preceding keyframe."""
    if start_sec <= 0.0:
        return 0.0
    read_interval = f"{max(0.0, start_sec - 10.0):.3f}%+12.0"
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-skip_frame",
        "nokey",
        "-read_intervals",
        read_interval,
        "-show_entries",
        "frame=best_effort_timestamp_time,pkt_pts_time",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_sec)
    except (subprocess.TimeoutExpired, OSError):
        return 999.0
    if proc.returncode != 0:
        return 999.0
    try:
        frames = json.loads(proc.stdout or "{}").get("frames") or []
    except json.JSONDecodeError:
        return 999.0
    pts_list = []
    for frame in frames:
        raw_t = frame.get("best_effort_timestamp_time") or frame.get("pkt_pts_time")
        if raw_t is not None:
            pts_list.append(float(raw_t))
    if not pts_list:
        return 999.0
    preceding = [t for t in pts_list if t <= start_sec + 0.05]
    if not preceding:
        return abs(min(pts_list) - start_sec)
    return abs(start_sec - max(preceding))


def slice_clip(
    src_path: Path,
    dst_path: Path,
    *,
    clip_id: str,
    source_folder: str,
    source_file_id: str,
    session_id: str,
    split: SplitName,
    start_sec: float = 0.0,
    duration_sec: float = 60.0,
    force: bool = False,
    timeout_sec: float = 600.0,
    probe_timeout_sec: float = 120.0,
) -> ClipManifestItem:
    """Slice a constant-FPS, video-only clip via ffmpeg atomically and probe metadata."""
    probe = probe_video(src_path, timeout_sec=probe_timeout_sec)
    if start_sec >= probe.duration_sec > 0.0:
        raise AppError(
            ErrorCode.CV_INGEST_001,
            f"Requested start_sec={start_sec} >= source duration={probe.duration_sec:.2f}s",
        )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if not dst_path.is_file() or dst_path.stat().st_size == 0 or force:
        keyframe_drift = _nearest_keyframe_drift_sec(
            src_path, start_sec, timeout_sec=probe_timeout_sec
        )
        needs_reencode = probe.is_vfr or probe.rotation_deg != 0 or keyframe_drift > 2.0
        part_path = dst_path.with_suffix(".part.mp4")
        part_path.unlink(missing_ok=True)

        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            str(src_path),
            "-t",
            f"{duration_sec:.3f}",
            "-map",
            "0:v:0",
            "-an",
        ]
        if needs_reencode:
            target_fps = round(probe.avg_fps) if probe.avg_fps > 1.0 else 30
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "18",
                    "-fps_mode",
                    "cfr",
                    "-r",
                    str(target_fps),
                    "-pix_fmt",
                    "yuv420p",
                ]
            )
        else:
            cmd.extend(["-c:v", "copy"])

        cmd.extend(["-movflags", "+faststart", str(part_path)])
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, check=False, timeout=timeout_sec
            )
        except subprocess.TimeoutExpired as exc:
            part_path.unlink(missing_ok=True)
            raise AppError(
                ErrorCode.CV_INGEST_001,
                f"ffmpeg clip slice timed out after {timeout_sec}s for {src_path}",
            ) from exc
        except OSError as exc:
            part_path.unlink(missing_ok=True)
            raise AppError(
                ErrorCode.CV_INGEST_001,
                f"Failed launching ffmpeg for {src_path}: {scrub_secrets(exc)}",
            ) from exc

        if proc.returncode != 0 or not part_path.is_file() or part_path.stat().st_size == 0:
            part_path.unlink(missing_ok=True)
            raise AppError(
                ErrorCode.CV_INGEST_001,
                f"ffmpeg clip slice failed for {src_path}: {scrub_secrets(proc.stderr)}",
            )

        try:
            out_probe = probe_video(part_path, timeout_sec=probe_timeout_sec)
        except Exception:
            part_path.unlink(missing_ok=True)
            raise
        part_path.replace(dst_path)
    else:
        out_probe = probe_video(dst_path, timeout_sec=probe_timeout_sec)

    actual_dur = out_probe.duration_sec if out_probe.duration_sec > 0.0 else duration_sec
    return ClipManifestItem(
        clip_id=clip_id,
        source_folder=source_folder,
        source_file_id=source_file_id,
        source_filename=src_path.name,
        session_id=session_id,
        split=split,
        start_sec=start_sec,
        duration_sec=actual_dur,
        fps=out_probe.avg_fps if out_probe.avg_fps > 0.0 else 30.0,
        width=out_probe.width,
        height=out_probe.height,
        sha256=compute_file_sha256(dst_path),
    )
