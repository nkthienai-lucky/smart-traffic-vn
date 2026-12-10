"""Video ingest sources: FFmpeg NVDEC (with CV_INGEST_002 fallback) and OpenCV CPU."""

from __future__ import annotations

import contextlib
import os
import random
import subprocess
import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger, scrub_secrets
from traffic_vn.schemas import VideoIngestKind


@dataclass(frozen=True, slots=True)
class VideoFrame:
    """Decoded video frame carrying canonical monotonic frame index and timestamp."""

    frame_idx: int
    ts_ms: int
    frame_bgr: np.ndarray


class VideoSourceProtocol(Protocol):
    """Unified iterable/closeable video source contract."""

    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...

    @property
    def fps(self) -> float: ...

    @property
    def active_kind(self) -> str: ...

    def __iter__(self) -> Iterator[VideoFrame]: ...

    def close(self) -> None: ...


def _is_live_stream(source_uri: str) -> bool:
    lower = source_uri.strip().lower()
    return lower.startswith(("rtsp://", "rtsps://", "rtmp://", "http://", "https://"))


def probe_video_stream(source_uri: str) -> tuple[int, int, float]:
    """Probe native (width, height, fps) cleanly in a single open-and-close pass."""
    safe_uri = scrub_secrets(source_uri)
    cap = cv2.VideoCapture(source_uri)
    try:
        if not cap.isOpened():
            raise AppError(
                ErrorCode.CV_INGEST_001,
                f"Failed to open video source: {safe_uri}",
                details={"source": safe_uri},
            )
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if w <= 0 or h <= 0:
            raise AppError(
                ErrorCode.CV_INGEST_001,
                f"Invalid stream dimensions ({w}x{h}) for {safe_uri}",
                details={"source": safe_uri, "width": w, "height": h},
            )
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        return (w, h, fps)
    finally:
        cap.release()


class OpenCvVideoSource:
    """OpenCV CPU video reader supporting optional resize and jittered RTSP reconnect."""

    def __init__(
        self,
        source_uri: str | Path,
        *,
        target_width: int | None = None,
        target_height: int | None = None,
        cam_id: str = "cam0",
        max_reconnects: int = 3,
        backoff_base_sec: float = 1.0,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._uri = str(source_uri)
        self._safe_uri = scrub_secrets(self._uri)
        self._cam_id = cam_id
        self._max_reconnects = max_reconnects
        self._backoff_base_sec = backoff_base_sec
        self._logger = logger or get_logger("video_ingest")
        self._is_live = _is_live_stream(self._uri)

        orig_w, orig_h, fps = probe_video_stream(self._uri)
        self._width = int(target_width) if target_width is not None else orig_w
        self._height = int(target_height) if target_height is not None else orig_h
        self._fps = fps
        self._needs_resize = (self._width, self._height) != (orig_w, orig_h)
        self._cap: cv2.VideoCapture | None = None
        self._closed = False

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def active_kind(self) -> str:
        return "opencv_cpu"

    def __enter__(self) -> OpenCvVideoSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._closed = True
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __iter__(self) -> Iterator[VideoFrame]:
        frame_idx = 0
        reconnects = 0
        self._cap = cv2.VideoCapture(self._uri)
        try:
            while not self._closed:
                if self._cap is None or not self._cap.isOpened():
                    if not self._is_live or reconnects >= self._max_reconnects:
                        if frame_idx == 0:
                            raise AppError(
                                ErrorCode.CV_INGEST_001,
                                f"Unable to read from source: {self._safe_uri}",
                                details={"source": self._safe_uri},
                            )
                        break
                    reconnects += 1
                    delay = min(30.0, self._backoff_base_sec * (2 ** (reconnects - 1)))
                    jittered = delay * random.uniform(0.8, 1.2)
                    self._logger.warning(
                        f"Stream disconnected ({self._safe_uri}); retry {reconnects}",
                        cam_id=self._cam_id,
                        frame_id=frame_idx,
                        error_code=ErrorCode.CV_INGEST_001.value,
                    )
                    time.sleep(jittered)
                    self._cap = cv2.VideoCapture(self._uri)
                    continue

                ok, frame = self._cap.read()
                if not ok or frame is None:
                    if not self._is_live:
                        break
                    self._cap.release()
                    self._cap = None
                    continue

                reconnects = 0
                if self._needs_resize:
                    frame = cv2.resize(
                        frame, (self._width, self._height), interpolation=cv2.INTER_LINEAR
                    )
                ts_ms = round(frame_idx * 1000.0 / max(1.0, self._fps))
                yield VideoFrame(frame_idx=frame_idx, ts_ms=ts_ms, frame_bgr=frame)
                frame_idx += 1
        finally:
            self.close()


class FFmpegVideoSource:
    """FFmpeg GPU NVDEC raw BGR24 pipe reader with safe stderr drain and CPU fallback."""

    def __init__(
        self,
        source_uri: str | Path,
        *,
        target_width: int | None = None,
        target_height: int | None = None,
        cam_id: str = "cam0",
        use_nvdec: bool = True,
        ffmpeg_bin: str = "ffmpeg",
        extra_input_args: tuple[str, ...] = (),
        max_reconnects: int = 3,
        backoff_base_sec: float = 1.0,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._uri = str(source_uri)
        self._safe_uri = scrub_secrets(self._uri)
        self._cam_id = cam_id
        self._use_nvdec = use_nvdec
        self._ffmpeg_bin = ffmpeg_bin
        self._extra_input_args = extra_input_args
        self._max_reconnects = max_reconnects
        self._backoff_base_sec = backoff_base_sec
        self._logger = logger or get_logger("ffmpeg_nvdec_ingest")
        self._is_live = _is_live_stream(self._uri)

        orig_w, orig_h, fps = probe_video_stream(self._uri)
        self._width = int(target_width) if target_width is not None else orig_w
        self._height = int(target_height) if target_height is not None else orig_h
        self._fps = fps
        self._needs_resize = (self._width, self._height) != (orig_w, orig_h)
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=32)
        self._stderr_thread: threading.Thread | None = None
        self._fallback_src: OpenCvVideoSource | None = None
        self._active_kind = "ffmpeg_nvdec" if use_nvdec else "ffmpeg_cpu"
        self._closed = False

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def active_kind(self) -> str:
        return self._active_kind

    def __enter__(self) -> FFmpegVideoSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _spawn_ffmpeg(self) -> subprocess.Popen[bytes]:
        cmd = [self._ffmpeg_bin, "-hide_banner", "-loglevel", "error"]
        if self._is_live:
            cmd.extend(["-rtsp_transport", "tcp"])
        if self._use_nvdec:
            cmd.extend(["-hwaccel", "cuda"])
        cmd.extend(self._extra_input_args)
        cmd.extend(["-i", self._uri])
        if self._needs_resize:
            cmd.extend(["-vf", f"scale={self._width}:{self._height}"])
        cmd.extend(["-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._stderr_lines.clear()
        if proc.stderr is not None:

            def _drain_stderr() -> None:
                assert proc.stderr is not None
                for raw_line in iter(proc.stderr.readline, b""):
                    cleaned = scrub_secrets(raw_line.decode("utf-8", errors="replace").strip())
                    if cleaned:
                        self._stderr_lines.append(cleaned)
                with contextlib.suppress(OSError):
                    proc.stderr.close()

            self._stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
            self._stderr_thread.start()
        return proc

    def _close_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.stdout is not None:
            with contextlib.suppress(OSError):
                proc.stdout.close()
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=2.0)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1.0)
            self._stderr_thread = None

    def close(self) -> None:
        self._closed = True
        self._close_proc()
        if self._fallback_src is not None:
            self._fallback_src.close()
            self._fallback_src = None

    @staticmethod
    def _read_exact(stream: object, n_bytes: int) -> bytes | None:
        read_fn = getattr(stream, "read", None)
        if read_fn is None:
            return None
        chunks: list[bytes] = []
        remaining = n_bytes
        while remaining > 0:
            chunk = read_fn(remaining)
            if not chunk:
                return None
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks) if len(chunks) > 1 else chunks[0]

    def __iter__(self) -> Iterator[VideoFrame]:
        frame_bytes = self._width * self._height * 3
        frame_idx = 0
        try:
            try:
                self._proc = self._spawn_ffmpeg()
            except OSError as exc:
                self._proc = None
                err_tail = str(exc)
            else:
                err_tail = ""

            if self._proc is None or self._proc.stdout is None:
                if self._use_nvdec:
                    self._fallback_src = self._activate_cpu_fallback(frame_idx, err_tail)
                    yield from self._fallback_src
                    return
                raise AppError(
                    ErrorCode.CV_INGEST_001,
                    f"FFmpeg launch failed for {self._safe_uri}: {err_tail}",
                )

            while not self._closed:
                raw = self._read_exact(self._proc.stdout, frame_bytes)
                if raw is None:
                    self._close_proc()
                    if frame_idx == 0 and self._use_nvdec:
                        err_msg = " | ".join(self._stderr_lines) or "NVDEC produced 0 frames"
                        self._fallback_src = self._activate_cpu_fallback(frame_idx, err_msg)
                        yield from self._fallback_src
                        return
                    if self._is_live:
                        # RTSP dropped mid-stream: fall back or reconnect via OpenCV source cleanly.
                        self._fallback_src = self._activate_cpu_fallback(
                            frame_idx, "RTSP stream interrupted under FFmpeg"
                        )
                        yield from self._fallback_src
                        return
                    break

                frame = np.frombuffer(raw, dtype=np.uint8).reshape((self._height, self._width, 3))
                # Copy owns memory independently of pipe chunk buffer for safe downstream reuse.
                frame_owned = np.ascontiguousarray(frame)
                ts_ms = round(frame_idx * 1000.0 / max(1.0, self._fps))
                yield VideoFrame(frame_idx=frame_idx, ts_ms=ts_ms, frame_bgr=frame_owned)
                frame_idx += 1
        finally:
            self.close()

    def _activate_cpu_fallback(self, frame_idx: int, reason: str) -> OpenCvVideoSource:
        self._active_kind = "opencv_cpu_fallback"
        self._logger.warning(
            f"FFmpeg NVDEC unavailable ({reason}); falling back to OpenCV CPU ingest",
            cam_id=self._cam_id,
            frame_id=frame_idx,
            error_code=ErrorCode.CV_INGEST_002.value,
            context={"source": self._safe_uri},
        )
        return OpenCvVideoSource(
            self._uri,
            target_width=self._width,
            target_height=self._height,
            cam_id=self._cam_id,
            max_reconnects=self._max_reconnects,
            backoff_base_sec=self._backoff_base_sec,
            logger=self._logger,
        )


def create_video_source(
    source_uri: str | Path,
    *,
    ingest_kind: VideoIngestKind = "opencv",
    target_width: int | None = None,
    target_height: int | None = None,
    cam_id: str = "cam0",
    logger: StructuredLogger | None = None,
) -> OpenCvVideoSource | FFmpegVideoSource:
    """Factory creating either FFmpeg NVDEC or OpenCV CPU video source."""
    if ingest_kind == "nvdec":
        return FFmpegVideoSource(
            source_uri,
            target_width=target_width,
            target_height=target_height,
            cam_id=cam_id,
            use_nvdec=True,
            logger=logger,
        )
    return OpenCvVideoSource(
        source_uri,
        target_width=target_width,
        target_height=target_height,
        cam_id=cam_id,
        logger=logger,
    )


def process_has_valid_fd(pid: int) -> bool:
    """Utility check used in subprocess hygiene tests."""
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False
