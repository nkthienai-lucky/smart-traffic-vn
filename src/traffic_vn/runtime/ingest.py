"""Video ingest sources: FFmpeg NVDEC (with CV_INGEST_002 fallback) and OpenCV CPU."""

from __future__ import annotations

import contextlib
import os
import subprocess
import threading
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from cv_edge_sdk.ingest import (
    ActiveHwAccelKind as ActiveHwAccelKind,
)
from cv_edge_sdk.ingest import (
    FFmpegCpuSource as SdkFFmpegCpuSource,
)
from cv_edge_sdk.ingest import (
    FFmpegNvdecSource as SdkFFmpegNvdecSource,
)
from cv_edge_sdk.ingest import (
    HwAccelKind as HwAccelKind,
)
from cv_edge_sdk.ingest import (
    OpenCvVideoSource as SdkOpenCvVideoSource,
)
from cv_edge_sdk.ingest import (
    SharedCpuBatchFrame,
)
from cv_edge_sdk.ingest import (
    SharedCpuFFmpegMultiSource as SdkSharedCpuFFmpegMultiSource,
)
from cv_edge_sdk.ingest import (
    probe_hw_decoders as probe_hw_decoders,
)
from cv_edge_sdk.ingest import (
    probe_video_stream as sdk_probe_video_stream,
)
from cv_edge_sdk.observability import AppError as SdkAppError

from traffic_vn.errors import P2_ERROR_REGISTRY, AppError, ErrorCode, wrap_sdk_error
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


def _resolve_target_size(
    source_uri: str,
    target_width: int | None,
    target_height: int | None,
) -> tuple[int, int] | None:
    if target_width is None and target_height is None:
        return None
    if target_width is not None and target_height is not None:
        return (int(target_width), int(target_height))
    orig_w, orig_h, _ = probe_video_stream(source_uri)
    return (
        int(target_width) if target_width is not None else orig_w,
        int(target_height) if target_height is not None else orig_h,
    )


def probe_video_stream(source_uri: str) -> tuple[int, int, float]:
    """Probe native (width, height, fps) cleanly in a single open-and-close pass."""
    try:
        return sdk_probe_video_stream(source_uri, registry=P2_ERROR_REGISTRY)
    except SdkAppError as exc:
        raise wrap_sdk_error(exc) from exc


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
        self._logger = logger or get_logger("video_ingest")
        target_size = _resolve_target_size(self._uri, target_width, target_height)
        self._sdk = SdkOpenCvVideoSource(
            self._uri,
            cam_id=cam_id,
            target_size=target_size,
            active_kind="opencv_cpu",
            max_reconnects=max_reconnects,
            base_backoff_sec=backoff_base_sec,
            logger=getattr(self._logger, "sdk_logger", None),
            registry=P2_ERROR_REGISTRY,
        )
        try:
            self._sdk.open()
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc

    @property
    def width(self) -> int:
        return self._sdk.width

    @property
    def height(self) -> int:
        return self._sdk.height

    @property
    def fps(self) -> float:
        return self._sdk.fps

    @property
    def active_kind(self) -> str:
        return self._sdk.active_kind

    def __enter__(self) -> OpenCvVideoSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._sdk.close()

    def __iter__(self) -> Iterator[VideoFrame]:
        try:
            for frame in self._sdk:
                yield VideoFrame(
                    frame_idx=frame.frame_idx,
                    ts_ms=frame.ts_ms,
                    frame_bgr=frame.frame_bgr,
                )
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc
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
        cuda_scale: bool = False,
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
        self._cuda_scale = bool(cuda_scale)
        self._ffmpeg_bin = ffmpeg_bin
        self._extra_input_args = extra_input_args
        self._max_reconnects = max_reconnects
        self._backoff_base_sec = backoff_base_sec
        self._logger = logger or get_logger("ffmpeg_nvdec_ingest")
        self._is_live = _is_live_stream(self._uri)
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=32)
        self._stderr_thread: threading.Thread | None = None
        self._fallback_src: OpenCvVideoSource | None = None
        self._closed = False
        self._sdk: SdkFFmpegNvdecSource | None = None

        if (
            use_nvdec
            and not extra_input_args
            and not self._uri.strip().lower().startswith("rtmp://")
        ):
            target_size = _resolve_target_size(self._uri, target_width, target_height)
            self._sdk = SdkFFmpegNvdecSource(
                self._uri,
                cam_id=cam_id,
                target_size=target_size,
                ffmpeg_bin=ffmpeg_bin,
                allow_cpu_fallback=True,
                cuda_scale=self._cuda_scale,
                max_reconnects=self._max_reconnects,
                base_backoff_sec=self._backoff_base_sec,
                logger=getattr(self._logger, "sdk_logger", None),
                registry=P2_ERROR_REGISTRY,
            )
            try:
                self._sdk.open()
            except SdkAppError as exc:
                raise wrap_sdk_error(exc) from exc
            self._width = self._sdk.width
            self._height = self._sdk.height
            self._fps = self._sdk.fps
            self._needs_resize = target_size is not None
            self._active_kind = "ffmpeg_nvdec"
            return

        orig_w, orig_h, fps = probe_video_stream(self._uri)
        self._width = int(target_width) if target_width is not None else orig_w
        self._height = int(target_height) if target_height is not None else orig_h
        self._fps = fps
        self._needs_resize = (self._width, self._height) != (orig_w, orig_h)
        self._active_kind = "ffmpeg_nvdec" if use_nvdec else "ffmpeg_cpu"

    @property
    def width(self) -> int:
        return self._sdk.width if self._sdk is not None else self._width

    @property
    def height(self) -> int:
        return self._sdk.height if self._sdk is not None else self._height

    @property
    def fps(self) -> float:
        return self._sdk.fps if self._sdk is not None else self._fps

    @property
    def active_kind(self) -> str:
        if self._sdk is not None:
            kind = self._sdk.active_kind
            return "opencv_cpu_fallback" if kind == "opencv_fallback" else kind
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
            if self._cuda_scale and self._needs_resize:
                cmd.extend(["-hwaccel_output_format", "cuda"])
        cmd.extend(self._extra_input_args)
        cmd.extend(["-i", self._uri])
        if self._needs_resize:
            if self._use_nvdec and self._cuda_scale:
                cmd.extend(
                    [
                        "-vf",
                        f"scale_cuda={self._width}:{self._height}:format=nv12:interp_algo=bilinear,hwdownload,format=nv12",
                    ]
                )
            else:
                cmd.extend(["-vf", f"scale={self._width}:{self._height}"])
        cmd.extend(["-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=max(1024 * 1024, self._width * self._height * 3),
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
        if self._sdk is not None:
            self._sdk.close()
        self._close_proc()
        if self._fallback_src is not None:
            self._fallback_src.close()
            self._fallback_src = None

    @staticmethod
    def _read_exact(stream: object, n_bytes: int) -> bytes | bytearray | None:
        readinto = getattr(stream, "readinto", None)
        if callable(readinto) and n_bytes > 0:
            buf = bytearray(n_bytes)
            mv = memoryview(buf)
            offset = 0
            while offset < n_bytes:
                n = readinto(mv[offset:])
                if n is None:
                    continue
                if not n:
                    return None
                offset += int(n)
            return buf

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
        if self._sdk is not None:
            try:
                for sdk_frame in self._sdk:
                    yield VideoFrame(
                        frame_idx=sdk_frame.frame_idx,
                        ts_ms=sdk_frame.ts_ms,
                        frame_bgr=sdk_frame.frame_bgr,
                    )
            except SdkAppError as exc:
                raise wrap_sdk_error(exc) from exc
            finally:
                self.close()
            return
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
                ts_ms = round(frame_idx * 1000.0 / max(1.0, self._fps))
                yield VideoFrame(frame_idx=frame_idx, ts_ms=ts_ms, frame_bgr=frame)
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


class FFmpegCpuVideoSource:
    """Pure-CPU FFmpeg pipe reader backed by cv_edge_sdk.ingest.FFmpegCpuSource."""

    def __init__(
        self,
        source_uri: str | Path,
        *,
        target_width: int | None = None,
        target_height: int | None = None,
        cam_id: str = "cam0",
        threads: int = 1,
        hwaccel: HwAccelKind = "none",
        vaapi_device: str = "/dev/dri/renderD128",
        skip_frame_noref: bool = False,
        decode_fps: float | None = None,
        max_reconnects: int = 3,
        backoff_base_sec: float = 0.2,
        logger: StructuredLogger | None = None,
    ) -> None:
        self._uri = str(source_uri)
        self._logger = logger or get_logger("ffmpeg_cpu_ingest")
        target_size = _resolve_target_size(self._uri, target_width, target_height)
        self._sdk = SdkFFmpegCpuSource(
            self._uri,
            cam_id=cam_id,
            target_size=target_size,
            threads=threads,
            output_pix_fmt="nv12",
            sws_flags="fast_bilinear",
            skip_frame_noref=skip_frame_noref,
            hwaccel=hwaccel,
            vaapi_device=vaapi_device,
            decode_fps=decode_fps,
            max_reconnects=max_reconnects,
            base_backoff_sec=backoff_base_sec,
            logger=getattr(self._logger, "sdk_logger", None),
            registry=P2_ERROR_REGISTRY,
        )
        try:
            self._sdk.open()
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc

    @property
    def width(self) -> int:
        return self._sdk.width

    @property
    def height(self) -> int:
        return self._sdk.height

    @property
    def fps(self) -> float:
        return self._sdk.fps

    @property
    def active_kind(self) -> str:
        return self._sdk.active_kind

    @property
    def active_hwaccel(self) -> ActiveHwAccelKind:
        return self._sdk.active_hwaccel

    def __enter__(self) -> FFmpegCpuVideoSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._sdk.close()

    def __iter__(self) -> Iterator[VideoFrame]:
        try:
            for frame in self._sdk:
                yield VideoFrame(
                    frame_idx=frame.frame_idx,
                    ts_ms=frame.ts_ms,
                    frame_bgr=frame.frame_bgr,
                )
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc
        finally:
            self.close()


def create_video_source(
    source_uri: str | Path,
    *,
    ingest_kind: VideoIngestKind = "opencv",
    target_width: int | None = None,
    target_height: int | None = None,
    cam_id: str = "cam0",
    cuda_scale: bool = False,
    hwaccel: HwAccelKind | None = None,
    vaapi_device: str = "/dev/dri/renderD128",
    skip_frame_noref: bool = False,
    decode_fps: float | None = None,
    logger: StructuredLogger | None = None,
) -> OpenCvVideoSource | FFmpegVideoSource | FFmpegCpuVideoSource:
    """Factory creating FFmpeg NVDEC, FFmpeg CPU/VAAPI/QSV, or OpenCV CPU video source."""
    if ingest_kind == "nvdec":
        return FFmpegVideoSource(
            source_uri,
            target_width=target_width,
            target_height=target_height,
            cam_id=cam_id,
            use_nvdec=True,
            cuda_scale=cuda_scale,
            logger=logger,
        )
    if ingest_kind in {"ffmpeg_cpu", "ffmpeg_vaapi", "ffmpeg_qsv"}:
        eff_hw: HwAccelKind = (
            hwaccel
            if hwaccel is not None
            else (
                "vaapi"
                if ingest_kind == "ffmpeg_vaapi"
                else ("qsv" if ingest_kind == "ffmpeg_qsv" else "none")
            )
        )
        return FFmpegCpuVideoSource(
            source_uri,
            target_width=target_width,
            target_height=target_height,
            cam_id=cam_id,
            hwaccel=eff_hw,
            vaapi_device=vaapi_device,
            skip_frame_noref=skip_frame_noref,
            decode_fps=decode_fps,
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


def build_shared_nvdec_command(
    source_uris: Sequence[str],
    *,
    target_width: int = 832,
    target_height: int = 480,
    loop_sources: bool = False,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build single-CUDA-context multi-stream FFmpeg NVDEC + vstack command."""
    n = len(source_uris)
    if n <= 0:
        raise ValueError("SharedNvdecMultiSource requires at least 1 stream")
    w = max(64, int(target_width))
    h = max(48, int(target_height))
    cmd: list[str] = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-init_hw_device",
        "cuda=gpu:0",
        "-filter_hw_device",
        "gpu",
    ]
    for uri in source_uris:
        uri_str = str(uri).strip()
        if _is_live_stream(uri_str):
            if uri_str.lower().startswith("rtsp"):
                cmd.extend(["-rtsp_transport", "tcp"])
        elif loop_sources:
            cmd.extend(["-stream_loop", "-1"])
        cmd.extend(
            [
                "-hwaccel",
                "cuda",
                "-hwaccel_device",
                "gpu",
                "-hwaccel_output_format",
                "cuda",
                "-i",
                uri_str,
            ]
        )
    parts = [
        f"[{i}:v]scale_cuda={w}:{h}:format=nv12:interp_algo=bilinear,hwdownload,format=nv12[v{i}]"
        for i in range(n)
    ]
    if n > 1:
        v_refs = "".join(f"[v{i}]" for i in range(n))
        parts.append(f"{v_refs}vstack=inputs={n}[out]")
        out_label = "[out]"
    else:
        out_label = "[v0]"
    cmd.extend(
        [
            "-filter_complex",
            ";".join(parts),
            "-map",
            out_label,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "nv12",
            "-",
        ]
    )
    return cmd


class SharedNvdecMultiSource:
    """Decode N streams via ONE FFmpeg NVDEC CUDA context using stacked NV12 pipe."""

    def __init__(
        self,
        streams: Sequence[tuple[str, str | Path]],
        *,
        target_width: int = 832,
        target_height: int = 480,
        loop_sources: bool = False,
        ffmpeg_bin: str = "ffmpeg",
        logger: StructuredLogger | None = None,
    ) -> None:
        if not streams:
            raise ValueError("SharedNvdecMultiSource requires at least 1 stream")
        self._logger = logger or get_logger("video_ingest")
        self._cam_ids = [str(cid) for cid, _ in streams]
        self._uris = [str(uri) for _, uri in streams]
        self._width = max(64, int(target_width))
        self._height = max(48, int(target_height))
        self._n = len(self._cam_ids)
        self._frame_bytes = self._width * (self._height * self._n) * 3 // 2
        self._fps_by_cam: dict[str, float] = {}
        self._dur_by_cam: dict[str, float] = {}

        for cid, uri in zip(self._cam_ids, self._uris, strict=True):
            fps = 30.0
            dur = 0.0
            cap = cv2.VideoCapture(uri)
            try:
                if cap.isOpened():
                    p_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    p_cnt = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                    if 1.0 <= p_fps <= 120.0:
                        fps = p_fps
                    if p_cnt > 1.0 and fps > 0.0:
                        dur = p_cnt / fps
            finally:
                cap.release()
            self._fps_by_cam[cid] = fps
            self._dur_by_cam[cid] = dur

        cmd = build_shared_nvdec_command(
            self._uris,
            target_width=self._width,
            target_height=self._height,
            loop_sources=loop_sources,
            ffmpeg_bin=ffmpeg_bin,
        )
        self._proc: subprocess.Popen[bytes] | None = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=self._frame_bytes * 2,
        )
        self._batch_idx = 0
        self._closed = False
        self._read_buf = bytearray(self._frame_bytes)

    @property
    def width_by_cam(self) -> dict[str, tuple[int, int]]:
        return {cid: (self._width, self._height) for cid in self._cam_ids}

    @property
    def fps_by_cam(self) -> dict[str, float]:
        return dict(self._fps_by_cam)

    def _read_exact_into_buf(self) -> bool:
        stdout = self._proc.stdout if self._proc is not None else None
        if stdout is None:
            return False
        readinto = getattr(stdout, "readinto", None)
        if callable(readinto):
            mv = memoryview(self._read_buf)
            offset = 0
            while offset < self._frame_bytes:
                n = readinto(mv[offset:])
                if n is None:
                    continue
                if not n:
                    return False
                offset += int(n)
            return True

        chunks: list[bytes] = []
        remaining = self._frame_bytes
        while remaining > 0:
            chunk = stdout.read(remaining)
            if not chunk:
                return False
            chunks.append(chunk)
            remaining -= len(chunk)
        self._read_buf[:] = b"".join(chunks)
        return True

    def read_batch(self) -> tuple[dict[str, np.ndarray], dict[str, float]] | None:
        """Read next synchronized multi-camera batch `(frames_by_cam, clip_t_by_cam)`."""
        if self._closed or self._proc is None or self._proc.stdout is None:
            return None
        if not self._read_exact_into_buf():
            return None
        nv12 = np.frombuffer(self._read_buf, dtype=np.uint8).reshape(
            (self._height * self._n * 3 // 2, self._width)
        )
        bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
        frames: dict[str, np.ndarray] = {}
        clip_t: dict[str, float] = {}
        idx = self._batch_idx
        self._batch_idx += 1
        h = self._height
        for i, cid in enumerate(self._cam_ids):
            frames[cid] = bgr[i * h : (i + 1) * h]
            fps = max(1.0, self._fps_by_cam[cid])
            t_raw = float(idx) / fps
            dur = self._dur_by_cam[cid]
            clip_t[cid] = (t_raw % dur) if dur > 1e-3 else t_raw
        return frames, clip_t

    def close(self) -> None:
        """Terminate the shared FFmpeg process cleanly."""
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.stdout is not None:
                with contextlib.suppress(Exception):
                    proc.stdout.close()
            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(Exception):
                        proc.kill()
                    with contextlib.suppress(Exception):
                        proc.wait(timeout=1.0)


class SharedCpuMultiSource:
    """Decode N streams via ONE stacked FFmpeg CPU pipe backed by cv-edge-sdk."""

    def __init__(
        self,
        streams: Sequence[tuple[str, str | Path]],
        *,
        target_width: int = 640,
        target_height: int = 384,
        threads_per_input: int = 1,
        ffmpeg_bin: str = "ffmpeg",
        skip_frame_noref: bool = False,
        hwaccel: HwAccelKind = "none",
        vaapi_device: str = "/dev/dri/renderD128",
        decode_fps: float | None = None,
        logger: StructuredLogger | None = None,
    ) -> None:
        if not streams:
            raise ValueError("SharedCpuMultiSource requires at least 1 stream")
        self._logger = logger or get_logger("ffmpeg_cpu_multi_ingest")
        self._cam_ids = [str(cid) for cid, _ in streams]
        self._uris = [str(uri) for _, uri in streams]
        self._n = len(self._cam_ids)
        w = max(64, int(target_width) & ~1)
        h = max(48, int(target_height) & ~1)
        self._sdk = SdkSharedCpuFFmpegMultiSource(
            self._uris,
            target_size=(w, h),
            ffmpeg_bin=ffmpeg_bin,
            threads_per_input=threads_per_input,
            output_pix_fmt="nv12",
            sws_flags="fast_bilinear",
            skip_frame_noref=skip_frame_noref,
            hwaccel=hwaccel,
            vaapi_device=vaapi_device,
            decode_fps=decode_fps,
            logger=getattr(self._logger, "sdk_logger", None),
            registry=P2_ERROR_REGISTRY,
        )
        try:
            self._sdk.open()
        except SdkAppError as exc:
            raise wrap_sdk_error(exc) from exc

        self._width = self._sdk.width
        self._height = self._sdk.height
        self._fps_by_cam: dict[str, float] = {}
        self._dur_by_cam: dict[str, float] = {}
        is_live = any(_is_live_stream(u) for u in self._uris)

        if skip_frame_noref and decode_fps is None:
            self._logger.warning(
                "skip_frame_noref=True without decode_fps drops non-reference frames "
                "without constant-FPS resampling; pass decode_fps for exact timestamps "
                "and aligned multi-camera pacing."
            )

        def _probe_meta(uri: str) -> tuple[float, float]:
            cap = cv2.VideoCapture(uri)
            try:
                if cap.isOpened():
                    p_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    native_fps = p_fps if 0.05 <= p_fps <= 120.0 else 30.0
                    dur = 0.0
                    if not is_live:
                        p_cnt = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                        if p_cnt > 1.0 and native_fps > 0.0:
                            dur = p_cnt / native_fps
                    eff_fps = (
                        min(native_fps, float(decode_fps))
                        if decode_fps is not None and float(decode_fps) > 0.0
                        else native_fps
                    )
                    return eff_fps, dur
            finally:
                cap.release()
            sdk_fps = float(self._sdk.fps)
            if decode_fps is not None and float(decode_fps) > 0.0:
                sdk_fps = min(sdk_fps, float(decode_fps))
            return sdk_fps, 0.0

        try:
            with ThreadPoolExecutor(max_workers=min(8, self._n)) as pool:
                for cid, (fps, dur) in zip(
                    self._cam_ids, pool.map(_probe_meta, self._uris), strict=True
                ):
                    self._fps_by_cam[cid] = fps
                    self._dur_by_cam[cid] = dur
        except Exception:
            self._sdk.close()
            raise

        self._batch_idx = 0
        self._bgr_scratch = [
            np.empty((self._height, self._width, 3), dtype=np.uint8) for _ in range(self._n)
        ]

    @property
    def cam_ids(self) -> list[str]:
        return list(self._cam_ids)

    @property
    def width_by_cam(self) -> dict[str, tuple[int, int]]:
        return {cid: (self._width, self._height) for cid in self._cam_ids}

    @property
    def fps_by_cam(self) -> dict[str, float]:
        return dict(self._fps_by_cam)

    @property
    def active_kind(self) -> str:
        return self._sdk.active_kind

    @property
    def active_hwaccel(self) -> ActiveHwAccelKind:
        return self._sdk.active_hwaccel

    def read_tick_with_clip(self) -> tuple[SharedCpuBatchFrame, dict[str, float]] | None:
        """Read zero-copy stacked NV12 tick with per-camera clip timestamps."""
        tick = self._sdk.read_tick()
        if tick is None:
            return None
        idx = self._batch_idx
        self._batch_idx += 1
        clip_t: dict[str, float] = {}
        for cid in self._cam_ids:
            fps = max(1e-3, self._fps_by_cam[cid])
            t_raw = float(idx) / fps
            dur = self._dur_by_cam[cid]
            clip_t[cid] = (t_raw % dur) if dur > 1e-3 else t_raw
        return tick, clip_t

    def read_batch(self) -> tuple[dict[str, np.ndarray], dict[str, float]] | None:
        """Read synchronized BGR batch `(frames_by_cam, clip_t_by_cam)`."""
        res = self.read_tick_with_clip()
        if res is None:
            return None
        tick, clip_t = res
        bgrs = tick.extract_bgr(out_buffers=self._bgr_scratch)
        frames = {cid: bgrs[i].copy() for i, cid in enumerate(self._cam_ids)}
        return frames, clip_t

    def close(self) -> None:
        """Close the stacked FFmpeg CPU pipeline."""
        self._sdk.close()
