"""True GPU Zero-Copy NVDEC -> CUDA DLPack multi-stream ingest (PyNvVideoCodec 3.0+)."""

from __future__ import annotations

import contextlib
import fcntl
import importlib
import importlib.util
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from traffic_vn.logging_utils import StructuredLogger, get_logger


def is_pynvvideocodec_available() -> bool:
    """Return True when PyNvVideoCodec and PyTorch CUDA are both available."""
    if importlib.util.find_spec("PyNvVideoCodec") is None:
        return False
    if importlib.util.find_spec("torch") is None:
        return False
    try:
        torch = importlib.import_module("torch")
        return bool(torch.cuda.is_available())
    except Exception:
        return False


class ZeroCopyNvdecMultiSource:
    """Decode N streams via NVDEC into CUDA NV12 or RGBP tensors (zero host↔device copies)."""

    is_cuda_zero_copy: bool = True

    def __init__(
        self,
        streams: Sequence[tuple[str, str | Path]],
        *,
        target_width: int = 832,
        target_height: int = 480,
        loop_sources: bool = False,
        device_id: int = 0,
        buffer_size: int = 2,
        use_nv12_native: bool = True,
        logger: StructuredLogger | None = None,
    ) -> None:
        if not streams:
            raise ValueError("ZeroCopyNvdecMultiSource requires at least 1 stream")
        self._logger = logger or get_logger("nvdec_zero_copy")
        self._cam_ids = [str(cid) for cid, _ in streams]
        self._uris = [str(uri) for _, uri in streams]
        self._width = max(64, int(target_width))
        self._height = max(48, int(target_height))
        self._loop_sources = bool(loop_sources)
        self._device_id = int(device_id)
        self._buffer_size = max(2, int(buffer_size))
        self._use_nv12_native = (
            bool(use_nv12_native) and importlib.util.find_spec("triton") is not None
        )

        torch = importlib.import_module("torch")
        nvc = importlib.import_module("PyNvVideoCodec")
        self._torch: Any = torch
        self._F: Any = importlib.import_module("torch.nn.functional")
        self._nvc: Any = nvc

        # Keep PyTorch's CUDA primary context active so all N decoders share one GPU context
        # with TensorRT without per-stream cuCtxCreate VRAM bloat.
        torch.cuda.init()
        torch.cuda.set_device(self._device_id)
        _ = torch.zeros(1, device=f"cuda:{self._device_id}")

        self._closed = False
        self._decoders: list[Any] = []
        self._fps_by_cam: dict[str, float] = {}
        self._dur_by_cam: dict[str, float] = {}
        self._src_wh: list[tuple[int, int]] = []
        try:
            for cid, uri in zip(self._cam_ids, self._uris, strict=True):
                dec = self._open_decoder(uri)
                md = dec.get_stream_metadata()
                raw_fps = float(getattr(md, "average_fps", 0.0) or 0.0)
                fps = raw_fps if 1.0 <= raw_fps <= 120.0 else 30.0
                n_frames = int(getattr(md, "num_frames", 0) or 0)
                dur = float(getattr(md, "duration", 0.0) or 0.0)
                if dur <= 1e-3 and n_frames > 1:
                    dur = float(n_frames) / fps
                mw = int(getattr(md, "width", self._width) or self._width)
                mh = int(getattr(md, "height", self._height) or self._height)
                self._decoders.append(dec)
                self._fps_by_cam[cid] = fps
                self._dur_by_cam[cid] = dur
                self._src_wh.append((mw, mh))
        except Exception:
            self.close()
            raise

        self._cam_frame_idx: list[int] = [0] * len(self._cam_ids)
        self._decode_stream: Any = torch.cuda.Stream(device=self._device_id)
        self._ready_event: Any = torch.cuda.Event()
        self._has_ready_event = False

    def _open_decoder(self, uri: str) -> Any:
        color_type = (
            self._nvc.OutputColorType.NATIVE
            if self._use_nv12_native
            else self._nvc.OutputColorType.RGBP
        )
        lock_path = Path(tempfile.gettempdir()) / f"traffic_vn_nvdec_init_{os.getuid()}.lock"
        with open(lock_path, "a", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                return self._nvc.ThreadedDecoder(
                    uri,
                    buffer_size=self._buffer_size,
                    gpu_id=self._device_id,
                    use_device_memory=True,
                    output_color_type=color_type,
                )
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    @property
    def width_by_cam(self) -> dict[str, tuple[int, int]]:
        return {cid: (self._width, self._height) for cid in self._cam_ids}

    @property
    def fps_by_cam(self) -> dict[str, float]:
        return dict(self._fps_by_cam)

    @property
    def last_ready_event(self) -> Any | None:
        return self._ready_event if self._has_ready_event else None

    def read_batch(
        self,
        *,
        clone_cids: set[str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, float]] | None:
        """Read next synchronized multi-camera batch `(cuda_rgbp_by_cam, clip_t_by_cam)`."""
        if self._closed:
            return None
        torch = self._torch
        F = self._F
        frames: dict[str, Any] = {}
        clip_t: dict[str, float] = {}

        with torch.cuda.stream(self._decode_stream):
            for cam_i, (cid, uri, dec) in enumerate(
                zip(self._cam_ids, self._uris, self._decoders, strict=True)
            ):
                frs = dec.get_batch_frames(1)
                if not frs:
                    if not self._loop_sources:
                        return None
                    self._cam_frame_idx[cam_i] = 0
                    try:
                        dec.reconfigure_decoder(uri, start_frame=0)
                        frs = dec.get_batch_frames(1)
                    except Exception:
                        frs = []
                    if not frs:
                        with contextlib.suppress(Exception):
                            dec.end()
                        dec = self._open_decoder(uri)
                        self._decoders[cam_i] = dec
                        frs = dec.get_batch_frames(1)
                    if not frs:
                        return None

                if clone_cids is not None and cid not in clone_cids:
                    frames[cid] = None
                else:
                    raw_t = torch.from_dlpack(frs[0])
                    if raw_t.ndim == 2:
                        exp_h = (self._height * 3) // 2
                        if int(raw_t.shape[0]) == exp_h and int(raw_t.shape[1]) == self._width:
                            # Clone 600KB NV12 surface out of PyNvVideoCodec's conversion slot.
                            out_t = raw_t.clone()
                        else:
                            from traffic_vn.runtime.nv12_triton import nv12_to_rgb_chw

                            rgb_f = nv12_to_rgb_chw(raw_t, scale=1.0, dtype=torch.float32)
                            out_t = (
                                F.interpolate(
                                    rgb_f.unsqueeze(0),
                                    size=(self._height, self._width),
                                    mode="bilinear",
                                    align_corners=False,
                                )
                                .squeeze(0)
                                .clamp(0.0, 255.0)
                                .to(dtype=torch.uint8)
                            )
                    elif raw_t.ndim == 3 and raw_t.shape[0] == 3:
                        _, h_cur, w_cur = (
                            int(raw_t.shape[0]),
                            int(raw_t.shape[1]),
                            int(raw_t.shape[2]),
                        )
                        if w_cur != self._width or h_cur != self._height:
                            out_t = (
                                F.interpolate(
                                    raw_t.unsqueeze(0).to(dtype=torch.float32),
                                    size=(self._height, self._width),
                                    mode="bilinear",
                                    align_corners=False,
                                )
                                .squeeze(0)
                                .to(dtype=torch.uint8)
                            )
                        else:
                            # Clone out of decoder's reused conversion surface so subsequent ticks
                            # or async Re-ID consumers never observe buffer aliasing.
                            out_t = raw_t.clone()
                    else:
                        out_t = raw_t.clone()
                    frames[cid] = out_t

                fps = max(1.0, self._fps_by_cam[cid])
                cam_fi = self._cam_frame_idx[cam_i]
                self._cam_frame_idx[cam_i] = cam_fi + 1
                clip_t[cid] = float(cam_fi) / fps

            # Record event on decode stream so TRT/ReID wait GPU-side without legacy stream 0.
            self._ready_event.record(self._decode_stream)
            self._has_ready_event = True
        return frames, clip_t

    def close(self) -> None:
        """Stop all NVDEC ThreadedDecoder workers cleanly."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        for dec in self._decoders:
            with contextlib.suppress(Exception):
                dec.end()
        self._decoders.clear()
