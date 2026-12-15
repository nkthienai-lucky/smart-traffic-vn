"""Thin SDK re-export for Zero-Copy NVDEC -> CUDA DLPack multi-stream ingest."""

from __future__ import annotations

from cv_edge_sdk.ingest.nvdec_zero_copy import (
    ZeroCopyNvdecMultiSource,
    is_zero_copy_nvdec_available,
)

is_pynvvideocodec_available = is_zero_copy_nvdec_available

__all__ = [
    "ZeroCopyNvdecMultiSource",
    "is_pynvvideocodec_available",
    "is_zero_copy_nvdec_available",
]
