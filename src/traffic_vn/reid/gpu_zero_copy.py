"""Thin SDK re-export for 100% GPU Zero-Copy Re-ID crop extraction and descriptors."""

from __future__ import annotations

from cv_edge_sdk.reid.gpu_zero_copy import extract_reid_batch_gpu

__all__ = ["extract_reid_batch_gpu"]
