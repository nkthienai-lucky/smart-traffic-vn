"""Vectorized Hamming-distance helpers for perceptual hashes (pHash/dHash)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hex_hashes_to_uint8(hex_hashes: Sequence[str], *, num_bytes: int | None = None) -> np.ndarray:
    """Convert hex hash strings into an (N, B) uint8 array, zero-padding if shorter."""
    if not hex_hashes:
        width = num_bytes if num_bytes is not None else 8
        return np.empty((0, width), dtype=np.uint8)

    max_len = max(len(h) for h in hex_hashes)
    if max_len % 2 != 0:
        max_len += 1
    target_bytes = num_bytes if num_bytes is not None else max(1, max_len // 2)
    target_hex = target_bytes * 2

    rows = [
        np.frombuffer(bytes.fromhex(h.zfill(target_hex)[-target_hex:]), dtype=np.uint8)
        for h in hex_hashes
    ]
    return np.stack(rows, axis=0)


def pairwise_hamming_pairs(
    hashes_a: np.ndarray,
    max_dist: int,
    *,
    chunk_size: int = 256,
) -> list[tuple[int, int]]:
    """Return all (i, j) with i < j whose Hamming distance <= max_dist."""
    n = len(hashes_a)
    if n < 2:
        return []
    pairs: list[tuple[int, int]] = []
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        block = hashes_a[start:end, None, :] ^ hashes_a[None, start:, :]
        dists = _POPCOUNT_LUT[block].sum(axis=2)
        rows, cols = np.where(dists <= max_dist)
        for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
            i = start + r
            j = start + c
            if i < j:
                pairs.append((i, j))
    return pairs


def cross_hamming_match(
    query_hashes: np.ndarray,
    ref_hashes: np.ndarray,
    max_dist: int,
    *,
    chunk_size: int = 256,
) -> int | None:
    """Return first index in query_hashes within Hamming distance <= max_dist of any ref hash."""
    if len(query_hashes) == 0 or len(ref_hashes) == 0:
        return None
    for start in range(0, len(query_hashes), chunk_size):
        end = min(len(query_hashes), start + chunk_size)
        block = query_hashes[start:end, None, :] ^ ref_hashes[None, :, :]
        dists = _POPCOUNT_LUT[block].sum(axis=2)
        hits = np.where(np.any(dists <= max_dist, axis=1))[0]
        if len(hits) > 0:
            return int(start + hits[0])
    return None
