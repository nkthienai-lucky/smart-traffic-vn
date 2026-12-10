"""Pure-NumPy CTC greedy decoding emitting character probability distributions."""

from __future__ import annotations

import numpy as np

from traffic_vn.lpr.grammar import VN_OCR_ALPHABET


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return np.asarray(exp_x / np.sum(exp_x, axis=-1, keepdims=True), dtype=np.float32)


def ctc_greedy_decode_with_probs(logits: np.ndarray) -> tuple[str, np.ndarray, float]:
    """Decode `(T, 38)` or `(1, T, 38)` CTC logits into `(raw_text, char_probs, conf)`.

    Index `0` is the CTC blank token; indices `1..37` map directly to `VN_OCR_ALPHABET`.
    Consecutive duplicate non-blank frames are collapsed into segments, and each emitted
    character receives its segment-averaged renormalized `(37,)` distribution.
    """
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch=1 or 2D logits, got shape {arr.shape}")
        arr = arr[0]
    expected_classes = 1 + len(VN_OCR_ALPHABET)
    if arr.ndim != 2 or arr.shape[1] != expected_classes:
        raise ValueError(f"Expected logits shape (T, {expected_classes}), got {arr.shape}")

    probs = _softmax(arr)
    best_indices = np.argmax(probs, axis=-1).tolist()

    chars: list[str] = []
    seg_probs: list[np.ndarray] = []
    seg_confs: list[float] = []

    t = 0
    num_steps = len(best_indices)
    while t < num_steps:
        idx = int(best_indices[t])
        t_end = t + 1
        while t_end < num_steps and int(best_indices[t_end]) == idx:
            t_end += 1
        if idx > 0:
            char_idx = idx - 1
            chars.append(VN_OCR_ALPHABET[char_idx])
            seg = probs[t:t_end, 1:].mean(axis=0)
            seg_sum = float(seg.sum())
            norm_seg = (
                seg / seg_sum
                if seg_sum > 1e-9
                else np.full(len(VN_OCR_ALPHABET), 1e-9, dtype=np.float32)
            )
            seg_probs.append(norm_seg.astype(np.float32))
            seg_confs.append(float(norm_seg[char_idx]))
        t = t_end

    if not chars:
        return "", np.zeros((0, len(VN_OCR_ALPHABET)), dtype=np.float32), 0.0

    char_matrix = np.stack(seg_probs, axis=0).astype(np.float32)
    mean_conf = float(np.mean(seg_confs))
    return "".join(chars), char_matrix, mean_conf
