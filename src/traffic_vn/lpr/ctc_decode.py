"""Pure-NumPy CTC greedy and prefix beam search decoding with grammar rescoring."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from traffic_vn.lpr.grammar import VN_OCR_ALPHABET, correct_plate_with_grammar

_CHAR_TO_IDX: dict[str, int] = {ch: i for i, ch in enumerate(VN_OCR_ALPHABET)}


def _validate_ctc_logits(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch=1 or 2D logits, got shape {arr.shape}")
        arr = arr[0]
    expected_classes = 1 + len(VN_OCR_ALPHABET)
    if arr.ndim != 2 or arr.shape[1] != expected_classes:
        raise ValueError(f"Expected logits shape (T, {expected_classes}), got {arr.shape}")
    return np.asarray(np.nan_to_num(arr, nan=0.0, posinf=50.0, neginf=-50.0), dtype=np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    denom = np.sum(exp_x, axis=-1, keepdims=True)
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    return np.asarray(exp_x / safe_denom, dtype=np.float32)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    arr64 = np.asarray(logits, dtype=np.float64)
    shifted = arr64 - np.max(arr64, axis=-1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return np.asarray(shifted - log_sum_exp, dtype=np.float64)


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _normalize_char_segments(segs: tuple[np.ndarray, ...]) -> np.ndarray:
    num_chars = len(VN_OCR_ALPHABET)
    if not segs:
        return np.zeros((0, num_chars), dtype=np.float32)
    mat = np.stack(segs, axis=0).astype(np.float32)
    row_sums = mat.sum(axis=1, keepdims=True)
    uniform = np.full((1, num_chars), 1.0 / float(num_chars), dtype=np.float32)
    norm = np.where(row_sums > 1e-9, mat / np.maximum(row_sums, 1e-9), uniform)
    return np.asarray(norm, dtype=np.float32)


def _mean_char_conf(text: str, char_probs: np.ndarray) -> float:
    if not text or char_probs.shape[0] != len(text):
        return 0.0
    confs = [
        float(char_probs[i, _CHAR_TO_IDX[ch]]) for i, ch in enumerate(text) if ch in _CHAR_TO_IDX
    ]
    if not confs:
        return 0.0
    mean_val = float(np.mean(confs))
    return float(np.clip(mean_val, 0.0, 1.0)) if math.isfinite(mean_val) else 0.0


def ctc_greedy_decode_with_probs(logits: np.ndarray) -> tuple[str, np.ndarray, float]:
    """Decode `(T, 38)` or `(1, T, 38)` CTC logits into `(raw_text, char_probs, conf)`.

    Index `0` is the CTC blank token; indices `1..37` map directly to `VN_OCR_ALPHABET`.
    Consecutive duplicate non-blank frames are collapsed into segments, and each emitted
    character receives its segment-averaged renormalized `(37,)` distribution.
    """
    arr = _validate_ctc_logits(logits)
    if arr.shape[0] == 0:
        return "", np.zeros((0, len(VN_OCR_ALPHABET)), dtype=np.float32), 0.0

    probs = _softmax(arr)
    best_indices = np.argmax(probs, axis=-1).tolist()

    chars: list[str] = []
    seg_probs: list[np.ndarray] = []
    seg_confs: list[float] = []

    t = 0
    num_steps = len(best_indices)
    num_chars = len(VN_OCR_ALPHABET)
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
                else np.full(num_chars, 1.0 / float(num_chars), dtype=np.float32)
            )
            seg_probs.append(norm_seg.astype(np.float32))
            seg_confs.append(float(norm_seg[char_idx]))
        t = t_end

    if not chars:
        return "", np.zeros((0, num_chars), dtype=np.float32), 0.0

    char_matrix = np.stack(seg_probs, axis=0).astype(np.float32)
    raw_mean = float(np.mean(seg_confs))
    mean_conf = float(np.clip(raw_mean, 0.0, 1.0)) if math.isfinite(raw_mean) else 0.0
    return "".join(chars), char_matrix, mean_conf


@dataclass(slots=True)
class _BeamEntry:
    p_b: float = -math.inf
    p_nb: float = -math.inf
    best_score: float = -math.inf
    segs: tuple[np.ndarray, ...] = ()


def ctc_prefix_beam_search(
    logits: np.ndarray,
    *,
    beam_width: int = 10,
    blank_idx: int = 0,
    top_k_per_step: int | None = None,
) -> list[tuple[str, float, np.ndarray]]:
    """Decode `(T, 38)` or `(1, T, 38)` CTC logits via log-space prefix beam search.

    Returns up to `beam_width` beams sorted descending by total log-probability as
    `(text, log_prob, char_probs)` where `char_probs` has shape `(len(text), 37)`.
    """
    arr = _validate_ctc_logits(logits)
    num_steps, num_classes = arr.shape
    if not (0 <= blank_idx < num_classes):
        raise ValueError(f"blank_idx {blank_idx} out of range for {num_classes} classes")

    width = max(1, int(beam_width))
    if num_steps == 0:
        return [("", 0.0, np.zeros((0, len(VN_OCR_ALPHABET)), dtype=np.float32))]

    log_probs = _log_softmax(arr)
    probs = _softmax(arr)
    non_blank_classes = [c for c in range(num_classes) if c != blank_idx]

    beam: dict[str, _BeamEntry] = {"": _BeamEntry(p_b=0.0, p_nb=-math.inf, best_score=0.0, segs=())}

    for t in range(num_steps):
        lp_t = log_probs[t]
        p_t_chars = np.asarray(
            np.concatenate([probs[t, :blank_idx], probs[t, blank_idx + 1 :]]), dtype=np.float32
        )

        if top_k_per_step is not None and 0 < top_k_per_step < len(non_blank_classes):
            step_classes = [
                int(c)
                for c in sorted(non_blank_classes, key=lambda idx: float(lp_t[idx]), reverse=True)[
                    :top_k_per_step
                ]
            ]
        else:
            step_classes = non_blank_classes

        next_beam: dict[str, _BeamEntry] = {}

        def _get_entry(key: str, store: dict[str, _BeamEntry] = next_beam) -> _BeamEntry:
            entry = store.get(key)
            if entry is None:
                entry = _BeamEntry()
                store[key] = entry
            return entry

        lp_blank = float(lp_t[blank_idx])
        for prefix, state in beam.items():
            p_total = _logaddexp(state.p_b, state.p_nb)
            if not math.isfinite(p_total):
                continue

            # Blank extension keeps the prefix unchanged.
            nb_same = _get_entry(prefix)
            cand_b = p_total + lp_blank
            nb_same.p_b = _logaddexp(nb_same.p_b, cand_b)
            if cand_b > nb_same.best_score:
                nb_same.best_score = cand_b
                nb_same.segs = state.segs

            last_ch = prefix[-1] if prefix else None
            for cls_idx in step_classes:
                char_idx = cls_idx - 1 if cls_idx > blank_idx else cls_idx
                ch = VN_OCR_ALPHABET[char_idx]
                lp_c = float(lp_t[cls_idx])

                if ch == last_ch:
                    # Stay at `prefix` from non-blank state (collapse duplicate frames).
                    if state.p_nb > -math.inf and state.segs:
                        cand_stay = state.p_nb + lp_c
                        nb_stay = _get_entry(prefix)
                        nb_stay.p_nb = _logaddexp(nb_stay.p_nb, cand_stay)
                        if cand_stay > nb_stay.best_score:
                            nb_stay.best_score = cand_stay
                            nb_stay.segs = state.segs[:-1] + (state.segs[-1] + p_t_chars,)

                    # Extend to `prefix + ch` only via blank transition.
                    if state.p_b > -math.inf:
                        ext_prefix = prefix + ch
                        cand_ext = state.p_b + lp_c
                        nb_ext = _get_entry(ext_prefix)
                        nb_ext.p_nb = _logaddexp(nb_ext.p_nb, cand_ext)
                        if cand_ext > nb_ext.best_score:
                            nb_ext.best_score = cand_ext
                            nb_ext.segs = state.segs + (p_t_chars,)
                else:
                    ext_prefix = prefix + ch
                    cand_ext = p_total + lp_c
                    nb_ext = _get_entry(ext_prefix)
                    nb_ext.p_nb = _logaddexp(nb_ext.p_nb, cand_ext)
                    if cand_ext > nb_ext.best_score:
                        nb_ext.best_score = cand_ext
                        nb_ext.segs = state.segs + (p_t_chars,)

        ranked = sorted(
            next_beam.items(),
            key=lambda kv: _logaddexp(kv[1].p_b, kv[1].p_nb),
            reverse=True,
        )
        beam = dict(ranked[:width])

    results: list[tuple[str, float, np.ndarray]] = []
    for text, st in beam.items():
        total_lp = _logaddexp(st.p_b, st.p_nb)
        safe_lp = float(total_lp) if math.isfinite(total_lp) else -1e6
        char_mat = _normalize_char_segments(st.segs)
        results.append((text, safe_lp, char_mat))
    results.sort(key=lambda item: item[1], reverse=True)
    return results


def ctc_beam_decode_with_grammar(
    logits: np.ndarray,
    *,
    beam_width: int = 10,
    grammar_bonus: float = 2.0,
) -> tuple[str, str, np.ndarray, float, bool]:
    """Decode logits with CTC prefix beam search and re-score top beams via VN grammar.

    Returns `(raw_text, corrected_text, char_probs, mean_conf, is_valid_vn_regex)` for
    the highest-scoring grammar-valid candidate (or top raw beam if none are valid).
    """
    beams = ctc_prefix_beam_search(logits, beam_width=beam_width)
    if not beams:
        return "", "", np.zeros((0, len(VN_OCR_ALPHABET)), dtype=np.float32), 0.0, False

    best_rank: tuple[int, float] | None = None
    best_payload: tuple[str, str, np.ndarray, float, bool] | None = None

    for raw_text, log_prob, char_probs in beams:
        corrected_text, is_valid = correct_plate_with_grammar(raw_text, char_probs=char_probs)
        mean_conf = _mean_char_conf(raw_text, char_probs)
        edits = sum(1 for a, b in zip(raw_text, corrected_text, strict=False) if a != b) + abs(
            len(raw_text) - len(corrected_text)
        )
        score = float(log_prob) + (float(grammar_bonus) if is_valid else 0.0) - 0.25 * float(edits)
        rank = (1 if is_valid else 0, score)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_payload = (raw_text, corrected_text, char_probs, mean_conf, is_valid)

    assert best_payload is not None
    return best_payload
