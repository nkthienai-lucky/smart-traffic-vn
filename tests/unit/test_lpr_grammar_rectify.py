"""Unit tests for VN plate grammar, CTC collapse, 4-corner warp, and 2-line split."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.lpr.ctc_decode import ctc_greedy_decode_with_probs
from traffic_vn.lpr.grammar import (
    VN_OCR_ALPHABET,
    correct_plate_with_grammar,
    is_valid_vn_plate,
    normalize_plate_text,
)
from traffic_vn.lpr.rectify import (
    compute_plate_quality,
    find_2line_split_row,
    preprocess_lpr_crop,
    split_and_concat_2line,
    validate_and_order_corners,
    warp_plate_4corner,
)


def test_normalize_and_vn_plate_patterns() -> None:
    assert normalize_plate_text(" 30h-123.45 ") == "30H12345"
    assert normalize_plate_text("60m\u00d01-01657") == "60MĐ101657"
    assert is_valid_vn_plate("30H12345")
    assert is_valid_vn_plate("59Y173281")
    assert is_valid_vn_plate("60MĐ101657")
    assert is_valid_vn_plate("50TĐ03010")
    assert not is_valid_vn_plate("INVALID123")


def test_grammar_position_confusion_correction_with_and_without_probs() -> None:
    # Digit-slot confusions: O->0, B->8, S->5; letter-slot confusion: 8->B
    corrected, ok = correct_plate_with_grammar("3OH12B4S")
    assert ok
    assert corrected == "30H12845"

    # With char_probs favoring D->Đ on length-10 electric plate 60MD101657 -> 60MĐ101657
    raw = "60MD101657"
    probs = np.full((len(raw), len(VN_OCR_ALPHABET)), 1e-4, dtype=np.float32)
    for idx, ch in enumerate(raw):
        probs[idx, VN_OCR_ALPHABET.index(ch)] = 0.80
    probs[3, VN_OCR_ALPHABET.index("Đ")] = 0.70
    corr_e, ok_e = correct_plate_with_grammar(raw, char_probs=probs)
    assert ok_e
    assert corr_e == "60MĐ101657"

    bad_text, bad_ok = correct_plate_with_grammar("ZZ")
    assert not bad_ok
    assert bad_text == "ZZ"


def test_ctc_greedy_decode_with_probs() -> None:
    # T=12 timesteps, 38 classes (0=blank, 1..37=VN_OCR_ALPHABET)
    logits = np.full((1, 12, 1 + len(VN_OCR_ALPHABET)), -8.0, dtype=np.float32)
    # Emit "30H1": [3, 3, 0, 0, 0(blank), 0, H, H, blank, 1, 1, blank]
    idx_3 = 1 + VN_OCR_ALPHABET.index("3")
    idx_0 = 1 + VN_OCR_ALPHABET.index("0")
    idx_h = 1 + VN_OCR_ALPHABET.index("H")
    idx_1 = 1 + VN_OCR_ALPHABET.index("1")
    seq = [idx_3, idx_3, idx_0, 0, idx_h, idx_h, 0, idx_1, idx_1, 0, 0, 0]
    for t, cls_i in enumerate(seq):
        logits[0, t, cls_i] = 6.0

    text, probs, conf = ctc_greedy_decode_with_probs(logits)
    assert text == "30H1"
    assert probs.shape == (4, len(VN_OCR_ALPHABET))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert conf > 0.95

    blank_logits = np.full((1, 10, 1 + len(VN_OCR_ALPHABET)), -8.0, dtype=np.float32)
    blank_logits[0, :, 0] = 6.0
    empty_text, empty_probs, empty_conf = ctc_greedy_decode_with_probs(blank_logits)
    assert empty_text == ""
    assert empty_probs.shape == (0, len(VN_OCR_ALPHABET))
    assert empty_conf == 0.0


def test_validate_corners_cw_and_cv_lpr_001_errors() -> None:
    # Counter-clockwise corners rotated/reversed -> normalized to CW [TL, TR, BR, BL]
    ccw_corners = [(40.0, 60.0), (42.0, 138.0), (180.0, 140.0), (175.0, 58.0)]
    ordered = validate_and_order_corners(ccw_corners, (300, 200))
    assert ordered[0][0] < ordered[1][0] and ordered[0][1] < ordered[3][1]

    # Self-intersecting bowtie must raise CV_LPR_001
    bowtie = [(20.0, 20.0), (120.0, 120.0), (120.0, 20.0), (20.0, 120.0)]
    with pytest.raises(AppError) as err_bow:
        validate_and_order_corners(bowtie, (200, 200))
    assert err_bow.value.code == ErrorCode.CV_LPR_001

    # Tiny area < min_area_px must raise CV_LPR_001
    tiny = [(10.0, 10.0), (16.0, 10.0), (16.0, 14.0), (10.0, 14.0)]
    with pytest.raises(AppError) as err_tiny:
        validate_and_order_corners(tiny, (200, 200))
    assert err_tiny.value.code == ErrorCode.CV_LPR_001


def test_find_2line_split_row_avoids_text_bands_and_warps_cleanly() -> None:
    # White background with dark characters in rows 8..28 and 42..64, clean white gap at rows 29..41
    plate = np.full((72, 96, 3), 245, dtype=np.uint8)
    cv2.putText(plate, "59X1", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)
    cv2.putText(plate, "23456", (6, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2)

    row = find_2line_split_row(plate)
    assert int(0.42 * 72) <= row <= int(0.58 * 72)
    joined = split_and_concat_2line(plate, out_wh=(160, 40))
    assert joined.shape == (40, 160, 3)

    # Full 4-corner warp for both LpD and LpV
    canvas = np.full((240, 320, 3), 128, dtype=np.uint8)
    quad = [(60.0, 80.0), (200.0, 72.0), (210.0, 170.0), (52.0, 178.0)]
    out_lpd = warp_plate_4corner(canvas, quad, "LpD", out_wh=(160, 40))
    out_lpv = warp_plate_4corner(canvas, quad, "LpV", out_wh=(160, 40))
    assert out_lpd.shape == (40, 160, 3)
    assert out_lpv.shape == (40, 160, 3)

    # Raw baseline vs split_2line for static crop
    assert preprocess_lpr_crop(plate, 2, mode="raw_resize").shape == (40, 160, 3)
    assert (
        compute_plate_quality(plate, 0.9, ((0.0, 0.0), (96.0, 0.0), (96.0, 72.0), (0.0, 72.0)))
        > 0.4
    )
