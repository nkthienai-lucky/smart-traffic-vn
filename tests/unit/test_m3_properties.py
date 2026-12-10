"""Hypothesis property-based tests for M3 warp invariants, VN grammar, and voter lock."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.lpr.grammar import (
    VN_OCR_ALPHABET,
    correct_plate_with_grammar,
    is_valid_vn_plate,
)
from traffic_vn.lpr.rectify import warp_plate_4corner
from traffic_vn.lpr.voting import TemporalPlateVoter
from traffic_vn.schemas import TemporalVotingConfig


@given(
    x0=st.floats(min_value=10.0, max_value=70.0),
    y0=st.floats(min_value=10.0, max_value=70.0),
    w=st.floats(min_value=24.0, max_value=120.0),
    h=st.floats(min_value=24.0, max_value=90.0),
    dx=st.floats(min_value=-5.0, max_value=12.0),
    plate_cls=st.sampled_from(["LpD", "LpV"]),
)
@settings(max_examples=30, deadline=None)
def test_warp_plate_4corner_always_emits_valid_160x40_canvas(
    x0: float, y0: float, w: float, h: float, dx: float, plate_cls: str
) -> None:
    canvas = np.full((240, 320, 3), 120, dtype=np.uint8)
    quad = [
        (x0, y0),
        (x0 + w, y0 + 2.0),
        (x0 + w + dx, y0 + h),
        (x0 + dx, y0 + h - 2.0),
    ]
    warped = warp_plate_4corner(canvas, quad, plate_cls)  # type: ignore[arg-type]
    assert warped.shape == (40, 160, 3)
    assert warped.dtype == np.uint8

    # Collinear zero-area quad must raise CV_LPR_001
    collinear = [(x0, y0), (x0 + 30.0, y0), (x0 + 60.0, y0), (x0 + 10.0, y0)]
    with pytest.raises(AppError) as err:
        warp_plate_4corner(canvas, collinear, "LpD")
    assert err.value.code == ErrorCode.CV_LPR_001


@given(
    prov=st.sampled_from(["29", "30", "51", "59", "60", "72"]),
    series=st.sampled_from(["A", "H", "K", "Y1", "MĐ1", "TĐ"]),
    digits=st.from_regex(r"[0-9]{5}", fullmatch=True),
    raw_noise=st.text(alphabet="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZĐ- ", max_size=12),
)
@settings(max_examples=40, deadline=None)
def test_grammar_idempotent_and_alphabet_safe(
    prov: str, series: str, digits: str, raw_noise: str
) -> None:
    valid_plate = f"{prov}{series}{digits}"
    assert is_valid_vn_plate(valid_plate)
    out1, ok1 = correct_plate_with_grammar(valid_plate)
    out2, ok2 = correct_plate_with_grammar(out1)
    assert ok1 and ok2
    assert out1 == valid_plate
    assert out2 == valid_plate

    corr_noise, ok_noise = correct_plate_with_grammar(raw_noise)
    assert all(ch in VN_OCR_ALPHABET for ch in corr_noise)
    if ok_noise:
        assert is_valid_vn_plate(corr_noise)


@given(
    n_post=st.integers(min_value=1, max_value=5),
    noise_plate=st.sampled_from(["51K99999", "29A11111", "72C54321"]),
)
@settings(max_examples=20, deadline=None)
def test_temporal_voter_monotonic_lock_invariance(n_post: int, noise_plate: str) -> None:
    cfg = TemporalVotingConfig(min_valid_votes=3, min_lock_weight=1.5, consensus_min=0.65)
    voter = TemporalPlateVoter(cfg)
    probs = np.full((8, len(VN_OCR_ALPHABET)), 0.002, dtype=np.float32)
    for idx, ch in enumerate("30H12345"):
        probs[idx, VN_OCR_ALPHABET.index(ch)] = 0.90

    for _ in range(3):
        st_lock = voter.add_observation(
            7,
            raw_text="30H12345",
            corrected_text="30H12345",
            char_probs=probs,
            quality_weight=0.80,
            is_valid_vn_regex=True,
        )
    assert st_lock.locked
    assert st_lock.status == "CONFIRMED"

    n_probs = np.full((len(noise_plate), len(VN_OCR_ALPHABET)), 0.002, dtype=np.float32)
    for idx, ch in enumerate(noise_plate):
        n_probs[idx, VN_OCR_ALPHABET.index(ch)] = 0.99
    for _ in range(n_post):
        st_after = voter.add_observation(
            7,
            raw_text=noise_plate,
            corrected_text=noise_plate,
            char_probs=n_probs,
            quality_weight=1.0,
            is_valid_vn_regex=True,
        )
        assert st_after.plate_text == "30H12345"
        assert st_after.locked
