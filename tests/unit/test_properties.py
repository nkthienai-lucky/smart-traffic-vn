"""Layer 3 Hypothesis property-based tests for geometry, QA intervals, and secret scrubbing."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from traffic_vn.data_centric.polygon_utils import order_4corners_cw
from traffic_vn.data_centric.qa_gate import verify_clips_manifest
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import scrub_secrets
from traffic_vn.schemas import ClipManifestItem


@settings(max_examples=60)
@given(
    angle_deg=st.floats(min_value=-44.0, max_value=44.0, allow_nan=False, allow_infinity=False),
    w=st.floats(min_value=0.08, max_value=0.45, allow_nan=False, allow_infinity=False),
    h=st.floats(min_value=0.06, max_value=0.35, allow_nan=False, allow_infinity=False),
    shift=st.integers(min_value=0, max_value=3),
    reverse=st.booleans(),
)
def test_property_order_4corners_cw_invariant_under_permutation_and_roll(
    angle_deg: float,
    w: float,
    h: float,
    shift: int,
    reverse: bool,
) -> None:
    base = np.array(
        [
            [-0.5 * w, -0.5 * h],
            [0.5 * w, -0.5 * h],
            [0.5 * w, 0.5 * h],
            [-0.5 * w, 0.5 * h],
        ],
        dtype=np.float64,
    )
    rad = math.radians(angle_deg)
    rot = np.array([[math.cos(rad), math.sin(rad)], [-math.sin(rad), math.cos(rad)]])
    expected = base @ rot + np.array([0.5, 0.5])

    pts = expected[::-1] if reverse else expected.copy()
    pts = np.roll(pts, shift=shift, axis=0)

    ordered = np.asarray(order_4corners_cw(pts), dtype=np.float64)
    for i in range(4):
        v1 = ordered[(i + 1) % 4] - ordered[i]
        v2 = ordered[(i + 2) % 4] - ordered[(i + 1) % 4]
        assert float(v1[0] * v2[1] - v1[1] * v2[0]) > 0.0

    # Same unordered vertex set preserved
    np.testing.assert_allclose(np.sort(ordered, axis=0), np.sort(expected, axis=0), atol=1e-9)


@settings(max_examples=50)
@given(
    start_a=st.floats(min_value=0.0, max_value=2000.0, allow_nan=False, allow_infinity=False),
    dur_a=st.floats(min_value=1.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    start_b=st.floats(min_value=0.0, max_value=2000.0, allow_nan=False, allow_infinity=False),
    dur_b=st.floats(min_value=1.0, max_value=300.0, allow_nan=False, allow_infinity=False),
)
def test_property_qa_gate_catches_every_insufficient_temporal_gap(
    start_a: float,
    dur_a: float,
    start_b: float,
    dur_b: float,
) -> None:
    min_gap = 600.0
    c1 = ClipManifestItem(
        clip_id="c1",
        source_folder="VID_1908",
        source_file_id="same_file",
        source_filename="a.mp4",
        session_id="s1",
        split="train",
        start_sec=start_a,
        duration_sec=dur_a,
        fps=30.0,
        width=640,
        height=360,
        sha256="a" * 64,
    )
    c2 = c1.model_copy(
        update={
            "clip_id": "c2",
            "session_id": "s2",
            "split": "val",
            "start_sec": start_b,
            "duration_sec": dur_b,
        }
    )
    actual_gap = max(start_a, start_b) - min(start_a + dur_a, start_b + dur_b)
    if actual_gap < min_gap:
        with pytest.raises(AppError) as err:
            verify_clips_manifest([c1, c2], min_gap_sec=min_gap)
        assert err.value.code == ErrorCode.CV_DATA_001
    else:
        verify_clips_manifest([c1, c2], min_gap_sec=min_gap)


@settings(max_examples=50)
@given(
    secret=st.text(
        alphabet=st.characters(min_codepoint=48, max_codepoint=122),
        min_size=10,
        max_size=24,
    ).filter(lambda s: s.isalnum()),
)
def test_property_scrub_secrets_never_leaks_tokens_in_nested_payloads(secret: str) -> None:
    kgat = f"KGAT_{secret}"
    basic_tok = f"{secret}===="
    payload: dict[str, Any] = {
        "outer": [
            f"rtsp://user:{secret}@10.0.0.1/live",
            (f"Authorization: Basic {basic_tok}", {f"token={kgat}"}),
        ],
        "exc": RuntimeError(f"failed with {kgat}"),
    }
    dumped = json.dumps(scrub_secrets(payload), default=lambda o: scrub_secrets(str(o)))
    assert kgat not in dumped
    assert f"user:{secret}@" not in dumped
    assert basic_tok not in dumped
