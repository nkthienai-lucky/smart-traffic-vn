"""Regression unit tests for Milestone M13 Wave 2 LPR upgrades."""

from __future__ import annotations

import io
import threading
from typing import Any, cast

import cv2
import numpy as np

from traffic_vn.logging_utils import get_logger
from traffic_vn.lpr.async_worker import AsyncLprWorker
from traffic_vn.lpr.ctc_decode import (
    ctc_beam_decode_with_grammar,
    ctc_greedy_decode_with_probs,
    ctc_prefix_beam_search,
)
from traffic_vn.lpr.grammar import (
    VN_OCR_ALPHABET,
    correct_plate_with_grammar,
    is_valid_vn_plate,
)
from traffic_vn.lpr.grammar import normalize_plate_text as grammar_normalize_plate_text
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector
from traffic_vn.lpr.ocr_onnx_adapter import OnnxPlateOcr
from traffic_vn.lpr.pipeline import LprCascade
from traffic_vn.lpr.rectify import find_2line_split_row, split_and_concat_2line
from traffic_vn.lpr.trigger import LazyLprTrigger
from traffic_vn.lpr.voting import TemporalPlateVoter
from traffic_vn.mtmc.ocr_fusion import normalize_plate_text as fusion_normalize_plate_text
from traffic_vn.schemas import (
    LprTriggerConfig,
    OcrReadResult,
    TemporalVotingConfig,
    TrackPlateState,
    TrackState,
)


class _MockOcrRunner:
    """Deterministic TensorRunner returning caller-supplied logits."""

    backend_name = "mock_cpu"
    input_name = "images"
    output_name = "logits"
    input_shape = (1, 3, 40, 160)
    output_shape = (1, 40, 1 + len(VN_OCR_ALPHABET))
    param_count = 500_000

    def __init__(self, logits: np.ndarray) -> None:
        self._logits = logits

    def infer(self, batch: np.ndarray) -> np.ndarray:
        del batch
        return self._logits


def _probs_for(text: str, p_main: float = 0.90) -> np.ndarray:
    arr = np.full(
        (len(text), len(VN_OCR_ALPHABET)),
        (1.0 - p_main) / float(len(VN_OCR_ALPHABET) - 1),
        dtype=np.float32,
    )
    for i, ch in enumerate(text):
        arr[i, VN_OCR_ALPHABET.index(ch)] = p_main
    return arr


def _make_track(
    tid: int,
    xyxy: tuple[float, float, float, float] = (400.0, 350.0, 560.0, 560.0),
    class_id: int = 1,
    frame_idx: int = 0,
) -> TrackState:
    return TrackState(
        track_id=tid,
        frame_idx=frame_idx,
        ts_ms=frame_idx * 33,
        xyxy=xyxy,
        conf=0.90,
        class_id=class_id,  # type: ignore[arg-type]
        age_frames=5,
        time_since_update=0,
    )


def test_non_finite_logits_never_crash_ctc_or_ocr_adapter() -> None:
    num_classes = 1 + len(VN_OCR_ALPHABET)
    logits = np.full((1, 24, num_classes), -8.0, dtype=np.float32)
    logits[0, :, 0] = 5.0
    logits[0, 2, :] = np.nan
    logits[0, 4, 1 + VN_OCR_ALPHABET.index("3")] = np.inf
    logits[0, 6, 1 + VN_OCR_ALPHABET.index("0")] = -np.inf
    logits[0, 8, 1 + VN_OCR_ALPHABET.index("H")] = np.nan

    g_text, g_probs, g_conf = ctc_greedy_decode_with_probs(logits)
    assert np.isfinite(g_probs).all()
    assert np.isfinite(g_conf)
    assert 0.0 <= g_conf <= 1.0
    assert isinstance(g_text, str)

    beams = ctc_prefix_beam_search(logits, beam_width=5)
    assert len(beams) >= 1
    for b_text, b_lp, b_probs in beams:
        assert isinstance(b_text, str)
        assert np.isfinite(b_lp)
        assert np.isfinite(b_probs).all()

    for use_beam in (False, True):
        ocr = OnnxPlateOcr(
            runner=_MockOcrRunner(logits),
            use_beam_search=use_beam,
            beam_width=5,
        )
        res, probs = ocr.predict_with_probs(np.full((40, 160, 3), 128, dtype=np.uint8))
        assert isinstance(res, OcrReadResult)
        assert np.isfinite(res.conf)
        assert 0.0 <= res.conf <= 1.0
        assert np.isfinite(probs).all()


def test_ctc_prefix_beam_search_and_grammar_rescore_beat_greedy() -> None:
    # True plate: "30H1234" (7 chars). At timestep 18, blank slightly edges out '4' in greedy
    # (emitting invalid 6-char "30H123"), while beam search retains "30H1234" and grammar picks it.
    num_classes = 1 + len(VN_OCR_ALPHABET)
    logits = np.full((1, 40, num_classes), -9.0, dtype=np.float32)
    logits[0, :, 0] = 6.0

    prefix = "30H123"
    t = 1
    for ch in prefix:
        idx = 1 + VN_OCR_ALPHABET.index(ch)
        logits[0, t, 0] = -8.0
        logits[0, t, idx] = 7.0
        t += 3

    # Ambiguous final digit '4': blank=3.05 vs '4'=2.95 at step t -> greedy drops '4'.
    idx_4 = 1 + VN_OCR_ALPHABET.index("4")
    logits[0, t, 0] = 3.05
    logits[0, t, idx_4] = 2.95

    greedy_text, greedy_probs, _ = ctc_greedy_decode_with_probs(logits)
    greedy_corr, greedy_ok = correct_plate_with_grammar(greedy_text, char_probs=greedy_probs)
    assert greedy_text == "30H123"
    assert not greedy_ok
    assert greedy_corr == "30H123"

    raw_b, corr_b, probs_b, conf_b, ok_b = ctc_beam_decode_with_grammar(logits, beam_width=10)
    assert ok_b
    assert raw_b == "30H1234"
    assert corr_b == "30H1234"
    assert probs_b.shape == (7, len(VN_OCR_ALPHABET))
    assert np.allclose(probs_b.sum(axis=1), 1.0, atol=1e-5)
    assert 0.0 < conf_b <= 1.0

    ocr_beam = OnnxPlateOcr(
        runner=_MockOcrRunner(logits),
        use_beam_search=True,
        beam_width=10,
    )
    res_beam = ocr_beam.predict(np.full((40, 160, 3), 200, dtype=np.uint8))
    assert res_beam.is_valid_vn_regex
    assert res_beam.corrected_text == "30H1234"

    ocr_greedy = OnnxPlateOcr(
        runner=_MockOcrRunner(logits),
        use_beam_search=False,
    )
    res_greedy = ocr_greedy.predict(np.full((40, 160, 3), 200, dtype=np.uint8))
    assert not res_greedy.is_valid_vn_regex


def test_find_2line_split_row_polarity_invariant_white_blue_and_red() -> None:
    palettes = [
        ("white", (245, 245, 245), (20, 20, 20)),
        ("blue", (185, 75, 25), (245, 245, 245)),
        ("red", (25, 25, 180), (245, 245, 245)),
    ]
    for name, bg_bgr, fg_bgr in palettes:
        plate = np.full((72, 96, 3), bg_bgr, dtype=np.uint8)
        # Top text occupies rows ~8..27, bottom text ~43..63, leaving gap at rows 29..41.
        cv2.putText(plate, "80A", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, fg_bgr, 2)
        cv2.putText(plate, "12345", (8, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.72, fg_bgr, 2)
        row = find_2line_split_row(plate)
        assert 28 <= row <= 42, f"{name} plate split row {row} cut into text band"
        joined = split_and_concat_2line(plate, out_wh=(160, 40))
        assert joined.shape == (40, 160, 3)


def test_grammar_upgrades_and_shared_normalization() -> None:
    # 1. role=='L' prob fallback recovers digit confusion '3' -> 'H' and invalid letter 'O' -> 'D'
    probs_3 = _probs_for("30312345", p_main=0.60)
    probs_3[2, VN_OCR_ALPHABET.index("H")] = 0.30
    corr3, ok3 = correct_plate_with_grammar("30312345", char_probs=probs_3)
    assert ok3 and corr3 == "30H12345"

    probs_o = _probs_for("30O12345", p_main=0.60)
    probs_o[2, VN_OCR_ALPHABET.index("D")] = 0.28
    corro, oko = correct_plate_with_grammar("30O12345", char_probs=probs_o)
    assert oko and corro == "30D12345"

    # 2. Length-11 diplomatic plates
    assert is_valid_vn_plate("80NG1234567")
    corr_dip, ok_dip = correct_plate_with_grammar("8ONG1234567")
    assert ok_dip and corr_dip == "80NG1234567"

    # 3. Province code validation (11..99 excluding unassigned) + civil series excluding I,O,Q,W,J
    for bad_prov in ("00A12345", "01A12345", "10A12345", "13A12345", "42A12345", "87A12345"):
        assert not is_valid_vn_plate(bad_prov), bad_prov
    for bad_letter in ("30I12345", "30O12345", "30Q12345", "30W12345", "30J12345", "59AI12345"):
        assert not is_valid_vn_plate(bad_letter), bad_letter
    assert is_valid_vn_plate("11A12345")
    assert is_valid_vn_plate("80QT12345")
    assert is_valid_vn_plate("QT1234")
    assert is_valid_vn_plate("BT5581")

    # 4. Shared normalize_plate_text in mtmc.ocr_fusion
    assert fusion_normalize_plate_text is grammar_normalize_plate_text
    assert fusion_normalize_plate_text("60m\u00d01-01657") == "60MĐ101657"


def test_temporal_voter_per_char_consensus_and_tie_rejection() -> None:
    cfg = TemporalVotingConfig(min_valid_votes=3, min_lock_weight=1.5, consensus_min=0.65)
    voter = TemporalPlateVoter(cfg)

    # 3 noisy reads each differing by 1 char from "30H12345" (0 exact matches!) -> must confirm!
    noisy_reads = ("30H12346", "30H12845", "30B12345")
    state = None
    for txt in noisy_reads:
        p = _probs_for(txt, p_main=0.52)
        # Give true chars strong second-best mass so posterior aligns cleanly with "30H12345"
        for pos, true_ch in enumerate("30H12345"):
            if txt[pos] != true_ch:
                p[pos, VN_OCR_ALPHABET.index(true_ch)] = 0.45
        state = voter.add_observation(
            1,
            raw_text=txt,
            corrected_text=txt,
            char_probs=p,
            quality_weight=0.80,
            is_valid_vn_regex=True,
            count_attempt=True,
        )
    assert state is not None
    assert state.status == "CONFIRMED"
    assert state.locked
    assert state.plate_text == "30H12345"

    # Exact 50/50 weighted tie across 3 reads (0.40 + 0.50 vs 0.90) must stay PENDING
    tie_voter = TemporalPlateVoter(cfg)
    for txt, wt in (("30H12345", 0.40), ("30H12346", 0.90), ("30H12345", 0.50)):
        tie_state = tie_voter.add_observation(
            2,
            raw_text=txt,
            corrected_text=txt,
            char_probs=_probs_for(txt, p_main=0.90),
            quality_weight=wt,
            is_valid_vn_regex=True,
        )
    assert tie_state.status == "PENDING"
    assert not tie_state.locked

    # 2-vs-2 equal-weight tie (with min_valid_votes=4) must stay PENDING
    tie_voter4 = TemporalPlateVoter(
        TemporalVotingConfig(min_valid_votes=4, min_lock_weight=1.5, consensus_min=0.65)
    )
    for txt in ("30H12345", "30H12346", "30H12345", "30H12346"):
        tie4_state = tie_voter4.add_observation(
            4,
            raw_text=txt,
            corrected_text=txt,
            char_probs=_probs_for(txt, p_main=0.90),
            quality_weight=0.80,
            is_valid_vn_regex=True,
        )
    assert tie4_state.status == "PENDING"
    assert not tie4_state.locked

    # 3 completely distinct plates must stay PENDING
    diff_voter = TemporalPlateVoter(cfg)
    for txt in ("30H12345", "51K98765", "29A44444"):
        diff_state = diff_voter.add_observation(
            3,
            raw_text=txt,
            corrected_text=txt,
            char_probs=_probs_for(txt, p_main=0.90),
            quality_weight=0.80,
            is_valid_vn_regex=True,
        )
    assert diff_state.status == "PENDING"
    assert not diff_state.locked


def test_trigger_last_seen_eviction_and_cascade_attempt_sync() -> None:
    trigger = LazyLprTrigger(LprTriggerConfig(min_crop_sharpness=0.0))
    # Track 99 is outside ROI (y2_norm < 0.40) so it enters _last_seen but never _attempts
    outside_roi = _make_track(99, xyxy=(400.0, 50.0, 520.0, 200.0), frame_idx=0)
    sel = trigger.select_candidates([outside_roi], {}, (1280, 720), frame_idx=0)
    assert sel == []
    assert 99 in trigger._last_seen
    assert 99 not in trigger._attempts

    trigger.prune_stale_tracks(set(), frame_idx=5, grace_frames=10)
    assert 99 in trigger._last_seen  # still within grace
    trigger.prune_stale_tracks(set(), frame_idx=11, grace_frames=10)
    assert 99 not in trigger._last_seen  # evicted past grace!

    class _DummyLpd:
        def predict(self, img: np.ndarray) -> list[Any]:
            del img
            return []

    class _DummyOcr:
        def predict_with_probs(self, img: np.ndarray) -> tuple[OcrReadResult, np.ndarray]:
            del img
            raise AssertionError("not called")

    buf = io.StringIO()
    logger = get_logger("sync_test", stream=buf)
    cascade = LprCascade(
        cast(OnnxLpdPoseDetector, _DummyLpd()),
        cast(OnnxPlateOcr, _DummyOcr()),
        trigger_cfg=LprTriggerConfig(max_lpr_attempts=4),
        voting_cfg=TemporalVotingConfig(max_lpr_attempts=9),
        cam_id="cam_sync",
        logger=logger,
    )
    assert cascade._trigger._cfg.max_lpr_attempts == 4
    assert cascade._voter._cfg.max_lpr_attempts == 4
    assert "Mismatched max_lpr_attempts" in buf.getvalue()


class _CopySpyFrame:
    """Lightweight frame proxy counting `.copy()` calls for zero-redundant-copy assertions."""

    def __init__(self, shape: tuple[int, ...], counter: list[int]) -> None:
        self._arr = np.zeros(shape, dtype=np.uint8)
        self.shape = self._arr.shape
        self.copy_calls = counter

    def copy(self) -> np.ndarray:
        self.copy_calls.append(1)
        return self._arr.copy()


def test_async_lpr_worker_coalesces_pending_frame_without_redundant_copies() -> None:
    started = threading.Event()
    release = threading.Event()

    class _BlockingCascade:
        def __init__(self) -> None:
            self.processed: list[int] = []

        def has_eligible_candidates(
            self,
            tracks: list[TrackState],
            frame_wh: tuple[int, int],
            *,
            frame_idx: int,
        ) -> bool:
            del tracks, frame_wh, frame_idx
            return True

        def process_frame(
            self,
            frame_bgr: np.ndarray,
            tracks: list[TrackState],
            *,
            frame_idx: int,
        ) -> dict[int, TrackPlateState]:
            del frame_bgr, tracks
            self.processed.append(frame_idx)
            if frame_idx == 0:
                started.set()
                release.wait(timeout=2.0)
            return {}

    cascade = _BlockingCascade()
    worker = AsyncLprWorker(cast(LprCascade, cascade))
    try:
        counter: list[int] = []
        frame = cast(np.ndarray, _CopySpyFrame((64, 64, 3), counter))
        trk = _make_track(1, xyxy=(10.0, 20.0, 50.0, 60.0), frame_idx=0)

        # Frame 0 starts processing and blocks inside process_frame
        worker.submit(frame, [trk], frame_idx=0)
        assert started.wait(timeout=2.0)

        # Submit 10 burst frames while worker is busy: at most 1 pending frame should copy
        for fi in range(1, 11):
            worker.submit(frame, [trk], frame_idx=fi)

        release.set()
        assert worker.wait_idle(2.0)
        assert worker.last_error is None
        assert len(counter) == 2  # frame 0 + 1 coalesced pending frame (not 11!)
        assert cascade.processed == [0, 1]
    finally:
        release.set()
        worker.close()
