"""Unit tests for LazyLprTrigger and TemporalPlateVoter."""

from __future__ import annotations

import io

import numpy as np

from traffic_vn.logging_utils import get_logger
from traffic_vn.lpr.grammar import VN_OCR_ALPHABET
from traffic_vn.lpr.trigger import LazyLprTrigger
from traffic_vn.lpr.voting import TemporalPlateVoter
from traffic_vn.schemas import LprTriggerConfig, TemporalVotingConfig, TrackState


def _make_probs(text: str, conf: float = 0.90) -> np.ndarray:
    probs = np.full((len(text), len(VN_OCR_ALPHABET)), (1.0 - conf) / 36.0, dtype=np.float32)
    for i, ch in enumerate(text):
        probs[i, VN_OCR_ALPHABET.index(ch)] = conf
    return probs


def _track(
    tid: int,
    cid: int,
    xyxy: tuple[float, float, float, float],
    frame_idx: int = 0,
) -> TrackState:
    return TrackState(
        track_id=tid,
        frame_idx=frame_idx,
        ts_ms=frame_idx * 100,
        xyxy=xyxy,
        conf=0.85,
        class_id=cid,  # type: ignore[arg-type]
        age_frames=5,
        time_since_update=0,
    )


def test_lazy_lpr_trigger_filters_classes_roi_cooldown_and_locked() -> None:
    cfg = LprTriggerConfig(cooldown_frames=4, max_lpr_attempts=3, min_crop_sharpness=0.0)
    trigger = LazyLprTrigger(cfg)
    wh = (1280, 720)

    # Eligible motorbike inside ROI & size; person ignored; distant tiny motorbike ignored
    tracks = [
        _track(1, 0, (400.0, 300.0, 480.0, 450.0), frame_idx=0),  # pass on f=0
        _track(2, 5, (500.0, 300.0, 560.0, 450.0), frame_idx=0),  # person ignored
        _track(3, 0, (600.0, 100.0, 620.0, 140.0), frame_idx=0),  # too high / small
    ]
    sel0 = trigger.select_candidates(tracks, {}, wh, frame_idx=0)
    assert [t.track_id for t in sel0] == [1]

    # Within cooldown (<4 frames) -> skipped
    sel2 = trigger.select_candidates(tracks[:1], {}, wh, frame_idx=2)
    assert sel2 == []

    # After cooldown (frame 4) -> triggered again
    sel4 = trigger.select_candidates(tracks[:1], {}, wh, frame_idx=4)
    assert [t.track_id for t in sel4] == [1]

    # Locked state stops triggering immediately
    voter = TemporalPlateVoter()
    for _ in range(3):
        state = voter.add_observation(
            1,
            raw_text="59Y173281",
            corrected_text="59Y173281",
            char_probs=_make_probs("59Y173281"),
            quality_weight=0.85,
            is_valid_vn_regex=True,
        )
    assert state.locked
    sel10 = trigger.select_candidates(tracks[:1], {1: state}, wh, frame_idx=10)
    assert sel10 == []
    assert trigger.call_reduction_rate > 0.5


def test_temporal_voter_locks_and_emits_cv_lpr_002_on_exhaustion() -> None:
    buf = io.StringIO()
    logger = get_logger("voter_test", stream=buf)
    cfg = TemporalVotingConfig(
        min_valid_votes=3,
        min_lock_weight=1.5,
        consensus_min=0.65,
        max_lpr_attempts=4,
    )
    voter = TemporalPlateVoter(cfg, logger=logger)

    # First read noisy invalid, second & third valid -> still PENDING
    s1 = voter.add_observation(
        10,
        raw_text="3OH12B45",
        corrected_text="30H12845",
        char_probs=_make_probs("30H12845"),
        quality_weight=0.70,
        is_valid_vn_regex=True,
        count_attempt=True,
    )
    assert s1.status == "PENDING"
    assert s1.plate_text == "30H12845"

    voter.add_observation(
        10,
        raw_text="30H12845",
        corrected_text="30H12845",
        char_probs=_make_probs("30H12845"),
        quality_weight=0.80,
        is_valid_vn_regex=True,
        count_attempt=True,
    )
    s3 = voter.add_observation(
        10,
        raw_text="30H12845",
        corrected_text="30H12845",
        char_probs=_make_probs("30H12845"),
        quality_weight=0.85,
        is_valid_vn_regex=True,
        count_attempt=True,
    )
    assert s3.status == "CONFIRMED"
    assert s3.locked

    # Injecting bad read after lock must NEVER mutate confirmed plate
    s4 = voter.add_observation(
        10,
        raw_text="51G99999",
        corrected_text="51G99999",
        char_probs=_make_probs("51G99999"),
        quality_weight=1.0,
        is_valid_vn_regex=True,
        count_attempt=True,
    )
    assert s4.plate_text == "30H12845"
    assert s4.locked

    # Track 20 disappears temporarily (< stale_grace_frames=60) -> preserved cleanly
    voter.record_attempt(20, cam_id="cam_test", frame_id=12)
    assert voter.prune_stale_tracks({10}, cam_id="cam_test", frame_id=15) == []
    assert voter.get_state(20) is not None

    # Past stale_grace_frames (> 60 frames) -> pruned and CV_LPR_002 logged cleanly
    pruned = voter.prune_stale_tracks({10}, cam_id="cam_test", frame_id=75)
    assert len(pruned) == 1
    assert pruned[0].track_id == 20
    assert pruned[0].status == "UNCONFIRMED"
    assert pruned[0].plate_text is None
    assert "CV_LPR_002" in buf.getvalue()
