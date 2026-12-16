"""Unit tests for the end-to-end plate labeling pack and its scorer. All data is synthetic."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import eval.bench_lpr_e2e as bench
import eval.prepare_lpr_e2e_pack as pack
from traffic_vn.schemas import TrackPlateState, TrackState


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def _fixture(tmp_path: Path, gt: dict[int, str], pred: dict[int, tuple[str, str]]) -> Path:
    _write_csv(
        tmp_path / "labels.csv",
        ["clip_id", "track_id", "vehicle_crop", "plate_crop", "gt_plate"],
        [["clip_a", str(t), "", "", v] for t, v in gt.items()],
    )
    _write_csv(
        tmp_path / "predictions.csv",
        ["clip_id", "track_id", "lpr_status", "pred_plate"],
        [["clip_a", str(t), s, p] for t, (s, p) in pred.items()],
    )
    return tmp_path / "labels.csv"


_GT = {
    1: "51F-123.45",  # confirmed, correct after normalization
    2: "30A12345",  # confirmed, wrong string
    3: "29B11111",  # seen by LPR, never confirmed
    4: "43C22222",  # LPR never triggered
    5: "61D33333",  # confirmed, correct
    6: "UNREADABLE",  # confirmed, but no human reference
    7: "NO_PLATE",  # confirmed on something without a plate: false positive
    8: "NO_PLATE",  # correctly left alone
}
_PRED = {
    1: ("CONFIRMED", "51F12345"),
    2: ("CONFIRMED", "30A12346"),
    3: ("UNCONFIRMED", ""),
    4: ("NONE", ""),
    5: ("CONFIRMED", "61D33333"),
    6: ("CONFIRMED", "77E44444"),
    7: ("CONFIRMED", "88F55555"),
    8: ("PENDING", ""),
}


@pytest.mark.parametrize(
    ("k", "n", "low", "high"),
    [
        (8, 10, 0.4902, 0.9433),
        (0, 10, 0.0, 0.2775),
        (10, 10, 0.7225, 1.0),
        (50, 100, 0.4038, 0.5962),
    ],
)
def test_wilson_interval_matches_reference_values(k: int, n: int, low: float, high: float) -> None:
    lo, hi = bench.wilson_interval(k, n)
    assert lo == pytest.approx(low, abs=5e-4)
    assert hi == pytest.approx(high, abs=5e-4)


def test_scores_synthetic_fixture(tmp_path: Path) -> None:
    report = bench.score(_fixture(tmp_path, _GT, _PRED), tmp_path / "predictions.csv")
    assert report["rows"] == {
        "total": 8,
        "readable": 5,
        "unreadable": 1,
        "no_plate": 2,
        "unlabeled": 0,
    }
    m = report["overall"]
    assert (m["track_recall"]["k"], m["track_recall"]["n"]) == (3, 5)
    assert (m["precision"]["k"], m["precision"]["n"]) == (2, 4)
    assert (m["exact_match"]["k"], m["exact_match"]["n"]) == (2, 5)
    assert m["exact_match"]["value"] == 0.4
    lo, hi = m["exact_match"]["ci95"]
    assert lo < 0.4 < hi
    assert m["confirmed_on_unreadable"] == 1
    assert report["per_clip"]["clip_a"] == m


def test_empty_denominator_is_null_not_zero(tmp_path: Path) -> None:
    labels = _fixture(tmp_path, {1: "UNREADABLE"}, {1: ("NONE", "")})
    m = bench.score(labels, tmp_path / "predictions.csv")["overall"]
    assert m["precision"] == {"k": 0, "n": 0, "value": None, "ci95": None}


def test_unlabeled_rows_block_scoring_unless_explicitly_allowed(tmp_path: Path) -> None:
    labels = _fixture(tmp_path, {**_GT, 4: ""}, _PRED)
    with pytest.raises(ValueError, match="1 row.* no gt_plate"):
        bench.score(labels, tmp_path / "predictions.csv")
    report = bench.score(labels, tmp_path / "predictions.csv", allow_partial=True)
    assert report["rows"]["unlabeled"] == 1
    assert report["partial"] is True


@pytest.mark.parametrize("bad", ["???", "illegible", "51F_12345!"])
def test_malformed_labels_are_rejected(tmp_path: Path, bad: str) -> None:
    labels = _fixture(tmp_path, {**_GT, 1: bad}, _PRED)
    with pytest.raises(ValueError, match="clip_a.*track 1"):
        bench.score(labels, tmp_path / "predictions.csv")


def test_label_and_prediction_rows_must_match(tmp_path: Path) -> None:
    labels = _fixture(tmp_path, _GT, {t: v for t, v in _PRED.items() if t != 3})
    with pytest.raises(ValueError, match="do not cover the same tracks"):
        bench.score(labels, tmp_path / "predictions.csv")


def test_cli_writes_report_and_refuses_to_overwrite(tmp_path: Path) -> None:
    labels = _fixture(tmp_path, _GT, _PRED)
    out = tmp_path / "report.json"
    argv = ["--labels", str(labels), "--out-json", str(out)]
    assert bench.main(argv) == 0
    saved = json.loads(out.read_text())
    assert saved["overall"]["exact_match"]["k"] == 2
    assert len(saved["labels_sha256"]) == 64
    assert "51F12345" not in out.read_text(), "plate strings must not be written to the report"
    with pytest.raises(SystemExit):
        bench.main(argv)


def _track(tid: int, xyxy: tuple[float, float, float, float], fi: int, cls: int = 1) -> TrackState:
    return TrackState.model_construct(
        track_id=tid,
        xyxy=xyxy,
        conf=0.9,
        class_id=cls,
        frame_idx=fi,
        ts_ms=fi * 33,
        time_since_update=0,
    )


def _state(tid: int, status: str, text: str | None) -> TrackPlateState:
    return TrackPlateState.model_construct(track_id=tid, status=status, plate_text=text)


def test_collector_keeps_every_vehicle_track_and_its_best_crop() -> None:
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    col = pack.TrackCollector(min_frames=2)
    person = _track(9, (10, 10, 60, 200), 0, cls=5)
    col.observe(frame, [_track(1, (10, 10, 60, 60), 0), person], {}, 0)
    col.observe(
        frame,
        [_track(1, (10, 10, 210, 200), 1), person, _track(2, (100, 100, 180, 180), 1)],
        {1: _state(1, "CONFIRMED", "51F12345")},
        1,
    )
    col.observe(frame, [_track(1, (10, 10, 90, 90), 2), _track(2, (100, 100, 170, 170), 2)], {}, 2)
    col.observe(frame, [_track(3, (10, 10, 90, 90), 3)], {}, 3)

    tracks = {t.track_id: t for t in col.finalize()}
    assert set(tracks) == {1, 2}, "persons and tracks shorter than min_frames are excluded"
    assert tracks[1].best_frame == 1
    assert tracks[1].crop.shape[:2] == (190, 200)
    assert (tracks[1].lpr_status, tracks[1].pred_plate) == ("CONFIRMED", "51F12345")
    assert (tracks[2].lpr_status, tracks[2].pred_plate) == ("NONE", "")


def test_pack_is_blind_and_never_overwrites_labels(tmp_path: Path) -> None:
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    col = pack.TrackCollector(min_frames=1)
    col.observe(
        frame, [_track(1, (10, 10, 210, 200), 0)], {1: _state(1, "CONFIRMED", "51F12345")}, 0
    )
    out = tmp_path / "pack"
    pack.write_pack(out, {"clip_a": col.finalize()}, meta={"git_sha": "test"}, plate_cropper=None)

    with (out / "labels.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["gt_plate"] for r in rows] == [""]
    assert "51F12345" not in (out / "labels.csv").read_text(encoding="utf-8")
    assert "pred_plate" not in rows[0]
    assert cv2.imread(str(out / rows[0]["vehicle_crop"])) is not None
    with (out / "predictions.csv").open(newline="", encoding="utf-8") as fh:
        assert [r["pred_plate"] for r in csv.DictReader(fh)] == ["51F12345"]

    with pytest.raises(FileExistsError):
        pack.write_pack(out, {"clip_a": col.finalize()}, meta={}, plate_cropper=None)


def _observe_long_correct_and_short_false_track(col: pack.TrackCollector) -> None:
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    confirmed = {1: _state(1, "CONFIRMED", "51F12345"), 2: _state(2, "CONFIRMED", "88F55555")}
    for fi in range(6):
        tracks = [_track(1, (10, 10, 210, 200), fi)]
        if fi < 2:
            tracks.append(_track(2, (100, 100, 180, 180), fi))
        col.observe(frame, tracks, confirmed, fi)


def test_false_plate_confirmed_on_a_short_track_counts_against_precision(tmp_path: Path) -> None:
    col = pack.TrackCollector()
    _observe_long_correct_and_short_false_track(col)
    out = tmp_path / "pack"
    pack.write_pack(out, {"clip_a": col.finalize()}, meta={}, plate_cropper=None)

    with (out / "labels.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["track_id"] for r in rows] == ["1", "2"]
    _write_csv(
        out / "labels.csv",
        list(rows[0]),
        [[*list(r.values())[:-1], {"1": "51F12345", "2": "NO_PLATE"}[r["track_id"]]] for r in rows],
    )
    m = bench.score(out / "labels.csv", out / "predictions.csv")["overall"]
    assert (m["precision"]["k"], m["precision"]["n"]) == (1, 2)


def test_collector_reports_what_it_excluded() -> None:
    col = pack.TrackCollector(min_frames=5)
    _observe_long_correct_and_short_false_track(col)
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    col.observe(
        frame, [_track(7, (10, 10, 60, 200), 6, cls=5)], {9: _state(9, "CONFIRMED", "29B11111")}, 6
    )
    assert [t.track_id for t in col.finalize()] == [1]
    assert col.exclusions() == {
        "short_tracks": 1,
        "short_tracks_confirmed": 1,
        "non_plate_class_tracks": 1,
        "confirmed_without_vehicle_crop": 1,
    }


def test_cli_defaults_to_min_frames_1_and_records_exclusions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "clip_id": "vid1908_img0578_val_01",
                    "source_folder": "VID_1908",
                    "source_file_id": "x",
                    "source_filename": "x.mp4",
                    "session_id": "s",
                    "split": "val",
                    "start_sec": 0.0,
                    "duration_sec": 1.0,
                    "fps": 30.0,
                    "width": 64,
                    "height": 64,
                    "sha256": "0" * 64,
                }
            ]
        ),
        encoding="utf-8",
    )
    seen: list[int] = []

    def fake_collect(*_: object, min_frames: int, max_frames: int | None) -> object:
        seen.append(min_frames)
        col = pack.TrackCollector(min_frames=min_frames)
        _observe_long_correct_and_short_false_track(col)
        return col, lambda _crop: None

    monkeypatch.setattr(pack, "_collect_clip", fake_collect)
    out = tmp_path / "pack"
    assert pack.main(["--clips-manifest", str(manifest), "--out-dir", str(out)]) == 0
    assert seen == [1]
    meta = json.loads((out / "pack_meta.json").read_text(encoding="utf-8"))
    assert meta["min_frames"] == 1
    assert meta["exclusions"] == {
        "vid1908_img0578_val_01": {
            "short_tracks": 0,
            "short_tracks_confirmed": 0,
            "non_plate_class_tracks": 0,
            "confirmed_without_vehicle_crop": 0,
        }
    }


def test_pack_ships_instructions_that_flag_the_plate_crop_as_model_selected(
    tmp_path: Path,
) -> None:
    col = pack.TrackCollector()
    _observe_long_correct_and_short_false_track(col)
    out = tmp_path / "pack"
    pack.write_pack(out, {"clip_a": col.finalize()}, meta={}, plate_cropper=None)
    text = (out / "INSTRUCTIONS.txt").read_text(encoding="utf-8")
    assert "plate_crop" in text and "LPD" in text
    assert "check it against vehicle_crop" in text
