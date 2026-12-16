"""Unit tests for the beam-vs-greedy clip A/B runner (no models, no video)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import eval.bench_ocr_decoder_clips as bench
from traffic_vn.schemas import EdgeProfileConfig, TrackPlateState


def _manifest(tmp_path: Path) -> Path:
    items = []
    for clip_id, split in (
        ("vid1908_img0578_val_01", "val"),
        ("vid1908_img0577_test_01", "test"),
        ("vid1908_100801_train_01", "train"),
    ):
        items.append(
            {
                "clip_id": clip_id,
                "source_folder": "VID_1908",
                "source_file_id": "x",
                "source_filename": "x.mp4",
                "session_id": "s_" + clip_id,
                "split": split,
                "start_sec": 0.0,
                "duration_sec": 1.0,
                "fps": 30.0,
                "width": 64,
                "height": 64,
                "sha256": "0" * 64,
            }
        )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


def _fake_runner(calls: list[tuple[str, str, str, bool]]) -> Any:
    def run(
        profile: EdgeProfileConfig, source: Any, *, store: Any, max_frames: int | None, **_: Any
    ) -> dict[str, Any]:
        calls.append(
            (Path(source).stem, profile.ocr_decoder, profile.camera_config_path, profile.async_lpr)
        )
        plates = ["30A12345", "51F67890"] if profile.ocr_decoder == "beam" else ["30A12345"]
        states = {
            i: TrackPlateState.model_construct(
                track_id=i,
                status="CONFIRMED",
                plate_text=text,
                consensus=1.0,
                vote_count=3,
                locked=True,
                flip_count=0,
            )
            for i, text in enumerate(plates)
        }
        store.upsert_confirmed_plates("cam", states, frame_idx=1)
        return {
            "frames": 10,
            "effective_fps": 50.0,
            "latency_p95_ms": 25.0,
            "lpr_summary": {"confirmed_tracks": len(plates), "single_frame_reads": 7},
        }

    return run


def test_runs_every_heldout_clip_with_both_decoders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str, str, bool]] = []
    monkeypatch.setattr(bench, "run_edge_pipeline_on_source", _fake_runner(calls))
    out = tmp_path / "ab.json"
    argv = [
        "--profile",
        "configs/edge_nano_gpu.yaml",
        "--clips-manifest",
        str(_manifest(tmp_path)),
        "--repeats",
        "2",
        "--sync-lpr",
        "--out-json",
        str(out),
    ]
    assert bench.main(argv) == 0

    assert len(calls) == 2 * 2 * 2
    assert {c[0] for c in calls} == {"vid1908_img0578_val_01", "vid1908_img0577_test_01"}
    assert all(
        cam == f"configs/cameras/{'_'.join(c.split('_')[:2])}.yaml" for c, _, cam, _ in calls
    )
    assert not any(async_lpr for *_, async_lpr in calls)
    # decoder order flips between repeats so neither always runs on a warm cache
    assert [c[1] for c in calls[:4]] == ["beam", "greedy", "greedy", "beam"]

    report = json.loads(out.read_text())
    clip = report["clips"]["vid1908_img0578_val_01"]
    assert len(clip["runs"]) == 4
    assert clip["plate_agreement"] == [
        {"repeat": r, "beam": 2, "greedy": 1, "in_both": 1} for r in (0, 1)
    ]
    assert "30A12345" not in out.read_text(), "plate strings must not be written to the artifact"


def test_refuses_to_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "ab.json"
    out.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        bench.main(["--out-json", str(out)])
    assert out.read_text() == "{}"
