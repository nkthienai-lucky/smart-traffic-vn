"""Unit & real-fixture tests for M2 public Drive HTTP ingest, HardCaseMiner, and QA gate."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

import cv2
import gdown
import numpy as np
import pytest

from traffic_vn.data_centric.drive_ingest import download_drive_file
from traffic_vn.data_centric.fetch_datasets import _upsert_clip_manifest
from traffic_vn.data_centric.hard_case_miner import mine_hard_cases
from traffic_vn.data_centric.qa_gate import verify_vehicle_ft_dataset
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.schemas import ClipManifestItem, Detection, MinerConfig


class _DummyDetector:
    model_name = "dummy"
    param_count = 100
    backend = "dummy"

    def warmup(self, iters: int = 1) -> None:
        return None

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        mean_val = float(np.mean(frame_bgr))
        offset = (mean_val % 20.0) * 1.5
        return [
            Detection(
                xyxy=(40.0 + offset, 40.0, 80.0 + offset, 90.0),
                conf=0.40,  # low_conf in [0.25, 0.55)
                class_id=0,
                class_name="motorbike",
            ),
            Detection(
                xyxy=(50.0 + offset, 42.0, 90.0 + offset, 92.0),
                conf=0.42,  # overlapping dense motorbike
                class_id=0,
                class_name="motorbike",
            ),
        ]

    def predict_batch(self, frames_bgr: Sequence[np.ndarray]) -> list[list[Detection]]:
        return [self.predict(f) for f in frames_bgr]


def test_download_drive_auto_fallback_on_gdown_none_and_rate_limit_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gdown, "download", lambda **kwargs: None)
    slept: list[float] = []
    calls = 0

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        if cmd and Path(cmd[0]).name == "ffprobe":
            probe_json = json.dumps(
                {
                    "streams": [
                        {
                            "codec_type": "video",
                            "width": 160,
                            "height": 120,
                            "r_frame_rate": "15/1",
                        }
                    ],
                    "format": {"duration": "2.0"},
                }
            )
            return subprocess.CompletedProcess(cmd, 0, probe_json, "")
        calls += 1
        out_path = Path(cmd[cmd.index("--out") + 1])
        if calls == 1:
            return subprocess.CompletedProcess(cmd, 1, "", "Error 403: RATE_LIMIT_EXCEEDED")
        out_path.write_bytes(b"ftypmp42-video-bytes")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    dest = tmp_path / "clip.mp4"
    res = download_drive_file(
        "file_abc",
        dest,
        gdrive_bin="gdrive",
        download_mode="auto",
        sleep_fn=slept.append,
    )
    assert res == dest
    assert dest.read_bytes() == b"ftypmp42-video-bytes"
    assert calls == 2
    assert slept == [65.0]


def test_upsert_clip_manifest_preserves_existing_clips(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    _upsert_clip_manifest(manifest, [{"clip_id": "m1_clip", "split": "val"}])
    merged = _upsert_clip_manifest(manifest, [{"clip_id": "m2_clip", "split": "train"}])
    assert [m["clip_id"] for m in merged] == ["m1_clip", "m2_clip"]


def _write_test_mp4(path: Path, *, num_frames: int = 25, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter.fourcc("m", "p", "4", "v"), 15.0, (160, 120)
    )
    assert writer.isOpened()
    for i in range(num_frames):
        frame = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10 + i * 3, 20), (40 + i * 3, 60), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def test_hard_case_miner_and_verify_vehicle_ft_dataset(tmp_path: Path) -> None:
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    _write_test_mp4(clips_dir / "c_train.mp4", num_frames=25, seed=1)
    _write_test_mp4(clips_dir / "c_val.mp4", num_frames=25, seed=99)

    c_train = ClipManifestItem(
        clip_id="c_train",
        source_folder="VID_2107",
        source_file_id="f_train",
        source_filename="t.mp4",
        session_id="sess_train",
        split="train",
        start_sec=0.0,
        duration_sec=1.6,
        fps=15.0,
        width=160,
        height=120,
        sha256="a" * 64,
    )
    c_val = c_train.model_copy(
        update={
            "clip_id": "c_val",
            "source_file_id": "f_val",
            "session_id": "sess_val",
            "split": "val",
        }
    )
    c_test = c_train.model_copy(
        update={
            "clip_id": "c_test",
            "source_file_id": "f_test",
            "session_id": "sess_test",
            "split": "test",
        }
    )

    out_dir = tmp_path / "vn_vehicle_ft"
    with pytest.raises(AppError) as test_err:
        mine_hard_cases([c_train, c_test], clips_dir, out_dir, _DummyDetector())
    assert test_err.value.code == ErrorCode.CV_DATA_001

    cfg = MinerConfig(
        sample_step=5,
        min_frame_gap=5,
        phash_min_dist=0,
        max_train_frames=3,
        max_val_frames=2,
    )
    mined = mine_hard_cases([c_train, c_val], clips_dir, out_dir, _DummyDetector(), cfg)
    assert len(mined) == 5

    clips_manifest = clips_dir / "manifest.json"
    clips_manifest.write_text(
        json.dumps([c_train.model_dump(), c_val.model_dump(), c_test.model_dump()]),
        encoding="utf-8",
    )
    assert verify_vehicle_ft_dataset(out_dir, clips_manifest=clips_manifest) == 5

    # Corrupt a label with tiny < 8px box -> CV_DATA_001
    first_train = next(m for m in mined if m.split == "train")
    lbl_dir = out_dir / "labels" / "train"
    lbl_dir.mkdir(parents=True)
    (out_dir / "labels" / "val").mkdir(parents=True)
    for m in mined:
        lbl = out_dir / "labels" / m.split / f"{Path(m.image_relpath).stem}.txt"
        lbl.write_text("0 0.5 0.5 0.25 0.30\n", encoding="utf-8")
    tiny_lbl = lbl_dir / f"{Path(first_train.image_relpath).stem}.txt"
    tiny_lbl.write_text("0 0.5 0.5 0.01 0.01\n", encoding="utf-8")
    with pytest.raises(AppError) as tiny_err:
        verify_vehicle_ft_dataset(out_dir, clips_manifest=clips_manifest)
    assert tiny_err.value.code == ErrorCode.CV_DATA_001
