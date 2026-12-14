"""Contract tests using real ZIP and real MP4/FFmpeg fixtures for Kaggle & Drive ingest."""

from __future__ import annotations

import base64
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from traffic_vn.data_centric.drive_ingest import probe_video, resolve_gdrive_bin, slice_clip
from traffic_vn.data_centric.kaggle_ingest import (
    resolve_kaggle_auth_header,
    safe_extract_zip,
    validate_kaggle_slug,
)
from traffic_vn.errors import AppError, ErrorCode


def test_kaggle_allowlist_and_auth_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert validate_kaggle_slug("duydieunguyen/licenseplates") == "duydieunguyen/licenseplates"
    assert (
        validate_kaggle_slug("wirqhuy/vietnamese-license-plate-ocr")
        == "wirqhuy/vietnamese-license-plate-ocr"
    )
    with pytest.raises(AppError) as slug_err:
        validate_kaggle_slug("nqa112/vietnam-traffic-vehicles")
    assert slug_err.value.code == ErrorCode.CV_DATA_001

    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    tok_file = tmp_path / "access_token"
    tok_file.write_text("KGAT_test_token_123\n", encoding="utf-8")
    assert resolve_kaggle_auth_header(access_token_path=tok_file) == "Bearer KGAT_test_token_123"

    kjson = tmp_path / "kaggle.json"
    kjson.write_text(json.dumps({"username": "alice", "key": "secret123"}), encoding="utf-8")
    missing_tok = tmp_path / "nonexistent_token"
    header = resolve_kaggle_auth_header(access_token_path=missing_tok, kaggle_json_path=kjson)
    expected_b64 = base64.b64encode(b"alice:secret123").decode("ascii")
    assert header == f"Basic {expected_b64}"


def test_real_zip_blocks_zip_slip_and_extracts_valid_archive(tmp_path: Path) -> None:
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../evil.txt", "pwned")

    dest = tmp_path / "out"
    with pytest.raises(AppError) as zip_err:
        safe_extract_zip(evil_zip, dest)
    assert zip_err.value.code == ErrorCode.CV_DATA_001
    assert not (tmp_path / "evil.txt").exists()

    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("sub/hello.txt", "ok")
    extracted = safe_extract_zip(good_zip, dest)
    assert len(extracted) == 1
    assert (dest / "sub" / "hello.txt").read_text(encoding="utf-8") == "ok"


def test_real_mp4_probe_and_clip_slice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Missing gdrive -> CV_INGEST_001
    monkeypatch.setenv("GDRIVE_BIN", str(tmp_path / "missing_gdrive"))
    with pytest.raises(AppError) as gdrive_err:
        resolve_gdrive_bin()
    assert gdrive_err.value.code == ErrorCode.CV_INGEST_001

    # Generate a real 30-frame 1.0s MP4 via OpenCV
    src_mp4 = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(
        str(src_mp4),
        cv2.VideoWriter.fourcc("m", "p", "4", "v"),
        15.0,
        (160, 120),
    )
    assert writer.isOpened()
    for i in range(30):
        frame = np.full((120, 160, 3), (i * 7) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    info = probe_video(src_mp4)
    assert info.width == 160
    assert info.height == 120
    assert info.avg_fps == pytest.approx(15.0, abs=0.5)

    out_clip = tmp_path / "sliced.mp4"
    manifest_item = slice_clip(
        src_mp4,
        out_clip,
        clip_id="test_clip_01",
        source_folder="VID_TEST",
        source_file_id="file_123",
        session_id="sess_1",
        split="val",
        start_sec=0.0,
        duration_sec=1.0,
    )
    assert out_clip.is_file()
    assert manifest_item.width == 160
    assert manifest_item.height == 120
    assert len(manifest_item.sha256) == 64
