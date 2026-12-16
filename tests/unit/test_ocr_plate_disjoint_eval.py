"""Unit tests for the plate-disjoint option of the static OCR evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import eval.bench_m3_lpr as bench
from traffic_vn.schemas import OcrReadResult


def test_plate_disjoint_split_is_by_normalized_plate_string() -> None:
    train = ["30A12345", "51F67890"]
    val = ["30A12345", "29B11111", "51F67890", "29B11111", "43C22222"]
    seen, disjoint = bench.split_val_indices_by_plate(train, val)
    assert seen == [0, 2]
    assert disjoint == [1, 3, 4]


def _write_fixture(root: Path) -> None:
    rows = [
        ("train", "30A12345"),
        ("val", "30A12345"),
        ("val", "29B11111"),
        ("val", "43C22222"),
        ("val", "51F67890"),
    ]
    manifest = []
    for i, (split, text) in enumerate(rows):
        rel = f"images/{split}/{i}.png"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        height = 32 if i != 3 else 12
        cv2.imwrite(str(root / rel), np.full((height, 96, 3), i, dtype=np.uint8))
        manifest.append(
            {
                "image_relpath": rel,
                "split": split,
                "plate_text_raw": text,
                "plate_text_norm": text,
                "is_valid_vn_regex": True,
                "estimated_lines": 1,
                "aspect_ratio": 3.0,
                "sha256": f"{i:064x}",
                "phash16": "0",
                "dhash16": "0",
            }
        )
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class _FakeLpd:
    def __init__(self, *_: Any, **__: Any) -> None:
        pass

    def warmup(self, _: int) -> None:
        pass

    def predict(self, _: np.ndarray) -> list[Any]:
        return []


class _FakeOcr:
    # image fill value -> prediction. Row 1 (seen) and row 2 are right, rows 3 and 4 are wrong.
    answers = {0: "", 1: "30A12345", 2: "29B11111", 3: "43C2222", 4: "XX"}

    def __init__(self, *_: Any, use_beam_search: bool = True, **__: Any) -> None:
        self.use_beam_search = use_beam_search

    def warmup(self, _: int) -> None:
        pass

    def predict(self, img: np.ndarray) -> OcrReadResult:
        text = self.answers[int(img[0, 0, 0])]
        return OcrReadResult(
            raw_text=text,
            corrected_text=text,
            conf=0.9,
            is_valid_vn_regex=len(text) == 8,
            char_probs_shape=(len(text), 37),
        )


@pytest.fixture
def _fake_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench, "OnnxLpdPoseDetector", _FakeLpd)
    monkeypatch.setattr(bench, "OnnxPlateOcr", _FakeOcr)
    monkeypatch.setattr(bench, "rectify_lpr_crop_with_lpd", lambda bgr, _: (bgr, False))


@pytest.mark.usefixtures("_fake_models")
def test_static_ocr_eval_reports_each_plate_subset(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    report = bench.evaluate_ocr_static(
        tmp_path,
        ocr_onnx=Path("ocr.onnx"),
        lpd_onnx=Path("lpd.onnx"),
        providers=["CPUExecutionProvider"],
        plate_disjoint=True,
    )
    subsets = report["decoders"]["beam"]["subsets"]
    assert subsets["all"]["samples"] == 4
    assert subsets["all"]["exact_match"] == 0.5
    assert subsets["plate_seen_in_train"]["samples"] == 1
    assert subsets["plate_seen_in_train"]["exact_match"] == 1.0
    assert subsets["plate_disjoint"]["samples"] == 3
    assert subsets["plate_disjoint"]["exact_match"] == round(1 / 3, 4)
    # row 3 is 12 px tall, so the H>=20 slice of the disjoint subset drops it
    assert subsets["plate_disjoint_h20"]["samples"] == 2
    assert subsets["plate_disjoint_h20"]["exact_match"] == 0.5


@pytest.mark.usefixtures("_fake_models")
def test_static_ocr_eval_without_option_reports_only_the_full_split(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    report = bench.evaluate_ocr_static(
        tmp_path,
        ocr_onnx=Path("ocr.onnx"),
        lpd_onnx=Path("lpd.onnx"),
        providers=["CPUExecutionProvider"],
        plate_disjoint=False,
    )
    assert set(report["decoders"]["beam"]["subsets"]) == {"all", "all_h20"}


@pytest.mark.usefixtures("_fake_models")
def test_cli_refuses_to_overwrite_an_existing_artifact(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    out = tmp_path / "out.json"
    argv = ["--lpr-dir", str(tmp_path), "--ocr-static-out", str(out), "--plate-disjoint"]
    assert bench.main(argv) == 0
    assert "plate_disjoint" in json.loads(out.read_text())["decoders"]["beam"]["subsets"]
    with pytest.raises(SystemExit):
        bench.main(argv)


class _DecoderAwareOcr(_FakeOcr):
    def predict(self, img: np.ndarray) -> OcrReadResult:
        res = super().predict(img)
        # greedy additionally misses row 2, so the paired counts are not symmetric
        if not self.use_beam_search and int(img[0, 0, 0]) == 2:
            return res.model_copy(update={"corrected_text": "29B1111", "is_valid_vn_regex": False})
        return res


@pytest.mark.usefixtures("_fake_models")
def test_static_ocr_eval_compares_decoders_on_the_same_crops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bench, "OnnxPlateOcr", _DecoderAwareOcr)
    _write_fixture(tmp_path)
    report = bench.evaluate_ocr_static(
        tmp_path,
        ocr_onnx=Path("ocr.onnx"),
        lpd_onnx=Path("lpd.onnx"),
        providers=["CPUExecutionProvider"],
        plate_disjoint=False,
        decoders=("beam", "greedy"),
    )
    beam, greedy = report["decoders"]["beam"], report["decoders"]["greedy"]
    assert beam["subsets"]["all"]["exact_match"] == 0.5
    assert greedy["subsets"]["all"]["exact_match"] == 0.25
    for dec in (beam, greedy):
        assert dec["predict_latency_ms"]["samples"] == 4
        assert 0.0 <= dec["predict_latency_ms"]["p50"] <= dec["predict_latency_ms"]["p95"]
    assert report["paired"] == {
        "decoders": ["beam", "greedy"],
        "samples": 4,
        "same_prediction": 3,
        "both_correct": 1,
        "only_first_correct": 1,
        "only_second_correct": 0,
        "neither_correct": 2,
    }


@pytest.mark.usefixtures("_fake_models")
def test_cli_rejects_unknown_decoder(tmp_path: Path) -> None:
    argv = ["--ocr-static-out", str(tmp_path / "o.json"), "--ocr-decoders", "viterbi"]
    with pytest.raises(SystemExit):
        bench.main(argv)
    assert not (tmp_path / "o.json").exists()
