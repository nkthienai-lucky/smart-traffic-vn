"""Regression unit tests for Milestone M14a OCR & Re-ID training/export fixes."""

from __future__ import annotations

import random
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from traffic_vn.data_centric.synth_vn_plates import (
    _format_plate_lines,
    _load_available_fonts,
    _pick_plate_palette,
    generate_synthetic_vn_plates,
)
from traffic_vn.data_centric.train_ocr import (
    _apply_2line_seam_jitter,
    _CachedOcrDataset,
    _seed_ocr_worker,
    compute_cer,
    compute_ema_decay,
    compute_ocr_eval_metrics,
)
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.lpr.grammar import is_valid_vn_plate
from traffic_vn.reid.train_reid import (
    _extract_rkd_teacher_cache,
    _prepare_teacher_batch_nchw,
    extract_session_id,
    is_excluded_rkd_image,
    split_tracklets_cross_session,
)


def test_format_plate_lines_never_mis_splits_car_and_motorbike_plates() -> None:
    rng = np.random.default_rng(77)
    for _ in range(100):
        car_lines = _format_plate_lines("30H12345", two_line=True, rng=rng)
        assert len(car_lines) == 2
        top_clean = car_lines[0].replace("-", "")
        bot_clean = car_lines[1].replace(".", "")
        assert (top_clean, bot_clean) == ("30H", "12345")

        moto_8 = _format_plate_lines("59A12345", two_line=True, rng=rng, is_motorbike=True)
        assert (moto_8[0].replace("-", ""), moto_8[1].replace(".", "")) == ("59A1", "2345")

        moto_9 = _format_plate_lines("59MA12345", two_line=True, rng=rng, is_motorbike=True)
        assert (moto_9[0].replace("-", ""), moto_9[1].replace(".", "")) == ("59MA", "12345")

        mil = _format_plate_lines("TM12345", two_line=True, rng=rng, is_motorbike=False)
        assert (mil[0].replace("-", ""), mil[1].replace(".", "")) == ("TM", "12345")


def test_synth_vn_plates_fonts_military_red_and_presplit_reproducibility() -> None:
    fonts = _load_available_fonts()
    assert len(fonts) >= 2

    rng = np.random.default_rng(9)
    bg_red, fg_white = _pick_plate_palette(rng, is_military=True)
    assert bg_red[0] >= 150 and bg_red[1] <= 60 and bg_red[2] <= 60
    assert min(fg_white) >= 220

    crops_a, labels_a = generate_synthetic_vn_plates(
        20, out_wh=(160, 40), seed=314, degrade_before_split=True
    )
    crops_b, labels_b = generate_synthetic_vn_plates(
        20, out_wh=(160, 40), seed=314, degrade_before_split=True
    )
    assert labels_a == labels_b
    assert len(crops_a) == 20
    for ca, cb, lbl in zip(crops_a, crops_b, labels_a, strict=True):
        assert ca.shape == (40, 160, 3)
        assert ca.dtype == np.uint8
        assert np.array_equal(ca, cb)
        assert is_valid_vn_plate(lbl)


def test_reid_fail_closed_missing_teacher_and_bgr_rgb_and_val_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_teacher = tmp_path / "does_not_exist.onnx"
    with pytest.raises(AppError) as exc_info:
        _extract_rkd_teacher_cache(
            cache_path=tmp_path / "rkd.npz",
            teacher_onnx=missing_teacher,
            use_kd=True,
        )
    assert exc_info.value.code == ErrorCode.CV_MODEL_001

    empty_crops, empty_embs = _extract_rkd_teacher_cache(
        cache_path=tmp_path / "rkd_nokd.npz",
        teacher_onnx=missing_teacher,
        use_kd=False,
    )
    assert empty_crops.shape == (0, 256, 192, 3)
    assert empty_embs.shape == (0, 512)

    # Pure BGR blue pixel (B=255, G=0, R=0) -> RGB (0, 0, 1) after BGR->RGB conversion
    blue_bgr = np.zeros((32, 32, 3), dtype=np.uint8)
    blue_bgr[:, :, 0] = 255
    normed = _prepare_teacher_batch_nchw([blue_bgr], size_wh=(32, 32))
    assert normed.shape == (1, 3, 32, 32)
    assert float(normed[0, 0].mean()) < -1.5  # R channel is 0 -> (0 - 0.485) / 0.229 < 0
    assert float(normed[0, 2].mean()) > 2.0  # B channel is 1 -> (1 - 0.406) / 0.225 > 0

    # Val/test session exclusion check
    assert is_excluded_rkd_image(Path("data/train/vid1908_img0578_val_01_f0001.jpg")) is True
    assert is_excluded_rkd_image(Path("data/train/vid2107_113031_test_01_f0001.jpg")) is True
    assert is_excluded_rkd_image(Path("data/train/vid1908_100801_train_01_f0001.jpg")) is False

    # Verify _extract_rkd_teacher_cache skips val/test files and reads only train files
    ds_dir = tmp_path / "det_ds"
    (ds_dir / "images" / "train").mkdir(parents=True)
    (ds_dir / "labels" / "train").mkdir(parents=True)
    import cv2

    img = np.full((120, 120, 3), 128, dtype=np.uint8)
    for stem in ("vid1908_img0578_val_01_f01", "vid1908_100801_train_01_f01"):
        cv2.imwrite(str(ds_dir / "images" / "train" / f"{stem}.jpg"), img)
        (ds_dir / "labels" / "train" / f"{stem}.txt").write_text(
            "0 0.5 0.5 0.5 0.5\n", encoding="utf-8"
        )
    teacher_stub = tmp_path / "teacher.onnx"
    teacher_stub.write_bytes(b"stub")

    class _FakeOrtSess:
        def __init__(self, *_a: Any, **_k: Any) -> None:
            pass

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="images")]

        def run(self, _out: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            b = feeds["images"].shape[0]
            out = np.ones((b, 512), dtype=np.float32)
            return [out]

    import onnxruntime as ort

    monkeypatch.setattr(ort, "InferenceSession", _FakeOrtSess)
    crops_out, embs_out = _extract_rkd_teacher_cache(
        cache_path=tmp_path / "rkd_filtered.npz",
        dataset_dir=ds_dir,
        teacher_onnx=teacher_stub,
        use_kd=True,
        max_samples=10,
        seed=42,
    )
    assert len(crops_out) == 1
    assert embs_out.shape == (1, 512)
    assert np.allclose(np.linalg.norm(embs_out, axis=1), 1.0, atol=1e-5)


def test_reid_cross_session_split_disjointness() -> None:
    dummy_crop = np.zeros((32, 32, 3), dtype=np.uint8)
    assert extract_session_id("vid1908_100801_train_01:12:0") == "vid1908_100801"
    assert extract_session_id("vid1908_img0578_val_01:4:1") == "vid1908_img0578"

    train_map = {
        "vid1908_100801_train_01:1:0": [dummy_crop],
        "vid2107_101121_train_02:2:1": [dummy_crop],
    }
    val_map = {
        "vid1908_img0578_val_01:3:0": [dummy_crop],
        "vid2107_105650_val_01:4:1": [dummy_crop],
    }
    tr_out, va_out = split_tracklets_cross_session(train_map, val_map)
    assert set(tr_out) == set(train_map)
    assert set(va_out) == set(val_map)

    # Overlapping session between train and val must fail closed
    bad_val = {"vid1908_100801_train_02:9:0": [dummy_crop]}
    with pytest.raises(AppError) as exc_overlap:
        split_tracklets_cross_session(train_map, bad_val)
    assert exc_overlap.value.code == ErrorCode.CV_DATA_001

    # Leaked test session into train must be rejected / leave empty -> fail closed
    only_test = {"vid2107_113031_test_01:5:0": [dummy_crop]}
    with pytest.raises(AppError) as exc_test:
        split_tracklets_cross_session(only_test, val_map)
    assert exc_test.value.code == ErrorCode.CV_DATA_001


def test_ocr_cer_ema_warmup_seam_jitter_and_worker_seeding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert compute_cer(["30H12345", "59A123456"], ["30H12345", "59A123456"]) == 0.0
    # 1 substitution in 8 chars + 1 deletion in 9 chars = 2 / 17
    cer = compute_cer(["30H12346", "59A12345"], ["30H12345", "59A123456"])
    assert abs(cer - (2.0 / 17.0)) < 1e-6

    metrics = compute_ocr_eval_metrics(
        preds=["30H12345", "59A12345"],
        targets=["30H12345", "59A123456"],
        estimated_lines=[1, 2],
        orig_heights=[24, 24],
    )
    assert metrics["exact_match"] == 0.5
    assert metrics["exact_match_1line"] == 1.0
    assert metrics["exact_match_2line"] == 0.0
    assert abs(metrics["cer"] - (1.0 / 17.0)) < 1e-6

    # EMA warmup ramp monotonically increases toward base_decay
    d0 = compute_ema_decay(0.995, 0)
    d10 = compute_ema_decay(0.995, 10)
    d5000 = compute_ema_decay(0.995, 5000)
    assert 0.0 < d0 < d10 < d5000 <= 0.995
    assert d5000 == 0.995

    # Seam jitter preserves (40, 160, 3) uint8 contract
    crop_2l = np.full((40, 160, 3), 200, dtype=np.uint8)
    crop_2l[:, 80:] = 100
    jittered = _apply_2line_seam_jitter(crop_2l, np.random.default_rng(12), out_wh=(160, 40))
    assert jittered.shape == (40, 160, 3)
    assert jittered.dtype == np.uint8

    # Per-worker RNG seeding produces distinct dataset RNG streams per worker
    import traffic_vn.data_centric.train_ocr as train_ocr_mod

    ds_w0 = _CachedOcrDataset([crop_2l], ["30H12345"], out_wh=(160, 40), augment=True, seed=42)
    ds_w1 = _CachedOcrDataset([crop_2l], ["30H12345"], out_wh=(160, 40), augment=True, seed=42)

    state = {"seed": 1000, "ds": ds_w0}
    fake_torch = SimpleNamespace(
        initial_seed=lambda: state["seed"],
        utils=SimpleNamespace(
            data=SimpleNamespace(get_worker_info=lambda: SimpleNamespace(dataset=state["ds"]))
        ),
    )
    monkeypatch.setattr(train_ocr_mod, "torch", fake_torch)
    _seed_ocr_worker(0)
    draw_np_0 = float(np.random.random())
    draw_py_0 = random.random()
    draw_ds_0 = float(ds_w0._rng.random())

    state["seed"] = 1001
    state["ds"] = ds_w1
    _seed_ocr_worker(1)
    draw_np_1 = float(np.random.random())
    draw_py_1 = random.random()
    draw_ds_1 = float(ds_w1._rng.random())

    assert draw_np_0 != draw_np_1
    assert draw_py_0 != draw_py_1
    assert draw_ds_0 != draw_ds_1


def test_torch_osnet_learnable_gem_tta_and_warning_free_ocr_onnx_export(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import onnxruntime as ort

    from traffic_vn.lpr.ocr_model import build_ocr_model, export_ocr_onnx
    from traffic_vn.reid.osnet_model import (
        OSNetAinDualPart,
        count_model_parameters,
        extract_tta_hflip_embeddings,
    )
    from traffic_vn.reid.train_reid import _eval_reid_rank1_margin

    reid_model = OSNetAinDualPart(num_classes=12, learnable_gem=True).eval()
    assert isinstance(reid_model.gem.p, torch.nn.Parameter)
    assert reid_model.gem.p.requires_grad is True
    assert count_model_parameters(reid_model) <= 2_000_000

    x_asym = torch.randn(2, 3, 256, 192, dtype=torch.float32)
    tta = extract_tta_hflip_embeddings(reid_model, x_asym)
    assert tta.shape == (2, 512)
    assert torch.allclose(tta.norm(dim=1), torch.ones(2), atol=1e-5)
    with torch.no_grad():
        single = reid_model(x_asym)
        flipped = reid_model(torch.flip(x_asym, dims=[3]))
        expected = torch.nn.functional.normalize(0.5 * (single + flipped), p=2, dim=1)
    assert torch.allclose(tta, expected, atol=1e-5)

    # Cross-camera _eval_reid_rank1_margin evaluation
    rng = np.random.default_rng(5)
    c1 = rng.integers(0, 256, size=(64, 48, 3), dtype=np.uint8)
    c2 = rng.integers(0, 256, size=(64, 48, 3), dtype=np.uint8)
    cross_tracks = {
        "camA|veh1": [c1, c1],
        "camB|veh1": [c1[:, ::-1].copy(), c1[:, ::-1].copy()],
        "camA|veh2": [c2, c2],
        "camB|veh2": [c2[:, ::-1].copy(), c2[:, ::-1].copy()],
    }
    r1, margin, col = _eval_reid_rank1_margin(reid_model, cross_tracks, torch.device("cpu"))
    assert 0.0 <= r1 <= 1.0
    assert isinstance(margin, float)
    assert isinstance(col, bool)

    # export_ocr_onnx must emit zero warnings and preserve dynamic-batch ORT parity
    ocr_v2 = build_ocr_model("v2").eval()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        onnx_path = export_ocr_onnx(ocr_v2, tmp_path / "ocr_v2_clean.onnx", simplify=False)
    assert caught == [], (
        f"Unexpected warnings during export_ocr_onnx: {[str(w.message) for w in caught]}"
    )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x_dyn = torch.randn(3, 3, 40, 160, dtype=torch.float32)
    with torch.no_grad():
        pt_logits = ocr_v2(x_dyn).numpy()
    ort_logits = sess.run(None, {"images": x_dyn.numpy()})[0]
    assert ort_logits.shape == pt_logits.shape
    assert float(np.max(np.abs(pt_logits - ort_logits))) < 1e-4


def test_load_veri776_train_tracks_and_leakage_guard(tmp_path: Path) -> None:
    import cv2

    from traffic_vn.errors import AppError, ErrorCode
    from traffic_vn.reid.train_reid import load_veri776_train_tracks

    train_dir = tmp_path / "image_train"
    query_dir = tmp_path / "image_query"
    test_dir = tmp_path / "image_test"
    train_dir.mkdir()
    query_dir.mkdir()
    test_dir.mkdir()

    dummy = np.full((32, 32, 3), 128, dtype=np.uint8)
    for cam, fid in [("c001", "0001"), ("c002", "0002"), ("c003", "0003")]:
        cv2.imwrite(str(train_dir / f"0007_{cam}_{fid}_0.jpg"), dummy)
    cv2.imwrite(str(query_dir / "0099_c004_0010_0.jpg"), dummy)

    tracks = load_veri776_train_tracks(
        train_dir,
        max_crops_per_id=3,
        min_crops_per_id=2,
        verify_test_dirs=(query_dir, test_dir),
    )
    assert list(tracks.keys()) == ["veri776|0007"]
    assert len(tracks["veri776|0007"]) == 3
    assert tracks["veri776|0007"][0].shape == (256, 192, 3)

    # Putting ID 0099 into train_dir must fail-fast with CV_DATA_001
    cv2.imwrite(str(train_dir / "0099_c001_0005_0.jpg"), dummy)
    with pytest.raises(AppError) as exc_info:
        load_veri776_train_tracks(train_dir, verify_test_dirs=(query_dir, test_dir))
    assert exc_info.value.code == ErrorCode.CV_DATA_001
