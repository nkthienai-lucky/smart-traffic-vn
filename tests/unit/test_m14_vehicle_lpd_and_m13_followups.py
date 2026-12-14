"""Regression unit tests for Milestone M14a data/training fixes and Issue #14 follow-ups."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from traffic_vn.data_centric.prepare_v2_dataset import (
    _prepare_coco_rare_train,
    _prepare_visdrone_train,
    prepare_v2_dataset,
)
from traffic_vn.errors import AppError
from traffic_vn.lpr.ctc_decode import ctc_beam_decode_with_grammar
from traffic_vn.lpr.grammar import VN_OCR_ALPHABET
from traffic_vn.lpr.rectify import find_2line_split_row
from traffic_vn.mtmc.associator import OnlineMtmcAssociator, TrackletObservation
from traffic_vn.mtmc.topology import SpatioTemporalGraph, TransitionEdge
from traffic_vn.schemas import MtmcConfig

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_py(code: str, extra_args: list[str] | None = None) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-c", code, *(extra_args or [])]
    return subprocess.run(
        cmd,
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return np.asarray(v / np.linalg.norm(v), dtype=np.float32)


def _blend_unit(base: np.ndarray, noise: np.ndarray, cos_sim: float) -> np.ndarray:
    # Make noise orthogonal to base first so dot(base, out) == cos_sim cleanly.
    orth = noise - float(np.dot(base, noise)) * base
    orth /= np.linalg.norm(orth)
    out = cos_sim * base + float(np.sqrt(max(0.0, 1.0 - cos_sim**2))) * orth
    return np.asarray(out / np.linalg.norm(out), dtype=np.float32)


def test_issue14_associator_multihop_rerank_map_and_transitive_st_block() -> None:
    # 1. Multi-hop transitive merge chain G3 -> G2 -> G1 inside associate_batch
    topo = SpatioTemporalGraph(
        cameras={"C1", "C2", "C3"},
        overlap_pairs=set(),
        transitions={
            ("C1", "C2"): TransitionEdge(
                "C1", "C2", t_min_ms=1000, t_max_ms=15000, mu_ms=4000, sigma_ms=3000
            ),
            ("C2", "C3"): TransitionEdge(
                "C2", "C3", t_min_ms=1000, t_max_ms=15000, mu_ms=2000, sigma_ms=3000
            ),
            ("C1", "C3"): TransitionEdge(
                "C1", "C3", t_min_ms=1000, t_max_ms=25000, mu_ms=7000, sigma_ms=4000
            ),
        },
        cfg=MtmcConfig(),
    )
    # Use tight online tau_visual=0.10 so online associate creates 3 GIDs, then auto_rerank=2
    # merges G3->G2 (lowest cost) and G2->G1, producing a 2-hop chain in rerank_map.
    assoc = OnlineMtmcAssociator(
        topo,
        MtmcConfig(use_rust_gallery=False, tau_visual=0.10),
        auto_rerank_interval=2,
        auto_rerank_window_ms=30_000,
    )
    v1 = _unit_vec(101)
    v2 = _blend_unit(v1, _unit_vec(102), 0.85)
    v3 = _blend_unit(v2, _unit_vec(103), 0.87)

    o1 = TrackletObservation(
        uid="C1:1",
        camera_id="C1",
        track_id=1,
        class_name="car",
        t_start_ms=0,
        t_end_ms=1000,
        emb=v1,
    )
    o2 = TrackletObservation(
        uid="C2:2",
        camera_id="C2",
        track_id=2,
        class_name="car",
        t_start_ms=5000,
        t_end_ms=6000,
        emb=v2,
    )
    o3 = TrackletObservation(
        uid="C3:3",
        camera_id="C3",
        track_id=3,
        class_name="car",
        t_start_ms=8000,
        t_end_ms=9000,
        emb=v3,
    )

    l1 = assoc.associate(o1)  # batch 1
    assert l1.match_tier == "NEW"
    # Pre-check: o2 and o3 start as separate GIDs online (c_vis > tau_visual=0.10) before rerank
    batch_links = assoc.associate_batch([o2, o3])  # batch 2 triggers rerank_recent_window
    assert len(batch_links) == 2
    assert batch_links[0].global_id == l1.global_id
    # Must resolve all the way to root l1.global_id (not defunct intermediate o2 GID)
    assert batch_links[1].global_id == l1.global_id
    assert assoc._uid_to_gid["C2:2"] == l1.global_id
    assert assoc._uid_to_gid["C3:3"] == l1.global_id

    # 2. Prevent 2-hop transitive merge from bypassing a hard ST block between G2 and G3
    topo_block = SpatioTemporalGraph(
        cameras={"C1", "C2", "C3"},
        overlap_pairs=set(),
        transitions={
            ("C1", "C2"): TransitionEdge(
                "C1", "C2", t_min_ms=1000, t_max_ms=10000, mu_ms=4000, sigma_ms=2000
            ),
            ("C1", "C3"): TransitionEdge(
                "C1", "C3", t_min_ms=1000, t_max_ms=20000, mu_ms=8000, sigma_ms=3000
            ),
            # C2 -> C3 requires >= 10s, so dt=3s between G2 and G3 is a hard transition_window_miss
            ("C2", "C3"): TransitionEdge(
                "C2", "C3", t_min_ms=10000, t_max_ms=20000, mu_ms=14000, sigma_ms=2000
            ),
        },
        cfg=MtmcConfig(),
    )
    assoc_blk = OnlineMtmcAssociator(
        topo_block, MtmcConfig(use_rust_gallery=False, tau_visual=0.10)
    )
    va = _unit_vec(201)
    vb = _blend_unit(va, _unit_vec(202), 0.85)
    vc = _blend_unit(va, _unit_vec(203), 0.83)

    la = assoc_blk.associate(
        TrackletObservation(
            uid="C1:10",
            camera_id="C1",
            track_id=10,
            class_name="car",
            t_start_ms=0,
            t_end_ms=1000,
            emb=va,
        )
    )
    lb = assoc_blk.associate(
        TrackletObservation(
            uid="C2:20",
            camera_id="C2",
            track_id=20,
            class_name="car",
            t_start_ms=5000,
            t_end_ms=6000,
            emb=vb,
        )
    )
    lc = assoc_blk.associate(
        TrackletObservation(
            uid="C3:30",
            camera_id="C3",
            track_id=30,
            class_name="car",
            t_start_ms=9000,
            t_end_ms=10000,
            emb=vc,
        )
    )
    assert len({la.global_id, lb.global_id, lc.global_id}) == 3
    merged = assoc_blk.rerank_recent_window(now_ms=10_500, window_ms=20_000)
    assert (lb.global_id, la.global_id) in merged
    # G3 (C3:30) must NOT transitively merge into G1+G2 because G2->G3 has transition_window_miss
    assert assoc_blk._uid_to_gid["C3:30"] == lc.global_id
    assert assoc_blk._uid_to_gid["C3:30"] != la.global_id


def test_issue14_ctc_beam_grammar_bonus_unified_score() -> None:
    num_classes = 1 + len(VN_OCR_ALPHABET)
    logits = np.full((1, 24, num_classes), -9.0, dtype=np.float32)
    logits[0, :, 0] = 6.0

    # Compare beam 1 = "00A1234" (invalid, higher prob) vs beam 2 = "30A1234" (valid, lower prob)
    t = 1
    idx_0 = 1 + VN_OCR_ALPHABET.index("0")
    idx_3 = 1 + VN_OCR_ALPHABET.index("3")
    logits[0, t, 0] = -8.0
    logits[0, t, idx_0] = 6.2
    logits[0, t, idx_3] = (
        5.5  # ~0.7 nats lower -> within grammar_bonus=2.0, outside grammar_bonus=0.0
    )
    t += 3
    for ch in "0A1234":
        idx = 1 + VN_OCR_ALPHABET.index(ch)
        logits[0, t, 0] = -8.0
        logits[0, t, idx] = 7.0
        t += 3

    raw_def, corr_def, _, _, ok_def = ctc_beam_decode_with_grammar(
        logits, beam_width=5, grammar_bonus=2.0
    )
    assert ok_def
    assert raw_def == "30A1234"
    assert corr_def == "30A1234"

    raw_zero, _, _, _, ok_zero = ctc_beam_decode_with_grammar(
        logits, beam_width=5, grammar_bonus=0.0
    )
    assert not ok_zero
    assert raw_zero == "00A1234"


def test_issue14_find_2line_split_row_handles_hw1_without_broadcasting() -> None:
    plate = np.full((72, 96, 3), 240, dtype=np.uint8)
    cv2.putText(plate, "80A", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2)
    cv2.putText(plate, "12345", (8, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2)

    gray_2d = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    gray_3d = gray_2d[:, :, None]
    assert gray_3d.shape == (72, 96, 1)

    row_2d = find_2line_split_row(gray_2d)
    row_3d = find_2line_split_row(gray_3d)
    assert isinstance(row_3d, int)
    assert row_3d == row_2d
    assert 28 <= row_3d <= 42


def test_prepare_v2_coco_train2017_default_clips_validation_and_tricycle_policy(
    tmp_path: Path,
) -> None:
    # 1. COCO defaults to train2017 and refuses implicit val2017 fallback
    coco_root = tmp_path / "coco"
    (coco_root / "annotations").mkdir(parents=True)
    (coco_root / "val2017").mkdir(parents=True)
    img_arr = np.full((64, 64, 3), 80, dtype=np.uint8)
    cv2.imwrite(str(coco_root / "val2017" / "0001.jpg"), img_arr)
    coco_payload = {
        "images": [{"id": 1, "file_name": "0001.jpg", "width": 64, "height": 64}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 6, "bbox": [10, 10, 30, 30]}],
    }
    (coco_root / "annotations" / "instances_val2017.json").write_text(
        json.dumps(coco_payload), encoding="utf-8"
    )
    out_img_dir = tmp_path / "out_imgs"
    out_lbl_dir = tmp_path / "out_lbls"
    out_img_dir.mkdir()
    out_lbl_dir.mkdir()

    with pytest.raises(AppError, match="train2017"):
        _prepare_coco_rare_train(coco_root, out_img_dir, out_lbl_dir)

    # Explicit val2017 works when requested, and train2017 works by default
    val_paths, _ = _prepare_coco_rare_train(
        coco_root, out_img_dir, out_lbl_dir, coco_split="val2017"
    )
    assert len(val_paths) == 1

    (coco_root / "train2017").mkdir()
    cv2.imwrite(str(coco_root / "train2017" / "0002.jpg"), img_arr)
    coco_train_payload = {
        "images": [{"id": 2, "file_name": "0002.jpg", "width": 64, "height": 64}],
        "annotations": [{"id": 2, "image_id": 2, "category_id": 8, "bbox": [10, 10, 30, 30]}],
    }
    (coco_root / "annotations" / "instances_train2017.json").write_text(
        json.dumps(coco_train_payload), encoding="utf-8"
    )
    tr_paths, tr_counts = _prepare_coco_rare_train(coco_root, out_img_dir, out_lbl_dir)
    assert tr_paths == ["./images/train/coco_0002.jpg"]
    assert tr_counts[3] == 1  # truck

    # 2. VisDrone tricycle (7/8) masking vs mapping vs skipping
    vd_root = tmp_path / "visdrone"
    (vd_root / "images").mkdir(parents=True)
    (vd_root / "annotations").mkdir(parents=True)
    vd_img = np.full((100, 100, 3), 240, dtype=np.uint8)
    cv2.imwrite(str(vd_root / "images" / "sample.jpg"), vd_img)
    # One car (4) at [5,5,20,20], one tricycle (7) at [50,50,30,30]
    (vd_root / "annotations" / "sample.txt").write_text(
        "5,5,20,20,1,4,0,0\n50,50,30,30,1,7,0,0\n", encoding="utf-8"
    )

    vd_mask_img = tmp_path / "vd_mask_img"
    vd_mask_lbl = tmp_path / "vd_mask_lbl"
    vd_mask_img.mkdir()
    vd_mask_lbl.mkdir()
    p_mask, c_mask = _prepare_visdrone_train(
        vd_root, vd_mask_img, vd_mask_lbl, tricycle_policy="mask"
    )
    assert len(p_mask) == 1 and c_mask[1] == 1 and c_mask[0] == 0
    written = cv2.imread(str(vd_mask_img / "vd_sample.jpg"))
    assert written is not None
    # Tricycle region must be masked to neutral 114, while car region remains untouched (240)
    assert int(written[65, 65, 0]) == 114
    assert int(written[15, 15, 0]) == 240

    vd_map_img = tmp_path / "vd_map_img"
    vd_map_lbl = tmp_path / "vd_map_lbl"
    vd_map_img.mkdir()
    vd_map_lbl.mkdir()
    _, c_map = _prepare_visdrone_train(
        vd_root, vd_map_img, vd_map_lbl, tricycle_policy="map_motorbike"
    )
    assert c_map[1] == 1 and c_map[0] == 1

    vd_skip_img = tmp_path / "vd_skip_img"
    vd_skip_lbl = tmp_path / "vd_skip_lbl"
    vd_skip_img.mkdir()
    vd_skip_lbl.mkdir()
    p_skip, _ = _prepare_visdrone_train(
        vd_root, vd_skip_img, vd_skip_lbl, tricycle_policy="skip_image"
    )
    assert p_skip == []

    # 3. prepare_v2_dataset enforces clips_dir manifest verification and rejects missing manifest
    heldout = tmp_path / "heldout"
    (heldout / "images" / "val").mkdir(parents=True)
    (heldout / "labels" / "val").mkdir(parents=True)
    cv2.imwrite(str(heldout / "images" / "val" / "val01.jpg"), img_arr)
    (heldout / "labels" / "val" / "val01.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    out_v2 = tmp_path / "v2_out"
    out_v2.mkdir()
    with pytest.raises(AppError, match="Missing clips manifest"):
        prepare_v2_dataset(
            out_dir=out_v2,
            visdrone_dir=vd_root,
            coco_dir=coco_root,
            clips_dir=tmp_path / "missing_clips",
            heldout_val_dir=heldout,
        )

    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    (clips_dir / "manifest.json").write_text(
        json.dumps(
            [
                {
                    "clip_id": "clip_train_01",
                    "source_folder": "S",
                    "source_file_id": "f1",
                    "source_filename": "a.mp4",
                    "session_id": "sess_tr",
                    "split": "train",
                    "start_sec": 0.0,
                    "duration_sec": 10.0,
                    "fps": 30.0,
                    "width": 1920,
                    "height": 1080,
                    "sha256": "a" * 64,
                },
                {
                    "clip_id": "clip_val_01",
                    "source_folder": "S",
                    "source_file_id": "f2",
                    "source_filename": "b.mp4",
                    "session_id": "sess_val",
                    "split": "val",
                    "start_sec": 0.0,
                    "duration_sec": 10.0,
                    "fps": 30.0,
                    "width": 1920,
                    "height": 1080,
                    "sha256": "b" * 64,
                },
            ]
        ),
        encoding="utf-8",
    )
    (out_v2 / "vn_deep_manifest.json").write_text(
        json.dumps(
            {"rel_paths": ["./images/train/vn_clip_train_01_00000.jpg"], "class_counts": {"car": 2}}
        ),
        encoding="utf-8",
    )
    audit = prepare_v2_dataset(
        out_dir=out_v2,
        visdrone_dir=vd_root,
        coco_dir=coco_root,
        clips_dir=clips_dir,
        heldout_val_dir=heldout,
    )
    assert audit["coco_split"] == "train2017"
    assert audit["clips_verified"] == 2
    assert audit["tricycle_policy"] == "mask"


def test_prepare_v3_post_wbf_agnostic_nms_and_sha_phash_leakage(tmp_path: Path) -> None:
    script = """
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from traffic_vn.data_centric.prepare_v3_dataset import (
    agnostic_nms_boxes,
    validate_v3_zero_leakage,
    wbf_fuse_boxes,
)
from traffic_vn.errors import AppError
from traffic_vn.schemas import ClipManifestItem

tmp = Path(sys.argv[1])

# 1. Cross-class overlapping boxes collapse via post-WBF agnostic NMS
b_m1 = np.array([[0.10, 0.10, 0.50, 0.50], [0.11, 0.11, 0.51, 0.51]], dtype=np.float32)
s_m1 = np.array([0.90, 0.55], dtype=np.float32)
l_m1 = np.array([1, 3], dtype=np.int64)  # car vs truck on identical vehicle

fb, fs, fl = wbf_fuse_boxes([b_m1], [s_m1], [l_m1], weights=[1.0], skip_box_thr=0.20)
assert len(fb) == 1, f"expected 1 collapsed box, got {len(fb)}"
assert int(fl[0]) == 1  # higher confidence car wins

# Disjoint boxes remain distinct
b_disjoint = np.array([[0.10, 0.10, 0.30, 0.30], [0.60, 0.60, 0.80, 0.80]], dtype=np.float32)
s_disjoint = np.array([0.85, 0.80], dtype=np.float32)
l_disjoint = np.array([0, 4], dtype=np.int64)
fb2, _, fl2 = agnostic_nms_boxes(b_disjoint, s_disjoint, l_disjoint, iou_thr=0.80)
assert len(fb2) == 2 and set(fl2.tolist()) == {0, 4}

# 2. SHA-256 and pHash leakage checks in validate_v3_zero_leakage
ds = tmp / "v3"
(ds / "images" / "train").mkdir(parents=True)
(ds / "images" / "val").mkdir(parents=True)

rng = np.random.default_rng(7)
img_val = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
img_clean = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
cv2.imwrite(str(ds / "images" / "val" / "val_001.png"), img_val)
cv2.imwrite(str(ds / "images" / "train" / "clean_001.png"), img_clean)
# Exact byte duplicate under a totally unrelated filename
cv2.imwrite(str(ds / "images" / "train" / "dup_renamed.png"), img_val)

clips = [
    ClipManifestItem(
        clip_id="tr1", source_folder="S", source_file_id="f1", source_filename="a.mp4",
        session_id="s1", split="train", start_sec=0.0, duration_sec=5.0,
        fps=30.0, width=64, height=64, sha256="a"*64,
    )
]
validate_v3_zero_leakage(
    ["./images/train/clean_001.png"],
    val_image_names=["val_001.png"],
    clips=clips,
    dataset_dir=ds,
)

try:
    validate_v3_zero_leakage(
        ["./images/train/dup_renamed.png"],
        val_image_names=["val_001.png"],
        clips=clips,
        dataset_dir=ds,
    )
    raise AssertionError("Expected SHA-256 leakage error")
except AppError as exc:
    assert "SHA-256" in str(exc)

# Slightly perturbed (1-pixel tweaked) image has different SHA-256 but pHash dist <= 4
img_near = img_val.copy()
img_near[0, 0, 0] = (int(img_near[0, 0, 0]) + 1) % 256
cv2.imwrite(str(ds / "images" / "train" / "near_dup.png"), img_near)
try:
    validate_v3_zero_leakage(
        ["./images/train/near_dup.png"],
        val_image_names=["val_001.png"],
        clips=clips,
        dataset_dir=ds,
    )
    raise AssertionError("Expected pHash leakage error")
except AppError as exc:
    assert "pHash" in str(exc)
print("OK")
"""
    res = _run_py(script, [str(tmp_path)])
    assert res.stdout.strip() == "OK"


def test_train_vehicle_lpd_and_teacher_labeler_behaviors(tmp_path: Path) -> None:
    script = """
import json
import sys
import types
from pathlib import Path
from typing import Any
import cv2
import imagehash
import numpy as np
from PIL import Image
import yaml

tmp = Path(sys.argv[1])

# Stub ultralytics.models.YOLO and torch-free budget/export hooks
train_calls: list[dict[str, Any]] = []

class FakeBoxes:
    def __init__(self, count: int) -> None:
        self._n = count
        if count > 0:
            self.xyxy = _FakeTensor(np.tile(np.array([[10.0, 10.0, 50.0, 50.0]]), (count, 1)))
            self.cls = _FakeTensor(np.full((count,), 2, dtype=np.int64))
        else:
            self.xyxy = _FakeTensor(np.empty((0, 4), dtype=np.float32))
            self.cls = _FakeTensor(np.empty((0,), dtype=np.int64))
    def __len__(self) -> int:
        return self._n

class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr
    def detach(self) -> "_FakeTensor":
        return self
    def cpu(self) -> "_FakeTensor":
        return self
    def numpy(self) -> np.ndarray:
        return self._arr

class FakePredRes:
    def __init__(self, h: int, w: int, n_boxes: int) -> None:
        self.orig_shape = (h, w)
        self.boxes = FakeBoxes(n_boxes)

class FakeYOLO:
    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.model = self
    def parameters(self) -> list[Any]:
        class _P:
            def numel(self) -> int:
                return 1000
        return [_P()]
    def train(self, **kwargs: Any) -> None:
        train_calls.append(kwargs)
        proj = Path(kwargs["project"])
        wdir = proj / kwargs["name"] / "weights"
        wdir.mkdir(parents=True, exist_ok=True)
        (wdir / "best.pt").write_bytes(b"fake_pt")
    def export(self, **kwargs: Any) -> str:
        out = tmp / "exported.onnx"
        out.write_bytes(b"fake_onnx")
        return str(out)
    def predict(self, source: list[str], **kwargs: Any) -> list[FakePredRes]:
        # First 10 train + 5 val have boxes, remaining 5 train + 5 val are empty
        res = []
        for s in source:
            name = Path(s).name
            n_b = 1 if "_pos_" in name else 0
            res.append(FakePredRes(64, 64, n_b))
        return res

ultra_mod = types.ModuleType("ultralytics")
ultra_models = types.ModuleType("ultralytics.models")
ultra_models.YOLO = FakeYOLO  # type: ignore[attr-defined]
sys.modules["ultralytics"] = ultra_mod
sys.modules["ultralytics.models"] = ultra_models

import traffic_vn.data_centric.train_vehicle as train_vehicle
import traffic_vn.data_centric.train_lpd as train_lpd
import traffic_vn.data_centric.teacher_labeler as teacher_labeler
from traffic_vn.errors import AppError
from traffic_vn.schemas import LpdTrainConfig, TeacherLabelConfig, VehicleTrainConfig

# Stub export/budget side effects in train_vehicle & train_lpd
class FakeDet:
    param_count = 1_000_000
    def __init__(self, **kwargs: Any) -> None:
        pass
    def export_onnx(self, path: Path, **kwargs: Any) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"onnx")
        return path

train_vehicle.YOLO11nDetector = FakeDet  # type: ignore[assignment]
train_vehicle.check_nano_budget = lambda *a, **kw: None  # type: ignore[assignment]
train_lpd.check_nano_budget = lambda *a, **kw: None  # type: ignore[assignment]
train_lpd.count_onnx_params = lambda *a, **kw: 1_000_000  # type: ignore[assignment]

# 1. Verify train_vehicle calls real verify_vehicle_dataset unconditionally for vn_vehicle_v3
v3_dir = tmp / "vn_vehicle_v3"
for sp in ("train", "val"):
    (v3_dir / "images" / sp).mkdir(parents=True)
    (v3_dir / "labels" / sp).mkdir(parents=True)
v3_yaml = v3_dir / "dataset_stage1.yaml"
v3_yaml.write_text(
    yaml.safe_dump({
        "path": str(v3_dir),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "motorbike"},
    })
)
rng_v = np.random.default_rng(11)
im_v_tr = rng_v.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
im_v_va = rng_v.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
cv2.imwrite(str(v3_dir / "images" / "val" / "v1.png"), im_v_va)
(v3_dir / "labels" / "val" / "v1.txt").write_text("0 0.5 0.5 0.3 0.3\\n")
# First test leak rejection on vn_vehicle_v3
cv2.imwrite(str(v3_dir / "images" / "train" / "t1.png"), im_v_va)
(v3_dir / "labels" / "train" / "t1.txt").write_text("0 0.5 0.5 0.3 0.3\\n")

v_cfg = VehicleTrainConfig(
    dataset_yaml=str(v3_yaml),
    project=str(tmp / "runs_v"),
    out_pt=str(tmp / "v_out.pt"),
    out_onnx=str(tmp / "v_out.onnx"),
    cos_lr=True,
    copy_paste=0.20,
)
try:
    train_vehicle.train_vehicle_detector(v_cfg, clips_manifest=None, rect=True)
    raise AssertionError("Expected verify_vehicle_dataset to block leaked vn_vehicle_v3")
except AppError:
    assert len(train_calls) == 0

# Fix leak and re-run cleanly
cv2.imwrite(str(v3_dir / "images" / "train" / "t1.png"), im_v_tr)
train_vehicle.train_vehicle_detector(v_cfg, clips_manifest=None, rect=True)
assert train_calls[-1]["rect"] is True
assert train_calls[-1]["cos_lr"] is True
assert train_calls[-1]["copy_paste"] == 0.20

# 2. Verify train_lpd passes degrees=15.0, perspective=0.0005, cos_lr=True, close_mosaic=10
lpd_dir = tmp / "lpd"
for sp in ("train", "val"):
    (lpd_dir / "images" / sp).mkdir(parents=True)
    (lpd_dir / "labels" / sp).mkdir(parents=True)
arr_tr = np.full((32, 32, 3), 50, dtype=np.uint8)
arr_va = np.full((32, 32, 3), 200, dtype=np.uint8)
cv2.rectangle(arr_tr, (2, 2), (28, 28), (220, 10, 10), 2)
cv2.rectangle(arr_va, (8, 8), (24, 24), (10, 220, 10), -1)
p_tr = lpd_dir / "images" / "train" / "tr.jpg"
p_va = lpd_dir / "images" / "val" / "va.jpg"
cv2.imwrite(str(p_tr), arr_tr)
cv2.imwrite(str(p_va), arr_va)
lbl_line = "0 0.5 0.5 0.4 0.2 0.3 0.4 2 0.7 0.4 2 0.7 0.6 2 0.3 0.6 2\\n"
(lpd_dir / "labels" / "train" / "tr.txt").write_text(lbl_line)
(lpd_dir / "labels" / "val" / "va.txt").write_text(lbl_line)
lpd_yaml = lpd_dir / "dataset.yaml"
lpd_yaml.write_text(
    yaml.safe_dump({
        "path": str(lpd_dir),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "LpD", 1: "LpV"},
    })
)
lpd_manifest = [
    {
        "image_relpath": "images/train/tr.jpg", "split": "train", "plate_class": "LpD",
        "bbox_xywh_norm": [0.5, 0.5, 0.4, 0.2],
        "corners_norm": [[0.3, 0.4], [0.7, 0.4], [0.7, 0.6], [0.3, 0.6]],
        "phash": str(imagehash.phash(Image.fromarray(arr_tr), hash_size=8)),
        "sha256": "1"*64,
    },
    {
        "image_relpath": "images/val/va.jpg", "split": "val", "plate_class": "LpD",
        "bbox_xywh_norm": [0.5, 0.5, 0.4, 0.2],
        "corners_norm": [[0.3, 0.4], [0.7, 0.4], [0.7, 0.6], [0.3, 0.6]],
        "phash": str(imagehash.phash(Image.fromarray(arr_va), hash_size=8)),
        "sha256": "2"*64,
    },
]
(lpd_dir / "manifest.json").write_text(json.dumps(lpd_manifest))
lpd_cfg = LpdTrainConfig(
    dataset_yaml=str(lpd_yaml),
    base_weights=str(tmp / "yolo11n-pose.pt"),
    project=str(tmp / "runs_lpd"),
    out_pt=str(tmp / "lpd_out.pt"),
    out_onnx=str(tmp / "lpd_out.onnx"),
)
train_lpd.train_lpd_detector(lpd_cfg, src_lpd_dir=lpd_dir)
assert train_calls[-1]["degrees"] == 15.0
assert train_calls[-1]["perspective"] == 0.0005
assert train_calls[-1]["cos_lr"] is True
assert train_calls[-1]["close_mosaic"] == 10

# 3. Verify teacher_labeler caps empty frames per split proportionally
tl_dir = tmp / "tl_ds"
for sp in ("train", "val"):
    (tl_dir / "images" / sp).mkdir(parents=True)
manifest_items = []
idx_counter = 0
for sp, n_pos, n_empty in (("val", 5, 5), ("train", 10, 5)):
    for k in range(n_empty):
        rel = f"images/{sp}/{sp}_empty_{k}.jpg"
        cv2.imwrite(str(tl_dir / rel), arr_tr)
        manifest_items.append({
            "image_relpath": rel, "split": sp, "clip_id": f"c_{sp}", "source_file_id": f"f_{sp}",
            "session_id": f"s_{sp}", "frame_idx": idx_counter, "timestamp_sec": float(idx_counter),
            "score": 1.0, "sampling_reason": "hard", "sha256": f"{idx_counter:064x}",
            "phash": "0" * 16,
        })
        idx_counter += 1
    for k in range(n_pos):
        rel = f"images/{sp}/{sp}_pos_{k}.jpg"
        cv2.imwrite(str(tl_dir / rel), arr_tr)
        manifest_items.append({
            "image_relpath": rel, "split": sp, "clip_id": f"c_{sp}", "source_file_id": f"f_{sp}",
            "session_id": f"s_{sp}", "frame_idx": idx_counter, "timestamp_sec": float(idx_counter),
            "score": 1.0, "sampling_reason": "hard", "sha256": f"{idx_counter:064x}",
            "phash": "f" * 16,
        })
        idx_counter += 1
(tl_dir / "mining_manifest.json").write_text(json.dumps(manifest_items))
rep = teacher_labeler.label_mined_images(
    tl_dir,
    TeacherLabelConfig(
        weights=str(tmp / "t.pt"), max_empty_fraction=0.20, device="cpu", half=False
    ),
)
# Train: 10 pos + int(10*0.20)=2 empty = 12. Val: 5 pos + int(5*0.20)=1 empty = 6.
assert rep.split_counts == {"train": 12, "val": 6}, f"Unexpected split_counts: {rep.split_counts}"
assert rep.rejected_counts["excess_empty_frames"] == 7
print("OK")
"""
    res = _run_py(script, [str(tmp_path)])
    assert res.stdout.strip() == "OK"
