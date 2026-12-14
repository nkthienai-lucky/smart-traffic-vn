"""Offline CTC training and ONNX export for NanoPlateCRNN OCR reader."""

from __future__ import annotations

import argparse
import copy
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
import yaml

from traffic_vn.data_centric.qa_gate import verify_lpr_dataset
from traffic_vn.data_centric.synth_vn_plates import generate_synthetic_vn_plates
from traffic_vn.detectors.budget import check_nano_budget
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.lpr.ctc_decode import ctc_greedy_decode_with_probs
from traffic_vn.lpr.grammar import VN_OCR_ALPHABET
from traffic_vn.lpr.lpd_onnx_adapter import OnnxLpdPoseDetector
from traffic_vn.lpr.ocr_onnx_adapter import prepare_ocr_input_chw
from traffic_vn.lpr.rectify import (
    find_2line_split_row,
    preprocess_lpr_crop,
    rectify_lpr_crop_with_lpd,
)
from traffic_vn.schemas import LprCropSample, OcrTrainConfig

if TYPE_CHECKING:
    import torch
    from torch import Tensor, nn
    from torch.utils.data import DataLoader, Dataset
else:
    try:
        import torch
        from torch import Tensor, nn
        from torch.utils.data import DataLoader, Dataset
    except ImportError:  # pragma: no cover - CPU-only env without torch extra

        class _FallbackDataset[T_co]:
            pass

        torch = None
        Tensor = Any
        nn = None
        DataLoader = Any
        Dataset = _FallbackDataset

_CHAR_TO_CTC_ID: dict[str, int] = {ch: i + 1 for i, ch in enumerate(VN_OCR_ALPHABET)}


def _require_torch() -> Any:
    if torch is None:
        raise AppError(
            ErrorCode.CV_MODEL_001,
            "PyTorch is required for OCR training/DataLoader (install gpu extra)",
        )
    return torch


def compute_ema_decay(base_decay: float, step: int) -> float:
    """Compute warmed-up EMA decay `min(base_decay, (1 + step) / (10 + step))`."""
    if base_decay <= 0.0:
        return 0.0
    s = max(0, int(step))
    return float(min(float(base_decay), (1.0 + float(s)) / (10.0 + float(s))))


def _levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(preds: Sequence[str], targets: Sequence[str]) -> float:
    """Compute Character Error Rate across `(pred, target)` pairs."""
    if len(preds) != len(targets):
        raise ValueError(
            f"Mismatched lengths: len(preds)={len(preds)} vs len(targets)={len(targets)}"
        )
    total_edits = sum(_levenshtein_distance(p, t) for p, t in zip(preds, targets, strict=True))
    total_chars = sum(len(t) for t in targets)
    if total_chars == 0:
        return 0.0 if total_edits == 0 else 1.0
    return float(total_edits) / float(total_chars)


def compute_ocr_eval_metrics(
    preds: Sequence[str],
    targets: Sequence[str],
    estimated_lines: Sequence[int],
    orig_heights: Sequence[int] | None = None,
) -> dict[str, float]:
    """Compute overall exact match, h>=20 exact match, CER, and 1-line/2-line breakdown."""
    n = len(targets)
    if len(preds) != n or len(estimated_lines) != n:
        raise ValueError("Mismatched lengths in compute_ocr_eval_metrics")
    if orig_heights is not None and len(orig_heights) != n:
        raise ValueError("Mismatched orig_heights length in compute_ocr_eval_metrics")

    hits = 0
    h20_hits = 0
    h20_tot = 0
    l1_hits = 0
    l1_tot = 0
    l2_hits = 0
    l2_tot = 0
    for idx, (pred, tgt, lines) in enumerate(zip(preds, targets, estimated_lines, strict=True)):
        hit = int(pred == tgt)
        hits += hit
        if orig_heights is not None and orig_heights[idx] >= 20:
            h20_hits += hit
            h20_tot += 1
        if lines == 2:
            l2_hits += hit
            l2_tot += 1
        else:
            l1_hits += hit
            l1_tot += 1

    exact = hits / float(max(1, n))
    return {
        "exact_match": exact,
        "exact_match_h20": (h20_hits / float(h20_tot)) if h20_tot > 0 else exact,
        "cer": compute_cer(preds, targets),
        "exact_match_1line": (l1_hits / float(l1_tot)) if l1_tot > 0 else 0.0,
        "exact_match_2line": (l2_hits / float(l2_tot)) if l2_tot > 0 else 0.0,
    }


def _reseed_dataset_tree(ds: Any, seed: int) -> None:
    if hasattr(ds, "reseed") and callable(ds.reseed):
        ds.reseed(seed)
    elif hasattr(ds, "_rng"):
        ds._rng = np.random.default_rng(seed)
    if hasattr(ds, "datasets"):
        for idx, child in enumerate(ds.datasets):
            _reseed_dataset_tree(child, seed + idx + 1)


def _seed_ocr_worker(worker_id: int) -> None:
    """Seed per-worker Python, NumPy, and Dataset RNGs from PyTorch's unique worker seed."""
    _ = worker_id
    th = _require_torch()
    worker_seed = int(th.initial_seed() % (2**32))
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    worker_info = th.utils.data.get_worker_info()
    if worker_info is not None and worker_info.dataset is not None:
        _reseed_dataset_tree(worker_info.dataset, worker_seed)


def _apply_2line_seam_jitter(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
    *,
    raw_2line_bgr: np.ndarray | None = None,
    out_wh: tuple[int, int] = (160, 40),
) -> np.ndarray:
    """Apply online 2-line split-seam or half-strip jitter augmentation."""
    out_w, out_h = out_wh
    half_w = out_w // 2
    rem_w = out_w - half_w

    if raw_2line_bgr is not None and raw_2line_bgr.size > 0 and min(raw_2line_bgr.shape[:2]) >= 16:
        canon_w, canon_h = 96, 72
        norm_bgr = np.asarray(
            cv2.resize(raw_2line_bgr, (canon_w, canon_h), interpolation=cv2.INTER_AREA),
            dtype=np.uint8,
        )
        base_row = find_2line_split_row(norm_bgr)
        delta = int(rng.integers(-4, 5))
        split_row = max(10, min(canon_h - 10, base_row + delta))
        top_half = cv2.resize(
            norm_bgr[:split_row, :], (half_w, out_h), interpolation=cv2.INTER_CUBIC
        )
        bot_half = cv2.resize(
            norm_bgr[split_row:, :], (rem_w, out_h), interpolation=cv2.INTER_CUBIC
        )
        return np.concatenate([top_half, bot_half], axis=1)

    h, w = img_bgr.shape[:2]
    if w < 16 or h < 8:
        return img_bgr
    mid = max(8, min(w - 8, w // 2 + int(rng.integers(-3, 4))))
    left = img_bgr[:, :mid]
    right = img_bgr[:, mid:]
    dy1 = int(rng.integers(-2, 3))
    dy2 = int(rng.integers(-2, 3))
    if dy1 != 0:
        m1 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, float(dy1)]], dtype=np.float32)
        left = cv2.warpAffine(left, m1, (left.shape[1], h), borderMode=cv2.BORDER_REPLICATE)
    if dy2 != 0:
        m2 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, float(dy2)]], dtype=np.float32)
        right = cv2.warpAffine(right, m2, (right.shape[1], h), borderMode=cv2.BORDER_REPLICATE)
    left_r = cv2.resize(left, (half_w, out_h), interpolation=cv2.INTER_LINEAR)
    right_r = cv2.resize(right, (rem_w, out_h), interpolation=cv2.INTER_LINEAR)
    return np.concatenate([left_r, right_r], axis=1)


def _augment_plate_bgr(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply mild photometric + geometric augmentation without distorting character shape."""
    out = img_bgr.astype(np.float32)
    alpha = float(rng.uniform(0.78, 1.22))
    beta = float(rng.uniform(-18.0, 18.0))
    out_u8 = np.clip(out * alpha + beta, 0.0, 255.0).astype(np.uint8)

    if rng.random() < 0.25:
        out_u8 = np.asarray(
            cv2.GaussianBlur(out_u8, (3, 3), sigmaX=float(rng.uniform(0.3, 0.8))),
            dtype=np.uint8,
        )

    if rng.random() < 0.40:
        h, w = out_u8.shape[:2]
        angle = float(rng.uniform(-3.0, 3.0))
        scale = float(rng.uniform(0.95, 1.03))
        tx = float(rng.uniform(-0.02 * w, 0.02 * w))
        ty = float(rng.uniform(-0.04 * h, 0.04 * h))
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        out_u8 = np.asarray(
            cv2.warpAffine(out_u8, mat, (w, h), borderMode=cv2.BORDER_REPLICATE),
            dtype=np.uint8,
        )
    return np.asarray(out_u8, dtype=np.uint8)


def _augment_plate_bgr_strong(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply street-plate degradation: affine/tilt, low-res, blur, JPEG, shadow, cutout."""
    out = img_bgr.astype(np.float32)
    alpha = float(rng.uniform(0.72, 1.28))
    beta = float(rng.uniform(-24.0, 24.0))
    out_u8 = np.clip(out * alpha + beta, 0.0, 255.0).astype(np.uint8)

    h, w = out_u8.shape[:2]
    if rng.random() < 0.60:
        angle = float(rng.uniform(-5.5, 5.5))
        scale = float(rng.uniform(0.92, 1.05))
        tx = float(rng.uniform(-0.03 * w, 0.03 * w))
        ty = float(rng.uniform(-0.06 * h, 0.06 * h))
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        out_u8 = np.asarray(
            cv2.warpAffine(out_u8, mat, (w, h), borderMode=cv2.BORDER_REPLICATE),
            dtype=np.uint8,
        )

    if rng.random() < 0.45:
        sc = float(rng.uniform(0.45, 0.85))
        lw, lh = max(24, int(round(w * sc))), max(10, int(round(h * sc)))
        down = cv2.resize(out_u8, (lw, lh), interpolation=cv2.INTER_AREA)
        out_u8 = np.asarray(
            cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.uint8
        )

    if rng.random() < 0.30:
        if rng.random() < 0.5:
            out_u8 = np.asarray(
                cv2.GaussianBlur(out_u8, (3, 3), sigmaX=float(rng.uniform(0.35, 1.0))),
                dtype=np.uint8,
            )
        else:
            k = int(rng.choice([3, 5]))
            kern = np.zeros((k, k), dtype=np.float32)
            kern[k // 2, :] = 1.0 / float(k)
            out_u8 = np.asarray(cv2.filter2D(out_u8, -1, kern), dtype=np.uint8)

    if rng.random() < 0.35:
        grad = np.linspace(
            float(rng.uniform(0.72, 1.05)),
            float(rng.uniform(0.72, 1.08)),
            w,
            dtype=np.float32,
        )[None, :, None]
        out_u8 = np.clip(out_u8.astype(np.float32) * grad, 0.0, 255.0).astype(np.uint8)

    if rng.random() < 0.30:
        q = int(rng.integers(38, 86))
        ok, enc = cv2.imencode(".jpg", out_u8, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out_u8 = dec

    if rng.random() < 0.25:
        pw = max(3, int(round(float(rng.uniform(0.03, 0.07)) * w)))
        ph = max(4, int(round(float(rng.uniform(0.15, 0.35)) * h)))
        px = int(rng.integers(0, max(1, w - pw)))
        py = int(rng.integers(0, max(1, h - ph)))
        out_u8[py : py + ph, px : px + pw] = int(rng.integers(30, 190))

    return np.asarray(out_u8, dtype=np.uint8)


class _CachedOcrDataset(Dataset[tuple[Tensor, Tensor, int]]):
    def __init__(
        self,
        crops_bgr: Sequence[np.ndarray],
        labels: Sequence[str],
        *,
        out_wh: tuple[int, int],
        augment: bool,
        strong_augment: bool = False,
        seam_jitter: bool = False,
        estimated_lines: Sequence[int] | None = None,
        raw_crops_bgr: Sequence[np.ndarray | None] | None = None,
        seed: int = 42,
    ) -> None:
        self._crops = list(crops_bgr)
        self._labels = list(labels)
        self._out_wh = out_wh
        self._augment = augment
        self._strong_augment = strong_augment
        self._seam_jitter = seam_jitter
        self._estimated_lines = list(estimated_lines) if estimated_lines is not None else None
        self._raw_crops = list(raw_crops_bgr) if raw_crops_bgr is not None else None
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int) -> None:
        """Reset dataset-local NumPy RNG (used by multi-worker DataLoader init)."""
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self._crops)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, int]:
        th = _require_torch()
        img = self._crops[index]
        if self._augment:
            is_two_line = (
                self._estimated_lines is not None
                and index < len(self._estimated_lines)
                and self._estimated_lines[index] == 2
            )
            if self._seam_jitter and is_two_line and self._rng.random() < 0.50:
                raw_2line = (
                    self._raw_crops[index]
                    if self._raw_crops is not None and index < len(self._raw_crops)
                    else None
                )
                img = _apply_2line_seam_jitter(
                    img, self._rng, raw_2line_bgr=raw_2line, out_wh=self._out_wh
                )
            img = (
                _augment_plate_bgr_strong(img, self._rng)
                if self._strong_augment
                else _augment_plate_bgr(img, self._rng)
            )
        chw = prepare_ocr_input_chw(img, out_wh=self._out_wh)
        target_ids = [_CHAR_TO_CTC_ID[ch] for ch in self._labels[index] if ch in _CHAR_TO_CTC_ID]
        return (
            th.from_numpy(chw),
            th.tensor(target_ids, dtype=th.long),
            len(target_ids),
        )


def _ctc_collate(
    batch: Sequence[tuple[Tensor, Tensor, int]],
) -> tuple[Tensor, Tensor, Tensor]:
    th = _require_torch()
    imgs = th.stack([b[0] for b in batch], dim=0)
    targets = th.cat([b[1] for b in batch], dim=0)
    target_lens = th.tensor([b[2] for b in batch], dtype=th.long)
    return imgs, targets, target_lens


def _prepare_cached_split(
    dataset_dir: Path,
    samples: Sequence[LprCropSample],
    *,
    out_wh: tuple[int, int],
    preprocess: Literal["rectify_4corner", "split_2line", "raw_resize"],
    lpd: OnnxLpdPoseDetector | None,
) -> tuple[list[np.ndarray], list[int], int]:
    crops: list[np.ndarray] = []
    orig_heights: list[int] = []
    rectified_hits = 0
    for s in samples:
        img_path = dataset_dir / s.image_relpath
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise AppError(ErrorCode.CV_DATA_001, f"Failed reading LPR image: {img_path}")
        orig_heights.append(int(bgr.shape[0]))
        if preprocess == "rectify_4corner":
            if lpd is None:
                raise AppError(ErrorCode.CV_MODEL_001, "lpd detector required for rectify_4corner")
            pre, ok = rectify_lpr_crop_with_lpd(bgr, lpd.predict, out_wh=out_wh)
            if ok:
                rectified_hits += 1
        else:
            est: Literal[1, 2] = 2 if s.estimated_lines == 2 else 1
            pre = preprocess_lpr_crop(bgr, est, out_wh=out_wh, mode=preprocess)
        crops.append(pre)
    return crops, orig_heights, rectified_hits


def train_ocr_model(
    cfg: OcrTrainConfig,
    *,
    synth_mix_ratio: float = 0.0,
    stage2_lr_factor: float = 1.0,
    seam_jitter: bool = False,
) -> dict[str, object]:
    """Verify prepared LPR crops, train NanoPlateCRNN with FP32 CTCLoss, and export ONNX."""
    th = _require_torch()
    from traffic_vn.lpr.ocr_model import build_ocr_model, export_ocr_onnx

    if synth_mix_ratio < 0.0:
        raise AppError(
            ErrorCode.CV_DATA_001, f"synth_mix_ratio must be >= 0, got {synth_mix_ratio}"
        )
    if stage2_lr_factor <= 0.0:
        raise AppError(
            ErrorCode.CV_DATA_001, f"stage2_lr_factor must be > 0, got {stage2_lr_factor}"
        )

    dataset_dir = Path(cfg.dataset_dir)
    samples = verify_lpr_dataset(dataset_dir)
    train_samples = [s for s in samples if s.split == "train" and len(s.plate_text_norm) > 0]
    val_samples = [s for s in samples if s.split == "val" and len(s.plate_text_norm) > 0]
    if not train_samples or not val_samples:
        raise AppError(ErrorCode.CV_DATA_001, "Empty train/val samples in LPR dataset")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    th.manual_seed(cfg.seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(cfg.seed)

    lpd: OnnxLpdPoseDetector | None = None
    if cfg.preprocess == "rectify_4corner":
        lpd = OnnxLpdPoseDetector(
            cfg.lpd_onnx,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            conf_floor=0.15,
        )
        lpd.warmup(2)

    out_wh = (cfg.out_w, cfg.out_h)
    train_crops, _, tr_rect_hits = _prepare_cached_split(
        dataset_dir, train_samples, out_wh=out_wh, preprocess=cfg.preprocess, lpd=lpd
    )
    val_crops, val_heights, va_rect_hits = _prepare_cached_split(
        dataset_dir, val_samples, out_wh=out_wh, preprocess=cfg.preprocess, lpd=lpd
    )
    if lpd is not None:
        print(
            f"Pre-rectified 4-corner hits: train={tr_rect_hits}/{len(train_crops)}, "
            f"val={va_rect_hits}/{len(val_crops)}",
            flush=True,
        )

    train_labels = [s.plate_text_norm for s in train_samples]
    train_lines = [int(s.estimated_lines) for s in train_samples]
    raw_train_2line: list[np.ndarray | None] | None = None
    if seam_jitter and cfg.preprocess == "split_2line":
        raw_train_2line = []
        for s in train_samples:
            if s.estimated_lines == 2:
                raw_train_2line.append(cv2.imread(str(dataset_dir / s.image_relpath)))
            else:
                raw_train_2line.append(None)

    synth_mix_count = 0
    if synth_mix_ratio > 0.0:
        synth_mix_count = max(1, int(round(len(train_crops) * float(synth_mix_ratio))))
        mix_crops, mix_labels = generate_synthetic_vn_plates(
            synth_mix_count, out_wh=out_wh, seed=cfg.seed + 202
        )
        train_crops = train_crops + mix_crops
        train_labels = train_labels + mix_labels
        train_lines = train_lines + [2 if len(lbl) >= 9 else 1 for lbl in mix_labels]
        if raw_train_2line is not None:
            raw_train_2line.extend([None] * len(mix_crops))

    train_ds = _CachedOcrDataset(
        train_crops,
        train_labels,
        out_wh=out_wh,
        augment=True,
        strong_augment=cfg.strong_augment,
        seam_jitter=seam_jitter,
        estimated_lines=train_lines,
        raw_crops_bgr=raw_train_2line,
        seed=cfg.seed,
    )
    val_ds = _CachedOcrDataset(
        val_crops,
        [s.plate_text_norm for s in val_samples],
        out_wh=out_wh,
        augment=False,
        seed=cfg.seed,
    )

    pin_mem = bool(th.cuda.is_available())
    train_gen = th.Generator()
    train_gen.manual_seed(cfg.seed)
    worker_init = _seed_ocr_worker if cfg.workers > 0 else None

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch,
        shuffle=True,
        num_workers=cfg.workers,
        collate_fn=_ctc_collate,
        pin_memory=pin_mem,
        worker_init_fn=worker_init,
        generator=train_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch,
        shuffle=False,
        num_workers=cfg.workers,
        collate_fn=_ctc_collate,
        pin_memory=pin_mem,
        worker_init_fn=worker_init,
    )

    device = th.device(cfg.device if th.cuda.is_available() else "cpu")
    model = build_ocr_model(cfg.arch).to(device)
    param_count = sum(int(p.numel()) for p in model.parameters())
    check_nano_budget(param_count, hard_cap=2_000_000)

    ctc_loss = th.nn.CTCLoss(blank=0, zero_infinity=True)

    # Optional Stage 1: synthetic Vietnamese plate pretraining (0 real val leakage).
    if cfg.synth_pretrain_samples > 0 and cfg.synth_pretrain_epochs > 0:
        synth_crops, synth_labels = generate_synthetic_vn_plates(
            cfg.synth_pretrain_samples, out_wh=out_wh, seed=cfg.seed + 101
        )
        synth_ds = _CachedOcrDataset(
            synth_crops,
            synth_labels,
            out_wh=out_wh,
            augment=True,
            strong_augment=True,
            seam_jitter=seam_jitter,
            estimated_lines=[2 if len(lbl) >= 9 else 1 for lbl in synth_labels],
            seed=cfg.seed + 102,
        )
        synth_gen = th.Generator()
        synth_gen.manual_seed(cfg.seed + 101)
        synth_loader = DataLoader(
            synth_ds,
            batch_size=cfg.batch,
            shuffle=True,
            num_workers=cfg.workers,
            collate_fn=_ctc_collate,
            pin_memory=pin_mem,
            worker_init_fn=worker_init,
            generator=synth_gen,
        )
        pre_opt = th.optim.AdamW(model.parameters(), lr=cfg.lr0, weight_decay=cfg.weight_decay)
        pre_sched = th.optim.lr_scheduler.OneCycleLR(
            pre_opt,
            max_lr=cfg.lr0 * 1.2,
            epochs=cfg.synth_pretrain_epochs,
            steps_per_epoch=max(1, len(synth_loader)),
            pct_start=0.15,
        )
        for pre_ep in range(1, cfg.synth_pretrain_epochs + 1):
            model.train()
            pre_loss = 0.0
            pre_batches = 0
            for imgs, targets, target_lens in synth_loader:
                imgs_d = imgs.to(device, non_blocking=True)
                targets_d = targets.to(device, non_blocking=True)
                target_lens_d = target_lens.to(device, non_blocking=True)
                pre_opt.zero_grad(set_to_none=True)
                logits = model(imgs_d).float()
                log_probs = th.log_softmax(logits.permute(1, 0, 2), dim=2)
                input_lens = th.full(
                    (imgs_d.size(0),), logits.size(1), dtype=th.long, device=device
                )
                loss = ctc_loss(log_probs, targets_d, input_lens, target_lens_d)
                loss.backward()
                th.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                pre_opt.step()
                pre_sched.step()
                pre_loss += float(loss.item())
                pre_batches += 1
            if pre_ep == 1 or pre_ep % 5 == 0 or pre_ep == cfg.synth_pretrain_epochs:
                print(
                    f"[synth pretrain {pre_ep:02d}/{cfg.synth_pretrain_epochs}] "
                    f"loss={pre_loss / max(1, pre_batches):.4f}",
                    flush=True,
                )

    stage2_lr = float(cfg.lr0) * float(stage2_lr_factor)
    optimizer = th.optim.AdamW(model.parameters(), lr=stage2_lr, weight_decay=cfg.weight_decay)
    scheduler = th.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=stage2_lr,
        epochs=cfg.epochs,
        steps_per_epoch=max(1, len(train_loader)),
        pct_start=0.15,
    )
    ema_model = copy.deepcopy(model).eval() if cfg.ema_decay > 0.0 else None

    val_targets = [s.plate_text_norm for s in val_samples]
    val_lines = [int(s.estimated_lines) for s in val_samples]

    def _eval_split(net: nn.Module) -> dict[str, float]:
        net.eval()
        preds: list[str] = []
        with th.no_grad():
            for imgs, _t, _tl in val_loader:
                logits_np = net(imgs.to(device, non_blocking=True)).float().cpu().numpy()
                for i in range(logits_np.shape[0]):
                    pred_txt, _, _ = ctc_greedy_decode_with_probs(logits_np[i])
                    preds.append(pred_txt)
        return compute_ocr_eval_metrics(preds, val_targets, val_lines, orig_heights=val_heights)

    out_pt = Path(cfg.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    best_exact = -1.0
    best_exact_h20 = 0.0
    best_cer = 1.0
    best_exact_1l = 0.0
    best_exact_2l = 0.0
    best_epoch = 0
    ema_step = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss_acc = 0.0
        n_batches = 0
        for imgs, targets, target_lens in train_loader:
            imgs_d = imgs.to(device, non_blocking=True)
            targets_d = targets.to(device, non_blocking=True)
            target_lens_d = target_lens.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs_d).float()  # (B, T=40, 38) FP32 for CTC stability
            log_probs = th.log_softmax(logits.permute(1, 0, 2), dim=2)
            input_lens = th.full((imgs_d.size(0),), logits.size(1), dtype=th.long, device=device)
            loss = ctc_loss(log_probs, targets_d, input_lens, target_lens_d)
            loss.backward()
            th.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()
            if ema_model is not None:
                d = compute_ema_decay(float(cfg.ema_decay), ema_step)
                ema_step += 1
                with th.no_grad():
                    for p_ema, p_cur in zip(
                        ema_model.parameters(), model.parameters(), strict=True
                    ):
                        p_ema.data.mul_(d).add_(p_cur.data, alpha=1.0 - d)
                    for b_ema, b_cur in zip(ema_model.buffers(), model.buffers(), strict=True):
                        b_ema.data.copy_(b_cur.data)
            train_loss_acc += float(loss.item())
            n_batches += 1

        cand_net: nn.Module = model
        cand_metrics = _eval_split(model)
        if ema_model is not None:
            ema_metrics = _eval_split(ema_model)
            if ema_metrics["exact_match"] >= cand_metrics["exact_match"]:
                cand_net = ema_model
                cand_metrics = ema_metrics

        cand_rate = cand_metrics["exact_match"]
        cand_h20 = cand_metrics["exact_match_h20"]
        cand_cer = cand_metrics["cer"]
        cand_1l = cand_metrics["exact_match_1line"]
        cand_2l = cand_metrics["exact_match_2line"]
        if cand_rate > best_exact:
            best_exact = cand_rate
            best_exact_h20 = cand_h20
            best_cer = cand_cer
            best_exact_1l = cand_1l
            best_exact_2l = cand_2l
            best_epoch = epoch
            th.save(
                {
                    "model_state": cand_net.state_dict(),
                    "arch": cfg.arch,
                    "preprocess": cfg.preprocess,
                    "val_exact_match": best_exact,
                    "val_exact_match_h20": best_exact_h20,
                    "val_cer": best_cer,
                    "val_exact_match_1line": best_exact_1l,
                    "val_exact_match_2line": best_exact_2l,
                    "epoch": epoch,
                    "param_count": param_count,
                },
                out_pt,
            )
        if epoch == 1 or epoch % 15 == 0 or epoch == cfg.epochs:
            print(
                f"[epoch {epoch:02d}/{cfg.epochs}] loss={train_loss_acc / max(1, n_batches):.4f} "
                f"val_exact={cand_rate:.4f} val_h20={cand_h20:.4f} val_cer={cand_cer:.4f} "
                f"val_1l={cand_1l:.4f} val_2l={cand_2l:.4f} best={best_exact:.4f}",
                flush=True,
            )

    ckpt = th.load(out_pt, map_location="cpu", weights_only=True)
    model.cpu().load_state_dict(ckpt["model_state"])
    out_onnx = export_ocr_onnx(
        model,
        Path(cfg.out_onnx),
        imgsz_wh=out_wh,
        opset=17,
        simplify=True,
        max_params=2_000_000,
        arch=cfg.arch,
    )

    return {
        "arch": cfg.arch,
        "preprocess": cfg.preprocess,
        "out_pt": str(out_pt),
        "out_onnx": str(out_onnx),
        "param_count": param_count,
        "onnx_size_mb": round(out_onnx.stat().st_size / (1024.0 * 1024.0), 4),
        "best_epoch": best_epoch,
        "best_val_exact_match_raw": round(best_exact, 4),
        "best_val_exact_match_h20_raw": round(best_exact_h20, 4),
        "best_val_cer": round(best_cer, 4),
        "best_val_exact_match_1line": round(best_exact_1l, 4),
        "best_val_exact_match_2line": round(best_exact_2l, 4),
        "synth_mix_samples": synth_mix_count,
        "stage2_lr": stage2_lr,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train NanoPlateCRNN OCR model.")
    parser.add_argument("--config", type=Path, default=Path("configs/train/ocr_crnn_nano.yaml"))
    parser.add_argument(
        "--preprocess", choices=["rectify_4corner", "split_2line", "raw_resize"], default=None
    )
    parser.add_argument("--out-pt", type=Path, default=None)
    parser.add_argument("--out-onnx", type=Path, default=None)
    parser.add_argument("--synth-mix-ratio", type=float, default=0.0)
    parser.add_argument("--stage2-lr-factor", type=float, default=1.0)
    parser.add_argument("--seam-jitter", action="store_true")
    args = parser.parse_args(argv)

    raw = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if args.preprocess is not None:
        raw["preprocess"] = args.preprocess
    if args.out_pt is not None:
        raw["out_pt"] = str(args.out_pt)
    if args.out_onnx is not None:
        raw["out_onnx"] = str(args.out_onnx)
    cfg = OcrTrainConfig.model_validate(raw)
    summary = train_ocr_model(
        cfg,
        synth_mix_ratio=args.synth_mix_ratio,
        stage2_lr_factor=args.stage2_lr_factor,
        seam_jitter=args.seam_jitter,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
