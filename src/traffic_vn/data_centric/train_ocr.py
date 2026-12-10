"""Offline CTC training and ONNX export for NanoPlateCRNN OCR reader."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from traffic_vn.data_centric.qa_gate import verify_lpr_dataset
from traffic_vn.detectors.budget import check_nano_budget
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.lpr.ctc_decode import ctc_greedy_decode_with_probs
from traffic_vn.lpr.grammar import VN_OCR_ALPHABET
from traffic_vn.lpr.ocr_model import NanoPlateCRNN, export_ocr_onnx
from traffic_vn.lpr.ocr_onnx_adapter import prepare_ocr_input_chw
from traffic_vn.lpr.rectify import preprocess_lpr_crop
from traffic_vn.schemas import LprCropSample, OcrTrainConfig

_CHAR_TO_CTC_ID: dict[str, int] = {ch: i + 1 for i, ch in enumerate(VN_OCR_ALPHABET)}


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


class _LprOcrDataset(Dataset[tuple[Tensor, Tensor, int]]):
    def __init__(
        self,
        dataset_dir: Path,
        samples: Sequence[LprCropSample],
        *,
        out_wh: tuple[int, int],
        preprocess: Literal["split_2line", "raw_resize"],
        augment: bool,
        seed: int = 42,
    ) -> None:
        self._dataset_dir = dataset_dir
        self._samples = list(samples)
        self._out_wh = out_wh
        self._preprocess: Literal["split_2line", "raw_resize"] = preprocess
        self._augment = augment
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, int]:
        sample = self._samples[index]
        img_path = self._dataset_dir / sample.image_relpath
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise AppError(ErrorCode.CV_DATA_001, f"Failed reading LPR image: {img_path}")
        est_lines: Literal[1, 2] = 2 if sample.estimated_lines == 2 else 1
        pre = preprocess_lpr_crop(bgr, est_lines, out_wh=self._out_wh, mode=self._preprocess)
        if self._augment:
            pre = _augment_plate_bgr(pre, self._rng)
        chw = prepare_ocr_input_chw(pre, out_wh=self._out_wh)
        target_ids = [_CHAR_TO_CTC_ID[ch] for ch in sample.plate_text_norm if ch in _CHAR_TO_CTC_ID]
        return (
            torch.from_numpy(chw),
            torch.tensor(target_ids, dtype=torch.long),
            len(target_ids),
        )


def _ctc_collate(
    batch: Sequence[tuple[Tensor, Tensor, int]],
) -> tuple[Tensor, Tensor, Tensor]:
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = torch.cat([b[1] for b in batch], dim=0)
    target_lens = torch.tensor([b[2] for b in batch], dtype=torch.long)
    return imgs, targets, target_lens


def train_ocr_model(cfg: OcrTrainConfig) -> dict[str, object]:
    """Verify prepared LPR crops, train NanoPlateCRNN with FP32 CTCLoss, and export ONNX."""
    dataset_dir = Path(cfg.dataset_dir)
    samples = verify_lpr_dataset(dataset_dir)
    train_samples = [s for s in samples if s.split == "train" and len(s.plate_text_norm) > 0]
    val_samples = [s for s in samples if s.split == "val" and len(s.plate_text_norm) > 0]
    if not train_samples or not val_samples:
        raise AppError(ErrorCode.CV_DATA_001, "Empty train/val samples in LPR dataset")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    out_wh = (cfg.out_w, cfg.out_h)
    train_ds = _LprOcrDataset(
        dataset_dir,
        train_samples,
        out_wh=out_wh,
        preprocess=cfg.preprocess,
        augment=True,
        seed=cfg.seed,
    )
    val_ds = _LprOcrDataset(
        dataset_dir,
        val_samples,
        out_wh=out_wh,
        preprocess=cfg.preprocess,
        augment=False,
        seed=cfg.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch,
        shuffle=True,
        num_workers=cfg.workers,
        collate_fn=_ctc_collate,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch,
        shuffle=False,
        num_workers=cfg.workers,
        collate_fn=_ctc_collate,
        pin_memory=True,
    )

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = NanoPlateCRNN().to(device)
    param_count = sum(int(p.numel()) for p in model.parameters())
    check_nano_budget(param_count, hard_cap=2_000_000)

    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr0, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=1e-5
    )

    out_pt = Path(cfg.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    best_exact = -1.0
    best_epoch = 0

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
            log_probs = torch.log_softmax(logits.permute(1, 0, 2), dim=2)
            input_lens = torch.full(
                (imgs_d.size(0),), logits.size(1), dtype=torch.long, device=device
            )
            loss = ctc_loss(log_probs, targets_d, input_lens, target_lens_d)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_loss_acc += float(loss.item())
            n_batches += 1
        scheduler.step()

        model.eval()
        exact_hits = 0
        total_eval = 0
        with torch.no_grad():
            val_offset = 0
            for imgs, _t, _tl in val_loader:
                logits_np = model(imgs.to(device, non_blocking=True)).float().cpu().numpy()
                bs = logits_np.shape[0]
                for i in range(bs):
                    pred_txt, _, _ = ctc_greedy_decode_with_probs(logits_np[i])
                    if pred_txt == val_samples[val_offset + i].plate_text_norm:
                        exact_hits += 1
                    total_eval += 1
                val_offset += bs

        exact_rate = exact_hits / max(1, total_eval)
        if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs:
            print(
                f"[epoch {epoch:02d}/{cfg.epochs}] loss={train_loss_acc / max(1, n_batches):.4f} "
                f"val_exact={exact_rate:.4f} best={max(best_exact, exact_rate):.4f}",
                flush=True,
            )
        if exact_rate > best_exact:
            best_exact = exact_rate
            best_epoch = epoch
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "preprocess": cfg.preprocess,
                    "val_exact_match": best_exact,
                    "epoch": epoch,
                    "param_count": param_count,
                },
                out_pt,
            )

    ckpt = torch.load(out_pt, map_location="cpu", weights_only=True)
    model.cpu().load_state_dict(ckpt["model_state"])
    out_onnx = export_ocr_onnx(
        model,
        Path(cfg.out_onnx),
        imgsz_wh=out_wh,
        opset=17,
        simplify=True,
        max_params=2_000_000,
    )

    return {
        "preprocess": cfg.preprocess,
        "out_pt": str(out_pt),
        "out_onnx": str(out_onnx),
        "param_count": param_count,
        "onnx_size_mb": round(out_onnx.stat().st_size / (1024.0 * 1024.0), 4),
        "best_epoch": best_epoch,
        "best_val_exact_match_raw": round(best_exact, 4),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train NanoPlateCRNN OCR model.")
    parser.add_argument("--config", type=Path, default=Path("configs/train/ocr_crnn_nano.yaml"))
    parser.add_argument("--preprocess", choices=["split_2line", "raw_resize"], default=None)
    parser.add_argument("--out-pt", type=Path, default=None)
    parser.add_argument("--out-onnx", type=Path, default=None)
    args = parser.parse_args(argv)

    raw = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if args.preprocess is not None:
        raw["preprocess"] = args.preprocess
    if args.out_pt is not None:
        raw["out_pt"] = str(args.out_pt)
    if args.out_onnx is not None:
        raw["out_onnx"] = str(args.out_onnx)
    cfg = OcrTrainConfig.model_validate(raw)
    summary = train_ocr_model(cfg)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
