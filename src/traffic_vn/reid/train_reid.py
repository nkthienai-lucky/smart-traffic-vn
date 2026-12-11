"""Zero-leakage offline training & export for All-Nano OSNet-AIN x0.5 Dual-Part Re-ID."""

from __future__ import annotations

import contextlib
import json
import random
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxslim
import torch
import torch.nn as nn
import torch.nn.functional as F

from ops.export_nano import build_trt_engine, export_openvino_ir
from traffic_vn.detectors.budget import check_nano_budget, count_onnx_params
from traffic_vn.detectors.onnx_adapter import OnnxNanoDetector
from traffic_vn.reid.embedder import (
    NanoReIDEmbedder,
    detect_embedding_collapse,
    prepare_reid_batch_nchw,
)
from traffic_vn.reid.osnet_model import OSNetAinDualPart, count_model_parameters
from traffic_vn.runtime.backends import create_tensor_runner
from traffic_vn.runtime.ingest import create_video_source
from traffic_vn.schemas import PerspectiveTrackerConfig
from traffic_vn.tracking.perspective_tracker import PerspectiveCBIoUTracker

_TRAIN_CLIPS: tuple[Path, ...] = (
    Path("data/prepared/vn_clips/vid1908_100801_train_01.mp4"),
    Path("data/prepared/vn_clips/vid1908_100801_train_02.mp4"),
    Path("data/prepared/vn_clips/vid2107_101121_train_01.mp4"),
    Path("data/prepared/vn_clips/vid2107_101121_train_02.mp4"),
)
_TRAIN_DET_DATASET = Path("data/prepared/vn_vehicle_v2")
_TEACHER_ONNX = Path("../edge-mtmc-tracker/models/resnet34_veri776.onnx")
_CACHE_DIR = Path("runs/reid_train_cache")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _extract_vn_train_tracklets(
    vehicle_engine: Path,
    *,
    cache_path: Path,
    frame_step: int = 2,
    max_crops_per_track: int = 10,
) -> dict[str, list[np.ndarray]]:
    """Collect pose-diverse tracklet crops strictly from the 4 VN train clips."""
    if cache_path.is_file():
        loaded = np.load(cache_path, allow_pickle=False)
        keys = loaded["keys"].tolist()
        counts = loaded["counts"].tolist()
        imgs = loaded["imgs"]
        out: dict[str, list[np.ndarray]] = {}
        cursor = 0
        for k, cnt in zip(keys, counts, strict=True):
            out[str(k)] = [imgs[cursor + j].copy() for j in range(int(cnt))]
            cursor += int(cnt)
        if out:
            return out

    runner = create_tensor_runner(vehicle_engine, "trt_fp16", hard_cap=3_000_000)
    det = OnnxNanoDetector(
        runner=runner,
        model_name=vehicle_engine.stem,
        class_mode="canonical",
        conf_floor=0.25,
        iou_thres=0.55,
        suppress_riders=True,
    )
    det.warmup(2)

    raw_tracks: dict[str, list[tuple[int, np.ndarray]]] = {}
    for clip in _TRAIN_CLIPS:
        if not clip.is_file():
            continue
        src = create_video_source(clip, ingest_kind="opencv", target_width=1280, target_height=720)
        tracker = PerspectiveCBIoUTracker(
            PerspectiveTrackerConfig(effective_fps=max(5.0, src.fps / float(frame_step)))
        )
        with src:
            for fi, vf in enumerate(src):
                if fi % frame_step != 0:
                    continue
                fr = vf.frame_bgr
                fh, fw = fr.shape[:2]
                dets = det.predict(fr)
                trks = tracker.update(dets, frame_idx=fi, ts_ms=vf.ts_ms, frame_wh=(fw, fh))
                for tr in trks:
                    if tr.time_since_update > 0:
                        continue
                    x1, y1, x2, y2 = tr.xyxy
                    bw, bh = x2 - x1, y2 - y1
                    if bw * bh < 750.0 or min(bw, bh) < 18.0:
                        continue
                    # Skip heavy border truncation
                    if x1 < 4.0 or y1 < 4.0 or x2 > fw - 4.0 or y2 > fh - 4.0:
                        continue
                    key = f"{clip.stem}:{tr.track_id}:{tr.class_id}"
                    buf = raw_tracks.setdefault(key, [])
                    if buf and (fi - buf[-1][0]) < 4:
                        continue
                    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                    ix2, iy2 = min(fw, int(x2)), min(fh, int(y2))
                    crop = cv2.resize(
                        fr[iy1:iy2, ix1:ix2], (192, 256), interpolation=cv2.INTER_AREA
                    )
                    buf.append((fi, crop))

    selected: dict[str, list[np.ndarray]] = {}
    for key, items in raw_tracks.items():
        if len(items) < 4:
            continue
        if len(items) > max_crops_per_track:
            idxs = np.linspace(0, len(items) - 1, max_crops_per_track, dtype=int)
            selected[key] = [items[i][1] for i in idxs]
        else:
            selected[key] = [it[1] for it in items]

    all_keys = sorted(selected)
    counts_arr = np.asarray([len(selected[k]) for k in all_keys], dtype=np.int32)
    flat_imgs = np.stack([im for k in all_keys for im in selected[k]], axis=0).astype(np.uint8)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, keys=np.asarray(all_keys), counts=counts_arr, imgs=flat_imgs)
    return selected


def _extract_rkd_teacher_cache(
    *,
    cache_path: Path,
    max_samples: int = 6000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample diverse train crops from vn_vehicle_v2/images/train and precompute ResNet34 KD."""
    if cache_path.is_file():
        loaded = np.load(cache_path, allow_pickle=False)
        return loaded["crops"], loaded["teacher_embs"]

    img_dir = _TRAIN_DET_DATASET / "images" / "train"
    lbl_dir = _TRAIN_DET_DATASET / "labels" / "train"
    img_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    rng = random.Random(seed)
    rng.shuffle(img_paths)

    crops: list[np.ndarray] = []
    for ip in img_paths:
        if len(crops) >= max_samples:
            break
        lp = lbl_dir / f"{ip.stem}.txt"
        if not lp.is_file():
            continue
        img = cv2.imread(str(ip))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng.shuffle(lines)
        taken = 0
        for ln in lines:
            parts = ln.split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            if cls_id not in {0, 1, 2, 3, 4}:
                continue
            xc, yc, bw_n, bh_n = map(float, parts[1:5])
            bw, bh = bw_n * iw, bh_n * ih
            if bw * bh < 900.0 or min(bw, bh) < 22.0:
                continue
            x1 = max(0, int((xc - 0.5 * bw_n) * iw))
            y1 = max(0, int((yc - 0.5 * bh_n) * ih))
            x2 = min(iw, int((xc + 0.5 * bw_n) * iw))
            y2 = min(ih, int((yc + 0.5 * bh_n) * ih))
            if x2 <= x1 + 10 or y2 <= y1 + 10:
                continue
            crops.append(cv2.resize(img[y1:y2, x1:x2], (192, 256), interpolation=cv2.INTER_AREA))
            taken += 1
            if taken >= 3 or len(crops) >= max_samples:
                break

    crops_arr = np.stack(crops, axis=0).astype(np.uint8)
    teacher_embs = np.zeros((len(crops_arr), 512), dtype=np.float32)

    if _TEACHER_ONNX.is_file():
        import onnxruntime as ort

        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            with contextlib.suppress(Exception):
                preload()
        sess = ort.InferenceSession(
            str(_TEACHER_ONNX),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        in_name = sess.get_inputs()[0].name
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
        for i in range(0, len(crops_arr), 64):
            chunk = crops_arr[i : i + 64]
            # Meta to_rgb=false (BGR ImageNet) at 256x256
            batch_bgr = np.empty((len(chunk), 3, 256, 256), dtype=np.float32)
            for j, im in enumerate(chunk):
                res = cv2.resize(im, (256, 256), interpolation=cv2.INTER_LINEAR)
                batch_bgr[j] = res.transpose(2, 0, 1).astype(np.float32) / 255.0
            normed = np.ascontiguousarray((batch_bgr - mean) / std, dtype=np.float32)
            out = sess.run(None, {in_name: normed})[0]
            norms = np.maximum(1e-12, np.linalg.norm(out, axis=1, keepdims=True))
            teacher_embs[i : i + len(chunk)] = (out / norms).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, crops=crops_arr, teacher_embs=teacher_embs)
    return crops_arr, teacher_embs


def _batch_hard_soft_triplet(emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Soft-margin Batch-Hard Triplet Loss over cosine distances `[0, 2]`."""
    sim = emb @ emb.t()
    dist = torch.clamp(1.0 - sim, min=0.0, max=2.0)
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    n = emb.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=emb.device)
    pos_mask = same & (~eye)
    neg_mask = ~same

    dist_pos = dist.masked_fill(~pos_mask, -1.0)
    hardest_pos = dist_pos.max(dim=1).values
    dist_neg = dist.masked_fill(~neg_mask, 1e4)
    hardest_neg = dist_neg.min(dim=1).values

    valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if not bool(valid.any()):
        return emb.sum() * 0.0
    loss = F.softplus(3.0 * (hardest_pos[valid] - hardest_neg[valid])).mean()
    return loss


def _augment_gpu_batch(x_bchw: torch.Tensor, *, erase_p: float = 0.45) -> torch.Tensor:
    """Fast sync-free GPU augmentations matching day/night/rain/occlusion VN edge distortions."""
    b, _, h, w = x_bchw.shape
    flip_mask = torch.rand(b, 1, 1, 1, device=x_bchw.device) < 0.5
    x_bchw = torch.where(flip_mask, torch.flip(x_bchw, dims=[3]), x_bchw)
    gain = 1.0 + (torch.rand(b, 1, 1, 1, device=x_bchw.device) - 0.5) * 0.45
    bias = (torch.rand(b, 3, 1, 1, device=x_bchw.device) - 0.5) * 0.25
    x_bchw = x_bchw * gain + bias
    # CPU-side RNG avoids GPU synchronization while still randomizing occlusion rectangles.
    if erase_p > 0.0:
        for i in range(b):
            if random.random() < erase_p:
                eh = int(h * random.uniform(0.10, 0.35))
                ew = int(w * random.uniform(0.15, 0.45))
                ey = random.randint(0, max(0, h - eh))
                ex = random.randint(0, max(0, w - ew))
                x_bchw[i, :, ey : ey + eh, ex : ex + ew] = 0.0
    return x_bchw


def _eval_reid_rank1_margin(
    model: OSNetAinDualPart,
    val_tracks: dict[str, list[np.ndarray]],
    device: torch.device,
) -> tuple[float, float, bool]:
    model.eval()
    query_embs: list[np.ndarray] = []
    query_ids: list[str] = []
    gal_embs: list[np.ndarray] = []
    gal_ids: list[str] = []
    with torch.no_grad():
        for tid, crops in sorted(val_tracks.items()):
            mid = max(1, len(crops) // 2)
            q_batch = torch.from_numpy(prepare_reid_batch_nchw(crops[:mid])).to(device)
            g_batch = torch.from_numpy(prepare_reid_batch_nchw(crops[mid:])).to(device)
            q_vec = F.normalize(model(q_batch).mean(dim=0, keepdim=True), p=2, dim=1)
            g_vec = F.normalize(model(g_batch).mean(dim=0, keepdim=True), p=2, dim=1)
            query_embs.append(q_vec[0].cpu().numpy())
            gal_embs.append(g_vec[0].cpu().numpy())
            query_ids.append(tid)
            gal_ids.append(tid)

    q_mat = np.stack(query_embs, axis=0)
    g_mat = np.stack(gal_embs, axis=0)
    sim = q_mat @ g_mat.T
    top1_hits = sum(
        1 for i in range(len(query_ids)) if gal_ids[int(np.argmax(sim[i]))] == query_ids[i]
    )
    rank1 = top1_hits / float(max(1, len(query_ids)))
    diag = np.diag(sim)
    off = sim[~np.eye(len(query_ids), dtype=bool)]
    margin = float(np.mean(diag) - np.mean(off)) if off.size > 0 else 0.0
    collapsed = detect_embedding_collapse(np.vstack([q_mat, g_mat]))
    return round(rank1, 4), round(margin, 4), collapsed


def train_and_export(
    *,
    vehicle_engine: Path = Path("models/trt/yolo11n_vn_v2.fp16.engine"),
    out_pt: Path = Path("models/osnet_ain_x0_5_vn.pt"),
    out_onnx: Path = Path("models/osnet_ain_x0_5_vn.onnx"),
    out_engine: Path = Path("models/trt/osnet_ain_x0_5_vn.fp16.engine"),
    out_openvino: Path = Path("models/openvino/osnet_ain_x0_5_vn.xml"),
    out_report: Path = Path("eval/results/M9_reid_train_and_parity.json"),
    epochs: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    track_map = _extract_vn_train_tracklets(
        vehicle_engine, cache_path=_CACHE_DIR / "vn_train_tracklets.npz"
    )
    all_tids = sorted(track_map)
    rng = random.Random(seed)
    shuffled_tids = list(all_tids)
    rng.shuffle(shuffled_tids)
    val_count = max(20, min(80, len(shuffled_tids) // 8))
    val_tids = set(shuffled_tids[:val_count])
    train_tids = [t for t in shuffled_tids[val_count:] if t not in val_tids]
    val_tracks = {t: track_map[t] for t in sorted(val_tids)}

    rkd_crops, rkd_teacher = _extract_rkd_teacher_cache(
        cache_path=_CACHE_DIR / "rkd_teacher_train.npz"
    )

    model = OSNetAinDualPart(num_classes=len(train_tids)).to(device)
    param_count = count_model_parameters(model)
    assert param_count <= 3_000_000, f"OSNet params {param_count} exceed 3.0M cap"
    kd_proj = nn.Linear(512, 512, bias=False).to(device)

    opt = torch.optim.AdamW(
        list(model.parameters()) + list(kd_proj.parameters()),
        lr=1.2e-3,
        weight_decay=5e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    p_k, k_k = 16, 4
    steps_per_epoch = max(25, min(50, len(train_tids) // p_k))
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    # Pre-pack train & RKD crops into contiguous RGB NCHW uint8 buffers (0 per-step transpose)
    tid_ranges: list[list[int]] = []
    flat_pk_list: list[np.ndarray] = []
    for t in train_tids:
        pool = track_map[t]
        start_i = len(flat_pk_list)
        flat_pk_list.extend(pool)
        tid_ranges.append(list(range(start_i, len(flat_pk_list))))
    pk_rgb_u8 = np.ascontiguousarray(
        np.stack(flat_pk_list, axis=0)[:, :, :, ::-1].transpose(0, 3, 1, 2), dtype=np.uint8
    )
    rkd_rgb_u8 = (
        np.ascontiguousarray(rkd_crops[:, :, :, ::-1].transpose(0, 3, 1, 2), dtype=np.uint8)
        if len(rkd_crops) > 0
        else np.empty((0, 3, 256, 192), dtype=np.uint8)
    )
    print(
        f"[ReID] Preloaded pk={len(pk_rgb_u8)} rkd={len(rkd_rgb_u8)} steps/ep={steps_per_epoch}",
        flush=True,
    )

    best_rank1 = -1.0
    best_state: dict[str, Any] | None = None
    last_loss = 0.0

    for ep in range(epochs):
        t_ep = time.perf_counter()
        model.train()
        kd_proj.train()
        ep_loss_sum = torch.zeros((), device=device)
        for _step in range(steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            chosen_idx = rng.sample(range(len(train_tids)), min(p_k, len(train_tids)))
            pk_indices: list[int] = []
            pk_labels: list[int] = []
            for tid_idx in chosen_idx:
                pk_indices.extend(rng.choices(tid_ranges[tid_idx], k=k_k))
                pk_labels.extend([tid_idx] * k_k)

            x_pk = (
                torch.from_numpy(pk_rgb_u8[pk_indices]).to(
                    device, dtype=torch.float32, non_blocking=True
                )
                / 255.0
            )
            x_pk = _augment_gpu_batch((x_pk - mean_t) / std_t, erase_p=0.45)
            y_pk = torch.tensor(pk_labels, dtype=torch.long, device=device)

            # Pass 1 (PK): separate forward+backward keeps only one autograd graph in VRAM.
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                emb_bf, fg_bf, fu_bf, fl_bf, logits_bf, _ = model.forward_train(x_pk)
            emb = emb_bf.float()
            fg = fg_bf.float()
            fu = fu_bf.float()
            fl = fl_bf.float()
            logits = logits_bf.float()

            loss_id = F.cross_entropy(logits * 16.0, y_pk, label_smoothing=0.1)
            loss_tri = _batch_hard_soft_triplet(emb, y_pk) + 0.25 * (
                _batch_hard_soft_triplet(fg, y_pk)
                + _batch_hard_soft_triplet(fu, y_pk)
                + _batch_hard_soft_triplet(fl, y_pk)
            )
            diff_mask = y_pk.unsqueeze(0) != y_pk.unsqueeze(1)
            sim_pk = emb @ emb.t()
            loss_decorr = 0.10 * (sim_pk[diff_mask] ** 2).mean() if bool(diff_mask.any()) else 0.0
            loss_pk = loss_id + loss_tri + loss_decorr
            loss_pk.backward()  # type: ignore[no-untyped-call, unused-ignore]

            # Pass 2 (RKD + Cosine KD from ResNet34-VeRi776 on vn_vehicle_v2/images/train).
            loss_kd = torch.zeros((), device=device)
            if len(rkd_rgb_u8) >= 32:
                kd_idx = rng.sample(range(len(rkd_rgb_u8)), min(64, len(rkd_rgb_u8)))
                x_kd = (
                    torch.from_numpy(rkd_rgb_u8[kd_idx]).to(
                        device, dtype=torch.float32, non_blocking=True
                    )
                    / 255.0
                )
                x_kd = _augment_gpu_batch((x_kd - mean_t) / std_t, erase_p=0.25)
                emb_t = torch.from_numpy(rkd_teacher[kd_idx]).to(
                    device, dtype=torch.float32, non_blocking=True
                )
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    emb_s_bf = model(x_kd)
                    proj_s_raw = kd_proj(emb_s_bf)
                emb_s = emb_s_bf.float()
                proj_s = F.normalize(proj_s_raw.float(), p=2, dim=1)
                s_s = emb_s @ emb_s.t()
                s_t = emb_t @ emb_t.t()
                loss_rkd = F.smooth_l1_loss(s_s, s_t)
                loss_cos = (1.0 - (proj_s * emb_t).sum(dim=1)).mean()
                loss_kd = 0.6 * loss_rkd + 0.4 * loss_cos
                loss_kd.backward()  # type: ignore[no-untyped-call, unused-ignore]

            opt.step()
            ep_loss_sum = ep_loss_sum + loss_pk.detach().float() + loss_kd.detach().float()

        sched.step()
        last_loss = float(ep_loss_sum.item()) / float(steps_per_epoch)
        ep_sec = time.perf_counter() - t_ep
        if (ep + 1) % 4 == 0 or (ep + 1) == epochs:
            r1, margin, col = _eval_reid_rank1_margin(model, val_tracks, device)
            print(
                f"[ReID ep {ep + 1:02d}/{epochs}] loss={last_loss:.4f} ({ep_sec:.2f}s) "
                f"val_r1={r1:.4f} margin={margin:.4f} col={col}",
                flush=True,
            )
            if not col and r1 >= best_rank1:
                best_rank1 = r1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif (ep + 1) % 2 == 0:
            print(
                f"[ReID ep {ep + 1:02d}/{epochs}] loss={last_loss:.4f} ({ep_sec:.2f}s)",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    val_rank1, val_margin, val_collapsed = _eval_reid_rank1_margin(model, val_tracks, device)
    assert not val_collapsed, "Trained Re-ID model collapsed on held-out VN tracklets"

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "param_count": param_count}, out_pt)

    # Export dynamic ONNX + onnxslim
    model_cpu = OSNetAinDualPart(num_classes=len(train_tids)).eval()
    model_cpu.load_state_dict(model.state_dict())
    del model, kd_proj, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    dummy = torch.randn(1, 3, 256, 192, dtype=torch.float32)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model_cpu,
        (dummy,),
        str(out_onnx),
        input_names=["images"],
        output_names=["embeddings"],
        dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    slimmed = onnxslim.slim(onnx.load(str(out_onnx)))
    onnx.save(slimmed, str(out_onnx))
    onnx_params = count_onnx_params(out_onnx)
    check_nano_budget(onnx_params, out_onnx, hard_cap=3_000_000)

    # Export TensorRT FP16 engine (B=1..32, 256x192) & OpenVINO IR
    build_trt_engine(
        out_onnx,
        out_engine,
        precision="fp16",
        min_batch=1,
        opt_batch=8,
        max_batch=32,
        imgsz_hw=(256, 192),
    )
    export_openvino_ir(out_onnx, out_openvino)

    # CV_MODEL_004 Cosine Parity Verification across PyTorch, ONNX CUDA, TRT FP16, OpenVINO CPU
    test_crops = [val_tracks[t][0] for t in sorted(val_tracks)[:32]]
    if len(test_crops) < 32:
        test_crops = (test_crops * 4)[:32]
    x_np = prepare_reid_batch_nchw(test_crops)
    with torch.no_grad():
        pt_embs = model_cpu(torch.from_numpy(x_np)).numpy()

    emb_onnx = NanoReIDEmbedder(out_onnx, backend="onnx_cpu", hard_cap=3_000_000)
    emb_trt = NanoReIDEmbedder(out_engine, backend="trt_fp16", hard_cap=3_000_000)
    emb_ov = NanoReIDEmbedder(out_openvino, backend="openvino_cpu", hard_cap=3_000_000)

    onnx_embs = emb_onnx.predict_batch(test_crops)
    trt_embs = emb_trt.predict_batch(test_crops)
    ov_embs = emb_ov.predict_batch(test_crops)

    cos_pt_onnx = (pt_embs * onnx_embs).sum(axis=1)
    cos_trt_onnx = (trt_embs * onnx_embs).sum(axis=1)
    cos_ov_onnx = (ov_embs * onnx_embs).sum(axis=1)

    report = {
        "schema_version": "1.0",
        "git_sha": _git_sha(),
        "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "param_count_pt": param_count,
        "param_count_onnx": onnx_params,
        "onnx_size_mb": round(out_onnx.stat().st_size / (1024.0 * 1024.0), 4),
        "engine_size_mb": round(out_engine.stat().st_size / (1024.0 * 1024.0), 4),
        "train_tracklet_ids": len(train_tids),
        "val_tracklet_ids": len(val_tids),
        "rkd_crops": int(len(rkd_crops)),
        "final_loss": round(last_loss, 4),
        "val_rank1": val_rank1,
        "val_pos_neg_cos_margin": val_margin,
        "val_collapsed": val_collapsed,
        "parity_pt_vs_onnx_min_cos": round(float(np.min(cos_pt_onnx)), 6),
        "parity_pt_vs_onnx_mean_cos": round(float(np.mean(cos_pt_onnx)), 6),
        "parity_trt_fp16_vs_onnx_min_cos": round(float(np.min(cos_trt_onnx)), 6),
        "parity_trt_fp16_vs_onnx_mean_cos": round(float(np.mean(cos_trt_onnx)), 6),
        "parity_openvino_vs_onnx_min_cos": round(float(np.min(cos_ov_onnx)), 6),
        "parity_openvino_vs_onnx_mean_cos": round(float(np.mean(cos_ov_onnx)), 6),
        "passed": (
            not val_collapsed
            and float(np.mean(cos_pt_onnx)) >= 0.999
            and float(np.min(cos_trt_onnx)) >= 0.995
            and float(np.min(cos_ov_onnx)) >= 0.999
        ),
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    rep = train_and_export()
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
