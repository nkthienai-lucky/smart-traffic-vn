"""License-clean ONNX Runtime Nano detector implementing BaseDetector."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
import onnxruntime as ort

from traffic_vn.detectors.base import (
    pack_detection_batches,
    postprocess_traffic_arrays,
    postprocess_traffic_detections,
    sanitize_raw_detections,
)
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.schemas import Detection

if TYPE_CHECKING:
    from traffic_vn.runtime.backends import TensorRunner

# COCO column indices aligned with CANONICAL_CLASSES 0..5:
# 0: motorbike (COCO 3), 1: car (2), 2: bus (5), 3: truck (7), 4: bicycle (1), 5: person (0)
_CANONICAL_COCO_COLS = np.array([3, 2, 5, 7, 1, 0], dtype=np.int64)


def create_onnx_session(
    onnx_path: Path | str,
    providers: Sequence[str] | None = None,
    *,
    intra_op_num_threads: int | None = None,
    inter_op_num_threads: int | None = None,
) -> ort.InferenceSession:
    """Create an ONNX Runtime InferenceSession, preloading venv CUDA DLLs when requested."""
    available = set(ort.get_available_providers())
    req_providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
    selected = [p for p in req_providers if p in available] or ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in selected:
        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            with contextlib.suppress(Exception):
                preload()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_op_num_threads is not None and int(intra_op_num_threads) > 0:
        opts.intra_op_num_threads = int(intra_op_num_threads)
    if inter_op_num_threads is not None and int(inter_op_num_threads) > 0:
        opts.inter_op_num_threads = int(inter_op_num_threads)
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=selected)


def _resolve_imgsz_hw(new_shape: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(new_shape, int):
        return (int(new_shape), int(new_shape))
    return (int(new_shape[0]), int(new_shape[1]))


def letterbox_image(
    frame_bgr: np.ndarray,
    new_shape: int | tuple[int, int] = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, float, float]:
    """Resize and pad frame to (new_h, new_w) matching Ultralytics LetterBox."""
    target_h, target_w = _resolve_imgsz_hw(new_shape)
    orig_h, orig_w = frame_bgr.shape[:2]
    scale = min(target_h / orig_h, target_w / orig_w)
    new_unpad_w = round(orig_w * scale)
    new_unpad_h = round(orig_h * scale)
    dw = (target_w - new_unpad_w) / 2.0
    dh = (target_h - new_unpad_h) / 2.0

    resized = (
        cv2.resize(frame_bgr, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
        if (orig_w, orig_h) != (new_unpad_w, new_unpad_h)
        else frame_bgr
    )

    top = round(dh - 0.1)
    bottom = round(dh + 0.1)
    left = round(dw - 0.1)
    right = round(dw + 0.1)
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=color,
    )
    return padded, scale, float(left), float(top)


def letterbox_square(
    frame_bgr: np.ndarray,
    new_shape: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, float, float]:
    """Resize and pad frame to square (new_shape, new_shape) matching Ultralytics LetterBox."""
    return letterbox_image(frame_bgr, new_shape=new_shape, color=color)


def decode_yolo_onnx_output(
    raw_output: np.ndarray,
    *,
    orig_wh: tuple[int, int],
    scale: float,
    pad_left: float,
    pad_top: float,
    conf_floor: float = 0.10,
    iou_thres: float = 0.70,
    max_det: int = 500,
    class_mode: Literal["auto", "coco", "canonical"] = "auto",
    agnostic_nms: bool = False,
    logger: StructuredLogger | None = None,
) -> list[Detection]:
    """Decode (84, 8400) COCO or (10, 8400) canonical YOLO ONNX output into Detections."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise AppError(
            ErrorCode.CV_MODEL_001,
            f"Unexpected ONNX output tensor shape {raw_output.shape}",
        )

    num_channels = arr.shape[0]
    if class_mode == "auto":
        if num_channels == 10:
            resolved_mode: Literal["coco", "canonical"] = "canonical"
        elif num_channels == 84:
            resolved_mode = "coco"
        else:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Unsupported YOLO ONNX channel count {num_channels} (expected 10 or 84)",
            )
    elif class_mode == "canonical":
        if num_channels != 10:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"class_mode='canonical' requires 10 channels (4+6), got {num_channels}",
            )
        resolved_mode = "canonical"
    else:
        if num_channels != 84:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"class_mode='coco' requires 84 channels (4+80), got {num_channels}",
            )
        resolved_mode = "coco"

    preds = arr.T  # (8400, C+4)
    cls_scores = (
        preds[:, 4:10] if resolved_mode == "canonical" else preds[:, 4 + _CANONICAL_COCO_COLS]
    )
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(preds)), cls_ids]

    with np.errstate(invalid="ignore"):
        keep_mask = (
            np.isfinite(confs)
            & (confs >= conf_floor)
            & (confs <= 1.0)
            & np.all(np.isfinite(preds[:, :4]), axis=1)
            & (preds[:, 2] > 0.0)
            & (preds[:, 3] > 0.0)
        )
    if not np.any(keep_mask):
        return []

    kept_boxes = preds[keep_mask, :4]
    kept_confs = confs[keep_mask]
    kept_cids = cls_ids[keep_mask]

    cx = kept_boxes[:, 0]
    cy = kept_boxes[:, 1]
    bw = kept_boxes[:, 2]
    bh = kept_boxes[:, 3]
    x1 = cx - 0.5 * bw
    y1 = cy - 0.5 * bh

    nms_boxes = np.stack([x1, y1, bw, bh], axis=1).tolist()
    nms_scores = kept_confs.astype(float).tolist()
    if agnostic_nms:
        indices_raw = cv2.dnn.NMSBoxes(
            nms_boxes,
            nms_scores,
            score_threshold=conf_floor,
            nms_threshold=iou_thres,
        )
    else:
        indices_raw = cv2.dnn.NMSBoxesBatched(
            nms_boxes,
            nms_scores,
            kept_cids.astype(int).tolist(),
            score_threshold=conf_floor,
            nms_threshold=iou_thres,
        )
    if len(indices_raw) == 0:
        return []

    indices = np.asarray(indices_raw, dtype=np.int64).reshape(-1)
    order = indices[np.argsort(-kept_confs[indices])]
    if len(order) > max_det:
        order = order[:max_det]

    sel_cx = cx[order]
    sel_cy = cy[order]
    sel_bw = bw[order]
    sel_bh = bh[order]

    ux1 = (sel_cx - 0.5 * sel_bw - pad_left) / scale
    uy1 = (sel_cy - 0.5 * sel_bh - pad_top) / scale
    ux2 = (sel_cx + 0.5 * sel_bw - pad_left) / scale
    uy2 = (sel_cy + 0.5 * sel_bh - pad_top) / scale
    unletterboxed = np.stack([ux1, uy1, ux2, uy2], axis=1)

    orig_w, orig_h = orig_wh
    return sanitize_raw_detections(
        unletterboxed,
        kept_confs[order],
        kept_cids[order],
        orig_w,
        orig_h,
        logger=logger,
    )


class OnnxNanoDetector:
    """License-clean Nano detector supporting ONNX Runtime, OpenVINO, and TensorRT runners."""

    def __init__(
        self,
        onnx_path: Path | str | None = None,
        *,
        providers: Sequence[str] | None = None,
        runner: TensorRunner | None = None,
        model_name: str | None = None,
        imgsz: int | tuple[int, int] | None = None,
        conf_floor: float = 0.10,
        iou_thres: float = 0.70,
        max_det: int = 500,
        class_mode: Literal["auto", "coco", "canonical"] = "auto",
        agnostic_nms: bool = False,
        traffic_postprocess: bool = False,
        suppress_riders: bool = False,
        conf_floor_by_class: Mapping[int, float] | None = None,
        logger: StructuredLogger | None = None,
    ) -> None:
        from traffic_vn.runtime.backends import OnnxTensorRunner

        if runner is None and onnx_path is None:
            raise AppError(
                ErrorCode.CV_MODEL_001,
                "OnnxNanoDetector requires either onnx_path or runner",
            )
        self._onnx_path = Path(onnx_path) if onnx_path is not None else None
        self._model_name = model_name or (
            self._onnx_path.stem if self._onnx_path is not None else "nano_vehicle"
        )
        self._conf_floor = conf_floor
        self._conf_floor_by_class: dict[int, float] = (
            {int(k): float(v) for k, v in conf_floor_by_class.items()}
            if conf_floor_by_class
            else {}
        )
        self._decode_conf_floor = (
            min(float(conf_floor), min(self._conf_floor_by_class.values()))
            if self._conf_floor_by_class
            else float(conf_floor)
        )
        self._iou_thres = iou_thres
        self._max_det = max_det
        self._class_mode: Literal["auto", "coco", "canonical"] = class_mode
        self._agnostic_nms = bool(agnostic_nms)
        self._traffic_postprocess = bool(traffic_postprocess)
        self._suppress_riders = bool(suppress_riders)
        self._logger = logger or get_logger("onnx_nano_detector")

        if runner is not None:
            self._runner: TensorRunner = runner
        else:
            assert self._onnx_path is not None
            self._runner = OnnxTensorRunner(self._onnx_path, providers=providers)

        in_shape = self._runner.input_shape
        if imgsz is not None:
            self._imgsz_hw = _resolve_imgsz_hw(imgsz)
        elif len(in_shape) == 4 and isinstance(in_shape[2], int) and isinstance(in_shape[3], int):
            self._imgsz_hw = (int(in_shape[2]), int(in_shape[3]))
        else:
            runner_path_raw = getattr(self._runner, "_model_path", None) or getattr(
                self._runner, "_engine_path", None
            )
            runner_path = Path(runner_path_raw) if runner_path_raw is not None else None
            meta_hw = self._read_meta_imgsz_hw(self._onnx_path or runner_path)
            self._imgsz_hw = meta_hw if meta_hw is not None else (640, 640)
        self._imgsz = self._imgsz_hw

        self._param_count = self._runner.param_count or 0
        if self._runner.param_count is not None and self._param_count > 3_000_000:
            raise AppError(
                ErrorCode.CV_MODEL_005,
                f"Detector params {self._param_count} exceed Nano cap 3,000,000",
            )
        self._input_name = self._runner.input_name
        self._output_name = self._runner.output_name
        self._active_provider = self._runner.backend_name

    @staticmethod
    def _read_meta_imgsz_hw(model_path: Path | None) -> tuple[int, int] | None:
        if model_path is None:
            return None
        meta_path = model_path.with_name(f"{model_path.name}.meta.json")
        if not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            hw = meta.get("imgsz_hw")
            if (
                isinstance(hw, list)
                and len(hw) == 2
                and all(isinstance(v, int) and v > 0 for v in hw)
            ):
                return (int(hw[0]), int(hw[1]))
        except (OSError, ValueError):
            return None
        return None

    def _filter_and_postprocess(self, decoded: list[Detection]) -> list[Detection]:
        if self._conf_floor_by_class:
            decoded = [
                d
                for d in decoded
                if d.conf >= self._conf_floor_by_class.get(int(d.class_id), self._conf_floor)
            ]
        if not self._traffic_postprocess:
            return decoded
        return postprocess_traffic_detections(
            decoded,
            same_class_iou_thres=max(0.60, float(self._iou_thres)),
            suppress_riders=self._suppress_riders,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def param_count(self) -> int:
        return self._param_count

    @property
    def backend(self) -> str:
        return self._runner.backend_name

    def warmup(self, iters: int = 2) -> None:
        """Warm up inference backend with blank frames."""
        dummy = np.zeros((self._imgsz_hw[0], self._imgsz_hw[1], 3), dtype=np.uint8)
        for _ in range(max(1, iters)):
            self.predict(dummy)

    def warmup_cuda_graphs(self, batch_sizes: Sequence[int]) -> None:
        """Forward startup CUDA-graph warmup request if underlying runner supports it."""
        fn = getattr(self._runner, "warmup_cuda_graphs", None)
        if callable(fn):
            fn(batch_sizes, imgsz=self._imgsz_hw)

    def _preprocess_blob(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        padded, scale, pad_l, pad_t = letterbox_image(frame_bgr, new_shape=self._imgsz_hw)
        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 255.0,
            size=padded.shape[1::-1],
            swapRB=True,
            crop=False,
        )
        return blob, scale, pad_l, pad_t

    def _preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        blob, scale, pad_l, pad_t = self._preprocess_blob(frame_bgr)
        return blob[0], scale, pad_l, pad_t

    def _ov_packed_params(
        self,
    ) -> tuple[list[int] | None, bool, list[float] | None, dict[str, Any] | None] | None:
        if self._traffic_postprocess and (self._agnostic_nms or float(self._iou_thres) < 0.60):
            return None
        out_shape = self._runner.output_shape
        out_ch = out_shape[1] if len(out_shape) == 3 else None
        if self._class_mode == "canonical":
            if out_ch != 10:
                return None
            class_indices: list[int] | None = None
            remap = False
        elif self._class_mode == "coco":
            if out_ch != 84:
                return None
            class_indices = [3, 2, 5, 7, 1, 0]
            remap = True
        else:
            if out_ch == 10:
                class_indices = None
                remap = False
            elif out_ch == 84:
                class_indices = [3, 2, 5, 7, 1, 0]
                remap = True
            else:
                return None

        conf_by_class = (
            [float(self._conf_floor_by_class.get(cid, self._conf_floor)) for cid in range(6)]
            if self._conf_floor_by_class
            else None
        )
        rules: dict[str, Any] | None = (
            {
                "same_class_iou_thres": max(0.60, float(self._iou_thres)),
                "nested_iou_thres": 0.40,
                "nested_iomin_thres": 0.90,
                "compat_group": [1, 2, 3],
                "cross_group_iou_thres": 0.72,
                "cross_group_nested_iou": 0.60,
                "cross_group_nested_iomin": 0.90,
                "carrier_cids": [0, 4],
                "child_cid": 5 if self._suppress_riders else None,
                "carrier_min_conf": 0.25,
            }
            if self._traffic_postprocess
            else None
        )
        return class_indices, remap, conf_by_class, rules

    def predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Run single-frame inference."""
        return self.predict_batch([frame_bgr])[0]

    def predict_batch(
        self,
        frames_bgr: Sequence[Any],
        *,
        ready_event: Any | None = None,
    ) -> list[list[Detection]]:
        """Run inference over CPU BGR arrays or CUDA RGB frame tensors (zero-copy TRT)."""
        if not frames_bgr:
            return []

        input_shape = self._runner.input_shape
        static_bs = input_shape[0] if input_shape else None
        is_cuda_batch = bool(getattr(frames_bgr[0], "is_cuda", False))
        cuda_batch_fn = getattr(self._runner, "infer_batch_cuda_rgb_letterbox", None)
        if (
            is_cuda_batch
            and callable(cuda_batch_fn)
            and not self._agnostic_nms
            and (static_bs is None or len(frames_bgr) == static_bs)
        ):
            cuda_kwargs: dict[str, Any] = {
                "imgsz": self._imgsz_hw,
                "conf_floor": self._decode_conf_floor,
                "iou_thres": self._iou_thres,
                "max_det": self._max_det,
                "class_mode": self._class_mode,
            }
            if ready_event is not None:
                cuda_kwargs["ready_event"] = ready_event
            batch_res = cuda_batch_fn(frames_bgr, **cuda_kwargs)
            outputs: list[list[Detection]] = []
            for frame, (boxes_xyxy, confs, cids) in zip(frames_bgr, batch_res, strict=True):
                shape = tuple(int(d) for d in frame.shape)
                if len(shape) == 2:
                    fh, fw = (shape[0] * 2) // 3, shape[1]
                elif len(shape) == 3 and shape[0] in (1, 3, 4) and shape[2] not in (1, 3, 4):
                    fh, fw = shape[1], shape[2]
                else:
                    fh, fw = shape[0], shape[1]
                decoded = sanitize_raw_detections(
                    boxes_xyxy,
                    confs,
                    cids,
                    fw,
                    fh,
                    logger=self._logger,
                )
                outputs.append(self._filter_and_postprocess(decoded))
            return outputs

        gpu_batch_fn = getattr(self._runner, "infer_batch_bgr_letterbox", None)
        if (
            callable(gpu_batch_fn)
            and not self._agnostic_nms
            and len(frames_bgr) > 1
            and (static_bs is None or (static_bs > 1 and len(frames_bgr) <= static_bs))
        ):
            batch_res = gpu_batch_fn(
                frames_bgr,
                imgsz=self._imgsz_hw,
                conf_floor=self._decode_conf_floor,
                iou_thres=self._iou_thres,
                max_det=self._max_det,
                class_mode=self._class_mode,
            )
            outputs = []
            for frame, (boxes_xyxy, confs, cids) in zip(frames_bgr, batch_res, strict=True):
                fh, fw = frame.shape[:2]
                decoded = sanitize_raw_detections(
                    boxes_xyxy,
                    confs,
                    cids,
                    fw,
                    fh,
                    logger=self._logger,
                )
                outputs.append(self._filter_and_postprocess(decoded))
            return outputs

        ov_packed_fn = getattr(self._runner, "infer_batch_bgr_letterbox_packed", None)
        if (
            not is_cuda_batch
            and callable(ov_packed_fn)
            and not self._agnostic_nms
            and (static_bs is None or static_bs == 1 or len(frames_bgr) == static_bs)
        ):
            ov_params = self._ov_packed_params()
            if ov_params is not None:
                cls_idx, remap, cbc, rules = ov_params
                boxes_p, cids_p, offsets = ov_packed_fn(
                    frames_bgr,
                    imgsz_hw=self._imgsz_hw,
                    conf_thres=self._decode_conf_floor,
                    iou_thres=self._iou_thres,
                    max_det=self._max_det,
                    agnostic_nms=self._agnostic_nms,
                    class_indices=cls_idx,
                    remap_class_ids=remap,
                    conf_by_class=cbc,
                    rules=rules,
                )
                outputs = []
                for idx, frame in enumerate(frames_bgr):
                    fh, fw = frame.shape[:2]
                    s, e = offsets[idx], offsets[idx + 1]
                    outputs.append(
                        sanitize_raw_detections(
                            boxes_p[s:e, :4],
                            boxes_p[s:e, 4],
                            cids_p[s:e],
                            fw,
                            fh,
                            logger=self._logger,
                        )
                    )
                return outputs

        outputs = []
        if static_bs == 1 or len(frames_bgr) == 1:
            fast_fn = getattr(self._runner, "infer_bgr_letterbox", None)
            for frame in frames_bgr:
                h, w = frame.shape[:2]
                if callable(fast_fn):
                    raw, scale, pad_l, pad_t = fast_fn(frame, imgsz=self._imgsz_hw)
                else:
                    batch, scale, pad_l, pad_t = self._preprocess_blob(frame)
                    raw = self._runner.infer(batch)
                decoded = decode_yolo_onnx_output(
                    raw[0],
                    orig_wh=(w, h),
                    scale=scale,
                    pad_left=pad_l,
                    pad_top=pad_t,
                    conf_floor=self._decode_conf_floor,
                    iou_thres=self._iou_thres,
                    max_det=self._max_det,
                    class_mode=self._class_mode,
                    agnostic_nms=self._agnostic_nms,
                    logger=self._logger,
                )
                outputs.append(self._filter_and_postprocess(decoded))
            return outputs

        metas: list[tuple[int, int, float, float, float]] = []
        batch_list: list[np.ndarray] = []
        for frame in frames_bgr:
            h, w = frame.shape[:2]
            chw, scale, pad_l, pad_t = self._preprocess(frame)
            batch_list.append(chw)
            metas.append((w, h, scale, pad_l, pad_t))
        batch_arr = np.stack(batch_list, axis=0)
        raw_batch = self._runner.infer(batch_arr)
        for raw_single, (w, h, scale, pad_l, pad_t) in zip(raw_batch, metas, strict=True):
            decoded = decode_yolo_onnx_output(
                raw_single,
                orig_wh=(w, h),
                scale=scale,
                pad_left=pad_l,
                pad_top=pad_t,
                conf_floor=self._decode_conf_floor,
                iou_thres=self._iou_thres,
                max_det=self._max_det,
                class_mode=self._class_mode,
                agnostic_nms=self._agnostic_nms,
                logger=self._logger,
            )
            outputs.append(self._filter_and_postprocess(decoded))
        return outputs

    def predict_batch_packed(
        self,
        frames_bgr: Sequence[Any],
        *,
        ready_event: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Run batched inference and return packed `(boxes_f32 [N,5], classes_i64 [N], offsets)`."""
        if not frames_bgr:
            return np.empty((0, 5), dtype=np.float32), np.empty((0,), dtype=np.int64), [0]

        input_shape = self._runner.input_shape
        static_bs = input_shape[0] if input_shape else None
        is_cuda_batch = bool(getattr(frames_bgr[0], "is_cuda", False))
        cuda_batch_fn = getattr(self._runner, "infer_batch_cuda_rgb_letterbox", None)
        gpu_batch_fn = getattr(self._runner, "infer_batch_bgr_letterbox", None)

        raw_batch: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
        if (
            is_cuda_batch
            and callable(cuda_batch_fn)
            and not self._agnostic_nms
            and (static_bs is None or len(frames_bgr) == static_bs)
        ):
            cuda_kwargs: dict[str, Any] = {
                "imgsz": self._imgsz_hw,
                "conf_floor": self._decode_conf_floor,
                "iou_thres": self._iou_thres,
                "max_det": self._max_det,
                "class_mode": self._class_mode,
            }
            if ready_event is not None:
                cuda_kwargs["ready_event"] = ready_event
            raw_batch = cuda_batch_fn(frames_bgr, **cuda_kwargs)
        elif (
            not is_cuda_batch
            and callable(gpu_batch_fn)
            and not self._agnostic_nms
            and len(frames_bgr) > 1
            and (static_bs is None or len(frames_bgr) == static_bs)
        ):
            raw_batch = gpu_batch_fn(
                frames_bgr,
                imgsz=self._imgsz_hw,
                conf_floor=self._decode_conf_floor,
                iou_thres=self._iou_thres,
                max_det=self._max_det,
                class_mode=self._class_mode,
            )

        ov_packed_fn = getattr(self._runner, "infer_batch_bgr_letterbox_packed", None)
        if (
            raw_batch is None
            and not is_cuda_batch
            and callable(ov_packed_fn)
            and not self._agnostic_nms
            and (static_bs is None or static_bs == 1 or len(frames_bgr) == static_bs)
        ):
            ov_params = self._ov_packed_params()
            if ov_params is not None:
                cls_idx, remap, cbc, rules = ov_params
                boxes_p, cids_p, ov_offsets = ov_packed_fn(
                    frames_bgr,
                    imgsz_hw=self._imgsz_hw,
                    conf_thres=self._decode_conf_floor,
                    iou_thres=self._iou_thres,
                    max_det=self._max_det,
                    agnostic_nms=self._agnostic_nms,
                    class_indices=cls_idx,
                    remap_class_ids=remap,
                    conf_by_class=cbc,
                    rules=rules,
                )
                out_b = np.asarray(boxes_p, dtype=np.float32)
                out_c = np.asarray(cids_p, dtype=np.int64)
                off_list = [int(o) for o in ov_offsets]
                if len(out_b) > 0 and not bool(
                    np.all((out_c >= 0) & (out_c <= 5) & (out_b[:, 4] <= 1.0))
                ):
                    new_b: list[np.ndarray] = []
                    new_c: list[np.ndarray] = []
                    new_off = [0]
                    tot = 0
                    for idx in range(len(frames_bgr)):
                        s, e = off_list[idx], off_list[idx + 1]
                        sl_b, sl_c = out_b[s:e], out_c[s:e]
                        keep_m = (sl_c >= 0) & (sl_c <= 5) & (sl_b[:, 4] <= 1.0)
                        if bool(np.any(keep_m)):
                            kb, kc = sl_b[keep_m], sl_c[keep_m]
                            new_b.append(kb)
                            new_c.append(kc)
                            tot += len(kb)
                        new_off.append(tot)
                    if tot == 0:
                        return (
                            np.empty((0, 5), dtype=np.float32),
                            np.empty((0,), dtype=np.int64),
                            new_off,
                        )
                    return np.vstack(new_b), np.concatenate(new_c), new_off
                return out_b, out_c, off_list

        if raw_batch is None:
            return pack_detection_batches(self.predict_batch(frames_bgr, ready_event=ready_event))

        packed_boxes_list: list[np.ndarray] = []
        packed_cids_list: list[np.ndarray] = []
        offsets: list[int] = [0]
        total = 0
        same_iou = max(0.60, float(self._iou_thres))
        for frame, (boxes_xyxy, confs, cids) in zip(frames_bgr, raw_batch, strict=True):
            shape = tuple(int(d) for d in frame.shape)
            if len(shape) == 2:
                fh, fw = (shape[0] * 2) // 3, shape[1]
            elif len(shape) == 3 and shape[0] in (1, 3, 4) and shape[2] not in (1, 3, 4):
                fh, fw = shape[1], shape[2]
            else:
                fh, fw = shape[0], shape[1]
            pb, pc = postprocess_traffic_arrays(
                boxes_xyxy,
                confs,
                cids,
                fw,
                fh,
                conf_floor_by_class=self._conf_floor_by_class or None,
                default_conf_floor=self._conf_floor,
                traffic_postprocess=self._traffic_postprocess,
                same_class_iou_thres=same_iou,
                suppress_riders=self._suppress_riders,
            )
            if len(pb) > 0:
                packed_boxes_list.append(pb)
                packed_cids_list.append(pc)
                total += len(pb)
            offsets.append(total)

        if total == 0:
            return np.empty((0, 5), dtype=np.float32), np.empty((0,), dtype=np.int64), offsets
        return (
            np.concatenate(packed_boxes_list, axis=0),
            np.concatenate(packed_cids_list, axis=0),
            offsets,
        )
