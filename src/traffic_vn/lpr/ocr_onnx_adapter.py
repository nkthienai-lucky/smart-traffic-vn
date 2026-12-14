"""License-clean ONNX Runtime Nano LPR OCR adapter (zero torch dependency)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.lpr.ctc_decode import (
    ctc_beam_decode_with_grammar,
    ctc_greedy_decode_with_probs,
)
from traffic_vn.lpr.grammar import VN_OCR_ALPHABET, correct_plate_with_grammar
from traffic_vn.schemas import OcrReadResult

if TYPE_CHECKING:
    from traffic_vn.runtime.backends import TensorRunner

_OCR_MAX_PARAMS = 2_000_000


def prepare_ocr_input_chw(plate_bgr: np.ndarray, out_wh: tuple[int, int] = (160, 40)) -> np.ndarray:
    """Convert `(H, W, 3)` uint8 BGR plate image to normalized `(3, 40, 160)` float32 RGB."""
    if plate_bgr.size == 0 or min(plate_bgr.shape[:2]) == 0:
        raise AppError(ErrorCode.CV_LPR_001, "Empty plate image passed to OCR preprocessor")
    if plate_bgr.shape[1] != out_wh[0] or plate_bgr.shape[0] != out_wh[1]:
        interp = cv2.INTER_CUBIC if plate_bgr.shape[0] < out_wh[1] else cv2.INTER_AREA
        resized = cv2.resize(plate_bgr, out_wh, interpolation=interp)
    else:
        resized = plate_bgr
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return np.asarray((chw - 0.5) / 0.5, dtype=np.float32)


class OnnxPlateOcr:
    """License-clean Nano CRNN OCR reader (ONNX Runtime, OpenVINO, TensorRT)."""

    def __init__(
        self,
        onnx_path: Path | str | None = None,
        *,
        providers: Sequence[str] | None = None,
        runner: TensorRunner | None = None,
        out_wh: tuple[int, int] = (160, 40),
        use_beam_search: bool = True,
        beam_width: int = 10,
        logger: StructuredLogger | None = None,
    ) -> None:
        from traffic_vn.runtime.backends import OnnxTensorRunner

        if runner is None and onnx_path is None:
            raise AppError(ErrorCode.CV_MODEL_001, "OnnxPlateOcr needs onnx_path or runner")

        self._onnx_path = Path(onnx_path) if onnx_path is not None else None
        self._out_wh = out_wh
        self._use_beam_search = bool(use_beam_search)
        self._beam_width = max(1, int(beam_width))
        self._logger = logger or get_logger("ocr_onnx_detector")

        if runner is not None:
            self._runner: TensorRunner = runner
        else:
            assert self._onnx_path is not None
            self._runner = OnnxTensorRunner(
                self._onnx_path, providers=providers, hard_cap=_OCR_MAX_PARAMS
            )

        self._param_count = self._runner.param_count or 0
        if self._runner.param_count is not None and self._param_count > _OCR_MAX_PARAMS:
            raise AppError(
                ErrorCode.CV_MODEL_005,
                f"OCR params {self._param_count} exceed cap {_OCR_MAX_PARAMS}",
            )
        self._active_provider = self._runner.backend_name
        in_shape = self._runner.input_shape
        out_shape = self._runner.output_shape

        if (
            len(in_shape) != 4
            or (in_shape[2] is not None and in_shape[2] != out_wh[1])
            or (in_shape[3] is not None and in_shape[3] != out_wh[0])
        ):
            exp = f"(B, 3, {out_wh[1]}, {out_wh[0]})"
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Unexpected OCR input shape {in_shape}; expected {exp}",
            )
        expected_cls = 1 + len(VN_OCR_ALPHABET)
        if len(out_shape) != 3 or (out_shape[2] is not None and out_shape[2] != expected_cls):
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Unexpected OCR output shape {out_shape}; expected (B, T, {expected_cls})",
            )

    @property
    def param_count(self) -> int:
        return self._param_count

    @property
    def backend(self) -> str:
        return f"ocr:{self._runner.backend_name}"

    def warmup(self, iters: int = 2) -> None:
        dummy = np.zeros((self._out_wh[1], self._out_wh[0], 3), dtype=np.uint8)
        for _ in range(max(1, iters)):
            self.predict(dummy)

    def predict_raw_logits(self, plate_bgr: np.ndarray) -> np.ndarray:
        """Run static `(1, 3, 40, 160)` inference and return `(40, 38)` logits."""
        chw = prepare_ocr_input_chw(plate_bgr, out_wh=self._out_wh)
        raw = self._runner.infer(chw[None, ...])
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 3:
            arr = np.asarray(arr[0], dtype=np.float32)
        return np.asarray(np.nan_to_num(arr, nan=0.0, posinf=50.0, neginf=-50.0), dtype=np.float32)

    def predict_with_probs(self, plate_bgr: np.ndarray) -> tuple[OcrReadResult, np.ndarray]:
        """Decode plate image and return both schema `OcrReadResult` and `(L, 37)` probs."""
        logits = self.predict_raw_logits(plate_bgr)
        if self._use_beam_search and self._beam_width > 1:
            raw_text, corrected_text, char_probs, mean_conf, is_valid = (
                ctc_beam_decode_with_grammar(logits, beam_width=self._beam_width)
            )
        else:
            raw_text, char_probs, mean_conf = ctc_greedy_decode_with_probs(logits)
            corrected_text, is_valid = correct_plate_with_grammar(raw_text, char_probs=char_probs)
        conf_val = float(np.clip(mean_conf, 0.0, 1.0)) if math.isfinite(mean_conf) else 0.0
        result = OcrReadResult(
            raw_text=raw_text,
            corrected_text=corrected_text,
            conf=conf_val,
            is_valid_vn_regex=is_valid,
            char_probs_shape=(int(char_probs.shape[0]), int(char_probs.shape[1])),
        )
        return result, char_probs

    def predict(self, plate_bgr: np.ndarray) -> OcrReadResult:
        res, _ = self.predict_with_probs(plate_bgr)
        return res

    def predict_batch(self, plates_bgr: Sequence[np.ndarray]) -> list[OcrReadResult]:
        return [self.predict(p) for p in plates_bgr]
