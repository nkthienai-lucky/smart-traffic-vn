"""License-clean ONNX Runtime Nano LPR OCR adapter (zero torch dependency)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from traffic_vn.detectors.budget import check_nano_budget, count_onnx_params
from traffic_vn.detectors.onnx_adapter import create_onnx_session
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.logging_utils import StructuredLogger, get_logger
from traffic_vn.lpr.ctc_decode import ctc_greedy_decode_with_probs
from traffic_vn.lpr.grammar import VN_OCR_ALPHABET, correct_plate_with_grammar
from traffic_vn.schemas import OcrReadResult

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
    """License-clean ONNX Runtime Nano CRNN OCR reader."""

    def __init__(
        self,
        onnx_path: Path | str,
        *,
        providers: Sequence[str] | None = None,
        out_wh: tuple[int, int] = (160, 40),
        logger: StructuredLogger | None = None,
    ) -> None:
        self._onnx_path = Path(onnx_path)
        self._out_wh = out_wh
        self._logger = logger or get_logger("ocr_onnx_detector")

        self._param_count = count_onnx_params(self._onnx_path)
        check_nano_budget(self._param_count, self._onnx_path, hard_cap=_OCR_MAX_PARAMS)

        self._session = create_onnx_session(self._onnx_path, providers=providers)
        self._active_provider = self._session.get_providers()[0]
        inp = self._session.get_inputs()[0]
        out = self._session.get_outputs()[0]
        self._input_name = inp.name
        self._output_name = out.name

        if (
            len(inp.shape) != 4
            or (isinstance(inp.shape[2], int) and inp.shape[2] != out_wh[1])
            or (isinstance(inp.shape[3], int) and inp.shape[3] != out_wh[0])
        ):
            exp = f"(B, 3, {out_wh[1]}, {out_wh[0]})"
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Unexpected OCR ONNX input shape {inp.shape}; expected {exp}",
            )
        expected_cls = 1 + len(VN_OCR_ALPHABET)
        if len(out.shape) != 3 or (isinstance(out.shape[2], int) and out.shape[2] != expected_cls):
            raise AppError(
                ErrorCode.CV_MODEL_001,
                f"Unexpected OCR ONNX output shape {out.shape}; expected (B, T, {expected_cls})",
            )

    @property
    def param_count(self) -> int:
        return self._param_count

    @property
    def backend(self) -> str:
        return f"onnxruntime-ocr:{self._active_provider}"

    def warmup(self, iters: int = 2) -> None:
        dummy = np.zeros((self._out_wh[1], self._out_wh[0], 3), dtype=np.uint8)
        for _ in range(max(1, iters)):
            self.predict(dummy)

    def predict_raw_logits(self, plate_bgr: np.ndarray) -> np.ndarray:
        """Run static `(1, 3, 40, 160)` inference and return `(40, 38)` logits."""
        chw = prepare_ocr_input_chw(plate_bgr, out_wh=self._out_wh)
        raw = self._session.run([self._output_name], {self._input_name: chw[None, ...]})[0]
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 3:
            return np.asarray(arr[0], dtype=np.float32)
        return arr

    def predict_with_probs(self, plate_bgr: np.ndarray) -> tuple[OcrReadResult, np.ndarray]:
        """Decode plate image and return both schema `OcrReadResult` and `(L, 37)` probs."""
        logits = self.predict_raw_logits(plate_bgr)
        raw_text, char_probs, mean_conf = ctc_greedy_decode_with_probs(logits)
        corrected_text, is_valid = correct_plate_with_grammar(raw_text, char_probs=char_probs)
        result = OcrReadResult(
            raw_text=raw_text,
            corrected_text=corrected_text,
            conf=float(np.clip(mean_conf, 0.0, 1.0)),
            is_valid_vn_regex=is_valid,
            char_probs_shape=(int(char_probs.shape[0]), int(char_probs.shape[1])),
        )
        return result, char_probs

    def predict(self, plate_bgr: np.ndarray) -> OcrReadResult:
        res, _ = self.predict_with_probs(plate_bgr)
        return res

    def predict_batch(self, plates_bgr: Sequence[np.ndarray]) -> list[OcrReadResult]:
        return [self.predict(p) for p in plates_bgr]
