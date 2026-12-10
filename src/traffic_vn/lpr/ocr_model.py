"""Pure-PyTorch Apache-2.0/MIT-clean NanoPlateCRNN OCR model and static ONNX exporter."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import onnx
import torch
from torch import Tensor, nn

from traffic_vn.detectors.budget import check_nano_budget
from traffic_vn.errors import AppError, ErrorCode
from traffic_vn.lpr.grammar import VN_OCR_ALPHABET


class DepthwiseSeparableConv(nn.Module):
    """Lightweight depthwise + pointwise conv block preserving Edge budget."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        stride: int | tuple[int, int] = 1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_ch,
                bias=False,
            ),
            nn.BatchNorm2d(in_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return cast(Tensor, self.net(x))


class ResidualConvBlock(nn.Module):
    """Standard 3x3 residual block for crisp character stroke mixing within Nano budget."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return cast(Tensor, self.act(x + self.block(x)))


class NanoPlateCRNN(nn.Module):
    """~1.47M-param ResNet-Lite CRNN mapping `(B, 3, 40, 160)` RGB to `(B, 40, 38)` CTC logits."""

    def __init__(self, num_classes: int = 1 + len(VN_OCR_ALPHABET)) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            ResidualConvBlock(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            ResidualConvBlock(128),
            nn.Conv2d(128, 192, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            DepthwiseSeparableConv(192, 192, stride=1),
            nn.Conv2d(192, 256, kernel_size=(3, 1), stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.GRU(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.15,
        )
        self.head = nn.Linear(256, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        feat = self.cnn(x)  # (B, 256, 1, 40)
        seq = feat.squeeze(2).permute(0, 2, 1).contiguous()  # (B, 40, 256)
        seq_out, _ = self.rnn(seq)
        return cast(Tensor, self.head(seq_out))  # (B, 40, num_classes)


def export_ocr_onnx(
    model: NanoPlateCRNN,
    out_path: Path,
    *,
    imgsz_wh: tuple[int, int] = (160, 40),
    opset: int = 17,
    simplify: bool = True,
    max_params: int = 2_000_000,
) -> Path:
    """Export `NanoPlateCRNN` as static `(1, 3, 40, 160)` FP32 ONNX with budget guard."""
    param_count = int(sum(p.numel() for p in model.parameters()))
    check_nano_budget(param_count, hard_cap=max_params)

    model_cpu = model.eval().cpu()
    dummy = torch.zeros(1, 3, imgsz_wh[1], imgsz_wh[0], dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".onnx.tmp")

    torch.onnx.export(
        model_cpu,
        (dummy,),
        str(tmp_path),
        input_names=["images"],
        output_names=["logits"],
        opset_version=opset,
        dynamo=False,
    )
    if simplify:
        try:
            import onnxslim

            slimmed = onnxslim.slim(str(tmp_path))
            onnx.save(slimmed, str(out_path))
            tmp_path.unlink(missing_ok=True)
        except ImportError:
            tmp_path.replace(out_path)
    else:
        tmp_path.replace(out_path)

    model_proto = onnx.load(str(out_path))
    onnx.checker.check_model(model_proto)
    if not out_path.is_file():
        raise AppError(ErrorCode.CV_MODEL_001, f"Failed to export OCR ONNX at {out_path}")
    check_nano_budget(param_count, out_path, hard_cap=max_params)
    return out_path
