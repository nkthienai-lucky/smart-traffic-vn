"""Pure-PyTorch Apache-2.0/MIT-clean NanoPlateCRNN (v1 & v2) OCR models and ONNX exporter."""

from __future__ import annotations

import json
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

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


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels: int, *, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return cast(Tensor, x * self.fc(x))


class SEResidualBlock(nn.Module):
    """Residual 3x3 conv block with channel attention for degraded/blurred plate strokes."""

    def __init__(self, channels: int, *, reduction: int = 4) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            SEBlock(channels, reduction=reduction),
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


class NanoPlateCRNNv2(nn.Module):
    """~1.88M-param SE-ResNet + Multi-Pool + BiGRU + Residual FFN CRNN for CTC OCR."""

    def __init__(self, num_classes: int = 1 + len(VN_OCR_ALPHABET)) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            SEResidualBlock(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            SEResidualBlock(128),
            nn.Conv2d(128, 160, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
            SEResidualBlock(160),  # (B, 160, 3, 40) for input (B, 3, 40, 160)
        )
        self.avg_pool = nn.AvgPool2d(kernel_size=(3, 1), stride=(1, 1))
        self.max_pool = nn.MaxPool2d(kernel_size=(3, 1), stride=(1, 1))
        self.proj = nn.Sequential(
            nn.Conv2d(320, 256, kernel_size=1, stride=1, padding=0, bias=False),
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
        self.ffn_norm = nn.LayerNorm(256)
        self.ffn = nn.Sequential(
            nn.Linear(256, 192),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(192, 256),
        )
        self.head = nn.Linear(256, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        feat = self.backbone(x)  # (B, 160, 3, 40)
        pooled = torch.cat([self.avg_pool(feat), self.max_pool(feat)], dim=1)  # (B, 320, 1, 40)
        proj = self.proj(pooled)  # (B, 256, 1, 40)
        seq = proj.squeeze(2).permute(0, 2, 1).contiguous()  # (B, 40, 256)
        rnn_out, _ = self.rnn(seq)
        refined = rnn_out + self.ffn(self.ffn_norm(rnn_out))
        return cast(Tensor, self.head(refined))  # (B, 40, num_classes)


def build_ocr_model(
    arch: Literal["v1", "v2"] = "v1",
    *,
    num_classes: int = 1 + len(VN_OCR_ALPHABET),
) -> NanoPlateCRNN | NanoPlateCRNNv2:
    """Instantiate NanoPlateCRNN v1 or v2 within the <= 2.0M OCR parameter budget."""
    if arch == "v2":
        return NanoPlateCRNNv2(num_classes=num_classes)
    return NanoPlateCRNN(num_classes=num_classes)


def export_ocr_onnx(
    model: nn.Module,
    out_path: Path,
    *,
    imgsz_wh: tuple[int, int] = (160, 40),
    opset: int = 17,
    simplify: bool = True,
    max_params: int = 2_000_000,
    arch: Literal["v1", "v2"] | None = None,
) -> Path:
    """Export `NanoPlateCRNN` or `NanoPlateCRNNv2` as dynamic-batch `(B, 3, H, W)` FP32 ONNX."""
    param_count = int(sum(p.numel() for p in model.parameters()))
    check_nano_budget(param_count, hard_cap=max_params)

    resolved_arch: Literal["v1", "v2"] = (
        arch if arch is not None else ("v2" if isinstance(model, NanoPlateCRNNv2) else "v1")
    )
    model_cpu = model.eval().cpu()
    dummy = torch.zeros(1, 3, imgsz_wh[1], imgsz_wh[0], dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".onnx.tmp")

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=DeprecationWarning,
            message=r".*(TorchScript|setup_onnx_logging|The feature will be removed).*",
        )
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            message=r".*(GRU|batch_size other than 1|torch\.onnx).*",
        )
        tracer_warn = getattr(torch.jit, "TracerWarning", None)
        if isinstance(tracer_warn, type) and issubclass(tracer_warn, Warning):
            warnings.filterwarnings("ignore", category=tracer_warn)
        torch.onnx.export(
            model_cpu,
            (dummy,),
            str(tmp_path),
            input_names=["images"],
            output_names=["logits"],
            dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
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

    meta_path = out_path.with_name(f"{out_path.name}.meta.json")
    meta_path.write_text(
        json.dumps(
            {
                "arch": resolved_arch,
                "param_count": param_count,
                "imgsz_hw": [int(imgsz_wh[1]), int(imgsz_wh[0])],
                "created_at_iso": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_path
