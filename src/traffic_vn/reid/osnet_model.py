"""Offline PyTorch OSNet-AIN x0.5 Dual-Part GeM+BNNeck model (zero ultralytics dependency)."""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        k: int = 3,
        stride: int = 1,
        padding: int = 1,
        *,
        use_in: bool = False,
        relu: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_c, out_c, kernel_size=k, stride=stride, padding=padding, bias=False
        )
        self.norm: nn.Module = (
            nn.InstanceNorm2d(out_c, eps=1e-5, affine=True) if use_in else nn.BatchNorm2d(out_c)
        )
        self.relu = nn.ReLU(inplace=True) if relu else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.relu(self.norm(self.conv(x))))


class _LightConv3x3(nn.Module):
    """Depthwise-separable 3x3 block (pointwise linear -> depthwise 3x3 -> BN -> ReLU)."""

    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(
            out_c, out_c, kernel_size=3, stride=1, padding=1, groups=out_c, bias=False
        )
        self.bn = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.relu(self.bn(self.conv2(self.conv1(x)))))


class _ChannelGate(nn.Module):
    """Unified channel attention gate shared across omni-scale streams."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3), keepdim=True)
        w = F.relu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w))
        return x * w


class _OSBlock(nn.Module):
    """Omni-scale residual block with 4 multi-receptive-field streams and optional AIN."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        *,
        use_in: bool = False,
        bottleneck_reduction: int = 4,
    ) -> None:
        super().__init__()
        mid_c = max(8, out_c // bottleneck_reduction)
        self.conv1 = _ConvBlock(in_c, mid_c, k=1, stride=1, padding=0)
        self.conv2a = _LightConv3x3(mid_c, mid_c)
        self.conv2b = nn.Sequential(_LightConv3x3(mid_c, mid_c), _LightConv3x3(mid_c, mid_c))
        self.conv2c = nn.Sequential(
            _LightConv3x3(mid_c, mid_c),
            _LightConv3x3(mid_c, mid_c),
            _LightConv3x3(mid_c, mid_c),
        )
        self.conv2d = nn.Sequential(
            _LightConv3x3(mid_c, mid_c),
            _LightConv3x3(mid_c, mid_c),
            _LightConv3x3(mid_c, mid_c),
            _LightConv3x3(mid_c, mid_c),
        )
        self.gate = _ChannelGate(mid_c)
        self.conv3 = _ConvBlock(mid_c, out_c, k=1, stride=1, padding=0, use_in=use_in, relu=False)
        self.downsample: nn.Module = (
            _ConvBlock(in_c, out_c, k=1, stride=1, padding=0, relu=False)
            if in_c != out_c
            else nn.Identity()
        )
        self.out_relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.downsample(x)
        x1 = self.conv1(x)
        s1 = self.gate(self.conv2a(x1))
        s2 = self.gate(self.conv2b(x1))
        s3 = self.gate(self.conv2c(x1))
        s4 = self.gate(self.conv2d(x1))
        agg = self.conv3(s1 + s2 + s3 + s4)
        return cast(torch.Tensor, self.out_relu(residual + agg))


class _GeMPool(nn.Module):
    """Generalized Mean Pooling exported cleanly via pow/mean (ONNX & TRT friendly)."""

    def __init__(
        self,
        p: float = 3.0,
        *,
        learnable: bool = True,
        min_p: float = 1.0,
        max_p: float = 10.0,
    ) -> None:
        super().__init__()
        self._min_p = float(min_p)
        self._max_p = float(max_p)
        self.p: nn.Parameter | float
        if learnable:
            self.p = nn.Parameter(torch.full((1,), float(p), dtype=torch.float32))
        else:
            self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.p, nn.Parameter):
            p_val = self.p.clamp(min=self._min_p, max=self._max_p)
            return x.clamp(min=1e-6).pow(p_val).mean(dim=(2, 3)).pow(1.0 / p_val)
        return x.clamp(min=1e-6).pow(self.p).mean(dim=(2, 3)).pow(1.0 / self.p)


class OSNetAinDualPart(nn.Module):
    """All-Nano OSNet-AIN x0.5 with 3-Branch Dual-Part GeM + BNNeck (<= 3.0M params).

    Outputs a 512-d L2-normalized embedding split across:
      - [0:256]   Global appearance (weight sqrt(0.50))
      - [256:384] Upper strip 0..56% (helmet / windshield / cargo, weight sqrt(0.25))
      - [384:512] Lower strip 44..100% (fairing / bumper / wheels, weight sqrt(0.25))
    """

    def __init__(
        self,
        num_classes: int = 1,
        feat_dim: int = 256,
        *,
        learnable_gem: bool = True,
        gem_p: float = 3.0,
    ) -> None:
        super().__init__()
        self.conv1 = _ConvBlock(3, 48, k=7, stride=2, padding=3, use_in=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Stage 2 (with Adaptive InstanceNorm for cross-camera / lighting invariance)
        self.stage2 = nn.Sequential(
            _OSBlock(48, 192, use_in=True),
            _OSBlock(192, 192, use_in=False),
            _ConvBlock(192, 192, k=1, stride=1, padding=0),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        # Stage 3
        self.stage3 = nn.Sequential(
            _OSBlock(192, 288, use_in=True),
            _OSBlock(288, 288, use_in=False),
            _ConvBlock(288, 288, k=1, stride=1, padding=0),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        # Stage 4
        self.stage4 = nn.Sequential(
            _OSBlock(288, 384, use_in=False),
            _OSBlock(384, 384, use_in=False),
            _ConvBlock(384, feat_dim, k=1, stride=1, padding=0),
        )

        self.gem = _GeMPool(p=gem_p, learnable=learnable_gem)
        self.proj_glob = nn.Linear(feat_dim, 256, bias=False)
        self.bn_glob = nn.BatchNorm1d(256)
        self.proj_upper = nn.Linear(feat_dim, 128, bias=False)
        self.bn_upper = nn.BatchNorm1d(128)
        self.proj_lower = nn.Linear(feat_dim, 128, bias=False)
        self.bn_lower = nn.BatchNorm1d(128)

        # Training-only ID classification head & optional auxiliary class+color head
        self.classifier = nn.Linear(512, max(1, int(num_classes)), bias=False)
        self.attr_head = nn.Linear(256, 6 + 11)

    def extract_branches(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute global/upper/lower normalized features and weighted 512-d embedding."""
        x = self.maxpool(self.conv1(x))
        x = self.stage2(x)
        x = self.stage3(x)
        feat = self.stage4(x)  # (B, 256, H_f, W_f) ~ (B, 256, 16, 12) for 256x192

        h_f = feat.shape[2]
        upper_end = max(1, int(math.ceil(0.56 * h_f)))
        lower_start = min(h_f - 1, max(0, int(math.floor(0.44 * h_f))))

        f_glob = F.normalize(self.bn_glob(self.proj_glob(self.gem(feat))), p=2, dim=1)
        f_upper = F.normalize(
            self.bn_upper(self.proj_upper(self.gem(feat[:, :, :upper_end, :]))), p=2, dim=1
        )
        f_lower = F.normalize(
            self.bn_lower(self.proj_lower(self.gem(feat[:, :, lower_start:, :]))), p=2, dim=1
        )
        emb = torch.cat(
            [math.sqrt(0.50) * f_glob, 0.50 * f_upper, 0.50 * f_lower],
            dim=1,
        )
        emb = F.normalize(emb, p=2, dim=1)
        return emb, f_glob, f_upper, f_lower

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Deployment forward returning L2-normalized `(B, 512)` embedding."""
        emb, _, _, _ = self.extract_branches(x)
        return emb

    def forward_train(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Training forward returning embeddings, ID logits, and attribute logits."""
        emb, f_glob, f_upper, f_lower = self.extract_branches(x)
        logits = self.classifier(emb)
        attr_logits = self.attr_head(f_glob)
        return emb, f_glob, f_upper, f_lower, logits, attr_logits


def extract_tta_hflip_embeddings(model: nn.Module, batch_tensor: torch.Tensor) -> torch.Tensor:
    """Extract L2-normalized embeddings averaging original and horizontally flipped views."""
    with torch.no_grad():
        emb_orig = F.normalize(model(batch_tensor), p=2, dim=1)
        emb_flip = F.normalize(model(torch.flip(batch_tensor, dims=[3])), p=2, dim=1)
        return F.normalize(0.5 * (emb_orig + emb_flip), p=2, dim=1)


def count_model_parameters(model: nn.Module) -> int:
    """Count total parameters in a PyTorch module."""
    return sum(int(p.numel()) for p in model.parameters())
