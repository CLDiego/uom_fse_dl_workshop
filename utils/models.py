"""
Reference model definitions for the Day 2 sessions.

The notebooks build these models step by step (with fill-in exercises); the
same architectures live here so that catch-up checkpoints can be loaded with
``utils.catch_up(key, model=...)`` and trained by ``tools/train_checkpoints.py``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['DepthwiseSeparableConv', 'MobileNetV1', 'SimpleCNN', 'DoubleConv', 'Down', 'Up', 'UNet',
           'ResNetUNet', 'resnet18_classifier']


# ---------------------------------------------------------------------------- SE05
class SimpleCNN(nn.Module):
    """Two convolution + pooling stages and a small MLP head (SE05 baseline)."""

    def __init__(self, n_classes: int = 6, in_channels: int = 1, image_size: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        n_flat = 16 * (image_size // 4) ** 2
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(n_flat, 32), nn.ReLU(), nn.Linear(32, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


class DepthwiseSeparableConv(nn.Module):
    """MobileNet block: depthwise 3×3 conv (one filter per channel) then pointwise 1×1 conv."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1,
                                   groups=in_channels, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.relu(self.bn1(self.depthwise(x)))
        return F.relu(self.bn2(self.pointwise(x)))


class MobileNetV1(nn.Module):
    """Compact MobileNetV1-style classifier (≈ 135k parameters)."""

    def __init__(self, n_classes: int = 6, in_channels: int = 1, dropout: float = 0.2):
        super().__init__()
        self.entry = nn.Sequential(nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
                                   nn.BatchNorm2d(32), nn.ReLU())
        self.blocks = nn.Sequential(
            DepthwiseSeparableConv(32, 64, stride=1),
            DepthwiseSeparableConv(64, 128, stride=2),
            DepthwiseSeparableConv(128, 128, stride=1),
            DepthwiseSeparableConv(128, 256, stride=2),
            DepthwiseSeparableConv(256, 256, stride=1),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.blocks(self.entry(x)))


def resnet18_classifier(n_classes: int = 6, pretrained: bool = True) -> nn.Module:
    """ImageNet-pretrained ResNet-18 with a new ``n_classes`` head."""
    from torchvision.models import ResNet18_Weights, resnet18
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


# ---------------------------------------------------------------------------- SE06
class DoubleConv(nn.Module):
    """(3×3 conv → BatchNorm → ReLU) × 2, the basic U-Net block."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """Encoder step: halve the resolution, then DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    """Decoder step: upsample, concatenate the skip connection, then DoubleConv."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels // 2 + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """U-Net with four resolution levels. Returns logits (apply ``sigmoid`` for probabilities)."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base: int = 32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.inc = DoubleConv(in_channels, c[0])
        self.down1, self.down2, self.down3, self.down4 = Down(c[0], c[1]), Down(c[1], c[2]), Down(c[2], c[3]), Down(c[3], c[4])
        self.up1, self.up2, self.up3, self.up4 = Up(c[4], c[3], c[3]), Up(c[3], c[2], c[2]), Up(c[2], c[1], c[1]), Up(c[1], c[0], c[0])
        self.outc = nn.Conv2d(c[0], out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


class ResNetUNet(nn.Module):
    """U-Net whose encoder is an (optionally ImageNet-pretrained) ResNet-18.

    Encoder features are taken after ``relu`` (½ resolution, 64 ch), ``layer1``
    (¼, 64), ``layer2`` (⅛, 128), ``layer3`` (1/16, 256) and ``layer4`` (1/32, 512).
    Returns logits at the input resolution.
    """

    def __init__(self, out_channels: int = 1, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)        # 64 ch, 1/2
        self.pool = resnet.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        self.encoder = nn.ModuleList([self.stem, self.layer1, self.layer2, self.layer3, self.layer4])

        self.up4 = Up(512, 256, 256)
        self.up3 = Up(256, 128, 128)
        self.up2 = Up(128, 64, 64)
        self.up1 = Up(64, 64, 64)
        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.head = nn.Sequential(DoubleConv(32, 32), nn.Conv2d(32, out_channels, kernel_size=1))

    def encoder_parameters(self):
        return self.encoder.parameters()

    def decoder_parameters(self):
        encoder_ids = {id(p) for p in self.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in encoder_ids]

    def train(self, mode: bool = True):
        """Keep frozen encoder BatchNorm layers in eval mode so pretrained stats do not drift."""
        super().train(mode)
        if mode and not any(p.requires_grad for p in self.encoder_parameters()):
            for module in self.encoder:
                for m in module.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.eval()
        return self

    def forward(self, x):
        size = x.shape[-2:]
        s0 = self.stem(x)                   # 1/2
        s1 = self.layer1(self.pool(s0))     # 1/4
        s2 = self.layer2(s1)                # 1/8
        s3 = self.layer3(s2)                # 1/16
        s4 = self.layer4(s3)                # 1/32
        x = self.up4(s4, s3)
        x = self.up3(x, s2)
        x = self.up2(x, s1)
        x = self.up1(x, s0)
        x = self.final_up(x)
        if x.shape[-2:] != size:
            x = F.interpolate(x, size=size, mode='bilinear', align_corners=False)
        return self.head(x)
