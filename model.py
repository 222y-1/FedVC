from typing import Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from affinity import PersonalizedAffinity


class VirtualClassHead(nn.Module):
    """Initialize on the server and distribute the same initial state to all sites."""

    def __init__(self, channels: int, real_classes: int, virtual_classes: int):
        super().__init__()
        if min(real_classes, virtual_classes) < 1:
            raise ValueError("Both class sets must contain at least one class.")
        if real_classes + virtual_classes > channels:
            raise ValueError("Pairwise orthogonal class vectors require at least C + V channels.")

        bank = torch.empty(real_classes + virtual_classes, channels, 1, 1)
        nn.init.orthogonal_(bank)
        self.real_weight = nn.Parameter(bank[:real_classes].clone())
        self.register_buffer("virtual_weight", bank[real_classes:].clone())

    def forward(self, features: Tensor) -> Tuple[Tensor, Tensor]:
        """Return real [B,C,H,W] and virtual [B,V,H,W] logits for decoder pixels."""
        pixels = F.normalize(features, dim=1)
        real = F.conv2d(pixels, F.normalize(self.real_weight, dim=1))
        virtual = F.conv2d(pixels, F.normalize(self.virtual_weight, dim=1))
        return real, virtual


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class DecoderStage(nn.Module):
    def __init__(self, in_channels: int, channels: int):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, channels, 2, stride=2)
        self.affinity = PersonalizedAffinity(channels, channels, channels)
        self.fuse = conv_block(2 * channels, channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = self.upsample(x, output_size=skip.size())
        affinity = self.affinity(x, skip)
        return self.fuse(torch.cat((x, affinity), dim=1))


class FedVCUNet(nn.Module):
    """Four encoder scales, with personalized affinity at each decoder scale."""

    def __init__(self, real_classes: int, virtual_classes: int, in_channels: int = 3):
        super().__init__()
        widths = (32, 64, 128, 256, 512)
        self.encoder = nn.ModuleList()
        for width in widths:
            self.encoder.append(conv_block(in_channels, width))
            in_channels = width
        self.decoder = nn.ModuleList(
            DecoderStage(widths[i], widths[i - 1]) for i in range(len(widths) - 1, 0, -1)
        )
        self.head = VirtualClassHead(widths[0], real_classes, virtual_classes)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        skips = []
        for i, stage in enumerate(self.encoder):
            if i:
                x = F.max_pool2d(x, 2)
            x = stage(x)
            skips.append(x)
        for stage, skip in zip(self.decoder, reversed(skips[:-1])):
            x = stage(x, skip)
        return self.head(x)
