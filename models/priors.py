"""Three image priors with injectable DCPAM blocks."""
import torch
from torch import nn
from torch.nn import functional as F

from .dcpam import DCPAM


def conv(input_channels, output_channels):
    return nn.Conv2d(input_channels, output_channels, 3, padding=1)


def block(input_channels, output_channels):
    return nn.Sequential(conv(input_channels, output_channels), nn.LeakyReLU(0.1),
                         conv(output_channels, output_channels), nn.LeakyReLU(0.1))


class DCPAMUNet(nn.Module):
    """U-Net prior with an always-on CP attention block at each decoder stage."""

    def __init__(self, bands, width, rank, sweeps, attention=DCPAM):
        super().__init__()
        self.stem = conv(bands, width)
        self.out = conv(width, bands)
        channels = [width, 2 * width, 4 * width, 8 * width, 8 * width]
        decoder_channels = channels[-2::-1]
        self.down = nn.ModuleList(block(a, b) for a, b in zip(channels, channels[1:]))
        self.up = nn.ModuleList(block(a + b, b) for a, b in zip(channels[:0:-1], decoder_channels))
        self.gates = nn.ModuleList(attention(c, rank, sweeps) for c in decoder_channels)

    def forward(self, value):
        x = F.leaky_relu(self.stem(value), 0.1)
        skips = []
        for down in self.down:
            skips.append(x)
            x = down(F.max_pool2d(x, 2, ceil_mode=True))
        for up, gate, skip in zip(self.up, self.gates, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = up(torch.cat((x, skip), dim=1))
            x = x + gate(x)
        return self.out(x).sigmoid()


class DCPAMResNet(nn.Module):
    """Residual bottleneck prior (Fig. 5)."""

    def __init__(self, bands, width, rank, sweeps, attention=DCPAM):
        super().__init__()
        reduced = max(1, width // 2)
        self.stem = conv(bands, width)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(width, reduced, 1), nn.LeakyReLU(0.1),
            conv(reduced, reduced), nn.LeakyReLU(0.1),
            nn.Conv2d(reduced, width, 1),
        )
        self.attention = attention(width, rank, sweeps)
        self.out = nn.Conv2d(width, bands, 1)

    def forward(self, value):
        x = F.leaky_relu(self.stem(value), 0.1)
        return self.out(x + self.attention(self.bottleneck(x))).sigmoid()


class DCPAMSkipNet(nn.Module):
    """Two downsampling and upsampling levels with projected skip connections."""

    def __init__(self, bands, width, rank, sweeps, attention=DCPAM):
        super().__init__()
        self.stem = conv(bands, width)
        self.down = nn.ModuleList(nn.Conv2d(width, width, 3, stride=2, padding=1) for _ in range(2))
        self.lateral = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(2))
        self.up = nn.ModuleList(conv(2 * width, width) for _ in range(2))
        self.gates = nn.ModuleList(attention(width, rank, sweeps) for _ in range(2))
        self.out = nn.Conv2d(width, bands, 1)

    def forward(self, value):
        x = F.leaky_relu(self.stem(value), 0.1)
        skips = []
        for down in self.down:
            skips.append(x)
            x = F.leaky_relu(down(x), 0.1)
        for up, lateral, gate, skip in zip(self.up, self.lateral, self.gates, reversed(skips)):
            x = F.interpolate(gate(x), size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = F.leaky_relu(up(torch.cat((x, lateral(skip)), dim=1)), 0.1)
        return self.out(x).sigmoid()


PRIORS = {"unet": DCPAMUNet, "resnet": DCPAMResNet, "skip": DCPAMSkipNet}
