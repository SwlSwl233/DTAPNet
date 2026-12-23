import torch
from torch import nn
from torch.nn import functional as F


def cp_als(features, rank, sweeps, ridge=1e-4):
    """Return batched C, H, W factors using regularized CP-ALS."""
    dimensions = features.shape[1:]
    component = torch.arange(rank, device=features.device, dtype=features.dtype)
    factors = []
    for mode, dimension in enumerate(dimensions):
        position = torch.arange(dimension, device=features.device, dtype=features.dtype)
        initial = torch.cos((position[:, None] + 0.5) * (component[None] + 1) * (1.3 + mode) / dimension)
        factors.append(F.normalize(initial, dim=0).expand(features.shape[0], -1, -1))
    eye = torch.eye(rank, device=features.device, dtype=features.dtype)
    contractions = ("bchw,bhr,bwr->bcr", "bchw,bcr,bwr->bhr", "bchw,bcr,bhr->bwr")
    for _ in range(sweeps):
        for mode, expression in enumerate(contractions):
            left, right = (factors[i] for i in range(3) if i != mode)
            gram = (left.mT @ left) * (right.mT @ right)
            cross = torch.einsum(expression, features, left, right)
            factors[mode] = torch.linalg.solve(gram + ridge * eye, cross.mT).mT
        norms = [a.norm(dim=1, keepdim=True).clamp_min(1e-8) for a in factors]
        balance = (norms[0] * norms[1] * norms[2]).pow(1 / 3)
        factors = [factor / norm * balance for factor, norm in zip(factors, norms)]

    channel, height, width = factors
    # Resolve sign ambiguity consistently without changing the CP reconstruction.
    height_sign = torch.where(height.gather(1, height.abs().argmax(1, keepdim=True)) < 0, -1., 1.)
    width_sign = torch.where(width.gather(1, width.abs().argmax(1, keepdim=True)) < 0, -1., 1.)
    return channel * height_sign * width_sign, height * height_sign, width * width_sign


class DCPAM(nn.Module):
    def __init__(self, channels, rank, sweeps):
        super().__init__()
        self.rank, self.sweeps = rank, sweeps
        self.spatial = nn.Conv2d(1, 1, 7, padding=3)
        hidden = max(1, channels // 4)
        self.channel = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(), nn.Linear(hidden, channels))

    def forward(self, features):
        channel, height, width = cp_als(features, self.rank, self.sweeps)
        spatial = self.spatial((height @ width.mT)[:, None]).sigmoid()
        correlation = channel @ torch.cat((height, width), dim=1).mT
        weights = (self.channel(correlation.mean(-1)) + self.channel(correlation.amax(-1))).sigmoid()
        return features * spatial * weights[:, :, None, None]


def conv(input_channels, output_channels, kernel=3, stride=1):
    return nn.Conv2d(input_channels, output_channels, kernel, stride, kernel // 2)


def block(input_channels, output_channels):
    return nn.Sequential(conv(input_channels, output_channels), nn.LeakyReLU(0.1),
                         conv(output_channels, output_channels), nn.LeakyReLU(0.1))


def upsample(x, reference):
    return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)


class Prior(nn.Module):
    def __init__(self, bands, width, rank, sweeps, backbone, attention, attention_at, prior_output):
        super().__init__()
        self.backbone = backbone
        self.stem = conv(bands, width)
        self.out = conv(width, bands, 1 if backbone != "unet" else 3)
        self.prior_output = prior_output
        if prior_output == "residual":
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def gate(channels, index=1):
            enabled = attention and (attention_at is None or index in attention_at)
            return DCPAM(channels, rank, sweeps) if enabled else nn.Identity()

        if backbone == "resnet":
            hidden = max(2, width // 2)
            self.body = nn.Sequential(conv(width, hidden, 1), nn.LeakyReLU(0.1),
                                      conv(hidden, hidden), nn.LeakyReLU(0.1), conv(hidden, width, 1))
            self.gate = gate(width)
        elif backbone == "skip":
            self.down = nn.ModuleList(conv(width, width, stride=2) for _ in range(2))
            self.lateral = nn.ModuleList(conv(width, width, 1) for _ in range(2))
            self.up = nn.ModuleList(conv(2 * width, width) for _ in range(2))
            self.gates = nn.ModuleList(gate(width, index) for index in (1, 2))
        else:
            channels = [width, 2 * width, 4 * width, 8 * width, 8 * width]
            self.down = nn.ModuleList(block(a, b) for a, b in zip(channels, channels[1:]))
            self.up = nn.ModuleList(block(a + b, b) for a, b in zip(channels[:0:-1], channels[-2::-1]))
            self.gates = nn.ModuleList(gate(c, index) for index, c in enumerate(channels[-2::-1], 1))

    def output(self, x, value):
        candidate = self.out(x)
        if self.prior_output == "residual":
            return value + 0.25 * candidate.tanh()
        return candidate.sigmoid()

    def forward(self, value):
        x = F.leaky_relu(self.stem(value), 0.1)
        if self.backbone == "resnet":
            residual = self.body(x)
            return self.output(x + self.gate(residual), value)
        skips = []
        for down in self.down:
            skips.append(x)
            if self.backbone == "unet":
                x = down(F.max_pool2d(x, 2, ceil_mode=True))
            else:
                x = F.leaky_relu(down(x), 0.1)
        for index, (up, gate, skip) in enumerate(zip(self.up, self.gates, reversed(skips))):
            if self.backbone == "skip":
                x = F.leaky_relu(up(torch.cat((upsample(gate(x), skip), self.lateral[index](skip)), 1)), 0.1)
            else:
                x = up(torch.cat((upsample(x, skip), skip), 1))
                if isinstance(gate, DCPAM):
                    x = x + gate(x)
        return self.output(x, value)


class DTAPNet(nn.Module):
    def __init__(self, bands, stages=10, width=16, rank=3, sweeps=3,
                 backbone="unet", attention=True, order="s-first", attention_at=None, prior_output="direct"):
        super().__init__()
        if min(bands, stages, width, rank, sweeps) < 1 or (order == "x-first" and stages < 2):
            raise ValueError("positive model dimensions required, with at least two stages for x-first")
        self.prior = Prior(bands, width, rank, sweeps, backbone, attention, attention_at, prior_output)
        self.log_mu = nn.Parameter(torch.zeros(()))
        self.stages, self.order = stages, order

    def forward(self, observed):
        mu = self.log_mu.clamp(-8, 8).exp()
        x, s = observed, observed
        dual = torch.zeros_like(observed)
        for stage in range(self.stages):
            if self.order == "x-first":
                x = (observed + mu * s + dual) / (1 + mu)
                if stage == self.stages - 1:
                    break
                s = self.prior(x - dual / mu)
            else:
                s = self.prior(x - dual / mu)
                x = (observed + mu * s + dual) / (1 + mu)
            dual = dual + mu * (s - x)
        return x
