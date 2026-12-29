"""Differentiable CP-ALS and DCPAM (Eqs. 1–3)."""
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
