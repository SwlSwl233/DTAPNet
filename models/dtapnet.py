"""Outer ADMM unfolding and learnable penalty parameter."""
import torch
from torch import nn

from .priors import PRIORS


class DTAPNet(nn.Module):
    def __init__(self, bands, stages=10, width=16, rank=3, sweeps=3, backbone="unet", order="s-first"):
        super().__init__()
        if min(bands, stages, width, rank, sweeps) < 1 or (order == "x-first" and stages < 2):
            raise ValueError("positive model dimensions required, with at least two stages for x-first")
        if backbone not in PRIORS or order not in ("s-first", "x-first"):
            raise ValueError("unknown prior backbone or update order")
        self.prior = PRIORS[backbone](bands, width, rank, sweeps)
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
