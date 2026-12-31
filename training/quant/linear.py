"""Hybrid activation PQ / A8, symmetric per-output-channel W4."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def ste_quant(x, scale, limit):
    scaled = (x / scale).clamp(-limit, limit)
    rounded = scaled + (scaled.round() - scaled).detach()
    return rounded * scale


def tiles(x, tm, tk):
    m, k = x.shape[-2:]
    x = F.pad(x.reshape(-1, m, k), (0, -k % tk, 0, -m % tm))
    return x.reshape(x.size(0), x.size(1) // tm, tm, x.size(2) // tk, tk).transpose(
        2, 3
    )


def untile(x, shape):
    x = x.transpose(2, 3).flatten(1, 2).flatten(2)
    return x[:, : shape[-2], : shape[-1]].reshape(shape)


def distances(x, centers):
    # Direct differences keep exact matches and deterministic lowest-index ties.
    return torch.cdist(
        x.float(), centers.float(), compute_mode="donot_use_mm_for_euclid_dist"
    )


class HybridLinear(nn.Module):
    def __init__(self, linear, tm=1, tk=16, nc=8, rate=0.7):
        super().__init__()
        if not 0 <= rate <= 1 or min(tm, tk, nc) < 1:
            raise ValueError("invalid tile, centroid count or rate")
        self.weight = linear.weight
        self.bias = linear.bias
        self.tm, self.tk, self.rate = tm, tk, rate
        device = self.weight.device
        self.centers = nn.Parameter(torch.zeros(nc, tm * tk, device=device))
        self.log_a = nn.Parameter(torch.zeros((), device=device))
        self.log_w = nn.Parameter(
            (
                self.weight.detach().float().abs().amax(1, keepdim=True).clamp_min(1e-8)
                / 7
            ).log()
        )
        self.register_buffer("gamma", torch.tensor(0.0, device=device))
        self.temperature = 1.0
        self.routing = "topk"

    @torch.no_grad()
    def enable_direct_scales(self):
        for key in ("a", "w"):
            name = "log_" + key
            self.register_parameter(
                "direct_" + key, nn.Parameter(getattr(self, name).exp())
            )
            delattr(self, name)

    def scale(self, key):
        direct = getattr(self, "direct_" + key, None)
        if direct is not None:
            return direct.clamp_min(1e-8)
        return getattr(self, "log_" + key).exp()

    @torch.no_grad()
    def set_activation_scale(self, value):
        if hasattr(self, "direct_a"):
            self.direct_a.copy_(value.clamp_min(1e-8))
        else:
            self.log_a.copy_(value.log())

    @torch.no_grad()
    def calibrate(self, samples, neighbors=8, rounds=15):
        x = samples.reshape(-1, self.tm * self.tk).float()
        nc = self.centers.size(0)
        if len(x) <= max(nc, neighbors):
            raise ValueError("calibration needs more tiles than centers and neighbors")
        pairwise = distances(x, x)
        pairwise.fill_diagonal_(math.inf)
        density = pairwise.topk(neighbors, largest=False).values.mean(1)
        order = density.argsort()
        count = max(nc, round(self.rate * len(x)))
        dense = x[order[:count]]
        centers = dense[torch.linspace(0, count - 1, nc, device=x.device).long()]
        for _ in range(rounds):
            assignment = distances(dense, centers).argmin(1)
            if x.is_cuda:
                # Floating-point atomic additions can change the last bits of
                # the centroids across repeated fits on the same GPU.
                membership = torch.arange(nc, device=x.device)[:, None] == assignment
                counts = membership.sum(1)
                sums = torch.where(membership[:, :, None], dense[None], 0.0).sum(1)
            else:
                counts = torch.bincount(assignment, minlength=nc)
                sums = torch.zeros_like(centers).index_add_(0, assignment, dense)
            centers = torch.where(
                counts[:, None] > 0, sums / counts[:, None].clamp_min(1), centers
            )
        self.centers.copy_(centers)
        tail = x[order[count:]] if 0 < self.rate < 1 and count < len(x) else x
        self.set_activation_scale(tail.abs().amax().clamp_min(1e-8) / 127)
        return self.update_threshold(x)

    @torch.no_grad()
    def update_threshold(self, x):
        scores = -distances(x, self.centers).amin(1)
        if self.rate in (0, 1):
            self.gamma.fill_(math.inf if self.rate == 0 else -math.inf)
        else:
            self.gamma.copy_(torch.quantile(scores, 1 - self.rate))
        return -scores.mean().item()

    def quantized_input(self, x):
        a = self.scale("a")
        zero = getattr(self, "a_zero_point", None)
        if zero is not None:
            if self.rate != 0:
                raise ValueError("affine A8 is defined only for full UQ projections")
            # Centered code bounds preserve ties-to-even rounding before adding z.
            y = (x.float() / a).clamp(-128 - zero, 127 - zero)
            return ((y + (y.round() - y).detach()) * a).to(x.dtype)
        uq = ste_quant(x.float(), a, 127)
        if self.rate:
            blocks = tiles(x, self.tm, self.tk)
            flat = blocks.reshape(-1, self.tm * self.tk)
            scores = -distances(flat, self.centers)
            best, idx = scores.max(1)
            pq = self.centers[idx]
            if torch.is_grad_enabled():
                soft = (scores / self.temperature).softmax(1) @ self.centers
                pq = pq.detach() + (soft - soft.detach())
            if self.routing == "threshold":
                mask = best >= self.gamma
            else:
                per_sample = best.reshape(blocks.size(0), -1)
                take = round(self.rate * per_sample.size(1))
                mask = torch.zeros_like(per_sample, dtype=torch.bool)
                mask.scatter_(1, per_sample.topk(take, dim=1).indices, True)
                mask = mask.flatten()
            selected = torch.where(
                mask[:, None], pq, tiles(uq, self.tm, self.tk).reshape_as(flat)
            )
            uq = untile(selected.reshape(blocks.shape), x.shape)
        return uq.to(x.dtype)

    def forward(self, x):
        w = ste_quant(self.weight.float(), self.scale("w"), 7).to(x.dtype)
        return F.linear(self.quantized_input(x), w, self.bias)
