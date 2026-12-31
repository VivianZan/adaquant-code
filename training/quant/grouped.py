"""Grouped and layer-shared codebooks for QNLI QAT."""

import torch
from torch import nn
from torch.nn import functional as F

from .linear import HybridLinear, ste_quant


def token_blocks(x, tile_rows):
    # Pad each sequence independently. A tile never straddles two examples.
    if x.size(-2) % tile_rows:
        x = F.pad(x, (0, 0, 0, -x.size(-2) % tile_rows))
    return x.reshape(-1, tile_rows, x.size(-1))


def grouped_tokens(x, tile_rows=1):
    blocks = token_blocks(x, tile_rows)
    return (
        blocks.unflatten(-1, (-1, 16))
        .permute(2, 0, 1, 3)
        .reshape(x.size(-1) // 16, len(blocks), tile_rows * 16)
        .contiguous()
    )


def restore_tokens(blocks, x):
    return blocks.reshape(*x.shape[:-2], -1, blocks.size(-1))[..., : x.size(-2), :]


def distances(vectors, centers):
    # [input group, token, center]. Keep zero distances and their gradients finite.
    return torch.cdist(vectors, centers, compute_mode="donot_use_mm_for_euclid_dist")


class GroupedPQ(HybridLinear):
    """2D centers are shared within a Linear, 3D centers are per input group."""

    def __init__(self, projection, centers):
        super().__init__(projection, tm=centers.size(-1) // 16, tk=16, nc=8, rate=1)
        groups = self.weight.shape[1] // 16
        if centers.shape not in ((8, self.tm * 16), (groups, 8, self.tm * 16)):
            raise ValueError(f"Unexpected codebook shape: {centers.shape}")
        self.centers = nn.Parameter(centers)

    def centers_by_group(self):
        # Broadcast the same parameter without storing a copy for each group.
        if self.centers.ndim == 2:
            return self.centers.expand(self.weight.size(1) // 16, -1, -1)
        return self.centers

    def assignment(self, x):
        vectors = grouped_tokens(x, self.tm)
        centers = self.centers_by_group()
        scores = -distances(vectors, centers)
        ids = scores.argmax(-1)
        mask = None
        if self.rate < 1:
            nearest = scores.amax(-1)
            if self.routing == "threshold":
                mask = nearest >= self.gamma
            else:
                per_sample = nearest.T.reshape(x.size(0), -1)
                k = round(self.rate * per_sample.size(1))
                active = torch.zeros_like(per_sample, dtype=torch.bool)
                active.scatter_(1, per_sample.topk(k, dim=1).indices, True)
                mask = active.reshape_as(nearest.T).T
            if getattr(self, "observe_mask", None) is not None:
                self.observe_mask(mask)
        return vectors, centers, scores, ids, mask

    def quantized_input(self, x):
        vectors, centers, scores, ids, mask = self.assignment(x)
        hard = centers.gather(1, ids.unsqueeze(-1).expand_as(vectors))
        if torch.is_grad_enabled():
            soft = torch.bmm((scores / self.temperature).softmax(-1), centers)
            hard = hard.detach() + (soft - soft.detach())
        if mask is not None:
            hard = torch.where(
                mask.unsqueeze(-1), hard, ste_quant(vectors, self.scale("a"), 127)
            )
        blocks = hard.unflatten(-1, (self.tm, 16)).permute(1, 2, 0, 3).flatten(2)
        return restore_tokens(blocks, x)

    def float_table(self):
        ws = self.scale("w")
        normalized = (self.weight / ws).clamp(-7, 7)
        q = normalized + (normalized.round() - normalized).detach()
        groups = q.reshape(q.shape[0], -1, 16).permute(1, 2, 0)
        tiles = self.centers_by_group().reshape(groups.size(0), 8 * self.tm, 16)
        return torch.bmm(tiles, groups) * ws.flatten()

    @torch.no_grad()
    def enable_lut_qat(self):
        if not hasattr(self, "log_lut_gain"):
            base = self.float_table().abs().amax((0, 1)).clamp_min(1e-8) / 127
            self.register_buffer("lut_base", base)
            self.log_lut_gain = nn.Parameter(torch.zeros_like(base))

    def lut_scale(self):
        return self.lut_base * self.log_lut_gain.exp()

    def forward(self, x):
        if not hasattr(self, "log_lut_gain") or not self.rate:
            return super().forward(x)
        table = ste_quant(self.float_table(), self.lut_scale(), 127)
        return self.forward_lut(x, table)

    def forward_lut(self, x, table):
        """Apply a table of partial products using this layer's routing policy."""
        vectors, _, scores, ids, mask = self.assignment(x)
        selectors = F.one_hot(ids.T, num_classes=8).float()
        if scores.requires_grad:
            soft = (scores / self.temperature).softmax(-1).transpose(0, 1)
            selectors = selectors + (soft - soft.detach())
        if mask is not None:
            selectors = selectors * mask.T.unsqueeze(-1)
        summed = selectors.flatten(1) @ table.reshape(-1, self.tm * self.weight.size(0))
        result = restore_tokens(summed.reshape(-1, self.tm, self.weight.size(0)), x)
        if self.bias is not None:
            result = result + self.bias
        if mask is not None:
            uq = ste_quant(vectors, self.scale("a"), 127) * (~mask).unsqueeze(-1)
            blocks = uq.unflatten(-1, (self.tm, 16)).permute(1, 2, 0, 3).flatten(2)
            weight = ste_quant(self.weight, self.scale("w"), 7)
            result = result + F.linear(restore_tokens(blocks, x), weight)
        return result
