"""Portable W4/INT8 tensors and convolution metadata for classifiers."""

import math

import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def export_layer(layer):
    """Portable numpy arrays; int4 two's-complement, low nibble first."""
    ws = layer.scale("w")
    q = (layer.weight.float() / ws).round().clamp(-7, 7).to(torch.int8)
    q = F.pad(q, (0, -q.size(1) % layer.tk))
    centers = layer.centers.reshape(-1, layer.tm, layer.tk)
    if hasattr(layer, "log_lut_gain"):
        if layer.centers.ndim != 2:
            raise ValueError("Portable LUT export requires one shared codebook per projection")
        lut = layer.float_table().reshape(-1, 8, layer.tm, q.size(0)).transpose(0, 1)
        ls = layer.lut_scale()
    else:
        lut = torch.einsum(
            "cfk,ngk->cgfn", centers, q.reshape(q.size(0), -1, layer.tk).float()
        )
        lut = lut * ws.flatten()
        ls = lut.abs().amax(dim=(0, 1, 2)).clamp_min(1e-8) / 127
    qp = F.pad(q, (0, q.size(1) % 2)).to(torch.uint8)
    packed = (qp[:, ::2] & 15) | ((qp[:, 1::2] & 15) << 4)
    values = dict(
        packed=packed,
        centers=centers,
        lut=(lut / ls).round().clamp(-127, 127).to(torch.int8),
        lut_scale=ls,
        w_scale=ws.flatten(),
        a_scale=layer.scale("a").reshape(1),
        gamma=layer.gamma.reshape(1),
        bias=layer.bias if layer.bias is not None else torch.zeros_like(ls),
    )
    if getattr(layer, "a_zero_point", None) is not None:
        z = layer.a_zero_point
        if layer.rate != 0 or not -128 <= z <= 127:
            raise ValueError("invalid full-UQ affine export")
        values["a_zero_point"] = torch.tensor([z], dtype=torch.int32, device=q.device)
        values["dot_correction"] = -z * q.sum(dim=1, dtype=torch.int32)
    return {
        k: v.detach().cpu().float().numpy()
        if v.is_floating_point()
        else v.cpu().numpy()
        for k, v in values.items()
    }


def export_projection(module, layer):
    from ..quant.convolution import HybridConv2d

    arrays = export_layer(layer)
    if isinstance(module, HybridConv2d):
        channels = layer.tk // math.prod(module.kernel_size)
        arrays["conv_pattern"] = np.asarray((*module.tile, channels), dtype=np.int32)
    return arrays
