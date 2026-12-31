"""Quantization-aware training for three-dimensional convolutional PQ tiles."""

from torch import nn
from torch.nn import functional as F

from ..quant import HybridLinear, ste_quant


def pack_nchw(x, conv, tile):
    kh, kw = conv.kernel_size
    sy, sx = conv.stride
    py, px = conv.padding
    th, tw = tile
    b, _, h, w = x.shape
    oh, ow = (h + 2 * py - kh) // sy + 1, (w + 2 * px - kw) // sx + 1
    patches = F.unfold(x, (kh, kw), padding=(py, px), stride=(sy, sx))
    patches = F.pad(patches.reshape(b, -1, oh, ow), (0, -ow % tw, 0, -oh % th))
    _, k, hp, wp = patches.shape
    return patches.reshape(b, k, hp // th, th, wp // tw, tw).permute(
        0, 2, 4, 3, 5, 1
    ).reshape(b, -1, k), (oh, ow)


def unpack_nchw(matrix, shape, tile):
    oh, ow = shape
    th, tw = tile
    b, _, channels = matrix.shape
    gh, gw = (oh + th - 1) // th, (ow + tw - 1) // tw
    return (
        matrix.reshape(b, gh, gw, th, tw, channels)
        .permute(0, 5, 1, 3, 2, 4)
        .reshape(b, channels, gh * th, gw * tw)[:, :, :oh, :ow]
    )


class HybridConv2d(nn.Module):
    def __init__(self, conv, pattern, rate=0.7, nc=8):
        super().__init__()
        if conv.groups != 1 or conv.dilation != (1, 1) or conv.padding_mode != "zeros":
            raise ValueError(
                "hybrid convolution requires dense undilated zero-padded convolution"
            )
        th, tw, channels = pattern
        self.tile = (th, tw)
        self.stride, self.padding, self.kernel_size = (
            conv.stride,
            conv.padding,
            conv.kernel_size,
        )
        kh, kw = self.kernel_size
        linear = nn.Linear(
            conv.in_channels * kh * kw, conv.out_channels, bias=False, device="meta"
        )
        linear.weight = nn.Parameter(
            conv.weight.detach().flatten(1), requires_grad=conv.weight.requires_grad
        )
        linear.bias = conv.bias
        self.projection = HybridLinear(
            linear, tm=th * tw, tk=channels * kh * kw, nc=nc, rate=rate
        )

    def forward(self, x):
        if self.projection.rate == 0:
            layer = self.projection
            act = ste_quant(x.float(), layer.scale("a"), 127).to(x.dtype)
            w = ste_quant(layer.weight.float(), layer.scale("w"), 7).to(x.dtype)
            return F.conv2d(
                act,
                w.reshape(len(w), x.size(1), *self.kernel_size),
                layer.bias,
                self.stride,
                self.padding,
            )
        a, shape = pack_nchw(x, self, self.tile)
        return unpack_nchw(self.projection(a), shape, self.tile)
