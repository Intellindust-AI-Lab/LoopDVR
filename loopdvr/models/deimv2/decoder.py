"""Loop-DEIMv2 detection layers adapted for standalone inference.

Derived from DEIM (copyright 2024 The DEIM Authors) and D-FINE
(copyright 2024 D-FINE Authors). The SwiGLU layer was adapted upstream from DINOv2.
"""

import torch
from torch import nn
from torch.nn import functional as F

from ..decoder_common import Gate, group_route
from ..detection import BoxAttention, BoxQuality, DetectionDecoder
from ..loop_adapter import LoopAdapter


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        value = x.float()
        return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * self.scale


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x):
        gate, value = self.w12(x).chunk(2, -1)
        return self.w3(F.silu(gate) * value)


class DetectionLayer(nn.Module):
    def __init__(self, dim, heads, ffn, points):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm1 = RMSNorm(dim)
        self.cross_attn = BoxAttention(dim, heads, points)
        self.gateway = Gate(dim, norm_layer=RMSNorm)
        self.swish_ffn = SwiGLU(dim, ffn // 2)
        self.norm3 = RMSNorm(dim)

    def forward(self, target, pos, refs, values, shapes):
        query = target + pos
        target = self.norm1(target + self.self_attn(query, query, target)[0])
        target = self.gateway(target, self.cross_attn(target + pos, refs, values, shapes))
        return self.norm3((target + self.swish_ffn(target)).clamp(-65504, 65504))


class BoxGroups(nn.Module):
    def __init__(self, dim, ffn, adapter_dim, heads, points, activation, group_sizes,
                 reg_max, reg_scale, up, mask_head):
        super().__init__()
        self.layer_to_group = group_route(group_sizes)
        self.layers = nn.ModuleList(DetectionLayer(dim, heads, ffn, points) for _ in group_sizes)
        self.step_nlls = nn.ModuleList(LoopAdapter(dim, adapter_dim) for _ in self.layer_to_group)
        self.lqe_layers = nn.ModuleList(BoxQuality(reg_max, activation) for _ in group_sizes)
        self.up, self.reg_scale = up, reg_scale
        self.segmentation_head = mask_head

    @property
    def loop_adapters(self):
        return self.step_nlls


class Decoder(DetectionDecoder):
    groups_type = BoxGroups
    grouped_bbox_heads = True
