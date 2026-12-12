"""DEIMv2 feature taps and spatial prior for the phase-shared inference backbone.

Adapted for standalone inference from DEIMv2 and its ViT-Tiny backbone.
Copyright (c) 2025 The DEIMv2 Authors.
DINOv3 copyright (c) Meta Platforms, Inc. and affiliates.
The upstream ViT-Tiny implementation also credits Hila/RobustViT.
"""

import torch
from torch import nn
from torch.nn import functional as F

from ..loop_adapter import LoopAdapter, MLP
from ..looped_vit import LayerScale, RopeAttention, RopePositionEmbedding


class MaskedQKV(nn.Linear):
    """DINOv3 masks the key bias before computing Q, K and V."""

    def __init__(self, dim, out_features):
        super().__init__(dim, out_features)
        self.register_buffer("bias_mask", torch.ones(out_features))

    def forward(self, x):
        return F.linear(x, self.weight, self.bias * self.bias_mask)


class GatedMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # ViT-S+ uses SwiGLU with 2/3 of its nominal 6x FFN width.
        self.w1 = nn.Linear(dim, 4 * dim)
        self.w2 = nn.Linear(dim, 4 * dim)
        self.w3 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class Block(nn.Module):
    def __init__(self, dim, heads, tiny, gated):
        super().__init__()
        eps = 1e-6 if tiny else 1e-5
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.attn = RopeAttention(dim, heads, qkv_layer=nn.Linear if tiny else MaskedQKV)
        self.ls1 = nn.Identity() if tiny else LayerScale(dim)
        self.ls2 = nn.Identity() if tiny else LayerScale(dim)
        self.mlp = GatedMLP(dim) if gated else MLP(dim, 4 * dim)

    def forward(self, x, rope):
        x = x + self.ls1(self.attn(self.norm1(x), rope))
        return x + self.ls2(self.mlp(self.norm2(x)))


class LoopedTrunk(nn.Module):
    def __init__(self, variant, dim, heads, taps, route):
        super().__init__()
        self.tiny = variant in ("vit_tiny", "vit_tinyplus")
        if not self.tiny and variant not in ("dinov3_vits16", "dinov3_vits16plus"):
            raise ValueError(f"Unknown DEIMv2 backbone {variant!r}")
        self.taps = taps
        self.route = route
        # The released Tiny weights store the ViT under _model; adapters
        # belong to the outer trunk for all four models.
        if self.tiny:
            self._model = nn.Module()
        vit = self._model if self.tiny else self
        vit.patch_embed = nn.Module()
        vit.patch_embed.proj = nn.Conv2d(3, dim, 16, stride=16)
        vit.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        if not self.tiny:
            self.storage_tokens = nn.Parameter(torch.zeros(1, 4, dim))
            self.mask_token = nn.Parameter(torch.zeros(1, dim))
            self.norm = nn.LayerNorm(dim, eps=1e-5)
        vit.rope_embed = RopePositionEmbedding(dim, num_heads=heads)
        vit.blocks = nn.ModuleList(
            Block(dim, heads, self.tiny, variant == "dinov3_vits16plus")
            for _ in range(route[-1] + 1)
        )
        self.step_nlls = nn.ModuleList(LoopAdapter(dim, dim) for _ in route)

    def forward(self, images):
        vit = self._model if self.tiny else self
        patches = vit.patch_embed.proj(images)
        batch, dim, height, width = patches.shape
        prefix = vit.cls_token.expand(batch, -1, -1)
        if not self.tiny:
            prefix = torch.cat((prefix, self.storage_tokens.expand(batch, -1, -1)), dim=1)
        x = torch.cat((prefix, patches.flatten(2).transpose(1, 2)), dim=1)
        rope = vit.rope_embed(H=height, W=width)
        features = []
        for step, group in enumerate(self.route):
            x = self.step_nlls[step](vit.blocks[group](x, rope))
            if step in self.taps:
                tokens = x if self.tiny else self.norm(x)
                spatial = tokens[:, prefix.shape[1]:].transpose(1, 2)
                features.append(spatial.reshape(batch, dim, height, width).contiguous())
        return features


class SpatialPrior(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 2, 1, bias=False),
                                  nn.BatchNorm2d(width), nn.GELU(), nn.MaxPool2d(3, 2, 1))
        def down(src, dst):
            return [nn.Conv2d(src, dst, 3, 2, 1, bias=False), nn.BatchNorm2d(dst)]
        self.conv2 = nn.Sequential(*down(width, 2 * width))
        self.conv3 = nn.Sequential(nn.GELU(), *down(2 * width, 4 * width))
        self.conv4 = nn.Sequential(nn.GELU(), *down(4 * width, 4 * width))

    def forward(self, images):
        fine = self.conv2(self.stem(images))
        mid = self.conv3(fine)
        return fine, mid, self.conv4(mid)


class Backbone(nn.Module):
    def __init__(self, variant, embed_dim, num_heads, taps, sta_width, hidden_dim, route):
        super().__init__()
        self.dinov3 = LoopedTrunk(variant, embed_dim, num_heads, taps, route)
        self.sta = SpatialPrior(sta_width)
        self.convs = nn.ModuleList(nn.Conv2d(embed_dim + n * sta_width, hidden_dim, 1, bias=False)
                                   for n in (2, 4, 4))
        self.norms = nn.ModuleList(nn.BatchNorm2d(hidden_dim) for _ in self.convs)

    def forward(self, images):
        features = []
        for patch, detail, conv, norm in zip(self.dinov3(images), self.sta(images), self.convs, self.norms):
            semantic = F.interpolate(patch, size=detail.shape[-2:], mode="bilinear", align_corners=False)
            features.append(norm(conv(torch.cat((semantic, detail), dim=1))))
        return features
