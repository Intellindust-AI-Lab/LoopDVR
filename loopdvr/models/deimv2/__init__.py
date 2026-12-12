"""Standalone inference for the four Loop-DEIMv2 COCO checkpoints."""

from torch import nn

from ..decoder_common import group_route
from ..encoder import HybridEncoder
from .backbone import Backbone
from .decoder import Decoder


def group_sizes(bounds):
    sizes = []
    previous = 0
    for start, end in bounds:
        if type(start) is not int or type(end) is not int or start != previous or end <= start:
            raise ValueError(f"Invalid contiguous partition {bounds}")
        sizes.append(end - start)
        previous = end
    return sizes


class LoopDEIMv2(nn.Module):
    def __init__(self, config):
        super().__init__()
        partition = config["partition"]
        backbone = config["backbone"]
        groups = group_sizes(partition["backbone"])
        route = group_route(groups)
        taps = backbone["taps"]
        ends = [end - 1 for _, end in partition["backbone"]]
        if (len(groups) != 6 or len(route) != 12 or len(taps) != 3 or
                taps != sorted(set(taps)) or taps[-1] != 11 or not set(taps).issubset(ends)):
            raise ValueError("Expected six backbone groups with boundaries at all three feature taps")
        size = config["input_size"]
        self.backbone = Backbone(**backbone, route=route)
        self.encoder = HybridEncoder(**config["encoder"], eval_spatial_size=size)
        self.decoder = Decoder(**config["decoder"], eval_spatial_size=size,
                               group_sizes=group_sizes(partition["decoder"]))

    def forward(self, images):
        return self.decoder(self.encoder(self.backbone(images)))
