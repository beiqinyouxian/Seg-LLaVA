"""Two-branch MoF-MLP connector from Seg-LLaVA Algorithm 1."""

import torch
from torch import nn

from . import register_connector
from .base import Connector


class SegMoFMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        def projector():
            return nn.Sequential(
                nn.Linear(config.vision_hidden_size, config.hidden_size),
                nn.GELU(),
                nn.Linear(config.hidden_size, config.hidden_size),
            )
        self.image_projector = projector()
        self.mask_projector = projector()

    def forward(self, pair):
        image_features, mask_features = pair
        image_features = self.image_projector(image_features)
        mask_features = self.mask_projector(mask_features)
        if image_features.shape != mask_features.shape:
            raise ValueError(
                "Raw-image and mask feature shapes must match, got "
                f"{tuple(image_features.shape)} and {tuple(mask_features.shape)}"
            )
        # [I0, M0, I1, M1, ...], the staggered feature sequence in Fig. 4.
        return torch.stack((image_features, mask_features), dim=2).flatten(1, 2)


@register_connector("seg_connector")
class SegMoFMLPConnector(Connector):
    def __init__(self, config):
        super().__init__()
        self._connector = SegMoFMLP(config)
