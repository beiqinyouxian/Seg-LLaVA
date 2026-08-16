"""Shared CLIP tower for the raw-image / segmentation-prompt pair."""

import torch
from transformers import CLIPImageProcessor, CLIPVisionModel

from . import register_vision_tower
from .base import VisionTower


@register_vision_tower("segpair")
class SegPairVisionTower(VisionTower):
    """Encode both views with one frozen CLIP, matching Seg-LLaVA Fig. 3/4."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self._vision_tower = CLIPVisionModel(cfg)
        self._image_processor = CLIPImageProcessor.from_pretrained(cfg.model_name_or_path)

    def forward(self, x, **kwargs):
        if x.ndim != 5 or x.size(1) != 2:
            raise ValueError(f"segpair expects [batch, 2, channels, height, width], got {tuple(x.shape)}")
        batch_size = x.size(0)
        flat = x.reshape(batch_size * 2, *x.shape[2:])
        outputs = self._vision_tower(flat, output_hidden_states=True)
        features = outputs.hidden_states[kwargs.get("vision_feature_layer", -2)]
        strategy = kwargs.get("vision_feature_select_strategy", "patch")
        if strategy == "patch":
            features = features[:, 1:]
        elif strategy != "cls_patch":
            raise ValueError(f"Unexpected select feature: {strategy}")
        features = features.reshape(batch_size, 2, features.size(1), features.size(2))
        return features[:, 0], features[:, 1]
