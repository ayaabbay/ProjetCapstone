"""HRNet landmark localization frozen while training a richer visibility head."""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from .hrnet_vis import HRNetWithVisibility


class HRNetWithVisibilityFrozen(HRNetWithVisibility):
    """Keep HRNet weights and batch-normalization statistics fixed."""

    def __init__(self, num_landmarks=68, visible_bias=2.0):
        super().__init__(num_landmarks, visible_bias)
        input_channels = self.hrnet.head[0].in_channels + num_landmarks
        self.visibility_head = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_landmarks, kernel_size=1),
        )
        for module in self.visibility_head.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.constant_(self.visibility_head[-1].bias, float(visible_bias))
        self.freeze_localization()

    def freeze_localization(self):
        self.hrnet.requires_grad_(False)
        self.hrnet.eval()
        return self

    def train(self, mode=True):
        super().train(mode)
        self.hrnet.eval()
        return self

    def forward(self, images):
        with torch.no_grad():
            features = self._high_resolution_features(images)
            heatmaps = self.hrnet.head(features)
            fused_features = torch.cat((features, heatmaps), dim=1)
        visibility_maps = self.visibility_head(fused_features)
        attention = torch.softmax(heatmaps.flatten(start_dim=-2), dim=-1)
        attention = attention.view_as(heatmaps)
        visibility_logits = (attention * visibility_maps).sum(dim=(-2, -1))
        return heatmaps, visibility_logits


def load_localization_checkpoint(model: HRNetWithVisibilityFrozen, path):
    """Strictly load every localization key, leaving the new head initialized."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Localization checkpoint must be a mapping")
    state = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state, Mapping):
        raise TypeError("Localization checkpoint state must be a mapping")
    cleaned = {}
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError("Localization state must map string keys to tensors")
        name = key.removeprefix("module.")
        if name in cleaned:
            raise ValueError(f"Duplicate localization checkpoint key: {name}")
        cleaned[name] = value
    expected = set(model.hrnet.state_dict())
    actual = set(cleaned)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise RuntimeError(
            "Strict frozen HRNet checkpoint mismatch; "
            f"missing={missing}, unexpected={unexpected}"
        )
    incompatible = model.hrnet.load_state_dict(cleaned, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Strict frozen HRNet load failed: {incompatible}")
    model.freeze_localization()
    return {
        "strict_hrnet": True,
        "missing_keys": [],
        "unexpected_keys": [],
        "new_visibility_head_keys": sorted(model.visibility_head.state_dict()),
    }


__all__ = ["HRNetWithVisibilityFrozen", "load_localization_checkpoint"]
