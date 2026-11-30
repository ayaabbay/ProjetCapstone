"""HRNet-W18 landmark localization with an attention-pooled visibility head."""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .hrnet import HRNetW18, build_hrnet_w18


class HRNetWithVisibility(nn.Module):
    """Reuse HRNet heatmaps and pool a per-landmark visibility map at its peak."""

    def __init__(self, num_landmarks=68, visible_bias=2.0):
        super().__init__()
        self.hrnet: HRNetW18 = build_hrnet_w18(num_landmarks)
        input_channels = self.hrnet.head[0].in_channels
        self.visibility_head = nn.Conv2d(
            input_channels, num_landmarks, kernel_size=1, bias=True
        )
        nn.init.kaiming_normal_(
            self.visibility_head.weight, mode="fan_out", nonlinearity="linear"
        )
        nn.init.constant_(self.visibility_head.bias, float(visible_bias))

    def _high_resolution_features(self, images):
        network = self.hrnet
        value = network.relu(network.bn1(network.conv1(images)))
        value = network.relu(network.bn2(network.conv2(value)))
        value = network.layer1(value)
        value = network.stage2(
            network._apply_transitions([value], network.transition1)
        )
        value = network.stage3(
            network._apply_transitions(value, network.transition2)
        )
        value = network.stage4(
            network._apply_transitions(value, network.transition3)
        )
        height, width = value[0].shape[-2:]
        high_resolution = [value[0]]
        high_resolution.extend(
            F.interpolate(
                feature,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
            for feature in value[1:]
        )
        return torch.cat(high_resolution, dim=1)

    def forward(self, images):
        features = self._high_resolution_features(images)
        heatmaps = self.hrnet.head(features)
        visibility_maps = self.visibility_head(features)
        spatial_attention = torch.softmax(
            heatmaps.flatten(start_dim=-2), dim=-1
        ).view_as(heatmaps)
        visibility_logits = (spatial_attention * visibility_maps).sum(
            dim=(-2, -1)
        )
        return heatmaps, visibility_logits


def load_localization_checkpoint(model: HRNetWithVisibility, path):
    """Load the pre-existing localization weights strictly into the HRNet body."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Localization checkpoint must be a mapping")
    state = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state, Mapping):
        raise TypeError("Localization checkpoint state must be a mapping")
    cleaned = {}
    for key, tensor in state.items():
        if not isinstance(key, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError("Localization state must map string keys to tensors")
        name = key.removeprefix("module.")
        if name in cleaned:
            raise ValueError(f"Duplicate localization checkpoint key: {name}")
        cleaned[name] = tensor
    expected = set(model.hrnet.state_dict())
    actual = set(cleaned)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise RuntimeError(
            f"Localization HRNet checkpoint mismatch; missing={missing}, "
            f"unexpected={unexpected}"
        )
    incompatible = model.hrnet.load_state_dict(cleaned, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Strict HRNet load failed: {incompatible}")
    authorized_new_head = [
        "visibility_head.weight",
        "visibility_head.bias",
    ]
    print(f"missing_keys (new visibility head only): {authorized_new_head}")
    print("unexpected_keys: []")
    print("strict HRNet load missing_keys: []")
    print("strict HRNet load unexpected_keys: []")
    return {
        "missing_keys": authorized_new_head,
        "unexpected_keys": [],
        "strict_hrnet": True,
    }


__all__ = [
    "HRNetWithVisibility",
    "build_hrnet_w18",
    "load_localization_checkpoint",
]
