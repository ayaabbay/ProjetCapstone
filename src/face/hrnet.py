"""Configuration-free HRNetV2-W18 for 68-point facial landmark heatmaps.

Architecture adapted independently from HRNet/HRNet-Facial-Landmark-Detection,
``lib/models/hrnet.py`` and ``experiments/300w/face_alignment_300w_hrnet_w18.yaml``.
Upstream: https://github.com/HRNet/HRNet-Facial-Landmark-Detection
Copyright (c) Microsoft (2019), MIT License:

MIT License

Copyright (c) [2019] [Microsoft]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


BN_MOMENTUM = 0.01


def _conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
    )


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = _conv3x3(in_channels, channels, stride)
        self.bn1 = nn.BatchNorm2d(channels, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = _conv3x3(channels, channels)
        self.bn2 = nn.BatchNorm2d(channels, momentum=BN_MOMENTUM)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        output = self.relu(self.bn1(self.conv1(x)))
        output = self.bn2(self.conv2(output))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(output + residual)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(
            channels, channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(channels, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(
            channels, channels * self.expansion, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(channels * self.expansion, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        output = self.relu(self.bn1(self.conv1(x)))
        output = self.relu(self.bn2(self.conv2(output)))
        output = self.bn3(self.conv3(output))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(output + residual)


class HighResolutionModule(nn.Module):
    def __init__(
        self,
        num_branches,
        block,
        num_blocks,
        num_inchannels,
        num_channels,
        multi_scale_output=True,
    ):
        super().__init__()
        self._check_branches(
            num_branches, num_blocks, num_inchannels, num_channels
        )
        self.num_inchannels = list(num_inchannels)
        self.num_branches = num_branches
        self.multi_scale_output = multi_scale_output
        self.branches = self._make_branches(block, num_blocks, num_channels)
        self.fuse_layers = self._make_fuse_layers()
        self.relu = nn.ReLU(inplace=True)

    @staticmethod
    def _check_branches(num_branches, num_blocks, num_inchannels, num_channels):
        if not (
            num_branches == len(num_blocks)
            == len(num_inchannels)
            == len(num_channels)
        ):
            raise ValueError("Branch count and branch configuration lengths differ")

    def _make_one_branch(self, index, block, num_blocks, num_channels):
        downsample = None
        expanded_channels = num_channels[index] * block.expansion
        if self.num_inchannels[index] != expanded_channels:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.num_inchannels[index],
                    expanded_channels,
                    kernel_size=1,
                    stride=1,
                    bias=False,
                ),
                nn.BatchNorm2d(expanded_channels, momentum=BN_MOMENTUM),
            )
        layers = [
            block(
                self.num_inchannels[index],
                num_channels[index],
                downsample=downsample,
            )
        ]
        self.num_inchannels[index] = expanded_channels
        layers.extend(
            block(self.num_inchannels[index], num_channels[index])
            for _ in range(1, num_blocks[index])
        )
        return nn.Sequential(*layers)

    def _make_branches(self, block, num_blocks, num_channels):
        return nn.ModuleList(
            [
                self._make_one_branch(i, block, num_blocks, num_channels)
                for i in range(self.num_branches)
            ]
        )

    def _make_fuse_layers(self):
        if self.num_branches == 1:
            return None
        layers = []
        output_branches = self.num_branches if self.multi_scale_output else 1
        for output_index in range(output_branches):
            fuse_row = []
            for input_index in range(self.num_branches):
                if input_index > output_index:
                    fuse_row.append(
                        nn.Sequential(
                            nn.Conv2d(
                                self.num_inchannels[input_index],
                                self.num_inchannels[output_index],
                                kernel_size=1,
                                stride=1,
                                padding=0,
                                bias=False,
                            ),
                            nn.BatchNorm2d(
                                self.num_inchannels[output_index],
                                momentum=BN_MOMENTUM,
                            ),
                        )
                    )
                elif input_index == output_index:
                    fuse_row.append(None)
                else:
                    downsample_steps = []
                    in_channels = self.num_inchannels[input_index]
                    for step in range(output_index - input_index):
                        out_channels = (
                            self.num_inchannels[output_index]
                            if step == output_index - input_index - 1
                            else in_channels
                        )
                        step_layers = [
                            nn.Conv2d(
                                in_channels,
                                out_channels,
                                kernel_size=3,
                                stride=2,
                                padding=1,
                                bias=False,
                            ),
                            nn.BatchNorm2d(out_channels, momentum=BN_MOMENTUM),
                        ]
                        if step < output_index - input_index - 1:
                            step_layers.append(nn.ReLU(inplace=True))
                        downsample_steps.append(nn.Sequential(*step_layers))
                        in_channels = out_channels
                    fuse_row.append(nn.Sequential(*downsample_steps))
            layers.append(nn.ModuleList(fuse_row))
        return nn.ModuleList(layers)

    def forward(self, inputs):
        if self.num_branches == 1:
            return [self.branches[0](inputs[0])]
        outputs = [branch(value) for branch, value in zip(self.branches, inputs)]
        fused = []
        for output_index, fuse_row in enumerate(self.fuse_layers):
            result = outputs[output_index]
            for input_index in range(self.num_branches):
                if input_index == output_index:
                    continue
                contribution = fuse_row[input_index](outputs[input_index])
                if input_index > output_index:
                    contribution = F.interpolate(
                        contribution,
                        size=outputs[output_index].shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                result = result + contribution
            fused.append(self.relu(result))
        return fused

    def get_num_inchannels(self):
        return self.num_inchannels


_BLOCKS = {"BASIC": BasicBlock, "BOTTLENECK": Bottleneck}


class HRNetW18(nn.Module):
    """HRNetV2-W18 with the official 300W stage layout and heatmap head."""

    def __init__(self, num_landmarks=68):
        super().__init__()
        if not isinstance(num_landmarks, int) or num_landmarks <= 0:
            raise ValueError("num_landmarks must be a positive integer")
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.sf = nn.Softmax(dim=1)
        self.layer1 = self._make_layer(Bottleneck, 64, 64, 4)

        self.stage2_cfg = self._stage_config(2, 1, (4, 4), (18, 36))
        stage2_channels = [channels for channels in self.stage2_cfg["NUM_CHANNELS"]]
        self.transition1 = self._make_transition_layer([256], stage2_channels)
        self.stage2, previous_channels = self._make_stage(
            self.stage2_cfg, stage2_channels
        )

        self.stage3_cfg = self._stage_config(3, 4, (4, 4, 4), (18, 36, 72))
        stage3_channels = list(self.stage3_cfg["NUM_CHANNELS"])
        self.transition2 = self._make_transition_layer(
            previous_channels, stage3_channels
        )
        self.stage3, previous_channels = self._make_stage(
            self.stage3_cfg, stage3_channels
        )

        self.stage4_cfg = self._stage_config(
            4, 3, (4, 4, 4, 4), (18, 36, 72, 144)
        )
        stage4_channels = list(self.stage4_cfg["NUM_CHANNELS"])
        self.transition3 = self._make_transition_layer(
            previous_channels, stage4_channels
        )
        self.stage4, previous_channels = self._make_stage(
            self.stage4_cfg, stage4_channels, multi_scale_output=True
        )

        head_channels = sum(previous_channels)
        self.head = nn.Sequential(
            nn.Conv2d(head_channels, head_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(head_channels, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_channels, num_landmarks, kernel_size=1, stride=1, padding=0),
        )

    @staticmethod
    def _stage_config(num_branches, num_modules, num_blocks, num_channels):
        return {
            "NUM_MODULES": num_modules,
            "NUM_BRANCHES": num_branches,
            "NUM_BLOCKS": num_blocks,
            "NUM_CHANNELS": num_channels,
            "BLOCK": "BASIC",
            "FUSE_METHOD": "SUM",
        }

    @staticmethod
    def _make_layer(block, in_channels, channels, num_blocks, stride=1):
        expanded_channels = channels * block.expansion
        downsample = None
        if stride != 1 or in_channels != expanded_channels:
            downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    expanded_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(expanded_channels, momentum=BN_MOMENTUM),
            )
        layers = [block(in_channels, channels, stride, downsample)]
        layers.extend(
            block(expanded_channels, channels) for _ in range(1, num_blocks)
        )
        return nn.Sequential(*layers)

    @staticmethod
    def _make_transition_layer(previous_channels, current_channels):
        transitions = []
        previous_branches = len(previous_channels)
        for index, out_channels in enumerate(current_channels):
            if index < previous_branches:
                if out_channels == previous_channels[index]:
                    transitions.append(None)
                else:
                    transitions.append(
                        nn.Sequential(
                            nn.Conv2d(
                                previous_channels[index],
                                out_channels,
                                kernel_size=3,
                                stride=1,
                                padding=1,
                                bias=False,
                            ),
                            nn.BatchNorm2d(out_channels, momentum=BN_MOMENTUM),
                            nn.ReLU(inplace=True),
                        )
                    )
            else:
                downsample_steps = []
                in_channels = previous_channels[-1]
                for step in range(index + 1 - previous_branches):
                    step_out_channels = (
                        out_channels
                        if step == index - previous_branches
                        else in_channels
                    )
                    downsample_steps.append(
                        nn.Sequential(
                            nn.Conv2d(
                                in_channels,
                                step_out_channels,
                                kernel_size=3,
                                stride=2,
                                padding=1,
                                bias=False,
                            ),
                            nn.BatchNorm2d(
                                step_out_channels, momentum=BN_MOMENTUM
                            ),
                            nn.ReLU(inplace=True),
                        )
                    )
                    in_channels = step_out_channels
                transitions.append(nn.Sequential(*downsample_steps))
        return nn.ModuleList(transitions)

    @staticmethod
    def _make_stage(config, input_channels, multi_scale_output=True):
        modules = []
        num_modules = config["NUM_MODULES"]
        for index in range(num_modules):
            keep_all_scales = multi_scale_output or index < num_modules - 1
            module = HighResolutionModule(
                config["NUM_BRANCHES"],
                _BLOCKS[config["BLOCK"]],
                config["NUM_BLOCKS"],
                input_channels,
                config["NUM_CHANNELS"],
                multi_scale_output=keep_all_scales,
            )
            modules.append(module)
            input_channels = module.get_num_inchannels()
        return nn.Sequential(*modules), input_channels

    def _apply_transitions(self, previous, transitions):
        outputs = []
        for index, transition in enumerate(transitions):
            if transition is None:
                outputs.append(previous[index])
            elif index < len(previous):
                outputs.append(transition(previous[index]))
            else:
                outputs.append(transition(previous[-1]))
        return outputs

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.layer1(x)
        x = self.stage2(self._apply_transitions([x], self.transition1))
        x = self.stage3(self._apply_transitions(x, self.transition2))
        x = self.stage4(self._apply_transitions(x, self.transition3))

        height, width = x[0].shape[-2:]
        high_resolution = [x[0]]
        high_resolution.extend(
            F.interpolate(
                feature,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
            for feature in x[1:]
        )
        return self.head(torch.cat(high_resolution, dim=1))


def build_hrnet_w18(num_landmarks=68) -> HRNetW18:
    """Build the HRNetV2-W18 300W network with a configurable landmark head."""
    return HRNetW18(num_landmarks=num_landmarks)


def load_pretrained(model: nn.Module, path):
    """Safely load a raw or wrapped state dict, requiring an exact key match."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Checkpoint root must be a state-dict mapping")

    state = checkpoint
    for wrapper_key in ("state_dict", "model"):
        nested = checkpoint.get(wrapper_key)
        if isinstance(nested, Mapping) and nested and all(
            isinstance(value, torch.Tensor) for value in nested.values()
        ):
            state = nested
            break
    if not all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()):
        raise TypeError("Checkpoint state dict must map string keys to tensors")

    cleaned = {}
    for key, value in state.items():
        name = key.removeprefix("module.")
        if name in cleaned:
            raise ValueError(f"Duplicate checkpoint key after prefix removal: {name}")
        cleaned[name] = value

    expected_keys = set(model.state_dict())
    actual_keys = set(cleaned)
    missing_keys = sorted(expected_keys - actual_keys)
    unexpected_keys = sorted(actual_keys - expected_keys)
    print(f"missing_keys: {missing_keys}")
    print(f"unexpected_keys: {unexpected_keys}")
    incompatible = model.load_state_dict(cleaned, strict=True)
    print(f"strict load missing_keys: {list(incompatible.missing_keys)}")
    print(f"strict load unexpected_keys: {list(incompatible.unexpected_keys)}")
    return {
        "root_type": type(checkpoint).__name__,
        "root_key_count": len(checkpoint),
        "tensor_count": len(state),
        "example_layer_names": list(state)[:12],
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "strict": True,
        "weights_only": True,
    }


def checkpoint_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
