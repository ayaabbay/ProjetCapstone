"""MobileNetV2 pose and domain heads with a single gradient reversal."""

import torch
from torch import nn
from torch.nn import functional as F

from .mini_pose import FEATURES, MiniPose, heatmap_loss


class ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, factor):
        ctx.factor = factor
        return features.view_as(features)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.factor * gradient, None


class DomainPose(MiniPose):
    def __init__(self):
        super().__init__()
        self.head[-1] = nn.Conv2d(self.head[-1].in_channels, 17, 1)
        self.domain = nn.Sequential(nn.Linear(1280, 128), nn.ReLU(), nn.Linear(128, 2))

    def forward_domain(self, image, gradient="reverse"):
        """Use the same shared features and pose head for all experimental arms."""
        projected = []
        for index, block in enumerate(self.backbone):
            image = block(image)
            if index in FEATURES:
                projected.append(self.lateral[len(projected)](image))
        features = image.mean(dim=(-1, -2))
        if gradient == "reverse":
            features = ReverseGradient.apply(features, 1.)
        elif gradient == "detach":
            features = features.detach()
        elif gradient != "plain":
            raise ValueError("Unrecognized domain gradient route")
        fine = projected[0]
        for layer in projected[1:]:
            fine = fine + F.interpolate(layer, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(fine), self.domain(features)


def joint_losses(heatmaps, logits, points, mask, pose_allowed, labels, cfg, domain_lambda):
    """Only authorized rows and keypoint channels can supervise the pose head."""
    if (mask[~pose_allowed]).any():
        raise ValueError("Domain-only sample carried a supervised pose mask")
    allowed_mask = mask & pose_allowed[:, None]
    pose = (heatmap_loss(heatmaps, points, allowed_mask, cfg["size_hw"], cfg["gaussian_sigma_heatmap"])
            if allowed_mask.any() else heatmaps.sum() * 0.)
    domain = F.cross_entropy(logits, labels)
    return pose + domain_lambda * domain, pose, domain
