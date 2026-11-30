"""ImageNet MobileNetV2 with a compact 25-channel heatmap head."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v2

from src.data.common import sha256
from src.data.mini_pose import prepare_rgb
from src.data.mini_rgbd_loader import JOINT_NAMES

JOINTS = len(JOINT_NAMES)
FEATURES = {3: 24, 6: 32, 13: 96, 18: 1280}


class MiniPose(nn.Module):
    def __init__(self, backbone_weights=None, expected_sha256=None):
        super().__init__()
        pretrained = mobilenet_v2(weights=None)
        if backbone_weights is not None:
            if expected_sha256 is None or sha256(backbone_weights) != expected_sha256:
                raise ValueError("Unexpected MobileNetV2 checkpoint SHA-256")
            pretrained.load_state_dict(torch.load(backbone_weights, map_location="cpu", weights_only=True), strict=True)
        self.backbone = pretrained.features
        channels = 32
        self.lateral = nn.ModuleList(nn.Conv2d(value, channels, 1) for value in FEATURES.values())
        self.head = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
                                  nn.Conv2d(channels, channels, 1), nn.ReLU(),
                                  nn.Conv2d(channels, JOINTS, 1))
        nn.init.normal_(self.head[-1].weight, std=.01)
        nn.init.zeros_(self.head[-1].bias)

    def stage(self, first_backbone_block):
        self.train()
        for i, block in enumerate(self.backbone):
            block.requires_grad_(i >= first_backbone_block)
            if i < first_backbone_block:
                block.eval()
        # Small batches and a synthetic domain can destabilize running statistics.
        for layer in self.backbone.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, image):
        features = []
        for i, block in enumerate(self.backbone):
            image = block(image)
            if i in FEATURES:
                features.append(image)
        projected = [conv(x) for conv, x in zip(self.lateral, features, strict=True)]
        fine = projected[0]
        for coarse in projected[1:]:
            fine = fine + F.interpolate(coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(fine)


def heatmap_loss(logits, points, mask, size, sigma):
    """Soft cross-entropy on aligned Gaussian maps, with absent joints excluded."""
    if not mask.any() or not torch.isfinite(points[mask]).all():
        raise ValueError("Batch lacks finite supervised MINI joints")
    height, width = logits.shape[-2:]
    step = logits.new_tensor((size[1] / width, size[0] / height))
    centers = (points[mask] + .5) / step - .5
    x = torch.arange(width, dtype=logits.dtype, device=logits.device) - centers[:, 0, None]
    y = torch.arange(height, dtype=logits.dtype, device=logits.device) - centers[:, 1, None]
    gaussian = -(x[:, None, :].square() + y[:, :, None].square()) / (2 * sigma ** 2)
    target = gaussian.flatten(1).softmax(1)
    log_prob = logits[mask].flatten(1).log_softmax(1)
    return -(target * log_prob).sum(1).mean()


def decode(logits, size, inverse):
    """Local subpixel expectation around the peak, then inverse pixel-centre affine."""
    height, width = logits.shape[-2:]
    flat = logits.flatten(-2)
    peak = flat.argmax(-1, keepdim=True)
    center_x, center_y = peak % width, peak // width
    delta = torch.arange(-1, 2, device=logits.device)
    dx = center_x + delta.repeat(3)
    dy = center_y + delta.repeat_interleave(3)
    inside = (dx >= 0) & (dx < width) & (dy >= 0) & (dy < height)
    indexes = dy.clamp(0, height - 1) * width + dx.clamp(0, width - 1)
    weights = flat.gather(-1, indexes).masked_fill(~inside, -torch.inf).softmax(-1)
    x = ((dx * weights).sum(-1) + .5) * size[1] / width - .5
    y = ((dy * weights).sum(-1) + .5) * size[0] / height - .5
    return torch.stack((x, y, torch.ones_like(x)), dim=-1) @ inverse[:, :2, :].transpose(-2, -1)


@torch.inference_mode()
def predict_rgb(model, rgb, size):
    image, affine = prepare_rgb(rgb, size)
    matrix = torch.linalg.inv(torch.as_tensor(affine, dtype=torch.float32))[None]
    return decode(model(image[None]), size, matrix)[0]


class PoseMetrics:
    def __init__(self, pck_fraction):
        self.pck_fraction = pck_fraction
        self.valid = torch.zeros(JOINTS, dtype=torch.int64)
        self.covered = torch.zeros_like(self.valid)
        self.hits = torch.zeros_like(self.valid)
        self.errors = torch.zeros(JOINTS, dtype=torch.float64)
        self.normalized = torch.zeros_like(self.errors)
        self.squares = torch.zeros_like(self.errors)

    def add(self, points, batch):
        compare = batch["source_mask"].bool()
        distance = (points - batch["source_xy"]).norm(dim=-1).double()
        inside = (points >= 0).all(-1) & (points < batch["size_wh"][:, None]).all(-1)
        covered = inside & compare & torch.isfinite(distance)
        norm = distance / batch["diagonal"][:, None]
        self.valid += compare.sum(0)
        self.covered += covered.sum(0)
        self.hits += (covered & (norm <= self.pck_fraction)).sum(0)
        self.errors += torch.where(covered, distance, 0).sum(0)
        self.squares += torch.where(covered, distance.square(), 0).sum(0)
        self.normalized += torch.where(covered, norm, 0).sum(0)

    def result(self):
        n, m = int(self.valid.sum()), int(self.covered.sum())
        total = lambda x: float(x.sum())
        return {"pck": total(self.hits) / n if n else None, "pck_fraction": self.pck_fraction,
                "coverage": m / n if n else None, "nme": total(self.normalized) / m if m else None,
                "rmse_px": (total(self.squares) / m) ** .5 if m else None,
                "annotated": n, "covered": m,
                "per_joint": {name: {"index": i, "mean_px": float(self.errors[i] / self.covered[i])
                                     if self.covered[i] else None, "covered": int(self.covered[i]),
                                     "annotated": int(self.valid[i])} for i, name in enumerate(JOINT_NAMES)}}
