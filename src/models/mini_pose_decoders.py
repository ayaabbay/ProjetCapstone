"""Alternative decoders for the existing MINI-RGBD pixel-centre heatmaps."""

import torch
from torch.nn import functional as F

from .mini_pose import decode

METHODS = ("argmax", "historical_local3", "dark", "soft_t0.5", "soft_t1", "soft_t2")


def to_source(xy, heatmap_hw, input_hw, inverse):
    height, width = heatmap_hw
    scale = xy.new_tensor([input_hw[1] / width, input_hw[0] / height])
    xy = (xy + .5) * scale - .5
    homogeneous = torch.cat((xy, torch.ones_like(xy[..., :1])), dim=-1)
    return homogeneous @ inverse[:, :2, :].transpose(-2, -1)


def taylor_peak(logits, x, y):
    """DARK-style local quadratic refinement of a smoothed log heatmap."""
    h, w = logits.shape[-2:]
    dims = logits.shape
    flat = logits.flatten(0, 1).unsqueeze(1)
    prob = (flat - flat.amax((-2, -1), keepdim=True)).exp()
    r = prob.new_tensor([1, 4, 6, 4, 1]) / 16
    smooth = F.conv2d(F.pad(prob, (2, 2, 2, 2), mode="replicate"), (r[:, None] * r[None, :])[None, None])
    values = smooth.clamp_min(1e-12).log().reshape(*dims[:-2], -1)

    def at(dx, dy):
        index = (y + dy).clamp(0, h - 1) * w + (x + dx).clamp(0, w - 1)
        return values.gather(-1, index[..., None]).squeeze(-1)

    center = at(0, 0)
    gx, gy = (at(1, 0) - at(-1, 0)) / 2, (at(0, 1) - at(0, -1)) / 2
    xx, yy = at(1, 0) + at(-1, 0) - 2 * center, at(0, 1) + at(0, -1) - 2 * center
    cross = (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / 4
    det = xx * yy - cross.square()
    valid = (det > 1e-6) & (xx < 0) & (yy < 0) & (x > 0) & (x < w - 1) & (y > 0) & (y < h - 1)
    divisor = torch.where(valid, det, 1.)
    shift = torch.stack(((cross * gy - yy * gx) / divisor, (cross * gx - xx * gy) / divisor), -1)
    valid &= torch.isfinite(shift).all(-1) & (shift.abs().amax(-1) <= 1.5)
    return torch.stack((x, y), -1) + torch.where(valid[..., None], shift, 0.)


def decode_method(logits, size, inverse, name):
    if name == "historical_local3":
        return decode(logits, size, inverse)
    h, w = logits.shape[-2:]
    flat = logits.flatten(-2)
    if name.startswith("soft_t"):
        p = (flat / float(name.removeprefix("soft_t"))).softmax(dim=-1).reshape_as(logits)
        x = p.sum(-2) @ torch.arange(w, dtype=p.dtype, device=p.device)
        y = p.sum(-1) @ torch.arange(h, dtype=p.dtype, device=p.device)
        xy = torch.stack((x, y), -1)
    elif name in {"argmax", "dark"}:
        peak = flat.argmax(-1)
        x, y = peak.remainder(w), peak // w
        xy = taylor_peak(logits, x, y) if name == "dark" else torch.stack((x, y), -1).to(logits.dtype)
    else:
        raise ValueError(f"Unknown decoder: {name}")
    return to_source(xy, (h, w), size, inverse)
