"""Train-only synthetic fabric occluders and scoring-only held-out masks."""

import cv2
import numpy as np
import torch


class OccludedTrain:
    def __init__(self, view, epoch, seed):
        if {r["role"] for r in view.rows} != {"train"}:
            raise ValueError("Occlusion augmentation requires explicit train rows")
        self.view, self.epoch, self.seed = view, epoch, seed

    def __len__(self):
        return len(self.view)

    def __getitem__(self, index):
        sample = self.view[index]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index, 271]))
        return erase(sample, rng) if rng.random() < .65 else {
            **sample, "synthetically_hidden": torch.zeros_like(sample["supervision_mask"])}


def erase(sample, rng):
    """Retain box targets and mark covered keypoints as unknown for both loss terms."""
    image = sample["image"].permute(1, 2, 0).numpy().copy()
    h, w = image.shape[:2]
    cx, cy, bw, bh = sample["boxes"][0].numpy()
    x0, y0 = cx - bw / 2, cy - bh / 2
    # Stick to irregular local regions. Evaluation uses stripes and solid ellipses.
    zone = rng.integers(3)
    x, y = [(rng.uniform(.05, .45), rng.uniform(.28, .68)),
            (rng.uniform(.55, .95), rng.uniform(.35, .72)),
            (rng.uniform(.2, .8), rng.uniform(.6, .95))][zone]
    cx, cy = (x0 + bw*x)*w, (y0 + bh*y)*h
    rx, ry = bw*w*rng.uniform(.16,.36), bh*h*rng.uniform(.16,.32)
    angles = np.arange(8) * np.pi/4
    radii = rng.uniform(.77, 1.18, 8)
    vertices = np.c_[cx + rx*np.cos(angles)*radii, cy + ry*np.sin(angles)*radii].round().astype(np.int32)
    alpha = np.zeros((h,w), np.uint8)
    cv2.fillPoly(alpha, [vertices], 1)
    covered = (alpha != 0) & sample["content_mask"].numpy()
    color = rng.uniform(.14, .83, 3)
    texture = np.clip(color + rng.normal(0, .027, (int(covered.sum()),1)), 0, 1)
    image[covered] = texture
    points = sample["keypoints"].clone()
    pixels = np.floor(points[0,:,:2].numpy() * [w,h]).astype(int)
    x, y = pixels[:,0].clip(0,w-1), pixels[:,1].clip(0,h-1)
    hidden = torch.from_numpy(covered[y,x])[None] & sample["supervision_mask"]
    points[hidden] = 0
    return {**sample, "image": torch.from_numpy(image.transpose(2,0,1).copy()), "keypoints": points,
            "supervision_mask": points[...,2] > 0, "visible_mask": points[...,2] == 2,
            "synthetically_hidden": hidden}


class StressView:
    def __init__(self, model, mode):
        self.model, self.mode = model, mode

    @property
    def predictor(self):
        return self.model.predictor

    @predictor.setter
    def predictor(self, value):
        self.model.predictor = value

    def predict(self, frame, **kwargs):
        image, _ = stress(frame, self.mode)
        return self.model.predict(image, **kwargs)


def stress(frame, mode):
    image = frame.copy()
    h, w = frame.shape[:2]
    mask = np.zeros((h,w), np.uint8)
    if mode == "stripes":
        mask[:, int(.42*w):int(.54*w)] = 1
    else:
        width = {"ellipse_mild": .12, "ellipse_severe": .24}[mode]
        cv2.ellipse(mask,(w//2, int(h*.58)),(max(1,int(w*width)),max(1,int(h*width))),23,0,360,1,-1)
    image[mask!=0] = 114
    return image, mask.astype(bool)
