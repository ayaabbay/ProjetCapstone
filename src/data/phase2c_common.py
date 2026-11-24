"""Phase 2C v1: deterministic geometry, explicit masks and grouped partitions.

No learned preprocessing, automatic downloads or model-specific defaults.
"""
from __future__ import annotations

import hashlib
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .common import PROJECT_ROOT, checked_path, require_local, sha256

OUT = PROJECT_ROOT / "reports/phase2c/v1"
MINI_ROLES = {"01": "validation", "03": "test"}  # 02 and other sequences: train


def mini_role(sequence):
    return MINI_ROLES.get(str(sequence).zfill(2), "train")


def manifest(name):
    return pd.read_csv(OUT / "manifests" / f"{name}.csv", keep_default_na=False,
                       dtype={"sequence": str, "frame_id": str, "recording": str})


def rgb(path):
    require_local(Path(path))
    # Annotations refer to stored raster coordinates; never auto-rotate by EXIF.
    im = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise ValueError(f"Unreadable image: {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def letterbox(image, size=(224, 224), *, nearest=False):
    """Return resized array, pixel-centre affine and real-content mask.

    Points use x' = (x+.5)*new_width/width-.5+left, the OpenCV resize
    pixel-centre convention. Depth uses nearest neighbours without unit scaling.
    """
    if len(size) != 2 or any(int(v) != v or v <= 0 for v in size):
        raise ValueError("size must contain positive integers (height, width)")
    h, w = image.shape[:2]
    oh, ow = map(int, size)
    scale = min(ow / w, oh / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (ow - nw) // 2, (oh - nh) // 2
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)
    result = np.zeros((oh, ow) + image.shape[2:], dtype=image.dtype)
    result[top:top + nh, left:left + nw] = resized
    mask = np.zeros((oh, ow), dtype=bool)
    mask[top:top + nh, left:left + nw] = True
    matrix = np.array([[nw / w, 0, left + (nw / w - 1) / 2],
                       [0, nh / h, top + (nh / h - 1) / 2], [0, 0, 1]], dtype=np.float64)
    return result, matrix, mask


def transform_points(points, matrix, valid=None):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError("points must have shape [N,2]")
    mask = np.isfinite(p).all(1)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    out = np.full(p.shape, np.nan, dtype=np.float32)
    out[mask] = (np.c_[p[mask], np.ones(mask.sum())] @ matrix.T)[:, :2]
    return out


def in_bounds(points, width, height):
    p = np.asarray(points)
    return np.isfinite(p).all(1) & (p[:, 0] >= 0) & (p[:, 0] < width) & (p[:, 1] >= 0) & (p[:, 1] < height)


def image_tensor(image, mean=None, std=None):
    t = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255
    if (mean is None) != (std is None):
        raise ValueError("mean and std must both be supplied")
    if mean is not None:
        m, s = torch.as_tensor(mean), torch.as_tensor(std)
        if m.shape != (3,) or s.shape != (3,) or not torch.isfinite(m).all() or not torch.isfinite(s).all() or (s <= 0).any():
            raise ValueError("Three finite channel means and positive standard deviations required")
        t = (t - m[:, None, None]) / s[:, None, None]
    return t


def masked_mse(prediction, target, mask):
    """Missing targets stay NaN in the Dataset; never compute NaN * zero."""
    if mask.shape == target.shape[:-1]:
        mask = mask.unsqueeze(-1)
    mask = torch.broadcast_to(mask.bool(), target.shape)
    if not torch.isfinite(target[mask]).all():
        raise ValueError("A selected target is not finite")
    if not mask.any():
        raise ValueError("No supervised values in this batch")
    return ((prediction[mask] - target[mask]) ** 2).mean()


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def collate_samples(batch):
    """Stack tensors, preserve ragged events and source metadata as per-item lists."""
    return {key: torch.stack([s[key] for s in batch]) if torch.is_tensor(batch[0][key])
            else [s[key] for s in batch] for key in batch[0]}


def make_loader(dataset, batch_size=2, shuffle=False, seed=2026, num_workers=0):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      generator=torch.Generator().manual_seed(seed), worker_init_fn=seed_worker,
                      collate_fn=collate_samples, persistent_workers=False)


def validate_splits(frame):
    """Reject known cross-role identity, path or content leakage in usable rows."""
    f = frame.loc[frame.eligible.astype(str).str.lower().eq("true")]
    if not set(f.role).issubset({"train", "validation", "test"}):
        raise ValueError("Unassigned eligible partition")
    for key in ("group_id", "sha256", "pixel_sha256", "sample_id"):
        if key not in f:
            continue
        present = f.loc[f[key].notna() & f[key].ne("")]
        bad = present.groupby(key).role.nunique().gt(1)
        if bad.any():
            raise ValueError(f"Cross-partition leakage in {key}: {list(bad[bad].index[:3])}")
    return True


class CheckedDataset(torch.utils.data.Dataset):
    """Recheck accessibility at access time; source hashes optionally on each read."""
    def __init__(self, frame, root, role=None, verify_hashes=False):
        validate_splits(frame)
        f = frame.loc[frame.eligible.astype(str).str.lower().eq("true")]
        if role is not None:
            f = f.loc[f.role.eq(role)]
        self.rows = f.to_dict("records")
        self.root = Path(root)
        self.verify_hashes = verify_hashes
        self.exclusions = frame.loc[~frame.eligible.astype(str).str.lower().eq("true")].to_dict("records")

    def __len__(self):
        return len(self.rows)

    def path(self, row, key="image", hash_key="sha256"):
        p = checked_path(self.root, row[key])
        require_local(p)
        if self.verify_hashes and row.get(hash_key) and sha256(p) != row[hash_key]:
            raise ValueError(f"Source hash changed: {p}")
        return p


def digest_role(group):
    return "validation" if int(hashlib.sha256(("phase2c-v1:" + group).encode()).hexdigest()[:8], 16) % 5 == 0 else "train"
