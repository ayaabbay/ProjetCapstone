"""SyRIP image dataset: immutable labels and explicit coordinate masks."""
from __future__ import annotations

import numpy as np
import torch

from .common import checked_path, dataset_root, require_local
from .syrip_loader import load_annotations, keypoints
from .phase2c_common import (CheckedDataset, manifest, rgb, letterbox, transform_points,
                             in_bounds, image_tensor)

COCO_EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
              (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]


class SyRIPDataset(CheckedDataset):
    def __init__(self, frame=None, root=None, role=None, pool="infant", size=(224, 224),
                 mean=None, std=None, verify_hashes=False):
        if role not in {"train", "validation"}:
            raise ValueError("SyRIP requires an explicit train or validation role; test data is reserved")
        f = manifest("syrip") if frame is None else frame
        super().__init__(f, dataset_root("syrip") if root is None else root, role, verify_hashes)
        self.rows = [r for r in self.rows if pool is None or r["pool"] == pool]
        self.size, self.mean, self.std = size, mean, std
        self.annotations = {}
        for file in {r["annotation_file"] for r in self.rows}:
            annotation = checked_path(self.root, file)
            if annotation.name == "person_keypoints_validate_infant.json":
                raise ValueError("The official SyRIP test annotations are reserved")
            self.annotations[file] = {int(a["id"]): a for a in load_annotations(annotation)["annotations"]}

    def __getitem__(self, index):
        row = self.rows[index]
        annotation_path = self.path(row, "annotation_file", "annotation_sha256")
        require_local(annotation_path)
        a = self.annotations[row["annotation_file"]][int(row["annotation_id"])]
        p = keypoints(a)
        im = rgb(self.path(row))
        h, w = im.shape[:2]
        if (h, w) != (int(row["height"]), int(row["width"])):
            raise ValueError("Image dimensions changed after preparation")
        labeled = p[:, 2] > 0
        valid = labeled & in_bounds(p[:, :2], w, h)
        im, affine, content = letterbox(im, self.size)
        return {"image": image_tensor(im, self.mean, self.std),
                "keypoints": torch.from_numpy(transform_points(p[:, :2], affine, valid)),
                "visibility": torch.from_numpy(p[:, 2].astype(np.int64)),
                "loss_mask": torch.from_numpy(valid), "visible_mask": torch.from_numpy(p[:, 2] == 2),
                "content_mask": torch.from_numpy(content), "affine": torch.from_numpy(affine),
                "metadata": {**row, "original_keypoints": p.tolist(), "visibility_convention": "COCO:0 absent,1 occluded,2 visible"}}
