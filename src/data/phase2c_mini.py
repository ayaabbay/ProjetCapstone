"""Synchronized MINI RGB/depth/25-joint loading, without assumed metric scaling."""
from __future__ import annotations

import re
import cv2
import numpy as np
import torch

from .common import dataset_root
from .mini_rgbd_loader import load_joints
from .phase2c_common import CheckedDataset, manifest, rgb, letterbox, transform_points, in_bounds, image_tensor


class MINIRGBDDataset(CheckedDataset):
    def __init__(self, frame=None, root=None, role=None, size=(224, 224), verify_hashes=False, require_pose=True):
        frame = (manifest("mini_rgbd") if frame is None else frame).copy()
        if not require_pose:
            frame["eligible"] = frame.eligible_rgb_depth
        super().__init__(frame,
                         dataset_root("MINI-RGBD_web") if root is None else root, role, verify_hashes)
        self.size, self.require_pose = size, require_pose
        for row in self.rows:
            for key in ("rgb","depth","joints_2Ddep","joints_3D"):
                if row.get(key):
                    match=re.search(r"\d{5}",str(row[key]).split("/")[-1])
                    if not match or match.group()!=str(row["frame_id"]).zfill(5):
                        raise ValueError("Modality frame identifiers differ")

    def __getitem__(self, index):
        row = self.rows[index]
        im = rgb(self.path(row, "rgb", "rgb_sha256"))
        depth = cv2.imread(str(self.path(row, "depth", "depth_sha256")), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.dtype != np.uint16 or depth.ndim != 2 or depth.shape != im.shape[:2]:
            raise ValueError("Expected synchronized uint16 depth with RGB dimensions")
        # Partial mode returns missing values, not invented poses or zero targets.
        from .common import is_local
        from .common import checked_path
        poses = []
        for key in ("joints_2Ddep", "joints_3D"):
            present = bool(row.get(key)) and is_local(checked_path(self.root,row[key]))
            if self.require_pose or present:
                poses.append(load_joints(self.path(row,key,key+"_sha256")))
            else:
                poses.append(np.full((25,4),np.nan))
        p2,p3 = poses
        valid = in_bounds(p2[:, :2], im.shape[1], im.shape[0])
        im, affine, content = letterbox(im, self.size)
        dep, dep_affine, _ = letterbox(depth, self.size, nearest=True)
        if not np.array_equal(affine, dep_affine):
            raise ValueError("Modality geometry mismatch")
        return {"image": image_tensor(im), "depth": torch.from_numpy(dep.astype(np.int32)),
                "depth_nonzero_mask": torch.from_numpy((dep != 0) & content),
                "content_mask": torch.from_numpy(content),
                "keypoints": torch.from_numpy(transform_points(p2[:, :2], affine, valid)),
                "loss_mask": torch.from_numpy(valid), "joints_2d_depth_raw": torch.from_numpy(p2[:, 2].astype(np.float32)),
                "joints_3d_raw": torch.from_numpy(p3[:, :3].astype(np.float32)),
                "joints_3d_mask": torch.from_numpy(np.isfinite(p3[:, :3]).all(1)),
                "affine": torch.from_numpy(affine), "metadata": {**row, "depth_units": "raw_uint16_unverified",
                     "joint_schema": "sequence_25", "joint_names_status": "SMIL_presumed_partial_verification",
                     "pose_trans_not_required": True, "require_pose":self.require_pose,"fps": None}}


def load_tpose24(path):
    """No padding to 25 points and no semantic fusion with sequence annotations."""
    return torch.from_numpy(load_joints(path, schema="tpose").astype(np.float32))
