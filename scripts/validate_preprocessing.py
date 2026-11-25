"""Recheck the SyRIP and MINI-RGBD views using train and validation files."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finalize_datasets import equal_tree, shape_tree
from src.data.common import check_disk_space, checked_path, data_root, require_local
from src.data.model_inputs import contracts, load_dataset, vision_pose_inputs
from src.data.phase2c_common import in_bounds, make_loader, validate_splits
from src.data.phase2c_mini import MINIRGBDDataset
from src.data.phase2d_blockers import matching_frame_paths, no_known_leaks, read_csv
from src.data.phase2d_v3_recovery import read_joints_bytes
from src.data.syrip_loader import keypoints, load_annotations
from src.data.syrip_yolo import batch_loader

DATA = ROOT / "Data"
V3 = ROOT / "reports/phase2d/v3"
ROLES = ("train", "validation")
TRANSFER = ROOT / "reports/finalization/complete_transfer_20261119/cloned_files.jsonl"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def prepared_frame(path):
    frame = pd.DataFrame(read_csv(path))
    validate_splits(frame)
    check(frame.sample_id.is_unique, f"Repeated sample identifier in {path}")
    return frame


def known_file(root, value, digest, transferred):
    path = checked_path(root, value)
    require_local(path)
    previous = transferred.get(str(path.relative_to(ROOT)))
    check(digest and digest == previous, f"SHA does not match verified transfer: {path}")
    return path


def role_counts(rows):
    return dict(Counter(row["role"] for row in rows))


def batch(dataset, indices, transform, loader=make_loader):
    subset = Subset(dataset, indices)
    first = next(iter(loader(subset, batch_size=len(indices), seed=2026)))
    second = next(iter(loader(subset, batch_size=len(indices), seed=2026)))
    result = transform(first)
    check(equal_tree(first, second) and equal_tree(result, transform(second)), "Batch differs on repetition")
    for summary in (first, result):
        for name, tensor in summary.items():
            if not torch.is_tensor(tensor):
                continue
            check(not torch.isinf(tensor).any(), f"Inf in tensor {name}")
            if name != "target" or "target_mask" not in summary:
                check(torch.isfinite(tensor).all(), f"Unexpected NaN in tensor {name}")
            else:
                mask = summary["target_mask"]
                check(torch.isfinite(tensor[mask]).all() and torch.isnan(tensor[~mask]).all(),
                      "Target NaN mask is inconsistent")
    return first, result


def audit_mini(config, transferred):
    frame = prepared_frame(ROOT / config["manifest"])
    root = DATA / "MINI-RGBD_web"
    rows = frame.to_dict("records")
    sequence_roles = frame.groupby("sequence").role.nunique()
    check((sequence_roles == 1).all(), "MINI sequence crosses roles")
    checked_rows = [row for row in rows if row["role"] in ROLES]
    for row in checked_rows:
        matching_frame_paths(row)
        for key in ("rgb", "depth", "joints_2Ddep", "joints_3D"):
            path = known_file(root, row[key], row[key + "_sha256"], transferred)
            if key.startswith("joints"):
                points, digest = read_joints_bytes(path)
                check(digest == row[key + "_sha256"], f"Changed MINI annotation: {path}")
                if key == "joints_2Ddep":
                    check(in_bounds(points[:, :2], int(row["width"]), int(row["height"])).all(),
                          f"MINI annotation off raster: {path}")
    excluded = Counter()
    for row in read_csv(V3 / "mini_rgbd_exclusions.csv"):
        if row["role"] not in ROLES:
            continue
        matching_frame_paths(row)
        for key in ("depth", "joints_2Ddep", "joints_3D"):
            require_local(checked_path(root, row[key]))
        if not row["rgb"]:
            rgb_folder = root / row["sequence"] / "rgb"
            check(not any(rgb_folder.glob(f"*{row['frame_id']}*")), f"Unexpected RGB: {row['sample_id']}")
            excluded["missing_rgb"] += 1
        else:
            path = checked_path(root, row["rgb"])
            require_local(path)
            check(cv2.imread(str(path), cv2.IMREAD_COLOR) is None, f"RGB exclusion needs review: {path}")
            excluded["invalid_rgb"] += 1
    evidence = {}
    for role in ROLES:
        ds = MINIRGBDDataset(frame, root=root, role=role, size=tuple(config["size_hw"]), verify_hashes=True)
        indices = [0, len(ds) - 1]
        raw, adapted = batch(ds, indices, lambda value: vision_pose_inputs(value, 25))
        check(raw["depth"].dtype == torch.int32 and raw["depth"].shape == (2, 256, 192)
              and raw["loss_mask"].all() and raw["joints_3d_mask"].all()
              and adapted["image"].shape == (2, 3, 256, 192)
              and adapted["image"].dtype == adapted["keypoints_px"].dtype == torch.float32
              and adapted["keypoints_px"].shape == (2, 25, 2), "MINI tensor contract")
        evidence[role] = {**shape_tree(raw), **shape_tree(adapted)}
    return rows, {"frames": role_counts(rows), "excluded_train_validation": excluded,
                  "validated_joint_files_train_validation": len(checked_rows) * 2, "tensors": evidence}


def audit_syrip(config, transferred, mini_rows):
    frame = prepared_frame(V3 / "syrip_manifest.csv")
    included = frame.loc[frame.eligible == "True"].copy()
    for key in ("annotation_id", "image_id", "labeled_points"):
        values = pd.to_numeric(included[key], errors="raise")
        check(np.isfinite(values).all() and (values % 1 == 0).all(), f"Nonintegral SyRIP field: {key}")
        included[key] = values.astype("int64")
    rows = included.to_dict("records")
    root = DATA / "syrip"
    no_known_leaks(mini_rows + rows)
    annotations = {}
    for row in rows:
        if row["role"] not in ROLES:
            continue
        known_file(root, row["image"], row["sha256"], transferred)
        source = row["annotation_file"]
        if source not in annotations:
            path = known_file(root, source, row["annotation_sha256"], transferred)
            coco = load_annotations(path)
            annotations[source] = {int(a["id"]): a for a in coco["annotations"]}
        label = annotations[source][row["annotation_id"]]
        points = keypoints(label)
        labeled = points[:, 2] > 0
        check(label["image_id"] == row["image_id"] and labeled.sum() == row["labeled_points"]
              and in_bounds(points[labeled, :2], int(row["width"]), int(row["height"])).all(),
              f"Invalid SyRIP association or landmarks: {row['sample_id']}")
    view = ROOT / config["manifest"]
    source_rows = {row["sample_id"]: row for row in rows}
    for row in read_csv(view):
        old = source_rows[row["sample_id"]]
        check((row["role"], row["group_id"], row["source_sha256"]) == (old["role"], old["group_id"], old["sha256"]),
              f"SyRIP view membership or hash changed: {row['sample_id']}")
        require_local(checked_path(view.parent, row["label_path"]))
        check((view.parent / row["view_image"]).resolve() == checked_path(root, row["image"]),
              f"SyRIP view points to another image: {row['sample_id']}")
    evidence = {}
    for role in ("train", "validation"):
        ds = load_dataset("syrip", role)
        indices = [0, len(ds) - 1]
        raw, _ = batch(ds, indices, lambda value: value, batch_loader)
        check(raw["image"].shape == (2, 3, 320, 320) and raw["keypoints"].shape == (2, 1, 17, 3)
              and raw["image"].dtype == raw["keypoints"].dtype == torch.float32
              and (raw["supervision_mask"] == raw["keypoints"][..., 2].gt(0)).all(), "SyRIP tensor contract")
        evidence[role] = {"count": len(ds), "tensors": shape_tree(raw)}
    return {"coco_roles": role_counts(rows), "excluded": int((frame.eligible != "True").sum()),
            "pilot": evidence, "test_pixels_opened": False}


def main():
    check(data_root() == DATA, "Use the Data directory under the migrated project")
    check(Path(sys.prefix).is_relative_to(ROOT), "Use the isolated interpreter under the project")
    space = check_disk_space(ROOT, minimum_bytes=3 * 1024**3)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cfg = contracts()["datasets"]
    require_local(TRANSFER)
    with TRANSFER.open(encoding="utf-8") as stream:
        transferred = {row["path"]: row["sha256"] for line in stream if (row := json.loads(line))["verified_local"]}
    mini_rows, mini = audit_mini(cfg["mini"], transferred)
    syrip = audit_syrip(cfg["syrip"], transferred, mini_rows)
    print(json.dumps({"python": sys.version, "disk_start": space,
                      "disk_end": check_disk_space(ROOT, minimum_bytes=3 * 1024**3),
                      "mini": mini, "syrip": syrip}, indent=2))


if __name__ == "__main__":
    main()
