"""Recheck the five prepared views against local files and historical evidence."""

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
from src.data.air400_dataset import AIR400WindowDataset, align_targets, validate_partitions
from src.data.air400_loader import load_respiration
from src.data.common import check_disk_space, checked_path, data_root, require_local
from src.data.infanface_loader import image_path, landmarks, load_labels
from src.data.mini_rgbd_loader import tpose_manifest
from src.data.model_inputs import (
    _air_count_columns, air_mobilenet_inputs, contracts, load_dataset, robin_moment_inputs, vision_pose_inputs,
)
from src.data.phase2c_common import in_bounds, make_loader, rgb, validate_splits
from src.data.phase2c_mini import MINIRGBDDataset
from src.data.phase2c_pose import InfAnFaceDataset
from src.data.phase2d_blockers import matching_frame_paths, no_known_leaks, read_csv
from src.data.phase2d_v3_recovery import read_joints_bytes
from src.data.robin_psg_experimental import RobinAuthorWindowDataset, load_pinned_author_contract
from src.data.syrip_loader import keypoints, load_annotations
from src.data.syrip_yolo import batch_loader

DATA = ROOT / "Data"
V3 = ROOT / "reports/phase2d/v3"
ROLES = ("train", "validation", "test")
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


def audit_air(config):
    frame = prepared_frame(ROOT / config["manifest"])
    included = frame.loc[frame.eligible == "True"].copy()
    groups = {role: included.loc[included.role == role] for role in ROLES}
    validate_partitions(groups)
    counts = {}
    evidence = {}
    for role in ROLES:
        if role != "test":
            dataset = load_dataset("air", role, verify_hashes=True)
        else:
            rows = groups[role].copy()
            _air_count_columns(rows)
            dataset = AIR400WindowDataset(
                rows.to_dict("records"), DATA / "AIR_400", alignment=config["alignment"],
                window_s=config["window_s"], stride_s=config["window_s"], output_fps=config["output_fps"],
                image_size=tuple(config["size_hw"]), verify_hashes=True,
            )
        check(len(dataset.clips) == len(groups[role]), f"AIR clips dropped in {role}")
        sampled = {}
        first_windows = {}
        for window, (clip, start, indices) in enumerate(dataset.windows):
            row = dataset.clips[clip]
            frames, fps = int(row["decoded_frames"]), float(row["fps"])
            check(len(indices) == 80 and indices[0] >= 0 and indices[-1] < frames
                  and np.all(np.diff(indices) > 0) and start + 8 <= frames / fps + 1e-9
                  and np.max(np.abs(indices / fps - (start + np.arange(80) / 10))) <= 0.5 / fps + 1e-8,
                  f"Invalid AIR window: {row['video']} at {start}")
            first_windows.setdefault(clip, window)
            sampled.setdefault(row["group_id"], [window, window])[1] = window
        check(len(first_windows) == len(dataset.clips), f"AIR clips without windows in {role}")
        for row in dataset.clips:
            signal = load_respiration(dataset.root / row["label"])["signal"]
            frames = int(row["decoded_frames"])
            endpoints = align_targets(signal, [0, frames - 1], frames, float(row["fps"]),
                                      alignment=config["alignment"])
            check(np.array_equal(endpoints, signal[[0, -1]].astype(np.float32)), "AIR endpoints changed")
        indices = sorted({index for pair in sampled.values() for index in pair})
        raw, adapted = batch(dataset, indices, air_mobilenet_inputs)
        check(adapted["video_btchw"].shape == (len(indices), 80, 3, 96, 96)
              and adapted["video_btchw"].dtype == adapted["target"].dtype == torch.float32
              and adapted["target"].shape == (len(indices), 80) and adapted["target_mask"].all(),
              "AIR tensor contract")
        for idx, clip in enumerate(raw["clip_id"]):
            row = next(row for row in dataset.clips if row["video"] == clip)
            signal = load_respiration(dataset.root / row["label"])["signal"]
            coord = raw["frame_indices"][idx].numpy() * (len(signal) - 1) / (int(row["decoded_frames"]) - 1)
            expected = np.interp(coord, np.arange(len(signal)), signal).astype(np.float32)
            check(np.array_equal(raw["respiration"][idx].numpy(), expected), f"AIR target differs for {clip}")
        counts[role] = len(dataset)
        evidence[role] = shape_tree(adapted)
        if role == "train":
            exclusions = set(frame.loc[frame.eligible != "True", "video"])
            check({row["video"] for row in dataset.exclusions} == exclusions, "AIR exclusions changed")
            for row in frame.loc[frame.eligible != "True"].to_dict("records"):
                for key in ("video", "label"):
                    require_local(checked_path(dataset.root, row[key]))
    return {"clips": {role: len(rows) for role, rows in groups.items()}, "windows": counts,
            "excluded_videos": sorted(exclusions), "tensors": evidence}


def audit_mini(config, transferred):
    frame = prepared_frame(ROOT / config["manifest"])
    root = DATA / "MINI-RGBD_web"
    rows = frame.to_dict("records")
    sequence_roles = frame.groupby("sequence").role.nunique()
    check((sequence_roles == 1).all(), "MINI sequence crosses roles")
    for row in rows:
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
    tposes = tpose_manifest(DATA)
    check(tposes.status.eq("ok").all(), "An accessible MINI T-pose does not match its own schema")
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
    return rows, {"frames": role_counts(rows), "excluded": excluded, "tpose24": len(tposes),
                  "validated_joint_files": len(rows) * 2, "tensors": evidence}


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


def audit_face(config, transferred):
    frame = prepared_frame(ROOT / config["manifest"])
    rows = frame.to_dict("records")
    root = DATA / "infanface-public"
    labels = load_labels(DATA)
    exclusions = []
    for row in rows:
        label = labels.iloc[int(row["label_row"])]
        path = known_file(root, row["image"], row["sha256"], transferred)
        check(path == image_path(label, DATA), f"Face image/label association changed: {path}")
        image = rgb(path)
        h, w = image.shape[:2]
        valid = in_bounds(landmarks(label), w, h).all()
        check((w, h) == (int(row["width"]), int(row["height"])) and valid == (row["eligible"] == "True"),
              f"InfAnFace geometry inconsistent: {path}")
        if not valid:
            exclusions.append(row["image"])
    known_file(root, rows[0]["annotation_file"], rows[0]["annotation_sha256"], transferred)
    evidence = {}
    for role in ROLES:
        ds = InfAnFaceDataset(frame, root=root, role=role, size=tuple(config["size_hw"]), verify_hashes=True)
        raw, adapted = batch(ds, [0, len(ds) - 1], lambda value: vision_pose_inputs(value, 68))
        check(raw["loss_mask"].all() and adapted["keypoints_px"].shape == (2, 68, 2)
              and adapted["image"].dtype == adapted["keypoints_px"].dtype == torch.float32
              and adapted["image"].shape == (2, 3, 256, 256), "InfAnFace tensor contract")
        evidence[role] = shape_tree(adapted)
    return {"images": role_counts(r for r in rows if r["eligible"] == "True"), "excluded": exclusions,
            "reference_images_checked": len(rows), "tensors": evidence}


def audit_robin(config):
    frame = prepared_frame(ROOT / config["manifest"])
    rows = frame.to_dict("records")
    previous = {row["recording"]: row for row in read_csv(V3 / "robin_psg_manifest.csv")}
    for row in rows:
        old = previous[row["recording"]]
        check(row["role"] == old["role"] and row["group_id"] == old["group_id"]
              and (row == old or old["annotations_local"] == "False"), "Robin inherited record changed")
    contract = load_pinned_author_contract()
    counts = {}
    info = {}
    channels = Counter()
    for role in ROLES:
        ds = (load_dataset("robin", role, verify_hashes=True) if role != "test" else
              RobinAuthorWindowDataset(rows, role=role, clock=config["clock"], window_s=config["window_s"],
                                       contract=contract, verify_hashes=True))
        expected_windows = 0
        offset = 0
        for number, record in enumerate(ds.records):
            row, layout = record["row"], record["layout"]
            a, b = record["analysis_start"], record["analysis_stop"]
            n = (b - a) // ds.window_samples
            check(a == int(row["analysis_start_index"]) and b == int(row["analysis_stop_index_exclusive"])
                  and layout["common_samples"] == int(row["official_grid_samples"])
                  and len(record["events"]) == int(row["event_rows"]) and n > 0, "Robin crop or grid changed")
            for name, channel in layout["channels"].items():
                native_hz, author_hz = channel["channel"]["native_sfreq_hz"], channel["official_hz"]
                check(native_hz == 10 * author_hz, f"Robin channel cadence changed: {row['recording']} {name}")
                channels[f"{name}: {native_hz:g}/{author_hz} Hz"] += 1
            check(ds.windows[offset:offset + n] == [(number, a + k * ds.window_samples) for k in range(n)],
                  f"Robin window enumeration changed for {row['recording']}")
            raw, adapted = batch(ds, [offset, offset + n - 1], robin_moment_inputs)
            mask = adapted["target_mask"]
            check(raw["signal"].shape == (2, 2, 6000) and raw["annotation_mask"].all()
                  and adapted["x_enc"].shape == (2, 2, 512) and mask[:, :480].all()
                  and adapted["x_enc"].dtype == adapted["target"].dtype == torch.float32
                  and not mask[:, 480:].any(), "Robin mask or tensor contract")
            info[role] = {**shape_tree(raw), **shape_tree(adapted)}
            expected_windows += n
            offset += n
        check(expected_windows == len(ds) and len(ds.records) == sum(r["role"] == role for r in rows),
              f"Robin record or window dropped: {role}")
        counts[role] = len(ds)
    return {"records": role_counts(rows), "windows": counts, "channels": channels,
            "annotation_rows": sum(int(row["event_rows"]) for row in rows),
            "coverage_hours": sum(int(r["analysis_stop_index_exclusive"]) - int(r["analysis_start_index"])
                                  for r in rows) / (200 * 3600), "tensors": info}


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
    air = audit_air(cfg["air"])
    mini_rows, mini = audit_mini(cfg["mini"], transferred)
    syrip = audit_syrip(cfg["syrip"], transferred, mini_rows)
    face = audit_face(cfg["face"], transferred)
    robin = audit_robin(cfg["robin"])
    print(json.dumps({"python": sys.version, "disk_start": space,
                      "disk_end": check_disk_space(ROOT, minimum_bytes=3 * 1024**3),
                      "air": air, "mini": mini, "syrip": syrip, "face": face, "robin": robin}, indent=2))


if __name__ == "__main__":
    main()
