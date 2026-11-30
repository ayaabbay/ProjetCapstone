"""Reconcile released image and joint inventories without opening the sealed test."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np

from scripts.mini_pose_train import load_config, partition
from src.data.common import sha256
from src.data.mini_pose import source_path
from src.data.phase2d_v3_recovery import read_joints_bytes

S = ROOT/"Data/syrip"
OUT = ROOT/"runs/finetuning/pose-deep-v1-audit"
REVIEW = ROOT/"reports/syrip_annotation_repair"


def inspect_syrip(cohort):
    """Use only already-signed individual development files for a new audit."""
    from src.data.syrip_release import read_label, read_rgb, released_rows

    counts = Counter()
    for role in ("train", "validation"):
        for row in released_rows(role):
            image, label = read_rgb(row), read_label(row)
            if image.shape != (int(row["height"]), int(row["width"]), 3) or label.shape != (56,):
                raise ValueError("Unexpected image or annotation shape in the release")
            counts[role] += 1
    return {"read_only_signed_release": dict(counts), "raw_coco_opened": False}


def inspect_mini(cfg):
    result = {}
    for role in ("train","validation"):
        source = partition(role,cfg)
        counts = Counter()
        frames = []
        for row in source:
            for name in ("rgb","depth","joints_2Ddep","joints_3D"):
                p = source_path(row[name])
                if sha256(p)!=row[f"{name}_sha256"]:
                    raise ValueError(f"Changed MINI {role} {name}")
                counts[name+"_hash_verified"]+=1
                if name in ("rgb","depth"):
                    data = cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
                    if data is None or data.shape[:2]!=(480,640):
                        raise ValueError("Invalid MINI raster")
                    counts[f"{name}_{data.dtype}"]+=1
                    if name=="depth":
                        counts["depth_nonzero_frames"]+=bool(np.count_nonzero(data))
                else:
                    joints,_ = read_joints_bytes(p)
                    if joints.shape!=(25,4) or not np.isfinite(joints).all():
                        raise ValueError("Invalid MINI joint array")
            frames.append(row["sequence"])
        result[role]={"sequences":dict(Counter(frames)),"frames":len(source),"checks":dict(counts)}
        print("MINI", role, result[role],flush=True)
    return result


def verify_mini_projection(cfg):
    from scripts.mini_pose_diagnose import foreground

    datasets = {}
    for role in ("train", "validation"):
        cameras, points, sources, statistics = [], [], [], Counter()
        for row in partition(role, cfg):
            xy, _ = read_joints_bytes(source_path(row["joints_2Ddep"]))
            xyz, _ = read_joints_bytes(source_path(row["joints_3D"]))
            if not np.array_equal(xy[:, 3], xyz[:, 3]) or np.any(xyz[:, 2] <= 0):
                raise ValueError("Invalid MINI correspondence for pinhole projection")
            mask = foreground(row)
            pixel = np.rint(xy[:, :2]).astype(int)
            inside = ((pixel >= 0) & (pixel < [640, 480])).all(axis=1)
            subset = pixel[inside]
            statistics["in_bounds_joints"] += int(inside.sum())
            statistics["projected_joints_on_mask"] += int(mask[subset[:, 1], subset[:, 0]].sum())
            statistics["nonempty_foreground_masks"] += int(mask.any())
            cameras.append(xyz[:, :2] / xyz[:, 2:3])
            points.append(xy[:, :2])
            sources.append(float(np.abs(xy[:, 2] - 1000 * xyz[:, 2]).max()))
        datasets[role] = (np.concatenate(cameras), np.concatenate(points), max(sources), statistics)

    x, y, _, _ = datasets["train"]
    coefficients = [np.linalg.lstsq(np.c_[x[:, i], np.ones(len(x))], y[:, i], rcond=None)[0] for i in range(2)]
    result = {"fit_scope": "six signed training sequences only; validation is sequence 01",
              "depth_units": "Published calibration and metric depth units unverified",
              "projection": {"fx_cx": coefficients[0].tolist(), "fy_cy": coefficients[1].tolist()},
              "visibility_note": "A projected location inside the silhouette gives no anatomical visibility label"}
    for role, (x, y, z, stats) in datasets.items():
        projected = x * [p[0] for p in coefficients] + [p[1] for p in coefficients]
        pixels = np.linalg.norm(projected - y, axis=1)
        result[role] = {"frames": len(x) // 25, "rmse_px": float(np.sqrt(np.mean(pixels**2))),
                        "p99_px": float(np.quantile(pixels, .99)), "max_px": float(pixels.max()),
                        "max_encoded_z_disagreement": z, **stats}
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mini-projection", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    if args.mini_projection:
        metrics = verify_mini_projection(cfg)
        print(json.dumps(metrics, indent=2), flush=True)
    else:
        print(json.dumps(inspect_syrip(None), indent=2), flush=True)
        print(json.dumps(inspect_mini(cfg), indent=2), flush=True)
