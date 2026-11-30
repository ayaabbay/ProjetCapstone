"""Run the unchanged operational YOLO on posture renders and real SyRIP rasters, including rotated images.

The output stores raw COCO17 keypoints, per-joint scores and observation masks exactly as the webcam
pipeline would see them (``OperationalPose.process_bgr`` after ``interrupt``). Rotations are applied
to the RGB image before YOLO, so the detector's behaviour under rotation is part of the measurement.
Real SyRIP images carry no posture label; they are used only for label-free consistency checks.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.operational_pose import CONFIG, OperationalPose

POSTURE = ROOT / "runs/finetuning/syrip-posture"
V4, V3 = POSTURE / "smil-posture-v4", POSTURE / "smil-posture-v3"
ROTATIONS = (0, 45, 90, 135, 180, 225, 270, 315)
REAL_ROTATIONS = (0, 90, 180, 270)
SMPL_FOR_COCO = {5: 16, 6: 17, 7: 18, 8: 19, 9: 20, 10: 21, 11: 1, 12: 2, 13: 4, 14: 5, 15: 7, 16: 8}


def rotate(image, degrees):
    """Counter-clockwise rotation in image display; returns the image and the 2×3 point map."""
    h, w = image.shape[:2]
    if degrees % 360 == 0:
        return image, np.array([[1., 0, 0], [0, 1, 0]])
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    nw, nh = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
    matrix[0, 2] += nw / 2 - w / 2
    matrix[1, 2] += nh / 2 - h / 2
    if degrees % 90 == 0:
        code = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}[degrees % 360]
        return cv2.rotate(image, code), matrix
    return cv2.warpAffine(image, matrix, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), matrix


def run(pose, image):
    pose.interrupt()
    result = pose.process_bgr(np.ascontiguousarray(image), 0.)
    joints = result["joints"]
    return {"detection": result["detection"],
            "raw_xy": [j["raw_xy"] for j in joints], "scores": [j["score"] for j in joints],
            "observed": [j["state"] == "observed" for j in joints], "flags": [j["flag"] for j in joints],
            "image_wh": [int(image.shape[1]), int(image.shape[0])]}


def render_records(pose, folder, dataset, rotations_for):
    geometry = json.loads((folder / "geometry.json").read_text())
    for example in geometry["examples"]:
        posture = example["posture"]
        for index, view in enumerate(example["views"]):
            image = cv2.imread(str(folder / view["rgb"]))
            if image is None:
                raise OSError(view["rgb"])
            gt24 = np.asarray(view["projected_24_xy"], float)
            occluded = (view["camera"].get("occluders", 0) > 0) if dataset == "v4" else bool(view["camera"]["occluder"])
            for degrees in rotations_for(example):
                rotated, matrix = rotate(image, degrees)
                gt = gt24 @ matrix[:, :2].T + matrix[:, 2]
                yield {"dataset": dataset, "image": view["rgb"], "sequence": example["source_group"],
                       "source_sample": example["source_sample"], "posture": posture,
                       "target": "lateral" if posture.endswith("lateral") else posture,
                       "view": index, "occluded": occluded, "rotation": degrees,
                       "yaw_deg": example.get("yaw_deg"), "upright_render": example.get("upright_render", True),
                       "gt_coco_xy": {str(c): gt[s].tolist() for c, s in SMPL_FOR_COCO.items()},
                       **run(pose, rotated)}


def real_records(pose):
    manifest = pd.read_csv(ROOT / "reports/syrip_annotation_repair/dataset_manifest_corrected.csv")
    admitted = manifest[manifest.split_action == "admis"]
    for _, row in admitted.iterrows():
        data = (ROOT / "Data/syrip" / row.image).read_bytes()
        if hashlib.sha256(data).hexdigest() != row.sha256:
            raise ValueError(f"Changed SyRIP image {row.sample_id}")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        for degrees in REAL_ROTATIONS:
            rotated, _ = rotate(image, degrees)
            yield {"dataset": "syrip_real_unlabeled", "image": row.sample_id, "sequence": row.group_id,
                   "role": row.corrected_role, "posture": None, "target": None, "rotation": degrees,
                   **run(pose, rotated)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-rotations", type=int, nargs="+", default=[0],
                        help="image rotations also applied to the randomly oriented training renders")
    args = parser.parse_args()
    train_rotations = tuple(args.train_rotations)
    output = args.output.resolve()
    if output.parent != POSTURE or output.exists():
        raise ValueError("Use a fresh folder under runs/finetuning/syrip-posture")
    torch.set_num_threads(4)
    pose = OperationalPose(json.loads(CONFIG.read_text()))
    records = []
    records += render_records(pose, V4, "v4", lambda e: ROTATIONS if e["upright_render"] else train_rotations)
    records += render_records(pose, V3, "v3", lambda e: ROTATIONS)
    records += real_records(pose)
    output.mkdir()
    (output / "features.json").write_text(json.dumps({"yolo_sha256": pose.digest, "records": records}, allow_nan=False))
    summary = {}
    for r in records:
        key = f"{r['dataset']}:{r['detection']}"
        summary[key] = summary.get(key, 0) + 1
    print(json.dumps({"records": len(records), "detections": summary}))


if __name__ == "__main__":
    main()
