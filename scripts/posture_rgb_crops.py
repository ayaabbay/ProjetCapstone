"""Build rotation-normalised RGB crops (body and head) for posture experiments.

The crop frame uses only the shoulder midpoint and hip midpoint from YOLO, which do not depend on
which point YOLO calls left or right. Each crop is rotated so the hip→shoulder axis points up.
Inputs are the YOLO keypoints already stored by ``scripts/posture_v2_extract.py`` (r2); the raster
is re-read and rotated identically. Real SyRIP crops carry no posture label.
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.posture_v2_extract import V3, V4, rotate
from src.models.posture_v2 import encode, frame

FEATURES = ROOT / "runs/finetuning/syrip-posture/posture-v2-features-r2/features.json"
OUTPUT_PARENT = ROOT / "runs/finetuning/syrip-posture"
BODY, HEAD = 112, 64


def crop(image, centre, length, rotation, offset_up, side, size):
    """Square crop of ``side × length`` pixels, centred ``offset_up × length`` above ``centre``, made upright."""
    up = rotation.T @ np.array([0., -1.])  # image direction of canonical 'up'
    c = centre + offset_up * length * up
    s = size / (side * length)
    matrix = np.hstack([s * rotation, (size / 2 - s * rotation @ c)[:, None]])
    return cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def crops(image, xy):
    f = frame(xy)
    if f is None:
        return None
    centre, length, rotation = f
    body = crop(image, centre, length, rotation, -.35, 3.6, BODY)
    head = crop(image, centre, length, rotation, 1.05, 1.3, HEAD)
    return body, head


def head_deviation(view, matrix):
    """Ground-truth neck→head angle relative to the pelvis→neck axis (synthetic renders only)."""
    p = np.asarray(view["projected_24_xy"], float) @ matrix[:, :2].T + matrix[:, 2]
    axis, head = p[12] - p[0], p[15] - p[12]
    cos = axis @ head / max(1e-9, np.linalg.norm(axis) * np.linalg.norm(head))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != OUTPUT_PARENT or output.exists():
        raise ValueError("Use a fresh folder under runs/finetuning/syrip-posture")
    records = json.loads(FEATURES.read_text())["records"]
    views = {}
    for folder in (V4, V3):
        for example in json.loads((folder / "geometry.json").read_text())["examples"]:
            for view in example["views"]:
                views[(folder.name, view["rgb"])] = view
    manifest = pd.read_csv(ROOT / "reports/syrip_annotation_repair/dataset_manifest_corrected.csv")
    real_paths = dict(zip(manifest.sample_id, manifest.image))
    cache, bodies, heads, meta = {}, [], [], []
    for r in records:
        if r["detection"] != "single_person_age_unknown":
            continue
        xy = np.asarray([p if p is not None else (0., 0.) for p in r["raw_xy"]], float)
        seen = np.asarray(r["observed"], bool)
        scores = np.asarray([0. if s is None else s for s in r["scores"]], float)
        geometry = encode(xy, seen, scores, kind="canonical_geometry")
        if geometry is None:
            continue
        if r["dataset"] == "syrip_real_unlabeled":
            path, folder = ROOT / "Data/syrip" / real_paths[r["image"]], None
        else:
            folder = V4 if r["dataset"] == "v4" else V3
            path = folder / r["image"]
        if path not in cache:
            cache.clear()
            cache[path] = cv2.imread(str(path))
        image, matrix = rotate(cache[path], r["rotation"])
        made = crops(image, xy)
        if made is None:
            continue
        deviation = head_deviation(views[(folder.name, r["image"])], matrix) if folder is not None else None
        bodies.append(made[0]), heads.append(made[1])
        meta.append({k: r.get(k) for k in ("dataset", "image", "sequence", "posture", "target", "rotation", "view",
                                           "occluded", "upright_render", "role")} |
                    {"head_deviation_deg": deviation, "geometry": geometry.tolist(),
                     "xy": xy.tolist(), "seen": seen.tolist(), "scores": scores.tolist()})
    output.mkdir()
    np.savez_compressed(output / "crops.npz", body=np.stack(bodies), head=np.stack(heads))
    (output / "meta.json").write_text(json.dumps({"body_px": BODY, "head_px": HEAD, "records": meta}, allow_nan=False))
    counts = {}
    for m in meta:
        counts[m["dataset"]] = counts.get(m["dataset"], 0) + 1
    print(json.dumps({"crops": len(meta), "by_dataset": counts}))


if __name__ == "__main__":
    main()
