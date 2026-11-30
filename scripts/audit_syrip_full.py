"""Read-only audit of the full SyRIP inventory and a versioned YOLO review view."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image

from src.data.common import check_disk_space, checked_path
from src.data.syrip_finetuning import COCO17
from src.data.syrip_yolo import (
    FLIP17, SOURCE, clip_box, decode_label, flip_normalized, letterbox_geometry,
    local_bytes, normalize, validate_image_readonly,
)

INDEX = ROOT / "reports/phase2d/v3/syrip_manifest.csv"
DEST = ROOT / "reports/finetuning_syrip_full"
ROLES = ("train", "validation")
SOURCE_ANNOTATIONS = {
    "annotations/person_keypoints_train_infant.json",
    "annotations/person_keypoints_train_pre_infant.json",
}
REVIEWED_MANIFEST = "29ff6a0908fbe7815449dfa88dfefb90b6d6160be2d9142232e9346d4a261517"
REAL_SCENE_REVIEW = {"syrip:train_infant:150", "syrip:train_infant:18"}


def require(condition, description):
    if not condition:
        raise ValueError(description)


def classify(row):
    if row["pool"] == "infant":
        return "infant_synthetic_mini" if row["evaluation_cohort"] == "synthetic" else "infant_real"
    if row["provenance_id"].startswith("COCO:"):
        return "coco_val2017"
    return "mixed_other"


def review_status(record):
    if record["domain"] == "infant_synthetic_mini":
        return "quarantined_render_alignment"
    if record["domain"] == "coco_val2017":
        return "auxiliary_coco_separate_protocol"
    if record["sample_id"] in REAL_SCENE_REVIEW:
        return "scene_provenance_review"
    return "historical_infant_perimeter_review_only"


def annotation_catalog(rows):
    paths = {row["annotation_file"] for row in rows}
    require(paths == SOURCE_ANNOTATIONS, "Unexpected annotation sources")
    catalogs = {}
    for name in sorted(paths):
        raw = local_bytes(checked_path(SOURCE, name))
        digest = hashlib.sha256(raw).hexdigest()
        require({row["annotation_sha256"] for row in rows if row["annotation_file"] == name} == {digest},
                f"Source changed: {name}")
        document = json.loads(raw)
        categories = document["categories"]
        require(len(categories) == 1 and categories[0]["id"] == 1 and categories[0]["name"] == "person"
                and tuple(categories[0]["keypoints"]) == COCO17, f"COCO17 mismatch: {name}")
        annotations = defaultdict(list)
        for annotation in document["annotations"]:
            annotations[annotation["image_id"]].append(annotation)
        images = {image["id"]: image for image in document["images"]}
        require(len(images) == len(document["images"]), "Duplicate image IDs within annotation source")
        catalogs[name] = (images, annotations, digest)
    return catalogs


def check_conversion(annotation, width, height):
    require(annotation["category_id"] == 1 and annotation.get("iscrowd", 0) == 0,
            "Unsupported class or crowd annotation")
    label = normalize(annotation["bbox"], annotation["keypoints"], width, height)
    text = " ".join(f"{value:.10f}" for value in label) + "\n"
    decoded = decode_label(text)
    points = decoded[5:].reshape(17, 3)
    source = np.asarray(annotation["keypoints"], dtype=float).reshape(17, 3)
    mask = source[:, 2] > 0
    source_xy = points[mask, :2] * [width, height]
    gain, _, pad = letterbox_geometry((height, width), (640, 640))
    round_trip = ((source_xy * gain + pad) / 640).astype(np.float32).astype(float) * 640
    round_trip = (round_trip - pad) / gain
    diff = float(np.max(np.abs(round_trip - source[mask, :2])))
    require(diff < .001 and np.array_equal(source[:, 2], points[:, 2]), "YOLO pose round-trip failed")
    flipped_box, flipped_points = flip_normalized(*flip_normalized(decoded[1:5], points))
    require(np.allclose(flipped_box, decoded[1:5]) and np.allclose(flipped_points, points), "Flip round-trip failed")
    x, y, w, h = decoded[1:5] * [width, height, width, height]
    new_box = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
    original_box = clip_box(annotation["bbox"], width, height)
    require(float(np.abs(new_box - original_box).max()) < .001, "YOLO box reconstruction failed")
    return text, points, new_box, diff


def audit_row(row, catalogs):
    width, height = int(row["width"]), int(row["height"])
    image_id = int(float(row["image_id"]))
    images, annotations, digest = catalogs[row["annotation_file"]]
    image = images[image_id]
    require((width, height, Path(row["image"]).name)
            == (image["width"], image["height"], image["file_name"]), "Wrong row dimensions or basename")
    require(len(annotations[image_id]) == 1, "Expected a unique annotated instance")
    annotation = annotations[image_id][0]
    require(annotation["id"] == int(float(row["annotation_id"])), "Wrong annotation ID")
    kind = classify(row)
    require((row["evaluation_cohort"] == "synthetic") == bool(image["is_synthetic"]),
            "Source real/synthetic mismatch")
    if kind == "coco_val2017":
        require("/val2017/" in image["coco_url"], "Unexpected COCO split")
    image_path = checked_path(SOURCE, row["image"])
    blob = validate_image_readonly(image_path, row["sha256"], (width, height))
    with Image.open(io.BytesIO(blob)) as loaded:
        rgb = np.asarray(loaded.convert("RGB"))
    bgr = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_COLOR)
    require(bgr is not None and np.array_equal(bgr[..., ::-1], rgb), "OpenCV/Pillow raster differs")
    pixel_sha = hashlib.sha256(np.asarray(rgb.shape, dtype="<i8").tobytes() + rgb.tobytes()).hexdigest()
    require(pixel_sha == row["pixel_sha256"], "Pixel hash mismatch")
    text, points, box, diff = check_conversion(annotation, width, height)
    coords = points[:, :2] * [width, height]
    supervised = points[:, 2] > 0
    outside = (coords[supervised] < box[:2] - .001) | (coords[supervised] > box[2:] + .001)
    x, y, w, h = annotation["bbox"]
    return {
        **{key: row[key] for key in ("role", "pool", "evaluation_cohort", "sample_id", "image",
                 "original_file_name", "provenance_id", "group_id", "sha256", "pixel_sha256", "annotation_file")},
        "domain": kind, "annotation_id": annotation["id"], "annotation_sha256": digest,
        "source_licence_id": image.get("license", ""), "width": width, "height": height,
        "annotated_people": len(annotations[image_id]), "visibility": [int((points[:, 2] == v).sum()) for v in range(3)],
        "counter_disagrees": int(supervised.sum()) != annotation["num_keypoints"],
        "outside_box": int(outside.any(axis=1).sum()),
        "clipped_box": bool(np.max(np.abs(box - [x, y, x + w, y + h])) > .001),
        "round_trip_max_px": diff,
        "source_bytes": len(blob),
        "converted_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "conversion_status": "valid",
    }, text, bgr, box, np.c_[coords, points[:, 2]]


def fingerprints(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    low = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    coef = cv2.dct(low.astype(np.float32))[:8, :8].ravel()[1:]
    edge = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    patterns = (coef > np.median(coef), (edge[:, 1:] > edge[:, :-1]).ravel())
    return [int.from_bytes(np.packbits(value).tobytes(), "big") for value in patterns]


def top_cross_pairs(records):
    train, val = ([r for r in records if r["role"] == role and "visual_hashes" in r] for role in ROLES)
    train_h = np.asarray([row["visual_hashes"] for row in train], dtype=np.uint64)
    val_h = np.asarray([row["visual_hashes"] for row in val], dtype=np.uint64)
    distances = np.bitwise_count(train_h[:, None, :] ^ val_h[None, :, :])
    ordered = np.argsort(distances.sum(axis=2).ravel(), kind="stable")[:20]
    return [{
        "train": train[i]["sample_id"], "validation": val[j]["sample_id"],
        "train_group": train[i]["group_id"], "validation_group": val[j]["group_id"],
        "domains": [train[i]["domain"], val[j]["domain"]],
        "p_hash": int(distances[i, j, 0]), "d_hash": int(distances[i, j, 1]),
    } for i, j in (divmod(int(k), len(val)) for k in ordered)]


def panel(image, bbox, points, title, width=304, height=240):
    img = np.full((height, width, 3), 32, np.uint8)
    h, w = image.shape[:2]
    scale = min(width / w, (height - 28) / h)
    tw, th = round(w * scale), round(h * scale)
    pad = np.array([(width - tw) // 2, 26 + (height - 26 - th) // 2])
    x, y = pad
    img[y:y + th, x:x + tw] = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)
    bb = np.rint(bbox.reshape(2, 2) * scale + pad).astype(int)
    cv2.rectangle(img, tuple(bb[0]), tuple(bb[1]), (75, 235, 224), 1, cv2.LINE_AA)
    xy = np.rint(points[:, :2] * scale + pad).astype(int)
    edges = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),
             (6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
    for a, b in edges:
        if points[a, 2] and points[b, 2]:
            cv2.line(img, tuple(xy[a]), tuple(xy[b]), (147, 240, 139), 1, cv2.LINE_AA)
    for i, coord in enumerate(xy):
        if points[i, 2]:
            cv2.circle(img, tuple(coord), 3, (225, 246, 95) if COCO17[i].startswith("left_") else (100, 155, 255),
                       -1 if points[i, 2] == 2 else 1, cv2.LINE_AA)
    cv2.putText(img, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1, cv2.LINE_AA)
    return img


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def scene_figure(path, pairs, source_rows, catalogs):
    by_id = {row["sample_id"]: row for row in source_rows}
    strips = []
    for pair in pairs:
        two = []
        for role in ROLES:
            key = pair[role]
            row = by_id[key]
            _, _, image, box, points = audit_row(row, catalogs)
            two.append(panel(image, box, points, f"{role} · {key.rsplit(':', 1)[1]}", 420, 240))
        strips.append(np.hstack(two))
    require(cv2.imwrite(str(path), np.vstack(strips)), "Scene figure could not be saved")


def main():
    check_disk_space(ROOT, 3 * 2**30 + 64 * 2**20)
    manifest_sha = hashlib.sha256(local_bytes(INDEX)).hexdigest()
    require(manifest_sha == REVIEWED_MANIFEST, "Rerun semantic and scene adjudication on the changed inventory")
    with INDEX.open() as stream:
        inventory = list(csv.DictReader(stream))
    counts = Counter(row["role"] for row in inventory if row["eligible"] == "True")
    require(counts == {"train": 2128, "validation": 433, "test": 199}, f"Inventory count changed: {counts}")
    rows = [r for r in inventory if r["eligible"] == "True" and r["role"] in ROLES]
    catalogs = annotation_catalog(rows)
    DEST.mkdir(exist_ok=False)
    staging = DEST / "yolo_review_v1"
    figures = DEST / "visualisations"
    figures.mkdir()
    rng = random.Random(2026)
    grouped = defaultdict(list)
    for row in rows:
        kind = classify(row)
        group = row["group_id"] if kind == "infant_synthetic_mini" else kind
        grouped[row["role"], group].append(row["sample_id"])
    sample_sets = {key: set(rng.sample(ids, min(12 if key[1].startswith("MINI:") else 8, len(ids))))
                   for key, ids in sorted(grouped.items())}
    difficult = {18, 150, 279, 300, 479, 10736, 10882}
    records = []
    tiles = defaultdict(list)
    role_paths = defaultdict(list)
    for row in rows:
        key = row["sample_id"]
        try:
            record, text, bgr, box, points = audit_row(row, catalogs)
        except (ValueError, OSError, KeyError, cv2.error) as exc:
            records.append({**row, "domain": classify(row), "conversion_status": "rejected",
                            "conversion_failure": str(exc)})
            continue
        role, kind = row["role"], record["domain"]
        record["visual_hashes"] = fingerprints(bgr)
        record["validation_status"] = review_status(record)
        stem = key.replace(":", "__")
        image = staging / "images" / role / (stem + ".jpg")
        target = staging / "labels" / role / (stem + ".txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        image.symlink_to(os.path.relpath(SOURCE / row["image"], image.parent))
        target.write_text(text)
        record["yolo_image"] = str(image.relative_to(DEST))
        record["yolo_label"] = str(target.relative_to(DEST))
        role_paths[role].append(f"./images/{role}/{stem}.jpg")
        records.append(record)
        group = row["group_id"] if kind == "infant_synthetic_mini" else kind
        if key in sample_sets[role, group]:
            tiles[role, group].append((key, panel(bgr, box, points, f"{role} {group} {row['image_id']}")))
        if row["pool"] == "infant" and int(float(row["image_id"])) in difficult:
            cv2.imwrite(str(figures / f"{stem}.png"), panel(bgr, box, points, f"{role} {stem}", 630, 460))
    for (role, group), items in tiles.items():
        padded = [tile for _, tile in items]
        padded += [np.full_like(padded[0], 32)] * ((-len(padded)) % 4)
        grid = np.vstack([np.hstack(padded[i:i + 4]) for i in range(0, len(padded), 4)])
        cv2.imwrite(str(figures / f"{role}_{group.replace(':', '_')}.jpg"), grid)
    for role in ROLES:
        (staging / f"{role}.txt").write_text("\n".join(role_paths[role]) + "\n")
    (staging / "dataset.yaml").write_text(
        "# Vue COCO17 de revue. Les labels synthétiques de cette version sont spatialement incohérents.\n"
        "# Entraînement bloqué par le contrôle d'intégrité. Voir ../dataset_audit.md.\n"
        f"path: {staging}\ntrain: train.txt\nval: validation.txt\n"
        "names: {0: person}\nkpt_shape: [17, 3]\n"
        f"flip_idx: {FLIP17}\n")
    valid = [row for row in records if row["conversion_status"] == "valid"]
    overlaps = {key: len({r[key] for r in valid if r["role"] == "train"}
                        & {r[key] for r in valid if r["role"] == "validation"})
                for key in ("sample_id", "image", "group_id", "provenance_id", "sha256", "pixel_sha256")}
    duplicate_ids = {}
    for key in ("sha256", "pixel_sha256"):
        hashes = defaultdict(list)
        for row in valid:
            hashes[row[key]].append(row["sample_id"])
        duplicate_ids[key] = [ids for ids in hashes.values() if len(ids) > 1]
    by_domain = {}
    for role, kind in sorted({(r["role"], r["domain"]) for r in records}):
        subset = [r for r in valid if r["role"] == role and r["domain"] == kind]
        by_domain[f"{role}|{kind}"] = {
            "valid_conversion": len(subset), "groups": len({r["group_id"] for r in subset}),
            "clipped": sum(r["clipped_box"] for r in subset), "some_points_outside_box": sum(r["outside_box"] > 0 for r in subset),
            "counter_mismatches": sum(r["counter_disagrees"] for r in subset),
            "visibility_counts": [sum(r["visibility"][v] for r in subset) for v in range(3)],
            "source_license_ids": dict(Counter(r["source_licence_id"] for r in subset)),
        }
    pairs = top_cross_pairs(records)
    scene_figure(figures / "scenes_train_validation.jpg",
                 [*pairs[:5], {"train": "syrip:train_infant:150", "validation": "syrip:train_infant:18"}],
                 rows, catalogs)
    facts = {"inventory_sha256": manifest_sha, "inventory": dict(counts),
             "source_annotations_loaded": sorted(catalogs), "test_annotated_images_opened": 0,
             "by_domain": by_domain, "roles_exact_overlap": overlaps, "duplicate_content": duplicate_ids,
             "conversion_failures": [r for r in records if r["conversion_status"] != "valid"],
             "max_pose_round_trip_px": max(r["round_trip_max_px"] for r in valid), "visually_sampled": {
                 "|".join(key): [i for i, _ in these] for key, these in tiles.items()},
             "closest_cross_role_pairs": pairs}
    (DEST / "audit_measurements.json").write_text(json.dumps(facts, indent=2, allow_nan=False) + "\n")
    write_csv(DEST / "dataset_manifest.csv", records)
    print(json.dumps({k: v for k, v in facts.items() if k != "visually_sampled"}, indent=2))


if __name__ == "__main__":
    raise SystemExit("Historical audit retired. See scripts/syrip_security_audit.py for the role-gated audit.")
