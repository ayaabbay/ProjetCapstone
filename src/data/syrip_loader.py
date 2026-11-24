"""SyRIP COCO : garder les domaines et les partitions d'origine séparés."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .common import checked_path, dataset_root,require_local,is_local
from .mini_rgbd_loader import COCO_BODY_MAPPING, load_joints


def load_annotations(path: Path) -> dict:
    require_local(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("images", "annotations", "categories"):
        if not isinstance(data.get(key), list):
            raise ValueError(f"Champ COCO manquant/invalide : {key}")
    return data


def keypoints(annotation, expected=17):
    values = np.asarray(annotation["keypoints"], dtype=float)
    if values.size != expected * 3 or not np.isfinite(values).all():
        raise ValueError(f"{expected} triplets de keypoints finis attendus")
    values = values.reshape(expected, 3)
    if not np.isin(values[:, 2], [0, 1, 2]).all():
        raise ValueError("Visibilité COCO hors {0,1,2}")
    return values


def infer_group(image):
    original = image.get("original_file_name", "")
    if image.get("image_source") == "MINI_dataset" or image.get("is_synthetic") and re.match(r"\d{2}/syn_", original):
        return "MINI:" + original.split("/")[0]
    if image.get("coco_url"):
        return "COCO:" + Path(image["coco_url"]).stem
    return "unknown_subject:" + image["file_name"]


def image_manifest(root=None):
    source = dataset_root("syrip", root)
    rows = []
    for path in sorted((source / "annotations").glob("*.json")):
        data = load_annotations(path)
        split = path.stem.removeprefix("person_keypoints_")
        by_image = {}
        for annotation in data["annotations"]:
            by_image.setdefault(annotation["image_id"], []).append(annotation)
        for image in data["images"]:
            relative = f"images/{split}/{image['file_name']}"
            target = checked_path(source, relative)
            annotations = by_image.get(image["id"], [])
            synthetic = image.get("is_synthetic")
            rows.append({"image_id": image["id"], "image": relative, "exists": target.is_file(),
                         "split": split, "domain": "synthetic" if synthetic is True else "real" if synthetic is False else "unknown",
                         "group_id": infer_group(image), "source": image.get("image_source", "COCO" if image.get("coco_url") else "unspecified"),
                         "original_file_name": image.get("original_file_name", ""), "posture": image.get("posture", ""),
                         "width_declared": image["width"], "height_declared": image["height"],
                         "annotation_count": len(annotations), "subject_split_verified": False})
    return pd.DataFrame(rows)


def analyze(root, out, inventory):
    source = dataset_root("syrip", root)
    manifest = image_manifest(root)
    problems, provenance, vocabularies = [], [], {}
    images_by_path = inventory[inventory["dataset"] == "syrip"].set_index("path").to_dict("index")
    visibility_counts, posture_counts = {}, {}
    for path in sorted((source / "annotations").glob("*.json")):
        data = load_annotations(path)
        split = path.stem.removeprefix("person_keypoints_")
        vocabularies[split] = data["categories"][0]["keypoints"]
        images = {image["id"]: image for image in data["images"]}
        for kind in ("images", "annotations"):
            ids = [item["id"] for item in data[kind]]
            if len(set(ids)) != len(ids):
                problems.append({"split": split, "image_id": "", "issue": "duplicate_" + kind + "_ids"})
        for image in data["images"]:
            rel = f"syrip/images/{split}/{image['file_name']}"
            actual = images_by_path.get(rel)
            if actual is None:
                problems.append({"split": split, "image_id": image["id"], "issue": "missing_image"})
            elif actual.get("width") != image["width"] or actual.get("height") != image["height"]:
                problems.append({"split": split, "image_id": image["id"], "issue": "declared_actual_dimensions_mismatch"})
            if image.get("posture"):
                posture_counts[image["posture"]] = posture_counts.get(image["posture"], 0) + 1
        for annotation in data["annotations"]:
            identifier = {"split": split, "image_id": annotation["image_id"]}
            try:
                points = keypoints(annotation, len(vocabularies[split]))
                image = images.get(annotation["image_id"])
                if image is None:
                    raise ValueError("annotation_without_image_entry")
                if annotation.get("category_id") not in {c["id"] for c in data["categories"]}:
                    problems.append(identifier | {"issue": "unknown_category_id"})
                visible = points[:, 2] > 0
                for value, count in zip(*np.unique(points[:, 2], return_counts=True)):
                    key = str(int(value))
                    visibility_counts[key] = visibility_counts.get(key, 0) + int(count)
                if annotation.get("num_keypoints") != int(visible.sum()):
                    problems.append(identifier | {"issue": "num_keypoints_mismatch", "declared": annotation.get("num_keypoints"), "actual": int(visible.sum())})
                if ((points[visible, 0] < 0) | (points[visible, 0] >= image["width"]) | (points[visible, 1] < 0) | (points[visible, 1] >= image["height"])).any():
                    problems.append(identifier | {"issue": "keypoints_outside_declared_image"})
                bbox = np.asarray(annotation.get("bbox", []), dtype=float)
                if bbox.shape != (4,) or not np.isfinite(bbox).all() or (bbox[2:] <= 0).any():
                    problems.append(identifier | {"issue": "invalid_bbox"})
                group = infer_group(image)
                if group.startswith("MINI:"):
                    match = re.search(r"(\d{2})/syn_(\d{5})", image["original_file_name"])
                    if match:
                        seq, frame_id = match.groups()
                        mini = dataset_root("MINI-RGBD_web", root) / seq / "joints_2Ddep" / f"syn_joints_2Ddep_{frame_id}.txt"
                        entry = identifier | {"group_id": group, "source": image["original_file_name"], "mini_annotation_exists": mini.is_file(),"mini_annotation_local":is_local(mini)}
                        if is_local(mini):
                            native = load_joints(mini)
                            differences = [float(np.max(np.abs(points[coco, :2] - native[index, :2]))) for coco, index in COCO_BODY_MAPPING.items() if visible[coco]]
                            entry["max_body_joint_difference_px"] = max(differences) if differences else None
                            entry["nose_difference_px"] = float(np.max(np.abs(points[0, :2] - native[24, :2]))) if visible[0] else None
                        provenance.append(entry)
            except Exception as exc:
                problems.append(identifier | {"issue": str(exc)})
    problem_counts = {}
    for issue in problems:
        key = (issue["split"],issue["image_id"])
        problem_counts[key] = problem_counts.get(key,0)+1
    manifest["annotation_issue_count"] = [problem_counts.get((row.split,row.image_id),0) for row in manifest.itertuples()]
    manifest["preparation_status"] = np.where(manifest["annotation_issue_count"]>0,"review_annotation_issues","candidate_after_provenance_review")
    manifest.to_csv(out / "syrip_manifest.csv", index=False)
    pd.DataFrame(problems, columns=["split", "image_id", "issue", "declared", "actual"]).to_csv(out / "syrip_annotation_issues.csv", index=False)
    links = pd.DataFrame(provenance)
    links.to_csv(out / "mini_syrip_provenance.csv", index=False)
    expected = set("syrip/" + p for p in manifest["image"])
    actual = set(inventory[(inventory["dataset"] == "syrip") & (inventory["extension"] == ".jpg")]["path"])
    splits = {name: {"images": len(group), "domains": group["domain"].value_counts().to_dict(),
                     "sources": group["source"].value_counts().to_dict()} for name, group in manifest.groupby("split")}
    return {"splits": splits, "keypoint_names": vocabularies, "visibility_values": visibility_counts,
            "posture_labels": posture_counts, "unannotated_images": sorted(actual - expected),
            "missing_images": manifest[~manifest["exists"]]["image"].tolist(),
            "annotation_issues": dict(pd.Series([row["issue"] for row in problems], dtype=str).value_counts().items()),
            "mini_provenance_links": len(links), "mini_links_available_locally": int(links["mini_annotation_local"].sum()) if len(links) else 0,
            "mini_groups": sorted(set(manifest[manifest["group_id"].str.startswith("MINI:")]["group_id"])),
            "max_verified_body_difference_px": float(links["max_body_joint_difference_px"].max()) if len(links) and links["max_body_joint_difference_px"].notna().any() else None,
            "compatibility": "12 articulations corporelles COCO/SMIL mappables ; vérifier gauche/droite et nez. Quatre points yeux/oreilles absents de MINI. Pas de fusion automatique.",
            "split": "conserver train_infant/train_pre_infant/validate_infant ; validate_infant correspond à Test100 dans le dépôt officiel. Aucun sujet réel identifié : indépendance des sujets non démontrée.",
            "pretraining": "train_pre_infant comprend des personnes COCO : ne pas considérer ce dossier comme exclusivement infantile"}
