"""InfAnFace : 68 repères Multi-PIE et attributs au niveau de l'image."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import checked_path, dataset_root,require_local


def load_labels(root=None):
    source = dataset_root("infanface-public", root)
    require_local(source/"labels.csv")
    labels = pd.read_csv(source / "labels.csv")
    expected = [f"gt-{axis}{i}" for i in range(68) for axis in ("x", "y")]
    missing = set(expected + ["image-set", "filename", "partition"]) - set(labels.columns)
    if missing:
        raise ValueError(f"Colonnes InfAnFace absentes : {sorted(missing)}")
    return labels


def landmarks(row):
    points = np.asarray([[row[f"gt-x{i}"], row[f"gt-y{i}"]] for i in range(68)], dtype=float)
    if not np.isfinite(points).all():
        raise ValueError("Landmarks non finis")
    return points


def image_path(row, root=None):
    source = dataset_root("infanface-public", root)
    return checked_path(source, f"images/{row['image-set']}/{row['filename']}")


def analyze(root, out, inventory):
    source = dataset_root("infanface-public", root)
    labels = load_labels(root)
    rows, issues = [], []
    lookup = inventory[inventory["dataset"] == "infanface-public"].set_index("path").to_dict("index")
    for item in labels.to_dict("records"):
        path = image_path(item, root)
        relative = str(path.relative_to(source))
        info = lookup.get("infanface-public/" + relative, {})
        row = {"image": relative, "exists": path.is_file(), "partition": item["partition"],
               "subpartition": item.get("subpartition", ""), "batch": item["image-set"],
               "group_id": "unknown_subject:" + relative, "subject_split_verified": False,
               **{key: item.get(key) for key in ("turned", "occluded", "expressive", "tilted")},
               "width": info.get("width"), "height": info.get("height")}
        if not path.is_file():
            issues.append({"image": relative, "issue": "missing_image"})
        try:
            points = landmarks(item)
            row["landmark_count"] = len(points)
            if info and ((points[:, 0] < 0) | (points[:, 0] >= info["width"]) | (points[:, 1] < 0) | (points[:, 1] >= info["height"])).any():
                issues.append({"image": relative, "issue": "landmarks_outside_image"})
        except ValueError as exc:
            issues.append({"image": relative, "issue": str(exc)})
        for key in ("turned", "occluded", "expressive", "tilted"):
            if item.get(key) not in (0, 1):
                issues.append({"image": relative, "issue": "invalid_attribute_" + key})
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame["image"].duplicated().any():
        issues.extend({"image": name, "issue": "duplicate_label_row"} for name in frame[frame["image"].duplicated()]["image"])
    affected = {row["image"] for row in issues}
    frame["preparation_status"] = np.where(frame["image"].isin(affected),"review_annotation_issues","candidate_official_split_subject_provenance_unverified")
    frame.to_csv(out / "infanface_manifest.csv", index=False)
    pd.DataFrame(issues, columns=["image", "issue"]).to_csv(out / "infanface_issues.csv", index=False)
    actual = set(inventory[(inventory["dataset"] == "infanface-public") & inventory["extension"].isin([".jpg", ".png"])]["path"].str.removeprefix("infanface-public/"))
    return {"label_rows": len(labels), "images_present": int(frame["exists"].sum()), "landmark_count": 68,
            "batches": frame["batch"].value_counts().to_dict(), "partitions": frame["partition"].value_counts().to_dict(),
            "subpartitions": frame["subpartition"].value_counts().to_dict(),
            "attributes": {key: {str(k): int(v) for k, v in frame[key].value_counts().items()} for key in ("turned", "occluded", "expressive", "tilted")},
            "issues": issues, "unannotated_images": sorted(actual - set(frame["image"])),
            "occlusion_scope": "attribut binaire par image ; aucune visibilité par landmark ni annotation temporelle",
            "license": "readme.md local : recherche/enseignement/expérimentation non commerciaux ; expérimental, pas destiné au diagnostic ni à l'incorporation dans un produit",
            "split": "respecter les partitions officielles ; pas de validation locale dédiée. Identifiants sujets/vidéos d'origine absents, indépendance non démontrée."}
