"""Lecteur MINI-RGBD : jointures par identifiant de frame, jamais par position de liste."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .common import dataset_root, read_image,is_local,require_local,DataNotLocalError

# Ordre SMIL/SMPL, corroboré pour les 12 articulations communes par les coordonnées SyRIP.
JOINT_NAMES = ["pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
               "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar",
               "right_collar", "head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
               "left_wrist", "right_wrist", "left_hand", "right_hand", "nose"]
COCO_BODY_MAPPING = {5: 16, 6: 17, 7: 18, 8: 19, 9: 20, 10: 21, 11: 1, 12: 2, 13: 4, 14: 5, 15: 7, 16: 8}
SKELETON = [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (4, 7), (5, 8), (7, 10), (8, 11), (3, 6),
            (6, 9), (9, 12), (12, 15), (12, 13), (12, 14), (13, 16), (14, 17), (16, 18), (17, 19),
            (18, 20), (19, 21), (20, 22), (21, 23), (15, 24)]


def load_joints(path: Path, schema="sequence") -> np.ndarray:
    """Schéma explicite : sequence=25 points ; tpose=24, sans ajout de point fictif."""
    require_local(path)
    if schema not in {"sequence", "tpose"}:
        raise ValueError("Schéma attendu : sequence ou tpose")
    expected = 24 if schema == "tpose" else 25
    values = np.loadtxt(path, ndmin=2)
    if values.shape != (expected, 4) or not np.isfinite(values).all():
        raise ValueError(f"{expected} lignes (x,y,z,id) attendues pour {schema} : {path}, trouvé {values.shape}")
    if not np.array_equal(values[:, 3], np.arange(expected)):
        raise ValueError(f"Identifiants de joints invalides : {path}")
    return values


def tpose_manifest(root=None):
    """Conserve la T-pose à part : les ID communs ne prouvent pas leur sémantique."""
    source = dataset_root("MINI-RGBD_web", root)
    rows = []
    for path in sorted(source.glob("*/tpose/syn_joints*.txt")):
        row = {"path":str(path.relative_to(source)), "schema":"tpose", "expected_joints":24,
               "available_locally":is_local(path), "mapping_to_sequence":"not_applied_semantic_documentation_required"}
        if row["available_locally"]:
            try:
                values=load_joints(path,schema="tpose")
                row.update(actual_joints=len(values),status="ok",ids="0..23")
            except Exception as exc:
                row.update(status="error",error=str(exc))
        else:
            row["status"]="not_local"
        rows.append(row)
    return pd.DataFrame(rows)


def sequence_manifest(root=None) -> pd.DataFrame:
    source = dataset_root("MINI-RGBD_web", root)
    rows = []
    for sequence in sorted(p for p in source.iterdir() if p.is_dir() and p.name.isdigit()):
        indexed = {}
        for modality in ("rgb", "depth", "fg_mask", "joints_2Ddep", "joints_3D", "smil_params"):
            for path in sorted((sequence / modality).glob("*")):
                if not path.is_file():
                    continue
                match = re.search(r"\d{5}", path.stem)
                if not match:
                    continue
                frame_id = match.group()
                role = path.stem.split("_")[-1] if modality == "smil_params" else modality
                indexed.setdefault(frame_id, {})[role] = str(path.relative_to(source))
        for frame_id, paths in sorted(indexed.items()):
            rows.append({"sequence": sequence.name, "frame_id": frame_id, "group_id": "MINI:" + sequence.name,
                         "split": "unassigned_sequence_group_required", **paths,
                         "rgb_depth_pose_local_complete": all(key in paths and is_local(source/paths[key]) for key in ("rgb","depth","joints_2Ddep","joints_3D")),
                         "rgb_depth_pose_complete": all(key in paths for key in ("rgb", "depth", "joints_2Ddep", "joints_3D"))})
    return pd.DataFrame(rows).fillna("")


def load_sample(row, root=None):
    source = dataset_root("MINI-RGBD_web", root)
    if not row["rgb"]:
        raise FileNotFoundError("Frame RGB absente : utiliser le manifeste pour filtrer")
    return {"rgb": read_image(source / row["rgb"]), "depth": read_image(source / row["depth"], unchanged=True),
            "joints_2d": load_joints(source / row["joints_2Ddep"]), "joints_3d": load_joints(source / row["joints_3D"])}


def analyze(root, out, inventory):
    source = dataset_root("MINI-RGBD_web", root)
    frame = sequence_manifest(root)
    file_status=inventory[inventory["dataset"]=="MINI-RGBD_web"].set_index("path")["status"].to_dict()
    frame["rgb_depth_pose_validated"]=[all(file_status.get("MINI-RGBD_web/"+row.get(key,""))=="ok" for key in ("rgb","depth","joints_2Ddep","joints_3D")) for row in frame.to_dict("records")]
    issues = []
    def validate_row(row):
        local_issues=[]
        for modality in ("rgb", "depth", "fg_mask", "joints_2Ddep", "joints_3D", "pose", "trans"):
            if not row.get(modality):
                local_issues.append({"sequence": row["sequence"], "frame_id": row["frame_id"], "issue": "missing_" + modality})
            elif file_status.get("MINI-RGBD_web/"+row[modality])=="error":
                local_issues.append({"sequence":row["sequence"],"frame_id":row["frame_id"],"issue":"invalid_"+modality})
        for modality in ("joints_2Ddep", "joints_3D"):
            if row.get(modality):
                try:
                    values = load_joints(source / row[modality])
                    if modality == "joints_2Ddep" and ((values[:, 0] < 0) | (values[:, 0] >= 640) | (values[:, 1] < 0) | (values[:, 1] >= 480)).any():
                        local_issues.append({"sequence": row["sequence"], "frame_id": row["frame_id"], "issue": "joints_outside_640x480"})
                except DataNotLocalError:
                    local_issues.append({"sequence":row["sequence"],"frame_id":row["frame_id"],"issue":"not_local_"+modality})
                except Exception as exc:
                    local_issues.append({"sequence": row["sequence"], "frame_id": row["frame_id"], "issue": str(exc)})
        return local_issues
    with ThreadPoolExecutor(max_workers=32) as pool:
        for local_issues in pool.map(validate_row,frame.to_dict("records")):
            issues.extend(local_issues)
    frame["preparation_status"] = np.where(frame["rgb_depth_pose_complete"], "candidate_after_group_and_schema_review", "exclude_missing_rgb_depth_or_pose")
    frame.loc[frame["rgb_depth_pose_complete"] & ~frame["rgb_depth_pose_local_complete"],"preparation_status"]="exclude_not_local_modality"
    frame.loc[frame["rgb_depth_pose_local_complete"] & ~frame["rgb_depth_pose_validated"],"preparation_status"]="exclude_invalid_modality"
    frame.to_csv(out / "mini_rgbd_manifest.csv", index=False)
    pd.DataFrame(issues, columns=["sequence", "frame_id", "issue"]).to_csv(out / "mini_rgbd_issues.csv", index=False)
    tposes=tpose_manifest(root)
    tposes.to_csv(out/"mini_rgbd_tpose_manifest.csv",index=False)
    local = inventory[inventory["dataset"] == "MINI-RGBD_web"]
    sizes = local[local["extension"] == ".png"].groupby(["width", "height", "dtype"]).size()
    sequences = {}
    for sequence, group in frame.groupby("sequence"):
        ids = sorted(int(value) for value in group["frame_id"])
        sequences[str(sequence)] = {"frames_union": len(group), "complete_rgb_depth_pose": int(group["rgb_depth_pose_complete"].sum()),
                                   "locally_readable_rgb_depth_pose":int(group["rgb_depth_pose_local_complete"].sum()),
                                   "validated_rgb_depth_pose":int(group["rgb_depth_pose_validated"].sum()),
                                   "metadata_available": {name: (source / str(sequence) / name).exists() for name in ("bg_plane.txt","smil_shape_betas.txt","tpose")},
                                   "missing_frame_ids_in_union": sorted(set(range(ids[0], ids[-1]+1)) - set(ids)),
                                   **{k + "_files": int(group[k].ne("").sum()) if k in group else 0 for k in ("rgb", "depth", "joints_2Ddep", "joints_3D", "pose", "trans")}}
    return {"sequences": sequences, "joint_count": 25, "joint_names": JOINT_NAMES,
            "tpose": {"expected_joints":24,"sequence_joints":25,"files":len(tposes),"statuses":tposes["status"].value_counts().to_dict(),"fusion_performed":False,"mapping":"indices 0..23 communs ; correspondance anatomique complète à confirmer, aucun point 24 inventé"},
            "joint_name_evidence": "ordre SMIL/SMPL présumé ; 12 articulations corporelles + nez vérifiés contre les annotations SyRIP de même provenance",
            "image_dimensions_dtypes": {str(k): int(v) for k, v in sizes.items()},
            "issues": dict(pd.Series([r["issue"] for r in issues], dtype=str).value_counts().items()),
            "missing_published_sequences": [f"{i:02d}" for i in range(1, 13) if f"{i:02d}" not in sequences],
            "documentation_missing": "README.txt et licence absents localement ; spécification complète des noms/unités/calibration à archiver",
            "population": "rendus synthétiques de nourrissons (documentation Fraunhofer), mouvements transférés de captures réelles",
            "units": "images profondeur uint16 ; 2D troisième colonne proche de 1000 fois z 3D. mm/m cohérents numériquement, à confirmer par README officiel",
            "fps": "aucune horloge de séquence locale ; ne pas convertir les indices en secondes sans documentation",
            "split": "pas de split officiel local ; conserver chaque séquence et ses dérivés SyRIP dans un même groupe"}
