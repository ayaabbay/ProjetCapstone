"""Métadonnées de préparation et contrôle des fuites ; aucune création de split aléatoire."""
from __future__ import annotations

import pandas as pd


def assert_group_disjoint(frame, group_column="group_id", split_column="split_role"):
    """Refuse qu'un groupe connu apparaisse dans plusieurs rôles attribués."""
    known = frame[~frame[group_column].astype(str).str.startswith("unknown_subject:")]
    assigned = known[known[split_column].isin(["train", "validation", "test"])]
    overlap = assigned.groupby(group_column)[split_column].nunique()
    conflicts = overlap[overlap > 1].index.tolist()
    if conflicts:
        raise ValueError(f"Groupes présents dans plusieurs partitions : {conflicts}")
    return True


def prepare_metadata(out, inventory):
    records = []
    configs = [("AIR_400", "air400_manifest.csv", "video", "split"),
               ("MINI-RGBD_web", "mini_rgbd_manifest.csv", "rgb", "split"),
               ("syrip", "syrip_manifest.csv", "image", "split"),
               ("infanface-public", "infanface_manifest.csv", "image", "partition"),
               ("neonatal_robin_polysomnography", "neonatal_psg_manifest.csv", "edf", "split")]
    for dataset, filename, path_column, split_column in configs:
        path = out / filename
        if not path.exists():
            continue
        frame = pd.read_csv(path, dtype={"sequence": str, "frame_id": str, "recording": str}).fillna("")
        for row in frame.to_dict("records"):
            if not row[path_column]:
                continue
            original = row[split_column]
            role = "train" if original in ("train_infant", "train_pre_infant", "infanface-train") else "test" if original in ("validate_infant", "infanface-test") else "unassigned"
            records.append({"dataset": dataset, "path": dataset + "/" + row[path_column], "group_id": row["group_id"],
                            "original_split": original, "split_role": role,
                            "subject_identity_verified": row.get("subject_identity_verified",dataset!="AIR_400" and not row["group_id"].startswith(("unknown_subject:","COCO:"))),
                            "group_identity_level": "source_image_only" if row["group_id"].startswith("COCO:") else "subject_unknown" if row["group_id"].startswith("unknown_subject:") else "sequence_provenance" if row["group_id"].startswith("MINI:") else "subject_directory_or_recording",
                            "preparation_status": row.get("preparation_status", "review_required"),
                            "training_authorized_in_phase1": False})
    combined = pd.DataFrame(records)
    combined = combined.merge(inventory[["path", "sha256", "status","available_locally"]], on="path", how="left", validate="many_to_one")
    assigned = combined[combined["split_role"].isin(["train", "validation", "test"]) & combined["sha256"].notna() & combined["sha256"].ne("")]
    counts = assigned.groupby("sha256")["split_role"].nunique()
    bad_hashes = counts[counts > 1].index
    combined["cross_split_content_conflict"] = combined["sha256"].isin(bad_hashes)
    combined.loc[combined["cross_split_content_conflict"] & combined["split_role"].eq("train"),"preparation_status"] = "exclude_train_duplicate_of_official_test"
    combined.to_csv(out / "preparation_metadata.csv", index=False)
    assigned[assigned["sha256"].isin(bad_hashes)].to_csv(out / "cross_split_exact_duplicates.csv", index=False)
    known = assigned[~assigned["group_id"].str.startswith("unknown_subject:")]
    group_counts = known.groupby("group_id")["split_role"].nunique()
    known[known["group_id"].isin(group_counts[group_counts > 1].index)].to_csv(out / "cross_split_group_conflicts.csv", index=False)
    # L'absence de conflit exact ne prouve pas l'absence de sujets communs ni de quasi-doublons.
    return {"metadata_rows": len(combined), "cross_split_exact_duplicate_hashes": len(bad_hashes),
            "cross_split_known_group_conflicts": int((group_counts > 1).sum()),
            "unknown_subject_rows": int((~combined["subject_identity_verified"]).sum()),
            "new_splits_created": False, "near_duplicate_detection": "non exécutée ; SHA-256 et provenance uniquement"}
