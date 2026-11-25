"""Versioned preparation only: no training, model selection or source rewriting."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .phase2d_blockers import ROOT, DATA, read_csv, read_json, write_csv, write_json, no_known_leaks

OUT=ROOT/"reports/phase2d/v3"
OLD=ROOT/"reports/phase2c/v1/manifests"
SEED=2026


def frame(path):
    return pd.read_csv(path,keep_default_na=False,dtype={"sequence":str,"frame_id":str,"recording":str})


def policy():
    value = read_json(OUT / "preparation_protocol.json")
    if value["version"] != "phase2d-v3" or value["seed"] != SEED:
        raise ValueError("Unexpected frozen v3 preparation policy")
    return value


def partitions(name,rows):
    (OUT/"partitions").mkdir(exist_ok=True)
    usable=[r for r in rows if str(r.get("eligible",True)).lower()=="true"]
    no_known_leaks(usable)
    for role in ("train","validation","test"):
        write_csv(OUT/"partitions"/f"{name}_{role}.csv",[r for r in usable if r["role"]==role])
    return dict(sorted(Counter(r["role"] for r in usable).items()))


def prepare_inherited():
    policy()
    source = OLD / "syrip.csv"
    rows = read_csv(source)
    for row in rows:
        row["inherited_role_2c"] = row["role"]
        row["preparation_version"] = "phase2d_v3"
    no_known_leaks([row for row in rows if row["eligible"] == "True"])
    write_csv(OUT / "syrip_manifest.csv", rows)
    print(partitions("syrip", rows), flush=True)


def finalize_mini():
    policy()
    check=read_json(OUT/"recovery_checkpoint.json")
    if check["status"]!="complete":raise ValueError("Recovery not complete; no full MINI partitions")
    rows=read_csv(OUT/"mini_rgbd_validated_manifest.csv")
    if len(rows)!=7507 or len({r["sample_id"] for r in rows})!=7507:raise ValueError("Duplicate/missing validated frame")
    files=read_csv(OUT/"mini_annotation_integrity.csv")
    if len(files)!=15014 or len({r["path"] for r in files})!=15014:raise ValueError("Duplicate/missing validated annotation")
    sy=[r for r in read_csv(OLD/"syrip.csv") if r["eligible"]=="True"]
    no_known_leaks(rows+sy)
    roles=partitions("mini_rgbd_pose",rows)
    reference=[r for r in files if r["phase1_reference_available"]=="True"]
    if any(r["phase1_reference_match"]!="True" for r in reference):raise ValueError("Hash mismatch")
    from .phase2d_v3_recovery import read_joints_bytes
    coordinate_review=[]
    for r in rows:
        p,_=read_joints_bytes(DATA/"MINI-RGBD_web"/r["joints_2Ddep"])
        q,_=read_joints_bytes(DATA/"MINI-RGBD_web"/r["joints_3D"])
        nonzero=q[:,2]!=0
        coordinate_review.append({"sequence":r["sequence"],"frame_id":r["frame_id"],
            "z_3d_nonzero_count":int(nonzero.sum()),
            "median_numeric_z2d_over_z3d":float(np.median(p[nonzero,2]/q[nonzero,2])) if nonzero.any() else "",
            "max_abs_z2d_minus_1000_z3d":float(np.max(np.abs(p[:,2]-1000*q[:,2]))),
            "metric_units_inferred":False,"calibrated_reprojection_performed":False})
    write_csv(OUT/"mini_coordinate_consistency.csv",coordinate_review)
    excluded=[r for r in read_csv(OLD/"mini_rgbd.csv") if r["eligible_rgb_depth"]!="True"]
    write_csv(OUT/"mini_rgbd_exclusions.csv",excluded)
    write_csv(OUT/"joint_mini_syrip_partition_audit.csv",[{"sample_id":r["sample_id"],"group_id":r["group_id"],
        "role":r["role"],"sha256":r["sha256"],"pixel_sha256":r["pixel_sha256"],"known_leak_check":"passed"} for r in rows+sy])
    result={"status":"PARTIAL","validated_frames":len(rows),"validated_annotation_files":len(files),
        "newly_requested_files":check["requested_files"],"prior_reference_hashes_available_and_matching":len(reference),
        "new_reference_hashes_without_prior_comparison":len(files)-len(reference),
        "logical_annotation_bytes":sum(int(r["logical_bytes"]) for r in files),
        "allocated_annotation_bytes":sum(int(r["allocated_bytes"]) for r in files),
        "authorized_allocation_increase_bytes":check["allocation_increase_bytes"],"roles":roles,
        "sequence_counts":dict(sorted(Counter(r["sequence"] for r in rows).items())),
        "known_joint_mini_syrip_leaks":0,"all_25_points_inside_images":True,"metric_depth_units_verified":False,
        "max_numeric_z2d_minus_1000_z3d_error":max(r["max_abs_z2d_minus_1000_z3d"] for r in coordinate_review),
        "full_anatomical_joint_names_verified":False,"subject_identities_verified":False,
        "remaining_unrecovered_joint_files_outside_scope":986,"tpose24_recovered":False}
    write_json(OUT/"mini_result.json",result)
    print(result,flush=True)
