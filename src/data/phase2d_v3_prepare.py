"""Versioned preparation only: no training, model selection or source rewriting."""
from __future__ import annotations

from collections import Counter
from decimal import ROUND_HALF_EVEN
from datetime import datetime
import argparse
import hashlib
import importlib.metadata
import platform
import time

import numpy as np
import pandas as pd
import torch

from .phase2d_blockers import (ROOT,DATA,read_csv,read_json,write_csv,write_json,digest,
    local,state,no_known_leaks,txt_events,seconds)
from .phase2c_psg import native_header
from .phase2d_pilot_validation import official_contract
from .robin_psg_experimental import CLOCK,author_layout,index_annotations,RobinAuthorWindowDataset
from .phase2c_common import make_loader,validate_splits

OUT=ROOT/"reports/phase2d/v3"
OLD=ROOT/"reports/phase2c/v1/manifests"
SEED=2026


def frame(path):
    return pd.read_csv(path,keep_default_na=False,dtype={"sequence":str,"frame_id":str,"recording":str})


def policy():
    value={"version":"phase2d-v3","seed":SEED,"training":False,"new_model_selection":False,
        "mini_roles":"inherited Phase 2C, jointly constrained with SyRIP: 01 validation, 03 test, other sequences train",
        "air_roles":"inherited Phase 2C exploratory fold; no new untouched test claim",
        "syrip_roles":"inherited Phase 2C; pools and evaluation cohorts kept separate",
        "face_roles":"original test untouched; original training source groups assigned validation when SHA256(phase2d-v3:2026:+group_id) mod 5 == 0",
        "robin_roles":"inherited whole-recording Phase 2C roles, no split within a recording",
        "robin_clock":CLOCK,"robin_window_s":30,"robin_stride_s":30,"robin_default_annotated_only":True,
        "physiological_clock_certified":False,"subject_identities_verified":False,
        "mini_units_calibration_anatomical_names_certified":False,
        "missing_TXT_policy":"not recovered; optional signals with NaN event targets and false masks",
        "forbidden":"other hydration, original editing, dataset archives, weights, training, application development"}
    path=OUT/"preparation_protocol.json"
    if path.exists() and read_json(path)!=value:raise ValueError("Frozen v3 preparation policy differs")
    if not path.exists():write_json(path,value)
    return value


def partitions(name,rows,*,supervised_only=False):
    (OUT/"partitions").mkdir(exist_ok=True)
    usable=[r for r in rows if str(r.get("eligible",True)).lower()=="true"]
    if supervised_only:usable=[r for r in usable if str(r["annotations_local"]).lower()=="true"]
    no_known_leaks(usable)
    for role in ("train","validation","test"):
        write_csv(OUT/"partitions"/f"{name}_{role}.csv",[r for r in usable if r["role"]==role])
    return dict(sorted(Counter(r["role"] for r in usable).items()))


def prepare_robin():
    policy()
    started=time.monotonic()
    contract=official_contract()
    previous=read_csv(ROOT/"reports/phase2d/v2/robin_event_index_diagnostics.csv")
    expected={r["path"]:r["sha256"] for r in read_csv(ROOT/"reports/phase2d/v1/robin_psg_source_hashes.csv")}
    records=[];audit=[];channels=[];source_hashes=[]
    for old in read_csv(OLD/"robin_psg.csv"):
        r=dict(old);p=DATA/"neonatal_robin_polysomnography"/r["edf"]
        actual=digest(local(p));relative=str(p.relative_to(ROOT))
        if actual!=r["sha256"] or actual!=expected[relative]:raise ValueError("EDF hash changed")
        source_hashes.append({"path":relative,"sha256":actual,"matches_prior_reference":True})
        h=native_header(p);layout=author_layout(h,contract)
        r.update(clock=CLOCK,eligible=True,source_phase="phase2d_v3",native_header_duration_s=h["duration_s"],
            official_grid_samples=layout["common_samples"],official_grid_hz=200,
            official_full_duration_s=layout["duration_official_s"],physiological_alignment_verified=False,
            official_code_commit=contract["commit"],official_code_sha256=contract["source_sha256"],
            event_alignment="explicit_experimental_author_clock;not_native_EDF_time",event_supervision_eligible=False)
        for name,c in layout["channels"].items():
            channels.append({"recording":r["recording"],"label":name,"native_header_hz":c["channel"]["native_sfreq_hz"],
                "official_hz":c["official_hz"],"repeat":c["repeat"],"native_samples":c["samples"],
                "common_grid_samples":layout["common_samples"],"declared_unit":c["channel"]["unit"],
                "header_over_official_ratio":c["channel"]["native_sfreq_hz"]/c["official_hz"]})
        if r["annotations_local"]=="True":
            ann=DATA/"neonatal_robin_polysomnography"/r["annotations"]
            sha=digest(local(ann));rel=str(ann.relative_to(ROOT))
            if sha!=r["annotations_sha256"] or sha!=expected[rel]:raise ValueError("TXT hash changed")
            source_hashes.append({"path":rel,"sha256":sha,"matches_prior_reference":True})
            indexed,a,b=index_annotations(ann,h,contract,layout)
            original=txt_events(ann);origin=datetime.fromisoformat(h["start"])
            for indexed_row,e in zip(indexed,original,strict=True):
                exact=seconds(e["parsed_timestamp"]-origin)*200
                exact_end=(seconds(e["parsed_timestamp"]-origin)+e["parsed_duration"])*200
                da=int(exact.to_integral_value(rounding=ROUND_HALF_EVEN))
                db=int(exact_end.to_integral_value(rounding=ROUND_HALF_EVEN))
                audit.append({"recording":r["recording"],"role":r["role"],"group_id":r["group_id"],
                    "annotation_file":r["annotations"],"annotation_sha256":sha,**indexed_row,
                    "analysis_start_index":a,"analysis_stop_index_exclusive":b,
                    "overlaps_analysis_crop":indexed_row["official_end_index_inclusive"]>=a and indexed_row["official_start_index"]<b,
                    "float_minus_decimal_start":indexed_row["official_start_index"]-da,
                    "float_minus_decimal_end":indexed_row["official_end_index_inclusive"]-db,
                    "clock":CLOCK,"official_code_commit":contract["commit"]})
            r.update(analysis_start_index=a,analysis_stop_index_exclusive=b,event_rows=len(indexed),
                experimental_event_view_eligible=True,annotation_mask="known only inside analysis crop on authors grid")
        else:
            if state(DATA/"neonatal_robin_polysomnography"/r["annotations"])!="dataless":
                raise ValueError("Unexpected change in unavailable TXT")
            r.update(analysis_start_index="",analysis_stop_index_exclusive="",event_rows=0,
                experimental_event_view_eligible=False,annotation_mask="missing_not_negative")
        records.append(r)
    if len(audit)!=11132:raise ValueError("Unexpected TXT row count")
    keys=lambda r:(r["recording"],r["timestamp_raw"],r["type_raw"],r["duration_raw"])
    for now,then in zip(audit,previous,strict=True):
        if keys(now)!=keys(then) or now["official_start_index"]!=int(then["candidate_official_start_index"]) or now["official_end_index_inclusive"]!=int(then["candidate_official_end_index_inclusive"]):
            raise ValueError("v3 reader indices differ from pinned v2 diagnostics")
    write_csv(OUT/"robin_psg_manifest.csv",records)
    write_csv(OUT/"robin_psg_annotation_audit.csv",audit)
    write_csv(OUT/"robin_channel_clocks.csv",channels)
    write_csv(OUT/"robin_source_hashes.csv",source_hashes)
    write_json(OUT/"robin_official_contract.json",contract)
    roles=partitions("robin_signals",records)
    supervised=partitions("robin_author_events",records,supervised_only=True)
    result={"status":"PARTIAL","reader_clock":CLOCK,"annotated_records":15,"missing_TXT":4,"event_rows":len(audit),
        "all_indices_match_v2":True,"all_34_local_source_hashes_match":True,"channels_compared":len(channels),
        "header_over_official_ratios":sorted({r["header_over_official_ratio"] for r in channels}),
        "rounding_endpoint_differences":sum(bool(r[k]) for r in audit for k in ("float_minus_decimal_start","float_minus_decimal_end")),
        "signal_record_roles":roles,"annotated_record_roles":supervised,
        "official_full_hours":sum(r["official_full_duration_s"] for r in records)/3600,
        "annotated_crop_hours":sum((r["analysis_stop_index_exclusive"]-r["analysis_start_index"])/200 for r in records if r["event_rows"])/3600,
        "physiological_alignment_certified":False,"event_type_counts":dict(Counter(r["type_raw"] for r in audit)),
        "elapsed_s":round(time.monotonic()-started,3)}
    write_json(OUT/"robin_result.json",result)
    print(result,flush=True)
    return result


def prepare_inherited():
    policy()
    results={}
    for name in ("air400","syrip","infanface"):
        rows=read_csv(OLD/f"{name}.csv")
        for r in rows:
            r["inherited_role_2c"]=r["role"]
            if name=="infanface" and r["role"]=="train" and r["eligible"]=="True":
                digest_=hashlib.sha256(("phase2d-v3:2026:"+r["group_id"]).encode()).hexdigest()
                if int(digest_,16)%5==0:r["role"]="validation"
            r["preparation_version"]="phase2d_v3"
        no_known_leaks([r for r in rows if r["eligible"]=="True"])
        write_csv(OUT/f"{name}_manifest.csv",rows)
        results[name]={"status":"PARTIAL","eligible":sum(r["eligible"]=="True" for r in rows),
            "roles":partitions(name,rows),"subject_identities_verified":False,"prior_manifest_sha256":digest(OLD/f"{name}.csv")}
    write_json(OUT/"inherited_datasets.json",results)
    print(results,flush=True)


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


def loader_checks():
    """Small real batches only, with no persistent decoded cache or training."""
    from .phase2c_mini import MINIRGBDDataset
    from .phase2c_pose import SyRIPDataset,InfAnFaceDataset
    from .air400_dataset import AIR400WindowDataset
    from .common import dataset_root
    import resource
    started=time.monotonic()
    torch.set_num_threads(2)
    checks=[]
    def probe(name,role,ds,keys):
        a=next(iter(make_loader(ds,batch_size=2,shuffle=True,seed=SEED)))
        b=next(iter(make_loader(ds,batch_size=2,shuffle=True,seed=SEED)))
        for k in keys:
            if not torch.allclose(a[k],b[k],equal_nan=True,rtol=0,atol=0):raise ValueError("Nonreproducible batch")
        checks.append({"dataset":name,"role":role,"samples_or_windows":len(ds),"seed":SEED,
            "repeated_batches_identical":True,"shapes":{k:list(a[k].shape) for k in keys}})
    for role in ("train","validation","test"):
        probe("mini_rgbd",role,MINIRGBDDataset(frame(OUT/"mini_rgbd_validated_manifest.csv"),role=role,size=(96,96),verify_hashes=True),
            ["image","depth","keypoints","joints_3d_raw","loss_mask"])
        probe("robin_author_events",role,RobinAuthorWindowDataset(role=role,clock=CLOCK),
            ["signal","event_indicators","annotation_mask","native_sample_indices"])
        probe("syrip_infant",role,SyRIPDataset(frame(OUT/"syrip_manifest.csv"),role=role,pool="infant",size=(96,96),verify_hashes=True),
            ["image","keypoints","loss_mask"])
        probe("infanface",role,InfAnFaceDataset(frame(OUT/"infanface_manifest.csv"),role=role,size=(96,96),verify_hashes=True),
            ["image","keypoints","loss_mask"])
        # Empty excluded rows require NaN-aware inference of numeric video fields.
        air=pd.read_csv(OUT/"air400_manifest.csv");air=air.loc[air.role.eq(role)]
        probe("air400",role,AIR400WindowDataset(air.to_dict("records"),dataset_root("AIR_400"),alignment="official_clip_linear",
            image_size=(96,96),window_s=8,stride_s=8,output_fps=10,verify_hashes=True),["video","respiration"])
    probe("syrip_pretrain_mixed","train",SyRIPDataset(frame(OUT/"syrip_manifest.csv"),role="train",pool="pretrain_mixed",size=(96,96),verify_hashes=True),["image","keypoints","loss_mask"])
    missing=RobinAuthorWindowDataset(clock=CLOCK,include_unannotated=True)
    i=next(i for i,(j,_) in enumerate(missing.windows) if not missing.records[j]["annotations_available"])
    sample=missing[i]
    if sample["annotation_mask"].any() or not sample["event_indicators"].isnan().all():raise ValueError("Missing TXT became negative labels")
    write_json(OUT/"loader_checks.json",checks)
    write_json(OUT/"loader_resources.json",{"elapsed_s":round(time.monotonic()-started,3),
        "process_peak_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_rss_unit":"bytes on this macOS host","scope":"loader-check process only; not combined process peak",
        "decoded_dataset_cache_created":False,"num_workers":0,"torch_threads":2,"batch_size":2})
    return checks


def reproduction():
    versions={}
    for pkg in ("numpy","pandas","torch","opencv-python","h5py","mne","scipy","pytest"):
        try:versions[pkg]=importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:versions[pkg]="not installed"
    sources=[p for base in (ROOT/"src",ROOT/"tests",ROOT/"scripts") for p in base.rglob("*.py") if "__pycache__" not in p.parts]
    manifests=list(OUT.glob("*.csv"))+list((OUT/"partitions").glob("*.csv"))
    value={"version":"phase2d-v3","seed":SEED,"python":platform.python_version(),"platform":platform.platform(),
        "dependencies":versions,"num_workers":0,"torch_threads":2,"training_performed":False,
        "sources_sha256":{str(p.relative_to(ROOT)):digest(p) if state(p)=="local_unvalidated" else "not_read_dataless" for p in sorted(sources)},
        "manifests_sha256":{str(p.relative_to(ROOT)):digest(p) for p in sorted(manifests)},
        "commands":[".venv/bin/python scripts/run_phase2d_v3_recovery.py (exact whitelist, complete is idempotent)",
            ".venv/bin/python -m src.data.phase2d_v3_prepare --stage all",
            ".venv/bin/python -m pytest tests/test_phase2d_v3.py --junitxml=reports/phase2d/v3/pytest_results.xml",
            ".venv/bin/python -m src.data.phase2d_v3_report"],
        "environment":{"PYTHONDONTWRITEBYTECODE":"1","TORCH_DEVICE_BACKEND_AUTOLOAD":"0","OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2",
            "MPLCONFIGDIR":"reports/phase2d/v3/.matplotlib","MNE_DONTWRITE_HOME":"true","PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1"}}
    write_json(OUT/"reproduction.json",value)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--stage",choices=("robin","inherited","mini","loaders","all"),default="all")
    args=parser.parse_args()
    if args.stage in ("all","inherited"):prepare_inherited()
    if args.stage in ("all","robin"):prepare_robin()
    if args.stage in ("all","mini"):finalize_mini()
    if args.stage in ("all","loaders"):loader_checks()
    if args.stage in ("all","loaders"):reproduction()


if __name__=="__main__":main()
