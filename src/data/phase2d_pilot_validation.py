"""Validate the approved MINI pilot and compare Robin with pinned official code.

Never downloads, trains, rewrites originals, or activates a new PSG timebase.
Official event indices below are diagnostic outputs, not supervised targets.
"""
from __future__ import annotations

import ast
from collections import Counter
from decimal import Decimal, ROUND_HALF_EVEN
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from .phase2d_blockers import ROOT, DATA, state, local, read_csv, read_json, write_csv, write_json, digest, validate_joints, matching_frame_paths, no_known_leaks, edf_header, txt_events, seconds

OUT=ROOT/"reports/phase2d/v2"
V1=ROOT/"reports/phase2d/v1"


def check_disk():
    usage=shutil.disk_usage(ROOT)
    if usage.free<2*2**30:raise OSError("Insufficient disk; no cleanup")
    return usage._asdict()


def approved_files():
    snapshot=read_json(OUT/"integrity_before.json")
    manifest=V1/"mini_rgbd_recovery_pilot.csv"
    if digest(manifest)!=snapshot["pilot_manifest_sha256"]:
        raise ValueError("Approved pilot manifest changed")
    rows=read_csv(manifest)
    if len(rows)!=6 or [r["relative_path"] for r in rows]!=snapshot["authorized_pilot"]:
        raise ValueError("Pilot scope differs from the six authorized files")
    return rows


def mini_validation():
    check_disk()
    snapshot=read_json(OUT/"integrity_before.json")
    files=[]
    points={}
    for r in approved_files():
        p=ROOT/r["relative_path"]
        values=np.asarray(validate_joints(p,25))
        sha=digest(p)
        if sha!=r["phase1_sha256"]:raise ValueError("Recovered annotation hash differs from Phase 1")
        s=p.stat()
        files.append({"path":r["relative_path"],"sequence":r["sequence"],"frame_id":r["frame_id"],
                      "modality":r["modality"],"local":True,"shape":"25x4","finite":True,"ids_0_24":True,
                      "sha256":sha,"phase1_sha256_matches":True,"logical_bytes":s.st_size,
                      "allocated_bytes":s.st_blocks*512,
                      "allocated_delta_bytes":s.st_blocks*512-snapshot["data"][r["relative_path"]]["allocated_bytes"]})
        points[(r["sequence"],r["frame_id"],r["modality"])]=values
    base={(r["sequence"],r["frame_id"]):r for r in read_csv(ROOT/"reports/phase2c/v1/manifests/mini_rgbd.csv")}
    manifest=[];pairs=[]
    for seq,fid in sorted({(r["sequence"],r["frame_id"]) for r in approved_files()}):
        r=dict(base[(seq,fid)])
        matching_frame_paths(r)
        root=DATA/"MINI-RGBD_web"
        im=cv2.imread(str(local(root/r["rgb"])),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        dep=cv2.imread(str(local(root/r["depth"])),cv2.IMREAD_UNCHANGED)
        if im is None or dep is None or im.shape[:2]!=dep.shape or dep.dtype!=np.uint16:
            raise ValueError("Pilot RGB/depth geometry or dtype invalid")
        for key in ["rgb","depth","joints_2Ddep","joints_3D"]:
            actual=digest(root/r[key])
            if r.get(key+"_sha256") and actual!=r[key+"_sha256"]:
                raise ValueError("Pilot modality differs from prior audit")
            r[key+"_sha256"]=actual
        p2,p3=points[(seq,fid,"joints_2Ddep")],points[(seq,fid,"joints_3D")]
        good=(p2[:,0]>=0)&(p2[:,0]<im.shape[1])&(p2[:,1]>=0)&(p2[:,1]<im.shape[0])
        if not good.all():raise ValueError("Pilot labeled points outside original RGB raster")
        ratios=p2[:,2]/p3[:,2]
        pairs.append({"sequence":seq,"frame_id":fid,"role":r["role"],"width":im.shape[1],"height":im.shape[0],
                      "rgb_dtype":str(im.dtype),"depth_dtype":str(dep.dtype),"joints_2d_shape":"25x4",
                      "joints_3d_shape":"25x4","joints_in_bounds":int(good.sum()),
                      "median_z2d_over_z3d":float(np.median(ratios)),
                      "max_abs_z2d_minus_1000_z3d":float(np.max(np.abs(p2[:,2]-1000*p3[:,2]))),
                      "metric_units_verified":False,"coordinate_targets_modified":False})
        r.update(eligible=True,eligible_rgb_depth=True,exclusion_reason="",phase2d_scope="authorized_pilot_3_frames_only",
                 source_phase="phase2d_v2",joint_count=25,joints_in_bounds=25)
        manifest.append(r)
    sy=[r for r in read_csv(ROOT/"reports/phase2c/v1/manifests/syrip.csv") if r["eligible"]=="True"]
    no_known_leaks(manifest+sy)
    write_csv(OUT/"mini_pilot_file_validation.csv",files)
    write_csv(OUT/"mini_pilot_pair_validation.csv",pairs)
    write_csv(OUT/"mini_rgbd_pilot_manifest.csv",manifest)
    # Exercise the existing strict multimodal reader on the new, three-row view.
    import pandas as pd
    import torch
    from .phase2c_mini import MINIRGBDDataset
    from .phase2c_common import make_loader
    torch.set_num_threads(2)
    ds=MINIRGBDDataset(frame=pd.DataFrame(manifest),root=DATA/"MINI-RGBD_web",size=(96,96),verify_hashes=True)
    batch=next(iter(make_loader(ds,batch_size=3,seed=2026)))
    if not batch["loss_mask"].all() or not batch["joints_3d_mask"].all():raise ValueError("Unexpected missing pilot labels")
    result={"status":"PARTIAL","pilot_validated":True,"local_files":len(files),"complete_frames":len(manifest),
            "all_phase1_hashes_match":True,"logical_bytes":sum(r["logical_bytes"] for r in files),
            "allocated_bytes":sum(r["allocated_bytes"] for r in files),
            "allocated_increase_bytes":sum(r["allocated_delta_bytes"] for r in files),
            "batch_shapes":{k:list(batch[k].shape) for k in ["image","depth","keypoints","joints_3d_raw","loss_mask"]},
            "depth_units_verified":False,"anatomical_mapping_fully_verified":False,
            "tpose24_recovered":False,"additional_recovery_authorized":False,
            "remaining_required_files":15014-len(files),"remaining_required_logical_bytes":9097794-sum(r["logical_bytes"] for r in files)}
    write_json(OUT/"mini_pilot_result.json",result)
    return result


def official_contract():
    source=read_json(OUT/"official_code_sources.json")
    code_row=next(r for r in source["retrieved_files"] if r["repository_path"]=="src/neonatal_utils.py")
    path=ROOT/code_row["local_path"]
    if digest(path)!=code_row["sha256"]:raise ValueError("Pinned official source hash changed")
    code=local(path).read_text()
    tree=ast.parse(code)
    definition=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="SIGNAL_TYPE" for t in n.targets))
    rates=ast.literal_eval(definition.value)
    reader=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="read_data")
    assignments={t.id:n.value for n in ast.walk(reader) if isinstance(n,ast.Assign) for t in n.targets if isinstance(t,ast.Name)}
    types=ast.literal_eval(assignments["annotation_types"])
    expressions={name:ast.unparse(assignments[name]) for name in ["ind_start","ind_end","SIGNAL_START"]}
    if any(int(v[1])<=0 or 200%int(v[1]) for v in rates.values()):raise ValueError("Unsupported official frequency dictionary")
    if "/ 0.005" not in expressions["ind_start"] or "/ 0.005" not in expressions["ind_end"]:
        raise ValueError("Official indexing convention changed")
    return {"commit":source["commit"],"source_sha256":code_row["sha256"],"source_url":code_row["url"],
            "signal_type":rates,"event_types":types,"expressions":expressions,"grid_hz":200,
            "signal_dictionary_lines":[definition.lineno,definition.end_lineno],
            "reader_lines":[reader.lineno,reader.end_lineno],"external_code_executed":False}


def official_indices(event,origin):
    """Replicate official float/rint index arithmetic, with no TXT time scaling."""
    timestamp=event["parsed_timestamp"]
    if timestamp.tzinfo is not None or origin.tzinfo is not None:
        raise ValueError("Official code uses naive timestamps; timezone must be resolved explicitly")
    raw_start=timestamp.timestamp();raw_origin=origin.timestamp()
    start=int(np.round((raw_start-raw_origin)/.005))
    end=int(np.round((raw_start+float(event["parsed_duration"])-raw_origin)/.005))
    return start,end


def robin_comparison():
    check_disk()
    from datetime import datetime
    contract=official_contract()
    rates=contract["signal_type"]
    records=[];channels=[];indices=[]
    for r in read_csv(V1/"robin_psg_alignment_evidence.csv"):
        root=DATA/"neonatal_robin_polysomnography"
        h=edf_header(root/r["edf"])
        sizes=[]
        for c in h["channels"]:
            if c["label"] not in rates:continue
            key,rate=rates[c["label"]]
            count=h["n_records"]*c["samples_per_record"]
            common=count*(200//rate)
            sizes.append(common)
            channels.append({"recording":r["recording"],"label":c["label"],"code_signal_key":key,
                             "native_header_hz":c["native_sfreq_hz"],"official_code_hz":rate,
                             "native_samples":count,"implied_duration_official_s":count/rate,
                             "header_over_code_ratio":c["native_sfreq_hz"]/rate,
                             "common_grid_samples":common,"timebase_applied_to_original":False})
        if not sizes or len(set(sizes))!=1:raise ValueError("Official channel lengths do not share one grid")
        n=sizes[0];total_s=n/200
        row={"recording":r["recording"],"edf":r["edf"],"txt_state":r["txt_state"],
             "header_duration_s":h["duration_s"],"duration_from_sample_counts_and_official_rates_s":total_s,
             "supported_channels":len(sizes),"all_channel_lengths_match":True,"common_grid_samples":n,
             "official_code_commit":contract["commit"],"original_annotations_modified":False,
             "event_targets_materialized":False,"physiological_alignment_certified":False}
        if r["txt_state"]=="local_unvalidated":
            events=txt_events(root/r["annotations"])
            origin=datetime.fromisoformat(h["start"])
            astart=[];astop=[];bad=0;rounding=0
            for e in events:
                a,b=official_indices(e,origin)
                marker=e["type"] in {"ANALYSIS-START","ANALYSIS-STOP"}
                valid=0<=a<=b<=n if marker else 0<=a<=b<n
                bad+=not valid
                exact=seconds(e["parsed_timestamp"]-origin)*200
                exact_end=(seconds(e["parsed_timestamp"]-origin)+e["parsed_duration"])*200
                exact_a=int(exact.to_integral_value(rounding=ROUND_HALF_EVEN))
                exact_b=int(exact_end.to_integral_value(rounding=ROUND_HALF_EVEN))
                rounding+=int(a!=exact_a)+int(b!=exact_b)
                if e["type"]=="ANALYSIS-START":astart.append(a)
                elif e["type"]=="ANALYSIS-STOP":astop.append(a)
                elif e["type"] not in contract["event_types"]:raise ValueError("Unknown event in official reader")
                indices.append({"recording":r["recording"],"timestamp_raw":e["timestamp"],"type_raw":e["type"],
                                "duration_raw":e["duration"],"candidate_official_start_index":a,
                                "candidate_official_end_index_inclusive":b,"within_official_grid":valid,
                                "decimal_start_index_diagnostic":exact_a,"decimal_end_index_diagnostic":exact_b,
                                "official_float_minus_decimal_start":a-exact_a,"official_float_minus_decimal_end":b-exact_b,
                                "timestamp_divisor_applied":1,"offset_applied_s":0,"used_as_supervised_target":False})
            if len(astart)!=1 or len(astop)!=1:raise ValueError("Ambiguous analysis markers")
            row.update(event_rows=len(events),outside_official_grid=bad,
                       analysis_start_index=astart[0],analysis_stop_index_exclusive=astop[0],
                       analysis_markers_valid=0<=astart[0]<astop[0]<=n,
                       float_vs_exact_rounding_endpoint_differences=rounding,
                       all_event_types_supported=True)
        else:
            row.update(event_rows="",outside_official_grid="",analysis_markers_valid=False,annotation_mask="missing_not_negative")
        records.append(row)
    write_json(OUT/"robin_official_contract.json",contract)
    write_csv(OUT/"robin_official_channel_comparison.csv",channels)
    write_csv(OUT/"robin_official_clock_comparison.csv",records)
    write_csv(OUT/"robin_event_index_diagnostics.csv",indices)
    local_records=[r for r in records if isinstance(r["event_rows"],int)]
    result={"status":"PARTIAL","official_convention_identified":True,"native_header_alignment_still_blocked":True,
            "records_compared":len(records),"channels_compared":len(channels),"annotated_records":len(local_records),
            "event_rows_preserved":len(indices),"outside_official_grid":sum(r["outside_official_grid"] for r in local_records),
            "valid_analysis_marker_pairs":sum(r["analysis_markers_valid"] for r in local_records),
            "float_vs_exact_rounding_endpoint_differences":sum(r["float_vs_exact_rounding_endpoint_differences"] for r in local_records),
            "all_native_over_official_ratios":sorted({c["header_over_code_ratio"] for c in channels}),
            "official_duration_s_range":[min(r["duration_from_sample_counts_and_official_rates_s"] for r in records),max(r["duration_from_sample_counts_and_official_rates_s"] for r in records)],
            "official_total_full_record_hours":sum(r["duration_from_sample_counts_and_official_rates_s"] for r in records)/3600,
            "pinned_commit":contract["commit"],"txt_duration_unit_in_official_code":"seconds",
            "TXT_time_division_applied":False,"originals_changed":False,"event_targets_created":False,
            "physiological_alignment_certified":False,"missing_annotation_files_recovered":0}
    write_json(OUT/"robin_official_comparison_result.json",result)
    return result


def plot_pilot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .mini_rgbd_loader import SKELETON
    frames=read_csv(OUT/"mini_rgbd_pilot_manifest.csv")
    fig,axes=plt.subplots(3,2,figsize=(9,10))
    root=DATA/"MINI-RGBD_web"
    for i,r in enumerate(frames):
        im=cv2.imread(str(local(root/r["rgb"])),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        dep=cv2.imread(str(local(root/r["depth"])),cv2.IMREAD_UNCHANGED)
        p=np.asarray(validate_joints(root/r["joints_2Ddep"],25))
        axes[i,0].imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
        axes[i,1].imshow(dep,cmap="viridis")
        for ax in axes[i]:
            ax.scatter(p[:,0],p[:,1],s=8,color="yellow")
            for a,b in SKELETON:ax.plot(p[[a,b],0],p[[a,b],1],c="lime",lw=.6)
            ax.axis("off")
        axes[i,0].set_title(f"{r['sequence']}/{r['frame_id']} — {r['role']}, 25 points originaux")
        axes[i,1].set_title("Profondeur brute et coordonnées 2D originales")
    fig.tight_layout()
    fig.savefig(OUT/"mini_pilot_rgb_depth_pose.png",dpi=140,bbox_inches="tight")
    plt.close(fig)


def integrity():
    before=read_json(OUT/"integrity_before.json")
    allowed=set(before["authorized_pilot"])
    bad=[];permitted=[]
    for rel,old in before["data"].items():
        p=ROOT/rel
        if not p.is_file():bad.append({"path":rel,"reason":"missing"});continue
        s=p.stat();now={"bytes":s.st_size,"mtime_ns":s.st_mtime_ns,"dataless":bool(s.st_flags&0x40000000),"allocated_bytes":s.st_blocks*512}
        if now!=old:
            if rel in allowed and old["dataless"] and not now["dataless"] and old["bytes"]==now["bytes"] and old["mtime_ns"]==now["mtime_ns"]:
                permitted.append(rel)
            else:bad.append({"path":rel,"reason":"outside_approved_hydration_or_content_metadata_changed"})
    current={str(p.relative_to(ROOT)) for p in DATA.rglob("*") if p.is_file()}
    bad.extend({"path":p,"reason":"new_data_file"} for p in current-set(before["data"]))
    for rel,old in before["previous"].items():
        p=ROOT/rel
        if not p.is_file() or p.stat().st_size!=old["bytes"] or p.stat().st_mtime_ns!=old["mtime_ns"]:
            bad.append({"path":rel,"reason":"previous_artifact_changed"});continue
        if old.get("sha256") and state(p)!="dataless" and digest(p)!=old["sha256"]:
            bad.append({"path":rel,"reason":"previous_artifact_hash_changed"})
    result={"data_metadata_records_checked":len(before["data"]),"previous_artifacts_checked":len(before["previous"]),
            "authorized_hydrations":permitted,"unexpected_changes":bad,"preserved_except_authorized_residency":not bad,
            "disk_before":before["disk_before"],"disk_after":check_disk(),
            "new_report_directory_bytes":sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())}
    write_json(OUT/"integrity_after.json",result)
    if bad:raise ValueError("Unexpected changes: "+str(bad[:4]))
    return result


if __name__=="__main__":
    mini=mini_validation()
    print("MINI",json.dumps(mini),flush=True)
    robin=robin_comparison()
    print("ROBIN",json.dumps(robin),flush=True)
    plot_pilot()
    print("INTEGRITY",json.dumps(integrity()),flush=True)
