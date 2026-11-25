"""Historical MINI-RGBD pilot annotation and geometry validation."""
from __future__ import annotations

import shutil

import cv2
import numpy as np

from .phase2d_blockers import ROOT, DATA, local, read_csv, read_json, write_csv, write_json, digest, validate_joints, matching_frame_paths, no_known_leaks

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
