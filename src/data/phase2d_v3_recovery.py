"""Bounded, checked hydration of the 15,008 annotations expressly authorized in v3."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np

from .phase2d_blockers import ROOT, DATA, local, state, read_json, read_csv, write_json, digest, matching_frame_paths

OUT=ROOT/"reports/phase2d/v3"


def authorized_plan():
    policy=read_json(OUT/"recovery_policy.json")
    planfile=ROOT/"reports/phase2d/v1/mini_rgbd_recovery_plan.csv"
    pilotfile=ROOT/"reports/phase2d/v1/mini_rgbd_recovery_pilot.csv"
    if digest(planfile)!=policy["plan_sha256"] or digest(pilotfile)!=policy["pilot_sha256"]:
        raise ValueError("Authorized recovery sources changed")
    pilot={r["relative_path"] for r in read_csv(pilotfile)}
    core=[r for r in read_csv(planfile) if r["needed_for_complete_rgbd_pose"]=="True"]
    remaining=[r for r in core if r["relative_path"] not in pilot]
    paths=sorted(r["relative_path"] for r in remaining)
    if len(paths)!=15008 or len(set(paths))!=15008 or hashlib.sha256("\n".join(paths).encode()).hexdigest()!=policy["authorized_sorted_paths_sha256"]:
        raise ValueError("Refused recovery beyond the exact 15,008 approved paths")
    for r in remaining:
        p=(ROOT/r["relative_path"]).resolve()
        if str(p)!=r["absolute_path"] or not p.is_relative_to(DATA/"MINI-RGBD_web") or p.suffix!=".txt" or not p.is_file():
            raise ValueError("Unsafe or missing approved annotation")
    return policy,core,remaining


def guard_disk(policy,before,completed_paths):
    u=shutil.disk_usage(ROOT)
    if u.free<policy["min_free_bytes"]:
        raise OSError("STOP: free space below the 2 GiB margin")
    if before["disk_before"]["free"]-u.free>policy["max_global_free_drop_bytes"]:
        raise OSError("STOP: unexpected global disk consumption exceeds 512 MiB")
    allocation=sum((ROOT/r).stat().st_blocks*512-before["data"][r]["allocated_bytes"] for r in completed_paths)
    if allocation>math.ceil(policy["expected_allocation_bytes"]*policy["allocation_limit_multiplier"]):
        raise OSError("STOP: recovered file allocation exceeds the authorised estimate and margin")
    return u.free,allocation


def request_file(row,policy):
    if shutil.disk_usage(ROOT).free<policy["min_free_bytes"]:
        raise OSError("STOP: insufficient disk before request")
    p=ROOT/row["relative_path"]
    if state(p)=="local_unvalidated":return {"path":row["relative_path"],"requested":False}
    if state(p)!="dataless":raise OSError("STOP: approved source missing or empty")
    result=subprocess.run(["/usr/bin/brctl","download",str(p)],capture_output=True,text=True,timeout=15)
    if result.returncode:
        raise OSError(f"STOP: brctl failed for {row['relative_path']}: {result.stderr[:500]}")
    return {"path":row["relative_path"],"requested":True}


def request_batch(rows,policy):
    """At most four in-flight requests; stop submitting immediately on failure."""
    results=[]
    iterator=iter(rows)
    with ThreadPoolExecutor(max_workers=policy["request_concurrency"]) as pool:
        pending={}
        def add():
            row=next(iterator,None)
            if row is not None:pending[pool.submit(request_file,row,policy)]=row
        for _ in range(policy["request_concurrency"]):add()
        try:
            while pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    pending.pop(future)
                    results.append(future.result())
                for _ in done:add()
        except BaseException:
            for future in pending:future.cancel()
            raise
    return results


def read_joints_bytes(path):
    raw=local(path).read_bytes()
    values=np.asarray([[float(v) for v in line.split()] for line in raw.decode().splitlines() if line.strip()],dtype=float)
    if values.shape!=(25,4) or not np.isfinite(values).all() or not np.array_equal(values[:,3],np.arange(25)):
        raise ValueError(f"STOP: invalid original 25-point annotation {path}")
    return values,hashlib.sha256(raw).hexdigest()


def validate_pair(frame,plan_lookup):
    matching_frame_paths(frame)
    root=DATA/"MINI-RGBD_web"
    row=dict(frame)
    points={};files=[]
    for key in ("joints_2Ddep","joints_3D"):
        p=root/row[key];source=plan_lookup[str(p.relative_to(ROOT))]
        if p.stat().st_size!=int(source["logical_bytes"]):raise ValueError("STOP: recovered annotation size differs")
        values,sha=read_joints_bytes(p)
        if source["phase1_sha256"] and sha!=source["phase1_sha256"]:
            raise ValueError(f"STOP: source hash differs from reference: {p}")
        points[key]=values;row[key+"_sha256"]=sha
        files.append({"path":str(p.relative_to(ROOT)),"sha256":sha,"phase1_reference_available":bool(source["phase1_sha256"]),
                      "phase1_reference_match":bool(source["phase1_sha256"]),"logical_bytes":p.stat().st_size,
                      "allocated_bytes":p.stat().st_blocks*512,"schema":"sequence_25","validation":"ok"})
    images={}
    for key in ("rgb","depth"):
        raw=local(root/row[key]).read_bytes()
        sha=hashlib.sha256(raw).hexdigest()
        if sha!=row[key+"_sha256"]:raise ValueError(f"STOP: {key} hash differs from validated 2C source")
        mode=cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION if key=="rgb" else cv2.IMREAD_UNCHANGED
        images[key]=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),mode)
    im,dep=images["rgb"],images["depth"]
    if im is None or dep is None or im.dtype!=np.uint8 or im.shape!=(480,640,3) or dep.shape!=(480,640) or dep.dtype!=np.uint16:
        raise ValueError("STOP: RGB/depth synchronization, dimensions or dtype invalid")
    p=points["joints_2Ddep"]
    valid=(p[:,0]>=0)&(p[:,0]<640)&(p[:,1]>=0)&(p[:,1]<480)
    if not valid.all():raise ValueError("STOP: pose coordinates outside reference image; review required")
    row.update(eligible=True,eligible_rgb_depth=True,exclusion_reason="",phase2d_v3_validated=True,
               annotation_reference_hashes_available=sum(bool(plan_lookup["Data/MINI-RGBD_web/"+row[k]]["phase1_sha256"]) for k in ("joints_2Ddep","joints_3D")),
               joint_count=25,joints_in_bounds=25,depth_units_verified=False,
               subject_identity_verified=False,validation_scope="original_labels_2d_pixel_coordinates;3d_raw_units_unverified")
    return row,files


def append_csv(path,rows):
    if not rows:return
    exists=path.exists()
    fields=list(rows[0])
    if exists:
        with path.open(newline="") as stream:
            if next(csv.reader(stream))!=fields:raise ValueError("Checkpoint CSV schema changed")
    with path.open("a",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        if not exists:writer.writeheader()
        writer.writerows(rows)


def run():
    policy,core,remaining=authorized_plan()
    before=read_json(OUT/"integrity_before.json")
    checkpoint=OUT/"recovery_checkpoint.json"
    if checkpoint.exists() and read_json(checkpoint).get("status")=="stopped":
        raise ValueError("Recovery previously stopped; investigation and an explicit resume decision required")
    if checkpoint.exists() and read_json(checkpoint).get("status")=="complete":
        files=read_csv(OUT/"mini_annotation_integrity.csv")
        if len(files)!=15014 or {r["path"] for r in files}!={r["relative_path"] for r in core}:
            raise ValueError("Completed validation no longer matches the exact authorized scope")
        for row in files:
            if state(ROOT/row["path"])!="local_unvalidated" or digest(ROOT/row["path"])!=row["sha256"]:
                raise ValueError("Completed source changed or became unavailable; no automatic recovery")
        print("RECOVERY ALREADY COMPLETE: hashes verified, no requests, original execution log retained",flush=True)
        return
    lookup={r["relative_path"]:r for r in core}
    source=read_csv(ROOT/"reports/phase2c/v1/manifests/mini_rgbd.csv")
    coreframes=[r for r in source if r["eligible_rgb_depth"]=="True"]
    target={r["sample_id"] for r in remaining}
    donepath=OUT/"mini_rgbd_validated_manifest.csv"
    completed=read_csv(donepath) if donepath.exists() else []
    completed_ids={r["sample_id"] for r in completed}
    todo=[r for r in coreframes if r["sample_id"] in target and r["sample_id"] not in completed_ids]
    started=time.monotonic()
    requested_total=read_json(checkpoint).get("requested_files",0) if checkpoint.exists() else 0
    completed_paths={r["relative_path"] for r in remaining if r["sample_id"] in completed_ids}
    try:
        for start in range(0,len(todo),policy["batch_frames"]):
            frames=todo[start:start+policy["batch_frames"]]
            batch=[lookup["Data/MINI-RGBD_web/"+r[key]] for r in frames for key in ("joints_2Ddep","joints_3D")]
            guard_disk(policy,before,completed_paths)
            results=request_batch(batch,policy)
            requested_total+=sum(r["requested"] for r in results)
            deadline=time.monotonic()+policy["hydration_timeout_s"]
            while not all(state(ROOT/r["relative_path"])=="local_unvalidated" for r in batch):
                guard_disk(policy,before,completed_paths)
                if time.monotonic()>deadline:raise TimeoutError("STOP: batch hydration deadline exceeded")
                time.sleep(.5)
            manifest_rows=[];file_rows=[]
            for frame in frames:
                row,files=validate_pair(frame,lookup)
                manifest_rows.append(row);file_rows.extend(files)
            # The whole batch passed before it becomes part of the validated view.
            completed_paths.update(r["relative_path"] for r in batch)
            free,allocation=guard_disk(policy,before,completed_paths)
            append_csv(donepath,manifest_rows)
            append_csv(OUT/"mini_annotation_integrity.csv",file_rows)
            completed_ids.update(r["sample_id"] for r in frames)
            record={"status":"running","completed_frames":len(completed_ids),"completed_remaining_files":len(completed_paths),
                    "requested_files":requested_total,"last_batch_frames":len(frames),"free_bytes":free,
                    "allocation_increase_bytes":allocation,"elapsed_s":round(time.monotonic()-started,3)}
            write_json(checkpoint,record)
            with (OUT/"recovery_batches.jsonl").open("a") as f:f.write(json.dumps(record)+"\n")
            print(json.dumps(record),flush=True)
        # Already-local pilot frames are checked, never requested again.
        pilots=[r for r in coreframes if r["sample_id"] not in target and r["sample_id"] not in completed_ids]
        for frame in pilots:
            row,files=validate_pair(frame,lookup)
            append_csv(donepath,[row]);append_csv(OUT/"mini_annotation_integrity.csv",files)
            completed_ids.add(row["sample_id"])
        if len(completed_ids)!=7507:raise ValueError("STOP: validated frame count differs from authorised scope")
        free,allocation=guard_disk(policy,before,completed_paths)
        write_json(checkpoint,{"status":"complete","validated_frames":7507,"validated_annotation_files":15014,
            "requested_files":requested_total,"authorized_remaining_files":15008,"allocation_increase_bytes":allocation,
            "free_bytes":free,"elapsed_s":round(time.monotonic()-started,3)})
        print("RECOVERY COMPLETE",flush=True)
    except BaseException as error:
        write_json(checkpoint,{"status":"stopped","error_type":type(error).__name__,"error":str(error),
            "completed_frames":len(completed_ids),"requested_files":requested_total,"no_further_requests":True})
        print("RECOVERY STOPPED: "+str(error),flush=True)
        raise


if __name__=="__main__":run()
