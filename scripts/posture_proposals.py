"""Generate review-only SyRIP MLP and MINI-RGBD 3D posture proposals."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.mini_posture_geometry import rows, smil_parameters, support_plane
from scripts.syrip_posture import PRIVATE
from src.data.mini_pose import SOURCE as MINI_SOURCE
from src.data.syrip_release import read_rgb, released_rows, verified_bytes
from src.models.external_posture import ExternalProbe, ORIGINAL_CLASSES, encode
from src.models.operational_pose import CONFIG, OperationalPose

SYRIP_OUTPUT = PRIVATE/"syrip-posture-proposals-v1.csv"
MINI_OUTPUT = PRIVATE/"mini-posture-proposals-v1.csv"


def write_rows(path, records):
    with path.open("x", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def syrip():
    pose = OperationalPose(json.loads(CONFIG.read_text()))
    probe = ExternalProbe()
    records = []
    for role in ("train", "validation"):
        for row in released_rows(role):
            frame = read_rgb(row)
            pose.interrupt()
            packet = pose.process_rgb(frame,0.)
            xy = np.array([j["raw_xy"] or [0.,0.] for j in packet["joints"]])
            seen = np.array([j["state"]=="observed" for j in packet["joints"]])
            candidate = ""
            status = "insufficient_pose"
            score = ""
            vector = encode(xy,seen,guard=True)
            if vector is not None:
                nominal = probe.probabilities(vector)[0]
                selected = int(nominal.argmax())
                score = float(nominal[selected])
                width = float(np.ptp(xy[seen,0]))
                height = float(np.ptp(xy[seen,1]))
                shifted = [encode(xy+[dx*width,dy*height],seen,guard=True) for dx,dy in ((.075,.075),(-.075,-.075))]
                consistent = all(selected==int(probe.probabilities(v)[0].argmax()) for v in shifted)
                if selected<2 and score>=.85 and score-np.sort(nominal)[-2]>=.25 and consistent:
                    candidate, status = ORIGINAL_CLASSES[selected], "review_only"
                else:
                    status = "uncertain_or_outside_target"
            records.append({"sample_id":row["sample_id"],"role":role,"source_rel":"Data/syrip/"+row["image"],
                            "source_sha256":row["sha256"],"proposal":candidate,"model_score":score,
                            "status":status})
    write_rows(SYRIP_OUTPUT,records)
    print(json.dumps({"output":str(SYRIP_OUTPUT),"rows":len(records),
                      "proposals":dict(Counter(r["proposal"] or "none" for r in records))}))


def unit(v):
    norm = np.linalg.norm(v)
    return v/norm if norm>1e-9 else np.zeros_like(v)


def mini_geometry(points, plane):
    shoulders, hips = points[16:18],points[1:3]
    shoulder_axis, hip_axis = shoulders[0]-shoulders[1],hips[0]-hips[1]
    chest = unit(np.cross((shoulder_axis+hip_axis)/2,shoulders.mean(0)-hips.mean(0)))
    roll = np.degrees(np.arccos(np.clip(abs(chest@plane),0,1)))
    head = unit(points[24]-points[15])
    return chest, float(roll), np.array([unit(shoulder_axis)@plane,unit(hip_axis)@plane]), head


def mini():
    planes = {s:support_plane(s) for s in ("01","02","04","05","06","07","08")}
    samples = []
    for root,row,path in rows():
        seq = row["sequence"]
        if seq not in planes or planes[seq] is None or row["role"] not in ("train","validation"):
            continue
        blob = verified_bytes(root,path.relative_to(root),row["joints_3D_sha256"])
        pts = np.loadtxt(blob.decode().splitlines())[:,:3]
        if pts.shape!=(25,3) or not np.isfinite(pts).all():
            raise ValueError("Invalid authorized geometry")
        chest,angle,sides,head = mini_geometry(pts,planes[seq])
        smil = smil_parameters(row) if root==MINI_SOURCE else None
        rotation = cv2.Rodrigues(smil[0][:3])[0] if smil is not None else None
        samples.append((root,row,chest,angle,sides,head,rotation))

    # Fit only on training geometry. The head cue orients the convention statistically.
    # This is a review heuristic and cannot establish where the trunk contacts the surface.
    head_alignment = [chest@head for _,r,chest,a,_,head,_ in samples
                      if r["role"]=="train" and a<=25 and abs(head@planes[r["sequence"]])>=.5]
    orientation = np.sign(np.median(head_alignment))
    if orientation==0:
        raise ValueError("No usable orientation anchor")
    root_axis = unit(np.median([rotation.T@(orientation*chest)
                                for _,r,chest,a,_,_,rotation in samples
                                if r["role"]=="train" and a<=25 and rotation is not None],axis=0))
    output, lateral = [], defaultdict(list)
    for root,row,chest,angle,sides,head,rotation in samples:
        seq = row["sequence"]
        plane = planes[seq]
        smil_agreement = float((rotation@root_axis)@(orientation*chest)) if rotation is not None else None
        side_strength = float(np.min(np.abs(sides))) if np.sign(sides[0])==np.sign(sides[1]) else 0.
        towards = float((orientation*chest)@plane)
        head_towards = float(head@plane)
        suggestion = ""
        if angle>=55 and side_strength>=.55:
            suggestion = "lateral"
            lateral[seq].append(int(row["frame_id"]))
        elif (angle<=25 and abs(head_towards)>=.5 and towards*head_towards>0
              and smil_agreement is not None and smil_agreement>=.75):
            suggestion = "supine" if towards>0 else "prone"
        output.append({"sample_id":row["sample_id"],"role":row["role"],"sequence":seq,
                       "source_rel":str((root/row["rgb"]).relative_to(ROOT)),"source_sha256":row["rgb_sha256"],
                       "proposal":suggestion,"torso_roll_deg":round(angle,3),"joint_side_strength":round(side_strength,3),
                       "smil_alignment":round(smil_agreement,4) if smil_agreement is not None else "",
                       "status":"review_only" if suggestion else "unclassified"})
    write_rows(MINI_OUTPUT,output)
    intervals = {}
    for seq, ids in sorted(lateral.items()):
        blocks = []
        for i in sorted(ids):
            if not blocks or i>blocks[-1][-1]+1:
                blocks.append([])
            blocks[-1].append(i)
        intervals[seq] = [[f"{b[0]:05d}",f"{b[-1]:05d}",len(b)] for b in blocks if len(b)>=3]
    prioritized = sorted((row for row in output if row["proposal"]=="lateral"),
                         key=lambda x:(x["joint_side_strength"],x["torso_roll_deg"]),reverse=True)
    print(json.dumps({"output":str(MINI_OUTPUT),"rows":len(output),
                      "proposals":dict(Counter(r["proposal"] or "none" for r in output)),
                      "lateral_counts_per_sequence":{s:len(ids) for s,ids in lateral.items()},
                      "lateral_ranges_at_least_3_frames":intervals,
                      "lateral_priorities":[r["sample_id"] for r in prioritized[:12]],
                      "smil_axis_fit_training_only":root_axis.tolist()}))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",choices=("syrip","mini"))
    {"syrip":syrip,"mini":mini}[parser.parse_args().source]()
