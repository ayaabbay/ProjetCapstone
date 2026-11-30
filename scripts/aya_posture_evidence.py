"""Stress existing weak labels and record their provenance without promoting them."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts.aya_smil_geometry import Smil
from scripts.mini_posture_geometry import smil_parameters, support_plane
from scripts.posture_proposals import MINI_OUTPUT, SYRIP_OUTPUT, mini_geometry
from src.data.mini_pose import SOURCE, partition
from src.data.syrip_release import read_rgb, released_rows, verified_bytes
from src.models.external_posture import ORIGINAL_CLASSES, ExternalProbe, encode
from src.models.operational_pose import CONFIG, OperationalPose

OUT = ROOT/"reports/aya_final"


def rows(path):
    with path.open(newline="",encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def weak_mlp():
    policy = json.loads(CONFIG.read_text())
    model,probe = OperationalPose(policy),ExternalProbe()
    allowed = {r["sample_id"]:r for role in ("train","validation") for r in released_rows(role)}
    proposed = [r for r in rows(SYRIP_OUTPUT) if r["proposal"] in ("supine","prone")]
    stable = Counter()
    results = []
    for row in proposed:
        record = allowed[row["sample_id"]]
        if row["source_sha256"]!=record["sha256"] or row["role"]!=record["corrected_role"]:
            raise ValueError("Weak-label input does not match the development release")
        frame = read_rgb(record)
        model.interrupt()
        pose = model.process_rgb(frame,0.)
        coords = [j["raw_xy"] or [0.,0.] for j in pose["joints"]]
        observed = np.array([j["state"]=="observed" for j in pose["joints"]])
        expected = row["proposal"]
        def label(xy, seen):
            value = encode(xy,seen,guard=True)
            if value is None:
                return None
            score = probe.probabilities(value)[0]
            order = np.argsort(score)
            return ORIGINAL_CLASSES[order[-1]] if score[order[-1]]>=.85 and score[order[-1]]-score[order[-2]]>=.25 else None
        clean = label(coords,observed)
        mask_labels = []
        for index in (9,10,15,16):
            keep = observed.copy()
            keep[index] = False
            mask_labels.append(label(coords,keep))
        dark = (frame.astype(np.float32)*.40).astype(np.uint8)
        model.interrupt()
        dimmed = probe(model.process_rgb(dark,0.))
        weak_pass = (dimmed["label"]==expected and dimmed["scores"] is not None and dimmed["scores"][expected]>=.85)
        mask_pass = all(item==expected for item in mask_labels)
        stable[(expected,"clean")] += clean==expected
        stable[(expected,"four_masks")] += mask_pass
        stable[(expected,"dimmed")] += weak_pass
        stable[(expected,"both")] += mask_pass and weak_pass and clean==expected
        results.append({"sample_id":row["sample_id"],"role":row["role"],"label_kind":"pseudo_label",
                        "proposal":expected,"clean_agreement":clean==expected,
                        "all_four_masks_agree":mask_pass,"dimmed_agreement":weak_pass,
                        "validation_eligible":False,"source_sha256":row["source_sha256"]})
    return results,{k:{c:int(stable[(c,k)]) for c in ("supine","prone")} for k in ("clean","four_masks","dimmed","both")}


def lateral_geometry():
    rng = np.random.default_rng(2026)
    config = json.loads((ROOT/"configs/mini_rgbd/finetuning.json").read_text())
    signed = {r["sample_id"]:r for r in partition("train",config) if r["sequence"]=="05"}
    proposal = [r for r in rows(MINI_OUTPUT) if r["proposal"]=="lateral"]
    if {r["sequence"] for r in proposal}!={"05"}:
        raise ValueError("Unexpected lateral study scope")
    smil = Smil()
    shape = np.loadtxt(SOURCE/"05/smil_shape_betas.txt")
    plane_raw = np.array((SOURCE/"05/bg_plane.txt").read_text().split()[1:],float)
    plane = support_plane("05")
    calibration = json.loads((ROOT/"runs/finetuning/pose-deep-v1-audit/mini_projection.json").read_text())["projection"]
    fx,cx = calibration["fx_cx"]
    fy,cy = calibration["fy_cy"]
    records = []
    for link in proposal:
        row = signed[link["sample_id"]]
        xyz = np.loadtxt(verified_bytes(SOURCE,row["joints_3D"],row["joints_3D_sha256"]).decode().splitlines())[:,:3]
        pass_count = 0
        for _ in range(128):
            perturb = xyz+rng.normal(0,.005,xyz.shape)
            tilted = Rotation.from_rotvec(rng.normal(0,np.radians(2.5),3)).apply(plane)
            _,roll,sides,_ = mini_geometry(perturb,tilted)
            pass_count += roll>=55 and min(np.abs(sides))>=.55 and np.sign(sides[0])==np.sign(sides[1])
        depth_bytes = verified_bytes(SOURCE,row["depth"],row["depth_sha256"])
        depth = cv2.imdecode(np.frombuffer(depth_bytes,np.uint8),cv2.IMREAD_UNCHANGED)
        vv,uu = np.indices(depth.shape)
        z = depth[::4,::4]/1000
        cloud = np.stack(((uu[::4,::4]-cx)*z/fx,(vv[::4,::4]-cy)*z/fy,z),axis=-1)
        distance = (cloud@plane_raw[:3]+plane_raw[3])/np.linalg.norm(plane_raw[:3])
        back = distance[(z>0)&(uu[::4,::4]<100)]
        pose,tr = smil_parameters(row)
        _,reconstructed = smil.skin(shape,Rotation.from_rotvec(pose.reshape(24,3)).as_matrix())
        error = reconstructed+tr-xyz[:24]
        _,angle,side,_ = mini_geometry(xyz,plane)
        records.append({"sample_id":row["sample_id"],"role":"train","label_kind":"geometric_proposal",
                        "proposal":"lateral","episode":"MINI:05:00920-00934","roll_deg":angle,
                        "coherent_torso_pelvis_sign":bool(side[0]*side[1]>0),
                        "fraction_stress_pass":pass_count/128,
                        "support_background_abs_distance_median_m":float(np.median(np.abs(back))),
                        "smil_joint_rmse_m":float(np.sqrt(np.mean(np.sum(error**2,axis=1)))),
                        "validation_eligible":False,"source_sha256":row["rgb_sha256"]})
    return records


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    pseudo, stability = weak_mlp()
    geometry = lateral_geometry()
    fields = list(dict.fromkeys(key for group in (pseudo,geometry) for record in group for key in record))
    with (OUT/"posture_evidence.csv").open("x",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(pseudo+geometry)
    report = {"authorized_syrip_proposals":len(pseudo),"pseudo_stability":stability,
              "geometric_frames":len(geometry),"geometric_episodes":len({r["episode"] for r in geometry}),
              "geometric_stress_p05_p50_p95":np.quantile([r["fraction_stress_pass"] for r in geometry],[.05,.5,.95]).tolist(),
              "depth_plane_background_median_m":float(np.median([r["support_background_abs_distance_median_m"] for r in geometry])),
              "smil_joint_rmse_median_m":float(np.median([r["smil_joint_rmse_m"] for r in geometry])),
              "criteria":"Five mm iid landmark perturbations, 2.5° Gaussian axis-angle plane perturbations, 128 trials per frame. Alternate conditions are simulated.",
              "qualified_human_labels":0,"qualified_official_posture_labels":0,"final_validation_rows":0}
    (OUT/"posture_evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,allow_nan=False))


if __name__=="__main__":
    main()
