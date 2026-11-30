"""Qualify exact recovered MINI-RGBD members before building a development view."""

from collections import Counter
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import cv2
import numpy as np

from scripts.mini_archive_recover import GROUPS, KIND, TARGET, wanted_files
from scripts.mini_pose_train import load_config, partition
from src.data.mini_rgbd_loader import SKELETON
from src.data.syrip_release import verified_bytes
from src.data.common import sha256


def qualify(partial=False):
    expected = wanted_files()
    receipts = [json.loads(line) for line in (TARGET/"download.jsonl").read_text().splitlines()]
    index = {r["name"]:r["sha256"] for r in receipts}
    if not set(index)<=expected or len(index)!=len(receipts) or (not partial and set(index)!=expected):
        raise ValueError("Recovery is not yet within scope, complete and unique")
    calibration = json.loads((ROOT/"runs/finetuning/pose-deep-v1-audit/mini_projection.json").read_text())["projection"]
    f, c = np.array([calibration["fx_cx"],calibration["fy_cy"]]).T
    counts, max_projection = Counter(), Counter()
    cfg = load_config()
    known = partition("train",cfg)+partition("validation",cfg)
    rgb_hashes = {r["rgb_sha256"] for r in known}
    decoded_hashes = {r["pixel_sha256"] for r in known}
    rows, exclusions = [], []
    edges = np.asarray(SKELETON)
    bone_ranges = {}
    for seq, role in GROUPS.items():
        frames = range(507,1000) if seq=="08" else range(1000)
        for item in frames:
            frame = f"{item:05}"
            names = {kind:f"MINI-RGBD_web/{seq}/{kind}/{template.format(frame=frame)}" for kind,template in KIND.items()}
            if not set(names.values()) <= index.keys():
                continue
            try:
                row = {"sequence":seq,"frame_id":frame,"role":role,"group_id":f"MINI:{seq}",
                       "sample_id":f"MINI:{seq}:{frame}","width":640,"height":480}
                values = {}
                for kind,relative in names.items():
                    digest = index[relative]
                    blob = verified_bytes(TARGET,relative,digest)
                    row.update({kind:relative,f"{kind}_sha256":digest})
                    if kind.startswith("joints_"):
                        matrix = np.loadtxt(blob.decode().splitlines())
                        if matrix.shape != (25,4) or not np.isfinite(matrix).all() or not np.array_equal(matrix[:,3],np.arange(25)):
                            raise ValueError(f"Invalid MINI pose {relative}")
                        values[kind] = matrix
                    else:
                        raster = cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_UNCHANGED)
                        if raster is None or raster.shape != ((480,640,3) if kind=="rgb" else (480,640)):
                            raise ValueError(f"Invalid MINI raster {relative}")
                        if raster.dtype != (np.uint16 if kind=="depth" else np.uint8) or not raster.any():
                            raise ValueError(f"Invalid sample encoding {relative}")
                        if kind=="fg_mask" and not np.isin(raster,[0,1,255]).all():
                            raise ValueError(f"Mask is not binary {relative}")
                        if kind=="rgb":
                            rgb = cv2.cvtColor(raster,cv2.COLOR_BGR2RGB)
                            pixel = hashlib.sha256(np.asarray(rgb.shape,dtype="<i8").tobytes()+rgb.tobytes()).hexdigest()
                            row["pixel_sha256"] = pixel
                            if digest in rgb_hashes or pixel in decoded_hashes:
                                raise ValueError(f"Duplicate recovered RGB {relative}")
                xy, xyz = values["joints_2Ddep"], values["joints_3D"]
                if np.any(xyz[:,2]<=0) or np.any(xy[:,:2]<0) or np.any(xy[:,:2]>=[640,480]):
                    raise ValueError(f"Invalid MINI geometry {seq}/{frame}")
                bones = np.linalg.norm(xyz[edges[:,0],:3]-xyz[edges[:,1],:3],axis=1)
                if not np.isfinite(bones).all() or np.any(bones <= 0):
                    raise ValueError(f"Degenerate 3D skeleton {seq}/{frame}")
                error = np.linalg.norm(f*xyz[:,:2]/xyz[:,2:3]+c-xy[:,:2],axis=1)
                if error.max()>.15 or np.max(np.abs(xy[:,2]-1000*xyz[:,2]))>1.01:
                    raise ValueError(f"Unexpected calibration change in {seq}/{frame}")
            except (ValueError, OSError, cv2.error) as problem:
                exclusions.append({"sequence":seq,"frame_id":frame,"reason":str(problem)})
                continue
            rgb_hashes.add(row["rgb_sha256"])
            decoded_hashes.add(row["pixel_sha256"])
            lo, hi = bone_ranges.get(seq,(float("inf"),0.))
            bone_ranges[seq] = [min(lo,float(bones.min())),max(hi,float(bones.max()))]
            max_projection[seq] = max(max_projection[seq], float(error.max()))
            rows.append(row)
            counts[seq] += 1
        print("Qualified sequence",seq,counts[seq],max_projection[seq],flush=True)
    if not rows:
        raise ValueError("No complete frame has reached the projection checks")
    suffix = f"-partial-{len(index)}" if partial else ""
    manifest = TARGET/f"qualified{suffix}.csv"
    with manifest.open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    data = {"frames":counts,"max_projection_error_px":max_projection,
            "manifest_sha256":sha256(manifest),"exclusions":exclusions,
            "received_files":len(index),"source_scope_complete":set(index)==expected,
            "native_3d_skeleton_edge_length_ranges":bone_ranges,
            "checks":["SHA256","archive CRC","RGB/depth/mask","25 finite 2D/3D joints","projection","nondegenerate 3D skeleton","no repeated RGB hash"],
            "train_total":5507+sum(counts[s] for s in GROUPS if GROUPS[s]=="train"),"clean_validation":1000,
            "validation_new_synthetic":counts["12"],"test_preserved":1000,
            "limits":"Scene and subject identity beyond official sequence grouping are unverified."}
    with (TARGET/f"qualification{suffix}.json").open("x") as stream:
        json.dump(data,stream,indent=2)
    print(data,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    qualify(args.partial)
