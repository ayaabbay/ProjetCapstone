"""Build Phase 2C v1 only. Run: python -m src.data.phase2c_prepare.

Reuses Phase 1 and 2A audits, revalidates targeted samples and fingerprints
consumed sources. It never opens dataless files or rewrites earlier results.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import re

import cv2
import numpy as np
import pandas as pd

from .common import PROJECT_ROOT, data_root, dataset_root, is_local, sha256, write_json, check_disk_space
from .syrip_loader import load_annotations, keypoints, infer_group
from .infanface_loader import load_labels, landmarks
from .mini_rgbd_loader import load_joints, tpose_manifest
from .neonatal_psg_loader import load_annotations as load_psg_annotations
from .phase2c_psg import native_header, tal_clock_probe, read_native_segment
from .phase2c_common import OUT, rgb, in_bounds, mini_role, digest_role, validate_splits


class Sources:
    def __init__(self):
        f = pd.read_csv(PROJECT_ROOT / "reports/file_inventory.csv", keep_default_na=False)
        self.inventory = f.set_index("path").to_dict("index")
        self.rows = {}

    def fingerprint(self, path):
        path = Path(path)
        rel = str(path.relative_to(data_root()))
        if rel in self.rows:
            return self.rows[rel]["sha256"]
        if not is_local(path):
            raise ValueError(f"Not local; refused to open: {rel}")
        value = sha256(path)
        old = self.inventory.get(rel, {}).get("sha256", "")
        if old and value != old:
            raise ValueError(f"Source differs from Phase 1: {rel}")
        self.rows[rel] = {"path": rel, "sha256": value, "matches_phase1": bool(old), "verification": "full_sha256_phase2c"}
        return value

    def image(self, path):
        digest = self.fingerprint(path)
        im = rgb(path)
        h, w = im.shape[:2]
        pixel = hashlib.sha256(np.asarray(im.shape, dtype="<i8").tobytes()+im.tobytes()).hexdigest()
        return im, {"sha256": digest, "pixel_sha256": pixel, "width": w, "height": h}


def provenance(image, split, path):
    group = infer_group({"file_name":path,**image})
    if group.startswith(("MINI:", "COCO:")):
        return group
    src = str(image.get("image_source", "")).strip()
    parsed = urlparse(src if "://" in src else "https://"+src)
    if "youtube.com" in parsed.netloc.lower() and parse_qs(parsed.query).get("v"):
        return "YOUTUBE:"+parse_qs(parsed.query)["v"][0]
    if parsed.netloc.lower() == "youtu.be":
        return "YOUTUBE:"+parsed.path.strip("/")
    if src.startswith(("http://", "https://")):
        return "SOURCE_URL:"+hashlib.sha256(src.encode()).hexdigest()[:20]
    return "unknown_subject:"+split+":"+path


def syrip(sources):
    root = dataset_root("syrip")
    rows, issues, reference = [], [], []
    for file in sorted((root/"annotations").glob("*.json")):
        digest = sources.fingerprint(file)
        d = load_annotations(file)
        split = file.stem.removeprefix("person_keypoints_")
        ids = [i["id"] for i in d["images"]]
        aids = [a["id"] for a in d["annotations"]]
        if len(ids) != len(set(ids)) or len(aids) != len(set(aids)):
            raise ValueError("Duplicate COCO identifiers")
        by_image = {}
        for a in d["annotations"]:
            if a["image_id"] not in ids:
                raise ValueError("Orphan COCO annotation")
            by_image.setdefault(a["image_id"], []).append(a)
        for image in d["images"]:
            path = f"images/{split}/{image['file_name']}"
            im, info = sources.image(root/path)
            annotations = by_image.get(image["id"], [])
            reason, notes = [], []
            p = None
            if len(annotations) != 1:
                reason.append("requires_one_person_annotation")
            else:
                a = annotations[0]
                try:
                    p = keypoints(a)
                    labeled = p[:,2] > 0
                    if not labeled.any(): reason.append("no_labeled_keypoints")
                    if not in_bounds(p[labeled,:2],info["width"],info["height"]).all():
                        reason.append("labeled_keypoints_outside_actual_image")
                    if a.get("num_keypoints") != int(labeled.sum()):
                        notes.append("num_keypoints_metadata_mismatch")
                    bbox = np.asarray(a.get("bbox",[]),dtype=float)
                    if bbox.shape != (4,) or not np.isfinite(bbox).all() or (bbox[2:]<=0).any():
                        notes.append("invalid_bbox_not_used_by_loader")
                except ValueError as exc:
                    reason.append(str(exc))
            if (image["width"],image["height"]) != (info["width"],info["height"]):
                reason.append("declared_actual_dimensions_mismatch")
            row = {"dataset":"syrip", "sample_id":"syrip:"+split+":"+str(image["id"]),
                   "image":path,"image_id":image["id"], "annotation_id":annotations[0]["id"] if len(annotations)==1 else -1,
                   "annotation_file":str(file.relative_to(root)),"annotation_sha256":digest,
                   "original_split":split,"pool":"pretrain_mixed" if split=="train_pre_infant" else "infant",
                   "evaluation_cohort":"official_real_test" if split=="validate_infant" else "synthetic" if image.get("is_synthetic") else "real",
                   "source":image.get("image_source",image.get("coco_url","")),
                   "original_file_name":image.get("original_file_name",""),
                   "provenance_id":provenance(image,split,path),"subject_identity_verified":False,
                   "eligible":not reason,"exclusion_reason":";".join(reason),"notes":";".join(notes),
                   "labeled_points":int((p[:,2]>0).sum()) if p is not None else 0, **info}
            rows.append(row)
            reference.append({"image":path,"original_split":split,"image_id":image["id"],"annotation_file":row["annotation_file"]})
            for issue in reason+notes:
                issues.append({"sample_id":row["sample_id"],"issue":issue})
    annotated = {r["image"] for r in rows}
    unannotated = []
    for p in sorted((root/"images").rglob("*.jpg")):
        if str(p.relative_to(root)) not in annotated:
            unannotated.append({"image":str(p.relative_to(root)),"sha256":sources.fingerprint(p),
                                "eligible":False,"reason":"not_referenced_in_COCO_not_background_label"})
    pd.DataFrame(unannotated).to_csv(OUT/"manifests/syrip_unannotated.csv",index=False)
    pd.DataFrame(issues).to_csv(OUT/"syrip_annotation_issues.csv",index=False)
    pd.DataFrame(reference).to_csv(OUT/"manifests/syrip_original_reference.csv",index=False)
    return pd.DataFrame(rows)


def mini(sources):
    root = dataset_root("MINI-RGBD_web")
    f = pd.read_csv(PROJECT_ROOT/"reports/mini_rgbd_manifest.csv",dtype={"sequence":str,"frame_id":str},keep_default_na=False)
    rows = []
    required = ("rgb","depth","joints_2Ddep","joints_3D")
    for r in f.to_dict("records"):
        seq, fid = str(r["sequence"]).zfill(2), str(r["frame_id"]).zfill(5)
        reason = []
        for key in required:
            if not r[key]: reason.append("missing_"+key)
            elif not is_local(root/r[key]): reason.append("not_local_"+key)
            if r[key] and sources.inventory.get("MINI-RGBD_web/"+r[key],{}).get("status")=="error":
                reason.append("invalid_"+key)
        row = {**r,"sequence":seq,"frame_id":fid,"dataset":"mini_rgbd","sample_id":"MINI:"+seq+":"+fid,
               "provenance_id":"MINI:"+seq,"original_split":"not_provided","subject_identity_verified":False,
               "width":640,"height":480,"sha256":"","pixel_sha256":""}
        for key in required:
            row[key+"_sha256"] = sources.inventory.get("MINI-RGBD_web/"+r[key],{}).get("sha256","") if r[key] else ""
        rgb_depth_reason=[v for v in reason if v.endswith("_rgb") or v.endswith("_depth")]
        if not rgb_depth_reason:
            try:
                im, info = sources.image(root/r["rgb"])
                row.update(info)
                for key in ("rgb","depth"): row[key+"_sha256"] = sources.fingerprint(root/r[key])
                depth = cv2.imread(str(root/r["depth"]),cv2.IMREAD_UNCHANGED)
                if depth is None or depth.dtype!=np.uint16 or depth.shape!=im.shape[:2]:
                    raise ValueError("depth_RGB_dimensions_or_dtype_mismatch")
                if not reason:
                    for key in ("joints_2Ddep","joints_3D"):row[key+"_sha256"]=sources.fingerprint(root/r[key])
                    p2 = load_joints(root/r["joints_2Ddep"])
                    p3 = load_joints(root/r["joints_3D"])
                    row["joint_count"] = len(p2)
                    row["joints_in_bounds"] = int(in_bounds(p2[:,:2],im.shape[1],im.shape[0]).sum())
                    nz = np.abs(p3[:,2])>1e-8
                    row["median_2d_z_over_3d_z"] = float(np.median(p2[nz,2]/p3[nz,2])) if nz.any() else ""
                row["depth_dtype"] = str(depth.dtype)
            except ValueError as exc:
                reason.append(str(exc))
                rgb_depth_reason.append(str(exc))
        row.update(eligible=not reason,eligible_rgb_depth=not rgb_depth_reason,
                   exclusion_reason=";".join(reason),depth_units_verified=False)
        rows.append(row)
    tpose_manifest().to_csv(OUT/"manifests/mini_tpose24.csv",index=False)
    for p in root.glob("*/tpose/syn_joints*.txt"):
        if is_local(p): sources.fingerprint(p)
    return pd.DataFrame(rows).fillna("")


def grouped_pose_partitions(syr, mini_frame):
    """Union content and documented provenance, including MINI-derived SyRIP.

    Original Test100 is immutable as a reference. Training-origin members linked
    to its component are quarantined, never added to the test score.
    """
    both = pd.concat([syr,mini_frame],ignore_index=True).astype(object).fillna("")
    parent = {}
    def find(x):
        parent.setdefault(x,x)
        while x!=parent[x]:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    for p in both.provenance_id: find(p)
    for key in ["sha256","pixel_sha256"]:
        for _,g in both.loc[both[key].ne("")].groupby(key):
            ids = g.provenance_id.tolist()
            for p in ids[1:]:union(ids[0],p)
    both["group_id"] = both.provenance_id.map(find)
    for group,g in both.groupby("group_id"):
        original_test = g.original_split.eq("validate_infant").any()
        minis = [p.split(":")[1] for p in g.provenance_id if p.startswith("MINI:")]
        roles = [mini_role(s) for s in minis]
        role = "test" if original_test or "test" in roles else "validation" if "validation" in roles else "train" if roles else digest_role(group)
        both.loc[g.index,"role"] = role
        if original_test:
            exclude = g.index[~g.original_split.eq("validate_infant")]
            both.loc[exclude,"eligible"] = False
            both.loc[exclude,"exclusion_reason"] = both.loc[exclude,"exclusion_reason"].map(lambda s:(s+";" if s else "")+"known_link_to_official_test")
    # Retain one usable pixel-identical example per dataset and pool/role.
    for _,g in both.loc[both.eligible].groupby(["dataset","pixel_sha256"]):
        if len(g)>1 and g.iloc[0].pixel_sha256:
            indices = sorted(g.index,key=lambda i:(both.loc[i,"original_split"]!="validate_infant",both.loc[i,"sample_id"]))
            for i in indices[1:]:
                both.loc[i,"eligible"]=False
                both.loc[i,"exclusion_reason"]="duplicate_pixels_same_role"
    validate_splits(both)
    rgb_depth=both.loc[both.dataset.eq("mini_rgbd")].copy()
    rgb_depth["eligible"]=rgb_depth.eligible_rgb_depth
    validate_splits(rgb_depth)
    cols=["dataset","sample_id","provenance_id","group_id","role","eligible","sha256","pixel_sha256"]
    both[cols].to_csv(OUT/"joint_pose_partition_audit.csv",index=False)
    return both.loc[both.dataset.eq("syrip"),syr.columns.tolist()+["group_id","role"]], both.loc[both.dataset.eq("mini_rgbd"),mini_frame.columns.tolist()+["group_id","role"]].loc[:,lambda f:~f.columns.duplicated()]


def face(sources):
    root=dataset_root("infanface-public")
    digest=sources.fingerprint(root/"labels.csv")
    labels=load_labels()
    rows=[]
    for i,r in enumerate(labels.to_dict("records")):
        path=f"images/{r['image-set']}/{r['filename']}"
        im,info=sources.image(root/path)
        p=landmarks(r)
        good=in_bounds(p,info["width"],info["height"])
        role="train" if r["partition"]=="infanface-train" else "test"
        # File provenance hints do not establish participant identity.
        original=str(r["filename"])
        match=re.match(r"(.+?)[._-](?:Still|frame)\d+",original,re.IGNORECASE)
        group="FACE:source_hint:"+r["image-set"]+":"+match.group(1) if match else "FACE:unknown_subject:"+path
        rows.append({"sample_id":"face:"+path,"image":path,"label_row":i,"annotation_file":"labels.csv",
                     "annotation_sha256":digest,"original_split":r["partition"],"subpartition":r.get("subpartition",""),
                     "group_id":group,"role":role,"subject_identity_verified":False,
                     "eligible":bool(good.all()),"exclusion_reason":"" if good.all() else "landmarks_outside_actual_image",
                     "landmark_count":68,"points_in_bounds":int(good.sum()),
                     **{k:r.get(k,"") for k in ["turned","occluded","expressive","tilted"]},**info})
    f=pd.DataFrame(rows)
    # Keep official reference membership intact; exclude train content known in test.
    for key in ["sha256","pixel_sha256","group_id"]:
        bad=set(f.loc[f.role.eq("test"),key])
        idx=f.index[f.role.eq("train") & f[key].isin(bad)]
        f.loc[idx,"eligible"]=False
        f.loc[idx,"exclusion_reason"]="known_link_to_official_test"
    validate_splits(f)
    return f


def air(sources):
    f=pd.read_csv(PROJECT_ROOT/"reports/air400_clean_manifest.csv",keep_default_na=False)
    f["role"]=f.subject_folder.map(lambda s: "test" if s=="S01" else "validation" if s=="S02" else "train")
    f["eligible"]=f.eligible_exploration
    f["sample_id"]=f.video
    f["original_split"]=f.split
    f["phase2c_scope"]="exploratory_official_clip_linear_identities_unverified"
    root=dataset_root("AIR_400")
    for r in f.to_dict("records"):
        for key,hashkey in [("video","video_sha256"),("label","label_sha256")]:
            if is_local(root/r[key]) and sources.fingerprint(root/r[key])!=r[hashkey]:
                raise ValueError("AIR 2A source hash mismatch")
    validate_splits(f)
    return f


def robin(sources):
    root=dataset_root("neonatal_robin_polysomnography")
    prior=pd.read_csv(PROJECT_ROOT/"reports/neonatal_psg_checks.csv",dtype={"recording":str},keep_default_na=False).set_index("recording")
    rows,channels,events,probes=[],[],[],[]
    files=sorted(root.glob("signals*.edf"))
    for i,file in enumerate(files):
        rid=file.stem.removeprefix("signals")
        digest=sources.fingerprint(file)
        h=native_header(file)
        tal=tal_clock_probe(file,h)
        probes.append({"recording":rid,**tal})
        channels.extend({"recording":rid,**c} for c in h["channels"])
        ann=root/f"annotations{rid}.txt"
        local=is_local(ann)
        row={"recording":rid,"sample_id":"ROBIN:"+rid,"edf":file.name,"sha256":digest,
             "annotations":ann.name,"annotations_local":local,"annotations_sha256":sources.fingerprint(ann) if local else "",
             "duration_s":h["duration_s"],"group_id":"ROBIN:"+rid,"subject_identity_verified":False,
             "role":"train" if i<13 else "validation" if i<16 else "test",
             "eligible":tal["status"]=="matches_header_sparse","exclusion_reason":"" if tal["status"]=="matches_header_sparse" else "EDF_clock_review",
             "event_supervision_eligible":False,"event_alignment":"blocked_external_clock_unverified",
             "constant_channels_phase1":prior.loc[rid,"constant_channels"]}
        if local:
            a=load_psg_annotations(ann,h)
            row.update(events=len(a),events_outside_edf=int((~a.within_edf).sum()),
                       max_annotation_end_s=float(a.end_s.max()))
            a["timestamp"]=a.timestamp.astype(str)
            events.extend({"recording":rid,**v,"usable_as_aligned_target":False} for v in a.to_dict("records"))
        read_native_segment(file)  # bounded 10 s Thorax/Abdomen smoke check
        rows.append(row)
    pd.DataFrame(channels).to_csv(OUT/"manifests/robin_channels.csv",index=False)
    pd.DataFrame(events).to_csv(OUT/"manifests/robin_external_events_unaligned.csv",index=False)
    write_json(OUT/"robin_internal_clock_probes.json",probes)
    frame=pd.DataFrame(rows).astype(object).fillna("")
    validate_splits(frame)
    return frame


def run():
    (OUT/"manifests").mkdir(parents=True,exist_ok=True)
    check_disk_space(PROJECT_ROOT)
    policy={"version":"phase2c-v1","seed":2026,"training_executed":False,
            "coordinate_transform":"letterbox_pixel_centres_no_random_augmentation",
            "MINI_roles":{"01":"validation","02":"train","03":"test","other":"train"},
            "pose_groups":"union_documented_source_and_full_file_or_decoded_RGB_hash; test precedence",
            "syrip_original_test":"reference immutable; linked training-origin samples quarantined",
            "geometry_policy":"quarantine dimensions mismatch or labeled out-of-bounds; do not auto-correct",
            "unknown_source_policy":"per-image content groups; subject independence NOT established",
            "air":"2A loader; one illustrative outer fold S01=test,S02=validation,others=train; 2B nested folds preserved",
            "robin":"001..013 train,014..016 validation,017..019 test; whole-recording only; external event supervision blocked",
            "model_compatibility":"explicit size/time/normalization; no model or weights selected"}
    path=OUT/"preparation_policy.json"
    if path.exists() and json.loads(path.read_text())!=policy:
        raise ValueError("Policy changed: create a new version directory")
    write_json(path,policy)
    sources=Sources()
    print("SyRIP targeted validation",flush=True)
    sy=syrip(sources)
    print("MINI targeted validation",flush=True)
    mi=mini(sources)
    # Remove Phase 1 group_id before deriving joint components.
    if "group_id" in mi: mi=mi.drop(columns="group_id")
    sy,mi=grouped_pose_partitions(sy,mi)
    datasets={"syrip":sy,"mini_rgbd":mi,"infanface":face(sources),"air400":air(sources),"robin_psg":robin(sources)}
    counts={}
    for name,f in datasets.items():
        validate_splits(f)
        f.to_csv(OUT/"manifests"/f"{name}.csv",index=False)
        eligible=f.loc[f.eligible]
        counts[name]={"rows":len(f),"usable":len(eligible),"excluded":len(f)-len(eligible),
                      "roles_usable":eligible.groupby("role").size().to_dict(),
                      "groups_usable":eligible.group_id.nunique()}
        if name=="mini_rgbd":
            partial=f.loc[f.eligible_rgb_depth.astype(bool)]
            counts[name]["rgb_depth_usable"]=len(partial)
            counts[name]["rgb_depth_roles"]=partial.groupby("role").size().to_dict()
        print(name,counts[name],flush=True)
    pd.DataFrame(sources.rows.values()).to_csv(OUT/"source_fingerprints.csv",index=False)
    write_json(OUT/"manifest_summary.json",counts)
    print("Full hashes verified",len(sources.rows),flush=True)


if __name__=="__main__":
    run()
