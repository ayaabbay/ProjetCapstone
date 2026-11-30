"""Audit, manually annotate, validate and prepare a future posture comparison."""

import argparse
import csv
from functools import lru_cache
import json
from collections import Counter, defaultdict
import hashlib
import importlib.util
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts.mini_pose_train import CONFIG as MINI_CONFIG, partition, read_json, save_json
from scripts.syrip_infer import approved_source, read_image
from src.data.common import sha256
from src.data.mini_pose import MEAN, STD
from src.data.phase2c_common import image_tensor
from src.data.syrip_topdown import crop_rgb
from src.data.syrip_release import read_label, released_rows, verified_bytes
from src.models.operational_pose import CONFIG as POSE_CONFIG, OperationalPose, POSTURES
from src.models.posture import ANATOMY_SIZE, PostureNet, anatomy, classify

CONFIG = ROOT/"configs/yolo_syrip/posture.json"
PRIVATE = ROOT/"runs/finetuning/syrip-posture"
GROUPS = ("infant_id","sequence_id","provenance_id","scene_id")
REVIEW_LABELS = (*POSTURES, "left_lateral", "right_lateral")


def target_label(source):
    return "lateral" if source in {"left_lateral", "right_lateral"} else source


def candidate_queue(output):
    path = output.resolve()
    if path.parent != PRIVATE or path.suffix != ".csv":
        raise ValueError("Write review candidates under runs/finetuning/syrip-posture")
    fields = ("sample_id", "development_role", "source_rel", "source_sha256", "scene_group",
              "posture", "first_review", "second_review", "status")
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for role in ("train", "validation"):
            for row in released_rows(role):
                writer.writerow({"sample_id": row["sample_id"], "development_role": role,
                                 "source_rel": "Data/syrip/"+row["image"], "source_sha256": row["sha256"],
                                 "scene_group": row["scene_group"], "status": "awaiting_independent_human_review"})
    print("139 candidats train et 40 candidats validation de développement", path)


def local_audit(*, save=True):
    cfg = read_json(MINI_CONFIG)
    cohort = released_rows("train") + released_rows("validation")
    posture_keys = {"posture","posture_label","posture_class","posture_id","body_position"}
    for row in cohort:
        read_label(row)
    train_mini = partition("train",cfg)
    val_mini = partition("validation",cfg)
    output = {"SyRIP":{"released":len(cohort),"annotations_checked":len(cohort),
                      "scope":"pinned normalized train/validation pose export",
                      "categorical_fields":sorted(set().union(*(posture_keys&r.keys() for r in cohort))),
                      "eligible_posture_labels":{k:0 for k in POSTURES}},
              "MINI-RGBD":{"train":len(train_mini),"validation":len(val_mini),
                          "categorical_fields":sorted(set().union(*(posture_keys&r.keys() for r in train_mini+val_mini))),
                          "eligible_posture_labels":{k:0 for k in POSTURES}},
              "upstream":{"repository":"https://github.com/ostadabbas/Infant-Posture-Estimation",
                          "data_index":"https://coe.northeastern.edu/Research/AClab/SyRIP/",
                          "posture_archive":"SyRIP_Posture.zip, linked by the official index, archive not opened",
                          "published_classes":["supine","prone","sitting","standing"],
                          "additional_source":"MIMM private via Early Markers",
                          "checkpoint_paths":["ckpts/2D_pose_based_model/kpts_ckpt.pth","ckpts/3D_pose_based_model/kpts_ckpt.pth"],
                          "license":"README limits code to noncommercial use. Data and checkpoint rights need source-specific qualification.",
                          "overlap":"SyRIP source reused, with FiDIP 2D predictions; do not treat upstream accuracy as independent for the local cohort.",
                          "mac":"Upstream scripts target Ubuntu, CUDA and older PyTorch. 2D classifier is downstream of RGB pose and would require a verified port and input mapping. The 3D path requires a separate 3D estimator."},
              "dependencies":{"sklearn_local":importlib.util.find_spec("sklearn") is not None},
              "admissible_manifest_rows":0}
    extension = ROOT/"runs/finetuning/syrip-security-v2/mini-extension-v1/qualified.csv"
    if extension.is_file():
        from scripts.mini_extension_train import qualified_rows

        rows, qualification = qualified_rows()
        added_train = [row for row in rows if row["role"] == "train"]
        output["MINI-RGBD"]["train_with_qualified_extension"] = qualification["train_total"]
        output["MINI-RGBD"]["extension_posture_fields"] = sorted(set().union(*(posture_keys&r.keys() for r in added_train)))
    if save:
        PRIVATE.mkdir(exist_ok=True)
        save_json(PRIVATE/"data-audit.json",output)
    print(json.dumps(output, ensure_ascii=False, allow_nan=False))


def safe_manifest(path):
    p = path.resolve()
    if p.parent != PRIVATE or not p.name.endswith(".json") or any(
            part.lower().startswith(("test","validate_infant","person_keypoints_validate")) for part in p.parts):
        raise ValueError("Use a private JSON manifest in runs/finetuning/syrip-posture")
    return p


@lru_cache(maxsize=1)
def mini_registry():
    from scripts.mini_posture_geometry import rows

    return {root/row["rgb"]:(root,row) for root,row,_ in rows()
            if row["role"] in {"train","validation"}}


def mini_source(path):
    from src.data.mini_pose import SOURCE
    from scripts.mini_archive_recover import TARGET

    path = Path(path).absolute()
    if path.is_relative_to(SOURCE) or path.is_relative_to(TARGET):
        record = mini_registry().get(path)
        if record is None:
            raise ValueError("MINI-RGBD path is outside the posture development split")
        return record
    return None


def frame_at(path, frame_index):
    if frame_index is None:
        mini = mini_source(path)
        if mini is not None:
            root, row = mini
            blob = verified_bytes(root,row["rgb"],row["rgb_sha256"])
            image = cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
            if image is None or image.shape != (int(row["height"]),int(row["width"]),3):
                raise ValueError("Invalid authorized MINI-RGBD image")
            return image
        return read_image(path)
    if type(frame_index) is not int or frame_index<0:
        raise ValueError("Expected a nonnegative video frame index")
    cap = cv2.VideoCapture(str(approved_source(path,video=True)))
    try:
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES,frame_index):
            raise ValueError("Video frame is unavailable")
        ok,frame = cap.read()
        if not ok:
            raise ValueError("Video frame is unavailable")
        return frame
    finally:
        cap.release()


def raster_sha(frame):
    return hashlib.sha256(str(frame.shape).encode()+frame.tobytes()).hexdigest()


def annotate(a):
    p = safe_manifest(a.manifest)
    source = approved_source(a.source,video=a.frame is not None)
    frame = frame_at(source,a.frame)
    if a.end_frame is not None and (a.frame is None or a.end_frame<=a.frame or a.reason!="transition"):
        raise ValueError("An end boundary requires a later video frame and reason=transition")
    if a.show:
        cv2.imshow("Posture annotation",frame)
        cv2.waitKey(0)
        if a.end_frame is not None:
            cv2.imshow("Posture annotation",frame_at(source,a.end_frame))
            cv2.waitKey(0)
        cv2.destroyAllWindows()
    source_choice = a.label or input("supine, prone, left_lateral, right_lateral, lateral, unknown: ").strip()
    choice = target_label(source_choice)
    if choice not in POSTURES or (choice=="unknown" and not a.reason):
        raise ValueError("Unknown requires a reason, e.g. transition or occlusion")
    if a.reason=="transition" and choice!="unknown":
        raise ValueError("Transition frames are ambiguous and must use unknown")
    evidence = a.evidence or (input("Indice visible sur le tronc ou le support : ").strip() if a.show else None)
    if not evidence:
        raise ValueError("Record concrete torso/support evidence, or what makes it unavailable")
    rows = read_json(p) if p.exists() else []
    digest = sha256(source)
    key = (digest,a.frame)
    if any((r["source_sha256"],r["frame"])==key for r in rows):
        raise ValueError("Frame already recorded. Reconcile the reviews before changing the label.")
    rows.append({"source":str(source),"frame":a.frame,"source_sha256":digest,"raster_sha256":raster_sha(frame),
                 "label":choice,"source_posture":source_choice,"reason":a.reason,"evidence":evidence,
                 "occluded":a.occluded,"transition":a.reason=="transition",
                 "transition_end_frame":a.end_frame,
                 "reviewer":a.reviewer,"rights_reference":a.rights_reference,"status":"pending_second_review",
                 "role":None,**{k:getattr(a,k) for k in GROUPS}})
    PRIVATE.mkdir(exist_ok=True)
    save_json(p,rows)
    print("Annotation manuelle enregistrée, en attente de seconde revue",p)


def review(a,cfg):
    p = safe_manifest(a.manifest)
    rows = read_json(p)
    if a.row<1 or a.row>len(rows):
        raise ValueError("Use the 1-based row index")
    row = rows[a.row-1]
    if row.get("status")!="pending_second_review" or a.second_reviewer==row.get("reviewer"):
        raise ValueError("A separate reviewer must confirm a pending row")
    if a.show:
        cv2.imshow("Revue indépendante",frame_at(Path(row["source"]),row["frame"]))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    source_label = a.label or (input("Votre annotation indépendante : ").strip() if a.show else None)
    label = target_label(source_label)
    if label not in POSTURES or not a.evidence:
        raise ValueError("Record an independent label and the observed evidence")
    row.update(second_reviewer=a.second_reviewer,second_label=label,second_source_posture=source_label,
               second_evidence=a.evidence)
    if label!=row["label"]:
        row.update(status="disagreement",role=None)
        save_json(p,rows)
        print("Désaccord enregistré. Cette observation reste en dehors des partitions.")
        return
    row.update(status="qualified",role=a.role,second_reviewer=a.second_reviewer)
    _,_,info = validate_manifest(rows,cfg)
    save_json(p,rows)
    print(info)


def validate_manifest(rows, cfg):
    train, val = [],[]
    seen = set()
    roles = defaultdict(dict)
    syrip_source = ROOT/"Data/syrip"
    pinned_syrip = None
    for row in rows:
        if row.get("status")!="qualified":
            continue
        role = row.get("role")
        if role not in ("train","validation") or row["label"] not in POSTURES:
            raise ValueError("Only qualified train/validation rows are eligible")
        if (not row.get("rights_reference") or not row.get("reviewer")
                or not row.get("second_reviewer") or row["reviewer"]==row["second_reviewer"]):
            raise ValueError("Rights and separate review are required for qualified rows")
        if "evidence" in row and (not row["evidence"] or row.get("second_label")!=row["label"]
                                  or not row.get("second_evidence")):
            raise ValueError("A new posture annotation requires agreeing independent evidence")
        path = Path(row["source"])
        mini = mini_source(path)
        source = path if mini is not None else approved_source(path,video=row["frame"] is not None)
        if mini is not None:
            entry = mini[1]
            if (row["frame"] is not None or entry["role"]!=role or row["sequence_id"]!=entry["sequence"]
                    or row["scene_id"]!=entry["group_id"] or row["provenance_id"]!=entry["group_id"]):
                raise ValueError("Posture review must preserve the signed MINI-RGBD role and sequence")
        if source.is_relative_to(syrip_source):
            if pinned_syrip is None:
                pinned_syrip = {entry["image"]:entry for role in ("train","validation") for entry in released_rows(role)}
            entry = pinned_syrip.get(source.relative_to(syrip_source).as_posix())
            if (entry is None or entry["corrected_role"]!=role or row["scene_id"]!=entry["scene_group"]
                    or row["provenance_id"]!=entry["provenance_id"]):
                raise ValueError("Posture review must preserve the signed development role and provenance")
        if sha256(source)!=row["source_sha256"]:
            raise ValueError("Changed source")
        digest = raster_sha(frame_at(source,row["frame"]))
        if digest!=row["raster_sha256"] or digest in seen:
            raise ValueError("Changed or duplicate raster")
        seen.add(digest)
        for field in (*GROUPS,"source_sha256"):
            val_id = row.get(field)
            if not val_id or roles[field].get(val_id,role)!=role:
                raise ValueError(f"Missing group or split leakage on {field}")
            roles[field][val_id]=role
        (train if role=="train" else val).append(row)
    counts = {role:dict(Counter(r["label"] for r in group)) for role,group in (("train",train),("validation",val))}
    ready = (all(all(row.get(label) for label in cfg["classes"]) for row in counts.values())
             and counts["validation"].get("unknown",0)>0)
    return train,val,{"counts":counts,"ready":ready,"groups":{k:len(v) for k,v in roles.items()}}


def materialize(rows, pipeline, cfg):
    for row in rows:
        frame = frame_at(Path(row["source"]),row["frame"])
        if raster_sha(frame)!=row["raster_sha256"]:
            raise ValueError("Frame changed since manifest qualification")
        pipeline.interrupt()
        result = pipeline.process_bgr(frame,0.)
        crop = torch.zeros(3,*cfg["crop_hw"])
        available = result["box_xyxy"] is not None
        if available:
            rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            crop = image_tensor(crop_rgb(rgb,result["box_xyxy"],cfg["crop_hw"],cfg["crop_expansion"]).image,MEAN,STD)
        yield row["label"],crop,anatomy(result),available,result["usable_joints"]


def evaluate(examples, infer, cfg, family):
    labels = [*cfg["classes"],"unknown"]
    matrix = np.zeros((4,4),np.int64)
    latencies = []
    for label,crop,vector,available,joints in examples:
        eligible = available and (family=="rgb" or joints>=cfg["minimum_pose_points"])
        start = perf_counter()
        selected = classify(infer(crop,vector),cfg) if eligible else "unknown"
        latencies.append(1000*(perf_counter()-start))
        matrix[labels.index(label),labels.index(selected)] += 1
    precision = np.diag(matrix)/np.maximum(1,matrix.sum(0))
    recall = np.diag(matrix)/np.maximum(1,matrix.sum(1))
    f1 = 2*precision*recall/np.maximum(1e-9,precision+recall)
    return {"labels":labels,"confusion":matrix.tolist(),"macro_f1_known":float(f1[:3].mean()),
            "balanced_accuracy_known":float(recall[:3].mean()),"precision":precision.tolist(),"recall":recall.tolist(),
            "coverage":float(matrix[:,:3].sum()/matrix.sum()),
            "known_coverage":float(matrix[:3,:3].sum()/matrix[:3].sum()),
            "classifier_p50_p95_ms":np.quantile(latencies,[.5,.95]).tolist(),
            "inference_timing_scope":"Prepared crop and features in RAM; excludes YOLO"}


def train(a,cfg,train_rows,val_rows):
    if not a.authorize_training:
        raise ValueError("Posture training is not authorized")
    if a.family=="rf":
        from sklearn.ensemble import RandomForestClassifier
    elif a.imagenet is None or not a.sha256:
        raise ValueError("Provide an approved local ImageNet checkpoint and SHA-256")
    torch.manual_seed(cfg["seed"])
    pipeline = OperationalPose(read_json(POSE_CONFIG))
    data = [x for x in materialize(train_rows,pipeline,cfg)
            if x[0] in cfg["classes"] and x[3] and (a.family=="rgb" or x[4]>=cfg["minimum_pose_points"])]
    if {x[0] for x in data}!=set(cfg["classes"]):
        raise ValueError("Training inputs do not cover the three classes")
    dest = PRIVATE/f"fit-{a.family}"
    dest.mkdir()
    if a.family=="rf":
        forest = RandomForestClassifier(n_estimators=cfg["rf_estimators"],class_weight="balanced",
                                        random_state=cfg["seed"],n_jobs=4)
        forest.fit(np.stack([s[2] for s in data]),[cfg["classes"].index(s[0]) for s in data])
        import joblib
        joblib.dump(forest,dest/"weights.joblib")
        infer = lambda _crop,v: forest.predict_proba(v[None])[0]
    else:
        model = PostureNet(a.family=="hybrid",a.imagenet,a.sha256)
        model.rgb.requires_grad_(False).eval()
        targets = torch.tensor([cfg["classes"].index(s[0]) for s in data])
        weights = len(targets)/(3*torch.bincount(targets))
        loss = torch.nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=cfg["learning_rate"])
        generator = torch.Generator().manual_seed(cfg["seed"])
        batches = DataLoader(TensorDataset(torch.stack([s[1] for s in data]),torch.tensor(np.stack([s[2] for s in data])),targets),
                             batch_size=cfg["batch_size"],shuffle=True,generator=generator)
        for _ in range(cfg["train_epochs"]):
            for image,vector,target in batches:
                optimizer.zero_grad()
                loss(model(image,vector),target).backward()
                optimizer.step()
        torch.save(model.state_dict(),dest/"weights.pt")
        model.eval()
        @torch.inference_mode()
        def infer(crop,vector):
            return model(crop[None],torch.from_numpy(vector)[None]).softmax(1)[0].numpy()
    summary = evaluate(materialize(val_rows,pipeline,cfg),infer,cfg,a.family)
    save_json(dest/"metrics.json",summary)
    print(summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd",required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--stdout-only", action="store_true")
    sub.add_parser("annotation-protocol")
    queue = sub.add_parser("candidate-queue")
    queue.add_argument("output", type=Path)
    sub.add_parser("preflight")
    form = sub.add_parser("annotate")
    form.add_argument("manifest",type=Path)
    form.add_argument("source",type=Path)
    form.add_argument("--frame",type=int)
    form.add_argument("--end-frame",type=int)
    form.add_argument("--label",choices=REVIEW_LABELS)
    form.add_argument("--reason")
    form.add_argument("--evidence", help="Observed trunk/support cue, or why unavailable")
    form.add_argument("--occluded",action="store_true")
    form.add_argument("--show",action="store_true")
    for k in (*GROUPS,"reviewer","rights_reference"):
        form.add_argument("--"+k.replace("_","-"),required=True)
    reviewer = sub.add_parser("review")
    reviewer.add_argument("manifest",type=Path)
    reviewer.add_argument("row",type=int)
    reviewer.add_argument("--second-reviewer",required=True)
    reviewer.add_argument("--role",choices=("train","validation"),required=True)
    reviewer.add_argument("--label",choices=REVIEW_LABELS)
    reviewer.add_argument("--evidence",required=True)
    reviewer.add_argument("--show",action="store_true")
    for cmd in ("check","train"):
        q = sub.add_parser(cmd)
        q.add_argument("manifest",type=Path)
        if cmd=="train":
            q.add_argument("--family",choices=("rf","rgb","hybrid"),required=True)
            q.add_argument("--imagenet",type=Path)
            q.add_argument("--sha256")
            q.add_argument("--authorize-training",action="store_true")
    a = p.parse_args()
    cfg = read_json(CONFIG)
    if a.cmd=="audit":
        local_audit(save=not a.stdout_only)
    elif a.cmd=="candidate-queue":
        candidate_queue(a.output)
    elif a.cmd=="annotation-protocol":
        print(json.dumps({
            "supine": "Le dos est orienté vers le support, avec la face ventrale du tronc visible ou orientée à l'opposé.",
            "prone": "La face ventrale du tronc est orientée vers le support.",
            "lateral": "L'un des flancs du tronc et le bassin sont orientés vers le support. Indiquer le flanc si observable.",
            "unknown": "Appui, tronc ou bassin non déterminable, transition, occultation ou vue ambiguë.",
            "evidence": "Noter l'indice du tronc, du bassin et du support, l'occultation et les bornes des transitions. La tête seule est insuffisante.",
            "qualification": "Droits documentés, deux lectures indépendantes par séquence et conservation des désaccords.",
            "validation": "Groupes disjoints par nourrisson, enregistrement, provenance et scène; exemples pour chaque classe et l'abstention.",
        }, ensure_ascii=False, indent=2))
    elif a.cmd=="preflight":
        torch.set_num_threads(4)
        with torch.inference_mode():
            for hybrid in (False,True):
                y = PostureNet(hybrid).eval()(torch.zeros(2,3,*cfg["crop_hw"]),torch.zeros(2,ANATOMY_SIZE))
                assert y.shape==(2,3) and y.isfinite().all()
        print("RGB et hybride: formes et valeurs finies, aucun poids téléchargé. RF:",importlib.util.find_spec("sklearn") is not None)
    elif a.cmd=="annotate":
        annotate(a)
    elif a.cmd=="review":
        review(a,cfg)
    else:
        train_rows,val_rows,info = validate_manifest(read_json(safe_manifest(a.manifest)),cfg)
        print(info)
        if a.cmd=="train":
            if not info["ready"]:
                raise ValueError("Qualified posture classes and unknown validation observations are missing")
            train(a,cfg,train_rows,val_rows)


if __name__=="__main__":
    main()
