"""Train and evaluate the experimental three-class posture release."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts.aya_smil_posture_pilot import fit
from scripts.posture_model_comparison import feature_vectors, metrics, masked_dropout, transferred_head
from src.data.common import sha256
from src.models.external_posture import ExternalProbe, KeypointMLP
from src.models.operational_pose import CONFIG, OperationalPose
from src.models.posture import TARGETS

OUT = ROOT/"reports/aya_final"
RENDER = ROOT/"runs/finetuning/syrip-posture/smil-posture-v3"
ROLES = {"02":"train","04":"train","06":"validation","07":"internal_test"}
ARMS = {"original":0,"transfer":0,"fine_tune":0,"scratch":0,"masked":2,"svm":1,"random_forest":1}


def examples(pose):
    data = json.loads((RENDER/"geometry.json").read_text())
    seen = set()
    for row in data["examples"]:
        group = row["source_group"]
        target = TARGETS.index("lateral" if row["posture"].endswith("lateral") else row["posture"])
        for v in row["views"]:
            name = v["rgb"]
            if Path(name).name!=name or name in seen:
                raise ValueError("Invalid or repeated render")
            seen.add(name)
            image = cv2.imread(str(RENDER/name))
            if image is None:
                raise OSError(name)
            pose.interrupt()
            result = pose.process_bgr(image,0.)
            features = feature_vectors(result)
            yield {"image":name,"group":group,"role":ROLES[group],"source_pose":row["source_sample"],
                   "label_kind":"synthetic_controlled","target":target,"panel":v["camera"]["occluder"],
                   "visibility":[j["state"]=="observed" for j in result["joints"]],
                   "keypoints":[j["raw_xy"] for j in result["joints"]],"features":features}


def evaluations(rows, scorer, column, threshold=.70):
    predictions, latencies = [],[]
    for row in rows:
        x = row["features"][column]
        start = perf_counter()
        scores = None if x is None else scorer(x)
        latencies.append(1000*(perf_counter()-start))
        label = 3
        if scores is not None:
            order = np.argsort(scores)
            if scores[order[-1]]>=threshold and scores[order[-1]]-scores[order[-2]]>=.15:
                label = int(order[-1]) if order[-1]<3 else 3
        predictions.append(label)
    return metrics([r["target"] for r in rows],predictions,latencies),predictions


def neural(arm, training, validation, seed):
    col = ARMS[arm]
    x = torch.tensor(np.stack([r["features"][col] for r in training]))
    y = torch.tensor([r["target"] for r in training])
    weights = torch.bincount(y,minlength=3)
    objective = torch.nn.CrossEntropyLoss(weight=(len(y)/(3*weights)).float())
    torch.manual_seed(seed)
    rand = torch.Generator().manual_seed(seed)
    model = KeypointMLP(3,inputs=36) if arm=="masked" else transferred_head(arm in ("transfer","fine_tune"))
    opt = torch.optim.AdamW(model.parameters(),lr=.001 if arm in ("transfer","fine_tune") else .002)
    best, stale, history = None,0,[]
    @torch.inference_mode()
    def scorer(x):
        return model(torch.from_numpy(x.astype(np.float32))[None]).softmax(-1).numpy()[0]
    for epoch in range(1,121):
        model.train()
        for i,layer in enumerate(model.fc_layer):
            layer.requires_grad_(arm not in ("transfer","fine_tune") or i==11 or (arm=="fine_tune" and epoch>20))
            if isinstance(layer,torch.nn.BatchNorm1d) and arm in ("transfer","fine_tune"):
                layer.eval()
        if arm=="fine_tune" and epoch==21:
            opt.param_groups[0]["lr"]=.0003
        opt.zero_grad(set_to_none=True)
        loss = objective(model(masked_dropout(x,rand) if arm=="masked" else x),y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        model.eval()
        ev,_ = evaluations(validation,scorer,col)
        history.append({"epoch":epoch,"loss":float(loss.detach()),"val_f1":ev["macro_f1_targets"]})
        rank=(ev["macro_f1_targets"],ev["balanced_accuracy_targets"],ev["coverage"])
        if best is None or rank>best[0]:
            best = rank,{key:v.detach().clone() for key,v in model.state_dict().items()},epoch
            stale=0
        else:
            stale+=1
        if stale>=20 and epoch>=40:
            break
    model.load_state_dict(best[1],strict=True)
    return scorer,best[1],best[2],history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    destination=parser.parse_args().output.resolve()
    if destination!=OUT and destination.parent!=OUT:
        parser.error("--output must be reports/aya_final or a new child directory")
    if any((destination/name).exists() for name in ("posture_metrics.json","posture_dataset_v1.json","experiments.csv",
                                                  "checkpoints/posture_experimental_v1.pt")):
        parser.error("The output contains an existing run")
    torch.set_num_threads(2)
    pose = OperationalPose(json.loads(CONFIG.read_text()))
    rows = list(examples(pose))
    torch.set_num_threads(1)
    training,validation,holdout = (
        [r for r in rows if r["role"]==role] for role in ("train","validation","internal_test"))
    fit_rows = [r for r in training if all(v is not None for v in r["features"])]
    if any({r["target"] for r in part}!={0,1,2} for part in (fit_rows,validation,holdout)):
        raise ValueError("All three classes must be present in every synthetic partition")
    original = ExternalProbe()
    artifacts, results, curves = {},[],[]
    for seed in (2026,2027):
        for arm,col in ARMS.items():
            epoch = None
            if arm=="original":
                def scorer(x):
                    scores = original.probabilities(x)[0]
                    return np.r_[scores[:2],0.,max(scores[2:])]
            elif arm in ("svm","random_forest"):
                scorer=fit(arm,np.stack([r["features"][col] for r in fit_rows]),np.array([r["target"] for r in fit_rows]),seed)
            else:
                scorer,state,epoch,history=neural(arm,fit_rows,validation,seed)
                artifacts[(arm,seed)]=state
                curves.extend({"arm":arm,"seed":seed,**r} for r in history)
            val,_=evaluations(validation,scorer,col)
            results.append({"model":arm,"seed":seed,"epoch":epoch,"validation":val})
    eligible=[r for r in results if (r["model"],r["seed"]) in artifacts]
    selected=max(eligible,key=lambda r:(r["validation"]["macro_f1_targets"],r["validation"]["balanced_accuracy_targets"]))
    arm,seed=selected["model"],selected["seed"]
    model=KeypointMLP(3,inputs=36 if arm=="masked" else 24).eval()
    model.load_state_dict(artifacts[(arm,seed)],strict=True)
    @torch.inference_mode()
    def selected_score(x):
        return model(torch.from_numpy(x.astype(np.float32))[None]).softmax(-1).numpy()[0]
    test,predicted=evaluations(holdout,selected_score,ARMS[arm])
    subsets={str(panel):evaluations([r for r in holdout if r["panel"]==panel],selected_score,ARMS[arm])[0]
             for panel in (False,True)}
    destination.mkdir(exist_ok=True)
    folder=destination/"checkpoints"
    folder.mkdir(exist_ok=True)
    with (folder/"posture_experimental_v1.pt").open("xb") as f:
        torch.save({"schema":"nannycare.posture.experimental.v1","classes":list(TARGETS),
                    "feature":"masked" if arm=="masked" else "original","state":model.state_dict(),
                    "yolo_sha256":pose.digest,"minimum_score":.70,"minimum_margin":.15},f)
    with (destination/"posture_dataset_v1.json").open("x") as f:
        json.dump([{**r,"features":[v.tolist() if v is not None else None for v in r["features"]]} for r in rows],f,allow_nan=False)
    records={"status":"experimental","source":"SMIL controlled static-contact renders",
             "partition_groups":ROLES,"counts":{p:sum(r["role"]==p for r in rows) for p in set(ROLES.values())},
             "experiments":results,"selected":selected,"internal_test":test,"test_subsets":subsets,
             "holdout_predictions":[{"image":r["image"],"target":r["target"],"prediction":p} for r,p in zip(holdout,predicted,strict=True)],
             "checkpoint_sha256":sha256(folder/"posture_experimental_v1.pt"),"real_qualified_labels":0,
             "curves":curves}
    with (destination/"posture_metrics.json").open("x") as f:
        json.dump(records,f,indent=2,allow_nan=False)
    with (destination/"experiments.csv").open("x",newline="") as f:
        writer=csv.writer(f);writer.writerow(("model","seed","epoch","macro_f1_validation","balanced_accuracy_validation","coverage_validation"))
        for r in results:
            v=r["validation"];writer.writerow((r["model"],r["seed"],r["epoch"],v["macro_f1_targets"],v["balanced_accuracy_targets"],v["coverage"]))
    print(json.dumps({k:records[k] for k in ("counts","selected","internal_test","checkpoint_sha256")},allow_nan=False))


if __name__=="__main__":
    main()
