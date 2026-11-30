"""Small grouped classification pilot on controlled SMIL renders only."""

from collections import Counter
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts.posture_model_comparison import feature_vectors, masked_dropout, metrics, transferred_head
from src.models.external_posture import KeypointMLP
from src.models.operational_pose import CONFIG, OperationalPose
from src.models.posture import TARGETS

OUT = ROOT/"reports/aya_final"
RENDER = ROOT/"runs/finetuning/syrip-posture/smil-support-v2"
ARMS = {"transfer":0,"scratch":0,"masked":2,"svm":1,"random_forest":1}


def samples():
    policy = OperationalPose(json.loads(CONFIG.read_text()))
    data = json.loads((RENDER/"geometry.json").read_text())
    for row in data["examples"]:
        if row["kind"]!="synthetic_controlled_prototype" or row["qualified_for_training"]:
            raise ValueError("Unexpected input scope")
        for view in row["views"]:
            if Path(view["rgb"]).name!=view["rgb"]:
                raise ValueError("Unsafe local rendering path")
            image = cv2.imread(str(RENDER/view["rgb"]))
            if image is None:
                raise ValueError("Missing controlled render")
            policy.interrupt()
            pose = policy.process_bgr(image,0.)
            yield (view["rgb"],row["source_group"],TARGETS.index("lateral" if row["posture"].endswith("lateral")
                                                               else row["posture"]), feature_vectors(pose))


def fit(arm,x,y,seed):
    if arm=="svm":
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        model = make_pipeline(StandardScaler(), SVC(C=1.,decision_function_shape="ovr",class_weight="balanced")).fit(x,y)
        def score(item):
            margin = model.decision_function(item[None])[0]
            values = np.exp(margin-margin.max())
            return values/values.sum()
        return score
    if arm=="random_forest":
        from sklearn.ensemble import RandomForestClassifier
        forest = RandomForestClassifier(n_estimators=120,class_weight="balanced",random_state=seed,n_jobs=1).fit(x,y)
        return lambda item: forest.predict_proba(item[None])[0]
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = KeypointMLP(3,inputs=36) if arm=="masked" else transferred_head(arm=="transfer")
    x,y = torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(y)
    counts = torch.bincount(y,minlength=3).float()
    objective = nn.CrossEntropyLoss(weight=counts.sum()/(3*counts))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001 if arm=="transfer" else .002)
    for epoch in range(60):
        model.train()
        if arm=="transfer":
            for i,layer in enumerate(model.fc_layer):
                layer.requires_grad_(i==11 or epoch>=20)
                if isinstance(layer,nn.BatchNorm1d):
                    layer.eval()
        batch = masked_dropout(x,generator) if arm=="masked" else x
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(batch),y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    model.eval()
    @torch.inference_mode()
    def score(item):
        return model(torch.as_tensor(item,dtype=torch.float32)[None]).softmax(-1).numpy()[0]
    return score


def summarize(collection):
    result = {}
    for arm in ARMS:
        rows = [r for r in collection if r["model"]==arm]
        for condition in ("all","open","panel_tilted"):
            subset = [r for r in rows if condition=="all" or condition==r["condition"]]
            k = f"{arm}:{condition}"
            truth = [r["target"] for r in subset]
            durations = [r["score_ms"] for r in subset]
            result[k] = {"argmax":metrics(truth,[r["argmax"] for r in subset],durations),
                         "selective":metrics(truth,[r["selected"] for r in subset],durations)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=2026)
    parser.add_argument("--output-stem",default="smil_pilot")
    args = parser.parse_args()
    if not args.output_stem.replace("_","").isalnum():
        raise ValueError("Use an alphanumeric output stem with optional underscores")
    torch.set_num_threads(2)
    candidates = list(samples())
    torch.set_num_threads(1)
    groups = sorted({r[1] for r in candidates})
    collection = []
    for group in groups:
        train = [r for r in candidates if r[1]!=group and all(v is not None for v in r[3])]
        validation = [r for r in candidates if r[1]==group]
        if len({r[2] for r in train})!=3:
            raise ValueError(f"Held group {group} removes a training class")
        for arm,col in ARMS.items():
            score = fit(arm,np.stack([r[3][col] for r in train]),np.array([r[2] for r in train]),args.seed)
            for name,_,target,features in validation:
                started = perf_counter()
                scores = score(features[col]) if features[col] is not None else None
                latency = 1000*(perf_counter()-started)
                if scores is None:
                    selected = strongest = 3
                else:
                    strongest = int(scores.argmax())
                    ranked = np.sort(scores)
                    selected = strongest if ranked[-1]>=.70 and ranked[-1]-ranked[-2]>=.15 else 3
                collection.append({"model":arm,"render":name,"holdout_group":group,"target":target,
                                   "condition":"panel_tilted" if name.endswith("-1.jpg") else "open",
                                   "argmax":strongest,"selected":selected,"score_ms":latency})
    with (OUT/f"{args.output_stem}_predictions.csv").open("x",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(collection[0]))
        writer.writeheader()
        writer.writerows(collection)
    report = {"scope":"technical controlled synthetic prototypes only; original motion-sequence holdout",
              "renders":len(candidates),"groups":groups,"target_counts":dict(Counter(TARGETS[r[2]] for r in candidates)),
              "runtime_scikit":__import__("sklearn").__version__,"train_epochs":60,"seed":args.seed,
              "qualification":"no posture model promoted; no real independent validation",
              "thresholds":{"minimum_score":.70,"minimum_margin":.15},"metrics":summarize(collection)}
    with (OUT/f"{args.output_stem}.json").open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    print(json.dumps({k:{m:{"macro_f1":v[m]["macro_f1_targets"],"coverage":v[m]["coverage"]} for m in v}
                      for k,v in report["metrics"].items() if k.endswith(":all")},allow_nan=False))


if __name__=="__main__":
    main()
