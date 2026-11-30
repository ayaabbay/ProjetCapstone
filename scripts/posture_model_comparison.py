"""Compare transferred MLP, SVM and Random Forest after group-qualified labels exist."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.mini_pose_train import read_json, save_checkpoint, save_json
from scripts.syrip_posture import CONFIG, PRIVATE, frame_at, mini_source, raster_sha, safe_manifest, validate_manifest
from src.data.common import check_disk_space, sha256
from src.models.external_posture import KeypointMLP, encode, encode_masked, load_original
from src.models.operational_pose import CONFIG as POSE_CONFIG, OperationalPose
from src.models.pose_stream import measured
from src.models.posture import TARGETS, anatomy

CLASSES = (*TARGETS, "unknown")


def group_counts(rows):
    return {label: {field:len({row[field] for row in rows if row["label"]==label})
                    for field in ("infant_id","sequence_id","provenance_id")} for label in CLASSES}


def metrics(reference, predictions, elapsed):
    confusion = np.zeros((4,4), dtype=int)
    for truth, prediction in zip(reference, predictions, strict=True):
        confusion[truth,prediction] += 1
    support = confusion.sum(axis=1)
    correct = confusion.diagonal()
    precision = correct/np.maximum(1,confusion.sum(axis=0))
    recall = correct/np.maximum(1,support)
    f1 = 2*precision*recall/np.maximum(1e-12,precision+recall)
    total = max(1,len(reference))
    return {"classes": CLASSES, "confusion": confusion.tolist(), "accuracy": float(correct.sum()/total),
            "balanced_accuracy_targets": float(recall[:3].mean()), "macro_f1_targets": float(f1[:3].mean()),
            "per_class": {label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
                          for label,p,r,f,s in zip(CLASSES,precision,recall,f1,support,strict=True)},
            "coverage": float(confusion[:,:3].sum()/total),
            "known_coverage": float(confusion[:3,:3].sum()/max(1,support[:3].sum())),
            "unknown_rejection": float(confusion[3,3]/support[3]) if support[3] else None,
            "latency_p50_p95_ms": measured(elapsed)}


def feature_vectors(pose):
    joints = pose["joints"]
    coordinates = [joint["raw_xy"] if joint["raw_xy"] is not None else [0,0] for joint in joints]
    visible = np.array([joint["state"]=="observed" for joint in joints])
    vector = encode(coordinates, visible, guard=True)
    masked = encode_masked(coordinates,visible)
    if vector is None:
        return vector, None, masked
    confidence = [j["score"] if known else 0. for j,known in zip(joints,visible,strict=True)]
    xy = np.asarray(coordinates)
    torso = pose["features"]["torso_scale_px"]
    if torso is None:
        return vector, None, masked
    bilateral = [np.linalg.norm(xy[a]-xy[b])/torso if visible[a] and visible[b] else 0.
                 for a,b in ((5,6),(7,8),(9,10),(11,12),(13,14),(15,16))]
    return vector, np.r_[anatomy(pose),confidence,bilateral], masked


def materialize(rows, pose):
    for row in rows:
        frame = frame_at(Path(row["source"]),row["frame"])
        if raster_sha(frame)!=row["raster_sha256"]:
            raise ValueError("Source changed after qualification")
        pose.interrupt()
        result = pose.process_bgr(frame,0.)
        features = feature_vectors(result)
        source = Path(row["source"])
        yield {
            "sample_id":row.get("sample_id"),"source":str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
            "frame":row["frame"],"source_sha256":row["source_sha256"],"raster_sha256":row["raster_sha256"],
            "role":row["role"],"label":row["label"],"domain":"synthetic" if mini_source(source) else "real",
            **{k:row[k] for k in ("infant_id","sequence_id","provenance_id","scene_id","reviewer","second_reviewer")},
            "coordinates_xy":[j["raw_xy"] for j in result["joints"]],
            "visibility_mask":[j["state"]=="observed" for j in result["joints"]],
            "confidences":[j["score"] for j in result["joints"]],
            **dict(zip(("original","anatomy","masked"),(v.tolist() if v is not None else None for v in features),strict=True)),
        }


def evaluate(examples, scorer, column, threshold, *, perturb=False):
    predictions, latency = [], []
    for sample in examples:
        source = sample[column]
        started = perf_counter()
        if perturb and source is not None:
            source = masked_dropout(torch.as_tensor(source)[None],torch.Generator().manual_seed(20))[0].numpy()
        scores = scorer(source) if source is not None else None
        ranked = np.sort(scores) if scores is not None else None
        selected = 3 if ranked is None or ranked[-1]<threshold or ranked[-1]-ranked[-2]<.15 else int(np.argmax(scores))
        latency.append(1000*(perf_counter()-started))
        predictions.append(selected)
    return metrics([sample[0] for sample in examples], predictions, latency)


def masked_dropout(features, generator):
    """Drop distal observations only, keeping anchors and at least eight observations."""
    augmented = features.clone()
    for row in augmented:
        mask = row[24:]
        available = [i for i in (2,3,4,5,8,9,10,11) if mask[i]>0]
        count = min(max(0,int(mask.sum())-8),len(available))
        order = torch.randperm(len(available),generator=generator)
        for i in order[:count]:
            if torch.rand((),generator=generator)<.3:
                joint = available[int(i)]
                row[2*joint:2*joint+2] = 0
                mask[joint] = 0
    return augmented


def transferred_head(initialized):
    if not initialized:
        return KeypointMLP(3)
    source, _ = load_original()
    model = KeypointMLP(3)
    model.fc_layer[:11].load_state_dict(source.fc_layer[:11].state_dict(), strict=True)
    return model


def train_mlp(arm, model, train, validation, output, seed, threshold):
    column = 3 if arm=="masked" else 1
    x = torch.tensor(np.stack([r[column] for r in train]))
    y = torch.tensor([r[0] for r in train])
    counts = torch.bincount(y,minlength=3).float()
    loss_fn = nn.CrossEntropyLoss(weight=counts.sum()/(3*counts))
    generator = torch.Generator().manual_seed(seed)
    phases = ((11,3e-4),) if arm=="frozen" else ((0,3e-4),) if arm=="masked" else ((11,3e-4),(8,8e-5),(0,3e-5))
    global_epoch = 0
    best = -1.
    for boundary, learning_rate in phases:
        for index, layer in enumerate(model.fc_layer):
            layer.requires_grad_(index>=boundary)
        optimizer = torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],lr=learning_rate)
        stale = 0
        initial_stage_score = -1.
        while stale<5:
            check_disk_space(ROOT, 3*2**30)
            model.train()
            # Preserve checkpoint BatchNorm statistics across small or imbalanced groups.
            for layer in model.fc_layer:
                if isinstance(layer,nn.BatchNorm1d):
                    layer.eval()
            for batch in torch.randperm(len(y),generator=generator).split(32):
                optimizer.zero_grad(set_to_none=True)
                inputs = masked_dropout(x[batch],generator) if arm=="masked" else x[batch]
                loss = loss_fn(model(inputs),y[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
            global_epoch += 1
            model.eval()

            @torch.inference_mode()
            def score(x):
                return model(torch.from_numpy(x)[None]).softmax(-1).numpy()[0]

            result = evaluate(validation,score,column,threshold)
            if arm=="masked":
                result["simulated_missing_points"] = evaluate(validation,score,column,threshold,perturb=True)
            f1 = result["macro_f1_targets"]
            record = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": generator.get_state(),
                      "epoch": global_epoch, "boundary":boundary, "metrics":result, "classes": TARGETS}
            save_checkpoint(output/"last.pt",record)
            if f1>best:
                best = f1
                save_checkpoint(output/"best.pt",record)
            if f1>initial_stage_score+.002:
                initial_stage_score, stale = f1, 0
            else:
                stale += 1
            print(json.dumps({"arm":arm,"epoch":global_epoch,"boundary":boundary,"metrics":result}),flush=True)
    return torch.load(output/"best.pt",map_location="cpu",weights_only=True)["metrics"]


def compare(manifest, output, dataset_output=None):
    cfg = read_json(CONFIG)
    manifest = safe_manifest(manifest) if manifest else None
    source = read_json(manifest) if manifest and manifest.exists() else []
    train, validation, info = validate_manifest(source,cfg)
    groups = {key: group_counts(value) for key,value in (("train",train),("validation",validation))}
    ready = info["ready"] and all(min(count[label].values())>=2 for count in groups.values() for label in TARGETS)
    counts = {role:{label:count.get(label,0) for label in CLASSES} for role,count in info["counts"].items()}
    print(json.dumps({"labels":counts,"independent_groups_per_class":groups,
                      "qualified_rows":len(train)+len(validation),"ready":ready}),flush=True)
    if output is None and dataset_output is None:
        return
    if not train and not validation:
        raise ValueError("No doubly reviewed, provenance-qualified observations")
    if output is not None and not ready:
        raise ValueError("Comparison requires qualified observations of each class across independent provenance groups")
    pose = OperationalPose(read_json(POSE_CONFIG))
    records = list(materialize(train+validation,pose))
    payload = {"schema":"nannycare.posture_dataset.v1","yolo_sha256":pose.digest,"resolution":pose.policy["resolution"],
               "label_manifest_sha256":sha256(manifest),"records":records}
    if dataset_output is not None:
        path = safe_manifest(dataset_output)
        with path.open("x",encoding="utf-8") as handle:
            json.dump(payload,handle,allow_nan=False)
        print(f"Dataset exporté · {len(records)} observations · {path}",flush=True)
    if output is None:
        return
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    import joblib

    seed = cfg["seed"]
    threshold = cfg["minimum_confidence"]
    def example(row):
        return (CLASSES.index(row["label"]),*(np.asarray(row[k],dtype=np.float32) if row[k] is not None else None
                       for k in ("original","anatomy","masked")))
    fit = [example(r) for r in records if r["role"]=="train" and r["label"] in TARGETS and
           all(r[k] is not None for k in ("original","anatomy","masked"))]
    dev = [example(r) for r in records if r["role"]=="validation"]
    if {r[0] for r in fit}!={0,1,2} or {r[0] for r in dev if r[1] is not None and r[0]<3}!={0,1,2}:
        raise ValueError("At least one target class has no usable YOLO inputs")
    check_disk_space(ROOT, 3*2**30)
    output.mkdir(exist_ok=False)
    save_json(output/"dataset.json",payload)
    outcomes = {}
    for arm in ("frozen","progressive","random","masked"):
        torch.manual_seed(seed)
        directory = output/arm
        directory.mkdir()
        model = KeypointMLP(3,inputs=36) if arm=="masked" else transferred_head(arm!="random")
        outcomes[arm] = train_mlp(arm, model,fit,dev,directory,seed,threshold)

    x, y = np.stack([r[2] for r in fit]), [r[0] for r in fit]
    svm = make_pipeline(StandardScaler(),SVC(class_weight="balanced",decision_function_shape="ovr")).fit(x,y)
    forest = RandomForestClassifier(n_estimators=cfg["rf_estimators"],class_weight="balanced_subsample",
                                    random_state=seed,n_jobs=1).fit(x,y)

    def margin_scores(x):
        margin = svm.decision_function(x[None])[0]
        values = np.exp(margin-margin.max())
        return values/values.sum()

    outcomes["svm"] = evaluate(dev,margin_scores,2,threshold)
    outcomes["random_forest"] = evaluate(dev,lambda x:forest.predict_proba(x[None])[0],2,threshold)
    joblib.dump(svm,output/"svm.joblib")
    joblib.dump(forest,output/"random-forest.joblib")
    save_json(output/"metrics.json",outcomes)
    print(json.dumps({"score_scope":"uncalibrated; SVM uses margin scores","results":outcomes}),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--train-run",help="Name for a new comparison run; without it only print readiness.")
    parser.add_argument("--dataset-output",type=Path,help="Export YOLO features for qualified observations.")
    args = parser.parse_args()
    if args.train_run and (not args.train_run.isascii() or not args.train_run.replace("-","").isalnum()
                           or not args.manifest):
        parser.error("Provide a qualified manifest and a new run name")
    compare(args.manifest, PRIVATE/args.train_run if args.train_run else None, args.dataset_output)
