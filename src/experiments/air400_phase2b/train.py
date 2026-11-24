"""Essai contrôlé, estimation de coût puis douze fits indépendants et test différé."""
from __future__ import annotations

import argparse
import copy
import json
import math
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.common import check_disk_space, dataset_root, sha256, write_json
from .data import extract_clip, extract_all, indices_for_groups, validate_fold
from .metrics import per_clip_metrics, group_metrics, macro_summary
from .model import TemporalBaseline, seed_everything
from .protocol import BASE, input_rows, load_protocol


def utc():
    return datetime.now(timezone.utc).isoformat()


def resources(out, config):
    disk = check_disk_space(Path(out), minimum_bytes=config["limits"]["minimum_free_bytes"])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if __import__("sys").platform != "darwin":rss *= 1024
    total = sum(p.stat().st_size for p in Path(out).rglob("*") if p.is_file())
    if rss > config["limits"]["maximum_process_rss_bytes"] or total > config["limits"]["maximum_output_bytes"]:
        raise RuntimeError("Plafond mémoire ou stockage atteint, sans suppression automatique")
    return {"utc":utc(),"peak_rss_bytes":rss,"output_bytes":total,**disk}


def normalize_from_train(targets, indices):
    subset = np.asarray(targets)[np.asarray(indices)]
    return float(subset.mean()), max(float(subset.std()), 1e-6)


def update(model, optimizer, x, y, scale):
    optimizer.zero_grad(set_to_none=True)
    loss = ((model(x)-y)/scale).square().mean()
    if not torch.isfinite(loss):raise ValueError("Perte non finie")
    loss.backward()
    if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise ValueError("Gradient non fini")
    torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
    optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def predict(model, features, indices, batch=128):
    model.eval()
    return np.concatenate([model(features[ids]).cpu().numpy() for ids in (indices[i:i+batch] for i in range(0,len(indices),batch))])


def validation_score(metadata, targets, prediction, indices):
    labels = metadata.iloc[indices].clip_id.to_numpy()
    squared = (prediction-targets[indices])**2
    values = [float(np.sqrt(squared[labels == clip].mean())) for clip in sorted(set(labels))]
    return float(np.mean(values))


def overfit_trial(rows, root, config, out):
    started = time.perf_counter()
    seed_everything(config["seed"],config["torch_threads"])
    train = validate_fold(rows,config["folds"][0])["train"].sort_values("video")
    row = train.iloc[0].to_dict()
    extracted = extract_clip(row,root,config)
    count = config["overfit"]["windows"]
    x = torch.from_numpy(extracted["features"][:count])
    y = torch.from_numpy(extracted["targets"][:count])
    mean,std = normalize_from_train(extracted["targets"],np.arange(count))
    constant_mse = float((y-mean).square().mean())
    model = TemporalBaseline(mean,std,config["model_channels"])
    initial = {name:p.detach().clone() for name,p in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(),lr=config["overfit"]["lr"],weight_decay=0.)
    history = []
    best = float("inf")
    steps = 0
    for step in range(config["overfit"]["max_steps"]+1):
        if step:
            model.train();update(model,optimizer,x,y,std);steps += 1
        if step%25 == 0:
            with torch.no_grad():
                model.eval();mse = float((model(x)-y).square().mean())
            history.append({"step":step,"mse":mse,"ratio_to_constant":mse/constant_mse})
            best = min(best,mse)
            if step and best <= config["overfit"]["required_mse_ratio_to_train_mean"]*constant_mse:break
    changed = any(not torch.equal(initial[name],p.detach()) for name,p in model.named_parameters())
    passed = bool(changed and math.isfinite(best) and best <= config["overfit"]["required_mse_ratio_to_train_mean"]*constant_mse)
    # Débit mesuré sur un batch d'entraînement répété ; aucune donnée de validation/test.
    bx,by = x.repeat(4,1,1),y.repeat(4,1)
    benchmark = time.perf_counter()
    for _ in range(30):model.train();update(model,optimizer,bx,by,std)
    seconds_per_full_batch = (time.perf_counter()-benchmark)/30
    total_train_windows = sum(len(validate_fold(rows,f)["train"])*len(extracted["metadata"]) for f in config["folds"])
    steps_upper = sum(math.ceil(len(validate_fold(rows,f)["train"])*len(extracted["metadata"])/config["batch_size"])*config["epochs"] for f in config["folds"])
    decode_estimate = extracted["seconds"]*len(rows)/config["decode_workers"]*2
    training_estimate = steps_upper*seconds_per_full_batch*2.5
    estimate = {"created_before_full_training_utc":utc(),"overfit_passed":passed,
                "reference_clip":row["video"],"training_only":True,"windows":count,"steps":steps,
                "constant_mse":constant_mse,"best_training_mse":best,"mse_ratio":best/constant_mse,"weights_changed":changed,
                "seconds":time.perf_counter()-started,"seconds_per_batch_16":seconds_per_full_batch,
                "estimated_decode_seconds":decode_estimate,"estimated_train_seconds_upper":training_estimate,
                "estimated_total_minutes":(decode_estimate+training_estimate)/60,
                "estimated_compact_ram_bytes":len(rows)*len(extracted["metadata"])*96*80*4,
                "estimated_output_bytes_upper":32*1024**2,"parameter_count":sum(p.numel() for p in model.parameters()),
                "training_window_presentations_upper":total_train_windows*config["epochs"],"resources":resources(out,config)}
    estimate["cost_accepted"] = bool(passed and estimate["estimated_total_minutes"] <= config["limits"]["maximum_projected_minutes"])
    pd.DataFrame(history).to_csv(out/"overfit_history.csv",index=False)
    write_json(out/"overfit_and_cost_gate.json",estimate)
    print("Surapprentissage et coût :",estimate,flush=True)
    return estimate,{row["video"]:extracted}


def fit_fold(data, rows, fold, config, out):
    fold_id = fold["fold_id"]
    validate_fold(rows,fold)
    checkpoint = out/"checkpoints"/(fold_id+".pt")
    history_file = out/"histories"/(fold_id+".csv")
    seed = config["seed"]+int(fold_id.split("_")[-1])
    seed_everything(seed,config["torch_threads"])
    train_indices = indices_for_groups(data["metadata"],fold["train_groups"])
    val_indices = indices_for_groups(data["metadata"],fold["validation_groups"])
    mean,std = normalize_from_train(data["targets"],train_indices)
    if checkpoint.exists():
        saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
        if saved["protocol_sha256"] != config["protocol_sha256"] or saved["fold"] != fold or not history_file.exists():
            raise ValueError("Checkpoint de reprise non concordant")
        print(f"Reprise sans réentraînement : {fold_id}",flush=True)
        return saved
    features = torch.from_numpy(data["features"])
    targets = torch.from_numpy(data["targets"])
    model = TemporalBaseline(mean,std,config["model_channels"])
    optimizer = torch.optim.AdamW(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    history,best_state,best_score,best_epoch,stale = [],None,float("inf"),None,0
    started = time.perf_counter()
    for epoch in range(1,config["epochs"]+1):
        model.train()
        order = train_indices[torch.randperm(len(train_indices),generator=generator).numpy()]
        loss_sum = 0.
        for i in range(0,len(order),config["batch_size"]):
            ids = order[i:i+config["batch_size"]]
            loss_sum += update(model,optimizer,features[ids],targets[ids],std)*len(ids)
        prediction = predict(model,features,val_indices)
        score = validation_score(data["metadata"],data["targets"],prediction,val_indices)
        history.append({"epoch":epoch,"train_standardized_mse":loss_sum/len(order),
                        "train_raw_rmse":float(np.sqrt(loss_sum/len(order))*std),
                        "validation_clip_macro_rmse":score,"elapsed_s":time.perf_counter()-started})
        if score < best_score-config["minimum_improvement"]:
            best_state = copy.deepcopy(model.state_dict());best_score,best_epoch,stale = score,epoch,0
        else:stale += 1
        resources(out,config)
        print(f"{fold_id} époque {epoch}/{config['epochs']} train RMSE={history[-1]['train_raw_rmse']:.5f} validation={score:.5f}",flush=True)
        if stale >= config["early_stopping_patience"]:break
    saved = {"state_dict":best_state,"target_mean":mean,"target_std":std,"selected_epoch":best_epoch,
             "validation_clip_macro_rmse":best_score,"seed":seed,"fold":fold,"protocol_sha256":config["protocol_sha256"],
             "training_clips":len(validate_fold(rows,fold)["train"]),"validation_clips":len(validate_fold(rows,fold)["validation"]),
             "seconds":time.perf_counter()-started,"training_finished_utc":utc()}
    pd.DataFrame(history).to_csv(history_file,index=False)
    torch.save(saved,checkpoint)
    return saved


def evaluate_all(data, saved_models, config, out):
    if len(saved_models) != 12:raise ValueError("Tous les fits doivent être achevés avant test")
    write_json(out/"training_locked_before_test.json",{"utc":utc(),"protocol_sha256":config["protocol_sha256"],
        "checkpoints":{p.name:sha256(p) for p in sorted((out/"checkpoints").glob("*.pt"))},"fits":len(saved_models)})
    features = torch.from_numpy(data["features"])
    predictions, constants = np.zeros_like(data["targets"]),np.zeros_like(data["targets"])
    counts = np.zeros(len(data["metadata"]),dtype=int)
    inner_metrics = []
    for saved in saved_models:
        fold = saved["fold"]
        ids = indices_for_groups(data["metadata"],fold["test_groups"])
        model = TemporalBaseline(saved["target_mean"],saved["target_std"],config["model_channels"])
        model.load_state_dict(saved["state_dict"])
        p = predict(model,features,ids)
        predictions[ids] += p;constants[ids] += saved["target_mean"];counts[ids] += 1
        temp = np.zeros_like(predictions);temp[ids] = p
        inner_metrics += per_clip_metrics(data["metadata"].iloc[ids],data["targets"],temp,method="temporal_cnn",fold=fold["fold_id"])
    if not np.all(counts == 3):raise ValueError("Chaque fenêtre doit avoir trois prédictions hors groupe")
    predictions /= counts[:,None];constants /= counts[:,None]
    metrics = []
    for method,values in (("temporal_cnn",predictions),("training_mean",constants),("zero",np.zeros_like(predictions))):
        metrics += per_clip_metrics(data["metadata"],data["targets"],values,method=method,fold="outer_group_ensemble")
    groups = group_metrics(metrics)
    pd.DataFrame(metrics).to_csv(out/"metrics_by_clip.csv",index=False)
    pd.DataFrame(groups).to_csv(out/"metrics_by_group.csv",index=False)
    pd.DataFrame(inner_metrics).to_csv(out/"inner_models_test_metrics_descriptive.csv",index=False)
    np.savez_compressed(out/"predictions.npz",prediction=predictions,target=data["targets"],times_s=data["times"],training_mean=constants)
    data["metadata"].to_csv(out/"windows.csv",index=False)
    return macro_summary(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("trial","run"),default="run")
    parser.add_argument("--run-dir",type=Path,default=BASE/"v2")
    args = parser.parse_args()
    out = args.run_dir.resolve()
    if not out.is_relative_to(BASE.resolve()):raise ValueError("Les sorties doivent rester dans reports/air400_phase2b")
    config = load_protocol(out)
    if (out/"run_summary.json").exists():
        print("Expérience terminée ; résultats conservés sans réentraînement.");return
    started = time.perf_counter()
    for name in ("checkpoints","histories"): (out/name).mkdir(exist_ok=True)
    frame,rows = input_rows()
    root = dataset_root("AIR_400")
    seed_everything(config["seed"],config["torch_threads"])
    import cv2
    cv2.setNumThreads(1)
    gate,existing = overfit_trial(rows,root,config,out)
    if not gate["cost_accepted"]:
        write_json(out/"blocked_before_full_training.json",gate)
        raise RuntimeError("Essai ou estimation hors critères : aucun entraînement complet lancé")
    if args.stage == "trial":return
    extraction_start = time.perf_counter()
    data = extract_all(rows,root,config,out,existing)
    extraction_seconds = time.perf_counter()-extraction_start
    data["metadata"].to_csv(out/"windows.csv",index=False)
    write_json(out/"extraction.json",{"seconds":extraction_seconds,"windows":len(data["metadata"]),
        "feature_shape":list(data["features"].shape),"feature_ram_bytes":data["features"].nbytes,
        "resources":resources(out,config),"disk_checks":data["disk_checks"],"compact_cache_on_disk":False})
    saved = []
    for fold in config["folds"]:
        saved.append(fit_fold(data,rows,fold,config,out))
    evaluation_start = time.perf_counter()
    summary = evaluate_all(data,saved,config,out)
    write_json(out/"run_summary.json",{"status":"completed","training_performed":True,"protocol_sha256":config["protocol_sha256"],
        "created_utc":utc(),"fits":len(saved),"local_clips":len(rows),"outer_groups":4,"windows":len(data["metadata"]),
        "metrics":summary,"seconds_total":time.perf_counter()-started,"seconds_extraction":extraction_seconds,
        "seconds_fits":sum(s["seconds"] for s in saved),"seconds_evaluation":time.perf_counter()-evaluation_start,
        "selected_epochs":{s["fold"]["fold_id"]:s["selected_epoch"] for s in saved},
        "respiratory_rate_mae":None,"respiratory_rate_reason":config["respiratory_frequency_metric"],
        "subject_independence_verified":False,"physiological_alignment_verified":False,"resources":resources(out,config)})
    print("Résultats hors groupe :",summary,flush=True)


if __name__ == "__main__":main()
