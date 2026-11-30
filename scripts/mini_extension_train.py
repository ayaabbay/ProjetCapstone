"""Staged RGB-only continuation with added MINI-RGBD sequence groups."""

import argparse
import csv
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import cv2
import numpy as np
import torch

from scripts.mini_archive_recover import TARGET, GROUPS, KIND, wanted_files
from scripts.mini_pose_continue import evaluate, temporal_order, validate_candidate, inference_timing
from scripts.mini_pose_train import (
    guard, load_checkpoint, load_config, loader, loss_for, model_from, read_json, rss_mib,
    save_checkpoint, save_json, signature,
)
from scripts.mini_pose_evaluate import extremes
from scripts.mini_pose_opt_summary import curves
from src.data.common import sha256
from src.data.mini_pose import MiniPoseDataset, sample_from_rgb
from src.data.syrip_release import verified_bytes

RUNS = ROOT / "runs/finetuning"
OUTPUT = RUNS/"mini-extension-v1-fit"
DONOR = RUNS/"mini-fit-v1/best.pt"
STAGES = [(1,19,2.5e-5,0.), (1,14,2.0e-5,6e-6), (4,0,1.5e-5,3e-6)]


def selection_key(row):
    return (row["gates"]["qualifies"], row["metrics"]["all_25"]["pck_px"]["10"])


def qualified_rows():
    index=TARGET/"qualified.csv"
    qualification=read_json(TARGET/"qualification.json")
    if sha256(index)!=qualification["manifest_sha256"]:
        raise ValueError("Changed qualification manifest")
    with index.open() as f:
        rows=list(csv.DictReader(f))
    expected=wanted_files()
    for row in rows:
        seq,frame=row["sequence"],row["frame_id"]
        if (GROUPS.get(seq)!=row["role"] or row["group_id"]!=f"MINI:{seq}"
                or row["sample_id"]!=f"MINI:{seq}:{frame}"):
            raise ValueError("Unexpected extension role")
        for modality,pattern in KIND.items():
            name=f"MINI-RGBD_web/{seq}/{modality}/{pattern.format(frame=frame)}"
            if row[modality]!=name or name not in expected:
                raise ValueError("Unexpected extension release path")
    if (not qualification["source_scope_complete"] or len(rows)!=sum(qualification["frames"].values())
            or len(rows)!=len({r["sample_id"] for r in rows})):
        raise ValueError("Wrong extension membership")
    return rows,qualification


class ExtensionView:
    def __init__(self, rows, cfg, role):
        self.rows=[r for r in rows if r["role"]==role]
        self.cfg=cfg
        self.epoch=0
        self.augment=role=="train"

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def read_frame(row):
        image,joints=(verified_bytes(TARGET,row[k],row[f"{k}_sha256"]) for k in ("rgb","joints_2Ddep"))
        rgb=cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)[...,::-1].copy()
        points=np.loadtxt(joints.decode().splitlines())[:,:2]
        return rgb,points

    def __getitem__(self,index):
        row=self.rows[index]
        rgb,points=self.read_frame(row)
        rng=np.random.default_rng(np.random.SeedSequence([self.cfg["seed"],self.epoch,index,102]))
        return {**sample_from_rgb(rgb,points,self.cfg["size_hw"],
                                  policy=self.cfg["augmentation"] if self.augment else None,rng=rng),
                "id":row["sample_id"]}


def run(resume,preflight):
    cfg=load_config()
    rows,qualification=qualified_rows()
    old=MiniPoseDataset("train",cfg,augment=True)
    added=ExtensionView(rows,cfg,"train")
    dataset=torch.utils.data.ConcatDataset((old,added))
    val=MiniPoseDataset("validation",cfg)
    future=ExtensionView(rows,cfg,"validation_new_synthetic")
    if (len(dataset)!=qualification["train_total"] or len(val)!=1000
            or len(future)!=qualification["validation_new_synthetic"] or not len(added) or not len(future)):
        raise ValueError("Unexpected synthetic development split sizes")
    model=model_from(cfg)
    best_reference=load_checkpoint(DONOR)
    paired_reference=load_checkpoint(DONOR.with_name("best_resume.pt"))
    if any(not torch.equal(parameter,paired_reference["model"][key]) for key,parameter in best_reference["model"].items()):
        raise ValueError("Donor provenance mismatch")
    model.load_state_dict(best_reference["model"])
    decoder="historical_local3"
    start=time.monotonic()
    check=lambda:guard(cfg,start,0,float("inf"))
    batch=next(iter(loader(added,cfg["batch_size"])))
    active=model.stage(0)
    loss=loss_for(model,batch,cfg)
    gradients=torch.autograd.grad(loss,active)
    if not all(g.isfinite().all() for g in gradients):
        raise ValueError("Nonfinite extension preflight")
    print("MINI extension preflight",len(dataset),len(val),len(future),float(loss.detach()),flush=True)
    if preflight:
        return
    fingerprint={"source":sha256(DONOR),"qualified":qualification["manifest_sha256"],
                 "scripts":signature(cfg),"runner":sha256(Path(__file__).resolve())}
    reference_model={k:v.clone() for k,v in model.state_dict().items()}
    _,_,baseline,baseline_hits=evaluate(model,val,cfg,decoder,check)
    optimizer=torch.optim.AdamW([{"params":list(model.lateral.parameters())+list(model.head.parameters()),"lr":STAGES[0][2]},
                                  {"params":list(model.backbone.parameters()),"lr":0.}],
                                 weight_decay=cfg["weight_decay"])
    plan=[(boundary,h_lr,b_lr) for n,boundary,h_lr,b_lr in STAGES for _ in range(n)]
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda i:.4+.6*(1+math.cos(math.pi*i/len(plan)))/2)
    record={"signature":fingerprint,"status":"running","reference":baseline,"history":[],"best":None,
            "partition_sizes":{"train":len(dataset),"development":len(val),"synthetic_holdout":len(future)},"updates":0}
    if not resume:
        OUTPUT.mkdir()
        save_checkpoint(OUTPUT/"last.pt",{"record":record,"model":model.state_dict(),
                                          "optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),
                                          "rng":torch.get_rng_state()})
        save_json(OUTPUT/"run.json",record)
    else:
        state=load_checkpoint(OUTPUT/"last.pt")
        record=state["record"]
        if record["signature"]!=fingerprint or record["status"] not in {"running","complete","early_stopped"}:
            raise ValueError("Cannot resume this epoch state")
        if record["status"]!="running" and (OUTPUT/"synthetic_holdout.json").exists():
            raise ValueError("Extension training and evaluation already complete")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
    options=read_json(ROOT/"configs/mini_rgbd/optimization.json")["control"]
    order=temporal_order(val.rows)
    first_epoch = len(record["history"])+1 if record["status"]=="running" else len(plan)+1
    for epoch in range(first_epoch,len(plan)+1):
        boundary,h_lr,b_lr=plan[epoch-1]
        scale=.4+.6*(1+math.cos(math.pi*(epoch-1)/len(plan)))/2
        for group,rate in zip(optimizer.param_groups,(h_lr,b_lr),strict=True):
            group["lr"]=scale*rate
        old.epoch=added.epoch=epoch
        active=model.stage(boundary)
        state={k:v.clone() for k,v in model.named_buffers() if k.endswith(("running_mean","running_var","num_batches_tracked"))}
        losses, norms = [],[]
        for batch in loader(dataset,cfg["batch_size"],cfg["seed"]+epoch):
            check()
            optimizer.zero_grad(set_to_none=True)
            loss=loss_for(model,batch,cfg)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(active,cfg["clip_grad_l2"],error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            norms.append(float(norm))
            if len(losses)%200==0:
                print(epoch,len(losses),"loss",float(np.mean(losses[-200:])),flush=True)
        if not all(torch.equal(state[k],v) for k,v in model.named_buffers() if k in state):
            raise ValueError("BatchNorm changed")
        _,_,metrics,hit=evaluate(model,val,cfg,decoder,check)
        gates=validate_candidate(metrics,hit,baseline,baseline_hits,options,order)
        record["updates"]+=len(losses)
        row={"epoch":epoch,"train_loss":float(np.mean(losses)),"metrics":metrics,"gates":gates,
             "maximum_gradient":max(norms),"updates":record["updates"],"rss_mib":rss_mib(),"seconds":time.monotonic()-start}
        record["history"].append(row)
        if record["best"] is None or selection_key(row)>selection_key(record["best"]):
            record["best"]=row
            save_checkpoint(OUTPUT/"best.pt",{"epoch":epoch,"model":model.state_dict()})
        scheduler.step()
        if epoch==len(plan) or (epoch>=5 and epoch-record["best"]["epoch"]>=3):
            record["status"]="complete" if epoch==len(plan) else "early_stopped"
        save_checkpoint(OUTPUT/"last.pt",{"record":record,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                                          "scheduler":scheduler.state_dict(),"rng":torch.get_rng_state()})
        save_json(OUTPUT/"run.json",record)
        print("MINI extension",epoch,metrics["all_25"]["pck_px"],gates,flush=True)
        if record["status"]!="running":
            break
    # Independent synthetic sequence 12 is read only after checkpoint selection is frozen.
    chosen = load_checkpoint(OUTPUT/"best.pt")
    if chosen["epoch"] != record["best"]["epoch"]:
        raise ValueError("Selected checkpoint and recorded epoch differ")
    model.load_state_dict(reference_model)
    _,_,reference,reference_hits=evaluate(model,future,cfg,decoder,check)
    model.load_state_dict(chosen["model"])
    pred,fields,score,holdout_hit=evaluate(model,future,cfg,decoder,check)
    holdout_gates=validate_candidate(score,holdout_hit,reference,reference_hits,options,temporal_order(future.rows))
    result={"reference":reference,"best":score,"epoch":chosen["epoch"],
            "qualified_on_both_synthetic_splits":bool(record["best"]["gates"]["qualifies"] and holdout_gates["qualifies"]),
            "development_gates":record["best"]["gates"],"holdout_gates":holdout_gates,
            "examples":extremes(OUTPUT,future,pred,fields,frame_reader=future.read_frame),
            "inference":inference_timing(model,val,cfg,decoder,check)}
    curves(OUTPUT,record)
    save_json(OUTPUT/"synthetic_holdout.json",result)
    print("MINI synthetic holdout",result["qualified_on_both_synthetic_splits"],holdout_gates,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--authorize-training",action="store_true")
    args=parser.parse_args()
    if not (args.preflight or args.authorize_training):
        parser.error("Use --authorize-training to make optimizer updates")
    run(args.resume,args.preflight)
