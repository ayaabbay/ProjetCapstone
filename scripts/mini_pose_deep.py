"""Test low-rate, fully unfrozen MobileNetV2 continuation on MINI-RGBD."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.mini_pose_continue import evaluate, inference_timing, validate_candidate, temporal_order
from scripts.mini_pose_evaluate import extremes
from scripts.mini_pose_train import (
    guard, load_checkpoint, load_config, loader, loss_for, model_from, read_json, rss_mib, run_path,
    save_checkpoint, save_json, signature,
)
from src.data.common import sha256
from src.data.mini_pose import MiniPoseDataset

PLAN = ROOT / "configs/mini_rgbd/deep_pose.json"
OPTIMIZATION = ROOT / "configs/mini_rgbd/optimization.json"


def finalize(model, validation, cfg, plan, check, output, record):
    if sha256(output / "best.pt") != record["best_sha256"]:
        raise ValueError("MINI best checkpoint changed")
    model.load_state_dict(load_checkpoint(output / "best.pt")["model"])
    predictions, fields, metrics, _ = evaluate(model, validation, cfg, plan["decoder"], check)
    if metrics != record["best"]["metrics"]:
        raise ValueError("MINI best checkpoint metrics could not be reproduced")
    from scripts.mini_pose_opt_summary import curves
    curves(output, record)
    save_json(output / "evaluation.json", {"metrics": metrics, "examples": extremes(output, validation, predictions, fields),
                                          "inference": inference_timing(model, validation, cfg, plan["decoder"], check),
                                          "free_bytes": check(), "peak_rss_mib": rss_mib()})


def run(resume, preflight, evaluation_only):
    cfg, plan = load_config(), read_json(PLAN)
    model = model_from(cfg)
    source = ROOT / plan["source"]
    if sha256(source) != plan["source_sha256"]:
        raise ValueError("MINI continuation SHA-256 mismatch")
    original = load_checkpoint(source)
    provenance = {**signature(cfg), "initialization": sha256(source), "plan": sha256(PLAN),
                  "continuation": sha256(Path(__file__))}
    if original["signature"] != signature(cfg):
        raise ValueError("MINI continuation provenance mismatch")
    model.load_state_dict(original["model"])
    start = monotonic()
    check = lambda: guard(cfg, start, 0., float("inf"))
    train, validation = MiniPoseDataset("train", cfg, augment=True), MiniPoseDataset("validation", cfg)
    output = run_path("mini-deep-v1-full-backbone")
    if evaluation_only:
        record = read_json(output / "run.json")
        if record["provenance"] != provenance or record["status"] not in {"complete", "early_stopped"}:
            raise ValueError("A matching completed run is required")
        finalize(model, validation, cfg, plan, check, output, record)
        return
    order = temporal_order(validation.rows)
    active = model.stage(plan["first_backbone_block"])
    stable = {k: v.clone() for k, v in model.named_buffers()
              if k.endswith(("running_mean", "running_var", "num_batches_tracked"))}
    data = next(iter(loader(train, cfg["batch_size"], cfg["seed"])))
    loss = loss_for(model, data, cfg)
    gradients = torch.autograd.grad(loss, active)
    if not all(g.isfinite().all() for g in gradients) or not any(torch.count_nonzero(g) for g in gradients):
        raise ValueError("MINI full-backbone preflight failed")
    trainable = sum(p.numel() for p in active)
    print("MINI, prévol dégel complet", {"train": len(train), "validation": len(validation),
          "loss": float(loss.detach()), "trainable": trainable, "updates": 0}, flush=True)
    if preflight:
        return

    _, _, reference, reference_hits = evaluate(model, validation, cfg, plan["decoder"], check)
    indices = defaultdict(list)
    for index, row in enumerate(train.rows):
        indices[row["sequence"]].append(index)
    train_metric_rows = [i for sequence in sorted(indices) for i in
                         np.asarray(indices[sequence])[np.linspace(0, len(indices[sequence]) - 1, 24, dtype=int)]]
    train_probe = MiniPoseDataset("train", cfg, indices=train_metric_rows)
    options = read_json(OPTIMIZATION)["control"]
    optimizer = torch.optim.AdamW([{"params": list(model.lateral.parameters()) + list(model.head.parameters()),
                                   "lr": plan["head_lr"]},
                                  {"params": list(model.backbone.parameters()), "lr": plan["backbone_lr"]}],
                                  weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=plan["epochs"], eta_min=1e-6)
    record = {"status": "running", "plan": plan, "configuration": cfg, "provenance": provenance,
              "reference": reference, "trainable": trainable, "history": [], "updates": 0, "best": None}
    peak, stale, epoch = reference["all_25"]["pck_px"]["10"], 0, 0
    if resume:
        state = load_checkpoint(output / "last.pt")
        record = state["record"]
        if record["provenance"] != provenance or record["status"] != "running" or record["reference"] != reference:
            raise ValueError("Cannot resume MINI from this state")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        epoch, peak, stale = state["epoch"], state["peak"], state["stale"]
    else:
        output.mkdir()
        save_json(output / "run.json", record)
    while epoch < plan["epochs"] and stale < plan["patience"]:
        epoch += 1
        torch.manual_seed(cfg["seed"] + epoch)
        active = model.stage(plan["first_backbone_block"])
        train.epoch = epoch + original["epoch"]
        losses, norms = [], []
        for batch in loader(train, cfg["batch_size"], cfg["seed"] + train.epoch):
            check()
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model, batch, cfg)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(active, cfg["clip_grad_l2"], error_if_nonfinite=True)
            optimizer.step()
            if not all(p.isfinite().all() for p in active):
                raise ValueError("Nonfinite MINI parameters")
            losses.append(float(loss.detach()))
            norms.append(float(norm))
            if len(losses) % 100 == 0:
                print("MINI progression", epoch, len(losses), float(np.mean(losses[-100:])), flush=True)
        if not all(torch.equal(stable[key], value) for key, value in model.named_buffers() if key in stable):
            raise ValueError("MINI BatchNorm running statistics changed")
        predictions, fields, metrics, hit = evaluate(model, validation, cfg, plan["decoder"], check)
        _, _, training, _ = evaluate(model, train_probe, cfg, plan["decoder"], check)
        gates = validate_candidate(metrics, hit, reference, reference_hits, options, order)
        score = metrics["all_25"]["pck_px"]["10"]
        stale = stale + 1 if score < peak + plan["minimum_improvement_pck10"] else 0
        if stale == 0:
            peak = score
        record["updates"] += len(losses)
        item = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_loss": metrics["loss"],
                "metrics": metrics, "gates": gates, "train_fixed_144_frame_probe": training["all_25"],
                "gradient_l2_mean": float(np.mean(norms)),
                "gradient_l2_max": max(norms), "learning_rates": [g["lr"] for g in optimizer.param_groups],
                "changed_parameter_tensors": sum(not torch.equal(p, original["model"][key])
                                                 for key, p in model.named_parameters()),
                "optimizer_updates": len(losses), "elapsed_s": monotonic() - start, "peak_rss_mib": rss_mib()}
        record["history"].append(item)
        if record["best"] is None or score > record["best"]["metrics"]["all_25"]["pck_px"]["10"]:
            save_checkpoint(output / "best.pt", {"model": model.state_dict(), "epoch": epoch})
            record["best"] = item
            record["best_sha256"] = sha256(output / "best.pt")
        scheduler.step()
        record["status"] = "early_stopped" if stale >= plan["patience"] else "complete" if epoch == plan["epochs"] else "running"
        save_checkpoint(output / "last.pt", {"record": record, "epoch": epoch, "peak": peak, "stale": stale,
                                            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                            "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state()})
        save_json(output / "run.json", record)
        print("MINI époque", epoch, json.dumps({"pck10": score, "loss": item["train_loss"], "gates": gates}), flush=True)
    finalize(model, validation, cfg, plan, check, output, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume", action="store_true")
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--evaluate", action="store_true")
    parser.add_argument("--authorize-training", action="store_true")
    args = parser.parse_args()
    if not args.authorize_training and not (args.preflight or args.evaluate):
        parser.error("Explicit --authorize-training is required before any optimizer update")
    run(args.resume, args.preflight, args.evaluate)
