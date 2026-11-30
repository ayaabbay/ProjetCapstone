"""Run matching staged, resumable SyRIP trials on the released development cohort."""

import argparse
import math
from pathlib import Path
import random
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from scripts.syrip_professional import COCO, data_validation, full_evaluation, primary, publish_copy, read_json, require
from scripts.syrip_progressive import (
    architecture, assert_norm_unchanged, audited_views, batchnorm_state, inputs, optimizer_groups,
    promotes, set_stage, technical_probe,
)
from scripts.syrip_train import forward_loss, save_record, save_weights
from src.data.common import check_disk_space, sha256
from src.data.syrip_finetuning import MINIMUM_SPACE, RUNS, load_model, run_directory
from src.data.syrip_yolo import batch_loader, csv_rows

PLAN = ROOT / "configs/yolo_syrip/deep_pose.json"
AUDIT = RUNS / "pose-deep-v1-audit"
HISTORICAL = RUNS / "syrip-aya-phase1-fit/best.pt"


def sets(cfg, audit_plan):
    train, validation = audited_views(audit_plan, cfg)
    report = read_json(AUDIT / "syrip.json")
    released = report["released"]
    require(released["train"] == len(train) and released["validation"] == len(validation)
            and not any(released["known_intersections"].values()) and not released["near_candidates"],
            "Inventory comparison has unresolved cross-split matches")
    inventory = {row["path"]: row for row in csv_rows(AUDIT / "syrip_inventory.csv")}
    for dataset in (train, validation):
        for row in dataset.rows:
            entry = inventory[row["image"]]
            require(entry["tier"] == "A" and entry["role"] == row["role"]
                    and entry["sha256"] == row["source_sha256"]
                    and entry["derived_label_sha256"] == row["label_sha256"],
                    "Development sample differs from the released inventory")
    return train, validation


def disk_guard():
    return check_disk_space(ROOT, MINIMUM_SPACE + 512 * 2**20)["free_bytes"]


def mean_loss(net, loader):
    with torch.no_grad():
        values = [(float(forward_loss(net, batch)[0]), len(batch["image"])) for batch in loader]
    return sum(v * n for v, n in values) / sum(n for _, n in values)


def train_run(name, initialization, resume, *, plan_path=None, initial_checkpoint=None,
              views=None, augment=None, loss_fn=forward_loss, validation_fn=full_evaluation,
              selection_fn=None, code_paths=()):
    started = time.monotonic()
    plan_path = plan_path or PLAN
    plan = read_json(plan_path)
    audit_plan, cfg, provenance = inputs()
    cfg.update({key: plan[key] for key in ("image_size", "batch_size", "seed", "threads")})
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    train, validation = (views or sets)(cfg, audit_plan)
    source = initial_checkpoint or (COCO if initialization == "coco" else HISTORICAL)
    provenance["sources"].update({str(p.relative_to(ROOT)): sha256(p) for p in
                                  (Path(__file__), plan_path, AUDIT / "syrip_inventory.csv", source, *code_paths)})
    provenance["augmentation"] = augment is not None
    output = RUNS / name if resume else run_directory(name)
    runtime = output / ".runtime"
    state_path = output / "resume.pt"
    model, digest = load_model(source, cfg, baseline=initialization == "coco", runtime_dir=runtime)
    net = architecture(model, cfg)
    bn = batchnorm_state(net)
    initial = {key: value.detach().clone() for key, value in net.named_parameters()}
    optimizer = torch.optim.AdamW(optimizer_groups(net, plan["stages"]), weight_decay=plan["weight_decay"])
    epochs = sum(stage["epochs"] for stage in plan["stages"])
    # Record a global cosine factor separately from the stage-specific base rates.
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: 0.2 + 0.8 * (1 + math.cos(math.pi * e / epochs)) / 2)
    record = {"status": "running", "config": cfg, "plan": plan, "provenance": provenance, "initialization": initialization,
              "source": str(source.relative_to(ROOT)), "source_sha256": digest, "history": [], "updates": 0,
              "checkpoints": {}, "train": len(train), "validation": len(validation), "selected": None}
    stale, progress_ap = 0, None
    if resume:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        record = state["record"]
        require(record["provenance"] == provenance and record["initialization"] == initialization,
                "Resume provenance mismatch")
        require(record["status"] == "running", "Resume is restricted to unfinished training")
        net.load_state_dict(state["network"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        stale, progress_ap = state["stale"], state["progress_ap"]
    else:
        save_record(output / "run.json", record)
        report = (data_validation(train, validation, cfg) if views is None else
                  {dataset.rows[0]["role"]: len(dataset) for dataset in (train, validation)})
        _, probes = technical_probe(model, train, validation, cfg, plan, disk_guard)
        net = architecture(model, cfg)
        save_record(output / "preflight.json", {"data": report, "probes": probes, "optimizer_updates": 0})

    reference = {}
    for label, path in (("coco", COCO), ("historical", HISTORICAL)):
        target = output / f"baseline-{label}.json"
        if resume:
            reference[label] = read_json(target)
        else:
            prediction, _ = load_model(path, cfg, baseline=label == "coco", runtime_dir=runtime)
            reference[label] = full_evaluation(prediction, validation, cfg, disk_guard)
            save_record(target, reference[label])
            print(label, primary(reference[label]), flush=True)

    train_eval = batch_loader(train, batch_size=cfg["batch_size"])
    val_eval = batch_loader(validation, batch_size=cfg["batch_size"])
    completed = len(record["history"])
    epoch = 0
    best = max((item.get("selection_score", item["pose_ap"]) for item in record["history"]), default=-1)
    lowest_free = disk_guard()
    try:
        for index, stage in enumerate(plan["stages"]):
            for stage_epoch in range(1, stage["epochs"] + 1):
                epoch += 1
                if epoch <= completed:
                    continue
                random.seed(plan["seed"] + epoch)
                np.random.seed(plan["seed"] + epoch)
                torch.manual_seed(plan["seed"] + epoch)
                training = augment(train, epoch, plan["seed"]) if augment else train
                loader = batch_loader(training, batch_size=cfg["batch_size"], seed=plan["seed"] + epoch, shuffle=True)
                active = set_stage(net, stage)
                frozen = {name: p.detach().clone() for name, p in net.named_parameters() if not p.requires_grad}
                losses, gradients = [], []
                for batch in loader:
                    lowest_free = min(lowest_free, disk_guard())
                    for group in optimizer.param_groups:
                        progress = min(1, (record["updates"] + 1) / plan["warmup_updates"])
                        factor = 0.2 + 0.8 * (1 + math.cos(math.pi * schedule.last_epoch / epochs)) / 2
                        group["lr"] = group["stage_lrs"][index] * factor * (0.1 + 0.9 * progress)
                    optimizer.zero_grad(set_to_none=True)
                    loss, _ = loss_fn(net, batch)
                    loss.backward()
                    require(all(p.grad is not None for p in active), "Missing active gradient")
                    grad = torch.nn.utils.clip_grad_norm_(active, plan["gradient_clip"], error_if_nonfinite=True)
                    optimizer.step()
                    require(all(torch.isfinite(p).all() for p in active), "Nonfinite updated parameters")
                    record["updates"] += 1
                    losses.append(float(loss.detach()))
                    gradients.append(float(grad))
                assert_norm_unchanged(net, bn)
                require(all(torch.equal(p, frozen[key]) for key, p in net.named_parameters() if key in frozen),
                        "Frozen parameters changed")
                net.eval()
                metrics = {"validation_loss": mean_loss(net, val_eval), "training_loss_eval_mode": mean_loss(net, train_eval)}
                path = output / "last.pt"
                record["checkpoints"]["last.pt"] = save_weights(net, path, cfg, epoch)
                save_record(output / "run.json", record)
                prediction, _ = load_model(path, cfg, runtime_dir=runtime)
                scores = validation_fn(prediction, validation, cfg, disk_guard)
                train_scores = full_evaluation(prediction, train, cfg, disk_guard)
                metric_path = output / f"validation-{epoch:03d}.json"
                save_record(metric_path, scores)
                item = {"epoch": epoch, "stage": stage["name"], "stage_epoch": stage_epoch, "updates": record["updates"],
                        "train_loss": float(np.mean(losses)), **metrics, **primary(scores),
                        "training_metrics": primary(train_scores), "mean_gradient_l2": float(np.mean(gradients)),
                        "maximum_gradient_l2": max(gradients), "learning_rates": [g["lr"] for g in optimizer.param_groups],
                        "trainable": sum(p.numel() for p in active),
                        "parameters_changed_from_initial": sum(not torch.equal(p, initial[key]) for key, p in net.named_parameters()),
                        "batchnorm_running_buffers_unchanged": True, "metrics": metric_path.name,
                        "promotion": promotes(scores, reference["historical"], audit_plan),
                        "seconds_this_process": time.monotonic() - started}
                selection_score = selection_fn(scores) if selection_fn else item["pose_ap"]
                item["selection_score"] = selection_score
                record["history"].append(item)
                if selection_score > best:
                    best = selection_score
                    record["checkpoints"]["best.pt"] = publish_copy(path, output / "best.pt")
                    record["selected"] = item
                if index == len(plan["stages"]) - 1:
                    if progress_ap is None or selection_score >= progress_ap + plan["minimum_improvement"]:
                        stale, progress_ap = 0, selection_score
                    else:
                        stale += 1
                stop = stage_epoch >= plan["minimum_full_epochs"] and stale >= plan["patience_after_full_unfreeze"]
                schedule.step()
                record["status"] = "early_stopped" if stop else "complete" if epoch == epochs else "running"
                state = {"record": record, "network": net.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": schedule.state_dict(), "stale": stale, "progress_ap": progress_ap,
                         "rng": torch.get_rng_state()}
                temporary = output / "resume.tmp"
                torch.save(state, temporary)
                temporary.replace(state_path)
                save_record(output / "run.json", record)
                print({key: value for key, value in item.items() if key != "promotion"}, flush=True)
                if stop:
                    break
    except (Exception, KeyboardInterrupt) as error:
        record["status"] = "interrupted"
        record["error"] = str(error)
        raise
    finally:
        record["resources"] = {"runtime_seconds": time.monotonic() - started, "minimum_free_bytes": lowest_free,
                               "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}
        save_record(output / "run.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, choices=[f"syrip-deep-v1-{initial}" for initial in ("coco", "historical")])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--authorize-training", action="store_true", required=True)
    args = parser.parse_args()
    train_run(args.run, args.run.removeprefix("syrip-deep-v1-"), args.resume)
