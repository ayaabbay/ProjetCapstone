"""Progressive YOLO11n-Pose adaptation on the audited real SyRIP cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import random
import re
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn

from scripts.syrip_professional import (
    COCO, PILOT, data_validation, full_evaluation, primary, publish_copy, read_json,
    reference_guards, require, validation_rng, versions,
)
from scripts.syrip_train import configure_model, forward_loss, save_record, save_weights
from src.data.common import check_disk_space, checked_path, sha256
from src.data.syrip_finetuning import (
    CONFIG, MINIMUM_SPACE, RUNS, SOURCE, load_model, pilot_views, run_directory, settings,
)
from src.data.syrip_yolo import OUT, batch_loader, csv_rows

PLAN = CONFIG.with_name("progressive.json")
AUDIT = ROOT / "reports/syrip_annotation_repair"
MANIFEST = AUDIT / "dataset_manifest_corrected.csv"
HISTORICAL_A = RUNS / "syrip-professional/A-lr0001/last.pt"
ROLES = {"train": "eligible_for_training", "validation": "eligible_for_validation"}


def inputs():
    plan = read_json(PLAN)
    cfg = settings()
    for key in ("seed", "device", "threads", "image_size", "batch_size"):
        cfg[key] = plan[key]
    require(cfg["device"] == "cpu", "This protocol was qualified only on CPU FP32")
    stages = plan["stages"]
    boundaries = [stage["first_module"] for stage in stages]
    require(boundaries and boundaries[0] == 23 and boundaries == sorted(set(boundaries), reverse=True)
            and 0 <= boundaries[-1], "Stages must progressively open modules after the pose head")
    require(all(stage["epochs"] > 0 and stage["pose_lr"] > 0
                and min(stage["neck_lr"], stage["backbone_lr"]) >= 0 for stage in stages),
            "Invalid staged learning rates or epoch counts")
    batches = (plan["train_count"] + cfg["batch_size"] - 1) // cfg["batch_size"]
    require(batches * sum(stage["epochs"] for stage in stages) == plan["max_updates"]
            and 1 <= plan["early_check_update"] <= plan["max_updates"], "Invalid update schedule")
    require(sha256(MANIFEST) == plan["audited_manifest_sha256"], "Audited cohort changed")
    paths = [
        Path(__file__).resolve(), PLAN, CONFIG, MANIFEST, COCO, OUT / "view_manifest.csv",
        OUT / "overfit4_manifest.csv", AUDIT / "yolo_validated_v1/train.txt",
        AUDIT / "yolo_validated_v1/validation.txt", ROOT / "scripts/syrip_train.py",
        ROOT / "scripts/syrip_professional.py",
        *(ROOT / "src/data" / n for n in ("syrip_finetuning.py", "syrip_pose_metrics.py",
                                          "syrip_pose_predictor.py", "syrip_yolo.py")),
    ]
    return plan, cfg, {"versions": versions(), "sources": {str(p.relative_to(ROOT)): sha256(p) for p in paths}}


def audited_views(plan, cfg):
    """Use the original loader after proving byte identity with the audited labels."""
    old_train, old_validation, _ = pilot_views(cfg)
    audit_rows = csv_rows(MANIFEST)
    views = {}
    for role, dataset in zip(ROLES, (old_train, old_validation), strict=True):
        old = {row["sample_id"]: row for row in dataset.rows}
        rows = [r for r in audit_rows if r["corrected_role"] == role]
        require(len(rows) == plan[f"{role}_count"], f"Unexpected size of {role}")
        require({r["sample_id"] for r in rows} ==
                {r["sample_id"] for r in audit_rows if r[ROLES[role]] == "True"},
                f"Inconsistent eligibility for {role}")
        released_paths = (AUDIT / "yolo_validated_v1" / f"{role}.txt").read_text().splitlines()
        wanted_paths = {"./" + r["derived_image"].removeprefix("yolo_validated_v1/") for r in rows}
        require(set(released_paths) == wanted_paths and len(released_paths) == len(rows),
                f"Audited image list differs from the manifest for {role}")
        selected = []
        for audit in rows:
            key = audit["sample_id"]
            require(key in old and audit["role"] == role and audit["status"] in {"VALIDÉE", "CORRIGÉE"}
                    and audit["domain"] == "infant_real" and audit["pool"] == "infant",
                    f"Unexpected sample in {role}: {key}")
            historical = old[key]
            require(re.fullmatch(r"images/train_infant/train[0-9]+\.jpg", audit["image"])
                    and audit["annotation_file"] == "annotations/person_keypoints_train_infant.json",
                    f"Source outside the authorized real cohort: {key}")
            for a, b in (("image", "image"), ("sha256", "source_sha256"), ("pixel_sha256", "pixel_sha256"),
                         ("annotation_file", "annotation_file"), ("annotation_sha256", "annotation_sha256"),
                         ("width", "width"), ("height", "height"), ("derived_label_sha256", "label_sha256")):
                require(audit[a] and audit[a] == historical[b], f"Audited/historical mismatch in {a}: {key}")
            require(int(audit["annotation_id"]) == int(float(historical["annotation_id"])), f"COCO ID differs: {key}")
            link = AUDIT / audit["derived_image"]
            require(link.is_symlink() and link.resolve() == checked_path(SOURCE, audit["image"]),
                    f"Audited image link differs: {key}")
            label = checked_path(AUDIT, audit["derived_label"])
            require(sha256(label) == audit["derived_label_sha256"], f"Audited label changed: {key}")
            selected.append({**historical, "group_id": audit["scene_group"], "provenance_id": audit["provenance_id"]})
        dataset.rows = selected
        views[role] = dataset

    train, validation = (views[role] for role in ROLES)
    for field in ("sample_id", "group_id", "provenance_id", "image", "source_sha256", "pixel_sha256", "label_path"):
        left, right = ({r[field] for r in view.rows} for view in (train, validation))
        require("" not in left | right and not left & right, f"Missing or shared {field}")
    require(len({r["sample_id"] for r in train.rows + validation.rows}) == len(train) + len(validation),
            "Duplicate admitted sample")
    return train, validation


def module_index(name):
    match = re.match(r"model\.(\d+)\.", name)
    require(match is not None, f"Unexpected YOLO parameter: {name}")
    return int(match[1])


def parameter_lr(name, stage):
    index = module_index(name)
    if index == 23:
        return stage["pose_lr"] if name.startswith("model.23.cv4.") else 0.0
    if index < stage["first_module"]:
        return 0.0
    return stage["backbone_lr"] if index < 10 else stage["neck_lr"]


def set_stage(net, stage):
    net.train()
    for index, layer in enumerate(net.model):
        if index < stage["first_module"]:
            layer.eval()
    # Keep the overall head in train mode for the loss; only its pose
    # regression branch can receive updates in any stage.
    for layer in net.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()
    active = []
    for name, parameter in net.named_parameters():
        parameter.requires_grad_(parameter_lr(name, stage) > 0)
        if parameter.requires_grad:
            active.append(parameter)
    require(bool(active), "No trainable pose parameters")
    return active


def batchnorm_state(net):
    return {f"{name}.{key}": getattr(layer, key).detach().clone()
            for name, layer in net.named_modules() if isinstance(layer, nn.modules.batchnorm._BatchNorm)
            for key in ("running_mean", "running_var", "num_batches_tracked")}


def assert_norm_unchanged(net, reference):
    require(bool(reference), "Expected unfused BatchNorm layers")
    buffers = dict(net.named_buffers())
    for name, original in reference.items():
        require(torch.equal(buffers[name], original), f"BatchNorm running buffer changed: {name}")


def architecture(model, cfg):
    net = configure_model(model, cfg, 0)
    require(len(net.model) == 24 and isinstance(net.model[23].cv4, nn.ModuleList),
            "Unexpected YOLO11n-Pose topology")
    return net


def guard(plan, started):
    if time.monotonic() - started >= plan["seconds"]:
        raise TimeoutError("Wall-clock budget exceeded")
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20 >= plan["peak_rss_mib"]:
        raise MemoryError("Peak RSS budget exceeded")
    return check_disk_space(ROOT, MINIMUM_SPACE + plan["disk_reserve_mib"] * 2**20)["free_bytes"]


def optimizer_groups(net, stages):
    groups = {}
    for name, parameter in net.named_parameters():
        rates = tuple(parameter_lr(name, stage) for stage in stages)
        if any(rates):
            groups.setdefault(rates, []).append(parameter)
    return [{"params": params, "lr": 0.0, "stage_lrs": rates} for rates, params in groups.items()]


def warmup(plan, update):
    progress = min(1.0, (update - 1) / max(1, plan["warmup_updates"] - 1))
    start = plan["warmup_start_factor"]
    return start + (1 - start) * progress


def stats(scores):
    return {**primary(scores), "coco_ap": scores["coco_ap"],
            "rmse": scores["diagnostics"]["labeled"]["rmse_letterbox_normalized_matched"],
            "latency_ms": scores["latency_ms"]}


def stopped(scores, reference, plan):
    current, baseline = primary(scores), primary(reference)
    tolerance = plan["stop_if_below_coco"]
    return (current["pose_ap"] < baseline["pose_ap"] - tolerance["pose_ap_drop"]
            or current["pck"] < baseline["pck"] - tolerance["pck_drop"]
            or current["matched"] < baseline["matched"] - tolerance["extra_misses"])


def promotes(scores, reference, plan):
    cfg = plan["selection"]
    gates = reference_guards(scores, reference, cfg)
    current, baseline = primary(scores), primary(reference)
    gates["gates"]["pose_ap"] = current["pose_ap"] - baseline["pose_ap"] >= cfg["minimum_pose_ap_gain"]
    gates["gates"]["box_ap"] = current["box_ap"] >= baseline["box_ap"] - cfg["maximum_box_ap_drop"]
    gates["passes"] = all(gates["gates"].values())
    return gates


def technical_probe(model, train, validation, cfg, plan, check):
    net = architecture(model, cfg)
    initial = batchnorm_state(net)
    batches = {role: next(iter(batch_loader(dataset, batch_size=cfg["batch_size"])))
               for role, dataset in zip(ROLES, (train, validation), strict=True)}
    before = {name: param.detach().clone() for name, param in net.named_parameters()}
    probes = []
    for stage in plan["stages"]:
        check()
        params = set_stage(net, stage)
        start = time.monotonic()
        loss, parts = forward_loss(net, batches["train"])
        gradients = torch.autograd.grad(loss, params)
        require(all(torch.isfinite(g).all() for g in gradients) and any(torch.count_nonzero(g) for g in gradients),
                "Invalid or absent train gradients")
        assert_norm_unchanged(net, initial)
        net.eval()
        with torch.no_grad():
            val_loss, _ = forward_loss(net, batches["validation"])
        item = {"stage": stage["name"], "parameters": sum(p.numel() for p in params),
                "train_loss": float(loss.detach()), "validation_loss": float(val_loss),
                "loss_components": parts.tolist(), "seconds": time.monotonic() - start}
        probes.append(item)
    require(all(torch.equal(p, before[name]) for name, p in net.named_parameters()),
            "Technical probe changed weights")
    assert_norm_unchanged(net, initial)
    return initial, probes


def inspect(output, plan, cfg, provenance, train, validation):
    started = time.monotonic()
    check = lambda: guard(plan, started)
    runtime = output / ".runtime"
    coco, _ = load_model(COCO, cfg, baseline=True, runtime_dir=runtime)
    data = data_validation(train, validation, cfg)
    bn, probes = technical_probe(coco, train, validation, cfg, plan, check)
    coco, _ = load_model(COCO, cfg, baseline=True, runtime_dir=runtime)
    scores = {"coco": full_evaluation(coco, validation, cfg, check)}
    for label, checkpoint in (("historical_pilot", PILOT), ("historical_a", HISTORICAL_A)):
        model, _ = load_model(checkpoint, cfg, runtime_dir=runtime)
        scores[label] = full_evaluation(model, validation, cfg, check)
    # Same trained parameters as A. Only the BN running buffers are restored,
    # in memory, before drawing predictions on the same forty images.
    restored, _ = load_model(HISTORICAL_A, cfg, runtime_dir=runtime)
    buffers = dict(restored.model.named_buffers())
    changed = sum(not torch.equal(buffers[name], value) for name, value in bn.items())
    with torch.no_grad():
        for name, value in bn.items():
            buffers[name].copy_(value)
    assert_norm_unchanged(restored.model, bn)
    scores["historical_a_coco_bn"] = full_evaluation(restored, validation, cfg, check)
    require(all(scores["coco"]["joints"][name]["mean_px"] is not None
                for name in scores["coco"]["joints"]
                if name.rsplit("_", 1)[-1] in plan["selection"]["difficult_joint_suffixes"]),
            "Missing baseline localization comparator")
    path = output / "reference.json"
    save_record(path, scores)
    result = {"status": "passed", "cohort": plan["cohort"], "data": data, "probes": probes,
              "metrics": {label: stats(values) for label, values in scores.items()},
              "optimizer_updates": 0, "batchnorm_layers": len(bn) // 3,
              "historical_a_bn_buffers_different": changed, "reference_sha256": sha256(path), "provenance": provenance,
              "device": cfg["device"], "machine": platform.machine(), "mps_available": torch.backends.mps.is_available(),
              "seconds": time.monotonic() - started, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}
    save_record(output / "inspection.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def train_run(output, plan, cfg, provenance, train, validation, reference):
    started = time.monotonic()
    minimum = guard(plan, started)
    runtime = output / ".runtime"
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    model, digest = load_model(COCO, cfg, baseline=True, runtime_dir=runtime)
    net = architecture(model, cfg)
    bn = batchnorm_state(net)
    permanently_frozen = {name: p.detach().clone() for name, p in net.named_parameters()
                          if not any(parameter_lr(name, stage) for stage in plan["stages"])}
    optimizer = torch.optim.AdamW(optimizer_groups(net, plan["stages"]), weight_decay=plan["weight_decay"])
    loader = batch_loader(train, batch_size=cfg["batch_size"], seed=cfg["seed"], shuffle=True)
    require(len(loader) * sum(s["epochs"] for s in plan["stages"]) == plan["max_updates"], "Unexpected batch budget")
    record_path = output / "run.json"
    record = {"status": "running", "cohort": plan["cohort"], "config": cfg, "plan": plan, "provenance": provenance,
              "source_sha256": digest, "updates": 0, "milestones": [], "checkpoints": {},
              "selection": {"model": "COCO", "epoch": 0, **primary(reference)}}

    def check():
        nonlocal minimum
        minimum = min(minimum, guard(plan, started))

    def assess(epoch, stage, losses, *, end_of_epoch, epoch_frozen):
        check()
        assert_norm_unchanged(net, bn)
        for name, parameter in net.named_parameters():
            if name in epoch_frozen:
                require(torch.equal(parameter, epoch_frozen[name]), f"Frozen parameter changed: {name}")
            if name in permanently_frozen:
                require(torch.equal(parameter, permanently_frozen[name]), f"Permanent freeze failed: {name}")
        candidate = output / "last.pt"
        with validation_rng():
            record["checkpoints"]["last.pt"] = save_weights(net, candidate, cfg, epoch)
            save_record(record_path, record)
            prediction, _ = load_model(candidate, cfg, runtime_dir=runtime)
            scores = full_evaluation(prediction, validation, cfg, check)
        file = f"validation_{record['updates']:03d}.json"
        save_record(output / file, scores)
        gates = promotes(scores, reference, plan)
        item = {"epoch": epoch, "step": record["updates"], "stage": stage["name"], "epoch_end": end_of_epoch,
                "loss_mean": float(np.mean(losses)), "metrics": file, "criteria": gates, **primary(scores)}
        record["milestones"].append(item)
        if end_of_epoch and gates["passes"] and item["pose_ap"] > record["selection"]["pose_ap"]:
            record["checkpoints"]["best.pt"] = publish_copy(candidate, output / "best.pt")
            record["selection"] = {**item, "model": "fine_tuned"}
        save_record(record_path, record)
        print(json.dumps({**primary(scores), "step": record["updates"], "epoch": epoch,
                          "stage": stage["name"], "passes": gates["passes"]}), flush=True)
        return stopped(scores, reference, plan)

    try:
        record["checkpoints"]["best.pt"] = publish_copy(COCO, output / "best.pt")
        save_record(record_path, record)
        epoch = 0
        with (output / "steps.jsonl").open("x", buffering=1) as log:
            for stage_index, stage in enumerate(plan["stages"]):
                for _ in range(stage["epochs"]):
                    epoch += 1
                    active = set_stage(net, stage)
                    frozen = {name: p.detach().clone() for name, p in net.named_parameters() if not p.requires_grad}
                    losses = []
                    for batch_index, batch in enumerate(loader, 1):
                        check()
                        step = record["updates"] + 1
                        require(step <= plan["max_updates"], "Update budget exceeded")
                        for group in optimizer.param_groups:
                            group["lr"] = group["stage_lrs"][stage_index] * warmup(plan, step)
                        optimizer.zero_grad(set_to_none=True)
                        loss, terms = forward_loss(net, batch)
                        loss.backward()
                        require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in active),
                                "Missing or nonfinite active gradient")
                        grad = nn.utils.clip_grad_norm_(active, plan["gradient_clip_l2"], error_if_nonfinite=True)
                        check()
                        optimizer.step()
                        require(all(torch.isfinite(p).all() for p in active), "Nonfinite updated weights")
                        record["updates"] = step
                        losses.append(float(loss.detach()))
                        log.write(json.dumps({"step": step, "epoch": epoch, "stage": stage["name"], "loss": losses[-1],
                                              "loss_components": terms.tolist(), "grad_l2_before_clip": float(grad),
                                              "learning_rates": [g["lr"] for g in optimizer.param_groups]},
                                             allow_nan=False) + "\n")
                        final_batch = batch_index == len(loader)
                        if final_batch or step == plan["early_check_update"]:
                            if assess(epoch, stage, losses, end_of_epoch=final_batch, epoch_frozen=frozen):
                                record["status"] = "stopped_guardrail"
                                return
        require(record["updates"] == plan["max_updates"], "Training ended early without a recorded guardrail")
        record["status"] = "complete"
    except (Exception, KeyboardInterrupt) as error:
        record["status"] = "stopped_error"
        record["error"] = str(error)
        raise
    finally:
        record["resources"] = {"seconds": time.monotonic() - started, "minimum_free_bytes": minimum,
                               "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}
        save_record(record_path, record)
        print(json.dumps({"status": record["status"], "updates": record["updates"],
                          "selected": record["selection"]["model"], "run": str(output)}, ensure_ascii=False), flush=True)


def existing_run(name):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name) is not None, "Invalid local run name")
    output = checked_path(RUNS, name)
    require(output.parent == RUNS, "Expected a direct local run directory")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("inspect").add_argument("--run", required=True)
    training = commands.add_parser("train")
    training.add_argument("--run", required=True)
    training.add_argument("--reference", required=True)
    training.add_argument("--authorize-training", action="store_true")
    evaluator = commands.add_parser("evaluate")
    evaluator.add_argument("--run", required=True)
    evaluator.add_argument("--checkpoint", choices=("best.pt", "last.pt"), default="best.pt")
    args = parser.parse_args()
    if args.action == "train" and not args.authorize_training:
        parser.error("Explicit --authorize-training is required before any optimizer update")
    plan, cfg, provenance = inputs()
    train, validation = audited_views(plan, cfg)
    if args.action == "inspect":
        inspect(run_directory(args.run), plan, cfg, provenance, train, validation)
    elif args.action == "train":
        old = existing_run(args.reference)
        report = read_json(old / "inspection.json")
        require(report["status"] == "passed" and report["optimizer_updates"] == 0 and report["provenance"] == provenance
                and sha256(old / "reference.json") == report["reference_sha256"], "Run a matching inspection first")
        train_run(run_directory(args.run), plan, cfg, provenance, train, validation,
                  read_json(old / "reference.json")["coco"])
    else:
        output = existing_run(args.run)
        record = read_json(output / "run.json")
        require(record["cohort"] == plan["cohort"] and record["provenance"] == provenance,
                "Checkpoint was not produced with this audited protocol")
        model, _ = load_model(output / args.checkpoint, cfg, runtime_dir=output / ".runtime")
        started = time.monotonic()
        result = full_evaluation(model, validation, cfg, lambda: guard(plan, started))
        print(json.dumps(stats(result), indent=2), flush=True)


if __name__ == "__main__":
    main()

