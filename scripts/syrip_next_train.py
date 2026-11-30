"""Opt-in future top-down ablations, with a separate plan-only command."""

import argparse
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import cv2
import torch

from scripts.mini_pose_prepare_transfer import SYRIP_AUDIT
from scripts.mini_pose_train import guard, load_checkpoint, loader, loss_for, partition, read_json, rss_mib, save_checkpoint, save_json
from scripts.syrip_next_preflight import OUTPUT, combined, mini_crop
from scripts.syrip_transfer import PREP, best_key, check_frozen, frozen, initialize_model, inputs, metrics_line, state_for, validate
from src.data.common import checked_path, sha256
from src.data.mini_pose import MEAN, STD, warp_training
from src.data.phase2c_common import image_tensor
from src.data.syrip_finetuning import load_model, settings
from src.data.syrip_pose_metrics import match_detections
from src.data.syrip_topdown import TopDownView, crop_rgb, load_syrip
from src.data.syrip_transfer_metrics import packet, summarize
from src.models.syrip_domain import DomainPose, joint_losses

CONFIG = ROOT / "configs/yolo_syrip/next_pose.json"
EXPERIMENTS = ("E2", "E3-control", "E3", "E4")
COHORT_SHA = "c02fb459c1b7a8e37212b96fb02a74b3a95b0a7c809882c7615ea12a85aff4f3"


def sealed_inputs(seed=2026):
    """Read the pinned 139/40 export only, with no access to aggregate or test manifests."""
    if sha256(PREP / "cohort.json") != COHORT_SHA:
        raise ValueError("Unexpected train/validation allowlist")
    cfg = read_json(ROOT / "configs/mini_rgbd/finetuning.json")
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    metadata = read_json(PREP / "initializations.json")
    if seed not in (2026, 2027, 2028) or cfg["seed"] != 2026:
        raise ValueError("Unexpected seed")
    parent = ROOT / "runs/finetuning"
    init_dir = PREP if seed == 2026 else parent / f"syrip-transfer-replications/seed-{seed}"
    b_run = parent / ("syrip-transfer-v1-B" if seed == 2026 else f"syrip-transfer-v1-seed-{seed}-B")
    historical = read_json(b_run / "run.json")
    digest = sha256(init_dir / "B-mini.pt")
    if digest != read_json(init_dir/"initializations.json")["sha256"]["B-mini.pt"] or digest != historical["signature"]["initialization"]:
        raise ValueError("E2 must start from the signed B pre-SyRIP weights")
    recipe = {k: v for k, v in metadata["common_protocol"].items() if k != "execution"}
    recipe["seed"] = seed
    if hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest() != historical["signature"]["plan"]:
        raise ValueError("The historical B training plan changed")
    cfg["seed"] = seed
    metadata.update(e2_initialization=init_dir/"B-mini.pt", e2_sha256=digest, b_run=b_run)
    split = read_json(PREP / "cohort.json")
    for role, n in (("train", 139), ("validation", 40)):
        if len(split[role]) != n:
            raise ValueError("Wrong sealed split size")
        for row in split[role]:
            if (row["corrected_role"] != role or not re.fullmatch(r"images/train_infant/train[0-9]+\.jpg", row["image"])
                    or not re.fullmatch(rf"yolo_validated_v1/labels/{role}/syrip__train_infant__[0-9]+\.txt", row["derived_label"])):
                raise ValueError("Path outside the released train/validation view")
            for base, key in ((ROOT / "Data/syrip", "image"), (SYRIP_AUDIT, "derived_label")):
                literal = base / row[key]
                if literal.resolve() != literal:
                    raise ValueError("A released file redirects outside its allowlisted path")
    for key in ("sample_id", "sha256", "pixel_sha256", "scene_group", "provenance_id"):
        if {r[key] for r in split["train"]} & {r[key] for r in split["validation"]}:
            raise ValueError(f"Known leakage for {key}")
    return cfg, metadata, split["train"] + split["validation"]


def e2_preflight(model, train, val, cfg, plan, check):
    min_labeled, max_error = 17, 0.
    for view in (train, val):
        for batch in loader(view, cfg["batch_size"]):
            check()
            mask = batch["mask"]
            restored = torch.cat((batch["points"], torch.ones_like(batch["points"][..., :1])), dim=-1)
            restored = (restored @ batch["inverse"].transpose(1, 2))[..., :2]
            max_error = max(max_error, float((restored[mask]-batch["source_xy"][mask]).abs().max()))
            min_labeled = min(min_labeled, int(mask.sum(1).min()))
            if (mask & ~(batch["visibility"] > 0)).any() or not batch["image"].isfinite().all():
                raise ValueError("Invalid crop supervision")
    if max_error > .002 or not min_labeled:
        raise ValueError("Crop round-trip or supervision failed")
    batch = next(iter(loader(train, cfg["batch_size"])))
    for stage in plan["stages"]:
        active = model.stage(stage["first_backbone_block"])
        stable = frozen(model, stage["first_backbone_block"])
        gradients = torch.autograd.grad(loss_for(model, batch, cfg), active)
        if not all(g.isfinite().all() for g in gradients):
            raise ValueError("Nonfinite E2 preflight gradients")
        check_frozen(model, stable)
    result = {"max_affine_error_px": max_error, "min_points_per_frame_preflight": min_labeled,
              "optimizer_updates": 0, "cohort_sha256": COHORT_SHA}
    print("Prévol E2", result, flush=True)
    return result


def draw_domain(groups, count, cfg, epoch, batch_index):
    rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], epoch, batch_index, 413]))
    result = []
    for _ in range(count):
        group = groups[int(rng.integers(len(groups)))]
        frame, box, _ = mini_crop(group[int(rng.integers(len(group)))])
        crop = crop_rgb(frame, box, cfg["size_hw"], cfg["expansion"])
        transformed, _ = warp_training(crop.image, crop.affine, cfg["augmentation"], rng)
        result.append(image_tensor(transformed, MEAN, STD))
    return torch.stack(result)


def training_loss(model, batch, groups, cfg, epoch, index, route, domain_lambda):
    if route == "none":
        return loss_for(model, batch, cfg)
    n = len(batch["image"])
    auxiliary = draw_domain(groups, n, cfg, epoch, index)
    images = torch.cat((batch["image"], auxiliary))
    heatmap, logits = model.forward_domain(images, route)
    points = torch.cat((batch["points"], torch.zeros_like(batch["points"])))
    mask = torch.cat((batch["mask"], torch.zeros_like(batch["mask"])))
    authorized = torch.arange(2*n) < n
    labels = (~authorized).to(torch.int64)
    total, _, _ = joint_losses(heatmap, logits, points, mask, authorized, labels, cfg, domain_lambda)
    return total


def end_to_end(model, validation, cfg, metadata, destination, check):
    detector_cfg = settings()
    path = checked_path(ROOT, metadata["yolo_reference_path"])
    if sha256(path) != metadata["yolo_reference_sha256"]:
        raise ValueError("Historical detector changed")
    detector, _ = load_model(path, detector_cfg, runtime_dir=destination / ".runtime")
    result, elapsed = [], []
    for idx, row in enumerate(validation.rows):
        check()
        image, box, xy, v = load_syrip(row, SYRIP_AUDIT)
        box_gt = np.r_[box[:2], box[2:]-box[:2]]
        start = monotonic()
        predicted_box, prediction = combined(detector, model, image, detector_cfg, cfg["size_hw"], cfg["expansion"])
        elapsed.append((monotonic()-start)*1000)
        if predicted_box is not None:
            # 'combined' already chose the highest scoring detection; test its IoU only.
            match_cfg = {**detector_cfg["evaluation"], "diagnostic_confidence": 0.}
            if match_detections(box_gt, [{"score": 0., "xyxy": predicted_box}], match_cfg)[1] is None:
                prediction = None
        result.append(packet(row["sample_id"], row["scene_group"], xy, v, box_gt,
                             image.shape[1::-1], prediction))
    return {"localization_and_detection": summarize(result),
            "cpu_latency_ms_p50_p95": np.quantile(elapsed[1:], (.5, .95)).tolist()}


def e2_destination(seed):
    return ROOT / "runs/finetuning" / ("syrip-next-E2" if seed == 2026 else f"syrip-next-E2-seed-{seed}")


def train_future(experiment, recipe, resume, seed=2026):
    e2 = experiment == "E2"
    cfg, metadata, rows = sealed_inputs(seed) if e2 else inputs()
    route = recipe["arms"][experiment]["domain_gradient"]
    qualification = read_json(OUTPUT / "data_qualification.json")
    technical = read_json(OUTPUT / "technical.json")
    if not (technical.get("topdown") and technical.get("domain")):
        raise ValueError("The geometry and gradient preflights must pass")
    if route != "none" and (not technical["shortcut"]["pass"] or qualification["mini_training"]["domain_admissible"] != 5507):
        raise ValueError("The domain-data or shortcut gate is unresolved. Correct it before adversarial comparison.")
    cfg["expansion"] = recipe["crop_expansion"]
    train = TopDownView(rows, cfg, SYRIP_AUDIT, "train", augment=True)
    val = TopDownView(rows, cfg, SYRIP_AUDIT, "validation")
    if len(train) != recipe["real_train_frames"] or len(val) != recipe["real_validation_frames"]:
        raise ValueError("The real cohort changed")
    plan = metadata["common_protocol"]
    torch.manual_seed(cfg["seed"])
    model = initialize_model() if e2 else DomainPose()
    arm = "B" if e2 else "A"
    initialization = metadata["e2_sha256"] if e2 else metadata["sha256"]["A-imagenet.pt"]
    model.load_state_dict(load_checkpoint(metadata["e2_initialization"])["model"] if e2 else state_for(arm), strict=e2)
    parameter_groups = [{"params": list(model.lateral.parameters()) + list(model.head.parameters())},
                        {"params": model.backbone.parameters()}]
    if not e2:
        parameter_groups.append({"params": model.domain.parameters()})
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=cfg["weight_decay"])
    groups = []
    if route != "none":
        mini = partition("train", cfg)
        groups = [[r for r in mini if r["sequence"] == sequence] for sequence in sorted({r["sequence"] for r in mini})]
    destination = e2_destination(seed) if e2 else ROOT / f"runs/finetuning/syrip-next-{experiment}"
    if destination.resolve() != destination:
        raise ValueError("Cannot redirect run outputs")
    fingerprint = {name: sha256(path) for name, path in
                   (("launcher", Path(__file__)), ("config", CONFIG), ("data", ROOT / "src/data/syrip_topdown.py"),
                    ("model", ROOT / "src/models/syrip_domain.py"),
                    ("preflight_code", ROOT / "scripts/syrip_next_preflight.py"),
                    ("base_config", ROOT / "configs/mini_rgbd/finetuning.json"),
                    ("qualification", OUTPUT / "data_qualification.json"))}
    record = {"experiment": experiment, "fingerprint": fingerprint, "initialization_sha256": initialization,
              "cohort_sha256": metadata["cohort_manifest_sha256"], "history": [], "updates": 0, "seconds": 0.}
    recovery = destination / "last.pt"
    if resume:
        saved = load_checkpoint(recovery)
        if e2 and seed == 2026 and saved["record"]["fingerprint"]["launcher"] == "0e8f48e0eac1fa52f41f1153cf539fed4d60b20ebc1246d2d631cbe5b1b71343":
            record["fingerprint"]["launcher"] = saved["record"]["fingerprint"]["launcher"]
        if any(saved["record"][key] != record[key] for key in ("experiment", "fingerprint", "initialization_sha256", "cohort_sha256")):
            raise ValueError("Cannot resume a different experiment")
        record = saved["record"]
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        if record.get("best_epoch") == len(record["history"]) and record.get("best_epoch") is not None:
            best_path = destination / "best.pt"
            if not best_path.exists() or load_checkpoint(best_path)["epoch"] != record["best_epoch"]:
                save_checkpoint(best_path, {"model": model.state_dict(), "epoch": record["best_epoch"]})
    else:
        destination.mkdir()
    start = monotonic()
    spent = record["seconds"]
    check = lambda: guard(cfg, start, spent, cfg["max_seconds"])
    if "baseline" not in record:
        if e2:
            record["preflight"] = e2_preflight(model, train, val, cfg, plan, check)
            record["criteria"] = recipe["e2_selection"]
            record["protocol"] = {"stages": plan["stages"], "seed": seed, "expansion": cfg["expansion"],
                                  "augmentation": cfg["augmentation"], "alteration": "annotated crop before shared augmentation"}
            print("E2 protocole figé", record["protocol"], record["criteria"], initialization, flush=True)
        record["baseline"] = validate(model, val, cfg, check)[0]
        save_checkpoint(recovery, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                   "rng": torch.get_rng_state(), "record": record})
    best = max((best_key(h["metrics"]) for h in record["history"]), default=(-1., -1.))
    epochs = [stage for stage in plan["stages"] for _ in range(stage["epochs"])]
    for epoch, stage in enumerate(epochs, 1):
        if epoch <= len(record["history"]):
            continue
        train.epoch = epoch
        active = model.stage(stage["first_backbone_block"])
        stable = frozen(model, stage["first_backbone_block"])
        rates = [stage["head_lr"], stage["backbone_lr"]] + ([] if e2 else [1e-3])
        for group, rate in zip(optimizer.param_groups, rates, strict=True):
            group["lr"] = rate
        losses, norms, ids = [], [], []
        for idx, batch in enumerate(loader(train, cfg["batch_size"], cfg["seed"]+epoch)):
            check()
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model, batch, groups, cfg, epoch, idx, route, recipe["domain_lambda"])
            loss.backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_(active, cfg["clip_grad_l2"], error_if_nonfinite=True)))
            ids.extend(batch["id"])
            optimizer.step()
            check()
            record["updates"] += 1
            losses.append(float(loss.detach()))
        check_frozen(model, stable)
        score, packets = validate(model, val, cfg, check)
        if e2:
            expected = [sample for batch_ids in loader([row["sample_id"] for row in train.rows],
                                                        cfg["batch_size"], cfg["seed"]+epoch) for sample in batch_ids]
            if ids != expected:
                raise ValueError("E2 training order differs from the historical seeded sampler")
            save_json(destination / f"predictions-{epoch:02}.json", packets)
        record["history"].append({"epoch": epoch, "metrics": score, "train_loss": float(np.mean(losses)),
                                  "preclip_q50_q95_max": np.quantile(norms, (.5,.95,1)).tolist(),
                                  "sample_order_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()})
        record["seconds"] = monotonic()-start+spent
        record["peak_rss_mib"] = max(rss_mib(), record.get("peak_rss_mib", 0.))
        key = best_key(score)
        promoted = key > best
        if promoted:
            best = key
            record["best_epoch"] = epoch
        save_checkpoint(recovery, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                   "rng": torch.get_rng_state(), "record": record})
        if promoted:
            save_checkpoint(destination / "best.pt", {"model": model.state_dict(), "epoch": epoch})
        save_json(destination / "run.json", record)
        print("Époque", epoch, "updates", record["updates"], "train", float(np.mean(losses)), metrics_line(score), flush=True)
        if e2 and epoch == 5 and (score["oks_mean"]-record["baseline"]["oks_mean"] < .02 or score["all_17"]["coverage"] < .95):
            raise ValueError("E2 failed the historical head-stage unfreezing gate")
    if record["updates"] != recipe["real_updates"]:
        raise ValueError("Budget differs from the matched real-supervision horizon")
    if not e2:
        model.eval()
        record["validation_detector_boxes"] = end_to_end(model, val, cfg, metadata, destination, check)
    save_json(destination / "run.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--approve-training", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, choices=(2026, 2027, 2028), default=2026)
    args = parser.parse_args()
    recipe = read_json(CONFIG)
    print(args.experiment, recipe["arms"][args.experiment], "Protocole", recipe, flush=True)
    if not args.approve_training:
        return
    if args.seed != 2026 and args.experiment != "E2":
        parser.error("Only E2 has replication seeds")
    if args.experiment == "E4":
        raise ValueError("No additional domain sample has been qualified for E4")
    if subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() != "aya-pose-estimation":
        raise ValueError("Use the project pose branch")
    train_future(args.experiment, recipe, args.resume, args.seed)


if __name__ == "__main__":
    main()
