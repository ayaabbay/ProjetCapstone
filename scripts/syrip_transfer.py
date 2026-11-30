"""Run the authorized, paired ImageNet/MINI-RGBD comparison on released SyRIP real data."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from torch import nn

from scripts.mini_pose_prepare_transfer import SYRIP_AUDIT, SYRIP_SOURCE, SyripTransferView, read_csv
from scripts.mini_pose_train import (
    guard, load_checkpoint, load_config, loader, loss_for, model_from, partition, read_json,
    rss_mib, save_checkpoint, save_json,
)
from src.data.common import checked_path, sha256
from src.data.mini_pose import prepare_rgb
from src.data.mini_rgbd_loader import COCO_BODY_MAPPING
from src.data.phase2c_common import rgb
from src.data.syrip_comparison import measured_evaluation
from src.data.syrip_finetuning import COCO17, load_model, settings
from src.data.syrip_pose_metrics import match_detections
from src.data.syrip_transfer_metrics import packet, paired_intervals, summarize
from src.models.mini_pose import MiniPose, decode, heatmap_loss

PREP = ROOT / "runs/finetuning/mini-opt-v1-analysis/transfer"
NAMES = {"A": "A-imagenet", "B": "B-mini"}
HORIZON = 5
MIN_OKS_HEAD_GAIN = .02
BOOTSTRAPS = 4000


def transfer_directory(suffix):
    if suffix not in (*NAMES, "comparison"):
        raise ValueError("Unknown transfer run")
    path = ROOT / "runs/finetuning" / f"syrip-transfer-v1-{suffix}"
    if path.resolve() != path:
        raise ValueError("Transfer outputs cannot be redirected")
    return path


def initialize_model():
    model = MiniPose()
    model.head[-1] = nn.Conv2d(model.head[-1].in_channels, 17, 1)
    return model


def inputs():
    cfg = load_config()
    metadata = read_json(PREP / "initializations.json")
    plan = {key: value for key, value in metadata["common_protocol"].items() if key != "execution"}
    for old, new in (("seed", "seed"), ("batch_size", "batch_size"), ("size_hw", "input_hw"),
                     ("gaussian_sigma_heatmap", "gaussian_sigma_heatmap"), ("weight_decay", "weight_decay"),
                     ("clip_grad_l2", "clip_grad_l2")):
        if cfg[old] != plan[new]:
            raise ValueError(f"Transfer plan differs from the prepared configuration: {new}")
    if plan["stages"][0]["epochs"] != HORIZON or plan["stages"][1]["epochs"] != HORIZON:
        raise ValueError("Unexpected prepared epoch budget")
    file = SYRIP_AUDIT / "dataset_manifest_corrected.csv"
    if sha256(file) != metadata["cohort_manifest_sha256"]:
        raise ValueError("The released SyRIP manifest changed")
    rows = [r for r in read_csv(file) if r["corrected_role"] in ("train", "validation")]
    prepared = read_json(PREP / "cohort.json")
    for role, size in (("train", 139), ("validation", 40)):
        actual = [r for r in rows if r["corrected_role"] == role]
        if (len(actual) != size or len(prepared[role]) != size
                or any(reference != {key: current[key] for key in reference}
                       for reference, current in zip(prepared[role], actual, strict=True))
                or any(r["domain"] != "infant_real" or r["status"] not in {"VALIDÉE", "CORRIGÉE"} for r in actual)):
            raise ValueError(f"Unqualified SyRIP cohort: {role}")
    for key in ("sample_id", "sha256", "pixel_sha256", "provenance_id", "scene_group"):
        a, b = ({row[key] for row in prepared[role]} for role in ("train", "validation"))
        if "" in a | b or a & b:
            raise ValueError(f"Shared or missing split key: {key}")
    for name in NAMES.values():
        file = PREP / f"{name}.pt"
        if sha256(file) != metadata["sha256"][file.name]:
            raise ValueError(f"Invalid initialization SHA-256: {name}")
    return cfg, metadata, rows


def state_for(arm):
    return load_checkpoint(PREP / f"{NAMES[arm]}.pt")["model"]


def frozen(model, boundary):
    return {f"backbone.{name}": item.detach().clone() for name, item in model.backbone.state_dict().items()
            if int(name.split(".")[0]) < boundary or name.endswith(("running_mean", "running_var", "num_batches_tracked"))}


def check_frozen(model, before):
    state = model.state_dict()
    if not all(torch.equal(state[key], value) for key, value in before.items()):
        raise ValueError("A frozen layer or a BatchNorm statistic changed")


def preflight(cfg, metadata, rows):
    begin = monotonic()
    check = lambda: guard(cfg, begin, 0, cfg["max_seconds"])
    check()
    anatomy = read_json(ROOT / "configs/mini_rgbd/anatomy.json")
    mapping = {r["coco"]: r["mini"] for r in anatomy["matches"] if r["status"] == "homologous"}
    if mapping != COCO_BODY_MAPPING or mapping != {int(k): v for k, v in metadata["copied_coco17_channels"].items()}:
        raise ValueError("The 12 homologous channels changed")
    annot = {(row["annotation_file"], row["annotation_sha256"]) for row in rows}
    if len(annot) != 1:
        raise ValueError("Multiple source annotation contracts")
    (relative, annot_digest), = annot
    source = checked_path(SYRIP_SOURCE, relative)
    if (relative != "annotations/person_keypoints_train_infant.json" or sha256(source) != annot_digest
            or tuple(read_json(source)["categories"][0]["keypoints"]) != COCO17):
        raise ValueError("Unexpected original order of the COCO17 channels")
    mini_path = checked_path(ROOT, metadata["mini_initialization"])
    if sha256(mini_path) != metadata["mini_initialization_sha256"]:
        raise ValueError("The retained MINI checkpoint changed")
    mini = partition("train", cfg) + partition("validation", cfg)
    for key in ("sha256", "pixel_sha256", "provenance_id"):
        if {r[key] for r in rows} & {r[key] for r in mini}:
            raise ValueError(f"Known MINI–SyRIP overlap: {key}")
    del mini
    a, b, old = state_for("A"), state_for("B"), load_checkpoint(mini_path)["model"]
    torch.manual_seed(cfg["seed"])
    from_imagenet = model_from(cfg)
    from_imagenet.head[-1] = nn.Conv2d(from_imagenet.head[-1].in_channels, 17, 1)
    nn.init.normal_(from_imagenet.head[-1].weight, std=.01)
    nn.init.zeros_(from_imagenet.head[-1].bias)
    for key, value in from_imagenet.state_dict().items():
        if not torch.equal(a[key], value):
            raise ValueError(f"A differs from seeded ImageNet initialization: {key}")
        if key in ("head.3.weight", "head.3.bias"):
            if (not torch.equal(a[key][:5], b[key][:5])
                    or any(not torch.equal(b[key][coco], old[key][source]) for coco, source in mapping.items())):
                raise ValueError(f"Channel alignment differs: {key}")
        elif not torch.equal(b[key], old[key]):
            raise ValueError(f"B differs from the retained MINI features: {key}")
    del old, from_imagenet
    train = SyripTransferView(rows, cfg, "train", augment=True)
    val = SyripTransferView(rows, cfg, "validation")
    probes = [next(iter(loader(view, cfg["batch_size"]))) for view in (train, val)]
    max_affine_error = 0.
    for batch in probes:
        mask = batch["mask"]
        if (batch["image"].shape != (8, 3, 192, 256) or mask.shape != (8, 17)
                or not torch.equal(batch["source_mask"], batch["visibility"] > 0)
                or (mask & ~batch["source_mask"]).any()):
            raise ValueError("Unexpected tensor shapes or visibility masks")
        recovered = torch.cat((batch["points"], torch.ones_like(batch["points"][..., :1])), dim=-1)
        recovered = (recovered @ batch["inverse"].transpose(1, 2))[..., :2]
        error = float((recovered[mask] - batch["source_xy"][mask]).abs().max())
        max_affine_error = max(max_affine_error, error)
        if error > .002:
            raise ValueError("Affine round trip drifted")
    model = initialize_model()
    x = 5 + torch.arange(17)
    y = 6 + torch.arange(17)
    oracle = -((torch.arange(64)[None, None, :] - x[:, None, None]).square()
               + (torch.arange(48)[None, :, None] - y[:, None, None]).square()).float() / 4.5
    expected = torch.stack(((x + .5) * 4 - .5, (y + .5) * 4 - .5), dim=1)
    decoded_oracle = decode(oracle[None], cfg["size_hw"], torch.eye(3)[None])[0]
    torch.testing.assert_close(decoded_oracle, expected, atol=5e-5, rtol=0)
    for params in (a, b):
        model.load_state_dict(params, strict=True)
        for stage in metadata["common_protocol"]["stages"]:
            check()
            boundary = stage["first_backbone_block"]
            snapshot = frozen(model, boundary)
            active = model.stage(boundary)
            for batch in probes:
                logits = model(batch["image"])
                points = decode(logits.detach(), cfg["size_hw"], batch["inverse"])
                if logits.shape != (8, 17, 48, 64) or points.shape != (8, 17, 2) or not points.isfinite().all():
                    raise ValueError("Invalid 17-heatmap generation or decoding")
                loss = heatmap_loss(logits, batch["points"], batch["mask"], cfg["size_hw"], cfg["gaussian_sigma_heatmap"])
                grad = torch.autograd.grad(loss, active)
                if not all(g.isfinite().all() for g in grad) or not any(g.count_nonzero() for g in grad):
                    raise ValueError("Missing or nonfinite training gradients")
            check_frozen(model, snapshot)
    plan = {key: value for key, value in metadata["common_protocol"].items() if key != "execution"}
    print("Prévol validé", {"train": len(train), "validation": len(val), "versions": {"torch": str(torch.__version__)},
                            "sha256": metadata["sha256"], "input": [8, 3, 192, 256], "heatmaps": [8, 17, 48, 64],
                            "affine_max_error_px": max_affine_error,
                            "oracle_decode_max_error_px": float((decoded_oracle - expected).abs().max()),
                            "optimizer_updates": 0}, flush=True)
    print("Protocole commun", json.dumps({"plan": plan, "augmentation": cfg["augmentation"],
                                            "head_stage_gate": {"mean_oks_gain_each": MIN_OKS_HEAD_GAIN,
                                                                "joint_coverage_each": .95},
                                            "max_seconds_per_arm": cfg["max_seconds"], "max_rss_mib": cfg["max_rss_mib"]},
                                           ensure_ascii=False), flush=True)


@torch.inference_mode()
def validate(model, dataset, cfg, check):
    model.eval()
    rows = []
    loss_sum = 0.
    for batch in loader(dataset, cfg["batch_size"]):
        check()
        logits = model(batch["image"])
        coordinates = decode(logits, cfg["size_hw"], batch["inverse"]).numpy()
        if not np.isfinite(coordinates).all():
            raise ValueError("Nonfinite pose decoding")
        flat = logits.flatten(-2)
        confidence = (flat.amax(-1) - flat.logsumexp(-1)).exp().numpy()
        loss_sum += len(coordinates) * float(heatmap_loss(logits, batch["points"], batch["mask"],
                                                        cfg["size_hw"], cfg["gaussian_sigma_heatmap"]))
        for i, pred in enumerate(coordinates):
            row = dataset.rows[len(rows)]
            if row["sample_id"] != batch["id"][i]:
                raise ValueError("Validation order changed")
            box = batch["box_cxcywh"][i].numpy().astype(float)
            box[:2] -= box[2:] / 2
            rows.append(packet(row["sample_id"], row["scene_group"], batch["source_xy"][i].numpy(),
                               batch["visibility"][i].numpy(), box, batch["size_wh"][i].numpy(), pred, confidence[i]))
    return {**summarize(rows), "loss": loss_sum / len(dataset)}, rows


def metrics_line(metrics):
    subset = metrics["all_17"]
    return {"val_loss": metrics["loss"], "OKS": metrics["oks_mean"],
            **metrics["localization_ap"]["all_17"], "PCK_box_0.1": subset["pck_box"]["0.1"],
            "PCK_torso_0.2": subset["pck_torso"]["0.2"], "NME_box": subset["nme_box_scale_matched"],
            "RMSE_px": subset["rmse_px"], "points_covered": subset["coverage"]}


def best_key(metrics):
    return metrics["oks_mean"], metrics["all_17"]["pck_box"]["0.1"]


def save_best(path, model, epoch, record):
    save_checkpoint(path / "best.pt", {"model": model.state_dict(), "epoch": epoch,
                                       "steps": record["steps"], "signature": record["signature"]})


def run_arm(arm, until, resume):
    started = monotonic()
    cfg, metadata, rows = inputs()
    path = transfer_directory(arm)
    plan = {key: value for key, value in metadata["common_protocol"].items() if key != "execution"}
    initialization = metadata["sha256"][f"{NAMES[arm]}.pt"]
    sources = ("configs/mini_rgbd/finetuning.json", "scripts/mini_pose_prepare_transfer.py",
               "src/data/mini_pose.py", "src/data/syrip_transfer_metrics.py", "src/models/mini_pose.py")
    signature = {"runner": sha256(Path(__file__).resolve()), "sources": {name: sha256(ROOT / name) for name in sources},
                 "initialization": initialization, "cohort": metadata["cohort_manifest_sha256"],
                 "plan": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
                 "torch": str(torch.__version__)}
    checkpoint = path / "last.pt"
    if not resume:
        path.mkdir(exist_ok=True)  # An interrupted pre-checkpoint initialization can be restarted.
    spent = 0.
    check = lambda: guard(cfg, started, spent, cfg["max_seconds"])
    train = SyripTransferView(rows, cfg, "train", augment=True)
    val = SyripTransferView(rows, cfg, "validation")
    torch.manual_seed(cfg["seed"])
    model = initialize_model()
    optimizer = torch.optim.AdamW([{"params": list(model.lateral.parameters()) + list(model.head.parameters())},
                                   {"params": list(model.backbone.parameters())}], weight_decay=cfg["weight_decay"])
    batches = math.ceil(len(train) / cfg["batch_size"])
    if batches * HORIZON * 2 != plan["max_updates_per_arm"] or (until == HORIZON * 2 and not resume):
        raise ValueError("Invalid execution budget")
    if resume:
        state = load_checkpoint(checkpoint)
        record = state["run"]
        completed = len(record["history"])
        if record["signature"] != signature or record["steps"] != completed * batches or completed > until:
            raise ValueError("Incompatible saved transfer state")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        spent = record["seconds"]
        if record["best_epoch"] == completed and completed:
            if not (path / "best.pt").exists() or load_checkpoint(path / "best.pt")["epoch"] != completed:
                save_best(path, model, completed, record)
        del state
    else:
        model.load_state_dict(state_for(arm), strict=True)
        metrics, predictions = validate(model, val, cfg, check)
        save_json(path / "predictions-00.json", predictions)
        record = {"arm": arm, "signature": signature, "history": [], "initial": metrics, "best_epoch": None,
                  "best_key": None, "steps": 0, "seconds": monotonic() - started, "peak_rss_mib": rss_mib(),
                  "min_free_bytes": check(), "plan": plan}
        completed = 0
        save_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                     "rng": torch.get_rng_state(), "run": record})
        print(arm, "avant entraînement", metrics_line(metrics), flush=True)
    save_json(path / "run.json", record)

    for epoch in range(completed + 1, until + 1):
        stage = plan["stages"][(epoch - 1) // HORIZON]
        boundary = stage["first_backbone_block"]
        train.epoch = epoch
        active = model.stage(boundary)
        snapshot = frozen(model, boundary)
        for group, lr in zip(optimizer.param_groups, (stage["head_lr"], stage["backbone_lr"]), strict=True):
            group["lr"] = lr
        batch_hash = hashlib.sha256()
        losses, gradients = [], []
        for batch in loader(train, cfg["batch_size"], cfg["seed"] + epoch):
            record["min_free_bytes"] = min(record["min_free_bytes"], check())
            batch_hash.update(json.dumps(batch["id"]).encode())
            for name in ("image", "points", "mask", "inverse"):
                batch_hash.update(batch[name].numpy().tobytes())
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model, batch, cfg)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(active, cfg["clip_grad_l2"], error_if_nonfinite=True)
            optimizer.step()
            record["steps"] += 1
            losses.append(float(loss.detach()))
            gradients.append(float(norm))
        check_frozen(model, snapshot)
        if len(losses) != batches:
            raise ValueError("The epoch update budget changed")
        metrics, predictions = validate(model, val, cfg, check)
        save_json(path / f"predictions-{epoch:02}.json", predictions)
        train_loss = float(np.mean(losses))
        record["history"].append({"epoch": epoch, "steps": record["steps"], "stage": stage,
                                  "batch_sha256": batch_hash.hexdigest(), "train_loss": train_loss,
                                  "grad_q50_q95_max": np.quantile(gradients, (.5, .95, 1)).tolist(), "metrics": metrics})
        key = list(best_key(metrics))
        promoted = record["best_key"] is None or key > record["best_key"]
        if promoted:
            record.update(best_epoch=epoch, best_key=key)
        record["seconds"] = monotonic() - started + spent
        record["peak_rss_mib"] = max(rss_mib(), record["peak_rss_mib"])
        save_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                     "rng": torch.get_rng_state(), "run": record})
        if torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint):
            raise ValueError("The resume checkpoint cannot use the project's secure loader")
        if promoted:
            save_best(path, model, epoch, record)
        save_json(path / "run.json", record)
        print(arm, "époque", epoch, "mises à jour", record["steps"], "perte train", train_loss,
              metrics_line(metrics), flush=True)


def pair_records(through):
    runs = {arm: read_json(transfer_directory(arm) / "run.json") for arm in NAMES}
    for r in runs.values():
        if len(r["history"]) != through:
            raise ValueError("Arms have not reached the same evaluation budget")
    for a, b in zip(*(r["history"] for r in runs.values()), strict=True):
        if any(a[k] != b[k] for k in ("steps", "batch_sha256", "stage")):
            raise ValueError("Arms differ in batch order, augmentation, stage, or update budget")
    return runs


def head_decision(runs):
    information = {}
    for arm, record in runs.items():
        initial, final = record["initial"], record["history"][HORIZON - 1]["metrics"]
        gain = final["oks_mean"] - initial["oks_mean"]
        coverage = final["all_17"]["coverage"]
        information[arm] = {"oks_gain": gain, "coverage": coverage,
                            "passes": gain >= MIN_OKS_HEAD_GAIN and coverage >= .95}
    return {"partial_unfreeze": all(row["passes"] for row in information.values()), "arms": information,
            "rule": {"minimum_mean_oks_gain_each": MIN_OKS_HEAD_GAIN, "minimum_point_coverage_each": .95}}


@torch.inference_mode()
def cpu_latency(model, frames, cfg, check):
    elapsed = []
    for i in range(len(frames) * 4 + 8):
        check()
        begin = monotonic()
        image, matrix = prepare_rgb(frames[i % len(frames)], cfg["size_hw"])
        inverse = torch.linalg.inv(torch.tensor(matrix, dtype=torch.float32))[None]
        decode(model.eval()(image[None]), cfg["size_hw"], inverse)
        if i >= 8:
            elapsed.append((monotonic() - begin) * 1000)
    return {"p50_p95_ms": np.quantile(elapsed, (.5, .95)).tolist(), "frames": len(elapsed),
            "scope": "RGB in RAM through preprocessing, FP32 CPU forward and decode"}


def yolo_eval(metadata, val, output, check):
    from scripts.syrip_progressive import audited_views

    cfg = settings()
    plan = read_json(ROOT / "configs/yolo_syrip/progressive.json")
    _, yolo_validation = audited_views(plan, cfg)
    if [r["sample_id"] for r in yolo_validation.rows] != [r["id"] for r in val] or any(
            row["group_id"] != truth["group"] for row, truth in zip(yolo_validation.rows, val, strict=True)):
        raise ValueError("YOLO reference uses a different validation order or grouping")
    path = checked_path(ROOT, metadata["yolo_reference_path"])
    if sha256(path) != metadata["yolo_reference_sha256"]:
        raise ValueError("YOLO checkpoint changed")
    model, digest = load_model(path, cfg, runtime_dir=output / ".runtime")
    result, predictions = measured_evaluation(model, yolo_validation, cfg, check)
    packets = []
    for ref, row in zip(val, predictions, strict=True):
        xyv = np.asarray(row["points"])
        if (not np.allclose(ref["box"], row["box"], atol=.001, rtol=0)
                or not np.allclose(ref["xy"], xyv[:, :2], atol=.001, rtol=0)
                or ref["visibility"] != xyv[:, 2].tolist()):
            raise ValueError("YOLO and MobileNetV2 labels differ")
        _, matched = match_detections(row["box"], row["detections"], cfg["evaluation"])
        prediction = np.asarray(matched["points"])[:, :2] if matched else None
        packets.append(packet(row["sample_id"], row["group"], xyv[:, :2], xyv[:, 2], row["box"],
                              (row["width"], row["height"]), prediction))
    save_json(output / "yolo_packets.json", packets)
    return {"sha256": digest, "pipeline_ap": result["coco_ap"], "diagnostics": result["diagnostics"],
            "latency_ms": result["latency_ms"], "same_pose_localization": summarize(packets), "size": cfg["image_size"]}


def plot_cases(output, rows, data, check):
    by_id = {r["sample_id"]: r for r in rows}
    # Show hard examples for each arm and the largest paired OKS disagreement.
    examples = dict.fromkeys((min(range(len(data["A"])), key=lambda i: data["A"][i]["oks"]),
                              min(range(len(data["B"])), key=lambda i: data["B"][i]["oks"]),
                              max(range(len(data["A"])), key=lambda i: abs(data["B"][i]["oks"] - data["A"][i]["oks"]))))
    details = []
    for i in examples:
        check()
        a, b = data["A"][i], data["B"][i]
        entry = by_id[a["id"]]
        image = cv2.cvtColor(rgb(checked_path(SYRIP_SOURCE, entry["image"])), cv2.COLOR_RGB2BGR)
        height, width = image.shape[:2]
        ratio = 430 / max(height, width)
        small = cv2.resize(image, (round(width * ratio), round(height * ratio)), interpolation=cv2.INTER_AREA)
        parts = []
        for title, points, measured in (("Annotations", a["xy"], None), ("A", a["prediction"], a), ("B", b["prediction"], b)):
            panel = small.copy()
            x, y, w, h = a["box"]
            corner1, corner2 = tuple(np.rint(np.asarray((x, y)) * ratio).astype(int)), tuple(
                np.rint(np.asarray((x + w, y + h)) * ratio).astype(int))
            cv2.rectangle(panel, corner1, corner2, (110, 210, 230), 1, cv2.LINE_AA)
            for j, xy in enumerate(points):
                if a["visibility"][j]:
                    dot = tuple(np.rint(np.asarray(xy) * ratio).astype(int))
                    color = (80, 225, 80) if measured is None else (45, 90, 250) if measured["outside_gt_box"][j] else (230, 165, 50)
                    cv2.circle(panel, dot, 3, color, -1, cv2.LINE_AA)
                    cv2.putText(panel, str(j), (dot[0] + 3, dot[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, .31, color, 1, cv2.LINE_AA)
            panel = cv2.copyMakeBorder(panel, 20, 0, 0, 0, cv2.BORDER_CONSTANT, value=(28, 28, 28))
            caption = title if measured is None else f"{title}, OKS {measured['oks']:.3f}"
            cv2.putText(panel, caption, (7, 15), cv2.FONT_HERSHEY_SIMPLEX, .43, (245, 245, 245), 1, cv2.LINE_AA)
            parts.append(panel)
        file = output / f"validation-example-{i:02}.png"
        if not cv2.imwrite(str(file), cv2.hconcat(parts)):
            raise OSError(f"Could not write {file}")
        details.append({"file": file.name, "sample_id": a["id"],
                        "outside_box": {arm: [COCO17[j] for j, outside in enumerate(row["outside_gt_box"]) if outside]
                                        for arm, row in (("A", a), ("B", b))}})
    return details


def finish(cfg, metadata, rows, records, output, through):
    begin = monotonic()
    check = lambda: guard(cfg, begin, 0, cfg["max_seconds"])
    packets, initial, checkpoint_info = {}, {}, {}
    val_rows = [r for r in rows if r["corrected_role"] == "validation"]
    frames = [rgb(checked_path(SYRIP_SOURCE, row["image"])) for row in val_rows[::5]]
    for arm, record in records.items():
        path = transfer_directory(arm)
        snapshots = {}
        for name in ("best.pt", "last.pt"):
            state = load_checkpoint(path / name)
            epoch = state["epoch"] if name == "best.pt" else len(state["run"]["history"])
            snapshots[name] = {"epoch": epoch, "sha256": sha256(path / name), "path": str((path / name).relative_to(ROOT))}
            if name == "last.pt":
                if epoch != through or not state["optimizer"]["state"] or "rng" not in state:
                    raise ValueError("The final checkpoint is missing its resume state")
                model = initialize_model()
                model.load_state_dict(state["model"], strict=True)
                snapshots[name]["latency"] = cpu_latency(model, frames, cfg, check)
        checkpoint_info[arm] = snapshots
        packets[arm] = read_json(path / f"predictions-{through:02}.json")
        initial[arm] = read_json(path / "predictions-00.json")
    del frames
    yolo = yolo_eval(metadata, packets["A"], output, check)
    intervals = paired_intervals(packets["A"], packets["B"], cfg["seed"], BOOTSTRAPS, check)
    initial_intervals = paired_intervals(initial["A"], initial["B"], cfg["seed"], BOOTSTRAPS, check)
    final = {arm: records[arm]["history"][-1]["metrics"] for arm in records}
    effects = intervals["metrics"]
    anchors = [effects[key]["ci95"] for key in ("mean_oks", "pck_all_17")]
    regressions = [joint for joint in COCO17 if joint.split("_")[-1] in {"wrist", "ankle", "knee", "elbow"}
                   and final["B"]["joint"][joint]["pck_box"]["0.1"] < final["A"]["joint"][joint]["pck_box"]["0.1"] - .02]
    if anchors[0][0] > 0 and anchors[1][0] >= 0 and not regressions:
        decision = "Gain sur cette validation, à répliquer avec des graines supplémentaires avant sélection définitive"
    elif anchors[0][1] < 0 and anchors[1][1] <= 0:
        decision = "Transfert négatif sur cette validation, retenir A parmi les modèles MobileNetV2 testés"
    else:
        decision = "Gain de transfert non établi à budget identique, conserver les deux checkpoints"
    result = {"through_epoch": through, "updates_per_arm": records["A"]["steps"], "initial": {a: r["initial"] for a, r in records.items()},
              "final": final, "yolo": yolo, "bootstrap_final_paired": intervals, "bootstrap_initial_paired": initial_intervals,
              "checkpoints": checkpoint_info, "resource_use": {a: {k: r[k] for k in ("seconds", "peak_rss_mib", "min_free_bytes")}
                                                                  for a, r in records.items()},
              "example_cases": plot_cases(output, val_rows, packets, check),
              "decision": decision, "joint_pck_regressions_above_2pp": regressions,
              "future_domain_experiment": "Une ablation avec et sans adaptation de domaine nécessite une cohorte de sources qualifiées, le même budget supervisé réel et un suivi des erreurs sur fond, des poignets et des chevilles.",
              "selection_scope": "fixed matched horizon for A/B, best mean OKS / PCK retained separately",
              "pck_definition": "ground-truth square-root box area or midpoint shoulders to midpoint hips; missing points count as misses",
              "nme_definition": "mean distance normalized by ground-truth square-root box area on covered joints",
              "ap_scope": "A/B localization-only, one prediction per supplied image, ranked by uncalibrated heatmap peak concentration; YOLO genuine detection and pose AP"}
    save_json(output / "comparison.json", result)
    print("Comparaison finale à budget identique", result["updates_per_arm"], "mises à jour", flush=True)
    print("A", metrics_line(final["A"]), "\nB", metrics_line(final["B"]), flush=True)
    print("YOLO pipeline", yolo["pipeline_ap"], "couverture", yolo["diagnostics"]["coverage"],
          "PCK compatible", yolo["same_pose_localization"]["all_17"]["pck_box"]["0.1"], flush=True)
    print("Intervalles appariés par groupes de provenance", intervals, flush=True)
    print("Articulation | A puis B puis YOLO, erreur moyenne et P50/P90/P99 en px")
    for index, name in enumerate(COCO17):
        joints = [r["joint"][name] for r in (final["A"], final["B"], yolo["same_pose_localization"])]
        print(index, name, " | ".join(str((round(j["mean_px"], 2), [round(v, 2) for v in j["p50_p90_p99_px"]]))
                                      if j.get("mean_px") is not None else "indisponible" for j in joints))
    print("Ressources", result["resource_use"], flush=True)
    print("Checkpoints et latence", checkpoint_info, flush=True)
    print("Décision", decision, "régressions distales", regressions, flush=True)
    print("Phase ultérieure", result["future_domain_experiment"], flush=True)


def orchestrate(cfg, metadata, rows, resume=False):
    output = transfer_directory("comparison")
    paths = {arm: transfer_directory(arm) for arm in NAMES}
    decision_file = output / "stage_decision.json"
    if resume:
        if not output.is_dir() or (output / "comparison.json").exists():
            raise ValueError("No incomplete campaign to resume")
    else:
        if output.exists() or any(path.exists() for path in paths.values()):
            raise FileExistsError("A transfer run already exists")
        output.mkdir()
    for through in (0, HORIZON, HORIZON * 2):
        if through > HORIZON and not read_json(decision_file)["partial_unfreeze"]:
            break
        for arm, path in paths.items():
            command = [sys.executable, "-B", __file__, "--authorize", "--worker", arm, "--through", str(through)]
            if (path / "last.pt").exists():
                if len(load_checkpoint(path / "last.pt")["run"]["history"]) > through:
                    continue
                command.append("--resume")
            subprocess.run(command, check=True, timeout=cfg["max_seconds"])
        if through == HORIZON and not decision_file.exists():
            decision = head_decision(pair_records(HORIZON))
            save_json(decision_file, decision)
            print("Décision commune de dégel", decision, flush=True)
    executed = HORIZON * 2 if read_json(decision_file)["partial_unfreeze"] else HORIZON
    finish(cfg, metadata, rows, pair_records(executed), output, executed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--authorize", action="store_true")
    parser.add_argument("--worker", choices=NAMES)
    parser.add_argument("--through", type=int, choices=(0, HORIZON, HORIZON * 2))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.worker:
        if not args.authorize or args.through is None or args.preflight:
            parser.error("An authorized fixed-stage worker is required")
        if args.through > HORIZON and not read_json(transfer_directory("comparison") /
                                                     "stage_decision.json")["partial_unfreeze"]:
            raise ValueError("The common head-stage criteria did not authorize unfreezing")
        run_arm(args.worker, args.through, args.resume)
        return
    if not args.preflight and not args.authorize:
        parser.error("Run --preflight or explicitly authorize the comparison")
    if subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() != "aya-pose-estimation":
        raise ValueError("Use the project pose estimation branch")
    cfg, metadata, rows = inputs()
    preflight(cfg, metadata, rows)
    if args.authorize:
        orchestrate(cfg, metadata, rows, resume=args.resume)


if __name__ == "__main__":
    main()
