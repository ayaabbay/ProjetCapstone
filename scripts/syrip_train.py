"""Check, probe or explicitly start the local pretrained SyRIP pilot."""

import argparse
import copy
import importlib.metadata
import json
from pathlib import Path
import random
import resource
import shutil
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.data.common import check_disk_space, sha256
from src.data.syrip_finetuning import (
    MINIMUM_SPACE, load_model, loss_batch, pilot_views, predict, raw_bgr, run_directory, settings,
)
from src.data.syrip_pose_metrics import evaluate
from src.data.syrip_yolo import batch_loader


def configure_model(model, cfg, freeze_layers):
    net = model.model.float().cpu()
    if net.is_fused():
        raise ValueError("An unfused pretrained model with BatchNorm is required for fine-tuning")
    net.model[-1].kpt_shape = [17, 3]  # The pinned loss selects COCO sigmas using a list comparison.
    net.args = SimpleNamespace(**cfg["loss"])
    if hasattr(net, "criterion"):
        del net.criterion
    for name, param in net.named_parameters():
        frozen = name.split(".")[0] == "model" and int(name.split(".")[1]) < freeze_layers
        param.requires_grad_(not (frozen or ".dfl." in name))
    return net


def forward_loss(net, batch):
    loss, components = net.loss(loss_batch(batch))
    if components.numel() != 5 or not torch.isfinite(loss).all() or not torch.isfinite(components).all():
        raise ValueError("Invalid YOLO pose loss")
    return loss.sum() / len(batch["image"]), components


def save_record(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_weights(net, path, cfg, epoch):
    snapshot = copy.deepcopy(net).eval()
    if hasattr(snapshot, "criterion"):
        del snapshot.criterion
    temporary = path.with_suffix(".tmp")
    torch.save({"model": snapshot, "epoch": epoch, "version": cfg["ultralytics_version"],
                "train_args": {"task": "pose", "imgsz": cfg["image_size"]}}, temporary)
    temporary.replace(path)
    return sha256(path)


def preflight(weights, cfg, diagnostic):
    model, digest = load_model(weights, cfg, baseline=True)
    net = configure_model(model, cfg, 0).eval()
    batch = next(iter(batch_loader(diagnostic, batch_size=cfg["batch_size"], seed=cfg["seed"])))
    started = time.monotonic()
    with torch.no_grad():
        loss, components = forward_loss(net, batch)
    elapsed = time.monotonic() - started
    started = time.monotonic()
    _, detections = predict(model, raw_bgr(diagnostic.rows[0]), cfg)
    print(json.dumps({"sha256": digest, "train_batch": list(batch["image"].shape),
                      "loss": float(loss), "loss_components": components.tolist(),
                      "forward_loss_seconds": elapsed, "one_image_end_to_end_seconds": time.monotonic() - started,
                      "peak_rss_mib_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
                      "predictions": len(detections),
                      "optimizer_updates": 0}, indent=2))


def train(weights, stage, name, cfg, train_view, selection_view):
    started = time.monotonic()
    options = cfg[stage]
    importlib.metadata.version("pycocotools")
    model, digest = load_model(weights, cfg, baseline=True)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    net = configure_model(model, cfg, options["freeze_layers"])
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, **cfg["optimizer"])
    loader = batch_loader(train_view, batch_size=cfg["batch_size"], shuffle=True, seed=cfg["seed"])
    output = run_directory(name)
    record_path = output / "run.json"
    last = output / "last.pt"
    history, losses = [], []
    record = {"stage": stage, "status": "running", "source_sha256": digest, "config": cfg,
              "train": len(train_view), "evaluated": len(selection_view),
              "trainable_parameters": sum(p.numel() for p in params), "checkpoints": {}, "epochs": history,
              "python": sys.version, "torch": torch.__version__, "updates": 0}
    save_record(record_path, record)
    deadline = started + options["seconds"]
    minimum_free_bytes = shutil.disk_usage(ROOT).free
    best = -1.0

    def guard():
        nonlocal minimum_free_bytes
        disk = check_disk_space(ROOT, MINIMUM_SPACE + 64 * 1024**2)
        minimum_free_bytes = min(minimum_free_bytes, disk["free_bytes"])
        if time.monotonic() >= deadline:
            raise TimeoutError("Configured time budget reached")

    step_log = (output / "steps.jsonl").open("x", encoding="utf-8", buffering=1)
    try:
        for epoch in range(1, options["epochs"] + 1):
            net.train()
            for layer in list(net.model)[:options["freeze_layers"]]:
                layer.eval()
            for group in optimizer.param_groups:
                decay = (epoch - 1) / max(1, options["epochs"] - 1)
                group["lr"] = cfg["optimizer"]["lr"] * (1 - decay * (1 - options.get("final_lr_factor", 1)))
            epoch_losses = []
            for batch in loader:
                guard()
                if record["updates"] >= options["max_steps"]:
                    raise RuntimeError("Configured optimizer step budget reached")
                step_started = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                loss, components = forward_loss(net, batch)
                loss.backward()
                gradients = [p.grad for p in params if p.grad is not None]
                if not gradients or any(not torch.isfinite(g).all() for g in gradients):
                    raise ValueError("Nonfinite or absent gradients")
                guard()
                optimizer.step()
                if any(not torch.isfinite(p).all() for p in params):
                    raise ValueError("Nonfinite updated parameters")
                record["updates"] += 1
                loss_value = float(loss.detach())
                epoch_losses.append(loss_value)
                now = time.monotonic()
                step_log.write(json.dumps({
                    "update": record["updates"], "epoch": epoch, "loss": loss_value,
                    "loss_components": dict(zip(("box", "pose", "kobj", "cls", "dfl"), components.tolist(), strict=True)),
                    "compute_seconds": now - step_started, "elapsed_seconds": now - started,
                }, allow_nan=False) + "\n")
            losses.extend(epoch_losses)
            history.append({"epoch": epoch, "loss_mean": float(np.mean(epoch_losses))})
            if stage == "diagnostic" and epoch < options["epochs"]:
                continue
            guard()
            record["checkpoints"]["last.pt"] = save_weights(net, last, cfg, epoch)
            save_record(record_path, record)
            evaluation_model, _ = load_model(last, cfg)
            metrics = evaluate(evaluation_model, selection_view.rows, cfg, guard=guard)
            guard()
            score = metrics["coco_ap"]["keypoints"]["ap50_95"]
            history[-1]["pose_ap50_95"] = score
            save_record(output / f"epoch_{epoch:03d}_metrics.json", metrics)
            if stage == "fit" and score > best:
                best = score
                temporary = output / "best.tmp"
                shutil.copyfile(last, temporary)
                temporary.replace(output / "best.pt")
                record["checkpoints"]["best.pt"] = record["checkpoints"]["last.pt"]
                record["best_epoch"] = epoch
            save_record(record_path, record)
            print(json.dumps(history[-1]), flush=True)
        if stage == "diagnostic":
            first, final = float(np.mean(losses[:10])), float(np.mean(losses[-10:]))
            stats = metrics["diagnostics"]
            rmse = stats["labeled"]["rmse_letterbox_normalized_matched"]
            record["diagnostic"] = {
                "first_10_loss": first, "last_10_loss": final, "rmse": rmse, "coverage": stats["coverage"],
                "passed": first > 0 and final <= 0.5 * first and stats["coverage"] == 1 and rmse is not None and rmse <= 0.03,
            }
        record["status"] = "complete"
    except (Exception, KeyboardInterrupt) as error:
        record["status"] = "stopped"
        record["error"] = str(error)
        raise
    finally:
        step_log.close()
        free_bytes = shutil.disk_usage(ROOT).free
        record["resources"] = {
            "elapsed_seconds": time.monotonic() - started,
            "peak_rss_mib_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
            "minimum_free_bytes": min(minimum_free_bytes, free_bytes),
            "final_free_bytes": free_bytes,
        }
        save_record(record_path, record)
    print(f"Run record: {record_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Verify manifests and prepared tensors without model or dependencies")
    commands.add_parser("preflight", help="Compute the loss on one batch without gradients or optimizer updates").add_argument(
        "--weights", type=Path, required=True
    )
    fit = commands.add_parser("train")
    fit.add_argument("--weights", type=Path, required=True)
    fit.add_argument("--stage", choices=("diagnostic", "fit"), required=True)
    fit.add_argument("--run", required=True)
    fit.add_argument("--authorize-training", action="store_true")
    args = parser.parse_args()
    if args.command == "train" and not args.authorize_training:
        parser.error("Explicit --authorize-training is required to perform optimizer updates")
    cfg = settings()
    train_view, validation, diagnostic = pilot_views(cfg)
    if args.command == "check":
        shapes = {}
        for name, view in (("train", train_view), ("validation", validation), ("diagnostic", diagnostic)):
            batch = next(iter(batch_loader(view, batch_size=cfg["batch_size"], seed=cfg["seed"])))
            shapes[name] = {"examples": len(view), "batch": {k: list(v.shape) for k, v in loss_batch(batch).items()}}
        print(json.dumps(shapes, indent=2))
    elif args.command == "preflight":
        preflight(args.weights, cfg, diagnostic)
    elif args.stage == "diagnostic":
        train(args.weights, args.stage, args.run, cfg, diagnostic, diagnostic)
    else:
        train(args.weights, args.stage, args.run, cfg, train_view, validation)


if __name__ == "__main__":
    main()
