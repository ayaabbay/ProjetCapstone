"""Train only the visibility head while keeping HRNet localization frozen."""
from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .dataset import FaceCropDataset
from .hrnet_vis import HRNetWithVisibility
from .hrnet_vis_frozen import (
    HRNetWithVisibilityFrozen,
    load_localization_checkpoint,
)
from .heatmap import decode_heatmaps
from .train_visibility import (
    OcclusionTrainingDataset,
    _collate,
    _operating_metrics,
    balanced_visibility_bce,
    evaluate_for_selection,
    normalize_images,
    seed_everything,
)


HISTORY_FIELDS = (
    "epoch",
    "train_visibility_loss",
    "validation_visibility_loss",
    "validation_nose_ir_auroc",
    "validation_mouth_ir_auroc",
    "validation_mean_ir_auroc",
    "epoch_seconds",
)


def build_frozen_model(config, root: Path, device):
    model = HRNetWithVisibilityFrozen(
        int(config["model"]["num_landmarks"]),
        visible_bias=float(config["model"]["visible_bias"]),
    ).to(device)
    checkpoint = Path(root) / config["model"]["localization_checkpoint"]
    load_localization_checkpoint(model, checkpoint)
    model.freeze_localization()
    if any(parameter.requires_grad for parameter in model.hrnet.parameters()):
        raise RuntimeError("Localization parameters must all be frozen")
    return model


@torch.inference_mode()
def verify_heatmap_identity(config, root: Path, device, sample_count=20):
    """Verify frozen wrapper heatmaps against the original checkpoint."""
    if sample_count != 20:
        raise ValueError("The required heatmap identity check uses 20 crops")
    dataset = FaceCropDataset(
        "validation",
        out_size=int(config["crop"]["out_size"]),
        margin=float(config["crop"]["margin"]),
        augment=False,
        seed=int(config["seed"]),
    )
    if len(dataset) < sample_count:
        raise ValueError(f"Expected at least {sample_count} validation crops")
    frozen = build_frozen_model(config, root, device).eval()
    original = HRNetWithVisibility(
        int(config["model"]["num_landmarks"])
    ).to(device).eval()
    load_localization_checkpoint(
        original, Path(root) / config["model"]["localization_checkpoint"]
    )
    images = torch.stack([dataset[index]["image"] for index in range(sample_count)])
    images = normalize_images(images.to(device))
    expected, _ = original(images)
    actual, _ = frozen(images)
    maximum_difference = float((expected - actual).abs().max().cpu())
    if not math.isfinite(maximum_difference) or maximum_difference > 1e-6:
        raise RuntimeError(
            "Frozen localization heatmap identity failed: "
            f"maximum absolute difference {maximum_difference:.9g} > 1e-6"
        )
    expected_points, _ = decode_heatmaps(
        expected.detach().cpu().numpy(), input_size=int(config["crop"]["out_size"])
    )
    actual_points, _ = decode_heatmaps(
        actual.detach().cpu().numpy(), input_size=int(config["crop"]["out_size"])
    )
    nme_difference = float(np.max(np.abs(expected_points - actual_points)))
    result = {
        "role": "validation",
        "sample_count": sample_count,
        "maximum_heatmap_absolute_difference": maximum_difference,
        "maximum_decoded_point_absolute_difference": nme_difference,
        "identical_within_tolerance": maximum_difference <= 1e-6,
        "test_partition_read": False,
    }
    report_dir = Path(root) / config["paths"]["training_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "heatmap_identity.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


def _selection_thresholds(validation, config):
    records = validation["selection_records"]
    output = {}
    for target_fpr in config["selection"]["target_false_alarm_rates"]:
        key = f"{float(target_fpr):.2f}"
        output[key] = {}
        for region in ("nose", "mouth"):
            metrics = _operating_metrics(
                records,
                region,
                float(target_fpr),
                int(config["selection"]["folds"]),
            )
            output[key][region] = metrics["threshold_by_fold"]
    return output


def _save_checkpoint(path, model, optimizer, scheduler, epoch, best, thresholds, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": int(epoch),
            "best_epoch": int(best["epoch"]),
            "best_selection_score": best["score"],
            "best_synthetic_auroc": best["score"],
            "thresholds_by_fpr": thresholds,
            "config": config,
            "seed": int(config["seed"]),
            "localization_frozen": True,
        },
        temporary,
    )
    temporary.replace(path)


def _load_history(path, resume):
    if not path.exists():
        if resume:
            raise FileNotFoundError(f"Cannot resume without history file: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(HISTORY_FIELDS)
        return []
    if not resume:
        raise FileExistsError(f"Refusing to overwrite frozen history: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != HISTORY_FIELDS:
            raise ValueError("Frozen visibility history has an unexpected schema")
        return list(reader)


def _write_history_plots(history_path, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with history_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    epochs = [int(row["epoch"]) for row in rows]
    for filename, fields, ylabel in (
        ("loss.png", ("train_visibility_loss", "validation_visibility_loss"),
         "Visibility BCE"),
        ("auroc.png", ("validation_nose_ir_auroc", "validation_mouth_ir_auroc"),
         "Validation AUROC (full IR-like)"),
    ):
        figure, axis = plt.subplots(figsize=(7, 4))
        for field in fields:
            axis.plot(epochs, [float(row[field]) for row in rows], label=field)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_dir / filename, dpi=140)
        plt.close(figure)


def _load_resume(model, optimizer, scheduler, path, config, history_rows):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("seed") != int(config["seed"]):
        raise ValueError("Resume checkpoint seed differs from the current config")
    if not checkpoint.get("localization_frozen"):
        raise ValueError("Resume checkpoint does not record frozen localization")
    result = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Resume checkpoint model mismatch: {result}")
    model.freeze_localization()
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    start_epoch = int(checkpoint["epoch"]) + 1
    epochs = [int(row["epoch"]) for row in history_rows]
    if epochs != list(range(1, start_epoch + 1)):
        raise ValueError("Resume checkpoint and history epochs do not match")
    return start_epoch, {
        "epoch": int(checkpoint["best_epoch"]),
        "score": checkpoint.get("best_selection_score"),
    }, checkpoint.get("thresholds_by_fpr")


def _training_loss(model, batch, config, device):
    images = normalize_images(batch["image"].to(device))
    _, logits = model(images)
    return balanced_visibility_bce(
        logits,
        batch["visibility_target"].to(device),
        batch["visibility_mask"].to(device),
        config["training"],
    )


def run_smoke(config, root: Path, device):
    seed_everything(int(config["seed"]))
    if device.type == "cpu" and config["training"].get("cpu_threads"):
        torch.set_num_threads(int(config["training"]["cpu_threads"]))
    model = build_frozen_model(config, root, device)
    base = FaceCropDataset(
        "train",
        out_size=int(config["crop"]["out_size"]),
        margin=float(config["crop"]["margin"]),
        augment=True,
        seed=int(config["seed"]),
    )
    count = int(config["smoke"]["sample_count"])
    if count != 16 or len(base) < count:
        raise ValueError("Smoke test requires 16 training samples")
    train_data = OcclusionTrainingDataset(base, config["training"], int(config["seed"]))
    train_data.set_epoch(0)
    batch = next(iter(DataLoader(
        Subset(train_data, range(count)),
        batch_size=count,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate,
    )))
    optimizer = torch.optim.Adam(
        model.visibility_head.parameters(),
        lr=float(config["training"]["learning_rate"]),
    )

    def measure():
        model.eval()
        with torch.no_grad():
            loss, _ = _training_loss(model, batch, config, device)
        return float(loss)

    before = measure()
    iterations = int(config["smoke"]["iterations"])
    if iterations != 30:
        raise ValueError("Smoke test is fixed at 30 iterations")
    model.train()
    started = time.perf_counter()
    for iteration in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = _training_loss(model, batch, config, device)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite smoke loss at iteration {iteration + 1}")
        loss.backward()
        optimizer.step()
    seconds = time.perf_counter() - started
    after = measure()
    if not after < before:
        raise RuntimeError(
            f"Smoke visibility loss did not decrease: {before} -> {after}"
        )

    path = Path(root) / config["paths"]["smoke_checkpoint"]
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, path)
    restored = HRNetWithVisibilityFrozen(
        int(config["model"]["num_landmarks"]),
        visible_bias=float(config["model"]["visible_bias"]),
    ).to(device).eval()
    payload = torch.load(path, map_location=device, weights_only=True)
    restored.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    sample = normalize_images(batch["image"][:1].to(device))
    with torch.inference_mode():
        original_outputs = model(sample)
        restored_outputs = restored(sample)
    identical = all(
        torch.equal(expected, actual)
        for expected, actual in zip(original_outputs, restored_outputs)
    )
    if not identical:
        raise RuntimeError("Smoke checkpoint did not reload identically")
    result = {
        "role": "train",
        "seed": int(config["seed"]),
        "sample_count": count,
        "iterations": iterations,
        "visibility_loss_before": before,
        "visibility_loss_after": after,
        "visibility_loss_decreased": True,
        "seconds_total": seconds,
        "seconds_per_iteration": seconds / iterations,
        "checkpoint_reloaded_identically": identical,
        "checkpoint": str(path),
    }
    report_dir = Path(root) / config["paths"]["training_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "smoke_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)
    return result


def train_visibility_frozen(config, root: Path, device, resume_path=None):
    seed = int(config["seed"])
    seed_everything(seed)
    if device.type == "cpu" and config["training"].get("cpu_threads"):
        torch.set_num_threads(int(config["training"]["cpu_threads"]))
    for phase in ("training", "selection"):
        if "patch_copy" in config[phase]["textures"]:
            raise ValueError(f"patch_copy is forbidden in {phase}")
    output_dir = Path(root) / config["paths"]["training_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.csv"
    history = _load_history(history_path, resume_path is not None)
    model = HRNetWithVisibilityFrozen(
        int(config["model"]["num_landmarks"]),
        visible_bias=float(config["model"]["visible_bias"]),
    ).to(device)
    if resume_path is None:
        load_localization_checkpoint(
            model, Path(root) / config["model"]["localization_checkpoint"]
        )
        start_epoch = 0
        best = {"epoch": -1, "score": None}
        best_thresholds = None
    else:
        model.freeze_localization()
    optimizer = torch.optim.Adam(
        model.visibility_head.parameters(),
        lr=float(config["training"]["learning_rate"]),
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(epoch) for epoch in config["training"]["milestones"]],
        gamma=float(config["training"]["scheduler_gamma"]),
    )
    if resume_path is not None:
        start_epoch, best, best_thresholds = _load_resume(
            model, optimizer, scheduler, Path(resume_path), config, history
        )
    completed_epochs = int(history[-1]["epoch"]) if history else start_epoch
    model.freeze_localization()
    base = FaceCropDataset(
        "train",
        out_size=int(config["crop"]["out_size"]),
        margin=float(config["crop"]["margin"]),
        augment=True,
        seed=seed,
    )
    train_data = OcclusionTrainingDataset(base, config["training"], seed)
    loader = DataLoader(
        train_data,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(config["training"].get("num_workers", 0)),
        collate_fn=_collate,
        generator=torch.Generator().manual_seed(seed + start_epoch),
    )
    best_path = Path(root) / config["paths"]["best_checkpoint"]
    last_path = Path(root) / config["paths"]["last_checkpoint"]
    for epoch in range(start_epoch, int(config["training"]["epochs"])):
        started = time.perf_counter()
        train_data.set_epoch(epoch)
        model.train()
        loss_sum, batches = 0.0, 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss, _ = _training_loss(model, batch, config, device)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite training loss at epoch {epoch + 1}")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
            batches += 1
        if not batches:
            raise ValueError("Training loader produced no batches")
        if any(parameter.grad is not None for parameter in model.hrnet.parameters()):
            raise RuntimeError("A frozen localization parameter received a gradient")

        validation = evaluate_for_selection(model, config, seed, device)
        val_loss = float(validation["validation_visibility_loss"])
        for loss_name in (
            "validation_visibility_loss",
            "validation_heatmap_loss",
            "validation_total_loss",
        ):
            if not math.isfinite(float(validation[loss_name])):
                raise RuntimeError(
                    f"Non-finite {loss_name} at epoch {epoch + 1}"
                )
        score = validation["synthetic_mean_ir_auroc"]
        if score is None or not math.isfinite(float(score)):
            raise RuntimeError("Validation selection AUROC is undefined or non-finite")
        thresholds = _selection_thresholds(validation, config)
        improved = best["score"] is None or float(score) > float(best["score"])
        if improved:
            best = {"epoch": epoch + 1, "score": float(score)}
            best_thresholds = thresholds
        scheduler.step()
        epoch_seconds = time.perf_counter() - started
        row = {
            "epoch": epoch + 1,
            "train_visibility_loss": loss_sum / batches,
            "validation_visibility_loss": val_loss,
            "validation_nose_ir_auroc": validation["synthetic_auroc"]["nose"],
            "validation_mouth_ir_auroc": validation["synthetic_auroc"]["mouth"],
            "validation_mean_ir_auroc": float(score),
            "epoch_seconds": epoch_seconds,
        }
        with history_path.open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=HISTORY_FIELDS).writerow(row)
        completed_epochs = epoch + 1
        best_payload = {
            "epoch": best["epoch"],
            "score": best["score"],
        }
        _save_checkpoint(
            last_path, model, optimizer, scheduler, epoch, best_payload,
            best_thresholds, config,
        )
        if improved:
            _save_checkpoint(
                best_path, model, optimizer, scheduler, epoch, best_payload,
                best_thresholds, config,
            )
            serializable = {
                key: value
                for key, value in validation.items()
                if key not in ("selection_records", "clean_scores", "clean_nme_values")
            }
            serializable["epoch"] = epoch + 1
            (output_dir / "best_validation_selection.json").write_text(
                json.dumps(serializable, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        _write_history_plots(history_path, output_dir)
        print(
            f"epoch {epoch + 1}/{config['training']['epochs']} "
            f"train_bce={row['train_visibility_loss']:.6f} "
            f"validation_bce={val_loss:.6f} "
            f"nose_AUROC={row['validation_nose_ir_auroc']:.6f} "
            f"mouth_AUROC={row['validation_mouth_ir_auroc']:.6f} "
            f"mean_IR_AUROC={score:.6f} best_epoch={best['epoch']} "
            f"seconds={epoch_seconds:.1f}",
            flush=True,
        )
    result = {
        "epochs_completed": completed_epochs,
        "best_epoch": int(best["epoch"]),
        "best_selection_score": best["score"],
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "history_csv": str(history_path),
        "divergence_stopped": False,
        "test_partition_read": False,
    }
    (output_dir / "training_result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


__all__ = [
    "build_frozen_model",
    "verify_heatmap_identity",
    "run_smoke",
    "train_visibility_frozen",
]
