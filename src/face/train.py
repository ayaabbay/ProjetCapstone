"""Training and smoke-test routines for the HRNet face-landmark model."""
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
from .heatmap import decode_heatmaps, nme
from .hrnet import build_hrnet_w18, load_pretrained


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_HISTORY_FIELDS = [
    "epoch",
    "train_loss",
    "validation_loss",
    "validation_nme_median",
    "validation_nme_mean",
    "validation_failure_rate_008",
    "validation_failure_rate_010",
    "epoch_seconds",
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def collate_face(samples):
    """Stack tensor fields while retaining per-sample metadata as a list."""
    tensor_keys = [key for key, value in samples[0].items() if torch.is_tensor(value)]
    batch = {key: torch.stack([sample[key] for sample in samples]) for key in tensor_keys}
    batch["metadata"] = [sample["metadata"] for sample in samples]
    return batch


def normalize_images(images: torch.Tensor) -> torch.Tensor:
    mean = _MEAN.to(device=images.device, dtype=images.dtype)
    std = _STD.to(device=images.device, dtype=images.dtype)
    return (images - mean) / std


def weighted_heatmap_mse(prediction: torch.Tensor, target: torch.Tensor,
                         target_weight: torch.Tensor) -> torch.Tensor:
    """Compute per-landmark spatial MSE weighted by visible target points."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("prediction and target must have matching [B,N,H,W] shapes")
    if target_weight.shape != prediction.shape[:2]:
        raise ValueError("target_weight must have shape [B,N]")
    weights = target_weight.to(dtype=prediction.dtype)
    per_landmark = (prediction - target).square().mean(dim=(-2, -1))
    denominator = weights.sum()
    if denominator.item() <= 0:
        raise ValueError("A batch must contain at least one positively weighted landmark")
    return (per_landmark * weights).sum() / denominator


def _nmes_from_batch(predictions, batch):
    decoded, _ = decode_heatmaps(
        predictions.detach().cpu().numpy(), input_size=256
    )
    targets = batch["keypoints_crop"].cpu().numpy()
    masks = batch["loss_mask"].cpu().numpy().astype(bool)
    return [
        nme(decoded[index], targets[index], masks[index])
        for index in range(len(decoded))
    ]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_total = 0.0
    sample_count = 0
    nmes = []
    for batch in loader:
        images = batch["image"].to(device)
        targets = batch["heatmaps"].to(device)
        weights = batch["target_weight"].to(device)
        predictions = model(normalize_images(images))
        loss = weighted_heatmap_mse(predictions, targets, weights)
        batch_size = len(images)
        loss_total += float(loss.item()) * batch_size
        sample_count += batch_size
        nmes.extend(_nmes_from_batch(predictions, batch))
    if sample_count == 0:
        raise ValueError("Cannot evaluate an empty dataset")
    values = np.asarray(nmes, dtype=np.float64)
    return {
        "loss": loss_total / sample_count,
        "nme_mean": float(values.mean()),
        "nme_median": float(np.median(values)),
        "failure_rate_008": float(np.mean(values > 0.08)),
        "failure_rate_010": float(np.mean(values > 0.10)),
        "sample_count": sample_count,
    }


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _load_checkpoint(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("model_state_dict"), dict
    ):
        raise ValueError(f"Not a face training checkpoint: {path}")
    return checkpoint


def _checkpoint_payload(
    model,
    optimizer,
    scheduler,
    epoch,
    best_median,
    best_failure,
    best_mean,
    best_mean_epoch,
    config,
    seed,
):
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "best_validation_nme_median": best_median,
        "best_validation_failure_rate_008": best_failure,
        "best_validation_nme_mean": best_mean,
        "best_validation_nme_mean_epoch": best_mean_epoch,
        "config": config,
        "seed": seed,
    }


def _load_history(history_path: Path, resuming: bool):
    if not history_path.exists():
        if resuming:
            raise FileNotFoundError(f"Resume history not found: {history_path}")
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(_HISTORY_FIELDS)
        return []

    if not resuming:
        raise FileExistsError(f"Refusing to overwrite existing history: {history_path}")

    with history_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required_fields = {
            "epoch",
            "train_loss",
            "validation_loss",
            "validation_nme_median",
            "validation_nme_mean",
            "validation_failure_rate_008",
        }
        if not reader.fieldnames or not required_fields.issubset(reader.fieldnames):
            raise ValueError(f"History has an invalid header: {history_path}")
        existing_fields = list(reader.fieldnames)
        rows = list(reader)

    for row in rows:
        for field in _HISTORY_FIELDS:
            row.setdefault(field, "")

    if existing_fields != _HISTORY_FIELDS:
        temporary_path = history_path.with_suffix(history_path.suffix + ".tmp")
        try:
            with temporary_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=_HISTORY_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            temporary_path.replace(history_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
    return rows


def _divergence_state(history_rows):
    minimum = math.inf
    consecutive = 0
    for row in history_rows:
        value_text = row.get("validation_loss", "")
        if not value_text:
            continue
        value = float(value_text)
        if not math.isfinite(value):
            raise ValueError("History contains a non-finite validation loss")
        minimum = min(minimum, value)
        consecutive = consecutive + 1 if value > 2 * minimum else 0
    return minimum, consecutive


def _load_pretrained_or_resume(
    model, optimizer, scheduler, pretrained_path, resume_path, history_rows
):
    if resume_path is None:
        load_pretrained(model, pretrained_path)
        return 0, math.inf, math.inf, math.inf, -1

    checkpoint = _load_checkpoint(resume_path)
    incompatible = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    print(f"missing_keys: {list(incompatible.missing_keys)}")
    print(f"unexpected_keys: {list(incompatible.unexpected_keys)}")
    if "optimizer_state_dict" not in checkpoint or "scheduler_state_dict" not in checkpoint:
        raise ValueError("Resume checkpoint does not contain optimizer and scheduler state")
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    start_epoch = int(checkpoint["epoch"]) + 1
    expected_epochs = list(range(1, start_epoch + 1))
    recorded_epochs = [int(row["epoch"]) for row in history_rows]
    if recorded_epochs != expected_epochs:
        raise ValueError(
            "History/checkpoint mismatch: expected epochs "
            f"{expected_epochs}, found {recorded_epochs}"
        )

    best_mean = checkpoint.get("best_validation_nme_mean")
    best_mean_epoch = checkpoint.get("best_validation_nme_mean_epoch")
    if best_mean is None or best_mean_epoch is None:
        available = [
            row for row in history_rows
            if row.get("validation_nme_mean", "")
        ]
        if not available:
            raise ValueError("Cannot recover the best validation NME mean from history")
        best_row = min(available, key=lambda row: float(row["validation_nme_mean"]))
        best_mean = float(best_row["validation_nme_mean"])
        best_mean_epoch = int(best_row["epoch"]) - 1

    return (
        start_epoch,
        float(checkpoint["best_validation_nme_median"]),
        float(checkpoint["best_validation_failure_rate_008"]),
        float(best_mean),
        int(best_mean_epoch),
    )


def train_model(config: dict, root: Path, device: torch.device, resume_path=None):
    seed = int(config["seed"])
    seed_everything(seed)
    crop = config["crop"]
    training = config["training"]
    paths = config["paths"]
    history_path = _resolve(root, paths["history_csv"])
    history_rows = _load_history(history_path, resuming=resume_path is not None)
    model = build_hrnet_w18(config["model"]["num_landmarks"]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training.get("weight_decay", 0.0)),
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(value) for value in training["milestones"]],
        gamma=float(training["scheduler_gamma"]),
    )
    pretrained_path = _resolve(root, paths["pretrained"])
    (
        start_epoch,
        best_median,
        best_failure,
        best_mean,
        best_mean_epoch,
    ) = _load_pretrained_or_resume(
        model, optimizer, scheduler, pretrained_path, resume_path, history_rows
    )

    train_dataset = FaceCropDataset(
        "train", out_size=int(crop["out_size"]), margin=float(crop["margin"]),
        augment=bool(config["augmentation"]["enabled"]), seed=seed,
        augmentation_config=config["augmentation"],
    )
    validation_dataset = FaceCropDataset(
        "validation", out_size=int(crop["out_size"]), margin=float(crop["margin"]),
        augment=False, seed=seed,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        num_workers=int(training.get("num_workers", 0)),
        collate_fn=collate_face,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        num_workers=int(training.get("num_workers", 0)),
        collate_fn=collate_face,
    )

    reports_dir = _resolve(root, paths["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    best_path = _resolve(root, paths["best_checkpoint"])
    last_path = _resolve(root, paths["last_checkpoint"])
    best_mean_path = best_path.with_name("face_hrnet_best_mean.pth")
    best_path.parent.mkdir(parents=True, exist_ok=True)
    last_path.parent.mkdir(parents=True, exist_ok=True)
    if resume_path is not None and not best_mean_path.exists():
        if best_mean_epoch != int(_load_checkpoint(resume_path)["epoch"]):
            raise FileNotFoundError(
                "The historical best-mean weights are unavailable; refusing to "
                "create face_hrnet_best_mean.pth from a non-best epoch"
            )
        initial_mean_checkpoint = _checkpoint_payload(
            model,
            optimizer,
            scheduler,
            int(best_mean_epoch),
            best_median,
            best_failure,
            best_mean,
            best_mean_epoch,
            config,
            seed,
        )
        torch.save(initial_mean_checkpoint, best_mean_path)

    best_validation_loss, consecutive_divergence_epochs = _divergence_state(history_rows)
    for epoch in range(start_epoch, int(training["epochs"])):
        epoch_started = time.perf_counter()
        train_dataset.set_epoch(epoch)
        model.train()
        train_loss_total = 0.0
        train_samples = 0
        for batch in train_loader:
            images = batch["image"].to(device)
            targets = batch["heatmaps"].to(device)
            weights = batch["target_weight"].to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(normalize_images(images))
            loss = weighted_heatmap_mse(predictions, targets, weights)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite training loss at epoch {epoch + 1}")
            loss.backward()
            optimizer.step()
            count = len(images)
            train_loss_total += float(loss.item()) * count
            train_samples += count

        validation = evaluate(model, validation_loader, device)
        train_loss = train_loss_total / train_samples
        if not math.isfinite(train_loss) or not math.isfinite(validation["loss"]):
            raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}")
        epoch_seconds = time.perf_counter() - epoch_started
        row = [
            epoch + 1,
            train_loss,
            validation["loss"],
            validation["nme_median"],
            validation["nme_mean"],
            validation["failure_rate_008"],
            validation["failure_rate_010"],
            epoch_seconds,
        ]
        with history_path.open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=_HISTORY_FIELDS).writerow(
                dict(zip(_HISTORY_FIELDS, row))
            )

        current_score = (
            validation["nme_median"], validation["failure_rate_008"]
        )
        best_score = (best_median, best_failure)
        is_best = current_score < best_score
        if is_best:
            best_median, best_failure = current_score
        is_best_mean = validation["nme_mean"] < best_mean
        if is_best_mean:
            best_mean = validation["nme_mean"]
            best_mean_epoch = epoch

        best_validation_loss = min(best_validation_loss, validation["loss"])
        consecutive_divergence_epochs = (
            consecutive_divergence_epochs + 1
            if validation["loss"] > 2 * best_validation_loss
            else 0
        )
        scheduler.step()
        payload = _checkpoint_payload(
            model,
            optimizer,
            scheduler,
            epoch,
            best_median,
            best_failure,
            best_mean,
            best_mean_epoch,
            config,
            seed,
        )
        torch.save(payload, last_path)
        if is_best:
            torch.save(payload, best_path)
        if is_best_mean:
            torch.save(payload, best_mean_path)
        _plot_history(history_path, reports_dir)
        print(
            f"epoch {epoch + 1}/{training['epochs']} train_loss={train_loss:.6f} "
            f"validation_loss={validation['loss']:.6f} "
            f"validation_nme_median={validation['nme_median']:.6f} "
            f"validation_nme_mean={validation['nme_mean']:.6f} "
            f"failure_gt_0.08={100 * validation['failure_rate_008']:.2f}% "
            f"failure_gt_0.10={100 * validation['failure_rate_010']:.2f}% "
            f"epoch_seconds={epoch_seconds:.2f}"
        )
        if consecutive_divergence_epochs >= 3:
            print(
                "Stopping: validation loss exceeded twice its running minimum "
                "for 3 consecutive epochs."
            )
            break


def _plot_history(history_path: Path, reports_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with history_path.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    epochs = [int(row["epoch"]) for row in records]
    for filename, series, ylabel in (
        ("loss.png", ("train_loss", "validation_loss"), "Weighted heatmap MSE"),
        ("nme.png", ("validation_nme_median", "validation_nme_mean"), "NME"),
    ):
        figure, axis = plt.subplots()
        for key in series:
            axis.plot(epochs, [float(row[key]) for row in records], label=key)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.legend()
        figure.tight_layout()
        figure.savefig(reports_dir / filename)
        plt.close(figure)
    figure, axis = plt.subplots()
    for key in ("validation_failure_rate_008", "validation_failure_rate_010"):
        axis.plot(
            epochs,
            [100 * float(row[key]) if row.get(key) else float("nan") for row in records],
            label=key.replace("validation_failure_rate_", "failure > "),
        )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Failure rate (%)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(reports_dir / "failure_rate.png")
    plt.close(figure)


def run_smoke(config: dict, root: Path, device: torch.device) -> dict:
    """Run 30 small, non-augmented train updates and verify checkpoint reload."""
    seed = int(config["seed"])
    seed_everything(seed)
    crop = config["crop"]
    smoke = config["smoke"]
    model = build_hrnet_w18(config["model"]["num_landmarks"]).to(device)
    load_pretrained(model, _resolve(root, config["paths"]["pretrained"]))

    dataset = FaceCropDataset(
        "train", out_size=int(crop["out_size"]), margin=float(crop["margin"]),
        augment=False, seed=seed,
    )
    sample_count = min(int(smoke["sample_count"]), len(dataset))
    if sample_count != int(smoke["sample_count"]):
        raise ValueError(
            f"Smoke test requires {smoke['sample_count']} train samples, found {sample_count}"
        )
    subset = Subset(dataset, range(sample_count))
    loader = DataLoader(
        subset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_face,
    )
    before = evaluate(model, loader, device)
    batches = list(loader)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(config["training"]["learning_rate"])
    )
    model.train()
    started = time.perf_counter()
    iterations = int(smoke["iterations"])
    for iteration in range(iterations):
        batch = batches[iteration % len(batches)]
        images = batch["image"].to(device)
        targets = batch["heatmaps"].to(device)
        weights = batch["target_weight"].to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(normalize_images(images))
        loss = weighted_heatmap_mse(prediction, targets, weights)
        loss.backward()
        optimizer.step()
    elapsed = time.perf_counter() - started
    model.eval()
    after = evaluate(model, loader, device)

    smoke_checkpoint = _resolve(root, "weights/face_hrnet_smoke.pth")
    smoke_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "seed": seed,
            "smoke_iterations": iterations,
        },
        smoke_checkpoint,
    )
    reloaded = build_hrnet_w18(config["model"]["num_landmarks"]).to(device)
    saved = torch.load(smoke_checkpoint, map_location=device, weights_only=True)
    incompatible = reloaded.load_state_dict(saved["model_state_dict"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError("Smoke checkpoint did not reload strictly")
    reloaded.eval()
    for key, value in model.state_dict().items():
        if not torch.equal(value, reloaded.state_dict()[key]):
            raise RuntimeError(f"Smoke checkpoint differs after reload at {key}")
    first_batch = batches[0]["image"][:1].to(device)
    with torch.no_grad():
        expected = model(normalize_images(first_batch))
        actual = reloaded(normalize_images(first_batch))
    if not torch.equal(expected, actual):
        raise RuntimeError("Smoke checkpoint inference changed after reload")

    result = {
        "seed": seed,
        "role": "train",
        "sample_count": sample_count,
        "iterations": iterations,
        "device": str(device),
        "loss_before": before["loss"],
        "loss_after": after["loss"],
        "nme_mean_before": before["nme_mean"],
        "nme_mean_after": after["nme_mean"],
        "nme_median_before": before["nme_median"],
        "nme_median_after": after["nme_median"],
        "seconds_total": elapsed,
        "seconds_per_iteration": elapsed / iterations,
        "checkpoint": str(smoke_checkpoint),
        "checkpoint_reloaded_identically": True,
    }
    reports_dir = _resolve(root, config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    results_path = reports_dir / "smoke_results.json"
    results_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not after["loss"] < before["loss"]:
        raise RuntimeError(
            f"Smoke loss did not decrease: {before['loss']:.6f} -> {after['loss']:.6f}"
        )
    if not after["nme_mean"] < before["nme_mean"]:
        raise RuntimeError(
            f"Smoke train NME did not decrease: "
            f"{before['nme_mean']:.6f} -> {after['nme_mean']:.6f}"
        )
    return result
