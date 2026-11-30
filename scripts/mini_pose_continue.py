"""Run the isolated MINI-RGBD continuation with fixed PCK@10 promotion gates."""

import argparse
import json
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import cv2

from scripts.mini_pose_diagnose import confidence_stats, foreground, grouped_ci, temporal_order
from scripts.mini_pose_evaluate import extremes, normalized_errors, scores
from scripts.mini_pose_train import (
    guard, load_checkpoint, load_config, loader, loss_for, model_from, read_json, rss_mib, run_path,
    save_checkpoint, save_json, signature,
)
from src.data.common import sha256
from src.data.mini_pose import MiniPoseDataset, prepare_rgb, read_frame, sample_from_rgb
from src.data.mini_rgbd_loader import COCO_BODY_MAPPING, JOINT_NAMES
from src.models.mini_pose import heatmap_loss
from src.models.mini_pose_decoders import decode_method

PLAN = ROOT / "configs/mini_rgbd/optimization.json"
ANALYSIS = ROOT / "runs/finetuning/mini-opt-v1-analysis"
HISTORY = ROOT / "runs/finetuning/mini-fit-v1"
HOMOLOGUES = sorted(COCO_BODY_MAPPING.values())
ESSENTIAL = sorted(set(HOMOLOGUES) | {10, 11, 22, 23})


def background_photo(rgb, mask, settings, rng):
    """Perturb background texture while preserving foreground pixels and geometry."""
    if rng.random() >= settings["probability"]:
        return rgb
    blurred = cv2.GaussianBlur(rgb, (0, 0), float(rng.uniform(*settings["blur_sigma"])))
    y = blurred.astype(np.float32) / 255
    adjusted = np.clip((y - .5) * rng.uniform(*settings["contrast"]) + .5
                       + rng.uniform(*settings["brightness_offset"]), 0, 1)
    return np.where(mask[..., None], rgb, np.rint(adjusted * 255).astype(np.uint8))


class PhotometricTrain(MiniPoseDataset):
    def __init__(self, cfg, settings):
        super().__init__("train", cfg, augment=True)
        self.settings = settings

    def __getitem__(self, index):
        row = self.rows[index]
        rgb, points = read_frame(row)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index, 6823]))
        rgb = background_photo(rgb, foreground(row), self.settings, rng)
        # Keep the control's geometry and weak global brightness draws identical.
        original_rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        return {**sample_from_rgb(rgb, points, self.size, policy=self.augment, rng=original_rng),
                "id": row["sample_id"]}


@torch.inference_mode()
def evaluate(model, data, cfg, method, check):
    model.eval()
    groups = {key: [] for key in ("xy", "truth", "eligible", "wh")}
    confidence = []
    val_loss = 0.
    for batch in loader(data, cfg["batch_size"]):
        check()
        logits = model(batch["image"])
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite validation heatmaps")
        points = decode_method(logits, cfg["size_hw"], batch["inverse"], method)
        if not torch.isfinite(points).all():
            raise ValueError("Nonfinite decoded coordinates")
        for key, value in zip(groups, (points, batch["source_xy"], batch["source_mask"], batch["size_wh"]), strict=True):
            groups[key].append(value.numpy())
        flat = logits.flatten(-2)
        confidence.append((flat.amax(-1) - flat.logsumexp(-1)).exp().numpy())
        # Use the same weighted soft cross-entropy as the initial experiment.
        val_loss += len(points) * float(heatmap_loss(
            logits, batch["points"], batch["mask"], cfg["size_hw"], cfg["gaussian_sigma_heatmap"]))
    predictions = {key: np.concatenate(value) for key, value in groups.items()}
    frame_fields = normalized_errors(predictions)
    hit = frame_fields[1] & (frame_fields[2] <= 10)
    report = {"all_25": scores(frame_fields, list(range(25))), "homologous_12": scores(frame_fields, HOMOLOGUES),
              "joint": {name: scores(frame_fields, [i]) for i, name in enumerate(JOINT_NAMES)},
              "confidence": confidence_stats(np.concatenate(confidence), hit),
              "loss": val_loss / len(data)}
    return predictions, frame_fields, json.loads(json.dumps(report, allow_nan=False)), hit


def validate_candidate(report, hit, reference, reference_hits, options, order):
    delta = (hit.astype(float) - reference_hits).mean(1)
    ci = grouped_ci(delta[order], 50)
    regress = []
    for j in ESSENTIAL:
        name = JOINT_NAMES[j]
        before, after = reference["joint"][name], report["joint"][name]
        tolerance = max(options["max_essential_mean_error_growth_floor_px"],
                        before["mean_px"] * options["max_essential_mean_error_growth_fraction"])
        if (after["mean_px"] > before["mean_px"] + tolerance
                or after["pck_px"]["10"] < before["pck_px"]["10"] - options["max_essential_pck10_drop"]):
            regress.append(name)
    gains = {"delta_pck10": float(delta.mean()), "ci95_blocks_50": ci, "essential_regressions": regress}
    gains["qualifies"] = (gains["delta_pck10"] >= options["min_gain_pck10"] and ci[0] > 0 and not regress
                          and report["all_25"]["coverage"] >= reference["all_25"]["coverage"])
    return gains


def backup_tensors(model, options):
    boundary = options["first_backbone_block"]
    return {key: val.clone() for key, val in model.backbone.state_dict().items()
            if int(key.split(".")[0]) < boundary or key.endswith(("running_mean", "running_var", "num_batches_tracked"))}


@torch.inference_mode()
def inference_timing(model, val, cfg, method, check):
    frames = [read_frame(val.rows[i])[0] for i in np.linspace(0, len(val) - 1, 16, dtype=int)]
    elapsed = []
    for index in range(104):
        check()
        begin = monotonic()
        rgb, affine = prepare_rgb(frames[index % len(frames)], cfg["size_hw"])
        inverse = torch.linalg.inv(torch.tensor(affine, dtype=torch.float32))[None]
        decode_method(model(rgb[None]), cfg["size_hw"], inverse, method)
        if index >= 8:
            elapsed.append((monotonic() - begin) * 1000)
    return {"p50_p95_ms": np.quantile(elapsed, (.5, .95)).tolist(),
            "scope": "RAM RGB to original coordinates, thread count unchanged", "frames": len(elapsed)}


def setup(cfg, opt):
    start_model = ROOT / opt["initialization"]
    if sha256(start_model) != opt["initialization_sha256"]:
        raise ValueError("Unexpected optimizer initialization SHA-256")
    snapshot = load_checkpoint(start_model)
    if snapshot["epoch"] != 5 or snapshot["steps"] != 3445 or snapshot["signature"] != signature(cfg):
        raise ValueError("Historical checkpoint protocol mismatch")
    model = model_from(cfg)
    model.load_state_dict(snapshot["model"], strict=True)
    optimizer = torch.optim.AdamW([{"params": list(model.lateral.parameters()) + list(model.head.parameters())},
                                   {"params": list(model.backbone.parameters())}], weight_decay=cfg["weight_decay"])
    optimizer.load_state_dict(snapshot["optimizer"])
    torch.set_rng_state(snapshot["rng"])
    if any(int(optimizer.state[p]["step"]) != snapshot["steps"] for p in optimizer.param_groups[0]["params"]):
        raise ValueError("Missing historical AdamW head state")
    del snapshot
    return model, optimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-continuation", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--background-photometric", action="store_true")
    parser.add_argument("--resume-control", action="store_true")
    args = parser.parse_args()
    if not args.authorize_continuation and not args.preflight:
        parser.error("Continuation requires explicit authorization")
    if args.resume_control and (args.preflight or args.background_photometric):
        parser.error("Epoch-boundary recovery applies only to the control")
    cfg = load_config()
    plan = read_json(PLAN)
    opt = plan["control"].copy()
    variant = next(v for v in plan["future_variants"] if v["id"] == "background_photo") if args.background_photometric else None
    diagnosis = read_json(ANALYSIS / "diagnostics.json")
    if (not diagnosis["historical_predictions_exactly_reproduced"] or diagnosis["optimizer_updates"] != 0
            or not diagnosis.get("temporal_order", "").startswith("Sorted by numeric frame_id")):
        raise ValueError("A successful no-training diagnostic is required")
    method = diagnosis["selected"]
    if variant is not None:
        foreground_diagnostic = diagnosis["data_diagnostic"]["foreground_100_frames"]["left_hand"]
        if foreground_diagnostic["reference_on_fg"] < .95 or foreground_diagnostic["prediction_off_fg"] < .75:
            raise ValueError("Background photometry hypothesis was not supported")
        control = read_json(run_path(opt["run"]) / "run.json")
        if len(control["history"]) < variant["paired_control_epoch"]:
            raise ValueError("Paired control epoch is unavailable")
        if control["initialization_sha256"] != opt["initialization_sha256"] or control["decoder"] != method:
            raise ValueError("Paired control does not share the starting state and decoder")
        opt.update(run=variant["run"], epochs=variant["epochs"])
    start = monotonic()
    spent = 0.
    check = lambda: guard({**cfg, "max_rss_mib": opt["max_rss_mib"]}, start, spent, opt["max_s"])
    model, optimizer = setup(cfg, opt)
    frozen = backup_tensors(model, opt)
    train = PhotometricTrain(cfg, variant) if variant is not None else MiniPoseDataset("train", cfg, augment=True)
    val = MiniPoseDataset("validation", cfg)
    order = temporal_order(val.rows)
    if args.preflight:
        active = model.stage(opt["first_backbone_block"])
        one = next(iter(loader(train, cfg["batch_size"], cfg["seed"])))
        if variant is not None:
            control_batch = next(iter(loader(MiniPoseDataset("train", cfg, augment=True),
                                             cfg["batch_size"], cfg["seed"])))
            for name in ("points", "mask", "inverse"):
                torch.testing.assert_close(one[name], control_batch[name], rtol=0, atol=0)
            if torch.equal(one["image"], control_batch["image"]):
                raise ValueError("The requested background transform did not change any images")
        loss = loss_for(model, one, cfg)
        grad = torch.autograd.grad(loss, active)
        assert all(torch.isfinite(g).all() for g in grad) and any(torch.count_nonzero(g) for g in grad)
        assert all(torch.equal(frozen[k], model.backbone.state_dict()[k]) for k in frozen)
        print("Prévol continuation validé. AdamW restauré, BN gelées. 0 mise à jour. Perte", float(loss.detach()), flush=True)
        return
    output = run_path(opt["run"])
    recovery = None
    if args.resume_control:
        recovery = load_checkpoint(output / "last.pt")
        previous = recovery["record"]
        if (previous != read_json(output / "run.json") or previous["status"] != "running"
                or previous["initialization_sha256"] != opt["initialization_sha256"]
                or previous["plan"] != opt or previous["decoder"] != method
                or recovery["epoch"] != len(previous["history"]) or previous.get("best") is not None):
            raise ValueError("Unexpected interrupted control state")
        spent = previous["history"][-1]["elapsed_s"] + previous["recovery"]["discarded_time_budget_s"]
    else:
        output.mkdir()
    original, _, ref_metrics, ref_hits = evaluate(model, val, cfg, method, check)
    reference = diagnosis["decoder"][method]["all_25"]["pck_px"]["10"]
    if not np.isclose(ref_metrics["all_25"]["pck_px"]["10"], reference, atol=1e-9, rtol=0):
        raise ValueError("Continuation did not start at the reference predictions")
    if method == "historical_local3":
        with np.load(HISTORY / "evaluation/predictions.npz") as archived:
            np.testing.assert_array_equal(original["xy"], archived["after"])
    record = {"status": "running", "initialization_sha256": opt["initialization_sha256"],
              "reference_checkpoint": str((HISTORY / "best.pt").relative_to(ROOT)),
              "decoder": method, "plan": opt, "variant": variant, "reference": ref_metrics, "history": [], "best": None}
    control_hits = None
    if variant is not None:
        paired = load_checkpoint(run_path(plan["control"]["run"]) / "paired-epoch1.pt")
        if paired["epoch"] != variant["paired_control_epoch"]:
            raise ValueError("Wrong matched control epoch checkpoint")
        model.load_state_dict(paired["model"], strict=True)
        _, _, matched, control_hits = evaluate(model, val, cfg, method, check)
        expected = control["history"][variant["paired_control_epoch"] - 1]["metrics"]["all_25"]["pck_px"]["10"]
        if not np.isclose(matched["all_25"]["pck_px"]["10"], expected, rtol=0, atol=1e-10):
            raise ValueError("Cannot reproduce the matched control checkpoint")
        model, optimizer = setup(cfg, opt)
    if recovery is None:
        save_json(output / "run.json", record)
    best = None
    exploratory = None
    stale = 0
    sample_vis = None
    next_epoch = 1
    min_free = check()
    if recovery is not None:
        record = previous
        model.load_state_dict(recovery["model"], strict=True)
        optimizer.load_state_dict(recovery["optimizer"])
        torch.set_rng_state(recovery["rng"])
        next_epoch = recovery["epoch"] + 1
        previous_metrics = record["history"][-1]["metrics"]["all_25"]
        exploratory = (previous_metrics["pck_px"]["10"], -previous_metrics["nme_diagonal"])
        prediction, fields, resumed_metrics, _ = evaluate(model, val, cfg, method, check)
        if resumed_metrics != record["history"][-1]["metrics"]:
            raise ValueError("Recovered checkpoint does not reproduce its validation metrics")
        sample_vis = (prediction, fields)
        stale = len(previous["history"])
        min_free = min(min_free, *(row["minimum_free_bytes"] for row in previous["history"]))
        del recovery
        print("Reprise vérifiée à la fin de l’époque", next_epoch - 1, "PCK@10", exploratory[0], flush=True)
    for epoch in range(next_epoch, opt["epochs"] + 1):
        active = model.stage(opt["first_backbone_block"])
        train.epoch = epoch + 5
        for group, lr in zip(optimizer.param_groups, (opt["head_lr"], opt["backbone_lr"]), strict=True):
            group["lr"] = lr
        losses, gradients = [], []
        for batch in loader(train, cfg["batch_size"], cfg["seed"] + train.epoch):
            min_free = min(min_free, check())
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model, batch, cfg)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(active, cfg["clip_grad_l2"], error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            gradients.append(float(norm))
            if len(losses) % 100 == 0:
                print("progression", epoch, len(losses), "perte100", float(np.mean(losses[-100:])),
                      "RSS", rss_mib(), "sec", monotonic() - start, flush=True)
        if not all(torch.equal(frozen[k], model.backbone.state_dict()[k]) for k in frozen):
            raise ValueError("Frozen parameters or BatchNorm statistics changed")
        prediction, fields, summary, hit = evaluate(model, val, cfg, method, check)
        gates = validate_candidate(summary, hit, ref_metrics, ref_hits, opt, order)
        if control_hits is not None:
            if len(losses) != control["history"][variant["paired_control_epoch"] - 1]["updates"]:
                raise ValueError("Background experiment does not match the control update budget")
            paired_gates = validate_candidate(summary, hit, matched, control_hits, opt, order)
            gates["paired_control"] = paired_gates
            gates["qualifies"] = gates["qualifies"] and paired_gates["qualifies"]
        key = (summary["all_25"]["pck_px"]["10"], -summary["all_25"]["nme_diagonal"])
        artifact = {"model": model.state_dict(), "epoch": epoch, "metrics": summary, "gates": gates}
        if exploratory is None or key > exploratory:
            exploratory = key
            save_checkpoint(output / "best_exploratory.pt", artifact)
            if best is None:
                sample_vis = (prediction, fields)
        if gates["qualifies"] and (best is None or key > best):
            best, stale = key, 0
            save_checkpoint(output / "best.pt", artifact)
            record["best"] = epoch
            sample_vis = (prediction, fields)
        else:
            stale += 1
        info = {"epoch": epoch, "updates": len(losses), "train_loss": float(np.mean(losses)),
                "metrics": summary, "selection": gates, "grad_q50_q95_max": np.quantile(gradients, (.5, .95, 1)).tolist(),
                "elapsed_s": monotonic() - start + spent, "rss_mib": rss_mib(), "minimum_free_bytes": min_free}
        record["history"].append(info)
        save_checkpoint(output / "last.pt", {**artifact, "optimizer": optimizer.state_dict(),
                                              "rng": torch.get_rng_state(), "record": record})
        if torch.serialization.get_unsafe_globals_in_checkpoint(output / "last.pt"):
            raise ValueError("Continuation checkpoint contains types outside the secure loader contract")
        if variant is None and epoch == 1:
            (output / "paired-epoch1.pt").hardlink_to(output / "last.pt")
        save_json(output / "run.json", record)
        print("contrôle", epoch, "train/val", info["train_loss"], summary["loss"],
              "PCK@10", key[0], "NME", -key[1], "RMSE", summary["all_25"]["rmse_px"], gates, flush=True)
        if stale >= opt["patience"]:
            break
    if sample_vis is None:
        raise RuntimeError("No completed continuation epoch")
    record["status"] = "complete"
    record["selected"] = str(output / "best.pt") if best is not None else record["reference_checkpoint"]
    record["extremes"] = extremes(output, val, *sample_vis)
    evaluated = output / ("best.pt" if best is not None else "best_exploratory.pt")
    model.load_state_dict(load_checkpoint(evaluated)["model"], strict=True)
    timing_started = monotonic()
    record["inference"] = inference_timing(model.eval(), val, cfg, method,
                                           lambda: guard(cfg, timing_started, 0, 120))
    record["inference"]["checkpoint"] = evaluated.name
    save_json(output / "run.json", record)
    print("Contrôle terminé", len(record["history"]), "époques", "sélection", record["selected"], flush=True)


if __name__ == "__main__":
    main()
