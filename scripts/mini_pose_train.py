"""Technical diagnostics and opt-in training for the RGB-only MINI-RGBD model."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import resource
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.common import check_disk_space, sha256
from src.data.mini_pose import MiniPoseDataset, partition, read_frame
from src.data.mini_rgbd_loader import SKELETON
from src.models.mini_pose import JOINTS, MiniPose, PoseMetrics, decode, heatmap_loss, predict_rgb

CONFIG = ROOT / "configs/mini_rgbd/finetuning.json"
RUNS = ROOT / "runs/finetuning"


def save_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save_checkpoint(path, state):
    temp = path.with_name(path.name + ".tmp")
    torch.save(state, temp)
    temp.replace(path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rss_mib():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (2**20 if sys.platform == "darwin" else 2**10)


def guard(cfg, started, spent, budget):
    if monotonic() - started + spent >= budget:
        raise TimeoutError("MINI-RGBD time limit reached")
    if rss_mib() >= cfg["max_rss_mib"]:
        raise MemoryError("MINI-RGBD RSS limit reached")
    return check_disk_space(ROOT, int(cfg["min_free_gib"] * 2**30))["free_bytes"]


def load_config():
    if Path(sys.prefix).resolve() != ROOT / ".venv":
        raise RuntimeError("Use the project .venv")
    cfg = read_json(CONFIG)
    torch.set_num_threads(cfg["threads"])
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg["seed"])
    if not cfg["backbone_sha256"].startswith(cfg["publication_hash_prefix"]):
        raise ValueError("MobileNetV2 hash does not match the official weight identifier")
    train, val = (partition(role, cfg) for role in ("train", "validation"))
    for key in ("sequence", "group_id", "sample_id", "rgb_sha256", "pixel_sha256", "joints_2Ddep_sha256", "joints_3D_sha256"):
        a, b = ({r[key] for r in rows} for rows in (train, val))
        if "" in a | b or a & b:
            raise ValueError(f"Missing or shared partition identifier: {key}")
    return cfg


def signature(cfg):
    return {"config": sha256(CONFIG), "runner": sha256(Path(__file__).resolve()),
            "model": sha256(ROOT / "src/models/mini_pose.py"), "data_code": sha256(ROOT / "src/data/mini_pose.py"),
            "torch": str(torch.__version__), "train": cfg["train_sha256"], "validation": cfg["validation_sha256"],
            "weights": cfg["backbone_sha256"]}


def model_from(cfg):
    return MiniPose(ROOT / cfg["backbone_weights"], cfg["backbone_sha256"])


def loader(dataset, batch_size, seed=None):
    generator = torch.Generator().manual_seed(seed or 0)
    return DataLoader(dataset, batch_size=batch_size, shuffle=seed is not None,
                      num_workers=0, generator=generator)


def loss_for(model, batch, cfg):
    logits = model(batch["image"])
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite heatmap logits")
    return heatmap_loss(logits, batch["points"], batch["mask"], cfg["size_hw"], cfg["gaussian_sigma_heatmap"])


@torch.inference_mode()
def evaluate(model, batches, cfg, check):
    model.eval()
    metrics = PoseMetrics(cfg["pck_diagonal_fraction"])
    total_loss, samples = 0., 0
    for batch in batches:
        check()
        logits = model(batch["image"])
        p = decode(logits, cfg["size_hw"], batch["inverse"])
        metrics.add(p, batch)
        loss = heatmap_loss(logits, batch["points"], batch["mask"], cfg["size_hw"], cfg["gaussian_sigma_heatmap"])
        total_loss += float(loss) * len(p)
        samples += len(p)
    result = metrics.result()
    return {**result, "samples": samples, "loss": total_loss / samples}


def diagnostics_dataset(cfg):
    rows = partition("train", cfg)
    by_seq = defaultdict(list)
    for i, row in enumerate(rows):
        by_seq[row["sequence"]].append(i)
    indices = [items[len(items) * fraction // 3] for seq in ("02", "04", "05", "06")
               for items in (by_seq[seq],) for fraction in (1, 2)]
    if len(indices) != cfg["diagnostic"]["frames"]:
        raise ValueError("Diagnostic sample contract differs")
    return MiniPoseDataset("train", cfg, indices=indices)


def preflight(model, cfg, check):
    initial = {name: value.clone() for name, value in model.backbone.named_buffers()}
    stream = iter(loader(MiniPoseDataset("train", cfg, augment=True), cfg["batch_size"]))
    train = next(stream)
    reads = []
    for _ in range(3):
        started = monotonic()
        next(stream)
        reads.append(monotonic() - started)
    read_seconds = float(np.median(reads))
    val = next(iter(loader(MiniPoseDataset("validation", cfg), cfg["batch_size"])))
    batch_shapes = {}
    with torch.inference_mode():
        model.eval()
        for role, batch in (("train", train), ("validation", val)):
            scores = model(batch["image"])
            if (scores.shape != (cfg["batch_size"], JOINTS, cfg["size_hw"][0] // 4, cfg["size_hw"][1] // 4)
                    or not torch.isfinite(scores).all() or not batch["mask"].any()):
                raise ValueError(f"Invalid MINI batch: {role}")
            batch_shapes[role] = {"image": list(batch["image"].shape), "heatmaps": list(scores.shape),
                                  "points": list(batch["points"].shape), "labeled": int(batch["mask"].sum())}
    performance = []
    for stage in cfg["stages"]:
        active = model.stage(stage["first_backbone_block"])
        durations = []
        for _ in range(4):
            check()
            started = monotonic()
            loss = loss_for(model, train, cfg)
            gradients = torch.autograd.grad(loss, active)
            if not all(torch.isfinite(g).all() for g in gradients) or not any(torch.count_nonzero(g) for g in gradients):
                raise ValueError("Bad MINI model gradients")
            durations.append(monotonic() - started)
        performance.append({"batch_seconds": float(np.median(durations[1:])), "loss": float(loss.detach()),
                            "trainable": sum(p.numel() for p in active)})
    if any(not torch.equal(initial[name], current) for name, current in model.backbone.named_buffers()):
        raise ValueError("A frozen BatchNorm buffer changed")
    image, _ = read_frame(partition("validation", cfg)[0])
    model.eval()
    for _ in range(5):
        predict_rgb(model, image, cfg["size_hw"])
    elapsed = []
    for _ in range(30):
        start = monotonic()
        points = predict_rgb(model, image, cfg["size_hw"])
        elapsed.append((monotonic() - start) * 1000)
    if points.shape != (JOINTS, 2) or not torch.isfinite(points).all():
        raise ValueError("Invalid RGB-only inference")
    steps = (len(MiniPoseDataset("train", cfg)) + cfg["batch_size"] - 1) // cfg["batch_size"]
    nominal = sum(stage["epochs"] * steps * (item["batch_seconds"] + read_seconds)
                  for stage, item in zip(cfg["stages"], performance, strict=True))
    return {"batches": batch_shapes, "forward_backward": performance, "optimizer_updates": 0,
            "parameters": sum(p.numel() for p in model.parameters()),
            "raw_train_batch_seconds": read_seconds, "steps_per_full_epoch": steps,
            "projected_training_only_seconds": nominal,
            "inference_rgb_ram_to_points_ms": {"p50": float(np.quantile(elapsed, .5)), "p95": float(np.quantile(elapsed, .95))},
            "peak_rss_mib": rss_mib()}


def visualize(model, samples, cfg, output):
    model.eval()
    for row in samples.rows[::2]:
        rgb, truth = read_frame(row)
        prediction = predict_rgb(model, rgb, cfg["size_hw"]).numpy()
        canvas = []
        for names, points, color in (("Reference", truth, (70, 235, 110)), ("Prediction", prediction, (255, 222, 80))):
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            coords = np.rint(points).astype(int)
            for a, b in SKELETON:
                cv2.line(image, tuple(coords[a]), tuple(coords[b]), color, 2, cv2.LINE_AA)
            for index, (x, y) in enumerate(coords):
                cv2.circle(image, (x, y), 3, color, -1)
                cv2.putText(image, str(index), (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, .34, color, 1)
            cv2.putText(image, names, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
            canvas.append(image)
        if not cv2.imwrite(str(output / f"{row['sequence']}-{row['frame_id']}.png"), cv2.hconcat(canvas)):
            raise OSError("MINI-RGBD render write failed")


def train(output, cfg, args, evidence, started):
    diagnostic = args.action == "diagnostic"
    options = cfg["diagnostic"]
    if diagnostic:
        stages = [{**cfg["stages"][0], "epochs": options["epochs"], "head_lr": options["head_lr"]}]
        source = diagnostics_dataset(cfg)
        batches = list(loader(source, options["batch_size"]))
        validation = batches
    else:
        stages = cfg["stages"]
        source = MiniPoseDataset("train", cfg, augment=True)
        validation = loader(MiniPoseDataset("validation", cfg), cfg["batch_size"])
    schedule = [stage for stage in stages for _ in range(stage["epochs"])]
    limit = options["seconds"] if diagnostic else cfg["max_seconds"]
    torch.manual_seed(cfg["seed"])
    model = model_from(cfg)
    backbone_parameters = list(model.backbone.parameters())
    head_parameters = list(model.lateral.parameters()) + list(model.head.parameters())
    optimizer = torch.optim.AdamW([{"params": head_parameters}, {"params": backbone_parameters}],
                                  weight_decay=cfg["weight_decay"])
    state = {"format": 1, "mode": args.action, "signature": signature(cfg), "epoch": 0,
             "steps": 0, "elapsed_seconds": 0., "history": [], "best": None, "stale": 0}
    if args.resume:
        saved = load_checkpoint(output / "last.pt")
        if (saved["mode"] != args.action or saved["signature"] != state["signature"]
                or saved["format"] != 1 or saved["status"] not in ("running", "paused")):
            raise ValueError("Incompatible or completed MINI-RGBD checkpoint")
        model.load_state_dict(saved.pop("model"), strict=True)
        optimizer.load_state_dict(saved.pop("optimizer"))
        torch.set_rng_state(saved.pop("rng"))
        state = saved
    spent = state["elapsed_seconds"]
    check = lambda: guard(cfg, started, spent, limit)
    if args.resume:
        recovered = evaluate(model, validation, cfg, check)
        for key in ("loss", "pck", "nme", "rmse_px", "coverage"):
            if not np.isclose(recovered[key], state["history"][-1]["metrics"][key], atol=1e-8, rtol=0):
                raise ValueError(f"Resumed validation differs for {key}")
        print(f"Reprise confirmée à l’époque {state['epoch']}, {state['steps']} mises à jour", flush=True)
    else:
        initial = evaluate(model, validation, cfg, check)
        state["history"].append({"epoch": 0, "steps": 0, "metrics": initial})
        if evidence:
            save_json(output / "preflight.json", evidence)
        print(f"Initial PCK={initial['pck']:.4f}, RMSE={initial['rmse_px']:.2f}px, loss={initial['loss']:.4f}", flush=True)
    stop = args.stop_epoch or len(schedule)
    if not state["epoch"] < stop <= len(schedule):
        raise ValueError("Invalid pause epoch")
    fixed_buffers = {name: val.clone() for name, val in model.backbone.named_buffers()}
    for epoch in range(state["epoch"] + 1, stop + 1):
        stage = schedule[epoch - 1]
        active = model.stage(stage["first_backbone_block"])
        for g, lr in zip(optimizer.param_groups, (stage["head_lr"], stage["backbone_lr"]), strict=True):
            g["lr"] = lr
        if diagnostic:
            train_batches = batches
        else:
            source.epoch = epoch
            train_batches = loader(source, cfg["batch_size"], cfg["seed"] + epoch)
        start_epoch = monotonic()
        losses = []
        for batch in train_batches:
            check()
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model, batch, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(active, cfg["clip_grad_l2"], error_if_nonfinite=True)
            optimizer.step()
            state["steps"] += 1
            losses.append(float(loss.detach()))
        if any(not torch.equal(value, fixed_buffers[name]) for name, value in model.backbone.named_buffers()):
            raise ValueError("MINI-RGBD BatchNorm state changed")
        state["epoch"] = epoch
        if diagnostic and epoch != stop and epoch % 10:
            continue
        scores = evaluate(model, validation, cfg, check)
        best = state["best"]
        if best is None or (scores["pck"], -scores["nme"]) > (best["pck"], -best["nme"]):
            state["best"] = {"epoch": epoch, "pck": scores["pck"], "nme": scores["nme"]}
            state["stale"] = 0
            save_checkpoint(output / "best.pt", {"format": 1, "signature": state["signature"],
                                                   "epoch": epoch, "metrics": scores, "model": model.state_dict()})
        else:
            state["stale"] += 1
        state["history"].append({"epoch": epoch, "steps": state["steps"], "metrics": scores,
                                 "train_loss": float(np.mean(losses)), "epoch_seconds": monotonic() - start_epoch})
        early = not diagnostic and state["stale"] >= cfg["patience"]
        state["status"] = "complete" if early or epoch == len(schedule) else "paused" if epoch == stop else "running"
        state["elapsed_seconds"] = spent + monotonic() - started
        state["peak_rss_mib"] = max(state.get("peak_rss_mib", 0), rss_mib())
        state["free_bytes"] = check()
        if diagnostic and state["status"] == "complete":
            initial = state["history"][0]["metrics"]
            state["passed"] = scores["pck"] >= .9 and scores["loss"] < initial["loss"] and scores["coverage"] == 1.
        save_checkpoint(output / "last.pt", {**state, "model": model.state_dict(),
                                               "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state()})
        save_json(output / "run.json", state)
        print(f"MINI époque {epoch} / pas {state['steps']} | PCK {scores['pck']:.4f} | "
              f"NME {scores['nme']:.5f} | RMSE {scores['rmse_px']:.2f}px | loss {scores['loss']:.4f}", flush=True)
        if early:
            break
    if diagnostic and state["status"] == "complete":
        model.load_state_dict(load_checkpoint(output / "best.pt")["model"], strict=True)
        visualize(model, source, cfg, output)
        if not state["passed"]:
            raise ValueError("MINI-RGBD diagnostic did not pass the short overfit gate")
    return state


def run_path(name):
    if not name.startswith("mini-") or not name.replace("-", "").isalnum() or len(name) > 60:
        raise ValueError("Use an isolated mini-... experiment name")
    path = RUNS / name
    if path.resolve() != path:
        raise ValueError("Run directory may not redirect")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    for name in ("diagnostic", "train"):
        cmd = modes.add_parser(name)
        cmd.add_argument("--run", required=True)
        cmd.add_argument("--resume", action="store_true")
        cmd.add_argument("--stop-epoch", type=int)
        if name == "train":
            cmd.add_argument("--authorize-full-training", action="store_true")
            cmd.add_argument("--diagnostic-run", required=True)
    args = parser.parse_args()
    if args.action == "train" and not args.authorize_full_training:
        parser.error("Full training requires explicit authorization")
    cfg = load_config()
    path = run_path(args.run)
    if args.action == "train":
        previous = read_json(run_path(args.diagnostic_run) / "run.json")
        if not previous.get("passed") or previous["mode"] != "diagnostic" or previous["signature"] != signature(cfg):
            raise ValueError("A passing diagnostic for this protocol is required")
    if not args.resume:
        path.mkdir(exist_ok=False)
    started = monotonic()
    evidence = None
    if args.action == "diagnostic" and not args.resume:
        check = lambda: guard(cfg, started, 0, cfg["diagnostic"]["seconds"])
        evidence = preflight(model_from(cfg), cfg, check)
        print(json.dumps({"preflight": evidence}, ensure_ascii=False), flush=True)
    state = train(path, cfg, args, evidence, started)
    print(json.dumps({"status": state["status"], "steps": state["steps"], "best": state["best"],
                      "seconds": state["elapsed_seconds"], "peak_rss_mib": state["peak_rss_mib"],
                      "free_bytes": state["free_bytes"], "run": str(path)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
