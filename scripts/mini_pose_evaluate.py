"""Reevaluate a completed MINI-RGBD run on its pinned synthetic validation split."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from scripts.mini_pose_train import (
    guard, load_checkpoint, load_config, loader, model_from, read_json, rss_mib,
    run_path, save_json, signature,
)
from src.data.common import sha256
from src.data.mini_pose import MiniPoseDataset, read_frame
from src.data.mini_rgbd_loader import JOINT_NAMES, SKELETON
from src.models.mini_pose import PoseMetrics, decode, heatmap_loss, predict_rgb

PIXELS = (5, 10, 20, 40)
TORSO = (.10, .20)


@torch.inference_mode()
def infer(model, dataset, cfg, check):
    official = PoseMetrics(cfg["pck_diagonal_fraction"])
    chunks = {key: [] for key in ("xy", "truth", "eligible", "wh")}
    model.eval()
    weighted_loss = 0.
    for batch in loader(dataset, cfg["batch_size"]):
        check()
        logits = model(batch["image"])
        points = decode(logits, cfg["size_hw"], batch["inverse"])
        official.add(points, batch)
        weighted_loss += len(points) * float(heatmap_loss(
            logits, batch["points"], batch["mask"], cfg["size_hw"], cfg["gaussian_sigma_heatmap"]))
        for key, value in zip(chunks, (points, batch["source_xy"], batch["source_mask"], batch["size_wh"]), strict=True):
            chunks[key].append(value.numpy())
    return {key: np.concatenate(items) for key, items in chunks.items()}, {
        **official.result(), "loss": weighted_loss / len(dataset)}


def normalized_errors(batch):
    xy = batch["xy"]
    known = batch["eligible"]
    covered = known & np.isfinite(xy).all(-1) & (xy >= 0).all(-1) & (xy < batch["wh"][:, None]).all(-1)
    error = np.linalg.norm(xy - batch["truth"], axis=-1).astype(np.float64)
    diagonal = np.linalg.norm(batch["wh"], axis=1)
    # Shoulder and hip midpoints are computed from four homologous ground-truth joints.
    r = batch["truth"].astype(np.float64)
    torso = np.linalg.norm((r[:, 16] + r[:, 17] - r[:, 1] - r[:, 2]) / 2, axis=1)
    torso_ok = known[:, [1, 2, 16, 17]].all(1) & np.isfinite(torso) & (torso > 0)
    return known, covered, error, diagonal, torso, torso_ok


def scores(fields, indexes):
    known, covered, error, diagonal, torso, torso_ok = fields
    known, covered, error = (x[:, indexes] for x in (known, covered, error))
    available = int(known.sum())
    found = int(covered.sum())
    torso_known = known & torso_ok[:, None]
    torso_covered = covered & torso_ok[:, None]
    nums = error[covered]
    return {"annotated": available, "covered": found, "coverage": found / available,
            "mean_px": float(nums.mean()), "rmse_px": float(np.sqrt(np.square(nums).mean())),
            "error_px_p50_p90_p99": np.quantile(nums, [.5, .9, .99]).tolist(),
            "nme_diagonal": float((error / diagonal[:, None])[covered].mean()),
            "pck_px": {str(th): np.count_nonzero(covered & (error <= th)) / available for th in PIXELS},
            "torso_annotated": int(torso_known.sum()),
            "nme_torso": float((error / np.where(torso_ok, torso, np.nan)[:, None])[torso_covered].mean()),
            "pck_torso": {str(th): np.count_nonzero(torso_covered & (error <= torso[:, None] * th))
                         / int(torso_known.sum()) for th in TORSO}}


def plot_case(output, row, truth, prediction, errors, title, *, frame_reader=read_frame):
    rgb, _ = frame_reader(row)
    panels = []
    for name, points in (("Reference", truth), ("Prediction", prediction)):
        canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for a, b in SKELETON:
            cv2.line(canvas, tuple(np.rint(points[a]).astype(int)), tuple(np.rint(points[b]).astype(int)),
                     (245, 200, 40) if name == "Prediction" else (70, 225, 100), 2, cv2.LINE_AA)
        for j, (x, y) in enumerate(np.rint(points).astype(int)):
            color = ((90, 235, 95) if name == "Reference" or errors[j] <= 10 else
                     (35, 198, 255) if errors[j] <= 20 else (40, 75, 255))
            cv2.circle(canvas, (x, y), 4, color, -1, cv2.LINE_AA)
            cv2.putText(canvas, str(j), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, .38, (10, 10, 10), 3, cv2.LINE_AA)
            cv2.putText(canvas, str(j), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .72, (252, 252, 252), 2, cv2.LINE_AA)
        panels.append(canvas)
    panel = cv2.copyMakeBorder(cv2.hconcat(panels), 42, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    cv2.putText(panel, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .62, (252, 252, 252), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(output), panel):
        raise OSError(f"Could not write {output}")


def extremes(destination, dataset, prediction, fields, *, frame_reader=read_frame):
    known, covered, error, _, _, _ = fields
    count = covered.sum(1)
    rank_error = np.where(count > 0, np.where(covered, error, 0).sum(1) / np.maximum(count, 1), np.inf)
    order = np.lexsort((rank_error, (known & ~covered).sum(1)))
    result = {}
    for name, indexes in (("best", order[:3]), ("worst", order[-3:][::-1])):
        result[name] = []
        for rank, index in enumerate(indexes, 1):
            row = dataset.rows[index]
            title = f"{row['sample_id']} | mean {rank_error[index]:.2f} px | coverage {count[index]}/25"
            file = f"{name}-{rank}-{row['sequence']}-{row['frame_id']}.png"
            plot_case(destination / file, row, prediction["truth"][index], prediction["xy"][index], error[index], title,
                      frame_reader=frame_reader)
            highest = np.argsort(error[index])[::-1][:3]
            result[name].append({"file": file, "id": row["sample_id"], "mean_px": float(rank_error[index]),
                                 "covered": int(count[index]), "largest_errors_px": {
                                     JOINT_NAMES[j]: float(error[index, j]) for j in highest}})
    return result


def read_journal(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def verify_resume(source, model, best, state, cfg, check):
    path = source / "best_resume.pt"
    snapshot = load_checkpoint(path)
    if snapshot["signature"] != state["signature"] or snapshot["epoch"] != best["epoch"]:
        raise ValueError("Wrong epoch or signature in best resume state")
    if not all(torch.equal(value, best["model"][key]) for key, value in snapshot["model"].items()):
        raise ValueError("Best-epoch resume weights differ")
    optimizer = torch.optim.AdamW([{"params": list(model.lateral.parameters()) + list(model.head.parameters())},
                                   {"params": list(model.backbone.parameters())}], weight_decay=cfg["weight_decay"])
    optimizer.load_state_dict(snapshot["optimizer"])
    head_steps = {int(optimizer.state[p]["step"]) for p in optimizer.param_groups[0]["params"]}
    if head_steps != {snapshot["steps"]}:
        raise ValueError("Incomplete best-epoch AdamW state")
    for values in optimizer.state.values():
        check()
        if not all(torch.isfinite(x).all() for x in values.values() if torch.is_tensor(x)):
            raise ValueError("Nonfinite optimizer state")
    rng = snapshot["rng"]
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(rng)
        if not torch.equal(torch.get_rng_state(), rng):
            raise ValueError("Could not restore the best-epoch RNG")
    return {"epoch": snapshot["epoch"], "steps": snapshot["steps"], "status": snapshot["status"],
            "restored_optimizer_states": len(optimizer.state), "rng_restored": True,
            "optimizer_updates_during_verification": 0,
            "original_schedule_resumable": snapshot["status"] in {"running", "paused"},
            "sha256": {name: sha256(source / name) for name in ("best.pt", "last.pt", "best_resume.pt")}}


def latency(source, cfg):
    start = monotonic()
    best = load_checkpoint(source / "best.pt")
    model = model_from(cfg).eval()
    model.load_state_dict(best["model"], strict=True)
    validation = MiniPoseDataset("validation", cfg)
    indexes = np.linspace(0, len(validation) - 1, 16, dtype=int)
    frames = [read_frame(validation.rows[i])[0] for i in indexes]
    for frame in frames[:8]:
        predict_rgb(model, frame, cfg["size_hw"])
    values = []
    for i in range(96):
        guard(cfg, start, 0, 120)
        then = monotonic()
        predict_rgb(model, frames[i % len(frames)], cfg["size_hw"])
        values.append(monotonic() - then)
    info = {"frames": len(values), "unique_frames": len(frames), "p50_ms": np.quantile(values, .5) * 1000,
            "p95_ms": np.quantile(values, .95) * 1000, "fps": len(values) / sum(values),
            "process_peak_rss_mib": rss_mib(), "scope": "RGB array in RAM to decoded original pixel coordinates"}
    print(json.dumps(info))


def evaluate(source, cfg):
    state = read_json(source / "run.json")
    if state["status"] != "complete" or state["mode"] != "train" or state["signature"] != signature(cfg):
        raise ValueError("The completed training record differs from this protocol")
    best = load_checkpoint(source / "best.pt")
    if best["signature"] != state["signature"] or best["epoch"] != state["best"]["epoch"]:
        raise ValueError("Wrong best checkpoint")
    destination = source / "evaluation"
    if destination.exists():
        raise FileExistsError(destination)
    output = Path(mkdtemp(prefix=".evaluation-in-progress-", dir=source))
    origin = monotonic()
    check = lambda: guard(cfg, origin, 0, 240)
    data = MiniPoseDataset("validation", cfg)
    torch.manual_seed(cfg["seed"])
    model = model_from(cfg)
    before, before_original = infer(model, data, cfg, check)
    model.load_state_dict(best["model"], strict=True)
    after, after_original = infer(model, data, cfg, check)
    for actual, recorded in ((before_original, state["history"][0]["metrics"]), (after_original, best["metrics"])):
        for key in ("pck", "rmse_px", "nme", "loss"):
            if not np.isclose(actual[key], recorded[key], atol=1e-8, rtol=0):
                raise ValueError(f"Could not reproduce training evaluation for {key}")
    b, a = normalized_errors(before), normalized_errors(after)
    map_document = read_json(ROOT / "configs/mini_rgbd/anatomy.json")
    homologues = [entry["mini"] for entry in map_document["matches"] if entry["status"] == "homologous"]
    assert len(set(homologues)) == 12
    all_scores = {name: {"before": scores(b, group), "after": scores(a, group)} for name, group in
                  (("all_25", list(range(25))), ("homologous_12", homologues))}
    joints = {name: {"before": scores(b, [i]), "after": scores(a, [i])} for i, name in enumerate(JOINT_NAMES)}
    charts = extremes(output, data, after, a)
    np.savez_compressed(output / "predictions.npz", before=before["xy"], after=after["xy"], truth=after["truth"],
                        eligible=after["eligible"], sizes=after["wh"], ids=[row["sample_id"] for row in data.rows])
    restart = verify_resume(source, model, best, state, cfg, check)
    gradients = read_journal(source / "gradient_monitor.jsonl")
    snapshots = read_journal(source / "checkpoint_monitor.jsonl")
    norms = np.array([norm for block in gradients for norm in block["preclip_norms"]])
    epochs = []
    prev = 0
    for row in state["history"]:
        k = row["steps"]
        item = row["metrics"]
        values = norms[prev:k]
        epoch = {"epoch": row["epoch"], "train_loss": row.get("train_loss"), "validation_loss": item["loss"],
                 "pck40": item["pck"], "nme": item["nme"], "rmse_px": item["rmse_px"], "coverage": item["coverage"],
                 "grad_p50": float(np.quantile(values, .5)) if len(values) else None,
                 "grad_p95": float(np.quantile(values, .95)) if len(values) else None,
                 "grad_max": float(values.max()) if len(values) else None,
                 "clipped": int(np.count_nonzero(values > cfg["clip_grad_l2"])), "updates": len(values)}
        epochs.append(epoch)
        print("Époque", json.dumps(epoch), flush=True)
        prev = k
    if len(norms) != state["steps"] or not np.isfinite(norms).all() or len(snapshots) != state["epoch"]:
        raise ValueError("Incomplete gradient or checkpoint monitoring")
    result = subprocess.check_output([sys.executable, "-B", __file__, "--run", source.name, "--latency"], text=True)
    timing = json.loads(result)
    torso_mm = a[4][a[5]]
    report = {"best_epoch": best["epoch"], "validation_frames": len(data), "partition": "MINI-RGBD synthetic sequence 01",
              "metrics": all_scores, "joints": joints, "epochs": epochs, "extremes": charts, "inference": timing,
              "normalization": {"strict_px": PIXELS, "torso_fractions": TORSO, "valid_torsos": int(a[5].sum()),
                                "torso_definition": "Ground-truth distance between midpoint of shoulders and midpoint of hips",
                                "torso_length_px_q05_median_q95": np.quantile(torso_mm, [.05, .5, .95]).tolist()},
              "resume": restart,
              "training_peak_rss_mib": max([state["peak_rss_mib"]] + [item["rss_peak_mib"] for item in gradients]),
              "minimum_free_bytes": min([state["free_bytes"]] + [item["free_bytes"] for item in gradients])}
    save_json(output / "metrics.json", report)
    output.rename(destination)
    for name, obj in all_scores.items():
        print(name, json.dumps(obj), flush=True)
    print("Articulation | moyenne initiale → meilleure (px) | PCK@10 meilleur")
    for name, item in joints.items():
        print(f"{name:>16} | {item['before']['mean_px']:6.2f} → {item['after']['mean_px']:6.2f} | "
              f"{item['after']['pck_px']['10']:.1%}", flush=True)
    print("Cas visuels", json.dumps(charts), flush=True)
    print("Latence et mémoire", json.dumps(timing), flush=True)
    print("Reprise vérifiée", json.dumps(restart), flush=True)
    print("Résultats", destination / "metrics.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--latency", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    cfg = load_config()
    source = run_path(args.run)
    if args.latency:
        latency(source, cfg)
    else:
        evaluate(source, cfg)


if __name__ == "__main__":
    main()
