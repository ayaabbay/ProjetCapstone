"""Compare the staged SyRIP candidates with both frozen reference checkpoints."""

import argparse
import csv
import json
from math import sqrt
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from scipy.stats import rankdata
import torch

from scripts.syrip_deep_fit import COCO, HISTORICAL, PLAN, disk_guard, sets
from scripts.syrip_professional import primary, read_json
from scripts.syrip_progressive import inputs, promotes
from scripts.syrip_train import save_record
from src.data.syrip_augmentation import photometric
from src.data.syrip_comparison import SimulatedLight, measured_evaluation, paired_bootstrap
from src.data.syrip_finetuning import RUNS, load_model, raw_bgr, run_directory
from src.data.syrip_pose_metrics import match_detections
from src.data.syrip_transfer_metrics import packet, summarize
from src.data.syrip_yolo import FLIP17
from src.models.operational_pose import CONFIG, EDGES, OperationalPose
from src.data.common import sha256

ARM_NAMES = ("coco", "historical")
LOW_LIGHT = {"brightness": .48, "gamma": 1.6, "blur_sigma": 0., "noise_std": .016, "contrast": 1.}


def localization(packets, cfg):
    points = []
    confidences, correct = [], []
    equivalent, reversed_pairs = 0, 0
    for row in packets:
        _, match = match_detections(row["box"], row["detections"], cfg["evaluation"])
        gt = np.asarray(row["points"])
        predicted = np.asarray(match["points"]) if match else None
        points.append(packet(row["sample_id"], row["group"], gt[:, :2], gt[:, 2], row["box"],
                             (row["width"], row["height"]), predicted[:, :2] if match else None))
        if not match:
            continue
        valid = gt[:, 2] > 0
        distances = np.linalg.norm(predicted[valid, :2] - gt[valid, :2], axis=1)
        confidences.extend(predicted[valid, 2])
        correct.extend(distances <= .1 * points[-1]["scale"])
        for left, right in enumerate(FLIP17):
            if left >= right or min(gt[left, 2], gt[right, 2]) <= 0:
                continue
            natural = np.linalg.norm(predicted[[left, right], :2] - gt[[left, right], :2], axis=1).sum()
            switched = np.linalg.norm(predicted[[left, right], :2] - gt[[right, left], :2], axis=1).sum()
            equivalent += 1
            reversed_pairs += int(switched + .05 * sqrt(row["box"][2] * row["box"][3]) < natural)
    result = summarize(points)
    result["left_right"] = {"pairs_where_swapped_matching_is_closer_with_margin": reversed_pairs,
                            "eligible_matched_pairs": equivalent}
    y = np.asarray(correct, dtype=bool)
    s = np.asarray(confidences)
    count = int(y.sum())
    auc = ((rankdata(s)[y].sum() - count * (count + 1) / 2) / (count * (len(y) - count))
           if 0 < count < len(y) else None)
    result["joint_confidence"] = {"scope": "matched poses, labeled joints only", "count": len(y),
                                  "auroc_for_pck_0.1": float(auc) if auc is not None else None,
                                  "brier_for_pck_0.1": float(np.mean((s - y) ** 2)) if len(y) else None}
    return result


def operational(path, validation, output, resolution):
    policy = read_json(CONFIG)
    policy.update(checkpoint=str(path.relative_to(ROOT)), sha256=sha256(path),
                  baseline=path == COCO, resolution=resolution)
    pipe = OperationalPose(policy)
    frame = raw_bgr(validation.rows[0])
    scenarios = [frame] * 12 + [np.zeros_like(frame)] * 15 + [frame] * 12
    times, emitted = [], []
    for index, image in enumerate(scenarios):
        start = perf_counter()
        pose = pipe.process_bgr(image, index / 25)
        elapsed = (perf_counter() - start) * 1000
        json.dumps(pose, allow_nan=False)
        times.append(elapsed)
        emitted.append(pose)
    save_record(output, emitted)
    if any(pose.get("schema") != "nannycare.pose.v1" for pose in emitted):
        raise ValueError("Operational schema changed")
    return {"local_rgb_frame_to_json_p50_p95_ms": np.quantile(times[2:], (.5, .95)).tolist(),
            "schema": emitted[0]["schema"], "frames": len(emitted),
            "scope": "Repeated validation RGB frame, black frames and reacquisition; no camera or GUI"}


class SimulatedOcclusion(SimulatedLight):
    def predict(self, frame, **kwargs):
        obscured = frame.copy()
        width = frame.shape[1]
        obscured[:, int(.42 * width):int(.54 * width)] = 114
        return self.model.predict(obscured, **kwargs)


def draw_panel(image, box, points, title, color, truth=None):
    image = image.copy()
    points = np.asarray(points)
    if truth is not None:
        truth = np.asarray(truth)
        for gt, pred in zip(truth, points, strict=True):
            if gt[2] > 0:
                a, b = tuple(np.rint(gt[:2]).astype(int)), tuple(np.rint(pred[:2]).astype(int))
                cv2.line(image, a, b, (90, 170, 255), 2, cv2.LINE_AA)
                cv2.circle(image, a, 3, (90, 170, 255), -1)
    xy = [tuple(x) for x in np.rint(points[:, :2]).astype(int)]
    for i, j in EDGES:
        if points[i, 2] > 0 and points[j, 2] > 0:
            cv2.line(image, xy[i], xy[j], color, 2, cv2.LINE_AA)
    for joint, pt in enumerate(xy):
        if points[joint, 2] > 0:
            cv2.circle(image, pt, 3, color, -1)
            cv2.putText(image, str(joint), pt, cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
    if box is not None:
        x1, y1, x2, y2 = np.rint(box).astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    image = cv2.resize(image, (640, round(640 * image.shape[0] / image.shape[1])))
    image = cv2.copyMakeBorder(image, 28, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(image, title, (9, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def visualizations(output, validation, packets, cfg, chosen):
    trials = ("coco", "historical", chosen)
    by_rank = sorted(range(len(validation)), key=lambda i: packets[chosen][i]["pck_counts"][0])
    for i in dict.fromkeys((by_rank[0], by_rank[1], by_rank[len(by_rank)//2], by_rank[-1])):
        row = validation.rows[i]
        image = raw_bgr(row)
        data = packets[chosen][i]
        x, y, w, h = data["box"]
        panels = [draw_panel(image, [x, y, x + w, y + h], data["points"], "COCO17 ground truth", (110, 220, 90))]
        for label in trials:
            info = packets[label][i]
            _, match = match_detections(info["box"], info["detections"], cfg["evaluation"])
            panels.append(draw_panel(image, match["xyxy"] if match else None,
                                     match["points"] if match else np.zeros((17, 3)),
                                     f"{label}  PCK {info['pck_counts'][0]}/{info['pck_counts'][1]}",
                                     (255, 220, 70), data["points"] if match else None))
        sheet = cv2.vconcat((cv2.hconcat(panels[:2]), cv2.hconcat(panels[2:])))
        if not cv2.imwrite(str(output / (row["sample_id"].replace(":", "-") + ".jpg")), sheet):
            raise OSError("Unable to save signed validation visualizations")


def low_light_visualization(output, validation, packets, cfg, chosen):
    ranked = sorted(range(len(validation)), key=lambda i: packets[chosen][i]["pck_counts"][0])
    selected = {ranked[0], ranked[len(ranked) // 2]}
    rng = np.random.default_rng(2026)
    for i, row in enumerate(validation.rows):
        image = raw_bgr(row).astype(np.float32) / 255
        degraded = np.rint(photometric(image, LOW_LIGHT, rng) * 255).astype(np.uint8)
        if i not in selected:
            continue
        gt = packets[chosen][i]
        x, y, w, h = gt["box"]
        panels = [draw_panel(degraded, [x, y, x+w, y+h], gt["points"],
                             "Reference | simulated low light", (110, 220, 90))]
        for label in ("historical", chosen):
            info = packets[label][i]
            _, match = match_detections(info["box"], info["detections"], cfg["evaluation"])
            panels.append(draw_panel(degraded, match["xyxy"] if match else None,
                                     match["points"] if match else np.zeros((17, 3)),
                                     f"{label}  PCK {info['pck_counts'][0]}/{info['pck_counts'][1]}",
                                     (255, 220, 70), gt["points"] if match else None))
        name = "sim-low-light-" + row["sample_id"].replace(":", "-") + ".jpg"
        if not cv2.imwrite(str(output / name), cv2.hconcat(panels)):
            raise OSError("Unable to save the simulated low-light comparison")


def curves(output, records):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(11, 10), layout="constrained")
    for label, data in records.items():
        history = data["history"]
        x = [row["epoch"] for row in history]
        for axis, key in zip(axes[:2].flat, ("train_loss", "validation_loss", "pose_ap", "pck"), strict=True):
            axis.plot(x, [row[key] for row in history], label=label)
            axis.set(xlabel="Époque", ylabel=key.replace("_", " "))
            axis.legend()
        axes[2, 0].plot(x, [max(row["learning_rates"]) for row in history], label=label)
        axes[2, 0].set(xlabel="Époque", ylabel="LR maximal")
        axes[2, 1].plot(x, [row["training_metrics"]["pck"] - row["pck"] for row in history], label=label)
        axes[2, 1].set(xlabel="Époque", ylabel="PCK train − validation")
        for axis in axes[2]:
            axis.legend()
    for axis in axes.flat:
        for boundary in (5, 13):
            axis.axvline(boundary + .5, color=".55", lw=.8, ls=":")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def verify_training_states(records, cfg, output):
    checks = {}
    for arm, record in records.items():
        root = RUNS / f"syrip-deep-v1-{arm}"
        model, digest = load_model(root / "last.pt", cfg, runtime_dir=output / ".runtime")
        state = torch.load(root / "resume.pt", map_location="cpu", weights_only=True)
        current = model.model.state_dict()
        final_epoch = record["history"][-1]["epoch"]
        if (state["record"]["checkpoints"]["last.pt"] != digest
                or state["record"]["history"][-1]["epoch"] != final_epoch
                or state["scheduler"]["last_epoch"] != final_epoch
                or current.keys() != state["network"].keys()
                or any(not torch.equal(value, state["network"][key]) for key, value in current.items())):
            raise ValueError("Stored epoch-boundary recovery does not reproduce last.pt")
        checks[arm] = {"epoch": final_epoch, "resume_sha256": sha256(root / "resume.pt"), "last_sha256": digest,
                       "optimizer_entries": len(state["optimizer"]["state"]), "identical_model_state": True}
    save_record(output / "resume_checks.json", checks)


def selection_summary(results, resolution, paths):
    candidates = []
    for size, comparisons in results.items():
        for label, row in comparisons.items():
            candidates.append({"model": label, "checkpoint": str(paths[label].relative_to(ROOT)),
                               "size": int(size), "pose_ap": row["standard"]["pose_ap"],
                               "matched": row["standard"]["matched"],
                               "worst_simulated_ap": min(score["pose_ap"] for score in row["simulations"].values()),
                               "p95_ms": row["latency_ms"]["p95_after_first"]})
    frontier = []
    for row in candidates:
        vector = row["pose_ap"], row["matched"], row["worst_simulated_ap"], -row["p95_ms"]
        for alternative in candidates:
            other = alternative["pose_ap"], alternative["matched"], alternative["worst_simulated_ap"], -alternative["p95_ms"]
            if other != vector and all(a >= b for a, b in zip(other, vector, strict=True)):
                break
        else:
            frontier.append(row)
    baseline_size = results[str(resolution)]
    qualifying = [label for label, row in baseline_size.items()
                  if row.get("promotion", {}).get("passes")
                  and row["paired_vs_historical"]["ap_oks"]["ci95"][0] > 0]
    return {"accuracy": max(candidates, key=lambda r: r["pose_ap"]),
            "simulated_robustness": max(candidates, key=lambda r: r["worst_simulated_ap"]),
            "pareto_frontier": frontier,
            "qualifying_on_reused_development_validation_only": qualifying,
            "scope": "Exploratory, single-seed training and repeated development-set checkpoint selection"}


def comparison(output, resolutions):
    audit_plan, cfg, _ = inputs()
    plan = read_json(PLAN)
    cfg.update({key: plan[key] for key in ("image_size", "batch_size", "seed", "threads")})
    torch.set_num_threads(cfg["threads"])
    cv2.setNumThreads(1)
    _, val = sets(cfg, audit_plan)
    records = {arm: read_json(RUNS / f"syrip-deep-v1-{arm}/run.json") for arm in ARM_NAMES}
    if not all(r["status"] in {"complete", "early_stopped"} for r in records.values()):
        raise ValueError("Comparison requires completed arms")
    verify_training_states(records, cfg, output)
    paths = {"coco": COCO, "historical": HISTORICAL,
             **{f"new_{a}": RUNS / f"syrip-deep-v1-{a}/best.pt" for a in ARM_NAMES}}
    for arm in ARM_NAMES:
        eligible = RUNS / f"syrip-deep-v1-{arm}-eligible/best.pt"
        if eligible.is_file():
            paths[f"eligible_{arm}"] = eligible
    results = {}
    for size in resolutions:
        eval_cfg = {**cfg, "image_size": size}
        rows, packets, low_light = {}, {}, {}
        for label, path in paths.items():
            model, _ = load_model(path, eval_cfg, baseline=label == "coco", runtime_dir=output / ".runtime")
            score, packets[label] = measured_evaluation(model, val, eval_cfg, disk_guard)
            rows[label] = {"standard": primary(score), "coco_ap": score["coco_ap"], "latency_ms": score["latency_ms"],
                           "localization": localization(packets[label], eval_cfg), "joints": score["joints"]}
            print(size, label, rows[label]["standard"], flush=True)
            corruptions = {"low_light": LOW_LIGHT,
                           "blur": {"brightness": 1., "gamma": 1., "blur_sigma": 2.2,
                                    "noise_std": 0., "contrast": 1.}}
            rows[label]["simulations"] = {}
            for mode, factors in corruptions.items():
                sim = SimulatedLight(model, factors, seed=2026)
                sim_score, sim_packets = measured_evaluation(sim, val, eval_cfg, disk_guard)
                rows[label]["simulations"][mode] = {**primary(sim_score),
                                                    "localization": localization(sim_packets, eval_cfg)}
                if mode == "low_light":
                    low_light[label] = sim_packets
            sim = SimulatedOcclusion(model, {}, seed=2026)
            sim_score, sim_packets = measured_evaluation(sim, val, eval_cfg, disk_guard)
            rows[label]["simulations"]["central_occlusion"] = {
                **primary(sim_score), "localization": localization(sim_packets, eval_cfg)}
            if size == plan["image_size"]:
                rows[label]["operational_smoke"] = operational(path, val, output / f"stream-{label}.json", size)
        if size == plan["image_size"]:
            candidates = [label for label in paths if label not in ARM_NAMES]
            winner = max(candidates, key=lambda label: rows[label]["standard"]["pose_ap"])
            visualizations(output, val, packets, eval_cfg, winner)
            low_light_visualization(output, val, low_light, eval_cfg, winner)
            reference = read_json(paths["new_historical"].parent / "baseline-historical.json")
            for candidate in candidates:
                evaluation = rows[candidate]
                evaluation["promotion"] = promotes(
                    {"diagnostics": {"matched": evaluation["standard"]["matched"],
                                     "labeled": {"pck_end_to_end": evaluation["standard"]["pck"]}},
                     "joints": evaluation["joints"], "coco_ap": evaluation["coco_ap"]},
                    reference, audit_plan)
                evaluation["paired_vs_historical"] = paired_bootstrap(
                    [(packets[candidate], packets["historical"])], seed=91723, replicates=2000, guard=disk_guard)
        results[str(size)] = rows
        save_record(output / "comparison.json", results)
    curves(output / "learning_curves.png", records)
    save_record(output / "selection.json", selection_summary(results, plan["image_size"], paths))
    with (output / "joint_errors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("size", "model", "joint", "annotated", "matched", "mean_px", "pck"))
        for size, models in results.items():
            for name, metrics in models.items():
                for joint, row in metrics["joints"].items():
                    writer.writerow((size, name, joint, row["annotated"], row["matched"], row["mean_px"], row["pck"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", choices=(320, 480, 640), default=(480,))
    parser.add_argument("--run", default="syrip-deep-v1-comparison")
    args = parser.parse_args()
    comparison(run_directory(args.run), args.sizes)
