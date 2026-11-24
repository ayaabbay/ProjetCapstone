"""Export the three-model validation comparison for a completed Experiment A."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from analyze_syrip_diagnostic import JOINTS, display_series
from scripts.syrip_professional import (
    COCO, COMPONENTS, EXPERIMENTS, experiment_settings, full_evaluation, read_json, require,
)
from scripts.syrip_train import save_record
from src.data.common import check_disk_space, checked_path, sha256
from src.data.syrip_finetuning import COCO17, SOURCE, load_model, pilot_views, raw_bgr

MODES = ("coco", "historical", "A")
NAMES = ("COCO initial", "Pilote historique", "A · LR réduit")
COLORS = ("#c39237", "#a74d86", "#267a55")


def compare_models(scores, rows):
    common = [row["sample_id"] for row in rows if all(
        scores[name]["poses"][row["sample_id"]]["matched"] for name in MODES)]
    pair = [row["sample_id"] for row in rows if all(
        scores[name]["poses"][row["sample_id"]]["matched"] for name in ("coco", "A"))]
    groups = defaultdict(list)
    cases = {}
    summary = {}
    rows_by_id = {row["sample_id"]: row for row in rows}
    for row in rows:
        key = row["sample_id"]
        groups[row["group_id"]].append(key)
        cases[key] = {"group": row["group_id"], "models": {}}
    for name in MODES:
        s = scores[name]
        confidence = defaultdict(list)
        by_image = {image["sample_id"]: image for image in s["images"]}
        for key, pose in s["poses"].items():
            point_confidence = float(np.mean(np.asarray(pose["candidate"]["points"])[:, 2])) if pose["matched"] else None
            d = by_image[key]["labeled"]
            cases[key]["models"][name] = {"pck_numerator": d["within_pck"], "pck_denominator": d["eligible"],
                "matched": pose["matched"], "candidate_iou": pose["candidate_iou"],
                "candidate_confidence": pose["candidate"]["score"] if pose["candidate"] else None,
                "max_valid_box_confidence": pose["valid_box_confidence"],
                "avg_point_confidence": point_confidence,
                "errors_px": dict(zip(COCO17, pose["errors_px"], strict=True))}
            for field, value in (("top_box", pose["top_box_confidence"]),
                                 ("valid_box", pose["valid_box_confidence"]), ("points", point_confidence)):
                if value is not None:
                    confidence[field].append(value)
        summary[name] = {field: s[field] for field in ("coco_ap", "diagnostics", "by_group", "joints", "latency_ms")}
        summary[name]["confidence_medians"] = {k: float(np.median(v)) for k, v in confidence.items()}
        summary[name]["group_macro_pck"] = float(np.mean([
            v["labeled"]["pck_end_to_end"] for v in s["by_group"].values()]))

    def aggregate(keys, names):
        result = {}
        for name in names:
            errors = [scores[name]["poses"][k]["errors_px"] for k in keys]
            means = {}
            for index, joint in enumerate(COCO17):
                usable = [e[index] for e in errors if e[index] is not None]
                means[joint] = float(np.mean(usable)) if usable else None
            normalized = [e / max(int(rows_by_id[key]["width"]), int(rows_by_id[key]["height"]))
                          for key, errors_i in zip(keys, errors) for e in errors_i if e is not None]
            result[name] = {"joints_mean_px": means,
                            "rmse_normalized": float(np.sqrt(np.mean(np.square(normalized)))) if normalized else None}
        return {"images": len(keys), "models": result}

    # Resample whole provenance groups, paired across models.
    differences = [sum(cases[key]["models"]["A"]["pck_numerator"]
                       - cases[key]["models"]["coco"]["pck_numerator"] for key in keys) for keys in groups.values()]
    counts = [sum(cases[key]["models"]["A"]["pck_denominator"] for key in keys) for keys in groups.values()]
    rng = np.random.default_rng(2026)
    sampled = rng.integers(0, len(groups), size=(5000, len(groups)))
    delta = np.asarray(differences)[sampled].sum(axis=1) / np.asarray(counts)[sampled].sum(axis=1)
    return {"models": summary, "cases": cases, "common_three": aggregate(common, MODES),
            "common_coco_A": aggregate(pair, ("coco", "A")),
            "descriptive_paired_group_bootstrap_pck_delta_95": np.quantile(delta, [.025, .975]).tolist()}


def plot_timeline(path, run, steps, old, initial):
    fig, panels = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    x = [r["update"] for r in steps]
    panels[0].plot(x, [r["loss"] for r in steps], color="#252830", alpha=.27)
    for component in COMPONENTS:
        values = [r["loss_components"][component] for r in steps]
        panels[0].plot(x[6:], np.convolve(values, np.ones(7) / 7, mode="valid"), label=component)
    panels[0].set_ylabel("Perte pondérée")
    panels[0].legend(title="Moyenne mobile sur 7 lots", ncols=5, frameon=False, fontsize=8)
    milestones = run["milestones"]
    for field, label, color in (("pose_ap", "AP pose OKS", "#267a55"), ("pck", "PCK annoté", "#326184")):
        panels[1].plot([m["step"] for m in milestones], [100 * m[field] for m in milestones], "o-", color=color,
                       label=label)
    panels[1].plot([0, 72, 144, 216, 288, 360], [100 * initial] + [100 * v for v in old],
                   "o--", color="#a74d86", label="AP pose · pilote historique")
    panels[1].set_ylabel("Validation (%)")
    panels[1].legend(frameon=False, fontsize=8)
    panels[2].plot(x, [s["lr"] * 1e5 for s in steps], drawstyle="steps-post", color="#326184")
    panels[2].set_ylabel("LR × 100 000")
    grad_axis = panels[2].twinx()
    grad_axis.plot(x, [s["grad_l2"] for s in steps], color="#a8552b", alpha=.45)
    grad_axis.set_ylabel("Norme L2 gradient", color="#a8552b")
    panels[2].set_xlabel("Mises à jour")
    for ax in panels:
        ax.grid(alpha=.15)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def comparison_figure(path, row, scores, skeleton):
    image = cv2.cvtColor(raw_bgr(row), cv2.COLOR_BGR2RGB)
    key = row["sample_id"]
    truth = np.asarray(scores["coco"]["poses"][key]["truth"])
    gt_box = scores["coco"]["poses"][key]["box"]
    mask = truth[:, 2] > 0
    height, width = image.shape[:2]
    fig = plt.figure(figsize=(15, 8), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=(1, 1.5))
    fig.suptitle(f"SyRIP validation {key.rsplit(':', 1)[-1]} · trois checkpoints")
    for idx, title in enumerate(("Vérité terrain", *NAMES)):
        ax = fig.add_subplot(grid[0, idx])
        ax.imshow(image)
        display_series(ax, truth, mask, gt_box, skeleton, "#38ded3", "o", idx == 0)
        if idx:
            record = scores[MODES[idx - 1]]["poses"][key]
            candidate = record["candidate"]
            if candidate:
                x1, y1, x2, y2 = candidate["xyxy"]
                points = np.asarray(candidate["points"])
                display_series(ax, points, mask, [x1, y1, x2 - x1, y2 - y1], skeleton,
                               COLORS[idx - 1], "x", False)
                app = "appariée" if record["matched"] else "hors appariement"
                title += f"\n{app} · score {candidate['score']:.2f} · IoU {record['candidate_iou']:.2f}"
                if record["matched"]:
                    for point in np.flatnonzero(mask):
                        ax.plot([truth[point, 0], points[point, 0]], [truth[point, 1], points[point, 1]],
                                color=COLORS[idx - 1], alpha=.75, linewidth=.8)
            else:
                title += "\naucun candidat"
        ax.set(title=title, xlim=(-.5, width + .5), ylim=(height + .5, -.5))
        ax.axis("off")
    chart = fig.add_subplot(grid[1, :])
    y = np.arange(len(COCO17))
    for i, (name, color, title) in enumerate(zip(MODES, COLORS, NAMES)):
        errors = np.asarray(scores[name]["poses"][key]["errors_px"], dtype=float)
        finite = np.isfinite(errors)
        if finite.any():
            chart.barh(y[finite] + (i - 1) * .24, errors[finite], height=.22, color=color, label=title)
        else:
            chart.plot([], [], color=color, label=title + " · écart non mesurable")
    chart.axvline(scores["coco"]["poses"][key]["threshold_px"], linestyle="--", color="#24334b", label="Seuil PCK")
    chart.set(yticks=y, yticklabels=JOINTS, xlabel="Erreur par articulation (pixels source)")
    chart.invert_yaxis()
    chart.grid(axis="x", alpha=.2)
    chart.legend(loc="lower right", framealpha=.95)
    fig.savefig(path, dpi=125)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    path = checked_path(EXPERIMENTS, args.run)
    output = ROOT / "reports/finetuning_syrip_professional"
    require(not (output / "metrics.json").exists(), "Report metrics already exist")
    check_disk_space(ROOT, 3 * 2**30 + 64 * 2**20)
    plan, cfg, sources = experiment_settings()
    train, validation, _ = pilot_views(cfg, partition_manifests=sources)
    run = read_json(path / "run.json")
    require(run["status"] == "complete" and run["updates"] == 360 and run["experiment"] == "A",
            "Experiment A has not completed")
    preflight = read_json(path / "preflight.json")
    for name, digest in run["checkpoints"].items():
        require(sha256(path / name) == digest, f"Artifact hash mismatch: {name}")
    best = run["best_finetuned"]
    selection = run["selection"]
    require(run["checkpoints"]["best_finetuned.pt"] == best["sha256"], "Fine-tuned alias mismatch")
    require(run["checkpoints"]["best.pt"] == selection.get("sha256", run["source_sha256"]),
            "Guarded best mismatch")
    require(run["checkpoints"]["last.pt"] == run["milestones"][-1]["sha256"], "Last alias mismatch")
    resume = torch.load(path / "resume_state.pt", map_location="cpu", weights_only=False)
    require(resume["updates"] == 360 and resume["checkpoint_sha256"] == run["checkpoints"]["last.pt"]
            and resume["scheduler"]["lr"] == run["milestones"][-1]["lr"]
            and resume["optimizer"]["state"] and resume["rng"]["loader_epoch_start_generator"].numel() > 0,
            "Resume-state bundle differs from the last checkpoint")
    steps = [json.loads(line) for line in (path / "steps.jsonl").read_text().splitlines()]
    train_ids = {row["sample_id"] for row in train.rows}
    require([s["update"] for s in steps] == list(range(1, 361)), "Missing update telemetry")
    for epoch in range(1, 6):
        ids = [sample for step in steps if step["epoch"] == epoch for sample in step["ids"]]
        require(len(ids) == 143 and set(ids) == train_ids, f"Epoch {epoch} used the wrong training cohort")

    baseline_model, _ = load_model(COCO, cfg, baseline=True, runtime_dir=path / ".runtime")
    a = type(baseline_model)(str(path / "best_finetuned.pt"), task="pose")
    archived = read_json(path / best["metrics"])
    repeated = full_evaluation(a, validation, cfg)
    require(all(repeated[k] == archived[k] for k in ("coco_ap", "diagnostics", "by_group", "joints", "poses")),
            "Saved candidate does not reproduce its recorded validation")
    scores = {"coco": read_json(path / "reference.json"), "historical": read_json(path / "historical.json"), "A": repeated}
    metrics = compare_models(scores, validation.rows)
    early = next(entry for entry in run["milestones"] if entry["step"] == 72)
    signal = early["pose_ap"] >= plan["early_signal"]["pose_ap_at_72_min"] and early["matched"] >= plan["early_signal"]["matched_at_72_min"]
    metrics.update({"selection": selection, "best_epoch_A": best["epoch"], "best_finetuned": best,
                    "config": cfg, "versions": run["versions"], "preflight": preflight,
                    "checkpoints_sha256": run["checkpoints"], "milestones": run["milestones"],
                    "resources": run["resources"], "updates": run["updates"], "early_signal_passed": signal,
                    "candidate_rescore_exact": True})
    metrics["training_by_epoch"] = []
    for epoch, archived_epoch in enumerate(run["epochs"], 1):
        ss = [s for s in steps if s["epoch"] == epoch]
        metrics["training_by_epoch"].append({**archived_epoch, "lr": ss[0]["lr"],
            "loss_components_mean": {name: float(np.mean([s["loss_components"][name] for s in ss])) for name in COMPONENTS},
            "gradient_l2_median": float(np.median([s["grad_l2"] for s in ss])),
            "positive_anchors_mean_per_image": float(np.mean([n for s in ss for n in s["positive_anchors_per_image"]]))})
    metrics["telemetry"] = {"gradient_l2_min": min(s["grad_l2"] for s in steps),
                            "gradient_l2_max": max(s["grad_l2"] for s in steps),
                            "first_gradient_l2": steps[0]["grad_l2"]}

    summary = metrics["cases"]
    pck = lambda key, name: summary[key]["models"][name]["pck_numerator"]
    worst = sorted(summary, key=lambda key: (summary[key]["models"]["A"]["matched"], pck(key, "A"), key))
    gain = sorted(summary, key=lambda key: (pck(key, "coco") - pck(key, "A"), key))
    loss = sorted(summary, key=lambda key: (pck(key, "A") - pck(key, "coco"), key))
    controlled = [key for key in summary if key.rsplit(":", 1)[-1] in ("213", "112", "115")]
    selected = list(dict.fromkeys(worst[:2] + gain[:2] + loss[:2] + controlled))
    skeleton = read_json(SOURCE / "annotations/person_keypoints_train_infant.json")["categories"][0]["skeleton"]
    figures = output / "visualisations"
    figures.mkdir(exist_ok=False)
    keyed = {row["sample_id"]: row for row in validation.rows}
    metrics["visualisations"] = {}
    for key in selected:
        filename = f"{key.rsplit(':', 1)[-1]}_comparaison.png"
        comparison_figure(figures / filename, keyed[key], scores, skeleton)
        metrics["visualisations"][key] = f"visualisations/{filename}"
    old = [read_json(ROOT / f"runs/finetuning/syrip-pilot/epoch_{epoch:03d}_metrics.json")
           ["coco_ap"]["keypoints"]["ap50_95"] for epoch in range(1, 6)]
    plot_timeline(output / "training_curves.png", run, steps, old, plan["expected_reference"]["pose_ap"])
    save_record(output / "metrics.json", metrics)
    print(json.dumps({"guarded_best": selection["model"], "best_epoch_A": best["epoch"],
                      "AP_A": best["pose_ap"], "early_ap": early["pose_ap"], "early_signal_passed": signal,
                      "comparative_figures": len(selected)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
