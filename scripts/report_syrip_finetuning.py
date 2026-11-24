"""Compare the SyRIP pilot checkpoints and export validation-only evidence."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

from analyze_syrip_diagnostic import JOINTS, display_series
from src.data.common import check_disk_space, checked_path
from src.data.syrip_finetuning import COCO17, MINIMUM_SPACE, RUNS, SOURCE, load_model, pilot_views, raw_bgr, settings
from src.data.syrip_pose_metrics import evaluate, match_detections
from src.data.syrip_yolo import local_bytes

REPORTS = ROOT / "reports"
DEFAULT_OUTPUT = REPORTS / "finetuning_yolo_syrip"
MODELS = ("baseline", "finetuned")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(local_bytes(path))


def disk_guard():
    check_disk_space(ROOT, MINIMUM_SPACE + 64 * 1024**2)


def capture_pose(samples, ev):
    def observe(row, box, truth, detections):
        candidates, matched = match_detections(box, detections, ev)
        mask = truth[:, 2] > 0
        errors = np.full(len(COCO17), np.nan)
        if matched is not None:
            errors[mask] = np.linalg.norm(np.asarray(matched["points"])[mask, :2] - truth[mask, :2], axis=1)
        samples[row["sample_id"]] = {
            "truth": truth, "gt_box": box, "errors": errors,
            "threshold": ev["pck_threshold"] * math.sqrt(box[2] * box[3]),
            "candidate": matched or max(candidates, key=lambda item: item["score"], default=None),
            "matched": matched is not None,
        }
    return observe


def joint_statistics(samples, evaluated):
    result = []
    for index, name in enumerate(COCO17):
        visible = [s for s in samples.values() if s["truth"][index, 2] > 0]
        errors = [float(s["errors"][index]) for s in visible if s["matched"]]
        good = sum(bool(s["matched"] and s["errors"][index] <= s["threshold"]) for s in visible)
        result.append({
            "index": index, "keypoint": name, "joint_fr": JOINTS[index], "annotated": len(visible),
            "matched": len(errors), "within_pck": good,
            "mean_error_px_matched": float(np.mean(errors)) if errors else None,
            "pck_end_to_end": good / len(visible) if visible else None,
        })
    n = sum(j["annotated"] for j in result)
    k = sum(j["matched"] for j in result)
    diag = evaluated["diagnostics"]["labeled"]
    require(n == diag["eligible_points"] and k == diag["matched_points"], "Joint counts differ from evaluator")
    require(math.isclose(sum(j["within_pck"] for j in result) / n, diag["pck_end_to_end"]),
            "Joint PCK differs from evaluator")
    return result


def errors_on_common_matches(samples, expected):
    paired = [key for key in expected if all(samples[name][key]["matched"] for name in MODELS)]
    result = []
    for index, keypoint in enumerate(COCO17):
        annotated = [key for key in paired if samples["baseline"][key]["truth"][index, 2] > 0]
        means = {name: float(np.mean([samples[name][key]["errors"][index] for key in annotated]))
                 if annotated else None for name in MODELS}
        result.append({"keypoint": keypoint, "joint_fr": JOINTS[index], "points": len(annotated), **means})
    return {"images": len(paired), "joints_mean_px": result}


def case_statistics(scores):
    cases = {}
    for name in MODELS:
        cases[name] = {r["sample_id"]: {
            "matched": bool(r["matched"]),
            "pck": r["labeled"]["within_pck"] / r["labeled"]["eligible"],
            "mean_px": r["labeled"]["sum_error_px"] / r["labeled"]["matched_points"] if r["matched"] else None,
        } for r in scores[name]["images"]}
    return {key: {name: cases[name][key] for name in MODELS} for key in cases["baseline"]}


def select_cases(cases):
    def delta(key):
        return cases[key]["finetuned"]["pck"] - cases[key]["baseline"]["pck"]

    low = sorted(cases, key=lambda k: (
        cases[k]["finetuned"]["matched"], cases[k]["finetuned"]["pck"],
        -(cases[k]["finetuned"]["mean_px"] or 0), k,
    ))
    drop = sorted((k for k in cases if delta(k) < 0), key=lambda k: (delta(k), k))
    gain = sorted((k for k in cases if delta(k) > 0), key=lambda k: (-delta(k), k))
    selected = {}
    for order, label in ((low, "PCK final faible"), (drop, "Plus forte baisse de PCK"),
                         (gain, "Plus forte hausse de PCK")):
        fresh = [k for k in order if k not in selected][:2]
        selected.update(dict.fromkeys(fresh, label))
    selected.update(dict.fromkeys([k for k in low if k not in selected][:6 - len(selected)], "PCK final faible"))
    return selected


def case_figure(output, row, baseline, fine, skeleton):
    image = cv2.cvtColor(raw_bgr(row), cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    truth = baseline["truth"]
    mask = truth[:, 2] > 0
    require(np.array_equal(truth, fine["truth"]), "Overlay ground truth differs between models")
    sample = row["sample_id"].rsplit(":", 1)[1]
    fig = plt.figure(figsize=(14, 10), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 1.12))
    fig.suptitle(f"SyRIP validation {sample} · YOLO11n-Pose", fontsize=16, fontweight="bold")
    gt_color, base_color, fine_color = "#38ded3", "#f0a23d", "#df82bb"
    panels = (
        ("Ground truth", None, None),
        ("Checkpoint COCO", baseline, base_color),
        ("Checkpoint fine-tuné", fine, fine_color),
    )
    for column, (title, result, color) in enumerate(panels):
        ax = fig.add_subplot(grid[0, column])
        ax.imshow(image)
        display_series(ax, truth, mask, baseline["gt_box"], skeleton, gt_color, "o", column == 0)
        handles = [Line2D([], [], color=gt_color, marker="o", label="Ground truth")]
        if result is not None:
            candidate = result["candidate"]
            if candidate is not None:
                x1, y1, x2, y2 = candidate["xyxy"]
                points = np.asarray(candidate["points"])
                display_series(ax, points, mask, [x1, y1, x2 - x1, y2 - y1], skeleton, color, "x", False)
                status = "Appariée" if result["matched"] else "Hors appariement"
                handles.append(Line2D([], [], color=color, marker="x", label=f"{status} · {candidate['score']:.3f}"))
                if result["matched"]:
                    for index in np.flatnonzero(mask):
                        ax.plot([truth[index, 0], points[index, 0]], [truth[index, 1], points[index, 1]],
                                color=color, alpha=.8, linewidth=.95)
            else:
                handles.append(Line2D([], [], color=color, label="Aucun candidat au seuil"))
        ax.set(title=title, xlim=(-.5, width + .5), ylim=(height + .5, -.5))
        ax.axis("off")
        ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=.9)
    chart = fig.add_subplot(grid[1, :])
    y = np.arange(len(COCO17))
    for offset, record, color, caption in ((-.17, baseline, "#b47b2d", "COCO"),
                                           (.17, fine, "#a74d86", "Fine-tuné")):
        valid = np.isfinite(record["errors"])
        if valid.any():
            chart.barh(y[valid] + offset, record["errors"][valid], height=.29, color=color, label=caption)
        else:
            chart.plot([], [], color=color, label=f"{caption} · aucune erreur mesurable")
    chart.axvline(baseline["threshold"], linestyle="--", color="#24334b",
                  label=f"Seuil PCK · {baseline['threshold']:.1f} px")
    chart.set(yticks=y, yticklabels=[f"{i + 1:02d}  {joint}" + ("" if mask[i] else " · absent")
                                   for i, joint in enumerate(JOINTS)],
              xlabel="Distance au ground truth en pixels source", title="Erreurs sur les points annotés")
    chart.invert_yaxis()
    chart.grid(axis="x", alpha=.2)
    chart.set_axisbelow(True)
    chart.legend(loc="lower right", framealpha=1)
    fig.savefig(output, dpi=130)
    plt.close(fig)


def training_figure(output, history, baseline_ap, best_epoch):
    epochs = [row["epoch"] for row in history]
    fig, (loss, pose) = plt.subplots(1, 2, figsize=(9.6, 4.1), layout="constrained")
    loss.plot(epochs, [h["loss_mean"] for h in history], marker="o", color="#22577a")
    loss.set(title="Apprentissage", xlabel="Époque", ylabel="Perte moyenne par lot", xticks=epochs)
    pose.plot(epochs, [100 * h["pose_ap50_95"] for h in history], marker="o", color="#873f70",
              label="Pilote · validation")
    pose.axhline(baseline_ap * 100, linestyle="--", color="#44566c", label="COCO initial · validation")
    pose.axvline(best_epoch, linestyle=":", color="#873f70", label=f"Meilleur checkpoint · époque {best_epoch}")
    pose.set(title="AP OKS50–95 sur les 42 images", xlabel="Époque", ylabel="AP (%)", xticks=epochs)
    pose.legend(frameon=False, fontsize=8)
    for ax in (loss, pose):
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(output, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="syrip-pilot")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run_dir = checked_path(RUNS, args.run)
    output = args.output.resolve()
    require(output.parent == REPORTS, "Use a new folder directly under reports/")
    disk_guard()
    require(not output.exists(), f"Report output already exists: {output}")
    run = read_json(run_dir / "run.json")
    cfg = settings()
    require(run["config"] == cfg and run["stage"] == "fit" and run["status"] == "complete", "Pilot is incomplete")
    require(run["source_sha256"] == cfg["weights"]["sha256"], "Unexpected pilot initialization")
    _, validation, _ = pilot_views(cfg)
    require((run["train"], run["evaluated"], len(validation)) == (143, 42, 42), "Unexpected pilot partition")
    weights = ROOT / "weights/yolo11n-pose.pt"
    baseline, base_hash = load_model(weights, cfg, baseline=True)
    tuned, best_hash = load_model(run_dir / "best.pt", cfg)
    last, last_hash = load_model(run_dir / "last.pt", cfg)
    freeze = cfg["fit"]["freeze_layers"]
    original_state = baseline.model.state_dict()
    frozen = {key: value for key, value in original_state.items()
              if key.startswith("model.") and int(key.split(".")[1]) < freeze}
    for model in (tuned, last):
        state = model.model.state_dict()
        require(frozen and all(torch.equal(value, state[key]) for key, value in frozen.items()),
                "Frozen modules or their buffers differ from the COCO checkpoint")
    del last, original_state, frozen
    scores, samples, joints = {}, {}, {}
    for name, (model, digest) in zip(MODELS, ((baseline, base_hash), (tuned, best_hash)), strict=True):
        samples[name] = {}
        payload = evaluate(model, validation.rows, cfg, guard=disk_guard,
                           observe=capture_pose(samples[name], cfg["evaluation"]))
        scores[name] = {"sha256": digest, **payload}
        joints[name] = joint_statistics(samples[name], payload)
        print(f"{name}: 42 évaluées, AP OKS {payload['coco_ap']['keypoints']['ap50_95']:.6f}", flush=True)
    expected = [row["sample_id"] for row in validation.rows]
    require(all([row["sample_id"] for row in scores[name]["images"]] == expected for name in MODELS)
            and len(set(expected)) == 42, "Model comparison did not use the same 42 samples")
    history = run["epochs"]
    require(len(history) == cfg["fit"]["epochs"] and run["updates"] == min(
        cfg["fit"]["max_steps"], len(history) * math.ceil(run["train"] / cfg["batch_size"])
    ), "Pilot exceeds its protocol or omits training batches")
    best = max(history, key=lambda row: row["pose_ap50_95"])
    require(best["epoch"] == run["best_epoch"] and math.isclose(
        best["pose_ap50_95"], scores["finetuned"]["coco_ap"]["keypoints"]["ap50_95"], abs_tol=1e-8
    ), "Checkpoint selection or AP replay differs from the training record")
    cases = case_statistics(scores)
    selected = select_cases(cases)
    sample_rows = {row["sample_id"]: row for row in validation.rows}
    skeleton = read_json(checked_path(SOURCE, validation.rows[0]["annotation_file"]))["categories"][0]["skeleton"]
    output.mkdir()
    visual = output / "visualisations"
    visual.mkdir()
    charts = []
    for key, reason in selected.items():
        disk_guard()
        filename = f'{key.rsplit(":", 1)[1]}_comparaison.png'
        case_figure(visual / filename, sample_rows[key], samples["baseline"][key], samples["finetuned"][key], skeleton)
        charts.append({"sample_id": key, "reason": reason, "file": f"visualisations/{filename}", **cases[key]})
    training_figure(output / "training_curves.png", history, scores["baseline"]["coco_ap"]["keypoints"]["ap50_95"],
                    run["best_epoch"])
    result = {
        "cohort": "real", "role": "validation", "examples": 42, "validation_ids": expected,
        "manifest_sha256": cfg["view_manifest_sha256"], "config": cfg, "run": str(run_dir.relative_to(ROOT)),
        "best_epoch": run["best_epoch"], "epochs": history, "updates": run["updates"],
        "frozen_layers": freeze, "frozen_parameters_and_buffers_verified": True, "last_sha256": last_hash,
        "resources": run["resources"], "models": scores, "joint_errors": joints,
        "common_match_errors": errors_on_common_matches(samples, expected), "case_figures": charts,
        "free_bytes": shutil.disk_usage(ROOT).free,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Évaluation enregistrée sous {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
