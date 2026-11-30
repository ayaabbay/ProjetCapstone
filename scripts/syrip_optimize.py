"""Compare fixed SyRIP baselines and run controlled pose-head ablations."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from scripts import syrip_progressive as progressive
from scripts.syrip_professional import COCO, primary, read_json, require
from scripts.syrip_train import save_record
from src.data.common import sha256
from src.data.syrip_augmentation import AugmentedTrain
from src.data.syrip_comparison import SimulatedLight, measured_evaluation, paired_bootstrap
from src.data.syrip_finetuning import (
    COCO17, CONFIG, RUNS, SOURCE, load_model, pilot_views, raw_bgr, run_directory,
)
from src.data.syrip_pose_metrics import ground_truth
from src.data.syrip_yolo import csv_rows

OPTIONS = CONFIG.with_name("optimization.json")
HISTORICAL = RUNS / "syrip-aya-phase1-fit/best.pt"
REVIEW = {
    279: {
        "left_elbow": "Le point tombe sur la tête. Vérifier l'occultation et le côté anatomique.",
        "left_wrist": "Le point tombe sur la tête. Vérifier l'occultation et le côté anatomique.",
        **dict.fromkeys(COCO17[:5], "Revoir la visibilité et le placement sur la tête tournée."),
        "right_ankle": "Vérifier la visibilité et la localisation au bord gauche du cadre.",
    },
    300: {
        "right_shoulder": "Le point est sur la région de la tête. Réannoter ou déclarer l'occultation.",
        "right_elbow": "Le point est au sol, à gauche de la tête. Réannoter ou déclarer l'occultation.",
        "right_wrist": "Arbitrer la latéralité et la visibilité en même temps que le coude droit.",
    },
    479: {
        **dict.fromkeys(COCO17[:5], "Revoir la visibilité et l'attribution anatomique sur la tête vue de dos."),
        "left_elbow": "Déjà occulté (v=1). Vérifier position et latéralité du bras masqué.",
        "left_wrist": "Déjà occulté (v=1). Vérifier position et latéralité du bras masqué.",
    },
}


def protect_reserved():
    history = ROOT / "reports/phase2d/v3/syrip_manifest.csv"
    reserved = {str((SOURCE / row["image"]).resolve()) for row in csv_rows(history) if row["role"] == "test"}

    def check(event, args):
        if event != "open" or isinstance(args[0], int):
            return
        path = os.fsdecode(args[0])
        if "/labels/test/" in path or "person_keypoints_validate_infant.json" in path or "/MINI-RGBD" in path:
            raise PermissionError("Unauthorized dataset input")
        if "train_infant" in path or "validate_infant" in path:
            path = str(Path(path).resolve())
            if path in reserved or "/images/validate_infant/" in path:
                raise PermissionError("Reserved SyRIP payload")

    sys.addaudithook(check)


def setup():
    plan, cfg, provenance = progressive.inputs()
    options = read_json(OPTIONS)
    historical = read_json(HISTORICAL.parent / "run.json")
    require(historical["selection"]["step"] == 140
            and historical["selection"]["stage"] == "pose_head"
            and historical["cohort"] == plan["cohort"]
            and historical["plan"]["audited_manifest_sha256"] == plan["audited_manifest_sha256"]
            and historical["config"] == cfg
            and historical["plan"]["stages"][0] == plan["stages"][0]
            and sha256(HISTORICAL) == historical["checkpoints"]["best.pt"]
            and sha256(COCO) == historical["source_sha256"] == cfg["weights"]["sha256"],
            "Historical baseline does not match the controlled protocol")
    hardware = {"seconds": options["seconds_per_training_run"], "peak_rss_mib": options["peak_rss_mib"]}
    plan.update(hardware, stages=plan["stages"][:1], max_updates=historical["selection"]["step"])
    provenance["sources"].update({str(path.relative_to(ROOT)): sha256(path) for path in (
        Path(__file__), OPTIONS, HISTORICAL, ROOT / "src/data/syrip_augmentation.py",
        ROOT / "src/data/syrip_comparison.py",
    )})
    protect_reserved()
    return plan, cfg, provenance, options


def draw_pose(image, box, points, flagged=()):
    result = image.copy()
    x, y, w, h = box
    cv2.rectangle(result, (round(x), round(y)), (round(x + w), round(y + h)), (30, 225, 255), 2)
    for index, (x, y, visibility) in enumerate(points):
        if visibility == 0:
            continue
        coordinate = (round(x), round(y))
        color = (70, 90, 255) if COCO17[index] in flagged else (255, 235, 60)
        cv2.circle(result, coordinate, 5, color, -1 if visibility == 2 else 2, cv2.LINE_AA)
        position = (coordinate[0] + 6, coordinate[1] - 7)
        cv2.putText(result, str(index + 1), position, cv2.FONT_HERSHEY_SIMPLEX, .47, (10, 10, 10), 3, cv2.LINE_AA)
        cv2.putText(result, str(index + 1), position, cv2.FONT_HERSHEY_SIMPLEX, .47, color, 1, cv2.LINE_AA)
    return result


def write_image(path, image):
    require(cv2.imwrite(str(path), image), "Visualization could not be written")


def manual_review(output, cfg):
    output.mkdir(exist_ok=True)
    old_train, _, _ = pilot_views(cfg)
    source = read_json(SOURCE / "annotations/person_keypoints_train_infant.json")
    result = {}
    for image_id, findings in REVIEW.items():
        key = f"syrip:train_infant:{image_id}"
        row, = (row for row in old_train.rows if row["sample_id"] == key)
        annotation, = (entry for entry in source["annotations"] if entry["image_id"] == image_id)
        require(annotation["id"] == int(float(row["annotation_id"])), "Review annotation identity differs")
        image = raw_bgr(row)
        box, points = ground_truth(row)
        original_points = np.reshape(annotation["keypoints"], (17, 3)).tolist()
        panel = draw_pose(image, box, points, findings)
        legend_width = 250
        height = max(panel.shape[0], 530)
        board = np.full((height, panel.shape[1] + legend_width, 3), 26, dtype=np.uint8)
        board[:panel.shape[0], :panel.shape[1]] = panel
        x = panel.shape[1] + 10
        cv2.putText(board, f"SyRIP {image_id} | revue", (x, 34), cv2.FONT_HERSHEY_SIMPLEX, .59, (245, 245, 245), 1)
        for index, (name, (_, _, v)) in enumerate(zip(COCO17, points, strict=True), 1):
            color = (70, 90, 255) if name in findings else (255, 235, 60)
            cv2.putText(board, f"{index:2d} {name}  v={int(v)}", (x, 38 + index * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, .52, color, 1, cv2.LINE_AA)
        write_image(output / f"{image_id}.png", board)
        result[image_id] = {"sample_id": key, "displayed_box_xywh": box, "original_box_xywh": annotation["bbox"],
                            "original_points_xyv": dict(zip(COCO17, original_points, strict=True)),
                            "review": findings, "status": "pending_human_validation"}
        print(f"Revue {image_id}  {', '.join(findings)}  {output / f'{image_id}.png'}", flush=True)
    save_record(output / "review.json", result)


def augmented(train, experiment, seed, options):
    if experiment in {"control", "E5"}:
        return train
    return AugmentedTrain(train, seed, photo=options["train_photo"] if experiment in {"E2", "E4"} else None,
                          geometry=options["train_geometry"] if experiment in {"E3", "E4"} else None)


def augmentation_examples(output, train, cfg, options):
    output.mkdir()
    for index in (4, 15, 28):
        variants = [train[index]] + [augmented(train, e, cfg["seed"] + index, options)[index]
                                     for e in ("E2", "E3", "E4")]
        panels = []
        for name, sample in zip(("source", "photo", "geometrie", "combinaison"), variants, strict=True):
            pixels = np.rint(sample["image"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            size = pixels.shape[0]
            x, y, w, h = sample["boxes"][0].numpy() * size
            points = sample["keypoints"][0].numpy() * [size, size, 1]
            panel = draw_pose(pixels[..., ::-1], (x - w / 2, y - h / 2, w, h), points)
            cv2.putText(panel, name, (9, 21), cv2.FONT_HERSHEY_SIMPLEX, .55, (50, 235, 255), 2)
            panels.append(panel)
        write_image(output / f"train-{variants[0]['sample_id'].rsplit(':', 1)[1]}.png", cv2.hconcat(panels))


def evaluate_checkpoint(path, size, conditions, directory, plan, cfg, options, validation):
    cfg = {**cfg, "image_size": size}
    validation.size = size
    started = time.monotonic()
    evaluation_plan = {**plan, "seconds": options["seconds_per_evaluation"]}
    guard = lambda: progressive.guard(evaluation_plan, started)
    model, digest = load_model(path, cfg, baseline=(path == COCO), runtime_dir=directory / ".runtime")
    values = {}
    for condition in conditions:
        simulation = options["simulated_light"]
        predictor = model if condition == "clean" else SimulatedLight(model, simulation[condition], simulation["seed"])
        scores, packets = measured_evaluation(predictor, validation, cfg, guard)
        values[condition] = {"scores": scores, "packets": packets}
    guard()
    return {"conditions": values, "size": size, "checkpoint": str(path.relative_to(ROOT)), "sha256": digest,
            "seconds": time.monotonic() - started,
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}


def scores(record, condition="clean"):
    return record["conditions"][condition]["scores"]


def metrics(record, condition="clean"):
    data = scores(record, condition)
    keypoints, box = (data["coco_ap"][k] for k in ("keypoints", "bbox"))
    d = data["diagnostics"]
    latency = data["latency_ms"]
    return {"AP_OKS": keypoints["ap50_95"], "pose_AP50": keypoints["ap50"], "pose_AP75": keypoints["ap75"],
            "PCK": d["labeled"]["pck_end_to_end"], "RMSE": d["labeled"]["rmse_letterbox_normalized_matched"],
            "AP_box": box["ap50_95"], "box_AP50": box["ap50"], "box_AP75": box["ap75"],
            "matches": d["matched"], "coverage": d["coverage"], "p50_ms": latency["p50_after_first"],
            "p95_ms": latency["p95_after_first"],
            "peak_RSS_MiB": record.get("stress_peak_rss_mib", record["peak_rss_mib"])
            if condition != "clean" else record["peak_rss_mib"]}


def display(name, record, condition="clean"):
    values = {k: round(v, 5) if v is not None else None for k, v in metrics(record, condition).items()}
    print(f"{name} / {record['size']} px / {condition}  {json.dumps(values)}", flush=True)


def benchmarks(output, options, check):
    results = {}
    identity = None
    for size in options["resolutions"]:
        for label in ("coco", "historical"):
            check()
            destination = output / f"benchmark-{label}-{size}.json"
            subprocess.run([sys.executable, "-B", __file__, "_benchmark", "--run", output.name,
                            "--label", label, "--size", str(size)], check=True,
                           timeout=options["seconds_per_evaluation"] + 20)
            results[label, size] = read_json(destination)
            entry = results[label, size]
            observed = [(r["sample_id"], r["group"]) for r in entry["conditions"]["clean"]["packets"]]
            if identity is None:
                identity = observed
            require(len(identity) == 40 and observed == identity, "Benchmark validation populations differ")
            display(label, entry)
    return results


def bootstrap_label(candidates, options, check, condition="clean"):
    pairs = [(a["conditions"][condition]["packets"], b["conditions"][condition]["packets"]) for a, b in candidates]
    return paired_bootstrap(pairs, seed=options["bootstrap_seed"], replicates=options["bootstrap_replicates"], guard=check)


def choose_resolution(output, table, plan, cfg, options, check):
    baseline = table["historical", cfg["image_size"]]
    decisions = {}
    for size in options["resolutions"]:
        entry = table["historical", size]
        gates = progressive.promotes(scores(entry), scores(baseline), plan)
        fast = metrics(entry)["p95_ms"] <= options["inference_p95_limit_ms"]
        decisions[size] = {"faster_than_limit": fast, "quality_gates_relative_320": gates,
                           "ready_for_promotion": bool(gates["passes"] and fast),
                           "selected_as_candidate": bool(fast and all(gates["gates"][key]
                            for key in ("pose_ap", "pck", "coverage", "box_ap")))}
    possible = [size for size, result in decisions.items() if result["selected_as_candidate"]]
    candidate = max(possible, key=lambda n: (metrics(table["historical", n])["AP_OKS"], -n), default=cfg["image_size"])
    uncertainty = {"historical_vs_coco_320": bootstrap_label(
        [(baseline, table["coco", cfg["image_size"]])], options, check)}
    for size in options["resolutions"]:
        if size != cfg["image_size"]:
            uncertainty[f"historical_{size}_vs_320"] = bootstrap_label(
                [(table["historical", size], baseline)], options, check)
    save_record(output / "resolution.json", {"selected_for_E5": candidate, "decisions": decisions,
                                             "rule": "Screen on aggregate quality and latency, enforce joint gates at promotion.",
                                             "bootstrap": uncertainty})
    print(f"Résolution candidate  {candidate}px, plafond p95 {options['inference_p95_limit_ms']:.2f} ms", flush=True)
    return candidate


def experiment(output, label, seed, size, plan, cfg, provenance, options, reference, check):
    check()
    config = {**cfg, "seed": seed, "image_size": size}
    train, validation = progressive.audited_views(plan, config)
    probe_train = augmented(train, label, seed, options)
    destination = run_directory(f"{output.name}-{label.lower()}-s{seed}")
    print(f"Début {label}, graine {seed}, {size}px, plafond {plan['max_updates']} pas", flush=True)
    model, _ = load_model(COCO, config, baseline=True, runtime_dir=destination / ".runtime")
    _, evidence = progressive.technical_probe(model, probe_train, validation, config, plan, check)
    save_record(destination / "preflight.json", {"passed": True, "optimizer_updates": 0, "probes": evidence,
                                               "augmentation": label, "seed": seed})
    del model
    progressive.train_run(destination, plan, config, {**provenance, "experiment": label,
                          "optimization": options, "reference_sha256": reference["sha256"]},
                          augmented(train, label, seed, options), validation, scores(reference))
    record = read_json(destination / "run.json")
    require(record["status"] in {"complete", "stopped_guardrail"}, "Unexpected experiment termination")
    # The trainer reserves best.pt for a qualifying epoch, or copies COCO as a fallback.
    qualified = record["selection"]["model"] == "fine_tuned"
    candidate = destination / ("best.pt" if qualified else "last.pt")
    evaluation = evaluate_checkpoint(candidate, size, ("clean", "mild", "strong"),
                                     destination, plan, cfg, options, validation)
    save_record(destination / "evaluation.json", evaluation)
    for condition in ("clean", "mild", "strong"):
        display(f"{label}/{seed}/{candidate.name}", evaluation, condition)
    print(f"Checkpoint analysé  {candidate}", flush=True)
    return {"label": label, "seed": seed, "qualified_by_coco": qualified,
            "record": record, "evaluation": evaluation, "candidate": str(candidate.relative_to(ROOT))}


def compare(item, references, plan, options, check):
    candidate = item["evaluation"]
    historical, coco = references["historical"], references["coco"]
    gates = progressive.promotes(scores(candidate), scores(historical), plan)
    return {"checkpoint": item["candidate"], "passes_historical": gates["passes"],
            "historical_gates": gates, "promising": bool(item["qualified_by_coco"] and gates["passes"]),
            "bootstrap_vs_historical": bootstrap_label([(candidate, historical)], options, check),
            "bootstrap_vs_coco": bootstrap_label([(candidate, coco)], options, check),
            "stress_bootstrap_vs_historical": {name: bootstrap_label(
                [(candidate, historical)], options, check, name) for name in ("mild", "strong")},
            "metrics": {name: {role: metrics(record, name) for role, record in
                              (("candidate", candidate), ("historical", historical), ("coco", coco))}
                        for name in ("clean", "mild", "strong")},
            "joint_deltas_px": {name: {joint: {
                role: (data["mean_px"] - scores(record, name)["joints"][joint]["mean_px"]
                       if data["mean_px"] is not None and scores(record, name)["joints"][joint]["mean_px"] is not None
                       else None)
                for role, record in (("historical", historical), ("coco", coco))}
                for joint, data in scores(candidate, name)["joints"].items()}
                for name in ("clean", "mild", "strong")}}


def previous_control(output, seed):
    path = RUNS / f"{output.name}-control-s{seed}"
    if not path.exists():
        return None
    record = read_json(path / "run.json")
    evaluation = read_json(path / "evaluation.json")
    checkpoint = ROOT / evaluation["checkpoint"]
    require(record["config"]["seed"] == seed and checkpoint.parent == path
            and sha256(checkpoint) == evaluation["sha256"], "Previous paired control is inconsistent")
    return {"evaluation": evaluation, "candidate": evaluation["checkpoint"]}


def suite(output, plan, cfg, provenance, options, *, resume_e5=False):
    started = time.monotonic()
    previous = read_json(output / "summary.json") if resume_e5 else None
    if previous:
        require(previous["experiments"]["E5"]["status"] == "skipped" and "decision" in previous,
                "E5 must be pending in an existing completed suite")
    elapsed = previous["resources"]["seconds"] if previous else 0
    budget = {**plan, "seconds": options["seconds_for_suite"] - elapsed}
    check = lambda: progressive.guard(budget, started)
    train, validation = progressive.audited_views(plan, cfg)
    if resume_e5:
        table = {(name, size): read_json(output / f"benchmark-{name}-{size}.json")
                 for size in options["resolutions"] for name in ("coco", "historical")}
        require(all(entry["sha256"] == sha256(COCO if name == "coco" else HISTORICAL)
                    for (name, _), entry in table.items()), "Benchmark checkpoints differ")
    else:
        manual_review(output / "manual_review", cfg)
        augmentation_examples(output / "augmentation_examples", train, cfg, options)
        table = benchmarks(output, options, check)
    resolution = choose_resolution(output, table, plan, cfg, options, check)
    seed, native = cfg["seed"], cfg["image_size"]
    if resume_e5:
        require(resolution != native, "Stored benchmark does not justify E5")
    references = {}
    for size in sorted({native, resolution}):
        references[size] = {}
        for name, path in (("coco", COCO), ("historical", HISTORICAL)):
            artifact = output / f"reference-{name}-{size}.json"
            if artifact.exists():
                full = read_json(artifact)
                require(full["sha256"] == table[name, size]["sha256"]
                        and full["conditions"]["clean"] == table[name, size]["conditions"]["clean"],
                        "Existing reference differs from the benchmark")
                references[size][name] = full
                continue
            stress = evaluate_checkpoint(path, size, ("mild", "strong"), output, plan, cfg, options, validation)
            full = deepcopy(table[name, size])
            full["conditions"].update(stress["conditions"])
            full["stress_peak_rss_mib"] = stress["peak_rss_mib"]
            save_record(artifact, full)
            references[size][name] = full
            for condition in ("mild", "strong"):
                display(name, full, condition)

    summary = previous or {"cohort": plan["cohort"], "test_images_read": 0,
                           "resources": {"cpu_threads": cfg["threads"], "run_seconds_limit": plan["seconds"],
                                         "RAM_limit_MiB": plan["peak_rss_mib"]}, "experiments": {}, "repetitions": {}}
    summary["resolution_candidate"] = resolution
    completed = {}

    def execute(label, size):
        record = experiment(output, label, seed, size, plan, cfg, provenance, options,
                            references[size]["coco"], check)
        completed[label] = record
        comparison = compare(record, references[size], plan, options, check)
        if size != native:
            current, operating = record["evaluation"], references[native]["historical"]
            policy = progressive.promotes(scores(current), scores(operating), plan)
            comparison["against_historical_320"] = {"gates": policy,
                "bootstrap": bootstrap_label([(current, operating)], options, check)}
            comparison["promising"] = (comparison["promising"] and policy["passes"]
                                       and metrics(current)["p95_ms"] <= options["inference_p95_limit_ms"])
        summary["experiments"][label] = comparison
        save_record(output / "summary.json", summary)
        print(f"Décision provisoire {label}  prometteuse={comparison['promising']}  "
              f"IC={comparison['bootstrap_vs_historical']}", flush=True)

    if not resume_e5:
        for label in ("E2", "E3"):
            execute(label, native)
        if all(summary["experiments"][label]["promising"] for label in ("E2", "E3")):
            execute("E4", native)
        else:
            summary["experiments"]["E4"] = {"status": "skipped", "reason": "E2 et E3 doivent réussir les seuils"}
    if resolution != native:
        execute("E5", resolution)
    else:
        summary["experiments"]["E5"] = {"status": "skipped", "reason": "La résolution candidate reste 320"}

    controls = {}
    eligible = [(info["paired_bootstrap"]["ap_oks"]["ci95"][0], label)
                for label, info in summary["repetitions"].items() if info["passes"]]
    for label, first in completed.items():
        if not summary["experiments"][label]["promising"]:
            continue
        size = first["evaluation"]["size"]
        pairs = [(first["evaluation"], references[native]["historical"])]
        repetitions = [{"seed": seed, "candidate": first["candidate"], "control": str(HISTORICAL.relative_to(ROOT)),
                        "clean": metrics(first["evaluation"])}]
        gates = [summary["experiments"][label]["promising"]]
        for next_seed in options["secondary_seeds"]:
            if next_seed not in controls:
                controls[next_seed] = previous_control(output, next_seed) or experiment(
                    output, "control", next_seed, native, plan, cfg, provenance,
                    options, references[native]["coco"], check)
            control = controls[next_seed]
            current = experiment(output, label, next_seed, size, plan, cfg, provenance, options,
                                 references[size]["coco"], check)
            benchmark = scores(control["evaluation"])
            seed_gain = progressive.promotes(scores(current["evaluation"]), benchmark, plan)["passes"]
            gates.append(bool(seed_gain and current["qualified_by_coco"]))
            pairs.append((current["evaluation"], control["evaluation"]))
            repetitions.append({"seed": next_seed, "candidate": current["candidate"], "control": control["candidate"],
                                "clean": metrics(current["evaluation"]), "gains_over_seed_control": gates[-1]})
        uncertainty = bootstrap_label(pairs, options, check)
        admit = (sum(gates) >= 2 and uncertainty["ap_oks"]["ci95"][0] > 0
                 and uncertainty["pck"]["delta"] >= 0)
        summary["repetitions"][label] = {"seeds": repetitions, "paired_bootstrap": uncertainty, "passes": admit}
        if admit:
            eligible.append((uncertainty["ap_oks"]["ci95"][0], label))
    winner = max(eligible)[1] if eligible else None
    summary["decision"] = {"winner": winner, "checkpoint": summary["experiments"][winner]["checkpoint"] if winner else
                           str(HISTORICAL.relative_to(ROOT))}
    free = check()
    summary["resources"].update(seconds=elapsed + time.monotonic() - started, free_bytes=free)
    save_record(output / "summary.json", summary)
    print(f"Décision finale  {json.dumps(summary['decision'], ensure_ascii=False)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    command = commands.add_parser("suite")
    command.add_argument("--run", required=True)
    command.add_argument("--authorize-training", action="store_true")
    command.add_argument("--continue-e5", action="store_true",
                         help="Reuse verified benchmarks from a completed suite with E5 pending")
    worker = commands.add_parser("_benchmark")
    worker.add_argument("--run", required=True)
    worker.add_argument("--label", choices=("coco", "historical"), required=True)
    worker.add_argument("--size", type=int, required=True)
    args = parser.parse_args()
    if args.action == "suite" and not args.authorize_training:
        parser.error("Explicit --authorize-training is required")
    plan, cfg, provenance, options = setup()
    if args.action == "suite":
        directory = progressive.existing_run(args.run) if args.continue_e5 else run_directory(args.run)
        suite(directory, plan, cfg, provenance, options, resume_e5=args.continue_e5)
    else:
        require(args.size in options["resolutions"], "Unconfigured benchmark resolution")
        directory = progressive.existing_run(args.run)
        output = directory / f"benchmark-{args.label}-{args.size}.json"
        require(not output.exists(), "Benchmark artifact already exists")
        _, validation = progressive.audited_views(plan, cfg)
        path = COCO if args.label == "coco" else HISTORICAL
        result = evaluate_checkpoint(path, args.size, ("clean",), directory, plan, cfg, options, validation)
        save_record(output, result)


if __name__ == "__main__":
    main()
