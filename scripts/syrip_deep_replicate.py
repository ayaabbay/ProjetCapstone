"""Replicate the coverage-preserving SyRIP candidate at a fixed epoch."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import torch

from scripts import syrip_deep_fit as fit
from scripts.syrip_professional import primary, publish_copy, read_json, require
from scripts.syrip_progressive import inputs, promotes
from scripts.syrip_train import save_record
from src.data.common import sha256
from src.data.syrip_comparison import measured_evaluation, paired_bootstrap
from src.data.syrip_finetuning import load_model


def replicate(seed, worker, resume):
    name = f"syrip-deep-v1-seed-{seed}"
    plan = fit.AUDIT / f"replication-plan-{seed}.json"
    if worker:
        fit.PLAN = plan
        fit.train_run(name, "historical", resume)
        return
    output = fit.RUNS / name
    snapshot = fit.RUNS / f"{name}-matched"
    reference = fit.RUNS / "syrip-deep-v1-historical-eligible"
    baseline = fit.RUNS / "syrip-deep-v1-historical"
    fixed = read_json(reference / "run.json")["selection"]["epoch"]
    original_plan = read_json(fit.PLAN)
    require(read_json(baseline / "run.json")["plan"] == original_plan, "Baseline plan changed")
    expected = {**original_plan, "seed": seed}
    if resume:
        require(read_json(plan) == expected, "Replication plan changed")
    else:
        require(not plan.exists(), "Replication plan already exists")
        save_record(plan, expected)
    command = [sys.executable, "-B", "-u", __file__, "--seed", str(seed), "--worker", "--authorize-training"]
    if resume:
        command.append("--resume")
    with (fit.AUDIT / f"replication-seed-{seed}.log").open("a", buffering=1) as log, subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            if line.startswith(f"{{'epoch': {fixed},"):
                run = read_json(output / "run.json")
                sample = run["history"][-1]
                require(sample["epoch"] == fixed and sha256(output / "last.pt") == run["checkpoints"]["last.pt"],
                        "The matched checkpoint was superseded before capture")
                snapshot.mkdir()
                digest = publish_copy(output / "last.pt", snapshot / "best.pt")
                require(digest == run["checkpoints"]["last.pt"], "Matched checkpoint digest changed")
                save_record(snapshot / "run.json", {"seed": seed, "selection": sample,
                                                    "checkpoints": {"best.pt": digest}})
        if process.wait():
            raise RuntimeError("Replication worker stopped before completion")
    archived = read_json(snapshot / "run.json")
    require(archived["selection"]["epoch"] == fixed, "Different replication selection epoch")
    torch.set_num_threads(expected["threads"])
    cv2.setNumThreads(1)
    audit_plan, cfg, _ = inputs()
    cfg.update({key: expected[key] for key in ("image_size", "batch_size", "seed", "threads")})
    _, validation = fit.sets(cfg, audit_plan)
    profiles = {}
    for label, path in (("historical", fit.HISTORICAL), ("seed_2026", reference / "best.pt"),
                        (f"seed_{seed}", snapshot / "best.pt")):
        model, _ = load_model(path, cfg, runtime_dir=snapshot / ".runtime")
        profiles[label] = measured_evaluation(model, validation, cfg, fit.disk_guard)
    baseline_metric, baseline_packets = profiles["historical"]
    profile = {"epoch": fixed, "seeds": [2026, seed],
               "metrics": {k: primary(value[0]) for k, value in profiles.items()}}
    for label, (score, packets) in profiles.items():
        if label != "historical":
            profile[label] = {"checks": promotes(score, baseline_metric, audit_plan),
                              "paired": paired_bootstrap([(packets, baseline_packets)], seed=91723, replicates=2000,
                                                         guard=fit.disk_guard)}
    profile["both_seeds_paired"] = paired_bootstrap(
        [(packets, baseline_packets) for label, (_, packets) in profiles.items() if label != "historical"],
        seed=91723, replicates=2000, guard=fit.disk_guard)
    save_record(snapshot / "comparison.json", profile)
    print(profile, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(2027, 2028), required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--authorize-training", action="store_true", required=True)
    args = parser.parse_args()
    replicate(args.seed, args.worker, args.resume)
