"""Run the paired transfer replications while preserving the original runner and seed 2026."""

import argparse
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch import nn

from scripts import syrip_transfer as transfer
from scripts.mini_pose_train import load_checkpoint, model_from, read_json, save_checkpoint, save_json
from src.data.common import checked_path, sha256
from src.data.mini_rgbd_loader import COCO_BODY_MAPPING

SEEDS = (2027, 2028)
BASE = ROOT / "runs/finetuning"
ARTIFACTS = BASE / "syrip-transfer-replications"


def run_path(seed, arm):
    path = BASE / f"syrip-transfer-v1-seed-{seed}-{arm}"
    if seed not in SEEDS or arm not in transfer.NAMES or path.resolve() != path:
        raise ValueError("Replication paths are fixed and may not redirect")
    return path


def inputs(seed, *, prepare=False):
    cfg, old, rows = transfer.inputs()
    cfg = {**cfg, "seed": seed}
    recipe = {**old["common_protocol"], "seed": seed}
    metadata = {**old, "seed": seed, "common_protocol": recipe}
    directory = ARTIFACTS / f"seed-{seed}"
    file = directory / "initializations.json"
    if prepare and not file.exists():
        directory.mkdir(parents=True, exist_ok=True)
        mini = checked_path(ROOT, old["mini_initialization"])
        if sha256(mini) != old["mini_initialization_sha256"]:
            raise ValueError("The original MINI checkpoint changed")
        torch.manual_seed(seed)
        model = model_from(cfg)
        model.head[-1] = nn.Conv2d(model.head[-1].in_channels, 17, 1)
        nn.init.normal_(model.head[-1].weight, std=.01)
        nn.init.zeros_(model.head[-1].bias)
        a = model.state_dict()
        source = load_checkpoint(mini)["model"]
        b = {key: value.clone() for key, value in source.items() if key not in ("head.3.weight", "head.3.bias")}
        for key in ("head.3.weight", "head.3.bias"):
            b[key] = a[key].clone()
            for coco, index in COCO_BODY_MAPPING.items():
                b[key][coco].copy_(source[key][index])
        digests = {}
        for arm, state in (("A", a), ("B", b)):
            path = directory / f"{transfer.NAMES[arm]}.pt"
            save_checkpoint(path, {"model": state, "seed": seed, "arm": arm})
            digests[path.name] = sha256(path)
        save_json(file, {"sha256": digests, "recipe_sha256": sha256(Path(__file__).resolve()), "seed": seed})
    saved = read_json(file)
    if saved["seed"] != seed or saved["recipe_sha256"] != sha256(Path(__file__).resolve()):
        raise ValueError("The signed replication recipe changed")
    metadata["sha256"] = saved["sha256"]
    for name, digest in saved["sha256"].items():
        if sha256(directory / name) != digest:
            raise ValueError("Replication initial weights failed the SHA-256 check")
    return cfg, metadata, rows


def launch_worker(seed, arm, through):
    path = run_path(seed, arm)
    saved = path / "last.pt"
    if saved.exists():
        epoch = len(load_checkpoint(saved)["run"]["history"])
        if epoch > through:
            return
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--authorize", "--seed", str(seed),
               "--arm", arm, "--through", str(through)]
    subprocess.run(command, check=True, timeout=2400)


def run_seed(seed):
    args = inputs(seed, prepare=True)
    directory = ARTIFACTS / f"seed-{seed}"
    decision = directory / "stage_decision.json"
    # Bind the same runner to isolated paths and weights, so the 2026 script remains byte-identical.
    with patch.multiple(transfer, transfer_directory=lambda arm: run_path(seed, arm),
                        state_for=lambda arm: load_checkpoint(directory / f"{transfer.NAMES[arm]}.pt")["model"]):
        transfer.preflight(*args)
        for through in (0, transfer.HORIZON, transfer.HORIZON * 2):
            if through > transfer.HORIZON and not read_json(decision)["partial_unfreeze"]:
                raise ValueError(f"The unchanged partial-unfreeze gate failed for seed {seed}")
            for arm in transfer.NAMES:
                launch_worker(seed, arm, through)
            if through == transfer.HORIZON and not decision.exists():
                gate = transfer.head_decision(transfer.pair_records(through))
                save_json(decision, gate)
                print("Graine", seed, "dégel commun", gate, flush=True)
        transfer.pair_records(transfer.HORIZON * 2)
        print("Réplication terminée", seed, "180 mises à jour par bras, 10 empreintes appariées", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize", action="store_true", required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--arm", choices=transfer.NAMES)
    parser.add_argument("--through", type=int, choices=(0, 5, 10))
    args = parser.parse_args()
    if subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() != "aya-pose-estimation":
        raise ValueError("Use the project pose estimation branch")
    if args.arm is None and args.through is None:
        for seed in (args.seed,) if args.seed is not None else SEEDS:
            run_seed(seed)
        return
    if args.seed is None or args.arm is None or args.through is None:
        parser.error("A worker needs a seed, arm and budget")
    seed, arm = args.seed, args.arm
    bound_inputs = inputs(seed)
    directory = ARTIFACTS / f"seed-{seed}"
    if args.through == 10 and not read_json(directory / "stage_decision.json")["partial_unfreeze"]:
        raise ValueError("The original stage gate did not pass")
    with patch.multiple(transfer, inputs=lambda: bound_inputs, transfer_directory=lambda a: run_path(seed, a),
                        state_for=lambda a: load_checkpoint(directory / f"{transfer.NAMES[a]}.pt")["model"]):
        transfer.run_arm(arm, args.through, (run_path(seed, arm) / "last.pt").exists())


if __name__ == "__main__":
    main()
