"""Paired transfer of the two MINI-RGBD donors onto the sealed SyRIP release."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from scripts import syrip_transfer as transfer
from scripts.mini_pose_train import load_checkpoint, load_config, read_json, save_json
from src.data.common import sha256
from src.data.mini_rgbd_loader import COCO_BODY_MAPPING
from src.data.syrip_release import DIGEST, released_rows
from src.data.syrip_transfer_metrics import paired_intervals

RUNS = ROOT / "runs/finetuning"
DONORS = {"A": RUNS/"mini-fit-v1/best.pt", "B": RUNS/"mini-deep-v1-full-backbone/best.pt"}
DEEP_RECEIPT = RUNS/"mini-deep-v1-full-backbone/run.json"


def matched(seed, resume):
    cfg = load_config()
    cfg.update(seed=seed, max_seconds=float("inf"))
    source = transfer.PREP if seed == 2026 else RUNS/f"syrip-transfer-replications/seed-{seed}"
    source_meta = read_json(source/"initializations.json")
    common = source/"A-imagenet.pt"
    if sha256(common) != source_meta["sha256"][common.name]:
        raise ValueError("Changed common head")
    receipt = read_json(DEEP_RECEIPT)
    if sha256(DONORS["B"]) != receipt["best_sha256"]:
        raise ValueError("Changed deep MINI donor")
    original = load_checkpoint(DONORS["A"])
    original_resume = load_checkpoint(DONORS["A"].with_name("best_resume.pt"))
    if any(not torch.equal(v, original_resume["model"][k]) for k, v in original["model"].items()):
        raise ValueError("Historical best and its saved state differ")
    protocol = read_json(transfer.PREP/"initializations.json")["common_protocol"]
    protocol.update(seed=seed)
    init = {}
    for arm, donor in DONORS.items():
        start = {key:value.clone() for key,value in load_checkpoint(common)["model"].items()}
        old = load_checkpoint(donor)["model"]
        for key, param in start.items():
            if key in ("head.3.weight", "head.3.bias"):
                for coco, mini in COCO_BODY_MAPPING.items():
                    param[coco].copy_(old[key][mini])
            else:
                param.copy_(old[key])
        init[arm] = start
    import hashlib
    signatures = {}
    for arm in init:
        marker = hashlib.sha256()
        for key,value in sorted(init[arm].items()):
            marker.update(key.encode()+value.numpy().tobytes())
        signatures[f"{transfer.NAMES[arm]}.pt"] = marker.hexdigest()
    view = [r for role in ("train","validation") for r in released_rows(role)]
    metadata = {"common_protocol":protocol,"sha256":signatures,"cohort_manifest_sha256":DIGEST}
    transfer.inputs = lambda: (cfg, metadata, view)
    transfer.transfer_directory = lambda arm: RUNS/f"syrip-mini-donor-v1-{seed}-{arm}"
    transfer.state_for = lambda arm: init[arm]
    for arm in DONORS:
        path = transfer.transfer_directory(arm)
        if path.exists() and not resume:
            raise FileExistsError(path)
        if not (path/"last.pt").exists():
            transfer.run_arm(arm,5,False)
        transfer.run_arm(arm,10,True)
    paths = [transfer.transfer_directory(arm) for arm in DONORS]
    left,right = [read_json(path/"run.json") for path in paths]
    if [x["batch_sha256"] for x in left["history"]] != [x["batch_sha256"] for x in right["history"]]:
        raise ValueError("The paired donor arms used different minibatches")
    predictions = [read_json(path/"predictions-10.json") for path in paths]
    result = {"seed":seed,"steps_per_arm":left["steps"], "checkpoint_sha256":{k:sha256(v) for k,v in DONORS.items()},
              "endpoints":{arm:transfer.metrics_line(record["history"][-1]["metrics"])
                           for arm,record in zip(DONORS,(left,right),strict=True)},
              "bootstrap":paired_intervals(*predictions,seed=91723,repetitions=2000,check=lambda:None)}
    save_json(RUNS/f"syrip-mini-donor-v1-{seed}.json",result)
    print(result,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(2026,2027), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--authorize-training", action="store_true", required=True)
    args=parser.parse_args()
    matched(args.seed,args.resume)
