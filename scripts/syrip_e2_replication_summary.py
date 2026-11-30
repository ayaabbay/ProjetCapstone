"""Aggregate E2 replications on one fixed validation cohort and verify batch pairing."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy.stats import rankdata

from scripts.mini_pose_prepare_transfer import SyripTransferView
from scripts.mini_pose_train import load_checkpoint, loader, read_json, save_json
from scripts.syrip_e2_evaluate import NAMES
from scripts.syrip_next_train import CONFIG, e2_destination, sealed_inputs
from src.data.syrip_transfer_metrics import arrays, SUBSETS

SEEDS = (2026, 2027, 2028)
ESSENTIAL = {"wrist", "ankle", "elbow", "knee"}


def verify_run(seed):
    cfg, metadata, rows = sealed_inputs(seed)
    dest = e2_destination(seed)
    e2 = read_json(dest/"run.json")
    b = read_json(metadata["b_run"]/"run.json")
    state = load_checkpoint(dest/"last.pt")
    best = load_checkpoint(dest/"best.pt")
    assert len(e2["history"]) == 10 and e2["updates"] == 180 and e2["protocol"]["seed"] == seed
    assert e2["initialization_sha256"] == b["signature"]["initialization"]
    assert state["record"] == e2 and best["epoch"] == e2["best_epoch"] and state["rng"].dtype == torch.uint8
    optimizer = state["optimizer"]
    steps = [{int(optimizer["state"][p]["step"]) for p in group["params"] if p in optimizer["state"]}
             for group in optimizer["param_groups"]]
    assert steps == [{180}, {90}]
    view = SyripTransferView(rows, cfg, "train", augment=True)
    for epoch, (left, right) in enumerate(zip(e2["history"], b["history"], strict=True), 1):
        view.epoch = epoch
        digest = hashlib.sha256()
        ids = []
        for batch in loader(view, cfg["batch_size"], seed+epoch):
            ids.extend(batch["id"])
            digest.update(json.dumps(batch["id"]).encode())
            for k in ("image", "points", "mask", "inverse"):
                digest.update(batch[k].numpy().tobytes())
        assert digest.hexdigest() == right["batch_sha256"]
        assert hashlib.sha256("\n".join(ids).encode()).hexdigest() == left["sample_order_sha256"]
    print(seed, "dix empreintes historiques B reproduites et ordre E2 confirmé, AdamW sauvegardé", flush=True)
    return {"epochs_verified":10, "updates":180, "best_epoch":best["epoch"],
            "seconds":e2["seconds"],"training_peak_rss_mib":e2["peak_rss_mib"]}


def stats(entries):
    a = np.asarray(entries, dtype=float)
    if not np.isfinite(a).all():
        return None
    return {"mean":float(a.mean()), "sd":float(a.std(ddof=1)), "values":a.tolist()}


def scalars(m):
    a = m["all_17"]
    return {**{f"pck_{k}":m[k]["pck_box"]["0.1"] for k in SUBSETS},
            "pck_torso":a["pck_torso"]["0.2"],"oks":m["oks_mean"],
            "loc_ap":m.get("localization_ap",{}).get("all_17",{}).get("ap50_95"),
            "nme":a["nme_box_scale_matched"],"rmse":a["rmse_px"],"pose_coverage":m["pose_coverage"],
            "point_coverage":a["coverage"], "outside":m["outside_gt_box_labeled"],
            "swap_like":m["swap_like_pairs"],"occluded_pck":m["visibility"]["1"]["pck_box"]["0.1"],
            "auroc":m["confidence_covered"]["auroc_on_covered"],
            **dict(zip(("p50","p90","p99"),a["p50_p90_p99_px"],strict=True))}


def prepare(rows):
    v,d,s,t = arrays(rows)
    confidence = np.array([r["joint_scores"] if r["joint_scores"] is not None else [np.nan]*17 for r in rows])
    return v,d,s,t,confidence,np.array([r["oks"] for r in rows]),np.array([r["outside_gt_box"] for r in rows])


BOOT_NAMES = ("pck_all_17","pck_body_12","pck_face_5","pck_torso","oks","nme","rmse","p50","p90","p99","outside","point_coverage","auroc")


def boot_values(data, draws):
    result = []
    for idx in draws:
        v,d,s,t,c,oks,out = (a[idx] for a in data)
        near = d <= .1*s
        known = v>0
        covered = known & np.isfinite(d)
        torso = known & np.isfinite(t)
        err = d[covered]
        m = covered & np.isfinite(c)
        hit = near[m]
        p, q = hit.sum(), (~hit).sum()
        auc = (rankdata(c[m])[hit].sum()-p*(p+1)/2)/(p*q) if p and q else np.nan
        result.append([*[(near[:,j]&known[:,j]).sum()/known[:,j].sum() for j in SUBSETS.values()],
                       ((d<=.2*t)&torso).sum()/torso.sum(),oks.mean(),(d/s)[covered].mean(),
                       np.sqrt((err**2).mean()),*np.quantile(err,[.5,.9,.99]),
                       (known&out).sum()/len(idx)*len(data[0]),covered.sum()/known.sum(),auc])
    return np.asarray(result)


def main():
    base = ROOT/"runs/finetuning"
    out = base/"syrip-next-E2-replications"
    out.mkdir(exist_ok=True)
    comparisons = {seed:read_json(e2_destination(seed)/"comparison.json") for seed in SEEDS}
    packets = {seed:read_json(e2_destination(seed)/"comparison_predictions.json") for seed in SEEDS}
    reference = [(r["id"],r["group"]) for r in packets[2026]["B"]]
    for seed in SEEDS:
        for name in NAMES:
            assert [(r["id"],r["group"]) for r in packets[seed][name]] == reference
    by_group = defaultdict(list)
    for i, (_,g) in enumerate(reference):
        by_group[g].append(i)
    groups = list(by_group.values())
    rng = np.random.default_rng(2026)
    draws = [[i for k in rng.integers(len(groups),size=len(groups)) for i in groups[k]] for _ in range(4000)]
    paired = {}
    boot = {}
    table = {}
    for name in NAMES:
        points = [scalars(comparisons[s]["clean"][name]) for s in SEEDS]
        table[name] = {k:stats([p[k] for p in points]) for k in points[0]}
        print(name, table[name], flush=True)
        boot[name] = sum(boot_values(prepare(packets[s][name]), draws) for s in SEEDS)/len(SEEDS)
    for name, ref in (("B","A"),("E2_annotated","A"),("E2_annotated","B"),("E2_YOLO","B"),
                      ("E2_YOLO","E2_annotated"),("E2_YOLO","YOLO")):
        d = {}
        for k in table[name]:
            if table[name][k] is not None and table[ref][k] is not None:
                d[k] = stats(np.subtract(table[name][k]["values"],table[ref][k]["values"]))
        interval = np.nanquantile(boot[name]-boot[ref],[.025,.975],axis=0).T.tolist()
        label=f"{name}_minus_{ref}"
        paired[label]={"seed_differences":d,"paired_group_ci95":dict(zip(BOOT_NAMES,interval,strict=True))}
        print(label, paired[label], flush=True)
    joints = {}
    for j in comparisons[2026]["clean"]["B"]["joint"]:
        matrix = {name:{key:stats([comparisons[s]["clean"][name]["joint"][j][key]
                                 if key!="pck" else comparisons[s]["clean"][name]["joint"][j]["pck_box"]["0.1"]
                                 for s in SEEDS]) for key in ("pck","mean_px","rmse_px")} for name in NAMES}
        matrix["E2_minus_B"] = {k:stats(np.subtract(matrix["E2_annotated"][k]["values"],matrix["B"][k]["values"]))
                                for k in ("pck","mean_px","rmse_px")}
        joints[j] = matrix
        print(j, matrix["E2_minus_B"], flush=True)
    stress = {condition:{name:{key:stats([comparisons[s]["stress"][condition][name][key] for s in SEEDS])
                              for key in ("pck","oks","rmse","coverage")} for name in NAMES}
              for condition in comparisons[2026]["stress"]}
    for condition, values in stress.items():
        print("Robustesse",condition,{name:m["pck"]["mean"] for name,m in values.items()},flush=True)
    checked = {s:verify_run(s) for s in SEEDS}
    gates = {s:comparisons[s]["gates"] for s in SEEDS}
    rules = read_json(CONFIG)["e2_selection"]
    for seed in SEEDS:
        assert read_json(e2_destination(seed)/"run.json")["criteria"] == rules
    delta = paired["E2_annotated_minus_B"]
    effect = delta["seed_differences"]
    failing_joints = [k for k in joints if k.split("_")[-1] in ESSENTIAL
                      and joints[k]["E2_minus_B"]["pck"]["mean"] < -rules["max_essential_pck_drop"]]
    combined = {"pck":effect["pck_all_17"]["mean"]>=rules["min_pck_gain"],
                "paired_ci":delta["paired_group_ci95"]["pck_all_17"][0]>0,
                "essential":not failing_joints,
                "rmse":effect["rmse"]["mean"]<=rules["max_rmse_increase_px"],
                "p99":effect["p99"]["mean"]<=rules["max_p99_increase_px"],
                "outside":effect["outside"]["mean"]<=0,
                "hybrid_latency":all(g["hybrid_latency"] for g in gates.values())}
    status = {"seeds":list(SEEDS),"validation_images":len(reference),"groups":len(groups),"bootstrap_draws":len(draws),
              "metrics":table,"paired":paired,"joints":joints,"robustness":stress,"verification":checked,
              "gates_by_seed":gates,"aggregate_gates":combined,"essential_regressions":failing_joints,
              "benchmarks":{s:comparisons[s]["isolated_cpu_benchmark"] for s in SEEDS},
              "checkpoint_bytes":{s:comparisons[s]["checkpoint_bytes"] for s in SEEDS}}
    save_json(out/"aggregate.json",status)
    print("Critères historiques",gates,"Agrégat",combined,"régressions",failing_joints,flush=True)


if __name__ == "__main__":
    main()
