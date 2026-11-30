"""Aggregate three paired seeds over one fixed cohort, without fitting any model."""

import json
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.stats import rankdata

from scripts.mini_pose_train import read_json, save_json
from scripts.syrip_transfer_replicate import ARTIFACTS, run_path
from src.data.syrip_finetuning import COCO17
from src.data.syrip_transfer_metrics import arrays, SUBSETS

SEEDS = (2026, 2027, 2028)


def scalars(metrics):
    all_points = metrics["all_17"]
    quantiles = all_points["p50_p90_p99_px"]
    return {
        **{f"pck_{key}": metrics[key]["pck_box"]["0.1"] for key in SUBSETS},
        "oks": metrics["oks_mean"], "nme": all_points["nme_box_scale_matched"], "rmse_px": all_points["rmse_px"],
        **dict(zip(("p50_px", "p90_px", "p99_px"), quantiles, strict=True)),
        "out_of_box": metrics["outside_gt_box_labeled"],
        "confidence_auroc": metrics["confidence"]["auroc_correct_at_pck_box_0.1"],
        "coverage": all_points["coverage"],
    }


def seed_summary(a, b):
    def summary(value):
        return {"mean": float(np.mean(value)), "sd_between_seeds": float(np.std(value, ddof=1))}
    return {key: {"A": summary(a[key]), "B": summary(b[key]),
                  "B_minus_A": summary(np.subtract(b[key], a[key])),
                  "paired_differences": np.subtract(b[key], a[key]).tolist()} for key in a}


def encoded(rows):
    vis, dist, scale, _ = arrays(rows)
    confidence = np.asarray([row["joint_scores"] for row in rows])
    return (vis > 0, np.isfinite(dist), dist, scale, np.asarray([row["oks"] for row in rows]),
            np.asarray([row["outside_gt_box"] for row in rows]), confidence)


def selected_values(data, indices):
    known, covered, dist, scale, oks, outside, confidence = (v[indices] for v in data)
    hit = known & (dist <= .1 * scale)
    valid = known & covered
    errors = dist[valid]
    q = np.quantile(errors, (.5, .9, .99))
    correct, scores = hit[known], confidence[known]
    pos = correct.sum()
    neg = len(correct) - pos
    auc = (rankdata(scores)[correct].sum() - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else np.nan
    return np.array([*[hit[:, joints].sum() / known[:, joints].sum() for joints in SUBSETS.values()],
                     oks.mean(), (dist / scale)[valid].mean(), np.sqrt(np.square(errors).mean()), *q,
                     (outside & known).mean() * known.shape[1] * len(data[0]), auc, valid.sum() / known.sum()])


def group_bootstrap(pairs, names, replicates=4000):
    reference = [(p["id"], p["group"]) for p in pairs[0][0]]
    grouped = defaultdict(list)
    for idx, (_, group) in enumerate(reference):
        grouped[group].append(idx)
    for pair in pairs:
        for rows in pair:
            if [(row["id"], row["group"]) for row in rows] != reference:
                raise ValueError("Replication group or image order changed")
    groups = list(grouped.values())
    rng = np.random.default_rng(2026)
    cached = [(encoded(a), encoded(b)) for a, b in pairs]
    draws = []
    for _ in range(replicates):
        selection = [i for g in rng.integers(0, len(groups), len(groups)) for i in groups[g]]
        # Reuse the same resampled images for every seed and both arms.
        draws.append(np.mean([selected_values(b, selection) - selected_values(a, selection)
                              for a, b in cached], axis=0))
    intervals = np.nanquantile(draws, (.025, .975), axis=0).T
    return {"groups": len(groups), "replicates": replicates, "fixed_seeds": list(SEEDS),
            "ci95_B_minus_A": {name: interval.tolist() for name, interval in zip(names, intervals, strict=True)}}


def error_tail(pairs):
    values = {}
    for side, arm in enumerate(("A", "B")):
        squared_inside = squared_outside = 0.
        for pair in pairs:
            known, covered, distance, _, _, outside, _ = encoded(pair[side])
            squared_inside += float(np.square(distance[known & covered & ~outside]).sum())
            squared_outside += float(np.square(distance[known & covered & outside]).sum())
        values[arm] = {"in_box_squared_error_px2": squared_inside, "outside_box_squared_error_px2": squared_outside,
                       "share_squared_error_outside_box": squared_outside / (squared_inside + squared_outside)}
    return values


def main():
    heads = {}
    joints = {name: {arm: defaultdict(list) for arm in ("A", "B")} for name in COCO17}
    pairs = []
    per_arm = {arm: defaultdict(list) for arm in ("A", "B")}
    for seed in SEEDS:
        directories = {arm: (ROOT / f"runs/finetuning/syrip-transfer-v1-{arm}" if seed == 2026 else run_path(seed, arm))
                       for arm in ("A", "B")}
        runs = {arm: read_json(path / "run.json") for arm, path in directories.items()}
        if any(len(record["history"]) != 10 or record["steps"] != 180 for record in runs.values()):
            raise ValueError("Replication did not reach the matched budget")
        if not all(a["batch_sha256"] == b["batch_sha256"]
                   for a, b in zip(runs["A"]["history"], runs["B"]["history"], strict=True)):
            raise ValueError("Batch identity failed")
        pairs.append(tuple(read_json(path / "predictions-10.json") for path in directories.values()))
        heads[seed] = {}
        for arm, record in runs.items():
            history = record["history"]
            final = history[-1]["metrics"]
            flat = scalars(final)
            for key, value in flat.items():
                per_arm[arm][key].append(value)
            for name in COCO17:
                joint = final["joint"][name]
                values = {"pck": joint["pck_box"]["0.1"], "mean_px": joint["mean_px"], "rmse_px": joint["rmse_px"],
                          **dict(zip(("p50_px", "p90_px", "p99_px"), joint["p50_p90_p99_px"], strict=True))}
                for key, value in values.items():
                    joints[name][arm][key].append(value)
            heads[seed][arm] = {"initial": scalars(record["initial"]), "final": flat,
                                "epochs": [{"epoch": h["epoch"], "train_loss": h["train_loss"],
                                            "validation_loss": h["metrics"]["loss"], "grad_preclip_q50_q95_max": h["grad_q50_q95_max"],
                                            **scalars(h["metrics"])} for h in history],
                                "best_epoch": record["best_epoch"], "best": str((directories[arm] / "best.pt").relative_to(ROOT)),
                                "seconds": record["seconds"], "peak_rss_mib": record["peak_rss_mib"],
                                "min_free_bytes": record["min_free_bytes"]}
            print("Graine", seed, arm, json.dumps(flat), "pic RAM Mio", record["peak_rss_mib"], flush=True)
    aggregate = seed_summary(per_arm["A"], per_arm["B"])
    jointwise = {name: seed_summary(results["A"], results["B"]) for name, results in joints.items()}
    interval = group_bootstrap(pairs, list(aggregate))
    convergence = {}
    for epoch in range(11):
        convergence[epoch] = {}
        for arm in ("A", "B"):
            entries = [runs[arm]["epochs"][epoch-1] if epoch else runs[arm]["initial"] for runs in heads.values()]
            fields = ("oks", "pck_all_17", "pck_body_12", "rmse_px", "p99_px")
            if epoch:
                fields += ("train_loss", "validation_loss")
            convergence[epoch][arm] = {field: float(np.mean([item[field] for item in entries])) for field in fields}
            if epoch:
                convergence[epoch][arm]["preclip_norm_median_across_seed_medians"] = float(np.median(
                    [item["grad_preclip_q50_q95_max"][0] for item in entries]))
        for field in ("oks", "pck_all_17", "pck_body_12"):
            convergence[epoch][f"delta_{field}"] = convergence[epoch]["B"][field] - convergence[epoch]["A"][field]
    result = {"per_seed": heads, "between_seed": aggregate, "by_joint": jointwise, "group_bootstrap": interval,
              "convergence": convergence, "outside_box_error_decomposition": error_tail(pairs), "validation_frames": 40}
    save_json(ARTIFACTS / "aggregate.json", result)
    print("Moyennes, écarts-types entre graines et IC par groupes", json.dumps({k: {**v, "ci": interval["ci95_B_minus_A"][k]}
                                                                              for k, v in aggregate.items()}))
    for name, info in jointwise.items():
        print(name, "PCK B-A", info["pck"]["B_minus_A"], "erreur moyenne B-A", info["mean_px"]["B_minus_A"])
    for epoch, info in convergence.items():
        print("Trajectoire", epoch, info)
    print("Décomposition des erreurs quadratiques", result["outside_box_error_decomposition"])


if __name__ == "__main__":
    main()
