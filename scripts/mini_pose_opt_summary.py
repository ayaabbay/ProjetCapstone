"""Summarize the completed continuation arms and generate their learning curves."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from scripts.mini_pose_train import read_json, save_json
from src.data.common import sha256


def curves(path, row):
    history = row["history"]
    epoch = [x["epoch"] for x in history]
    x = [0, *epoch]
    baseline = row["reference"]["all_25"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    axes[0].plot(epoch, [a["train_loss"] for a in history], "o-", label="Entraînement")
    axes[0].plot(x, [row["reference"]["loss"], *[a["metrics"]["loss"] for a in history]], "o-", label="Validation")
    axes[0].set(ylabel="Entropie croisée", xlabel="Époque supplémentaire", xticks=x)
    for threshold in ("10", "20", "40"):
        values = [baseline["pck_px"][threshold], *[a["metrics"]["all_25"]["pck_px"][threshold] for a in history]]
        axes[1].plot(x, [100 * y for y in values], "o-", label=f"PCK@{threshold} px")
    axes[1].set(ylabel="PCK (%)", xlabel="Époque supplémentaire", xticks=x)
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(path / "learning_curves.png", dpi=160)
    plt.close(fig)


def print_joint_comparison(reports):
    print("Points par articulation — erreur moyenne, P50/P90/P99 (px), PCK@10 (%)")
    print("Colonnes dans l’ordre", ", ".join(reports))
    first = next(iter(reports.values()))
    for name in first["joint"]:
        values = []
        for result in reports.values():
            joint = result["joint"][name]
            p50, p90, p99 = joint["error_px_p50_p90_p99"]
            values.append(f'{joint["mean_px"]:.1f}, {p50:.1f}/{p90:.1f}/{p99:.1f}, {100 * joint["pck_px"]["10"]:.1f}')
        print(f"{name:16} | " + " | ".join(values))


def main():
    root = ROOT / "runs/finetuning"
    analysis = root / "mini-opt-v1-analysis"
    history = root / "mini-fit-v1/best.pt"
    verified = read_json(analysis / "diagnostics.json")
    best = history
    best_score = verified["decoder"][verified["selected"]]["all_25"]["pck_px"]["10"]
    table = []
    joint_reports = {}
    for run in ("mini-opt-v1-control", "mini-opt-v1-background-photo"):
        path = root / run
        if not (path / "run.json").exists():
            continue
        row = read_json(path / "run.json")
        if row["status"] != "complete":
            raise ValueError(f"Incomplete run: {path}")
        curves(path, row)
        joint_reports.setdefault("historique", row["reference"])
        top = max(row["history"], key=lambda x: (x["metrics"]["all_25"]["pck_px"]["10"],
                                                -x["metrics"]["all_25"]["nme_diagonal"]))
        joint_reports[f'{run}, époque {top["epoch"]}'] = top["metrics"]
        for epoch in row["history"]:
            entry = {"run": run, "epoch": epoch["epoch"], "pck_px": epoch["metrics"]["all_25"]["pck_px"],
                     "pck_torso": epoch["metrics"]["all_25"]["pck_torso"],
                     "homologous_12_pck10": epoch["metrics"]["homologous_12"]["pck_px"]["10"],
                     "homologous_12": epoch["metrics"]["homologous_12"],
                     "train_loss": epoch["train_loss"], "val_loss": epoch["metrics"]["loss"],
                     "nme": epoch["metrics"]["all_25"]["nme_diagonal"], "rmse_px": epoch["metrics"]["all_25"]["rmse_px"],
                     "coverage": epoch["metrics"]["all_25"]["coverage"], "confidence": epoch["metrics"]["confidence"],
                     "selection": epoch["selection"], "rss_mib": epoch["rss_mib"], "inference": row.get("inference")}
            table.append(entry)
            print(entry, flush=True)
            if (entry["selection"]["qualifies"] and row["best"] == epoch["epoch"]
                    and entry["pck_px"]["10"] > best_score):
                best, best_score = path / "best.pt", entry["pck_px"]["10"]
    chosen = {"checkpoint": str(best.relative_to(ROOT)), "sha256": sha256(best), "pck10": best_score,
              "decoder": verified["selected"], "runs": table, "scope": "MINI-RGBD synthetic sequence 01"}
    save_json(analysis / "selection.json", chosen)
    print_joint_comparison(joint_reports)
    print("Checkpoint retenu", chosen["checkpoint"], "PCK@10", best_score, flush=True)


if __name__ == "__main__":
    main()
