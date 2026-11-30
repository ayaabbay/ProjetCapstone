"""Manual posture annotation protocol for the 179 admitted real SyRIP images (no labels are created here).

Commands
  template  write an empty two-reading CSV (train/validation roles and provenance groups preserved)
  check     validate a filled CSV, report agreement (Cohen's kappa) and derive consensus labels

Protocol (see reports/aya_final/POSTURE_RGB_CLASSIFICATION.md):
- Labels: supine, prone, lateral, uncertain, not_lying (sitting, standing, crawling, held, ...).
- Reading 1 and reading 2 are done on different days, in a shuffled order, without seeing reading 1
  or any model output. With a single annotator, reading 2 is a test–retest, NOT an independent
  second reader: it must be declared as such.
- Consensus = identical label in both readings; otherwise ``uncertain``. Only consensus supine/prone/
  lateral rows may be used for evaluation. Annotations are non-clinical and not qualified ground truth.
"""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("supine", "prone", "lateral", "uncertain", "not_lying")
COLUMNS = ("sample_id", "role", "provenance_id", "scene_group", "image", "sha256",
           "reading1_label", "reading1_date", "reading2_label", "reading2_date", "notes")
DEFAULT = ROOT / "runs/finetuning/syrip-posture/posture-rgb-annotation-v1.csv"


def template(path):
    if path.exists():
        raise ValueError(f"{path} exists; refusing to overwrite annotations")
    m = pd.read_csv(ROOT / "reports/syrip_annotation_repair/dataset_manifest_corrected.csv")
    admitted = m[m.split_action == "admis"].sort_values("sample_id")
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for _, r in admitted.iterrows():
            w.writerow({"sample_id": r.sample_id, "role": r.corrected_role, "provenance_id": r.provenance_id,
                        "scene_group": r.scene_group, "image": f"Data/syrip/{r.image}", "sha256": r.sha256})
    order = admitted.sample_id.to_numpy().copy()
    np.random.default_rng(20261129).shuffle(order)
    (path.with_suffix(".reading2_order.txt")).write_text("\n".join(order) + "\n")
    return len(admitted)


def kappa(a, b):
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.


def check(path):
    rows = list(csv.DictReader(path.open()))
    problems = [r["sample_id"] for r in rows if r["reading1_label"] and r["reading1_label"] not in LABELS
                or r["reading2_label"] and r["reading2_label"] not in LABELS]
    if problems:
        raise ValueError(f"Unknown labels for {problems[:5]}")
    done = [r for r in rows if r["reading1_label"] and r["reading2_label"]]
    a, b = [r["reading1_label"] for r in done], [r["reading2_label"] for r in done]
    consensus = {r["sample_id"]: (r["reading1_label"] if r["reading1_label"] == r["reading2_label"] else "uncertain")
                 for r in done}
    usable = {k: v for k, v in consensus.items() if v in ("supine", "prone", "lateral")}
    by_role = {}
    for r in done:
        if r["sample_id"] in usable:
            key = (r["role"], usable[r["sample_id"]])
            by_role[key] = by_role.get(key, 0) + 1
    return {"rows": len(rows), "both_readings": len(done), "test_retest_kappa": kappa(a, b) if done else None,
            "usable_consensus": len(usable), "by_role_label": {f"{k[0]}:{k[1]}": v for k, v in sorted(by_role.items())},
            "groups_with_usable": len({r["provenance_id"] for r in done if r["sample_id"] in usable}),
            "reminder": "single-annotator test–retest; non-clinical labels"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("template", "check"))
    parser.add_argument("--csv", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.command == "template":
        print(f"{template(args.csv)} rows written to {args.csv}")
    else:
        import json
        print(json.dumps(check(args.csv), indent=1))


if __name__ == "__main__":
    sys.exit(main())
