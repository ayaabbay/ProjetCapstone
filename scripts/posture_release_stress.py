"""Evaluate the frozen checkpoint on controlled perturbations of synthetic test renders."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts.posture_model_comparison import metrics
from src.models.operational_pose import CONFIG
from src.models.posture_runtime import ExperimentalPosture

OUT=ROOT/"reports/aya_final"


def main():
    classifier=ExperimentalPosture(json.loads(CONFIG.read_text())["sha256"])
    rows=[r for r in json.loads((OUT/"posture_dataset_v1.json").read_text()) if r["role"]=="internal_test"]
    results={}
    for condition in ("normal","distal_missing","anchor_missing","inverted_flagged"):
        pred=[]
        for r in rows:
            joints=[{"state":"observed" if bit else "missing","raw_xy":xy,"flag":None}
                    for bit,xy in zip(r["visibility"],r["keypoints"],strict=True)]
            if condition=="distal_missing":
                for i in (9,16):
                    joints[i]["state"]="missing"
            if condition=="anchor_missing":
                joints[5]["state"]="missing"
            if condition=="inverted_flagged":
                joints[5]["raw_xy"],joints[6]["raw_xy"]=joints[6]["raw_xy"],joints[5]["raw_xy"]
                joints[5]["flag"]="possible_side_swap"
            result=classifier({"joints":joints,"detection":"single_person_age_unknown"})
            labels=("supine","prone","lateral","unknown")
            pred.append(labels.index(result[0]) if result else 3)
        results[condition]=metrics([r["target"] for r in rows],pred,[])
    (OUT/"posture_robustness.json").write_text(json.dumps(results,indent=2)+"\n")
    print({c:(round(v["macro_f1_targets"],4),v["coverage"]) for c,v in results.items()})


if __name__=="__main__":
    main()
