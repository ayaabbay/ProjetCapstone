"""Prioritize diverse signed SyRIP examples for blind posture review."""

from collections import defaultdict, deque
import csv
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data.syrip_release import read_label,released_rows

OUT=ROOT/"reports/aya_final"


def main():
    hints_path=ROOT/"runs/finetuning/syrip-posture/syrip-posture-proposals-v1.csv"
    with hints_path.open() as stream:
        hints={r["sample_id"]:r for r in csv.DictReader(stream)}
    selected=[]
    used=set()
    for role in ("validation","train"):
        buckets=defaultdict(list)
        for row in released_rows(role):
            hint=hints[row["sample_id"]]
            pts=read_label(row)[5:].reshape(17,3)
            if min(pts[[5,6,11,12],2])==0:
                continue
            a,b,c,d=pts[[5,6,11,12],:2]*[int(row["width"]),int(row["height"])]
            torso=np.linalg.norm((a+b-c-d)/2)
            ratio=min(np.linalg.norm(a-b),np.linalg.norm(c-d))/max(1.,torso)
            # A narrow projected torso can also be foreshortening; it is a review cue only.
            bucket=hint["proposal"] or "lateral_review"
            rank=ratio if bucket=="lateral_review" else -float(hint["model_score"])
            buckets[bucket].append((rank,row))
        queues={k:deque(sorted(v,key=lambda x:x[0])) for k,v in buckets.items()}
        for _ in range(6):
            for category, items in sorted(queues.items()):
                while items:
                    _,row=items.popleft()
                    group=row["provenance_id"]
                    if group not in used:
                        used.add(group)
                        selected.append({"sample_id":row["sample_id"],"role":role,
                                         "provenance_group":group,"priority_bucket":category,
                                         "label_kind":"review_priority_only","posture":""})
                        break
    with (OUT/"syrip_posture_shortlist.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(selected[0]));writer.writeheader();writer.writerows(selected)
    print("Shortlist",len(selected),"images et groupes distincts; aucun label réel.")
if __name__=="__main__":
    main()
