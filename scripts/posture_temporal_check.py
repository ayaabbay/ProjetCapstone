"""Reproducible simulation of state delays and brief misclassifications."""

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.models.posture import PostureStabilizer


def run(persistence):
    stable=PostureStabilizer(persistence=persistence)
    first={}
    flicker=0
    for i in range(100):
        t=i/20
        label="supine" if t<2 else "prone" if t<3.5 else "lateral"
        error=1.1<=t<1.3
        lost=3<=t<3.4
        output=stable.update(t,None if lost else "A",("lateral" if error else label,.94),
                             observed_fraction=0. if lost else .9,adequate=not lost)
        current=output["posture"]
        if t>=2 and current=="prone":
            first.setdefault("prone",round(t-2,3))
        if t>=3.5 and current=="lateral":
            first.setdefault("lateral",round(t-3.5,3))
        flicker+=int(error and current=="lateral")
        if lost:
            assert current=="unknown"
    return {"persistence_seconds":persistence,"transition_delay_seconds":first,"false_lateral_frames":flicker}


if __name__=="__main__":
    result={"scope":"simulated input scores at 20 Hz", "variants":[run(v) for v in (.0,.25,.55)]}
    (ROOT/"reports/aya_final/posture_temporal.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
