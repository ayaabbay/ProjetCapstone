"""Evaluate development robustness, classify misses, and test transient tracking."""

from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np

from scripts.syrip_deep_evaluate import localization, draw_panel
from scripts.syrip_occlusion_trial import INITIAL
from scripts.syrip_professional import COCO, primary, read_json
from scripts.syrip_train import save_record
from src.data.common import sha256
from src.data.syrip_release import ReleasedPoseView
from src.data.syrip_occlusion import StressView, stress
from src.data.syrip_comparison import measured_evaluation, paired_bootstrap
from src.data.syrip_finetuning import RUNS, load_model, raw_bgr, settings
from src.data.syrip_pose_metrics import match_detections
from src.models.operational_pose import CONFIG, OperationalPose

from scripts.syrip_deep_fit import HISTORICAL, disk_guard

OUTPUT = RUNS/"syrip-security-v2"
MODES = ("clean","stripes","ellipse_mild","ellipse_severe")


def errors(packets, view, cfg, mode):
    result, joints = Counter(), {"hidden":Counter(), "outside_mask":Counter()}
    ev = cfg["evaluation"]
    for pair, row in zip(packets,view.rows,strict=True):
        _, match = match_detections(pair["box"],pair["detections"],ev)
        high = [d for d in pair["detections"] if d["score"] >= ev["diagnostic_confidence"]]
        result["matched" if match else "confident_box_without_match" if high else "no_confident_box"] += 1
        if not high and pair["detections"]:
            result["below_configured_confidence"] += 1
        truth = np.asarray(pair["points"])
        image = raw_bgr(row)
        mask = np.zeros(image.shape[:2],bool) if mode=="clean" else stress(image,mode)[1]
        x,y = np.floor(truth[:,:2]).astype(int).T
        hidden = mask[y.clip(0,len(mask)-1),x.clip(0,mask.shape[1]-1)]
        valid = truth[:,2]>0
        success = np.zeros(17,bool)
        if match:
            distance = np.linalg.norm(np.asarray(match["points"])[:,:2]-truth[:,:2],axis=1)
            success = distance<=ev["pck_threshold"]*np.sqrt(pair["box"][2]*pair["box"][3])
        for label, where in (("hidden",hidden),("outside_mask",~hidden)):
            use = valid & where
            joints[label]["labeled"] += int(use.sum())
            joints[label]["matched"] += int(use.sum()) if match else 0
            joints[label]["correct"] += int((success & use).sum())
    return {"detection":dict(result),"joint_groups":{
        label:{**stat,"pck_end_to_end":stat["correct"]/stat["labeled"] if stat["labeled"] else None,
               "pck_when_box_matched":stat["correct"]/stat["matched"] if stat["matched"] else None}
        for label,stat in joints.items()}}


def temporal(path, rows, output):
    policy = read_json(CONFIG)
    policy.update(checkpoint=str(path.relative_to(ROOT)),sha256=sha256(path),resolution=480,baseline=False)
    totals, trace = {}, []
    for index, row in enumerate(rows):
        pipe = OperationalPose(policy,runtime_dir=output/".runtime")
        frame = raw_bgr(row)
        hidden,_ = stress(frame,"stripes")
        for label, n, image in (("before",6,frame),("occluded",16,hidden),("recovery",6,frame)):
            for i in range(n):
                pose = pipe.process_bgr(image,(len(trace)%28)*.04)
                states = dict(Counter(p["state"] for p in pose["joints"]))
                if pose["schema"] != "nannycare.pose.v1" or pose["usable_joints"] != states.get("observed",0):
                    raise ValueError("Held joints crossed the observed-only contract")
                totals.setdefault(label,Counter()).update(states)
                trace.append({"case":index,"phase":label,"frame":i,"tracking":pose["tracking"],"states":states,
                             "movement_joints":pose.get("movement_joints"),"events":pose.get("events")})
    return {"status":"synthetic sequence, repeated development frames","joint_state_totals":totals,"trace":trace}


def compare():
    cfg = {**settings(),"image_size":480}
    paths = {
        "coco_480":(COCO,480), "historical_320":(HISTORICAL,320),"historical_480":(HISTORICAL,480),
        "deep_2026":(RUNS/"syrip-deep-v1-historical-eligible/best.pt",480),"deep_2027":(INITIAL,480),
        "deep_coco":(RUNS/"syrip-deep-v1-coco/best.pt",480),
        **{arm:(RUNS/f"syrip-occlusion-v1-{arm}/best.pt",480) for arm in ("control","masked")}
    }
    report, samples = {}, {}
    for name,(path,size) in paths.items():
        config = {**cfg,"image_size":size}
        val = ReleasedPoseView("validation",size)
        model,_ = load_model(path,config,baseline=path==COCO,runtime_dir=OUTPUT/".runtime")
        report[name], samples[name] = {}, {}
        for mode in MODES:
            runner = model if mode=="clean" else StressView(model,mode)
            scores,packets = measured_evaluation(runner,val,config,disk_guard)
            samples[name][mode] = packets
            report[name][mode] = {"primary":primary(scores),"coco_ap":scores["coco_ap"],
                                 "latency_ms":scores["latency_ms"],"localization":localization(packets,config),
                                 **errors(packets,val,config,mode)}
        print(name,{mode:metrics["primary"] for mode,metrics in report[name].items()},flush=True)
    intervals = {mode:paired_bootstrap([(samples["masked"][mode],samples["control"][mode])],
                                      seed=91723,replicates=2000,guard=disk_guard) for mode in MODES}
    save_record(OUTPUT/"occlusion_comparison.json",{"reported":report,"masked_minus_control":intervals,
                                                     "training_seeds":1,"role":"development"})
    val = ReleasedPoseView("validation",480)
    rows = [val.rows[i] for i in (0,10,20,30)]
    save_record(OUTPUT/"occlusion_tracking.json",{key:temporal(paths[key][0],rows,OUTPUT)
                                                   for key in ("deep_2027","masked")})
    curves()


def curves():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, (loss,ap,robust) = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for arm in ("control","masked"):
        folder=RUNS/f"syrip-occlusion-v1-{arm}"
        hist=read_json(folder/"run.json")["history"]
        epochs=[r["epoch"] for r in hist]
        loss.plot(epochs,[r["validation_loss"] for r in hist],label=arm)
        ap.plot(epochs,[r["pose_ap"] for r in hist],label=arm)
        values=[read_json(folder/r["metrics"])["occlusion"] for r in hist]
        robust.plot(epochs,[float(np.mean([v["pose_ap"] for v in vals.values()])) for vals in values],label=arm)
    for axis, label in zip((loss,ap,robust),("Perte validation standard","AP OKS standard","AP OKS moyen avec ellipses"),strict=True):
        axis.set(xlabel="Époque",ylabel=label)
        axis.legend()
    fig.savefig(OUTPUT/"occlusion_curves.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    compare()
