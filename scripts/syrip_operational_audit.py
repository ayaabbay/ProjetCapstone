"""Audit the pinned pose model and prototype on qualified development inputs."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts.mini_pose_prepare_transfer import SYRIP_AUDIT
from scripts.mini_pose_train import read_json, rss_mib, save_json
from scripts.syrip_e2_evaluate import confidence_packet, report
from scripts.syrip_next_train import sealed_inputs
from src.data.common import check_disk_space
from src.data.syrip_finetuning import predict
from src.data.syrip_pose_metrics import match_detections
from src.data.syrip_topdown import load_syrip, pick_detection
from src.models.operational_pose import CONFIG, OperationalPose, PointFilter

OUTPUT = ROOT/"runs/finetuning/syrip-operational-audit"


def compare_filters(policy):
    hz = 30
    rng = np.random.default_rng(2026)
    noise = rng.normal(0,3,(150,2))
    truth = np.zeros((150,2))
    truth[50:100,0] = 30
    truth[100:,0] = 6*np.sin(np.arange(50)*2*np.pi*2/hz)+30
    raw = truth+noise
    scores = {}
    for name in ("ema","one_euro"):
        cfg = {**policy["tracking"],"method":name}
        f = PointFilter(raw[0],0.)
        result = np.asarray([f.update(x,i/hz,240,cfg).copy() for i,x in enumerate(raw)])
        crossing = np.flatnonzero(result[50:100,0]>=27)
        scores[name] = {"static_rmse_px":float(np.sqrt(np.mean(result[10:45]**2))),
                        "step_time_to_90_ms":float(crossing[0]*1000/hz) if len(crossing) else None,
                        "moving_rmse_px":float(np.sqrt(np.mean((result[100:]-truth[100:])**2)))}
    return {"raw_static_rmse_px":float(np.sqrt(np.mean(noise[10:45]**2))),"simulated":scores}


def detection_controls(detector, infancy):
    package = Path(importlib.util.find_spec("ultralytics").origin).parent
    raw = cv2.imread(str(package/"assets/zidane.jpg"))
    street = cv2.imread(str(package/"assets/bus.jpg"))
    if raw is None or street is None:
        raise FileNotFoundError("The installed Ultralytics technical images are missing")
    h,w = raw.shape[:2]
    controls = {"empty_neutral":np.full((480,640,3),128,np.uint8),
                "empty_dark":np.zeros((480,640,3),np.uint8),
                "adult_crop_zidane":raw[:,int(.57*w):],
                "adult_group_zidane":raw,
                "multiple_street_people":street,
                "two_person_composite":np.hstack([infancy,infancy])}
    observed = {}
    for name, frame in controls.items():
        detector.tracker.clear()
        pose = detector.process_bgr(frame,0)
        observed[name] = {key:pose[key] for key in ("detection","person_detections","tracking","subject_age","usable_joints","posture")}
    return observed


def benchmark_video(frames):
    with tempfile.TemporaryDirectory(prefix="nannycare-video-",dir=OUTPUT) as temp:
        path = Path(temp)/"development.mp4"
        writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),30,(640,480))
        try:
            if not writer.isOpened():
                raise OSError("Could not encode the temporary development clip")
            for frame in frames:
                preview = cv2.resize(frame,(640,480),interpolation=cv2.INTER_AREA)
                for _ in range(4):
                    writer.write(preview)
        finally:
            writer.release()
        proc = subprocess.run([sys.executable,"-B",str(ROOT/"scripts/syrip_infer.py"),"--video",str(path),
                               "--frames",str(len(frames)*4),"--render"],check=True,capture_output=True,text=True,timeout=120)
        records = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
        assert len(records)==len(frames)*4
        assert all(records[i]["timestamp_s"]>records[i-1]["timestamp_s"] for i in range(1,len(records)))
        return {**json.loads(proc.stderr.splitlines()[-1]),"timestamp_verified":True,
                "scope":"OpenCV video decoding, pose, tracking, features, overlay and JSON loop; no GUI"}


def audit():
    check_disk_space(ROOT,3*2**30)
    OUTPUT.mkdir(exist_ok=True)
    policy = read_json(CONFIG)
    _,_,cohort = sealed_inputs()
    val = [r for r in cohort if r["corrected_role"]=="validation"]
    train = [r for r in cohort if r["corrected_role"]=="train"]
    detector = OperationalPose(policy,runtime_dir=OUTPUT/".runtime")
    packets = []
    operational = []
    ambiguities = 0
    for row in val:
        rgb,gt,points,vis = load_syrip(row,SYRIP_AUDIT)
        frame = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        _,detections = predict(detector.model,frame,detector.cfg,confidence=policy["person_score"])
        h,w = frame.shape[:2]
        detector.tracker.clear()
        output = detector.tracker.update(detections,0.,w,h)
        top = pick_detection(detections,w,h,policy["person_score"])
        ambiguities += int(sum(d["score"]>=policy["person_score"] for d in detections)>1)
        annotation_box = np.r_[gt[:2],gt[2:]-gt[:2]]
        pick = match_detections(annotation_box,[top],detector.cfg["evaluation"])[1] if top else None
        keypoints = np.asarray(pick["points"]) if pick is not None else None
        packets.append(confidence_packet((row,gt,points,vis),frame,keypoints[:,:2] if pick else None,
                                         keypoints[:,2] if pick else None))
        valid_prediction = (pick is not None and output["box_xyxy"] is not None
                            and np.allclose(output["box_xyxy"],pick["xyxy"]))
        accepted_points = [p["xy"] if p["xy"] is not None else [np.nan,np.nan] for p in output["joints"]]
        prediction = np.asarray(accepted_points) if valid_prediction else None
        # The metric transport treats coordinates outside the raster as uncovered.
        if prediction is not None:
            prediction = np.where(np.isfinite(prediction),prediction,-1.)
        operational.append(confidence_packet((row,gt,points,vis),frame,prediction,None))
    metrics = report(packets,False)
    scored = sorted([(float(s),d<=.1*p["scale"]) for p in packets if p["joint_scores"] is not None
                     for s,d,v in zip(p["joint_scores"],p["distance_px"],p["visibility"],strict=True)
                     if v and d is not None],reverse=True)
    risk = {}
    for threshold in (0.,.25,.5,.75):
        chosen = [hit for s,hit in scored if s>=threshold]
        risk[str(threshold)] = {"selected":len(chosen),"pck_selected":sum(chosen)/len(chosen) if chosen else None}
    frames = [cv2.cvtColor(load_syrip(row,SYRIP_AUDIT)[0],cv2.COLOR_RGB2BGR) for row in train[::9]]
    head = detector.model.model.model[-1]
    output = {"checkpoint":policy["checkpoint"],"sha256":detector.digest,"input":policy["resolution"],
              "model":type(head).__name__,"kpt_shape":list(head.kpt_shape),
              "validation_images":len(val),"raw_top_detection_metrics":metrics,
              "prototype_single_person_metrics":report(operational,False),
              "raw_multiple_detection_images":ambiguities,"confidence_thresholds":risk,
              "controls":detection_controls(detector,frames[0]),"temporal_filters":compare_filters(policy),
              "video":benchmark_video(frames),"audit_peak_rss_mib":rss_mib(),
              "independent_validation":policy["validation"]}
    save_json(OUTPUT/"audit.json",output)
    for name in ("checkpoint","sha256","input","model","kpt_shape","controls","temporal_filters","video","confidence_thresholds"):
        print(name,output[name],flush=True)
    print("Pose",metrics["oks_mean"],metrics["all_17"],metrics["visibility"],metrics["confidence_covered"],flush=True)
    print("Politique prototype sur images fixes", output["prototype_single_person_metrics"]["all_17"],
          "poses",output["prototype_single_person_metrics"]["pose_coverage"],flush=True)
    for name, data in metrics["joint"].items():
        print(name,data["pck_box"]["0.1"],data["mean_px"],flush=True)


if __name__=="__main__":
    audit()
