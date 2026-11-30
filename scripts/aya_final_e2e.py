"""Smoke-test the real local inference stack and the synthetic renderer interface."""

from collections import Counter
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts.nannycare_webcam import ExperimentalMini
from scripts.syrip_infer import read_image
from src.models.external_posture import ExternalProbe
from src.models.operational_pose import CONFIG, OperationalPose
from src.models.webcam_contract import FrameClock
from src.models.webcam_observations import BodyAdapter, WebcamObservations

OUT = ROOT/"reports/aya_final"
SYNTH = ROOT/"runs/finetuning/syrip-posture/smil-support-v2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT/"e2e.json")
    output = parser.parse_args().output.resolve()
    if output.parent!=OUT or output.suffix!=".json":
        raise ValueError("Write a separate JSON file under reports/aya_final")
    model = OperationalPose(json.loads(CONFIG.read_text()))
    probe,aux = ExternalProbe(),ExperimentalMini()
    image = read_image(ROOT/"Data/syrip/images/train_infant/train00101.jpg")
    image = cv2.resize(image,(768,576))
    dark = (image.astype(np.float32)*.32).astype(np.uint8)
    blank = np.zeros_like(image)
    clock = FrameClock()
    effects = Counter()
    with WebcamObservations(BodyAdapter(model,posture_probe=probe),auxiliary=aux) as pipe:
        for index,frame in enumerate([image]*12+[dark]*4+[blank]*10+[image]*8):
            packet = pipe(clock.from_bgr(frame,clock.origin+index*.10))
            json.dumps(packet,allow_nan=False)
            assert packet["schema"]=="nannycare.observations.v1"
            assert packet["legacy_pose"]["schema"]=="nannycare.pose.v1"
            body = packet["body"]
            assert len(body["body_keypoints"])==17 and body["posture"]=="unknown"
            assert packet["face"] is None and packet["extensions"]["samia"]["psg"]["status"]=="unavailable"
            effects["body_detections"] += body["body_detected"]
            effects["movement_available"] += body["movement_score"] is not None
            effects["face_hints_available"] += body["face_candidate"] is not None
            effects["mlp_eligible"] += body["posture_probe"]["label"] is not None
            for event in body["events"]:
                effects[event["type"]] += 1
            if packet["body_auxiliary"] is not None:
                assert len(packet["body_auxiliary"]["keypoints"])==25
                effects["mini_inference"] += 1

    geometry = json.loads((SYNTH/"geometry.json").read_text())
    domain = {}
    for row in geometry["examples"]:
        item = domain.setdefault(row["posture"],{"renders":0,"body_detected":0,"mlp_eligible":0})
        for view in row["views"]:
            name = view["rgb"]
            if Path(name).name!=name:
                raise ValueError("Unapproved rendering path")
            canvas = cv2.imread(str(SYNTH/name))
            if canvas is None:
                raise ValueError("Missing local rendering")
            model.interrupt()
            p = model.process_bgr(canvas,0.)
            q = probe(p)
            item["renders"] += 1
            item["body_detected"] += p["box_xyxy"] is not None
            item["mlp_eligible"] += q["label"] is not None
    evidence = {"sequence_scope":"34 frames from one authorized development still, simulated dimming and blank interval",
                "pipeline_checks":dict(effects),"synthetic_rgb_smoke":domain,
                "classification_qualification":"none; detector availability on experimental renders only"}
    with output.open("x") as file:
        json.dump(evidence,file,indent=2,allow_nan=False)
    print(json.dumps(evidence,allow_nan=False))


if __name__=="__main__":
    main()
