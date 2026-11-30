"""Replay signed SyRIP stills and existing SMIL validation projections without a camera."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.syrip_infer import draw
from scripts.syrip_posture import CONFIG as REVIEW_CONFIG, PRIVATE, validate_manifest
from src.data.common import sha256
from src.data.mini_rgbd_loader import COCO_BODY_MAPPING
from src.data.syrip_release import released_rows, read_rgb
from src.models.operational_pose import CONFIG, COCO17, EDGES, OperationalPose
from src.models.posture_runtime import ExperimentalPosture
from src.models.webcam_contract import FrameClock
from src.models.webcam_observations import BodyAdapter, WebcamObservations

SMIL = PRIVATE / "smil-posture-v3"
RECEIPT = ROOT / "reports/aya_final/posture_metrics.json"


def prediction(candidate):
    return candidate if candidate is not None else ("unknown", None)


def reference_joints(view):
    coords = np.asarray(view["projected_24_xy"], dtype=float)
    blocked = view["blocked_by_synthetic_panel"]
    if coords.shape != (24, 2) or not np.isfinite(coords).all() or len(blocked) != 24:
        raise ValueError("Invalid SMIL reference projections")
    joints = [{"raw_xy": None, "flag": None, "state": "missing"} for _ in COCO17]
    for coco, mini in COCO_BODY_MAPPING.items():
        if not blocked[mini]:
            joints[coco] = {"raw_xy": coords[mini].tolist(), "flag": None, "state": "observed"}
    return joints


def caption(canvas, lines):
    canvas = cv2.copyMakeBorder(canvas, 0, 24 * len(lines) + 8, 0, 0, cv2.BORDER_CONSTANT, value=(24,24,24))
    edge = canvas.shape[0] - 24 * len(lines) - 8
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (8,edge+20+i*24), cv2.FONT_HERSHEY_SIMPLEX, .47, (245,245,245), 1, cv2.LINE_AA)
    return canvas


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def smil_replay(classifier, output):
    group_roles = json.loads(RECEIPT.read_text())["partition_groups"]
    records, pictures = [], {}
    for item in json.loads((SMIL/"geometry.json").read_text())["examples"]:
        if group_roles.get(item["source_group"]) != "validation":
            continue
        reference = "lateral" if item["posture"].endswith("lateral") else item["posture"]
        for view in item["views"]:
            name = view["rgb"]
            if Path(name).name != name:
                raise ValueError("Unexpected SMIL render path")
            joints = reference_joints(view)
            source = {"detection": "single_person_age_unknown", "joints": joints}
            label, confidence = prediction(classifier(source))
            masked = [p.copy() for p in joints]
            masked[5] = {"raw_xy": None, "flag": None, "state": "missing"}
            missing_shoulder = prediction(classifier({**source, "joints": masked}))[0]
            assert missing_shoulder == "unknown", name
            panel = view["camera"]["occluder"]
            records.append({"image":name,"reference":reference,"reference_full":item["posture"],"panel":panel,
                            "yolo":"not_run","prediction":label,"confidence":confidence,
                            "left_shoulder_visible_in_baseline":joints[5]["state"]=="observed",
                            "prediction_without_left_shoulder":missing_shoulder})
            if panel or (reference in pictures and label != reference):
                continue
            if reference in pictures and pictures[reference][0] == reference:
                continue
            path = SMIL/name
            if path.resolve() != path:
                raise ValueError("Redirected SMIL render")
            image = cv2.imread(str(path))
            if image is None:
                raise OSError(path)
            def paint(points):
                canvas = image.copy()
                pixels = [tuple(int(round(v)) for v in p["raw_xy"]) if p["raw_xy"] else None for p in points]
                for a,b in EDGES:
                    if pixels[a] and pixels[b]:
                        cv2.line(canvas,pixels[a],pixels[b],(210,115,35),2,cv2.LINE_AA)
                for point in pixels:
                    if point:
                        cv2.circle(canvas,point,3,(20,100,225),-1,cv2.LINE_AA)
                return canvas
            normal = caption(paint(joints), ["SMIL - projected reference joints", f"Ref: {reference} | Pred: {label}"])
            hidden = caption(paint(masked), ["Left shoulder removed from MLP input", f"Ref: {reference} | Pred: {missing_shoulder}"])
            pictures[reference] = (label, cv2.hconcat([normal,hidden]))
    for label, (_, image) in pictures.items():
        save_image(output/f"SMIL_{label}.png",image)
    return records


def syrip_replay(pose, classifier, output):
    review = PRIVATE/"posture-labels-v1.json"
    references = {}
    if review.is_file():
        train, val, _ = validate_manifest(json.loads(review.read_text()),json.loads(REVIEW_CONFIG.read_text()))
        references = {Path(r["source"]):r["label"] for r in train+val if r["frame"] is None}
    records, selected = [], {}
    for role in ("validation","train"):
        for row in released_rows(role):
            bgr = cv2.cvtColor(read_rgb(row),cv2.COLOR_RGB2BGR)
            clock = FrameClock()
            raw = []
            def capture_prediction(legacy):
                raw.append(prediction(classifier(legacy)))
                return None if raw[-1][0] == "unknown" else raw[-1]
            adapter = BodyAdapter(pose,posture_classifier=capture_prediction)
            adapter.interrupt()
            with WebcamObservations(adapter) as pipe:
                packet = pipe(clock.from_bgr(bgr,clock.origin))
                if packet["body_status"] != "available":
                    raise ValueError(f"{row['sample_id']}: {packet['body_status']}")
                body = packet["body"]
                candidate, confidence = raw[-1] if raw else ("unknown",None)
                detect = packet["legacy_pose"]["detection"]
                status = {"single_person_age_unknown":"detected","no_person_detected":"no_detection"}.get(detect,"multiple")
                ref = references.get(ROOT/"Data/syrip"/row["image"])
                label = candidate if status=="detected" else status
                stable = None
                if label not in selected:
                    selected[label] = row["sample_id"]
                    for dt in (.2,.4,.6):
                        final = pipe(clock.from_bgr(bgr,clock.origin+dt))
                        if final["body"] is None:
                            raise ValueError(f"{row['sample_id']}: {final['body_status']}")
                    stable = final["body"]["posture"]
                    canvas = draw(bgr,packet["legacy_pose"],compact=True)
                    canvas = caption(canvas, [f"{Path(row['image']).name} | SyRIP development",
                                             f"Ref: {ref or 'unannotated'} | MLP: {candidate} | Frozen replay: {stable}"])
                    if ref is None:
                        canvas = caption(canvas, ["Unvalidated posture example"])
                    save_image(output/f"SyRIP_{label}.png",canvas)
                records.append({"image":Path(row["image"]).name,"role":role,"reference":ref,"yolo":status,
                                "yolo_people":packet["legacy_pose"]["person_detections"],
                                "observed_keypoints":sum(body["visibility_mask"]),"low_light":packet["frame_quality"]["low_light"],
                                "prediction":candidate,"confidence":confidence,"frozen_replay_0_6s":stable})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    base = ROOT/"reports/aya_final/qualitative_results"
    if output.parent != base:
        parser.error("Output must be a new directory under reports/aya_final/qualitative_results")
    output.mkdir()
    policy = json.loads(CONFIG.read_text())
    with redirect_stdout(sys.stderr):
        pose = OperationalPose(policy)
        classifier = ExperimentalPosture(pose.digest)
        syrip = syrip_replay(pose,classifier,output)
        smil = smil_replay(classifier,output)
    for name, records in (("syrip",syrip),("smil",smil)):
        with (output/f"{name}.csv").open("x",newline="",encoding="utf-8") as f:
            writer = csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    summary = {"yolo_sha256":pose.digest,"posture_sha256":sha256(ROOT/"reports/aya_final/checkpoints/posture_experimental_v1.pt"),
               "posture_min_score":classifier.threshold,"posture_min_margin":classifier.margin,
               "syrip_detection":dict(Counter(r["yolo"] for r in syrip)),
               "syrip_predictions_on_detected":dict(Counter(r["prediction"] for r in syrip if r["yolo"]=="detected")),
               "syrip_posture_references":sum(r["reference"] is not None for r in syrip),
               "syrip_examples":[r for r in syrip if r["frozen_replay_0_6s"] is not None],
               "smil_summary":{str(panel):dict(Counter(r["prediction"] for r in smil if r["panel"]==panel)) for panel in (False,True)},
               "smil_masked":dict(Counter(r["prediction_without_left_shoulder"] for r in smil))}
    (output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
