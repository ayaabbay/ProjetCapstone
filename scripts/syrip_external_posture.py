"""Evaluate the untouched four-class MLP on signed SyRIP development rows."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.syrip_finetuning import predict
from src.data.syrip_pose_metrics import ground_truth, match_detections
from src.data.syrip_release import read_rgb, released_rows, verified_bytes
from src.models.external_posture import ExternalProbe, ORIGINAL_CLASSES, encode
from src.models.operational_pose import CONFIG, OperationalPose
from src.models.pose_stream import measured


def archived_poses(samples, policy):
    root = ROOT/"runs/finetuning/syrip-aya-phase1-fit"
    checkpoint = verified_bytes(root,"best.pt",policy["sha256"])
    record = json.loads(verified_bytes(root,"validation_140.json",
                                       "09f810b230ccdec376afe5db0b9dfb71bf0d62a1f10dc3c41435f709841820c8"))
    poses = record["poses"]
    if len(checkpoint)==0 or set(poses)!={row["sample_id"] for row in samples}:
        raise ValueError("Archived detections must match the signed development cohort")
    return poses


def mini_examples():
    from scripts.mini_posture_geometry import rows
    from src.data.mini_pose import SOURCE
    from src.data.mini_rgbd_loader import COCO_BODY_MAPPING

    for root, row, _ in rows():
        if row["frame_id"] not in {"00250","00750"}:
            continue
        expected = f"{row['sequence']}/joints_2Ddep/syn_joints_2Ddep_{row['frame_id']}.txt"
        if root!=SOURCE:
            expected = "MINI-RGBD_web/"+expected
        if row["joints_2Ddep"]!=expected:
            raise ValueError("Unexpected 2D geometry path")
        native = np.loadtxt(verified_bytes(root,expected,row["joints_2Ddep_sha256"]).decode().splitlines())
        if native.shape[0]!=25 or not np.isfinite(native).all():
            raise ValueError("Invalid MINI-RGBD joints")
        xy, known = np.zeros((17,2)), np.zeros(17,dtype=bool)
        for coco, mini in COCO_BODY_MAPPING.items():
            xy[coco] = native[mini,:2]
            known[coco] = ((xy[coco]>=0)&(xy[coco]<[640,480])).all()
        yield row["sample_id"], xy, known


def run(*, replay=False):
    external = ExternalProbe()
    policy = json.loads(CONFIG.read_text())
    model = None if replay else OperationalPose(policy)
    samples = released_rows("validation")
    cached = archived_poses(samples,policy) if replay else None
    distributions = defaultdict(Counter)
    signatures = {}
    latency = []
    pair = {mode: np.zeros((4,4), dtype=int) for mode in ("original", "centered")}
    output_scores = {"original": [], "centered": []}
    changes = Counter()

    def label(points, visible, mode, kind, sample, *, guard=False):
        vector = encode(points, visible, mode=mode, guard=guard)
        if vector is None:
            distributions[f"{kind}:{mode}"]["unavailable"] += 1
            return None
        start = perf_counter()
        scores = external.probabilities(vector)[0]
        latency.append(1000*(perf_counter()-start))
        selected = int(scores.argmax())
        distributions[f"{kind}:{mode}"][ORIGINAL_CLASSES[selected]] += 1
        signatures[sample,kind,mode] = selected
        return selected, scores

    for row in samples:
        sample = row["sample_id"]
        box, triplets = ground_truth(row)
        points, visibility = triplets[:,:2], triplets[:,2]
        dims = np.array([int(row["width"]),int(row["height"])])
        views = {}
        if cached is not None:
            entry = cached[sample]
            if not np.allclose(entry["truth"],triplets,rtol=0,atol=1e-5):
                raise ValueError("Signed keypoints differ from recorded evaluation")
            matches = [("yolo",entry["candidate"] if entry["matched"] else None)]
        else:
            bgr = read_rgb(row)[..., ::-1].copy()
            occ = bgr.copy()
            xyxy = np.r_[box[:2], np.asarray(box[:2])+box[2:]]
            (x1,y1),(x2,y2) = np.clip(xyxy.reshape(2,2), 0, dims).astype(int)
            center = (x1+x2)//2
            half = max(1, (x2-x1)//8)
            occ[y1:y2, center-half:center+half] = 25
            dark = (bgr.astype(np.float32)*.25).astype(np.uint8)
            matches = []
            for kind, image in (("yolo",bgr), ("dark",dark),("occluded",occ)):
                _, detections = predict(model.model,image,model.cfg,confidence=policy["person_score"])
                _, match = match_detections(box,detections,model.cfg["evaluation"])
                matches.append((kind,match))
        for kind, match in matches:
            if match is None:
                for mode in pair:
                    distributions[f"{kind}:{mode}"]["no_matched_box"] += 1
                continue
            decoded = np.asarray(match["points"])
            seen = ((decoded[:,2] >= policy["joint_score"]) &
                    ((decoded[:,:2]>=0)&(decoded[:,:2]<dims)).all(axis=1))
            views[kind] = (decoded[:,:2],seen)
        for mode, counts in pair.items():
            reference = label(points, visibility>0, mode, "ground_truth_keypoints", sample)
            if reference is not None:
                shifted = label(points+[31.,24.], visibility>0, mode, "translated_ground_truth", sample)
                changes[mode] += int(shifted[0]!=reference[0])
            for kind, (xy, visible) in views.items():
                output = label(xy, visible, mode, kind, sample, guard=True)
                if kind=="yolo" and output is not None and reference is not None:
                    counts[reference[0],output[0]] += 1
                    output_scores[mode].append(float(np.abs(reference[1]-output[1]).mean()))
                if kind=="yolo":
                    erased = visible.copy()
                    erased[[5,7,9]] = False
                    label(xy, erased, mode, "essential_points_removed", sample, guard=True)
                    optional = visible.copy()
                    optional[[7,9,15,16]] = False
                    label(xy, optional, mode, "non_torso_points_removed", sample, guard=True)
    synthetic_count = 0
    for sample, xy, known in mini_examples():
        synthetic_count += 1
        for mode in pair:
            label(xy,known,mode,"mini_rgbd_2d",sample,guard=True)
    print(json.dumps({
        "model": external.provenance, "scope": "40 signed real SyRIP development rows, posture labels unavailable",
        "classes": ORIGINAL_CLASSES, "frames": len(samples), "mini_rgbd_frames": synthetic_count,
        "label_source": "none; matrices compare predictions", "yolo_input": "verified archived best-step predictions" if replay else "new CPU inference",
        "distributions": dict(distributions), "gt_keypoint_vs_yolo_prediction_matrix": {k:v.tolist() for k,v in pair.items()},
        "mean_abs_score_delta_on_pairs": {k: float(np.mean(values)) if values else None for k,values in output_scores.items()},
        "label_changes_after_xy_translation": changes, "mlp_forward_softmax_p50_p95_ms": measured(latency),
        "paired_stress_agreement": {
            f"{kind}:{mode}": {"shared": len(shared), "same": sum(signatures[s,"yolo",mode]==signatures[s,kind,mode] for s in shared)}
            for kind in ("dark","occluded") for mode in pair
            if (shared := [r["sample_id"] for r in samples if (r["sample_id"],"yolo",mode) in signatures and
                           (r["sample_id"],kind,mode) in signatures])
        },
    }, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Run the MLP on the pinned YOLO best-step output")
    run(replay=parser.parse_args().replay)
