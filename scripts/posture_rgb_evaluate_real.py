"""Evaluate frozen posture checkpoints on REAL labelled images (no training, no threshold change).

Sources (opt-in):
  --labels CSV       labels from scripts/posture_rgb_annotation.py. Consensus requires two readings;
                     --single-reading uses reading 1 alone and marks the output accordingly.
  --test100          official SyRIP Test100 labels (no lateral). Sealed in this project: refuses to run
                     without --authorize-unsealing-test100.
Models: RGB (geometry, rgb, concat, fusion checkpoints), frozen v1 and the retained v2 ensemble.
Primary metric: native orientation (rotation 0). Image rotations 90/180/270 are a secondary robustness
check (the posture label does not change when the photo is rotated).
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.posture_rgb_crops import crops
from scripts.posture_rgb_experiments import DEVICE, MODELS, V2, V2_SHA, PostureRGB, decide, to_tensor
from scripts.posture_v2_experiments import Baseline, metrics
from scripts.posture_v2_extract import rotate
from src.data.common import sha256
from src.models.operational_pose import CONFIG, OperationalPose
from src.models.posture_v2 import Ensemble as GeometryEnsemble, TARGETS, encode, mirror_swap

OUT_PARENT = ROOT / "reports/aya_final/posture_rgb"
RGB_MODES = ("rgb", "fusion", "concat", "geometry")
ROTATIONS = (0, 90, 180, 270)


def observe(pose, image):
    pose.interrupt()
    result = pose.process_bgr(np.ascontiguousarray(image), 0.)
    if result["detection"] != "single_person_age_unknown":
        return None, result["detection"]
    j = result["joints"]
    xy = np.asarray([p["raw_xy"] or (0., 0.) for p in j], float)
    seen = np.asarray([p["state"] == "observed" for p in j], bool)
    scores = np.asarray([p["score"] or 0. for p in j], float)
    if encode(xy, seen, scores, kind="canonical_geometry") is None:
        return None, "insufficient_keypoints"
    made = crops(image, xy)
    if made is None:
        return None, "degenerate_torso"
    return (made, xy, seen, scores), "eligible"


@torch.inference_mode()
def predict_rgb(mode, samples):
    record = torch.load(MODELS / f"{mode}.pt", map_location="cpu", weights_only=True)
    mean, std = np.asarray(record["geometry_mean"]), np.asarray(record["geometry_std"])
    models = []
    for state in record["members"]:
        m = PostureRGB(mode)
        m.load_state_dict(state)
        models.append(m.to(DEVICE).eval())
    views = []
    for flip in (False, True):
        b = np.stack([s[0][0][:, ::-1] if flip else s[0][0] for s in samples])
        h = np.stack([s[0][1][:, ::-1] if flip else s[0][1] for s in samples])
        g = []
        for _, xy, seen, sc in samples:
            if flip:
                xy, seen, sc = mirror_swap(xy, seen, sc)
            g.append(((encode(xy, seen, sc, kind="canonical_geometry") - mean) / std).astype(np.float32))
        bt, ht, gt = to_tensor(b).to(DEVICE), to_tensor(h).to(DEVICE), torch.tensor(np.stack(g), device=DEVICE)
        views.append([m(bt, ht, gt).float().cpu().numpy() for m in models])
    labels, conf = decide(np.transpose(np.asarray(views), (1, 0, 2, 3)), record["temperature"], record["threshold"])
    return list(labels), [float(c) for c in conf]


def predict_keypoints(decider, samples):
    labels, conf = [], []
    for _, xy, seen, sc in samples:
        label, p, _ = decider.decide(xy, seen, sc)
        labels.append(label)
        conf.append(None if p is None else float(np.max(p)))
    return labels, conf


def bootstrap(rows, groups, reps=2000):
    """Cluster bootstrap over provenance groups for coverage and selective accuracy (in-scope rows)."""
    by = {}
    for (t, p, _), g in zip(rows, groups):
        by.setdefault(g, []).append((t, p))
    keys = list(by)
    rng = np.random.default_rng(0)
    cov, acc = [], []
    for _ in range(reps):
        pick = [x for k in rng.choice(keys, len(keys)) for x in by[k]]
        emitted = [(t, p) for t, p in pick if p is not None]
        cov.append(len(emitted) / len(pick))
        if emitted:
            acc.append(np.mean([TARGETS[t] == p for t, p in emitted]))
    q = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))] if v else None
    return {"coverage_ci95": q(cov), "selective_accuracy_ci95": q(acc), "groups": len(keys)}


def evaluate(items, output, provenance):
    pose = OperationalPose(json.loads(CONFIG.read_text()))
    deciders = {"v1": Baseline()}
    if sha256(V2) == V2_SHA:
        rec = torch.load(V2, map_location="cpu", weights_only=True)
        deciders["v2"] = GeometryEnsemble(rec["feature"], rec["members"], rec["temperature"], rec["threshold"], tta=rec["tta"])
    per_sample, report = [], {"provenance": provenance, "images": len(items), "rotations": {}}
    for rotation in ROTATIONS:
        obs = []
        for sid, image, label, group in items:
            o, status = observe(pose, rotate(image, rotation)[0])
            obs.append((sid, label, group, o, status))
        eligible = [x for x in obs if x[3] is not None]
        samples = [x[3] for x in eligible]
        predictions = {}
        for mode in RGB_MODES:
            predictions[mode] = predict_rgb(mode, samples) if samples else ([], [])
        for name, d in deciders.items():
            predictions[name] = predict_keypoints(d, samples) if samples else ([], [])
        status_counts = {}
        for x in obs:
            status_counts[x[4]] = status_counts.get(x[4], 0) + 1
        block = {"pipeline_status": status_counts, "models": {}}
        for name, (labels, conf) in predictions.items():
            pred = {x[0]: (l, c) for x, l, c in zip(eligible, labels, conf)}
            in_scope = [(TARGETS.index(lab), *pred.get(sid, (None, None))) for sid, lab, _, _, _ in obs if lab in TARGETS]
            in_scope_groups = [g for sid, lab, g, _, _ in obs if lab in TARGETS]
            classifier_only = [(TARGETS.index(lab), *pred[sid]) for sid, lab, _, _, _ in obs if lab in TARGETS and sid in pred]
            other = {}
            for sid, lab, _, _, _ in obs:
                if lab not in TARGETS:
                    out = pred[sid][0] if sid in pred else "not_eligible"
                    other.setdefault(lab, {}).setdefault(out or "unknown", 0)
                    other[lab][out or "unknown"] += 1
            block["models"][name] = {
                "pipeline_in_scope": metrics(in_scope) if in_scope else None,
                "classifier_only_in_scope": metrics(classifier_only) if classifier_only else None,
                "bootstrap_pipeline_in_scope": bootstrap(in_scope, in_scope_groups) if in_scope else None,
                "outputs_on_other_labels": other}
            for sid, lab, g, _, status in obs:
                l, c = pred.get(sid, (None, None))
                per_sample.append({"sample_id": sid, "rotation": rotation, "label": lab, "group": g, "model": name,
                                   "pipeline_status": status, "prediction": l or "unknown", "confidence": c})
        report["rotations"][str(rotation)] = block
    output.write_text(json.dumps(report, indent=1, allow_nan=False, default=float))
    with output.with_suffix(".predictions.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, list(per_sample[0]))
        w.writeheader()
        w.writerows(per_sample)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--single-reading", action="store_true", help="use reading 1 alone (declared in the output)")
    parser.add_argument("--test100", action="store_true")
    parser.add_argument("--authorize-unsealing-test100", action="store_true")
    args = parser.parse_args()
    if bool(args.labels) == args.test100:
        parser.error("Choose exactly one of --labels or --test100")
    items = []
    if args.test100:
        if not args.authorize_unsealing_test100:
            parser.error("Test100 is sealed; pass --authorize-unsealing-test100 only with the owner's explicit decision")
        output, provenance = OUT_PARENT / "test100_unsealed_evaluation.json", "official SyRIP Test100 posture labels"
        anno = json.loads((ROOT / "Data/syrip/annotations/person_keypoints_validate_infant.json").read_text())
        for img in anno["images"]:
            items.append((img["file_name"], cv2.imread(str(ROOT / "Data/syrip/images/validate_infant" / img["file_name"])),
                          img["posture"].lower(), img["file_name"]))
    else:
        suffix = "_single_reading" if args.single_reading else ""
        output = OUT_PARENT / f"real_annotations_{args.labels.stem}{suffix}.json"
        provenance = ("reading 1 only (single reading; see notes column for annotator)" if args.single_reading
                      else "two-reading consensus")
        for r in csv.DictReader(args.labels.open()):
            if args.single_reading:
                if not r["reading1_label"]:
                    continue
                label = r["reading1_label"]
            else:
                if not (r["reading1_label"] and r["reading2_label"]):
                    continue
                label = r["reading1_label"] if r["reading1_label"] == r["reading2_label"] else "uncertain"
            data = (ROOT / r["image"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != r["sha256"]:
                raise ValueError(f"Changed image {r['sample_id']}")
            items.append((r["sample_id"], cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), label,
                          r["provenance_id"]))
    if not items:
        parser.error("No labelled rows")
    if output.exists():
        raise ValueError(f"{output} exists; refusing to overwrite")
    report = evaluate(items, output, provenance)
    summary = {rot: {m: (v["pipeline_in_scope"] or {}).get("selective_accuracy") for m, v in b["models"].items()}
               for rot, b in report["rotations"].items()}
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
