"""Compare posture classifiers under rotation, occlusion, missing points and left/right failures.

Protocol (fixed before looking at any test result):
- Train: SMIL v4 renders of sequences 01, 02, 04 (random in-plane orientation), YOLO keypoints.
- Fold A (primary): validation = v4 sequence 06 (all image rotations), test = v4 sequence 07 and the
  legacy v3 sequence-07 renders. Calibration, thresholds and the choice of variant use fold A validation only.
- Fold B (secondary cross-check, NOT independent for selection): validation 07, test 06.
- Real SyRIP images have no posture labels: only label-free rotation-consistency is measured.
Labels are constructed synthetic orientations, never human annotations.
"""

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.common import sha256
from src.models.external_posture import KeypointMLP, encode_masked
from src.models.posture_v2 import (ANCHORS, BODY, SIZES, TARGETS, Ensemble, Head, canonical_points, encode, geometry,
                                   lr_swap, mirror_swap)

RUNS = {
    # r1: upright-free training renders at their own orientation, synthetic keypoint rotations as augmentation.
    "r1": {"features": "posture-v2-features", "models": "posture-v2-models", "report": "posture_v2",
           "keypoint_rotation": True, "train_rotations": (0,),
           "kinds": ("image", "canonical", "canonical_geometry", "canonical_face")},
    # r2: training renders also rotated as images and re-detected by YOLO (real detector failure modes);
    # no synthetic keypoint rotation, plus the orientation-context encoder.
    "r2": {"features": "posture-v2-features-r2", "models": "posture-v2-models-r2", "report": "posture_v2_r2",
           "keypoint_rotation": False, "train_rotations": (0, 90, 180, 270),
           "kinds": ("image", "canonical", "canonical_geometry", "canonical_face", "canonical_context")},
}
RUN = RUNS["r1"]
FEATURES = MODELS = REPORT = None
BASELINE = ROOT / "reports/aya_final/checkpoints/posture_experimental_v1.pt"
BASELINE_SHA = "092278b35272e2f2f41ba058bc23d77ef26161a1ee9b5f9016d1a4e0a91c8b78"
SEEDS = (11, 12, 13, 14, 15)
EPOCHS = 150
TARGET_RISK = .02
CLASSES = (*TARGETS, "unknown")
DISTAL = (7, 8, 9, 10, 13, 14, 15, 16)


# ---------------------------------------------------------------- data
def load():
    data = json.loads(FEATURES.read_text())
    rows = []
    for r in data["records"]:
        xy = np.asarray([p if p is not None else (0., 0.) for p in r["raw_xy"]], float)
        seen = np.asarray(r["observed"], bool)
        scores = np.asarray([0. if s is None else s for s in r["scores"]], float)
        rows.append({**{k: r.get(k) for k in ("dataset", "image", "sequence", "posture", "rotation", "view",
                                                "occluded", "upright_render", "yaw_deg")},
                     "target": TARGETS.index(r["target"]) if r["target"] else None,
                     "detected": r["detection"] == "single_person_age_unknown", "xy": xy, "seen": seen, "scores": scores})
    return data["yolo_sha256"], rows


def augment(row, rng):
    xy, seen, scores = row["xy"].copy(), row["seen"].copy(), row["scores"].copy()
    centre = xy[list(ANCHORS)].mean(0)
    angle = rng.uniform(0, 2 * np.pi) if RUN["keypoint_rotation"] else 0.
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    xy = (xy - centre) @ rotation.T + centre
    if rng.random() < .5:
        xy, seen, scores = mirror_swap(xy, seen, scores)
    torso = np.linalg.norm(xy[[5, 6]].mean(0) - xy[[11, 12]].mean(0))
    xy = xy + rng.normal(0, .02 * max(torso, 1.), xy.shape)
    for j in DISTAL:
        if seen[j] and seen[BODY].sum() > 8 and rng.random() < .15:
            seen[j], scores[j] = False, scores[j] * rng.uniform(0, .5)
    for j in range(5):
        if seen[j] and rng.random() < .2:
            seen[j], scores[j] = False, scores[j] * rng.uniform(0, .5)
    return xy, seen, scores


# ---------------------------------------------------------------- training
def train_member(kind, rows, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Head(SIZES[kind])
    y_all = np.array([r["target"] for r in rows])
    weights = torch.tensor(len(y_all) / (3 * np.bincount(y_all, minlength=3)), dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=.05)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    for _ in range(EPOCHS):
        x, y = [], []
        for r in rows:
            v = encode(*augment(r, rng), kind=kind)
            if v is not None:
                x.append(v), y.append(r["target"])
        x, y = torch.tensor(np.stack(x)), torch.tensor(y)
        order = torch.randperm(len(y), generator=torch.Generator().manual_seed(int(rng.integers(1 << 31))))
        model.train()
        for start in range(0, len(y), 64):
            idx = order[start:start + 64]
            opt.zero_grad(set_to_none=True)
            loss_fn(model(x[idx]), y[idx]).backward()
            opt.step()
        sched.step()
    return {k: v.detach().clone() for k, v in model.eval().state_dict().items()}


# ---------------------------------------------------------------- deciders
class Baseline:
    """The frozen v1 checkpoint with its exact runtime rule (score ≥ .70, margin ≥ .15)."""

    name = "v1_baseline"

    def __init__(self):
        if sha256(BASELINE) != BASELINE_SHA:
            raise ValueError("Baseline checkpoint changed")
        record = torch.load(BASELINE, map_location="cpu", weights_only=True)
        self.model = KeypointMLP(3, inputs=36)
        self.model.load_state_dict(record["state"], strict=True)
        self.model.eval()

    @torch.inference_mode()
    def decide(self, xy, seen, scores):
        v = encode_masked(xy, seen)
        if v is None:
            return None, None, "insufficient_keypoints"
        p = self.model(torch.from_numpy(v)[None]).softmax(-1).numpy()[0]
        top = np.sort(p)
        if top[-1] < .70 or top[-1] - top[-2] < .15:
            return None, p, "low_confidence"
        return TARGETS[int(p.argmax())], p, "confident"


class Single:
    """One member, previous recipe for abstention (.70 / .15), no calibration or ensemble."""

    def __init__(self, name, kind, state):
        self.name, self.kind = name, kind
        self.model = Head(SIZES[kind])
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.inference_mode()
    def decide(self, xy, seen, scores):
        v = encode(xy, seen, scores, kind=self.kind)
        if v is None:
            return None, None, "insufficient_keypoints"
        p = self.model(torch.from_numpy(v)[None]).softmax(-1).numpy()[0]
        top = np.sort(p)
        if top[-1] < .70 or top[-1] - top[-2] < .15:
            return None, p, "low_confidence"
        return TARGETS[int(p.argmax())], p, "confident"


class Rule:
    """Interpretable chirality rule: thresholds fitted on training renders only."""

    name = "rule_chirality"

    def __init__(self, rows):
        g = {t: [] for t in range(3)}
        for r in rows:
            c = canonical_points(r["xy"], r["seen"]) if encode(r["xy"], r["seen"], kind="canonical") is not None else None
            if c is not None:
                g[r["target"]].append(geometry(c))
        lateral = np.array(g[2])[:, 2]
        flat = np.concatenate([np.array(g[0])[:, 2], np.array(g[1])[:, 2]])
        self.width_low, self.width_high = float(np.quantile(lateral, .90)), float(np.quantile(flat, .10))
        self.chirality = .35

    def decide(self, xy, seen, scores):
        if encode(xy, seen, scores, kind="canonical") is None:
            return None, None, "insufficient_keypoints"
        sx, hx, sw, _ = geometry(canonical_points(xy, seen))
        c = (sx + hx) / 2
        if sw <= min(self.width_low, self.width_high):
            return "lateral", None, "confident"
        if sw >= max(self.width_low, self.width_high) and abs(c) >= self.chirality and np.sign(sx) == np.sign(hx):
            return ("supine" if c < 0 else "prone"), None, "confident"
        return None, None, "ambiguous_geometry"


def calibrate(kind, states, validation, tta=True):
    """Temperature by NLL grid, then the smallest threshold whose validation selective risk ≤ TARGET_RISK."""
    xs, ys = [], []
    for r in validation:
        v = encode(r["xy"], r["seen"], r["scores"], kind=kind)
        if v is not None:
            xs.append(v), ys.append(r["target"])
    x, y = torch.tensor(np.stack(xs)), np.array(ys)
    logits = []
    with torch.inference_mode():
        for state in states:
            m = Head(SIZES[kind]); m.load_state_dict(state); m.eval()
            logits.append(m(x).numpy())
    logits = np.stack(logits)
    best = None
    for t in np.round(np.arange(.5, 5.01, .1), 2):
        z = logits / t
        p = np.exp(z - z.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
        nll = -np.log(p.mean(0)[np.arange(len(y)), y] + 1e-12).mean()
        if best is None or nll < best[0]:
            best = (nll, float(t))
    temperature = best[1]
    ens = Ensemble(kind, states, temperature, 0., tta=tta)
    decided = []
    for r in validation:
        label, mean, _ = ens.decide(r["xy"], r["seen"], r["scores"])
        if label is not None:
            decided.append((float(mean.max()), TARGETS.index(label) != r["target"]))
    chosen = .99
    for threshold in np.round(np.arange(.50, .991, .01), 2):
        kept = [wrong for p, wrong in decided if p >= threshold]
        if kept and sum(kept) / len(kept) <= TARGET_RISK:
            chosen = float(threshold)
            break
    return temperature, chosen, float(best[0])


class Calibrated:
    def __init__(self, name, kind, states, temperature, threshold, tta=True):
        self.name, self.kind = name, kind
        self.temperature, self.threshold, self.tta = temperature, threshold, tta
        self.states = states
        self.ensemble = Ensemble(kind, states, temperature, threshold, tta=tta)

    def decide(self, xy, seen, scores):
        return self.ensemble.decide(xy, seen, scores)


# ---------------------------------------------------------------- evaluation
def metrics(pairs):
    """pairs: (target index, predicted label or None, probability or None)."""
    confusion = np.zeros((3, 4), int)
    high_conf_errors = 0
    for t, label, prob in pairs:
        p = 3 if label is None else TARGETS.index(label)
        confusion[t, p] += 1
        if label is not None and p != t and prob is not None and prob >= .9:
            high_conf_errors += 1
    n = confusion.sum()
    emitted = confusion[:, :3].sum()
    correct = np.trace(confusion[:, :3])
    support = confusion.sum(1)
    precision = np.diag(confusion[:, :3]) / np.maximum(1, confusion[:, :3].sum(0))
    recall = np.diag(confusion[:, :3]) / np.maximum(1, support)
    f1 = 2 * precision * recall / np.maximum(1e-12, precision + recall)
    return {"n": int(n), "confusion_rows_supine_prone_lateral_cols_plus_unknown": confusion.tolist(),
            "macro_f1": float(f1.mean()), "balanced_accuracy": float(recall.mean()),
            "accuracy_abstention_counted_wrong": float(correct / max(1, n)),
            "coverage": float(emitted / max(1, n)), "abstention": float(1 - emitted / max(1, n)),
            "selective_accuracy": float(correct / emitted) if emitted else None,
            "confident_errors": int(emitted - correct),
            "confident_error_rate_of_all": float((emitted - correct) / max(1, n)),
            "high_confidence_errors_p_ge_0_9": int(high_conf_errors),
            "supine_prone_swaps": int(confusion[0, 1] + confusion[1, 0]),
            "lateral_vs_other_errors": int(confusion[2, 0] + confusion[2, 1] + confusion[0, 2] + confusion[1, 2]),
            "per_class": {c: {"precision": float(precision[i]), "recall": float(recall[i]), "support": int(support[i])}
                          for i, c in enumerate(TARGETS)}}


def predict(decider, rows, perturb=None, rng=None):
    out = []
    for r in rows:
        if not r["detected"]:
            out.append((r["target"], None, None))
            continue
        xy, seen, scores = r["xy"], r["seen"], r["scores"]
        if perturb is not None:
            xy, seen, scores = perturb(xy, seen, scores, rng)
        label, p, _ = decider.decide(xy, seen, scores)
        out.append((r["target"], label, None if p is None else float(np.max(p))))
    return out


def drop_distal(xy, seen, scores, rng):
    seen = seen.copy()
    candidates = [j for j in DISTAL if seen[j]]
    for j in rng.choice(candidates, size=min(3, len(candidates)), replace=False):
        seen[j] = False
    return xy, seen, scores


def drop_face(xy, seen, scores, rng):
    seen, scores = seen.copy(), scores.copy()
    seen[:5], scores[:5] = False, 0.
    return xy, seen, scores


def drop_shoulder(xy, seen, scores, rng):
    seen = seen.copy(); seen[5] = False
    return xy, seen, scores


def swap_all(xy, seen, scores, rng):
    return lr_swap(xy, seen, scores)


def swap_shoulders_only(xy, seen, scores, rng):
    xy, seen, scores = xy.copy(), seen.copy(), scores.copy()
    xy[[5, 6]], seen[[5, 6]], scores[[5, 6]] = xy[[6, 5]], seen[[6, 5]], scores[[6, 5]]
    return xy, seen, scores


def evaluate(decider, rows):
    groups = {}
    upright = [r for r in rows if r["rotation"] == 0]
    for name, sel in (("all_rotations", rows), ("original_0", upright),
                      ("rot_90", [r for r in rows if r["rotation"] == 90]),
                      ("rot_180", [r for r in rows if r["rotation"] == 180]),
                      ("rot_270", [r for r in rows if r["rotation"] == 270]),
                      ("diagonal_45_135_225_315", [r for r in rows if r["rotation"] % 90 == 45]),
                      ("occluded_all_rotations", [r for r in rows if r["occluded"]]),
                      ("clean_all_rotations", [r for r in rows if not r["occluded"]])):
        if sel:
            groups[name] = {"pipeline": metrics(predict(decider, sel)),
                            "classifier_only": metrics(predict(decider, [r for r in sel if r["detected"]]))}
    for name, fn in (("missing_3_distal", drop_distal), ("missing_face", drop_face), ("missing_one_shoulder", drop_shoulder),
                     ("lr_swap_all_points", swap_all), ("lr_swap_shoulders_only", swap_shoulders_only)):
        groups[name] = {"classifier_only": metrics(predict(decider, [r for r in rows if r["detected"]], fn,
                                                           np.random.default_rng(7)))}
    return groups


def real_consistency(decider, rows):
    """Label-free: predictions for the same real image under 0/90/180/270° image rotation."""
    by_image = {}
    for r in rows:
        if r["detected"]:
            label, _, _ = decider.decide(r["xy"], r["seen"], r["scores"])
        else:
            label = None
        by_image.setdefault(r["image"], {})[r["rotation"]] = label
    pairs = agree = contradictions = sp_flips = 0
    distribution = {c: 0 for c in CLASSES}
    for preds in by_image.values():
        distribution[preds.get(0) or "unknown"] += 1
        emitted = [v for v in preds.values() if v is not None]
        if len(set(emitted)) > 1:
            contradictions += 1
            if {"supine", "prone"} <= set(emitted):
                sp_flips += 1
        for rot in (90, 180, 270):
            a, b = preds.get(0), preds.get(rot)
            if a is not None and b is not None:
                pairs += 1
                agree += a == b
    coverage = {rot: sum(p.get(rot) is not None for p in by_image.values()) / len(by_image) for rot in (0, 90, 180, 270)}
    return {"images": len(by_image), "label_distribution_at_0": distribution, "coverage_by_rotation": coverage,
            "pairs_both_emitted": pairs, "pair_agreement": agree / pairs if pairs else None,
            "images_with_contradictory_labels": contradictions,
            "images_with_supine_and_prone_across_rotations": sp_flips,
            "note": "No real posture label exists; a contradiction proves at least one wrong output."}


def risk_coverage(decider, rows):
    """Selective error and coverage (over detected inputs) for a grid of thresholds, same unanimity rules."""
    ens = Ensemble(decider.kind, decider.states, decider.temperature, 0., tta=decider.tta)
    decided, n = [], 0
    for r in rows:
        if not r["detected"]:
            continue
        n += 1
        label, mean, _ = ens.decide(r["xy"], r["seen"], r["scores"])
        if label is not None:
            decided.append((float(mean.max()), TARGETS.index(label) != r["target"]))
    curve = []
    for threshold in (.5, .6, .7, .8, .85, .9, .95, .97, .99):
        kept = [w for p, w in decided if p >= threshold]
        curve.append({"threshold": threshold, "coverage": len(kept) / max(1, n),
                      "selective_error": (sum(kept) / len(kept)) if kept else None, "errors": int(sum(kept))})
    return curve


def checkpoint(decider, yolo_sha, path):
    torch.save({"schema": "nannycare.posture.experimental.v2", "classes": list(TARGETS), "feature": decider.kind,
                "members": decider.states, "temperature": decider.temperature, "threshold": decider.threshold,
                "tta": decider.tta, "yolo_sha256": yolo_sha,
                "training": {"renders": "smil-posture-v4 sequences 01/02/04", "run": RUN["report"],
                             "train_image_rotations": list(RUN["train_rotations"]), "epochs": EPOCHS, "seeds": list(SEEDS),
                             "calibration": "fold A validation, sequence 06", "target_selective_risk": TARGET_RISK}}, path)
    return sha256(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=sorted(RUNS), required=True)
    args = parser.parse_args()
    global RUN, FEATURES, MODELS, REPORT
    RUN = RUNS[args.run]
    FEATURES = ROOT / "runs/finetuning/syrip-posture" / RUN["features"] / "features.json"
    MODELS = ROOT / "runs/finetuning/syrip-posture" / RUN["models"]
    REPORT = ROOT / "reports/aya_final" / RUN["report"]
    output = REPORT
    if output.exists() or MODELS.exists():
        raise ValueError("Refusing to overwrite an existing v2 run")
    torch.set_num_threads(2)
    yolo_sha, rows = load()
    train = [r for r in rows if r["dataset"] == "v4" and not r["upright_render"] and r["detected"]
             and r["rotation"] in RUN["train_rotations"] and encode(r["xy"], r["seen"], kind="canonical") is not None]
    if {r["sequence"] for r in train} != {"01", "02", "04"}:
        raise ValueError("Training must use sequences 01, 02 and 04 only")
    v4 = lambda s: [r for r in rows if r["dataset"] == "v4" and r["upright_render"] and r["sequence"] == s]
    v3 = lambda s: [r for r in rows if r["dataset"] == "v3" and r["sequence"] == s]
    folds = {"A": {"validation": v4("06"), "test": v4("07"), "legacy_v3_test": v3("07")},
             "B": {"validation": v4("07"), "test": v4("06"), "legacy_v3_test": v3("06")}}
    real = [r for r in rows if r["dataset"] == "syrip_real_unlabeled"]

    members = {kind: [train_member(kind, train, seed) for seed in SEEDS]
               for kind in RUN["kinds"]}
    MODELS.mkdir(parents=True)
    output.mkdir(parents=True)
    results = {"protocol": __doc__, "run": args.run, "run_settings": {k: list(v) if isinstance(v, tuple) else v
                                                                      for k, v in RUN.items()},
               "yolo_sha256": yolo_sha, "train_records": len(train),
               "train_by_class": {c: sum(r["target"] == i for r in train) for i, c in enumerate(TARGETS)},
               "folds": {}}
    for fold, parts in folds.items():
        val_rows = [r for r in parts["validation"] if r["detected"]]
        deciders = [Baseline(), Rule(train),
                    Single("image_single_old_rule", "image", members["image"][0]),
                    Single("canonical_single_old_rule", "canonical", members["canonical"][0])]
        calibration = {}
        for kind in members:
            t, th, nll = calibrate(kind, members[kind], val_rows)
            calibration[kind] = {"temperature": t, "threshold": th, "validation_nll": nll}
            deciders.append(Calibrated(f"{kind}_ensemble_calibrated", kind, members[kind], t, th))
        fold_result = {"calibration": calibration, "variants": {}}
        for d in deciders:
            entry = {split: evaluate(d, split_rows) for split, split_rows in parts.items()}
            if fold == "A":
                entry["syrip_real_rotation_consistency"] = real_consistency(d, real)
            fold_result["variants"][d.name] = entry
            if isinstance(d, Calibrated):
                entry["risk_coverage"] = {split: risk_coverage(d, split_rows) for split, split_rows in parts.items()}
            if fold == "A" and isinstance(d, Calibrated):
                entry["checkpoint_sha256"] = checkpoint(d, yolo_sha, MODELS / f"{d.name}.pt")
        if fold == "A":
            # Pre-specified rule, fold A validation only: among variants that emit on ≥ 50 % of detected
            # validation inputs (all rotations), minimise the selective error rate, then maximise macro-F1.
            def key(name):
                m = fold_result["variants"][name]["validation"]["all_rotations"]["classifier_only"]
                emitted = m["coverage"] * m["n"]
                return (m["confident_errors"] / emitted if emitted else 1., -m["macro_f1"])
            eligible_names = [n for n, v in fold_result["variants"].items()
                              if v["validation"]["all_rotations"]["classifier_only"]["coverage"] >= .5]
            results["selection"] = {"rule": "fold A validation; coverage ≥ 0.5; min selective error; max macro-F1",
                                    "eligible": eligible_names,
                                    "selected": min(eligible_names, key=key) if eligible_names else None}
        results["folds"][fold] = fold_result
        print(fold, {k: round(v["validation"]["all_rotations"]["pipeline"]["macro_f1"], 3)
                     for k, v in fold_result["variants"].items()}, flush=True)
    (output / "results.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
