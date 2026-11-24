"""Run the controlled SyRIP LR experiment with validation-only milestones."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import importlib.metadata as metadata
import json
import math
from pathlib import Path
import random
import re
import resource
import shutil
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.syrip_train import configure_model, forward_loss, save_record, save_weights
from src.data.common import check_disk_space, checked_path, sha256
from src.data.syrip_finetuning import (
    COCO17, CONFIG, RUNS, SOURCE, load_model, original_label, pilot_views, raw_bgr, settings,
)
from src.data.syrip_pose_metrics import evaluate, match_detections
from src.data.syrip_yolo import OUT, batch_loader, flip_normalized, local_bytes, normalize

PLAN = CONFIG.with_name("professional.json")
EXPERIMENTS = RUNS / "syrip-professional"
COCO = ROOT / "weights/yolo11n-pose.pt"
PILOT = RUNS / "syrip-pilot/best.pt"
COMPONENTS = ("box", "pose", "kobj", "cls", "dfl")
PINS = {
    "torch": "2.15.0",
    "torchvision": "0.29.2",
    "numpy": "2.5.4",
    "ultralytics": "8.3.199",
    "opencv-python": "4.14.0.94",
    "pycocotools": "2.0.11",
}


def read_json(path):
    return json.loads(local_bytes(path))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def versions():
    require(Path(sys.prefix).resolve() == ROOT / ".venv", "Use the project .venv")
    packages = {name: metadata.version(name) for name in PINS}
    require(packages == PINS, f"Dependency mismatch: {packages}")
    providers = {name for name in ("opencv-python", "opencv-python-headless", "opencv-contrib-python",
                                   "opencv-contrib-python-headless") if version_exists(name)}
    require(providers == {"opencv-python"}, f"Conflicting OpenCV providers: {providers}")
    return {"python": sys.version, **packages}


def version_exists(name):
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        return False
    return True


def experiment_settings():
    plan = read_json(PLAN)
    require(sha256(CONFIG) == plan["historical_config_sha256"], "Historical config hash changed")
    cfg = settings()
    previous = read_json(PILOT.parent / "run.json")
    require(cfg == previous["config"], "Historical config differs from the executed run")
    require(previous["source_sha256"] == cfg["weights"]["sha256"], "Different historical initialization")
    require(sha256(COCO) == cfg["weights"]["sha256"], "Official checkpoint hash mismatch")
    require(sha256(PILOT) == plan["historical_best_sha256"] == previous["checkpoints"]["best.pt"],
            "Historical best hash mismatch")
    cfg["optimizer"]["lr"] = plan["experiments"]["A"]["initial_lr"]
    sources = {role: OUT / f"{role}_manifest.csv" for role in ("train", "validation")}
    for role, path in sources.items():
        require(sha256(path) == plan["partition_manifests_sha256"][role], f"{role} manifest mismatch")
    return plan, cfg, sources


def epoch_lr(initial, final_factor, epoch, epochs):
    return initial * (1 - (epoch - 1) / max(1, epochs - 1) * (1 - final_factor))


def data_validation(train, validation, cfg):
    from ultralytics.data.augment import LetterBox

    size = cfg["image_size"]
    box_transform = LetterBox((size, size), auto=False)
    allowed = "annotations/person_keypoints_train_infant.json"
    require({row["annotation_file"] for row in [*train.rows, *validation.rows]} == {allowed},
            "Unexpected COCO annotation source")
    source = read_json(SOURCE / allowed)
    images = {image["id"]: image for image in source["images"]}
    annotations = {}
    for ann in source["annotations"]:
        annotations.setdefault(ann["image_id"], []).append(ann)

    evidence = {}
    for dataset in (train, validation):
        role = dataset.rows[0]["role"]
        stats = {"count": len(dataset), "groups": len({r["group_id"] for r in dataset.rows}),
                 "visibility": [0, 0, 0], "clipped_boxes": 0, "count_mismatches": [],
                 "max_label_rounding_px": 0., "max_inverse_error_px": 0.}
        for index, row in enumerate(dataset.rows):
            sample_id = int(row["sample_id"].rsplit(":", 1)[1])
            record = images[sample_id]
            require(len(annotations[sample_id]) == 1, f"Unexpected instance count for {sample_id}")
            ann = annotations[sample_id][0]
            width, height = int(row["width"]), int(row["height"])
            require((record["width"], record["height"], record["file_name"], record["is_synthetic"])
                    == (width, height, Path(row["image"]).name, False), f"COCO file mismatch {sample_id}")
            require((ann["id"], ann["category_id"]) == (int(float(row["annotation_id"])), 1),
                    f"Annotation identity mismatch {sample_id}")
            link = OUT / row["view_image"]
            require(link.is_symlink() and link.resolve() == checked_path(SOURCE, row["image"]),
                    f"Wrong view link {sample_id}")
            label = original_label(row)
            expected = normalize(ann["bbox"], ann["keypoints"], width, height)
            require(np.allclose(label, expected, rtol=0, atol=5.1e-11),
                    f"YOLO label differs from COCO {sample_id}")
            points = label[5:].reshape(17, 3)
            mask = points[:, 2] > 0
            count = int(mask.sum())
            if ann["num_keypoints"] != count:
                stats["count_mismatches"].append(sample_id)
            stats["visibility"] = [n + int((points[:, 2] == v).sum()) for v, n in enumerate(stats["visibility"])]
            stats["clipped_boxes"] += row["clipped"] == "True"
            raw_pixels = np.asarray(ann["keypoints"]).reshape(17, 3)[mask, :2]
            label_xy = points[mask, :2] * [width, height]
            stats["max_label_rounding_px"] = max(stats["max_label_rounding_px"],
                                                 float(np.abs(raw_pixels - label_xy).max()))
            sample = dataset[index]
            actual = sample["keypoints"][0].numpy()
            require(np.array_equal(sample["supervision_mask"][0].numpy(), mask)
                    and np.array_equal(sample["visible_mask"][0].numpy(), points[:, 2] == 2),
                    f"Visibility mismatch for {sample_id}")
            transform = sample["affine"].numpy()
            inverse = np.linalg.inv(transform)
            xy = np.c_[actual[mask, :2].astype(float) * size, np.ones(count)]
            point_error = float(np.abs((xy @ inverse.T)[:, :2] - label_xy).max())
            box = sample["boxes"][0].numpy().astype(float) * size
            xywh = label[1:5] * [width, height, width, height]
            recovered_box = np.r_[(box[:2] - transform[:2, 2]) / transform[0, 0], box[2:] / transform[0, 0]]
            require(max(point_error, float(np.abs(recovered_box - xywh).max())) < .001,
                    f"Geometry round-trip exceeds subpixel tolerance for {sample_id}")
            stats["max_inverse_error_px"] = max(stats["max_inverse_error_px"], point_error)
            flipped = flip_normalized(*flip_normalized(label[1:5], points))
            require(np.allclose(flipped[0], label[1:5]) and np.allclose(flipped[1], points),
                    f"Double flip changes annotation {sample_id}")
            rgb = np.rint(sample["image"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            require(np.array_equal(box_transform(image=raw_bgr(row)), rgb[..., ::-1]),
                    f"Ultralytics resize differs for {sample_id}")
        evidence[role] = stats
    return evidence


def intersection_over_union(box, detection):
    x, y, w, h = box
    left, top, right, bottom = detection["xyxy"]
    overlap = max(0, min(x + w, right) - max(x, left)) * max(0, min(y + h, bottom) - max(y, top))
    union = w * h + (right - left) * (bottom - top) - overlap
    return overlap / union if union > 0 else 0.


def full_evaluation(model, validation, cfg, guard=None):
    """Add confidence and localization details to the validated evaluation."""
    ev = cfg["evaluation"]
    poses = {}

    def observe(row, box, ground, detections):
        _, matched = match_detections(box, detections, ev)
        best = max(detections, key=lambda d: d["score"], default=None)
        valid = [d for d in detections if intersection_over_union(box, d) >= ev["match_iou"]]
        candidate = matched or best
        mask = ground[:, 2] > 0
        errors = [None] * len(COCO17)
        if matched is not None:
            distances = np.linalg.norm(np.asarray(matched["points"])[:, :2] - ground[:, :2], axis=1)
            errors = [float(error) if present else None for error, present in zip(distances, mask)]
        poses[row["sample_id"]] = {
            "box": box,
            "truth": ground.tolist(),
            "candidate": candidate,
            "matched": matched is not None,
            "candidate_iou": intersection_over_union(box, candidate) if candidate else None,
            "top_box_confidence": best["score"] if best else None,
            "valid_box_confidence": max((d["score"] for d in valid), default=None),
            "threshold_px": ev["pck_threshold"] * math.sqrt(box[2] * box[3]),
            "errors_px": errors,
        }

    scores = evaluate(model, validation.rows, cfg, observe=observe, guard=guard)
    joints = {}
    for index, name in enumerate(COCO17):
        annotated = [p for p in poses.values() if p["truth"][index][2] > 0]
        matched = [p for p in annotated if p["matched"]]
        errors = [p["errors_px"][index] for p in matched]
        hits = sum(p["errors_px"][index] <= p["threshold_px"] for p in matched)
        joints[name] = {"annotated": len(annotated), "matched": len(matched),
                        "mean_px": float(np.mean(errors)) if errors else None,
                        "pck": hits / len(annotated) if annotated else None}
    scores["joints"] = joints
    scores["poses"] = poses
    return scores


def primary(scores):
    diag = scores["diagnostics"]
    return {"pose_ap": scores["coco_ap"]["keypoints"]["ap50_95"],
            "box_ap": scores["coco_ap"]["bbox"]["ap50_95"],
            "pck": diag["labeled"]["pck_end_to_end"], "matched": diag["matched"]}


def reference_guards(scores, reference, policy):
    result, base = primary(scores), primary(reference)
    joints = {}
    for name, ref in reference["joints"].items():
        if name.rsplit("_", 1)[-1] not in policy["difficult_joint_suffixes"]:
            continue
        candidate = scores["joints"][name]["mean_px"]
        baseline = ref["mean_px"]
        limit = baseline + max(policy["joint_error_allowed_minimum_pixels"],
                               baseline * policy["joint_error_allowed_relative_increase"])
        joints[name] = {"mean_px": candidate, "limit_px": limit,
                        "passes": candidate is not None and candidate <= limit}
    gates = {
        "pose_ap": result["pose_ap"] > base["pose_ap"],
        "pck": result["pck"] >= base["pck"],
        "coverage": result["matched"] >= base["matched"],
        "difficult_joints": all(joint["passes"] for joint in joints.values()),
    }
    return {"passes": all(gates.values()), "gates": gates, "joints": joints,
            "joint_comparison_full_coverage": gates["coverage"]}


def model_drift(model, initial, freeze_layers):
    state = model.state_dict()
    for name, previous in initial.items():
        if int(name.split(".")[1]) < freeze_layers:
            require(torch.equal(state[name], previous), f"Frozen state changed: {name}")
    layers = {}
    for name, p in model.named_parameters():
        key = name.split(".")[1]
        sums = layers.setdefault(key, [0., 0.])
        sums[0] += float((p.detach() - initial[name]).double().square().sum())
        sums[1] += float(initial[name].double().square().sum())
    bn = []
    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            before_mean = initial[f"{name}.running_mean"]
            before_var = initial[f"{name}.running_var"]
            relative_var = layer.running_var / before_var.clamp_min(1e-14)
            bn.append({"layer": name, "batches": int(layer.num_batches_tracked - initial[f"{name}.num_batches_tracked"]),
                       "mean_delta_rms": float((layer.running_mean - before_mean).square().mean().sqrt()),
                       "variance_ratio_median": float(relative_var.median()),
                       "variance_median": float(layer.running_var.median())})
    return {
        "relative_weight_l2": math.sqrt(sum(v[0] for v in layers.values()) / sum(v[1] for v in layers.values())),
        "relative_weight_l2_by_module": {key: math.sqrt(v[0] / v[1]) if v[1] else 0.
                                         for key, v in layers.items()},
        "batchnorm": bn,
        "frozen_modules_verified": True,
    }


def publish_copy(source, target):
    temp = target.with_suffix(".tmp")
    shutil.copyfile(source, temp)
    temp.replace(target)
    return sha256(target)


def test_evidence(path):
    suites = list(ET.parse(path).getroot().iter("testsuite"))
    tests = sum(int(s.attrib.get("tests", 0)) for s in suites)
    require(tests >= 8 and not any(int(s.attrib.get(k, 0)) for s in suites
                                   for k in ("errors", "failures", "skipped")),
            "Targeted tests missing or unsuccessful")
    require(any("test_professional_real_geometry" in t.attrib.get("name", "")
                for suite in suites for t in suite.iter("testcase")), "Professional data tests missing")
    return {"count": tests, "sha256": sha256(path)}


def preflight(output, plan, cfg, train, validation, packages, fingerprint, tests):
    output.mkdir(exist_ok=False)
    runtime = output / ".runtime"
    initial, digest = load_model(COCO, cfg, baseline=True, runtime_dir=runtime)
    net = configure_model(initial, cfg, cfg["fit"]["freeze_layers"])
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    require(trainable == 1758702, f"Trainable count mismatch: {trainable}")
    data = data_validation(train, validation, cfg)
    disk = lambda: check_disk_space(ROOT, int(plan["minimum_free_disk_gib"] * 2**30
                                              + plan["disk_reserve_mib"] * 2**20))
    reference = full_evaluation(initial, validation, cfg, disk)
    expected = plan["expected_reference"]
    require(all(abs(v - expected[k]) < 1e-12 for k, v in primary(reference).items()),
            f"Reference baseline did not reproduce: {primary(reference)}")
    previous, _ = load_model(PILOT, cfg, runtime_dir=runtime)
    historical = full_evaluation(previous, validation, cfg, disk)
    archived = read_json(ROOT / "reports/finetuning_yolo_syrip/metrics.json")["models"]["finetuned"]
    require(all(historical[field] == archived[field] for field in ("coco_ap", "diagnostics", "by_group", "images")),
            "Historical baseline comparison did not reproduce")
    save_record(output / "reference.json", reference)
    save_record(output / "historical.json", historical)
    pre = {"data": data, "baseline_sha256": digest, "pilot_sha256": sha256(PILOT), "versions": packages,
           "sources": fingerprint, "config": cfg, "protocol": plan, "trainable_parameters": trainable,
           "tests": tests, "baseline": primary(reference), "historical": primary(historical)}
    save_record(output / "preflight.json", pre)
    print(json.dumps({"preflight": "passed", "data": data, "baseline": primary(reference),
                      "historical": primary(historical), "tests": tests["count"]}), flush=True)


@contextmanager
def validation_rng():
    """Keep intermediate inference from perturbing the training streams."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def train_a(output, plan, cfg, train, validation, packages, fingerprints, tests):
    pre = read_json(output / "preflight.json")
    require((pre["config"], pre["protocol"], pre["versions"], pre["sources"], pre["tests"])
            == (cfg, plan, packages, fingerprints, tests), "Preflight evidence no longer matches inputs")
    reference = read_json(output / "reference.json")
    record_path = output / "run.json"
    require(not record_path.exists(), "Refusing to overwrite an experiment")
    minimum = int(plan["minimum_free_disk_gib"] * 2**30 + plan["disk_reserve_mib"] * 2**20)
    started = time.monotonic()
    min_free = shutil.disk_usage(ROOT).free
    fit = cfg["fit"]

    def guard():
        nonlocal min_free
        disk = check_disk_space(ROOT, minimum)
        min_free = min(min_free, disk["free_bytes"])
        if time.monotonic() - started >= fit["seconds"]:
            raise TimeoutError("Configured historical time budget reached")

    guard()
    model, digest = load_model(COCO, cfg, baseline=True, runtime_dir=output / ".runtime")
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    net = configure_model(model, cfg, fit["freeze_layers"])
    initial = {name: tensor.detach().clone() for name, tensor in net.state_dict().items()}
    parameters = [p for p in net.parameters() if p.requires_grad]
    require(sum(p.numel() for p in parameters) == pre["trainable_parameters"], "Trainable parameter drift")
    optimizer = torch.optim.AdamW(parameters, **cfg["optimizer"])
    loader = batch_loader(train, batch_size=cfg["batch_size"], shuffle=True, seed=cfg["seed"])
    require(len(loader) == 72 and len(loader) * fit["epochs"] == fit["max_steps"], "Unexpected batch budget")
    historical_first = json.loads(local_bytes(PILOT.parent / "steps.jsonl").splitlines()[0])
    record = {"status": "running", "experiment": "A", "config": cfg, "protocol": plan, "versions": packages,
              "sources": fingerprints, "source_sha256": digest, "trainable_parameters": pre["trainable_parameters"],
              "updates": 0, "train": len(train), "evaluated": len(validation),
              "selection": {"model": "COCO", "step": 0, "epoch": 0, **primary(reference)},
              "best_finetuned": None, "checkpoints": {}, "milestones": [], "epochs": []}
    save_record(record_path, record)
    positive_anchors = []
    anchor_handle = None
    try:
        record["checkpoints"]["best.pt"] = publish_copy(COCO, output / "best.pt")
        record["milestones"].append({"step": 0, "epoch": 0, "metrics": "reference.json",
                                     "sha256": digest, **primary(reference)})
        save_record(output / "drift_000.json", model_drift(net, initial, fit["freeze_layers"]))
        with (output / "steps.jsonl").open("x", buffering=1) as steps:
            for epoch in range(1, fit["epochs"] + 1):
                net.train()
                for layer in net.model[:fit["freeze_layers"]]:
                    layer.eval()
                lr = epoch_lr(cfg["optimizer"]["lr"], fit["final_lr_factor"], epoch, fit["epochs"])
                for group in optimizer.param_groups:
                    group["lr"] = lr
                epoch_generator_state = loader.generator.get_state()
                losses = []
                for offset, batch in enumerate(loader, 1):
                    guard()
                    step = record["updates"] + 1
                    require(step <= fit["max_steps"], "Update limit exceeded")
                    tick = time.monotonic()
                    if anchor_handle is None:
                        net.criterion = net.init_criterion()
                        anchor_handle = net.criterion.assigner.register_forward_hook(
                            lambda _module, _inputs, result: positive_anchors.append(
                                result[3].sum(dim=1).tolist()))
                    positive_anchors.clear()
                    optimizer.zero_grad(set_to_none=True)
                    loss, terms = forward_loss(net, batch)
                    if step == 1:
                        require(float(loss.detach()) == historical_first["loss"],
                                "First loss differs before LR can affect the model")
                        require(terms.tolist() == list(historical_first["loss_components"].values()),
                                "First component loss differs from historical run")
                    loss.backward()
                    gradients = [p.grad for p in parameters if p.grad is not None]
                    require(len(gradients) == len(parameters) and all(torch.isfinite(g).all() for g in gradients),
                            f"Missing or nonfinite gradients at {step}")
                    require(len(positive_anchors) == 1, "Missing pose assignment telemetry")
                    grad_norm = math.sqrt(sum(float(g.detach().double().square().sum()) for g in gradients))
                    guard()
                    optimizer.step()
                    require(all(torch.isfinite(p).all() for p in parameters), f"Nonfinite weights at {step}")
                    record["updates"] = step
                    losses.append(float(loss.detach()))
                    steps.write(json.dumps({
                        "update": step, "epoch": epoch, "batch": offset, "ids": list(batch["sample_id"]),
                        "lr": optimizer.param_groups[0]["lr"], "loss": losses[-1],
                        "loss_components": dict(zip(COMPONENTS, terms.tolist(), strict=True)),
                        "grad_l2": grad_norm, "positive_anchors_per_image": positive_anchors[0],
                        "seconds": time.monotonic() - tick,
                    }, allow_nan=False) + "\n")
                    epoch_end = offset == len(loader)
                    if not epoch_end and step not in plan["early_updates"]:
                        continue
                    guard()
                    checkpoint = output / f"step_{step:03d}.pt"
                    sha = save_weights(net, checkpoint, cfg, epoch)
                    record["checkpoints"][checkpoint.name] = sha
                    with validation_rng():
                        snapshot = type(model)(str(checkpoint), task="pose")
                        scores = full_evaluation(snapshot, validation, cfg, guard)
                    score_file = f"validation_{step:03d}.json"
                    save_record(output / score_file, scores)
                    drift = model_drift(net, initial, fit["freeze_layers"])
                    save_record(output / f"drift_{step:03d}.json", drift)
                    gates = reference_guards(scores, reference, plan["selection"])
                    milestone = {"step": step, "epoch": epoch, "epoch_end": epoch_end, "metrics": score_file,
                                 "sha256": sha, "checkpoint": checkpoint.name, "lr": lr,
                                 "relative_weight_l2": drift["relative_weight_l2"], "guardrails": gates,
                                 **primary(scores)}
                    record["milestones"].append(milestone)
                    if epoch_end:
                        record["epochs"].append({"epoch": epoch, "loss_mean": float(np.mean(losses)),
                                                 "step": step, **primary(scores)})
                        contender = record["best_finetuned"]
                        if contender is None or milestone["pose_ap"] > contender["pose_ap"]:
                            record["best_finetuned"] = milestone
                            record["checkpoints"]["best_finetuned.pt"] = publish_copy(
                                checkpoint, output / "best_finetuned.pt")
                        if gates["passes"] and milestone["pose_ap"] > record["selection"]["pose_ap"]:
                            record["selection"] = {**milestone, "model": "A"}
                            record["checkpoints"]["best.pt"] = publish_copy(checkpoint, output / "best.pt")
                    record["checkpoints"]["last.pt"] = publish_copy(checkpoint, output / "last.pt")
                    torch.save({"checkpoint": checkpoint.name, "checkpoint_sha256": sha,
                                "optimizer": optimizer.state_dict(), "epoch": epoch, "updates": step,
                                "batch_offset": offset, "scheduler": {"epoch": epoch, "lr": lr,
                                    "initial_lr": cfg["optimizer"]["lr"], "epochs": fit["epochs"],
                                    "final_factor": fit["final_lr_factor"]},
                                "rng": {"torch": torch.get_rng_state(), "python": random.getstate(),
                                        "numpy": np.random.get_state(),
                                        "loader_generator": loader.generator.get_state(),
                                        "loader_epoch_start_generator": epoch_generator_state}},
                               output / "resume_state.tmp")
                    (output / "resume_state.tmp").replace(output / "resume_state.pt")
                    record["checkpoints"]["resume_state.pt"] = sha256(output / "resume_state.pt")
                    save_record(record_path, record)
                    print(json.dumps({"step": step, "epoch": epoch, **primary(scores),
                                      "guardrails": gates["gates"]}), flush=True)
        require(record["updates"] == fit["max_steps"], "Fit did not consume the configured budget")
        require(sha256(COCO) == digest and sha256(PILOT) == plan["historical_best_sha256"],
                "Reference checkpoint changed")
        record["status"] = "complete"
    except (Exception, KeyboardInterrupt) as error:
        record["status"] = "stopped"
        record["error"] = str(error)
        raise
    finally:
        if anchor_handle is not None:
            anchor_handle.remove()
        record["resources"] = {"seconds": time.monotonic() - started,
                               "peak_rss_mib_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                               "minimum_free_bytes": min(min_free, shutil.disk_usage(ROOT).free)}
        save_record(record_path, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "train"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--tests-xml", type=Path, required=True)
    parser.add_argument("--authorize-training", action="store_true")
    args = parser.parse_args()
    if args.action == "train" and not args.authorize_training:
        parser.error("Experiment A requires explicit authorization")
    if not re.fullmatch(r"A[-_][A-Za-z0-9_-]{1,54}", args.run):
        parser.error("Use a unique Experiment A run name")
    packages = versions()
    plan, cfg, sources = experiment_settings()
    check_disk_space(ROOT, int(plan["minimum_free_disk_gib"] * 2**30 + plan["disk_reserve_mib"] * 2**20))
    output = checked_path(EXPERIMENTS, args.run)
    tests = test_evidence(checked_path(ROOT, args.tests_xml))
    fingerprints = {str(path.relative_to(ROOT)): sha256(path) for path in
                    (Path(__file__).resolve(), CONFIG, PLAN, *sources.values(), *[
                        ROOT / name for name in ("scripts/syrip_train.py", "src/data/syrip_finetuning.py",
                            "src/data/syrip_yolo.py", "src/data/syrip_pose_metrics.py", "src/data/syrip_pose_predictor.py")
                    ])}
    train, validation, _ = pilot_views(cfg, partition_manifests=sources)
    if args.action == "preflight":
        EXPERIMENTS.mkdir(exist_ok=True)
        preflight(output, plan, cfg, train, validation, packages, fingerprints, tests)
    else:
        train_a(output, plan, cfg, train, validation, packages, fingerprints, tests)


if __name__ == "__main__":
    main()
