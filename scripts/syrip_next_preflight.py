"""CPU feasibility checks for top-down SyRIP pose and domain adaptation."""

import importlib.util
from pathlib import Path
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from scripts.mini_pose_diagnose import foreground
from scripts.mini_pose_prepare_transfer import SYRIP_AUDIT
from scripts.mini_pose_train import guard, load_checkpoint, loader, partition, rss_mib, save_checkpoint, save_json
from scripts.syrip_transfer import check_frozen, frozen, initialize_model, inputs, state_for
from src.data.common import checked_path, sha256
from src.data.mini_pose import read_frame
from src.data.syrip_finetuning import load_model, predict, settings
from src.data.syrip_topdown import TopDownView, crop_rgb, crop_tensor, load_syrip, pick_detection
from src.models.mini_pose import decode
from src.models.syrip_domain import DomainPose, joint_losses

OUTPUT = ROOT / "runs/finetuning/syrip-next-preflight"
FIDIP = ROOT / "weights/fidip-local"


def mini_crop(row):
    frame, xy = read_frame(row)
    mask = foreground(row)
    if not mask.any():
        raise ValueError(f"Invalid verified MINI foreground: {row['sample_id']}")
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return frame, (x, y, x + w, y + h), xy


def component_audit():
    git = lambda *args: subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(FIDIP / "official"), *args], text=True).strip()
    source = git("rev-parse", "HEAD")
    if source != "a76b4f418107b8d3548d9779e94702e2508fbef1" or git("status", "--porcelain"):
        raise ValueError("FiDIP checkout differs from pinned upstream source")
    for row in (FIDIP / "checkpoints/SHA256SUMS").read_text().splitlines():
        digest, name = row.split()
        if sha256(checked_path(FIDIP / "checkpoints", name)) != digest:
            raise ValueError(f"Changed reference weight: {name}")
    import yaml
    file = FIDIP / "official/experiments/coco/mobilenet/mobile_224x224_adam_lr1e-3_infant.yaml"
    cfg = yaml.safe_load(file.read_text())
    return {"commit": source, "train_pre_epoch": cfg["TRAIN"]["PRE_EPOCH"], "train_lambda": cfg["TRAIN"]["LAMBDA"],
            "uses_cuda": True, "pose_model_input_wh": cfg["MODEL"]["IMAGE_SIZE"],
            "pose_model_heatmap_wh": cfg["MODEL"]["HEATMAP_SIZE"],
            "adaptation_upstream": "Detached features for discriminator; separate pose update subtracts domain loss.",
            "local_adaptation": "Single GRL on shared features; positive domain weight outside cross-entropy."}


def fidip_pose():
    """Load only the pinned local model for mechanical and latency checks."""
    spec = importlib.util.spec_from_file_location("upstream_fidip_smoke", FIDIP / "model_smoke.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    sys.path[:0] = [str(adapter.DEPS), str(adapter.CLONE / "lib")]
    import yaml
    from models.adaptive_pose_mobile import PoseMobileNet
    config = adapter.Config(yaml.safe_load((adapter.CLONE / "experiments/coco/mobilenet/"
                                           "mobile_224x224_adam_lr1e-3_infant.yaml").read_text()))
    model = PoseMobileNet(config).eval()
    digest = (FIDIP / "checkpoints/SHA256SUMS").read_text().split()[0]
    adapter.load_state(model, FIDIP / "checkpoints/mobile_fidip.pth", digest)
    return model


@torch.inference_mode()
def estimate(model, frame, box, size, expansion, official=False):
    tensor, inverse = crop_tensor(frame, box, size, expansion)
    if official:
        heatmaps = model(tensor[None])[1].clamp_min(1e-30).log()
    else:
        heatmaps = model(tensor[None])
    if heatmaps.shape != (1, 17, size[0] // 4, size[1] // 4):
        raise ValueError("Unexpected crop-head heatmap shape")
    xy = decode(heatmaps, size, inverse[None])[0].numpy()
    if not np.isfinite(xy).all():
        raise ValueError("Nonfinite crop-head coordinates")
    return xy


def combined(detector, estimator, frame, detector_cfg, size, expansion, official=False):
    _, detections = predict(detector, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), detector_cfg)
    h, w = frame.shape[:2]
    top = pick_detection(detections, w, h, detector_cfg["evaluation"]["diagnostic_confidence"])
    if top is None:
        return None, None
    return top["xyxy"], estimate(estimator, frame, top["xyxy"], size, expansion, official)


def topdown_probe(cfg, metadata, rows, check):
    val = [r for r in rows if r["corrected_role"] == "validation"]
    pose = initialize_model().eval()
    existing_pose = ROOT / "runs/finetuning/syrip-transfer-v1-B/best.pt"
    previous = ROOT / "runs/finetuning/syrip-transfer-v1-comparison/comparison.json"
    from scripts.mini_pose_train import read_json
    if sha256(existing_pose) != read_json(previous)["checkpoints"]["B"]["best.pt"]["sha256"]:
        raise ValueError("The retained full-frame B was modified")
    pose.load_state_dict(load_checkpoint(existing_pose)["model"])
    settings_yolo = settings()
    detection_checkpoint = checked_path(ROOT, metadata["yolo_reference_path"])
    if sha256(detection_checkpoint) != metadata["yolo_reference_sha256"]:
        raise ValueError("Historical YOLO reference changed")
    detector, _ = load_model(detection_checkpoint, settings_yolo, runtime_dir=OUTPUT / ".runtime")
    official = fidip_pose()
    configurations = (("MobileNetV2_full_frame_weights", pose, cfg["size_hw"], False),
                      ("FiDIP_Pose_MobileNet", official, (224, 224), True))
    notes = {}
    raw = []
    scale = []
    min_max_error = []
    near_edges = missing_at_crop = 0
    for index, row in enumerate(val):
        check()
        frame, box, xy, visibility = load_syrip(row, SYRIP_AUDIT)
        crop = crop_rgb(frame, box, cfg["size_hw"], cfg["expansion"])
        known = visibility > 0
        homogeneous = np.c_[xy[known], np.ones(known.sum())]
        transformed = homogeneous @ crop.affine.T
        reconstructed = transformed @ np.linalg.inv(crop.affine).T
        min_max_error.append(float(np.max(np.abs(reconstructed[:, :2] - xy[known]))))
        h, w = cfg["size_hw"]
        x, y = transformed[:, 0], transformed[:, 1]
        outside = (x < 0) | (y < 0) | (x >= w) | (y >= h)
        near_edges += int(((x < 4) | (y < 4) | (x >= w-4) | (y >= h-4)).sum())
        missing_at_crop += int(outside.sum())
        full_scale = min(w / frame.shape[1], h / frame.shape[0])
        scale.append([float((box[2]-box[0]) * full_scale), float((box[2]-box[0]) * crop.affine[0, 0]),
                      float(crop.affine[0, 0] / full_scale)])
        if index % 4 == 0:
            raw.append((frame, box))
    for label, model, size, is_official in configurations:
        times = []
        covered = 0
        for frame, box in raw:
            check()
            # Both annotated and predicted geometry paths are exercised. No pose scores are computed.
            estimate(model, frame, box, size, cfg["expansion"], is_official)
        for index, (frame, _) in enumerate(raw * 5):
            check()
            start = monotonic()
            predicted, _ = combined(detector, model, frame, settings_yolo, size, cfg["expansion"], is_official)
            if index >= len(raw):
                times.append((monotonic() - start) * 1000)
                covered += predicted is not None
        notes[label] = {"input_hw": list(size), "hybrid_p50_p95_ms": np.quantile(times, (.5, .95)).tolist(),
                        "detections_on_probe": int(covered), "probe_frames": len(times), "unique_frames": len(raw)}
    yolo_times = []
    for index, (frame, _) in enumerate(raw * 5):
        check()
        start = monotonic()
        predict(detector, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), settings_yolo)
        if index >= len(raw):
            yolo_times.append((monotonic() - start) * 1000)
    for blank in (np.zeros((480, 640, 3), dtype=np.uint8), np.full((480, 640, 3), 127, dtype=np.uint8)):
        check()
        if combined(detector, pose, blank, settings_yolo, cfg["size_hw"], cfg["expansion"]) != (None, None):
            raise ValueError("The fixed detector returned a person on a blank technical negative")
    if pick_detection([], 640, 480, .25) is not None:
        raise ValueError("Failed to abstain without candidates")
    return {"hybrids": notes, "max_roundtrip_error_px": max(min_max_error),
            "yolo_only_p50_p95_ms_same_scope": np.quantile(yolo_times, (.5, .95)).tolist(),
            "near_crop_edge_4px": near_edges, "annotated_outside_crop": missing_at_crop,
            "median_full_width_crop_width_resolution_ratio": np.median(scale, axis=0).tolist(),
            "synthetic_blank_negative_probes": 2,
            "negative_real_coverage": "unmeasured, acquire independently qualified negative examples",
            "current_pose_weights_scope": "mechanical-only; full-frame and official weights are not an independent crop benchmark"}


def domain_probe(cfg, rows, check):
    before = monotonic()
    view = TopDownView(rows, cfg, SYRIP_AUDIT, "train", augment=True)
    batch = next(iter(loader(view, 2, cfg["seed"])))
    mini_rows = partition("train", cfg)
    frame, box, _ = mini_crop(mini_rows[0])
    auxiliary, _ = crop_tensor(frame, box, cfg["size_hw"], cfg["expansion"])
    images = torch.cat((batch["image"], auxiliary[None]))
    targets = torch.cat((batch["points"], torch.zeros_like(batch["points"][:1])))
    mask = torch.cat((batch["mask"], torch.zeros_like(batch["mask"][:1])))
    allowed = torch.tensor([True, True, False])
    labels = torch.tensor([0, 0, 1])
    torch.manual_seed(cfg["seed"])
    model = DomainPose()
    if model.load_state_dict(state_for("A"), strict=False).missing_keys != [
            "domain.0.weight", "domain.0.bias", "domain.2.weight", "domain.2.bias"]:
        raise ValueError("Unexpected pose/domain weights")
    model.stage(14)
    stable = frozen(model, 14)
    backbone = list(model.backbone[-1].parameters())[0]
    domain_weight = list(model.domain.parameters())[0]
    route_gradients = {}
    predictions = {}
    for route in ("plain", "reverse"):
        check()
        heatmap, logits = model.forward_domain(images, route)
        predictions[route] = (heatmap.detach(), logits.detach())
        _, _, loss_domain = joint_losses(heatmap, logits, targets, mask, allowed, labels, cfg, .1)
        route_gradients[route] = torch.autograd.grad(loss_domain, (backbone, domain_weight))
    torch.testing.assert_close(route_gradients["plain"][0], -route_gradients["reverse"][0], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(route_gradients["plain"][1], route_gradients["reverse"][1], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(predictions["plain"], predictions["reverse"], atol=0, rtol=0)
    heatmap, logits = model.forward_domain(images)
    total, pose, domain = joint_losses(heatmap, logits, targets, mask, allowed, labels, cfg, .1)
    supervision = torch.autograd.grad(pose, heatmap, retain_graph=True)[0]
    assert supervision[0].count_nonzero() and not supervision[-1].count_nonzero()
    aux = torch.zeros_like(allowed)
    zero_pose = joint_losses(heatmap, logits, targets, torch.zeros_like(mask), aux, labels, cfg, .1)[1]
    assert not torch.autograd.grad(zero_pose, heatmap, retain_graph=True)[0].count_nonzero()
    grads = torch.autograd.grad(total, [p for p in model.parameters() if p.requires_grad])
    if not all(g.isfinite().all() for g in grads):
        raise ValueError("Nonfinite gradients in the domain-adaptation probe")
    check_frozen(model, stable)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    with torch.no_grad():
        inference_reference = model.forward_domain(images)
    checkpoint = OUTPUT / "domain-technical-resume.pt"
    if not checkpoint.exists():
        save_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": opt.state_dict(),
                                     "rng": torch.get_rng_state(), "updates": 0})
    restored = load_checkpoint(checkpoint)
    assert all(torch.equal(value, restored["model"][name]) for name, value in model.state_dict().items())
    model.load_state_dict(restored["model"], strict=True)
    opt.load_state_dict(restored["optimizer"])
    torch.set_rng_state(restored["rng"])
    with torch.no_grad():
        torch.testing.assert_close(model.forward_domain(images), inference_reference, rtol=0, atol=0)
    return {"real_and_synthetic_batch": list(images.shape), "pose": list(heatmap.shape), "domain": list(logits.shape),
            "backbone_gradient_sign_reversed": True, "discriminator_gradient_unchanged": True,
            "exclusive_domain_pose_gradient_nonzero": int(supervision[-1].count_nonzero()),
            "all_domain_only_pose_gradient_zero": True, "finite_gradients": True, "frozen_backbone_and_bn": True,
            "checkpoint_loaded_and_reproducible": True, "optimizer_updates": 0,
            "seconds": monotonic()-before, "peak_rss_mib": rss_mib(),
            "losses": {"real_pose": float(pose.detach()), "domain": float(domain.detach())}}


def artefact_features(frame, box, cfg):
    h, w = frame.shape[:2]
    cut = crop_rgb(frame, box, cfg["size_hw"], cfg["expansion"])
    small = cv2.cvtColor(cut.image, cv2.COLOR_RGB2GRAY).astype(float)
    vertical = np.abs(np.diff(small, axis=0))
    horizontal = np.abs(np.diff(small, axis=1))
    border = np.concatenate([vertical[:4].ravel(), vertical[-4:].ravel(),
                             horizontal[:, :4].ravel(), horizontal[:, -4:].ravel()])
    energy = (vertical.mean() + horizontal.mean()) * .5
    hf = (vertical[7::8].mean() + horizontal[:, 7::8].mean()) * .5 / max(.001, energy)
    inverse = np.linalg.inv(cut.affine)
    corners = np.array([[0, 0, 1], [cfg["size_hw"][1]-1, cfg["size_hw"][0]-1, 1]]) @ inverse.T
    a, b = corners[:, :2]
    valid = np.maximum(0, np.minimum([w, h], b) - np.maximum(0, a)).prod()
    padded = 1 - valid / ((b-a).prod())
    return [np.log(h), np.log(w), w / h], [padded, np.mean(border == 0), float(border.mean()), float(hf)]


def classification_auc(train_x, train_y, test_x, test_y):
    mean = train_x.mean(0)
    std = train_x.std(0).clip(1e-6)
    x = np.c_[(train_x-mean)/std, np.ones(len(train_x))]
    test = np.c_[(test_x-mean)/std, np.ones(len(test_x))]
    def objective(w):
        z = x @ w
        return np.mean(np.logaddexp(0, z) - train_y*z) + .01*np.square(w).sum(), x.T @ (expit(z)-train_y)/len(x) + .02*w
    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError("Shortcut probe optimization did not converge")
    positive = test_y == 1
    n = int(positive.sum())
    return float((rankdata(test @ fit.x)[positive].sum() - n*(n+1)/2) / (n*(len(test)-n)))


def shortcut_probe(cfg, rows, check):
    real = [r for r in rows if r["corrected_role"] == "train"]
    groups = sorted({r["scene_group"] for r in real})
    held_real = set(groups[::4])
    mini = partition("train", cfg)
    training_mini = [r for r in mini if r["sequence"] != "08"]
    held_mini = [r for r in mini if r["sequence"] == "08"]
    parts = {False: [], True: []}
    for row in real:
        check()
        frame, box, _, _ = load_syrip(row, SYRIP_AUDIT)
        parts[row["scene_group"] in held_real].append((*artefact_features(frame, box, cfg), 0))
    for held, rows in ((False, training_mini), (True, held_mini)):
        n = len(parts[held])
        for index in np.linspace(0, len(rows)-1, n, dtype=int):
            check()
            frame, box, _ = mini_crop(rows[index])
            parts[held].append((*artefact_features(frame, box, cfg), 1))
    def columns(values, n):
        return np.asarray([row[n] for row in values])
    scores = {name: classification_auc(columns(parts[False], i), columns(parts[False], 2),
                                        columns(parts[True], i), columns(parts[True], 2))
              for i, name in enumerate(("native_shape_auc", "shared_crop_border_block_artifacts_auc"))}
    return {**scores, "held_mini_sequence": "08", "held_real_training_groups": len(held_real),
            "samples": {str(k): len(v) for k, v in parts.items()},
            "limit": .70, "pass": scores["shared_crop_border_block_artifacts_auc"] < .70,
            "validation_images_used_to_fit_probe": 0, "neural_domain_training": False}


if __name__ == "__main__":
    cfg, metadata, rows = inputs()
    cfg["expansion"] = 1.25
    OUTPUT.mkdir(exist_ok=True)
    begin = monotonic()
    check = lambda: guard(cfg, begin, 0, cfg["max_seconds"])
    results = {}
    for name, probe in (("fidip", component_audit), ("domain", lambda: domain_probe(cfg, rows, check)),
                        ("topdown", lambda: topdown_probe(cfg, metadata, rows, check)),
                        ("shortcut", lambda: shortcut_probe(cfg, rows, check))):
        check()
        results[name] = probe()
        print(name, results[name], flush=True)
        save_json(OUTPUT / "technical.json", {**results, "peak_rss_mib": rss_mib(), "seconds": monotonic() - begin})
