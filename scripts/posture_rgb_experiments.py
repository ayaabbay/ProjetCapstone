"""RGB, geometry and fusion posture classifiers on rotation-normalised crops (experimental).

Protocol, fixed before training:
- Data: SMIL v4 renders. Train = sequences 01/02/04 (all orientations, image rotations 0/90/180/270);
  validation = sequence 06; test = sequence 07 (+ legacy v3 sequence 07). Labels are constructed
  synthetic orientations, not human annotations. Real SyRIP crops have no posture label and are only
  used for a label-free rotation-consistency check.
- Models: A = RGB only (body + head crops, shared MobileNetV2 ImageNet backbone, last blocks tuned);
  B = RGB + geometry (geometry vector concatenated to the visual embedding, linear classifier);
  C = two-branch fusion (visual MLP branch + geometry MLP branch + fusion MLP); G = geometry only
  (same 40-d canonical geometry vector). References: frozen v1 checkpoint and the retained v2 ensemble.
- Each of A/B/C/G: 3 seeds. Decision = mean of temperature-scaled softmaxes over members and the
  horizontal-flip view; unanimity required; threshold = smallest value whose validation selective
  error is ≤ 5 %. Temperature and threshold use validation only.
- Selection: validation only — maximise validation coverage subject to validation selective error ≤ 5 %;
  tie-break by lower error. Test metrics are computed after the selection is written.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torchvision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.posture_v2_experiments import Baseline, metrics
from src.data.common import sha256
from src.models.posture_v2 import Ensemble as GeometryEnsemble, TARGETS, encode, mirror_swap

CROPS = ROOT / "runs/finetuning/syrip-posture/posture-rgb-crops"
MODELS = ROOT / "runs/finetuning/syrip-posture/posture-rgb-models"
REPORT = ROOT / "reports/aya_final/posture_rgb"
BACKBONE = ROOT / "weights/mini_rgbd/mobilenet_v2-7ebf99e0.pth"
BACKBONE_SHA = "7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f"
V2 = ROOT / "runs/finetuning/syrip-posture/posture-v2-models-r2/image_ensemble_calibrated.pt"
V2_SHA = "ebcfdd2bc983c861160031a05945f119f94efe2b894d359d2b4d5f9d77b15573"
SEEDS = (21, 22, 23)
EPOCHS = 6
TARGET_RISK = .05
MEAN = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
STD = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ------------------------------------------------------------------ models
class PostureRGB(nn.Module):
    """mode: 'rgb' (A), 'concat' (B), 'fusion' (C), 'geometry' (G)."""

    def __init__(self, mode, geometry_size=40):
        super().__init__()
        self.mode = mode
        if mode != "geometry":
            if sha256(BACKBONE) != BACKBONE_SHA:
                raise ValueError("Unexpected ImageNet backbone")
            net = torchvision.models.mobilenet_v2(weights=None)
            net.load_state_dict(torch.load(BACKBONE, map_location="cpu", weights_only=True))
            self.backbone = net.features
            for i, block in enumerate(self.backbone):
                block.requires_grad_(i >= 14)
        visual = 2 * 1280
        if mode == "rgb":
            self.head = nn.Sequential(nn.Dropout(.2), nn.Linear(visual, 3))
        elif mode == "concat":
            self.head = nn.Sequential(nn.Dropout(.2), nn.Linear(visual + geometry_size, 3))
        elif mode == "fusion":
            self.visual = nn.Sequential(nn.Dropout(.2), nn.Linear(visual, 128), nn.ReLU())
            self.geom = nn.Sequential(nn.Linear(geometry_size, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(192, 64), nn.ReLU(), nn.Dropout(.1), nn.Linear(64, 3))
        elif mode == "geometry":
            self.head = nn.Sequential(nn.Linear(geometry_size, 64), nn.ReLU(), nn.Dropout(.1),
                                      nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 3))
        else:
            raise ValueError(mode)

    def train(self, flag=True):
        super().train(flag)
        if self.mode != "geometry":
            for m in self.backbone.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()  # frozen ImageNet statistics
        return self

    def embed(self, body, head):
        return torch.cat([self.backbone(body).mean((2, 3)), self.backbone(head).mean((2, 3))], 1)

    def forward(self, body, head, geometry):
        if self.mode == "geometry":
            return self.head(geometry)
        v = self.embed(body, head)
        if self.mode == "rgb":
            return self.head(v)
        if self.mode == "concat":
            return self.head(torch.cat([v, geometry], 1))
        return self.head(torch.cat([self.visual(v), self.geom(geometry)], 1))


# ------------------------------------------------------------------ data
def load():
    meta = json.loads((CROPS / "meta.json").read_text())["records"]
    z = np.load(CROPS / "crops.npz")
    return meta, z["body"], z["head"]


def to_tensor(images):
    x = torch.from_numpy(np.ascontiguousarray(images[..., ::-1])).float().permute(0, 3, 1, 2) / 255.
    return (x - MEAN) / STD


def geometry_of(rec, flip=False):
    xy, seen, scores = np.asarray(rec["xy"]), np.asarray(rec["seen"], bool), np.asarray(rec["scores"])
    if flip:
        xy, seen, scores = mirror_swap(xy, seen, scores)
    return encode(xy, seen, scores, kind="canonical_geometry")


def augment(body, head, rng):
    """Photometric jitter, small crop rotation, colour shifts and a random 'blanket' on the body crop."""
    out = []
    for img, is_body in ((body, True), (head, False)):
        img = img.astype(np.float32)
        img = (img - 128) * rng.uniform(.75, 1.3) + 128
        img = img * rng.uniform(.45, 1.4)
        img = img + rng.normal(0, 12, 3)
        if rng.random() < .2:
            img = np.repeat(img.mean(-1, keepdims=True), 3, -1)
        h, w = img.shape[:2]
        import cv2
        m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-12, 12), rng.uniform(.9, 1.1))
        img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if is_body and rng.random() < .4:
            bw, bh = int(w * rng.uniform(.3, .7)), int(h * rng.uniform(.15, .4))
            x0, y0 = int(rng.integers(0, w - bw)), int(rng.integers(int(h * .3), h - bh))
            img[y0:y0 + bh, x0:x0 + bw] = rng.integers(60, 240, 3)
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return out


class Normaliser:
    def __init__(self, vectors):
        self.mean, self.std = vectors.mean(0), vectors.std(0) + 1e-6

    def __call__(self, v):
        return ((v - self.mean) / self.std).astype(np.float32)


def train(mode, seed, idx, meta, body, head, norm):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = PostureRGB(mode).to(DEVICE)
    y_all = np.array([TARGETS.index(meta[i]["target"]) for i in idx])
    weights = torch.tensor(len(y_all) / (3 * np.maximum(1, np.bincount(y_all, minlength=3))), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=.05)
    backbone = [p for n, p in model.named_parameters() if n.startswith("backbone") and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if not n.startswith("backbone")]
    opt = torch.optim.AdamW([{"params": backbone, "lr": 2e-4}, {"params": rest, "lr": 1e-3}], weight_decay=1e-4)
    epochs = EPOCHS if mode != "geometry" else 60
    steps = epochs * int(np.ceil(len(idx) / 32))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[2e-4, 1e-3], total_steps=steps)
    for _ in range(epochs):
        model.train()
        order = rng.permutation(idx)
        for start in range(0, len(order), 32):
            batch = order[start:start + 32]
            bs, hs, gs, ys = [], [], [], []
            for i in batch:
                flip = rng.random() < .5
                b, h = body[i], head[i]
                if mode != "geometry":
                    b, h = augment(b, h, rng)
                    if flip:
                        b, h = b[:, ::-1], h[:, ::-1]
                g = geometry_of(meta[i], flip)
                if g is None:
                    g = np.asarray(meta[i]["geometry"], np.float32)
                bs.append(b), hs.append(h), gs.append(norm(g)), ys.append(TARGETS.index(meta[i]["target"]))
            opt.zero_grad(set_to_none=True)
            gt = torch.tensor(np.stack(gs), device=DEVICE)
            if mode == "geometry":
                logits = model(None, None, gt)
            else:
                logits = model(to_tensor(np.stack(bs)).to(DEVICE), to_tensor(np.stack(hs)).to(DEVICE), gt)
            loss_fn(logits, torch.tensor(ys, device=DEVICE)).backward()
            opt.step()
            sched.step()
    return {k: v.detach().cpu().clone() for k, v in model.eval().state_dict().items()}


@torch.inference_mode()
def logits_for(mode, states, idx, meta, body, head, norm, transform=None):
    """members × 2 views (original, horizontal flip) × N × 3 logits."""
    out = []
    models = []
    for state in states:
        m = PostureRGB(mode)
        m.load_state_dict(state)
        models.append(m.to(DEVICE).eval())
    for flip in (False, True):
        per_member = [[] for _ in models]
        for start in range(0, len(idx), 128):
            batch = idx[start:start + 128]
            b, h = body[batch], head[batch]
            if transform is not None:
                b, h = transform(b, h)
            if flip:
                b, h = b[:, :, ::-1], h[:, :, ::-1]
            g = np.stack([norm(g if (g := geometry_of(meta[i], flip)) is not None else np.asarray(meta[i]["geometry"]))
                          for i in batch])
            bt, ht = to_tensor(b).to(DEVICE), to_tensor(h).to(DEVICE)
            gt = torch.tensor(g, device=DEVICE)
            for k, m in enumerate(models):
                per_member[k].append(m(bt, ht, gt).float().cpu().numpy())
        out.append([np.concatenate(p) for p in per_member])
    return np.transpose(np.asarray(out), (1, 0, 2, 3))


def decide(logits, temperature, threshold):
    z = logits / temperature
    p = np.exp(z - z.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    votes = p.argmax(-1)  # members × views × N
    mean = p.mean((0, 1))
    unanimous = (votes == votes[0, 0]).all((0, 1))
    labels = [TARGETS[int(mean[i].argmax())] if unanimous[i] and mean[i].max() >= threshold else None
              for i in range(mean.shape[0])]
    return labels, mean.max(-1)


def calibrate(logits, targets):
    best = None
    for t in np.round(np.arange(.5, 5.01, .1), 2):
        z = logits / t
        p = np.exp(z - z.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
        nll = -np.log(p.mean((0, 1))[np.arange(len(targets)), targets] + 1e-12).mean()
        if best is None or nll < best[0]:
            best = (float(nll), float(t))
    labels, conf = decide(logits, best[1], 0.)
    decided = [(c, TARGETS.index(l) != t) for l, c, t in zip(labels, conf, targets) if l is not None]
    threshold = .99
    for th in np.round(np.arange(.34, .991, .01), 2):
        kept = [w for c, w in decided if c >= th]
        if kept and sum(kept) / len(kept) <= TARGET_RISK:
            threshold = float(th)
            break
    return best[1], threshold, best[0]


def curve(logits, targets, temperature):
    labels, conf = decide(logits, temperature, 0.)
    n = len(targets)
    rows = []
    for th in (.4, .5, .6, .7, .8, .9, .95, .99):
        kept = [(TARGETS.index(l) != t) for l, c, t in zip(labels, conf, targets) if l is not None and c >= th]
        rows.append({"threshold": th, "coverage": len(kept) / n, "selective_error": (sum(kept) / len(kept)) if kept else None})
    return rows


# ------------------------------------------------------------------ perturbations (crop level)
def brightness(gain):
    return lambda b, h: (np.clip(b.astype(np.float32) * gain, 0, 255).astype(np.uint8),
                         np.clip(h.astype(np.float32) * gain, 0, 255).astype(np.uint8))


def blanket(b, h):
    b = b.copy()
    n, size = b.shape[0], b.shape[1]
    rng = np.random.default_rng(5)
    for i in range(n):  # covers the torso/pelvis area under the shoulders
        bw, bh = int(size * rng.uniform(.4, .7)), int(size * rng.uniform(.2, .35))
        x0 = int(size / 2 - bw / 2 + rng.integers(-8, 9))
        y0 = int(size * .45 + rng.integers(-6, 7))
        b[i, y0:y0 + bh, x0:x0 + bw] = rng.integers(60, 240, 3)
    return b, h


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if MODELS.exists() or REPORT.exists():
        raise ValueError("Refusing to overwrite an existing RGB run")
    torch.manual_seed(0)
    meta, body, head = load()
    pick = lambda f: np.array([i for i, r in enumerate(meta) if f(r)], dtype=int)
    train_idx = pick(lambda r: r["dataset"] == "v4" and not r["upright_render"])
    val_idx = pick(lambda r: r["dataset"] == "v4" and r["upright_render"] and r["sequence"] == "06")
    test_idx = pick(lambda r: r["dataset"] == "v4" and r["upright_render"] and r["sequence"] == "07")
    legacy_idx = pick(lambda r: r["dataset"] == "v3" and r["sequence"] == "07")
    real_idx = pick(lambda r: r["dataset"] == "syrip_real_unlabeled")
    if {meta[i]["sequence"] for i in train_idx} != {"01", "02", "04"}:
        raise ValueError("Training must use sequences 01/02/04 only")
    norm = Normaliser(np.stack([np.asarray(meta[i]["geometry"]) for i in train_idx]))
    MODELS.mkdir(parents=True)
    REPORT.mkdir(parents=True)
    log = {"protocol": __doc__, "device": str(DEVICE), "counts": {"train": len(train_idx), "validation": len(val_idx),
           "test": len(test_idx), "legacy_v3_test": len(legacy_idx), "real_unlabeled": len(real_idx)}}
    states, timing = {}, {}
    for mode in ("geometry", "rgb", "concat", "fusion"):
        started = time.time()
        states[mode] = [train(mode, s, train_idx, meta, body, head, norm) for s in SEEDS]
        timing[mode] = time.time() - started
        print(mode, "trained", round(timing[mode]), "s", flush=True)
    log["training_seconds"] = timing
    targets = lambda idx: np.array([TARGETS.index(meta[i]["target"]) for i in idx])
    # ---- validation-only calibration and selection, written before any test metric
    calibration, val_logits = {}, {}
    for mode in states:
        val_logits[mode] = logits_for(mode, states[mode], val_idx, meta, body, head, norm)
        t, th, nll = calibrate(val_logits[mode], targets(val_idx))
        labels, conf = decide(val_logits[mode], t, th)
        m = metrics([(tt, l, c) for tt, l, c in zip(targets(val_idx), labels, conf)])
        calibration[mode] = {"temperature": t, "threshold": th, "validation_nll": nll, "validation": m,
                             "validation_curve": curve(val_logits[mode], targets(val_idx), t)}
        torch.save({"schema": "nannycare.posture.rgb.experimental.v1", "mode": mode, "classes": list(TARGETS),
                    "members": states[mode], "temperature": t, "threshold": th,
                    "geometry_mean": norm.mean.tolist(), "geometry_std": norm.std.tolist(),
                    "crop": {"body_px": 112, "head_px": 64, "frame": "shoulder/hip midpoints, hip→shoulder up"},
                    "backbone_sha256": BACKBONE_SHA}, MODELS / f"{mode}.pt")
        calibration[mode]["checkpoint_sha256"] = sha256(MODELS / f"{mode}.pt")
    feasible = [m for m in calibration if calibration[m]["validation"]["coverage"] > 0
                and (calibration[m]["validation"]["selective_accuracy"] or 0) >= 1 - TARGET_RISK]
    selected = max(feasible, key=lambda m: (calibration[m]["validation"]["coverage"],
                                            calibration[m]["validation"]["selective_accuracy"])) if feasible else None
    selection = {"rule": "validation only: max coverage with selective error ≤ 5 %, tie → lower error",
                 "feasible": feasible, "selected": selected,
                 "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "test_metrics_computed_before": False}
    (REPORT / "selection.json").write_text(json.dumps(selection, indent=1))
    log["calibration"], log["selection"] = calibration, selection
    # ---- test, robustness and label-free real checks
    v1, v2 = Baseline(), None
    if sha256(V2) == V2_SHA:
        rec = torch.load(V2, map_location="cpu", weights_only=True)
        v2 = GeometryEnsemble(rec["feature"], rec["members"], rec["temperature"], rec["threshold"], tta=rec["tta"])

    def reference(decider, idx):
        out = []
        for i in idx:
            r = meta[i]
            label, p, _ = decider.decide(np.asarray(r["xy"]), np.asarray(r["seen"], bool), np.asarray(r["scores"]))
            out.append((TARGETS.index(r["target"]), label, None if p is None else float(np.max(p))))
        return out

    subsets = {
        "all_rotations": lambda i: True, "original_0": lambda i: meta[i]["rotation"] == 0,
        "rot_90": lambda i: meta[i]["rotation"] == 90, "rot_180": lambda i: meta[i]["rotation"] == 180,
        "rot_270": lambda i: meta[i]["rotation"] == 270, "diagonal": lambda i: meta[i]["rotation"] % 90 == 45,
        "occluded_render": lambda i: bool(meta[i]["occluded"]), "clean_render": lambda i: not meta[i]["occluded"],
        "head_deviation_lt_25": lambda i: (meta[i]["head_deviation_deg"] or 0) < 25,
        "head_deviation_ge_25": lambda i: (meta[i]["head_deviation_deg"] or 0) >= 25,
    }
    results = {}
    for split, idx in (("test", test_idx), ("legacy_v3_test", legacy_idx)):
        tg = targets(idx)
        for mode in states:
            c = calibration[mode]
            lg = logits_for(mode, states[mode], idx, meta, body, head, norm)
            labels, conf = decide(lg, c["temperature"], c["threshold"])
            pairs = list(zip(tg, labels, conf))
            entry = {name: metrics([p for k, p in zip(idx, pairs) if f(k)]) for name, f in subsets.items()
                     if any(f(k) for k in idx)}
            if split == "test":
                entry["test_curve"] = curve(lg, tg, c["temperature"])
                for name, tr in (("brightness_x0.45", brightness(.45)), ("brightness_x1.6", brightness(1.6)),
                                 ("synthetic_blanket", blanket)):
                    lp = logits_for(mode, states[mode], idx, meta, body, head, norm, transform=tr)
                    lab, cf = decide(lp, c["temperature"], c["threshold"])
                    entry[name] = metrics(list(zip(tg, lab, cf)))
            results.setdefault(split, {})[mode] = entry
        for name, decider in (("v1_baseline", v1), ("v2_retained", v2)):
            if decider is None:
                continue
            pairs = reference(decider, idx)
            results[split][name] = {n: metrics([p for k, p in zip(idx, pairs) if f(k)]) for n, f in subsets.items()
                                    if any(f(k) for k in idx)}
    # real SyRIP: same image under 0/90/180/270 image rotation
    real = {}
    for mode in states:
        c = calibration[mode]
        lg = logits_for(mode, states[mode], real_idx, meta, body, head, norm)
        labels, _ = decide(lg, c["temperature"], c["threshold"])
        by = {}
        for i, l in zip(real_idx, labels):
            by.setdefault(meta[i]["image"], {})[meta[i]["rotation"]] = l
        pairs = agree = contra = sp = 0
        dist = {k: 0 for k in (*TARGETS, "unknown")}
        for p in by.values():
            dist[p.get(0) or "unknown"] += 1
            emitted = {v for v in p.values() if v}
            contra += len(emitted) > 1
            sp += {"supine", "prone"} <= emitted
            for rot in (90, 180, 270):
                if p.get(0) and p.get(rot):
                    pairs += 1
                    agree += p[0] == p[rot]
        real[mode] = {"images": len(by), "distribution_at_0": dist, "pairs_both_emitted": pairs,
                      "pair_agreement": agree / pairs if pairs else None, "contradictory_images": contra,
                      "supine_and_prone_images": sp}
    log["results"], log["real_label_free"] = results, real
    (REPORT / "results.json").write_text(json.dumps(log, indent=1, allow_nan=False, default=float))
    print(json.dumps(selection), flush=True)


if __name__ == "__main__":
    main()
