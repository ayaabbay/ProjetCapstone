"""Rotation-canonical posture features and a calibrated, abstaining ensemble (experimental v2).

Why canonicalize: with an overhead camera and anatomically labelled COCO keypoints, the only
geometric cue separating supine from prone is the body's chirality: the side on which the right
shoulder lies relative to the head–pelvis axis. A proper in-plane rotation (det=+1) preserves that
chirality, a mirror reverses it. The encoders below therefore rotate the 12 body points so that
the pelvis→shoulder axis points up, and never mirror. The chirality is valid only if the detector
labels left and right correctly; it cannot be recovered from 2D keypoints when it does not.

Nothing here touches YOLO, the webcam or the published contracts. ``RobustPosture`` exposes the same
call signature as ``posture_runtime.ExperimentalPosture`` (observation → (label, confidence) | None).
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data.common import sha256

TARGETS = ("supine", "prone", "lateral")
BODY = list(range(5, 17))  # shoulders, elbows, wrists, hips, knees, ankles
FACE = list(range(0, 5))
ANCHORS = (5, 6, 11, 12)
PAIRS17 = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))


def _arrays(points, observed, scores=None):
    xy = np.asarray([p if p is not None else (0., 0.) for p in points], dtype=float)
    seen = np.asarray(observed, dtype=bool)
    sc = np.asarray([0. if s is None else s for s in (scores if scores is not None else [0.] * 17)], dtype=float)
    if xy.shape != (17, 2) or seen.shape != (17,) or sc.shape != (17,):
        raise ValueError("Expected 17 COCO points, observation bits and scores")
    return xy, seen, sc


def eligible(xy, seen):
    return bool(seen[list(ANCHORS)].all() and seen[BODY].sum() >= 8 and np.isfinite(xy[seen]).all())


def frame(xy):
    """Centre, scale and proper rotation mapping the pelvis→shoulder axis to image-up (0, -1)."""
    shoulder, hip = xy[[5, 6]].mean(0), xy[[11, 12]].mean(0)
    axis = shoulder - hip
    length = float(np.linalg.norm(axis))
    if length < 2:
        return None
    ux, uy = axis / length
    rotation = np.array([[-uy, ux], [-ux, -uy]])  # det = +1
    return (shoulder + hip) / 2, length, rotation


def canonical_points(xy, seen):
    f = frame(xy)
    if f is None:
        return None
    centre, length, rotation = f
    return np.where(seen[:, None], ((xy - centre) / length) @ rotation.T, 0.)


def geometry(canonical):
    """Chirality and widths in the canonical frame (all rotation invariant)."""
    shoulders, hips = canonical[6] - canonical[5], canonical[12] - canonical[11]
    return np.array([shoulders[0], hips[0], np.linalg.norm(shoulders), np.linalg.norm(hips)])


def encode(points, observed, scores=None, *, kind):
    """Return the feature vector for ``kind`` or None when the evidence is insufficient."""
    xy, seen, sc = _arrays(points, observed, scores)
    if not eligible(xy, seen):
        return None
    if kind == "image":  # previous representation: torso-centred, image-oriented
        shoulder, hip = xy[[5, 6]].mean(0), xy[[11, 12]].mean(0)
        scale = float(np.linalg.norm(shoulder - hip))
        if scale < 2:
            return None
        body = np.where(seen[BODY, None], (xy[BODY] - (shoulder + hip) / 2) / scale, 0.)
        return np.r_[body.reshape(-1), seen[BODY]].astype(np.float32)
    canonical = canonical_points(xy, seen)
    if canonical is None:
        return None
    base = np.r_[canonical[BODY].reshape(-1), seen[BODY]]
    if kind == "canonical":
        return base.astype(np.float32)
    if kind == "canonical_geometry":
        return np.r_[base, geometry(canonical)].astype(np.float32)
    face = canonical[FACE].reshape(-1)
    if kind == "canonical_face":
        return np.r_[base, geometry(canonical), face, seen[FACE], np.clip(sc, 0, 1)].astype(np.float32)
    if kind == "canonical_context":
        # The class cue stays rotation invariant (canonical chirality). The torso's orientation in the
        # image is appended only as reliability context: the detector's left/right labelling of a
        # prone infant degrades when the head points down or sideways in the image.
        axis = xy[[5, 6]].mean(0) - xy[[11, 12]].mean(0)
        angle = np.arctan2(axis[0], -axis[1])
        return np.r_[base, geometry(canonical), face, seen[FACE], np.clip(sc, 0, 1),
                     np.sin(angle), np.cos(angle)].astype(np.float32)
    raise ValueError(f"Unknown encoder {kind}")


SIZES = {"image": 36, "canonical": 36, "canonical_geometry": 40, "canonical_face": 72, "canonical_context": 74}


def mirror_swap(xy, seen, scores):
    """Label-preserving symmetry: horizontal mirror plus anatomical left/right relabelling."""
    xy, seen, scores = xy.copy(), seen.copy(), scores.copy()
    xy[:, 0] = -xy[:, 0]
    for a, b in PAIRS17:
        xy[[a, b]], seen[[a, b]], scores[[a, b]] = xy[[b, a]], seen[[b, a]], scores[[b, a]]
    return xy, seen, scores


def lr_swap(xy, seen, scores):
    """Detector failure mode: left/right labels exchanged without mirroring (flips chirality)."""
    xy, seen, scores = xy.copy(), seen.copy(), scores.copy()
    for a, b in PAIRS17:
        xy[[a, b]], seen[[a, b]], scores[[a, b]] = xy[[b, a]], seen[[b, a]], scores[[b, a]]
    return xy, seen, scores


class Head(nn.Module):
    def __init__(self, inputs, outputs=3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, 64), nn.ReLU(), nn.Dropout(.1),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, outputs))

    def forward(self, x):
        return self.net(x)


class Ensemble:
    """Temperature-scaled mean of member softmaxes with unanimity and TTA-consistency checks."""

    def __init__(self, kind, states, temperature, threshold, *, tta=True):
        self.kind, self.temperature, self.threshold, self.tta = kind, float(temperature), float(threshold), tta
        self.members = []
        for state in states:
            model = Head(SIZES[kind])
            model.load_state_dict(state, strict=True)
            self.members.append(model.eval())

    @torch.inference_mode()
    def member_probabilities(self, vectors):
        x = torch.as_tensor(np.asarray(vectors, np.float32))
        return torch.stack([(m(x) / self.temperature).softmax(-1) for m in self.members]).numpy()

    def decide(self, xy, seen, scores):
        """Return (label or None, mean probability vector or None, reason)."""
        vector = encode(xy, seen, scores, kind=self.kind)
        if vector is None:
            return None, None, "insufficient_keypoints"
        vectors = [vector]
        if self.tta:
            alt = encode(*mirror_swap(xy, seen, scores), kind=self.kind)
            if alt is not None:
                vectors.append(alt)
        member = self.member_probabilities(vectors)  # members × views × classes
        votes = member.argmax(-1)
        mean = member.mean((0, 1))
        if len(set(votes.reshape(-1).tolist())) > 1:
            return None, mean, "ensemble_or_symmetry_disagreement"
        if mean.max() < self.threshold:
            return None, mean, "low_confidence"
        return TARGETS[int(mean.argmax())], mean, "confident"


class RobustPosture:
    """Drop-in candidate for ``ExperimentalPosture``; not wired into the webcam in this branch."""

    SCHEMA = "nannycare.posture.experimental.v2"

    def __init__(self, path, expected_sha256, yolo_sha256):
        path = Path(path)
        if sha256(path) != expected_sha256:
            raise ValueError("Unexpected posture v2 fingerprint")
        record = torch.load(path, map_location="cpu", weights_only=True)
        if record["schema"] != self.SCHEMA or tuple(record["classes"]) != TARGETS or record["yolo_sha256"] != yolo_sha256:
            raise ValueError("Incompatible posture v2 checkpoint")
        self.ensemble = Ensemble(record["feature"], record["members"], record["temperature"], record["threshold"],
                                 tta=record["tta"])

    def __call__(self, observation):
        if observation["detection"] != "single_person_age_unknown" or any(
                observation["joints"][i]["flag"] for i in ANCHORS):
            return None
        joints = observation["joints"]
        xy, seen, sc = _arrays([j["raw_xy"] for j in joints], [j["state"] == "observed" for j in joints],
                               [j.get("score") for j in joints])
        label, probabilities, _ = self.ensemble.decide(xy, seen, sc)
        return None if label is None else (label, float(probabilities.max()))
