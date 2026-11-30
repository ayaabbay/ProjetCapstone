"""Posture candidate inputs and heads. This module does not load any weights on import."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

from src.data.common import sha256
from .operational_pose import EDGES


TARGETS = ("supine", "prone", "lateral")


class PostureStabilizer:
    """Publish only consecutive, qualified observations of a single tracked subject."""

    def __init__(self, persistence=.55, max_gap=.35, minimum_score=.70):
        self.persistence = persistence
        self.max_gap = max_gap
        self.minimum_score = minimum_score
        self.reset()

    def reset(self):
        self.subject = self.last_time = self.start = self.candidate = self.label = None

    def update(self, timestamp, subject, candidate=None, *, observed_fraction, adequate):
        if (subject != self.subject or self.last_time is None
                or timestamp <= self.last_time or timestamp-self.last_time > self.max_gap):
            self.reset()
        self.subject, self.last_time = subject, timestamp
        label, confidence = candidate if candidate is not None else (None, None)
        events = []
        stable_label = "unknown"
        reason = "classifier_unavailable" if candidate is None else "low_evidence"
        if subject is None or not adequate or label not in TARGETS or confidence is None or not self.minimum_score <= confidence <= 1:
            self.candidate = self.start = self.label = None
        else:
            if label != self.candidate:
                self.candidate, self.start = label, timestamp
            if timestamp-self.start >= self.persistence:
                if label != self.label:
                    events.append({"type": "posture_observed" if self.label is None else "posture_changed",
                                   "timestamp_s": timestamp, "previous": self.label, "current": label})
                    self.label = label
                stable_label, reason = label, "stable_observation"
            else:
                reason = "awaiting_persistence"
        available = stable_label != "unknown"
        return {"posture": stable_label, "posture_confidence": float(confidence) if available else None,
                "posture_duration": timestamp-self.start if available else None,
                "posture_available": available, "posture_events": events,
                "posture_quality": {"reason": reason, "observed_fraction": observed_fraction}}


ANGLES = ("left_elbow","right_elbow","left_knee","right_knee","left_hip","right_hip")


def anatomy(pose):
    data = pose["features"]
    torso = data["torso_scale_px"]
    points = [j["xy"] if j["state"]=="observed" else None for j in pose["joints"]]
    anchor = np.mean(np.asarray([p for p in points if p is not None],float),axis=0) if any(p is not None for p in points) else None
    result = []
    for p in points:
        result.extend(((np.asarray(p)-anchor)/torso).tolist()+[1.] if p is not None and torso else [0.,0.,0.])
    def scalar(value, divisor=1):
        return [value/divisor,1.] if value is not None else [0.,0.]
    for k in ANGLES:
        result.extend(scalar(data["angles_deg"].get(k),180))
    for a,b in EDGES:
        key = f'{pose["joints"][a]["name"]}__{pose["joints"][b]["name"]}'
        result.extend(scalar(data["distances_torso"].get(key)))
    for key in ("shoulders","hips","torso"):
        value = data["orientations_deg_image"].get(key)
        result.extend([np.sin(np.deg2rad(value)),np.cos(np.deg2rad(value)),1.] if value is not None else [0.,0.,0.])
    return np.asarray(result,dtype=np.float32)


ANATOMY_SIZE = 17*3+len(ANGLES)*2+len(EDGES)*2+9


class PostureNet(nn.Module):
    def __init__(self, hybrid=False, imagenet: Path|None=None, digest=None):
        super().__init__()
        backbone = mobilenet_v3_small(weights=None)
        if imagenet is not None:
            if not digest or sha256(imagenet)!=digest:
                raise ValueError("ImageNet weight fingerprint mismatch")
            backbone.load_state_dict(torch.load(imagenet,map_location="cpu",weights_only=True),strict=True)
        self.rgb = backbone.features
        self.pool = backbone.avgpool
        self.anatomy = nn.Sequential(nn.Linear(ANATOMY_SIZE,32),nn.ReLU()) if hybrid else None
        self.output = nn.Linear(576 + (32 if hybrid else 0),3)

    def forward(self, image, vector):
        latent = self.pool(self.rgb(image)).flatten(1)
        if self.anatomy is not None:
            latent = torch.cat((latent,self.anatomy(vector)),dim=1)
        return self.output(latent)


def classify(probabilities, policy, eligible=True):
    values = np.asarray(probabilities,dtype=float)
    if not eligible or values.shape!=(3,) or not np.isfinite(values).all() or values.max()<policy["minimum_confidence"]:
        return "unknown"
    return policy["classes"][int(values.argmax())]
