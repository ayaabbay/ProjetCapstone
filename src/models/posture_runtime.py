"""Opt-in classifier for a pinned, strictly experimental posture checkpoint."""

from pathlib import Path
import json

import numpy as np
import torch

from src.data.common import PROJECT_ROOT, sha256
from .external_posture import KeypointMLP, encode, encode_masked
from .posture import TARGETS

ROOT = PROJECT_ROOT/"reports/aya_final"


class ExperimentalPosture:
    def __init__(self, yolo_sha256, path=None):
        path = path or ROOT/"checkpoints/posture_experimental_v1.pt"
        receipt = json.loads((ROOT/"posture_metrics.json").read_text())
        if sha256(path)!=receipt["checkpoint_sha256"]:
            raise ValueError("Unexpected experimental posture fingerprint")
        record = torch.load(path,map_location="cpu",weights_only=True)
        if (record["schema"]!="nannycare.posture.experimental.v1" or tuple(record["classes"])!=TARGETS
                or record["yolo_sha256"]!=yolo_sha256 or record["feature"] not in ("masked","original")):
            raise ValueError("Experimental posture checkpoint is incompatible")
        self.encoder = encode_masked if record["feature"]=="masked" else lambda xy,known:encode(xy,known,guard=True)
        self.model=KeypointMLP(3,inputs=36 if record["feature"]=="masked" else 24)
        self.model.load_state_dict(record["state"],strict=True)
        self.model.eval()
        self.threshold=record["minimum_score"]
        self.margin=record["minimum_margin"]

    @torch.inference_mode()
    def __call__(self, observation):
        if observation["detection"]!="single_person_age_unknown" or any(
                observation["joints"][i]["flag"] for i in (5,6,11,12)):
            return None
        landmarks = observation["joints"]
        features = self.encoder([p["raw_xy"] or [0.,0.] for p in landmarks],
                                [p["state"]=="observed" for p in landmarks])
        if features is None:
            return None
        scores = self.model(torch.from_numpy(features)[None]).softmax(-1)[0]
        values,indices = scores.topk(2)
        value,second = values.tolist()
        if not np.isfinite([value,second]).all() or value<self.threshold or value-second<self.margin:
            return None
        return TARGETS[int(indices[0])],value


def position_observation(posture, tracking, *, experimental):
    """Geometric observations only. Sleep context and any policy belong to fusion."""
    available = posture["posture_available"]
    return {"posture":posture["posture"],"confidence":posture["posture_confidence"],
            "quality":posture["posture_quality"],"duration_seconds":posture["posture_duration"],
            "tracking_status":tracking,"position_concern":None,"sleep_context":"unavailable",
            "classification_status":"experimental" if experimental else "unavailable",
            "sustained_non_supine_observation": bool(available and posture["posture"] in ("prone","lateral")
                                                    and posture["posture_duration"]>=1.5)}
