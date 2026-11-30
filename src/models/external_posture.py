"""Local CPU port of the authors' public 2D four-class posture checkpoint."""

import io
from time import perf_counter

import numpy as np
import torch
from torch import nn

from src.data.common import PROJECT_ROOT
from src.data.syrip_release import verified_bytes


REVISION = "1bd704333a4a0b2f10dd1eec10658a69778d7d8e"
CHECKPOINT_ROOT = PROJECT_ROOT/"weights/external-infant-posture"
CHECKPOINT = "ckpts/2D_pose_based_model/kpts_ckpt.pth"
SHA256 = "91420b810b9e40ab4bcb596e0fc1ab8f0e23dfc7c39880823a62c4fead19a048"
ORIGINAL_CLASSES = ("supine", "prone", "sitting", "standing")
BODY_INDICES = slice(5, 17)
TORSO = (0, 1, 6, 7)  # Shoulders and hips after removing face landmarks.


class KeypointMLP(nn.Module):
    def __init__(self, outputs=4, *, inputs=24):
        super().__init__()
        # Keep the original layer indices for strict compatibility with the authors' state_dict.
        self.fc_layer = nn.Sequential(
            nn.Linear(inputs, 128), nn.ReLU(inplace=True), nn.BatchNorm1d(128), nn.Dropout(.2),
            nn.Linear(128, 64), nn.ReLU(inplace=True), nn.BatchNorm1d(64), nn.Dropout(.2),
            nn.Linear(64, 16), nn.ReLU(inplace=True), nn.BatchNorm1d(16), nn.Linear(16, outputs),
        )

    def forward(self, data):
        return self.fc_layer(data)


def load_original():
    payload = verified_bytes(CHECKPOINT_ROOT, CHECKPOINT, SHA256)
    record = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if (not isinstance(record, dict) or set(record)!={"net","acc","epoch"}
            or not isinstance(record["net"], dict) or not isinstance(record["epoch"], int)):
        raise ValueError("Unexpected official checkpoint structure")
    state = {}
    for key, value in record["net"].items():
        if not key.startswith("module.") or not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
            raise ValueError("Invalid state_dict entry in official checkpoint")
        state[key.removeprefix("module.")] = value
    model = KeypointMLP()
    model.load_state_dict(state, strict=True)
    return model.eval(), {"upstream_epoch": record["epoch"], "upstream_acc_metadata": record["acc"],
                          "parameters": sum(p.numel() for p in model.parameters()), "sha256": SHA256,
                          "upstream_revision": REVISION}


def encode(points, present, *, mode="original", guard=False):
    """Flatten COCO joints 5–16 in interleaved source-pixel x,y order."""
    points = np.asarray(points, dtype=float)
    present = np.asarray(present, dtype=bool)
    if points.shape!=(17,2) or present.shape!=(17,) or mode not in {"original","centered"}:
        raise ValueError("Expected 17 COCO points and an explicit visibility mask")
    body, known = points[BODY_INDICES], present[BODY_INDICES]
    if not np.isfinite(body[known]).all():
        raise ValueError("Observed body points must be finite")
    if known.sum()<2 or (guard and (known.sum()<8 or not known[list(TORSO)].all())):
        return None
    data = np.where(known[:,None], body, 0.)
    reference = data if mode=="original" else data[known]
    low = reference.min(axis=0)
    span = reference.max(axis=0)-low
    if (span<=0).any() or (guard and (span<2).any()):
        return None
    normalized = (data if mode=="original" else data-low)/span-.5
    if mode=="centered":
        normalized[~known] = -.5
    return normalized.reshape(24).astype(np.float32)


def encode_masked(points, present):
    """Torso-relative coordinates plus explicit observation bits for the 12 joints."""
    xy = np.asarray(points,dtype=float)
    visible = np.asarray(present,dtype=bool)
    if xy.shape!=(17,2) or visible.shape!=(17,):
        raise ValueError("Expected 17 COCO joints and visibility bits")
    body, mask = xy[BODY_INDICES],visible[BODY_INDICES]
    if mask.sum()<8 or not mask[list(TORSO)].all() or not np.isfinite(body[mask]).all():
        return None
    shoulder = body[[0,1]].mean(axis=0)
    hip = body[[6,7]].mean(axis=0)
    scale = float(np.linalg.norm(shoulder-hip))
    if scale<2:
        return None
    normalized = np.where(mask[:,None],(body-(shoulder+hip)/2)/scale,0.)
    return np.r_[normalized.reshape(24),mask].astype(np.float32)


class ExternalProbe:
    """Expose four uncalibrated experiment scores separately from deployed posture."""

    def __init__(self):
        self.model, self.provenance = load_original()

    @torch.inference_mode()
    def probabilities(self, vector):
        return self.model(torch.as_tensor(vector, dtype=torch.float32).reshape(-1, 24)).softmax(dim=-1).numpy()

    def __call__(self, legacy):
        begin = perf_counter()
        points = [j["raw_xy"] if j["raw_xy"] is not None else [0.,0.] for j in legacy["joints"]]
        observed = [j["state"]=="observed" for j in legacy["joints"]]
        vector = encode(points, observed, guard=True)
        probabilities = None if vector is None else self.probabilities(vector)[0]
        return {"scope": "experimental_original_four_classes",
                "reason": "insufficient_body_points" if vector is None else None,
                "label": None if probabilities is None else ORIGINAL_CLASSES[int(np.argmax(probabilities))],
                "scores": None if probabilities is None else dict(zip(ORIGINAL_CLASSES, probabilities.tolist(), strict=True)),
                "model_sha256": SHA256, "latency_ms": 1000*(perf_counter()-begin)}
