"""Closed SyRIP development reader. Never consult raw mixed-role COCO JSON."""

import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .common import PROJECT_ROOT, require_local
from .syrip_yolo import SOURCE, decode_label, letterbox

AUDIT = PROJECT_ROOT / "reports/syrip_annotation_repair"
MANIFEST = PROJECT_ROOT / "runs/finetuning/mini-opt-v1-analysis/transfer/cohort.json"
DIGEST = "c02fb459c1b7a8e37212b96fb02a74b3a95b0a7c809882c7615ea12a85aff4f3"


def verified_bytes(root, relative, digest):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("An allowlisted project-relative file is required")
    path = root / relative
    if path.resolve(strict=True) != path:
        raise ValueError("Released input redirects outside its recorded path")
    require_local(path)
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"Released input bytes changed: {relative}")
    return blob


@lru_cache(maxsize=1)
def _index():
    data = json.loads(verified_bytes(MANIFEST.parent, MANIFEST.name, DIGEST))
    if set(data) != {"train", "validation"} or [len(data[k]) for k in ("train", "validation")] != [139, 40]:
        raise ValueError("Unexpected signed roles")
    index = {}
    for role in ("train", "validation"):
        for row in data[role]:
            if row["corrected_role"] != role or row["sample_id"] in index:
                raise ValueError("Signed role or identity is inconsistent")
            index[row["sample_id"]] = row
    return index


def released_rows(role):
    if role not in {"train", "validation"}:
        raise ValueError("Only development roles are accessible")
    return [row.copy() for row in _index().values() if row["corrected_role"] == role]


def authorize(row, *, label_required=False):
    expected = _index().get(row.get("sample_id"))
    if expected is None or row.get("role", row.get("corrected_role")) != expected["corrected_role"]:
        raise ValueError("Sample and role are absent from the signed development release")
    checks = {"image": expected["image"], "width": expected["width"], "height": expected["height"]}
    if label_required:
        checks.update(derived_label=expected["derived_label"], derived_label_sha256=expected["derived_label_sha256"])
    if any(str(row.get(key)) != value for key, value in checks.items()):
        raise ValueError("Sample paths or dimensions differ from the signed release")
    if row.get("source_sha256", row.get("sha256")) != expected["sha256"]:
        raise ValueError("Sample fingerprint differs from the signed release")
    return expected.copy()


def read_rgb(row):
    entry = authorize(row)
    blob = verified_bytes(SOURCE, entry["image"], entry["sha256"])
    with Image.open(io.BytesIO(blob)) as image:
        if image.size != (int(entry["width"]), int(entry["height"])) or image.getexif().get(274, 1) != 1:
            raise ValueError("Unexpected raster or EXIF orientation")
        return np.array(image.convert("RGB"))


def read_label(row):
    entry = authorize(row, label_required=True)
    return decode_label(verified_bytes(AUDIT, entry["derived_label"], entry["derived_label_sha256"]).decode())


class ReleasedPoseView:
    def __init__(self, role, size):
        self.rows = [{**r, "role": role, "group_id": r["scene_group"], "source_sha256": r["sha256"]}
                     for r in released_rows(role)]
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch

        row = self.rows[index]
        image, boxes, points, content, affine = letterbox(read_rgb(row), read_label(row), self.size)
        return {"image": torch.from_numpy(image.transpose(2, 0, 1).copy()).float() / 255,
                "boxes": torch.from_numpy(boxes[None].astype("float32")),
                "keypoints": torch.from_numpy(points[None].astype("float32")),
                "supervision_mask": torch.from_numpy((points[:, 2] > 0)[None]),
                "visible_mask": torch.from_numpy((points[:, 2] == 2)[None]),
                "content_mask": torch.from_numpy(content), "affine": torch.from_numpy(affine),
                "sample_id": row["sample_id"]}
