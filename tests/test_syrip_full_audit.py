import csv
import hashlib
import json

import numpy as np
import pytest
import yaml

from scripts.audit_syrip_full import DEST, SOURCE, check_conversion
from src.data.syrip_yolo import FLIP17, decode_label


def annotation():
    points = [[10, 15, 2], [22, 10, 1]] + [[10000, -100, 0]] * 15
    return {"category_id": 1, "iscrowd": 0, "bbox": [-4, 2, 50, 14],
            "keypoints": [value for point in points for value in point]}


def test_yolo_conversion_preserves_visible_and_occluded_points():
    text, points, box, error = check_conversion(annotation(), 160, 80)
    np.testing.assert_allclose(points[:2], [[10 / 160, 15 / 80, 2], [22 / 160, 10 / 80, 1]])
    np.testing.assert_array_equal(points[2:], np.zeros((15, 3)))
    np.testing.assert_allclose(box, [0, 2, 46, 16], atol=1e-8)
    assert decode_label(text).shape == (56,) and error < .001


@pytest.mark.parametrize("replacement", [[161, 10, 2], [1, 10, 3], [float("nan"), 10, 1]])
def test_out_of_bounds_or_invalid_supervision_is_not_repaired(replacement):
    spec = annotation()
    spec["keypoints"][:3] = replacement
    with pytest.raises(ValueError):
        check_conversion(spec, 160, 80)


def test_non_person_or_crowd_does_not_enter_the_pose_view():
    spec = annotation()
    spec["iscrowd"] = 1
    with pytest.raises(ValueError, match="Unsupported class or crowd"):
        check_conversion(spec, 160, 80)


@pytest.mark.integration
def test_full_review_export_has_matching_labels_and_reserves_test():
    with (DEST / "dataset_manifest.csv").open() as source:
        rows = list(csv.DictReader(source))
    view = DEST / "yolo_review_v1"
    cfg = yaml.safe_load((view / "dataset.yaml").read_text())
    assert cfg["kpt_shape"] == [17, 3] and cfg["flip_idx"] == FLIP17 and cfg["names"] == {0: "person"}
    assert "test" not in cfg and not (view / "images/test").exists()
    assert len(rows) == 2561 and len({r["sample_id"] for r in rows}) == len(rows)
    for role, size in (("train", 2128), ("validation", 433)):
        filename = cfg["train"] if role == "train" else cfg["val"]
        listed = {(view / name).absolute() for name in (view / filename).read_text().splitlines()}
        actual = {DEST / r["yolo_image"] for r in rows if r["role"] == role}
        assert listed == actual and len(actual) == size
    for row in rows:
        assert row["conversion_status"] == "valid" and int(row["annotated_people"]) == 1
        image = DEST / row["yolo_image"]
        assert image.is_symlink() and image.resolve() == (SOURCE / row["image"]).resolve()
        assert image.resolve().parent.name != "validate_infant"
        text = (DEST / row["yolo_label"]).read_bytes()
        assert hashlib.sha256(text).hexdigest() == row["converted_sha256"]
        decode_label(text.decode())
    facts = json.loads((DEST / "audit_measurements.json").read_text())
    assert facts["test_annotated_images_opened"] == 0
