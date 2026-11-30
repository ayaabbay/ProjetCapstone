import numpy as np
import pytest

from src.data.syrip_comparison import coco_records
from src.data.syrip_pose_metrics import coco_ap
from src.data.syrip_transfer_metrics import packet, paired_intervals, summarize


def sample(index, shift):
    points = np.column_stack((np.linspace(90, 121, 17), np.linspace(50, 82, 17)))
    visible = np.full(17, 2)
    box = [60., 20., 125., 105.]
    confidence = np.full(17, .4 - index * .05)
    predicted = points + shift
    same = packet(str(index), f"scene-{index // 2}", points, visible, box, (256, 192), predicted, confidence)
    for_coco = {"width": 256, "height": 192, "box": box,
                "points": np.column_stack((points, visible)).tolist(),
                "detections": [{"score": same["pose_score"], "xyxy": [60, 20, 185, 125],
                                "points": np.column_stack((predicted, confidence)).tolist()}]}
    return same, for_coco


def test_localization_ap_agrees_with_coco_ok_s_on_same_candidates():
    rows, coco = zip(*(sample(i, offset) for i, offset in enumerate((2.0, 30.0, 9.5, 0.0))), strict=True)
    expected = coco_ap(*coco_records(coco))["keypoints"]
    assert summarize(rows)["localization_ap"]["all_17"] == pytest.approx(expected, abs=1e-12)


def test_paired_bootstrap_reuses_one_draw_for_both_arms():
    a = [sample(i, 30.0)[0] for i in range(4)]
    b = [sample(i, 0.0)[0] for i in range(4)]
    bootstrap = paired_intervals(a, b, 2026, 20, lambda: None)
    assert bootstrap["groups"] == 2
    for key in ("pck_all_17", "pck_body_12", "pck_face_5"):
        assert bootstrap["metrics"][key]["ci95"] == [1.0, 1.0]
    assert bootstrap["metrics"]["mean_oks"]["ci95"][0] > 0.5
