import numpy as np
import pytest
import torch

from scripts.syrip_infer import load_image
from src.data.syrip_finetuning import MANIFEST, SOURCE, loss_batch, pilot_views, settings
from src.data.syrip_pose_metrics import image_diagnostics, summarize_diagnostics
from src.data.syrip_yolo import batch_loader, csv_rows


@pytest.mark.integration
def test_finetuning_pilot_is_read_only_real_and_disjoint():
    train, val, diagnostic = pilot_views(settings())
    assert [len(ds) for ds in (train, val, diagnostic)] == [143, 42, 4]
    assert {r["sample_id"] for r in diagnostic.rows} <= {r["sample_id"] for r in train.rows}
    for ds in (train, val, diagnostic):
        batch = next(iter(batch_loader(ds)))
        targets = loss_batch(batch)
        assert targets["img"].shape == (2, 3, 320, 320)
        torch.testing.assert_close(targets["keypoints"], batch["keypoints"][:, 0])
        torch.testing.assert_close(targets["bboxes"], batch["boxes"][:, 0])
        assert targets["batch_idx"].tolist() == [0, 1]


@pytest.mark.integration
def test_inference_rejects_reserved_image_before_decoding(monkeypatch):
    import scripts.syrip_infer as infer

    row = next(r for r in csv_rows(MANIFEST) if r["role"] == "test")
    monkeypatch.setattr(infer.cv2, "imdecode", lambda *args: pytest.fail("Reserved pixels opened"))
    monkeypatch.setattr(infer, "raw_bgr", lambda *args: pytest.fail("Reserved pixels opened"))
    with pytest.raises(ValueError, match="authorized real SyRIP"):
        load_image(SOURCE / row["image"], settings())


def test_detection_misses_remain_in_point_denominator():
    box = [0, 0, 10, 10]
    points = np.zeros((17, 3))
    points[:2] = [[1, 2, 2], [2, 3, 1]]
    detection = {"xyxy": [0, 0, 10, 10], "score": 0.9, "points": points.tolist()}
    cfg = settings()["evaluation"]
    correct = image_diagnostics(box, points, [detection], 10, 10, cfg)
    missed = image_diagnostics(box, points, [], 10, 10, cfg)
    summary = summarize_diagnostics([correct, missed])
    assert summary["coverage"] == 0.5 and summary["abstained"] == 1
    assert summary["labeled"]["eligible_points"] == 4
    assert summary["visible"]["eligible_points"] == 2
    assert summary["labeled"]["pck_end_to_end"] == summary["visible"]["pck_end_to_end"] == 0.5
    assert summary["labeled"]["mean_error_px_matched"] == 0.0
