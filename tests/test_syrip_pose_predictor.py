from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.data.syrip_yolo import letterbox_geometry


@pytest.mark.parametrize("source_hw", [(2049, 1537), (62, 103)])
def test_pose_and_box_invert_actual_resized_raster(source_hw, monkeypatch, tmp_path):
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "false")
    pytest.importorskip("ultralytics")
    from ultralytics.models.yolo.pose.predict import PosePredictor
    from src.data.syrip_pose_predictor import LetterboxPosePredictor

    height, width = source_hw
    size = (320, 320)
    gain, _, pad = letterbox_geometry(source_hw, size)
    xyxy = torch.tensor([[0.2 * width, 0.2 * height, 0.8 * width, 0.8 * height]])
    points = torch.tensor([0.3 * width, 0.7 * height, 0.85]).repeat(17, 1)
    raw = torch.cat(
        ((xyxy * gain + torch.tensor(pad * 2)).flatten(), torch.tensor([0.95, 0.0]),
         torch.cat((points[:, :2] * gain + torch.tensor(pad), points[:, 2:]), dim=1).flatten())
    )[None]
    rgb = np.zeros((*source_hw, 3), dtype=np.uint8)
    batch = torch.zeros((1, 3, *size))
    results = []
    for cls in (PosePredictor, LetterboxPosePredictor):
        predictor = cls.__new__(cls)
        predictor.model = SimpleNamespace(names={0: "person"}, kpt_shape=(17, 3))
        results.append(predictor.construct_result(raw.clone(), batch, rgb, "fixture.jpg"))
    standard, fixed = results
    torch.testing.assert_close(fixed.boxes.xyxy, xyxy, atol=1e-4, rtol=0)
    torch.testing.assert_close(fixed.keypoints.data[0], points, atol=1e-4, rtol=0)
    assert torch.max(torch.abs(standard.keypoints.xy[0] - points[:, :2])) > 0.1
