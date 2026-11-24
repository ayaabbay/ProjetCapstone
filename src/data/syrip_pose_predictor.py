"""Invert the fixed SyRIP inference letterbox using its actual integer padding."""

from ultralytics.engine.results import Results
from ultralytics.models.yolo.pose.predict import PosePredictor
from ultralytics.utils import ops

from .syrip_yolo import letterbox_geometry


class LetterboxPosePredictor(PosePredictor):
    def construct_result(self, pred, img, orig_img, img_path):
        input_hw, source_hw = img.shape[-2:], orig_img.shape[:2]
        gain, _, padding = letterbox_geometry(source_hw, input_hw)
        ratio_pad = ((gain, gain), padding)
        boxes = pred[:, :6].clone()
        ops.scale_boxes(input_hw, boxes[:, :4], source_hw, ratio_pad=ratio_pad)
        points = pred[:, 6:].reshape(pred.shape[0], *self.model.kpt_shape).clone()
        ops.scale_coords(input_hw, points, source_hw, ratio_pad=ratio_pad)
        return Results(orig_img, path=img_path, names=self.model.names, boxes=boxes, keypoints=points)
