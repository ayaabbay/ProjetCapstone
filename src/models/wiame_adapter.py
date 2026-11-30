"""Local bridge for Wiame's own detector, preprocessing and HRNet decoder.

A factory registered with --face-adapter should return
WiameAdapter(load_backend=load, detect=detect, prepare=prepare, infer=infer, decode=decode).
The backend and all its weights are supplied by Wiame.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .webcam_contract import FACE, bounded_box, coordinates, point_in_frame


@dataclass(frozen=True)
class FaceDetection:
    """Detector output in full-image pixels. Subject assertions are optional."""

    bbox_xyxy: tuple[float, float, float, float]
    subject_id: str | None = None


class WiameAdapter:
    """Run exactly one backend instance. All preprocessing and decoding are injected.

    detect(backend, rgb, hint) yields FaceDetection values; hint is a PixelCrop or None.
    prepare(rgb, detection) returns (model_input, 3×3 affine from input pixels to full raster).
    infer(backend, model_input) runs the real model.
    decode(output) returns 68 optional input-pixel coordinates in the verified landmark order
    under facial_landmarks and optional confidences, visibility and quality. The bridge
    does not guess visibility, confidence, obstruction, or the landmark/heatmap layout.
    """

    def __init__(self, *, load_backend, detect, prepare, infer, decode, source="wiame_adapter"):
        self.backend = load_backend()
        self.detect = detect
        self.prepare = prepare
        self.infer = infer
        self.decode = decode
        self.source = source

    def __call__(self, frame, hint):
        started = perf_counter()
        detections = list(self.detect(self.backend, frame.rgb, hint))
        count = len(detections)
        landmarks, confidences, visibility = [None]*68, [None]*68, [None]*68
        quality = dict.fromkeys(("nose_visibility", "mouth_visibility", "face_obstruction", "face_quality"))
        box = subject = None
        if count == 1:
            detection = detections[0]
            box = bounded_box(detection.bbox_xyxy, frame)
            if box is None:
                raise ValueError("Face detector must return an in-bounds full-image box")
            subject = detection.subject_id
            input_tensor, inverse = self.prepare(frame.rgb, detection)
            inverse = np.asarray(inverse, dtype=float)
            if (inverse.shape != (3, 3) or not np.isfinite(inverse).all()
                    or not np.array_equal(inverse[2], [0., 0., 1.])
                    or abs(np.linalg.det(inverse[:2, :2])) < 1e-12):
                raise ValueError("Expected an invertible input-to-image affine")
            result = self.decode(self.infer(self.backend, input_tensor))
            points = result["facial_landmarks"]
            confidences = list(result.get("landmark_confidences", confidences))
            visibility = list(result.get("visibility_mask", visibility))
            if len(points) != 68 or len(confidences) != 68 or len(visibility) != 68:
                raise ValueError("The facial decoder must return 68 landmarks")
            for i, point in enumerate(points):
                if point is None:
                    visibility[i] = confidences[i] = None
                    continue
                if not coordinates(point, 2):
                    raise ValueError("Decode facial landmarks to finite input-pixel pairs")
                source_xy = (inverse @ [*point, 1.])[:2].tolist()
                if point_in_frame(source_xy, frame):
                    landmarks[i] = source_xy
                else:
                    visibility[i], confidences[i] = False, None
            quality = {name: result.get(name) for name in quality}
        return {"schema": FACE, **frame.metadata(), "subject_id": subject, "face_detected": count==1,
                "face_count": count, "face_bbox": box, "facial_landmarks": landmarks, "visibility_mask": visibility,
                "landmark_confidences": confidences, **quality,
                "inference_latency_ms": 1000*(perf_counter()-started)}
