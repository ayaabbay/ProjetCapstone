"""Versioned observation contracts in the original, unmirrored RGB raster."""

from dataclasses import dataclass
from functools import cached_property
import math
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np


BODY = "nannycare.body.v1"
FACE = "nannycare.face.v1"
PACKET = "nannycare.observations.v1"

FRAME_FIELDS = ("frame_id", "timestamp", "image_width", "image_height")
BODY_FIELDS = (
    "body_bbox", "body_detected", "body_keypoints", "visibility_mask", "keypoint_confidences",
    "posture", "posture_confidence", "movement_score", "movement_level", "pose_quality",
    "posture_quality", "posture_duration", "posture_available", "posture_events", "position_observation",
    "tracking_status", "events", "inference_latency_ms",
)
FACE_FIELDS = (
    "face_detected", "face_bbox", "facial_landmarks", "landmark_confidences", "visibility_mask",
    "nose_visibility", "mouth_visibility", "face_obstruction", "face_quality", "inference_latency_ms",
)
POSTURES = ("supine", "prone", "lateral", "unknown")


@dataclass(frozen=True)
class Frame:
    frame_id: str
    timestamp: float
    bgr: np.ndarray

    @cached_property
    def rgb(self):
        rgb = cv2.cvtColor(self.bgr, cv2.COLOR_BGR2RGB)
        return np.frombuffer(rgb.tobytes(), dtype=np.uint8).reshape(rgb.shape)

    @property
    def width(self):
        return self.bgr.shape[1]

    @property
    def height(self):
        return self.bgr.shape[0]

    def metadata(self):
        return dict(zip(FRAME_FIELDS, (self.frame_id, self.timestamp, self.width, self.height), strict=True))


class FrameClock:
    def __init__(self):
        self.session = uuid4().hex
        self.count = 0
        self.origin = perf_counter()
        self.previous = -1.

    def from_bgr(self, bgr, captured_at=None, *, capture_index=None):
        if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
            raise ValueError("Expected a nonempty uint8 H×W×3 frame")
        elapsed = (perf_counter() if captured_at is None else captured_at) - self.origin
        if not math.isfinite(elapsed):
            raise ValueError("Invalid capture clock")
        timestamp = max(elapsed, math.nextafter(self.previous, math.inf), 0.)
        if capture_index is not None:
            if type(capture_index) is not int or capture_index < self.count:
                raise ValueError("Capture indices must advance")
            self.count = capture_index
        frame_id = f"{self.session}:{self.count}"
        self.count += 1
        self.previous = timestamp
        # The bytes backing makes the shared raster read-only, even for consumers setting array flags.
        capture = np.frombuffer(bgr.tobytes(), dtype=np.uint8).reshape(bgr.shape)
        return Frame(frame_id, timestamp, capture)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def score(value):
    return value is None or (number(value) and 0 <= value <= 1)


def coordinates(value, count):
    return isinstance(value, (list, tuple)) and len(value) == count and all(number(v) for v in value)


def normalized(value, frame):
    if value is None:
        return None
    return [v / (frame.width if i % 2 == 0 else frame.height) for i, v in enumerate(value)]


def point_in_frame(point, frame):
    return (coordinates(point, 2) and 0 <= point[0] < frame.width and 0 <= point[1] < frame.height)


def bounded_box(box, frame):
    if not coordinates(box, 4):
        return None
    x1, y1, x2, y2 = box
    if 0 <= x1 < x2 <= frame.width and 0 <= y1 < y2 <= frame.height:
        return list(box)
    return None


def same_frame(result, frame):
    return (all(result.get(k) == v for k, v in frame.metadata().items())
            and number(result.get("timestamp"))
            and all(type(result.get(k)) is int for k in ("image_width", "image_height")))


@dataclass(frozen=True)
class PixelCrop:
    """Integer crop with exclusive right/bottom edges and no resizing."""

    xyxy: tuple[int, int, int, int]

    @classmethod
    def inside(cls, box, frame, minimum):
        x1, y1, x2, y2 = box
        edges = (max(0, math.floor(x1)), max(0, math.floor(y1)),
                 min(frame.width, math.ceil(x2)), min(frame.height, math.ceil(y2)))
        return cls(edges) if min(edges[2] - edges[0], edges[3] - edges[1]) >= minimum else None

    def rgb(self, frame):
        x1, y1, x2, y2 = self.xyxy
        return frame.rgb[y1:y2, x1:x2]

    def to_frame(self, xy):
        return [xy[0] + self.xyxy[0], xy[1] + self.xyxy[1]]

    def from_frame(self, xy):
        return [xy[0] - self.xyxy[0], xy[1] - self.xyxy[1]]

    def describe(self, frame):
        x1, y1, x2, y2 = self.xyxy
        return {"xyxy": list(self.xyxy), "xyxy_normalized": normalized(self.xyxy, frame),
                "width": x2 - x1, "height": y2 - y1,
                "crop_to_frame": [[1, 0, x1], [0, 1, y1], [0, 0, 1]],
                "frame_to_crop": [[1, 0, -x1], [0, 1, -y1], [0, 0, 1]]}


def frame_quality(frame):
    width, height = min(160, frame.width), min(120, frame.height)
    small = cv2.resize(frame.bgr, (width, height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    return {"luma_mean_0_255": mean, "dark_pixel_fraction": float((gray < 32).mean()),
            "low_light": mean < 45, "meaning": "advisory image luminance heuristic"}


def adapt_face(payload, frame, *, source):
    if not isinstance(payload, dict) or payload.get("schema") != FACE:
        raise ValueError("Expected nannycare.face.v1")
    if not same_frame(payload, frame):
        raise ValueError("Incompatible face frame")
    if any(key not in payload for key in (*FACE_FIELDS, "subject_id")):
        raise ValueError("Incomplete face observation")
    face = {key: payload[key] for key in (*FRAME_FIELDS, *FACE_FIELDS, "subject_id")}
    subject = face["subject_id"]
    detected = face["face_detected"]
    box = bounded_box(face["face_bbox"], frame)
    count = payload.get("face_count", int(detected) if type(detected) is bool else None)
    if (type(detected) is not bool or type(count) is not int or count < 0 or detected != (count == 1)
            or (subject is not None and (not isinstance(subject, str) or not subject))):
        raise ValueError("Invalid or ambiguous face identity")
    if (detected and box is None) or (not detected and (face["face_bbox"] is not None or subject is not None)):
        raise ValueError("Inconsistent face detection and box")
    points, confidences, visibility = (face[k] for k in ("facial_landmarks", "landmark_confidences", "visibility_mask"))
    if not all(isinstance(a, (list, tuple)) and len(a) == 68 for a in (points, confidences, visibility)):
        raise ValueError("Expected 68 face landmarks, confidences and visibility values")
    for xy, confidence, visible in zip(points, confidences, visibility, strict=True):
        if ((xy is not None and not point_in_frame(xy, frame)) or not score(confidence)
                or (visible is not None and type(visible) is not bool)
                or (visible is True and xy is None) or (xy is None and confidence is not None)
                or (not detected and any(v is not None for v in (xy, confidence, visible)))):
            raise ValueError("Invalid facial landmark")
    for key in ("nose_visibility", "mouth_visibility", "face_obstruction"):
        if face[key] is not None and (not detected or type(face[key]) is not bool):
            raise ValueError(f"Invalid face field {key}")
    latency = face["inference_latency_ms"]
    if (not score(face["face_quality"]) or (not detected and face["face_quality"] is not None)
            or not number(latency) or latency < 0):
        raise ValueError("Invalid face quality or latency")
    return {**face, "schema": FACE, "source": source, "face_count": count, "face_bbox": box,
            "face_bbox_normalized": normalized(box, frame),
            "facial_landmarks_normalized": [normalized(xy, frame) for xy in points]}


def describe_contracts():
    shared = ["schema", *FRAME_FIELDS, "subject_id"]
    return {
        "pipeline": "single RGB capture → body and optional face → same-frame association → observations",
        "capture": {"time_unit": "seconds relative to monotonic session clock", "frame_id": "session UUID plus counter",
                    "subject_id": "ephemeral body track or null; never a subject identity across sessions",
                    "face_adapter": "local module:factory; factory() returns callable(frame, candidate_crop_or_none)",
                    "aicha_adapter": "local module:factory; factory() returns a callable receiving the shared read-only RGB and synchronized torso/movement inputs",
                    "capture_queue": "latest frame only in async mode; gaps in frame_id counters indicate frames not analyzed",
                    "parallel": "both analyzers receive the same immutable RGB frame; face crop hint is unavailable in parallel"},
        "coordinates": {"source": "unmirrored original raster, xy or xyxy; crop edge ends exclusive",
                        "normalized": "[x / image_width, y / image_height]; raw body coordinates may be out of bounds",
                        "face_adapter": "remap resize and crop to full image before returning",
                        "body_landmarks": "COCO17; observed, held, interpolated, unavailable; only observed sets visibility",
                        "face_landmarks": "68 in the adapter's verified order; coordinates, confidence and visibility per point"},
        "schemas": {
            BODY: shared + list(BODY_FIELDS) + ["body_bbox_normalized", "face_candidate", "torso_roi",
                                                 "anatomical_features", "movement_quality", "movement_joints"],
            "nannycare.pose.v1": "original pose available as legacy_pose",
            FACE: shared + list(FACE_FIELDS) + ["face_count (optional for input)", "face_bbox_normalized (output)",
                                                 "facial_landmarks_normalized (output)", "source (output)"],
            PACKET: shared + ["frame_quality", "body_status", "face_status", "association_status", "body", "face",
                              "legacy_pose", "body_auxiliary", "timing", "extensions"],
        },
        "semantics": {
            "face_adapter_absent": "face is null; face_status unavailable",
            "face_adapter_unavailable": "return null, distinct from a computed no-detection result",
            "no_face_detection": "68 null values per array; obstruction, regional visibility and quality are null",
            "face_scores": "confidence and quality are in [0,1] or null; visibility and obstruction are boolean or null",
            "face_count": "face_detected is true only for exactly one eligible face",
            "face_only": "face can be published with null subject; association_status face_only",
            "linked": "frame metadata, optional track assertion and head-region geometry agree; experimental association",
            "unassociated": "an independent face with null subject; never combine it using the packet's body subject",
            "rejected": "different declared subject or ambiguous body detections; face is null",
            "extensions": "Aicha gets observable torso and movement inputs; Samia receives observations; PSG unavailable",
            "posture": list(POSTURES),
        },
        "handoff": {
            "wiame": ["local entry point and reproducible dependencies", "detector and HRNet-W18 weight hashes",
                      "68 point ordering, RGB preprocessing and inverse transform", "score and visibility definitions",
                      "multi-face handling and the independent full-frame detection path"],
            "aicha": "observed COCO17 coordinates, torso RGB ROI, movement and observation quality",
            "samia": "retain stream/frame IDs, time, source, association status, masks, availability and events",
        },
        "posture_handoff": {
            "current": "body.posture is the canonical stabilized posture for the active track",
            "available": "require body_status available, body_detected, posture_available, a known posture, "
                         "and a matching active session and subject_id",
            "history": "body.posture_events records stabilized transitions; body.events records detection, "
                       "tracking, quality and motion; legacy_pose.events remains a separate diagnostic stream",
            "unavailable": "invalidate on unknown, loss of detection or tracking, track or session change, "
                           "missing or stale observations; never fall back to events or legacy_pose",
            "freshness": "use the capture timestamp in the shared monotonic session clock; "
                         "the maximum observation age is pending team agreement",
            "position_observation": "geometric context for the same posture; position_concern is null "
                                    "and no fusion decision is emitted",
        },
    }
