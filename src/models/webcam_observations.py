"""Join local body and face observations at the capture frame boundary."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from time import perf_counter

import numpy as np

from .webcam_contract import (
    BODY, FRAME_FIELDS, PACKET, POSTURES, PixelCrop, adapt_face, bounded_box, frame_quality,
    normalized, number, point_in_frame, same_frame, score,
)


JOINT_STATES = {"observed": "observed", "held": "held", "interpolated": "interpolated", "missing": "unavailable"}


def contains(box, xy):
    x1, y1, x2, y2 = box
    return x1 <= xy[0] < x2 and y1 <= xy[1] < y2


def face_candidate(frame, points, body_box):
    head = [p["raw_xy"] for p in points[:5] if p["state"] == "observed" and p["flag"] is None
            and p["confidence"] is not None and p["confidence"] >= .35
            and point_in_frame(p["raw_xy"], frame) and contains(body_box, p["raw_xy"])]
    if len(head) < 3:
        return None
    low, high = np.min(head, axis=0), np.max(head, axis=0)
    span = float((high - low).max())
    if span < 6:
        return None
    center = (low + high) / 2
    radius = max(12., 1.10 * span)
    return PixelCrop.inside((*list(center - radius), *list(center + radius)), frame, minimum=24)


def torso_roi(frame, points):
    joints = [points[i] for i in (5, 6, 12, 11)]
    if any(p["state"] != "observed" for p in joints):
        return None
    xy = np.array([joint["xy"] for joint in joints])
    low, high = xy.min(axis=0), xy.max(axis=0)
    # Four current shoulder/hip points plus a bounded margin for RGB motion research.
    if ((high - low) < 4).any():
        return None
    mid_shoulder = (xy[0] + xy[1]) / 2
    mid_hip = (xy[2] + xy[3]) / 2
    if np.linalg.norm(mid_shoulder - mid_hip) < 4:
        return None
    margin = .12 * (high - low)
    crop = PixelCrop.inside((*list(low - margin), *list(high + margin)), frame, minimum=8)
    if crop is None:
        return None
    return {**crop.describe(frame), "anchors_xy": xy.tolist(),
            "anchor_order": [p["name"] for p in joints], "source": "observed_shoulders_hips"}


class BodyAdapter:
    def __init__(self, pipeline, *, posture_probe=None, posture_classifier=None):
        from src.data.syrip_finetuning import COCO17
        from .posture import PostureStabilizer

        self.model = pipeline
        self.posture_probe = posture_probe
        self.posture_classifier = posture_classifier
        self.posture_stabilizer = PostureStabilizer()
        self.names = COCO17
        self.subject = None
        self.track_count = 0
        self.session = None

    def interrupt(self):
        self.subject = None
        self.posture_stabilizer.reset()
        self.model.interrupt()

    def __call__(self, frame, *, quality=None):
        begin = perf_counter()
        session = frame.frame_id.split(":")[0]
        if session != self.session:
            if self.session is not None:
                self.interrupt()
            self.session, self.track_count, self.subject = session, 0, None
        profiled = getattr(self.model, "process_bgr_profiled", None)
        if profiled is None:
            legacy, stages = self.model.process_rgb(frame.rgb, frame.timestamp), {}
        else:
            legacy, stages = profiled(frame.bgr, frame.timestamp)
        if (legacy["schema"] != "nannycare.pose.v1" or legacy["timestamp_s"] != frame.timestamp
                or legacy["image_wh"] != [frame.width, frame.height]):
            raise ValueError("Invalid legacy pose frame")
        detection = legacy["detection"]
        detected = detection == "single_person_age_unknown"
        box = bounded_box(legacy["box_xyxy"], frame)
        if detected != (box is not None):
            raise ValueError("Inconsistent legacy body bounding box")
        if detected:
            if self.subject is None or legacy["tracking"] in {"acquired", "reset_subject_jump"}:
                self.track_count += 1
                self.subject = f"{session}:body:{self.track_count}"
        elif legacy["tracking"] != "temporarily_missing":
            self.subject = None
        points = []
        for joint, name in zip(legacy["joints"], self.names, strict=True):
            state = JOINT_STATES[joint["state"]]
            xy, raw, confidence = joint["xy"], joint["raw_xy"], joint["score"]
            if (joint["name"] != name or (state == "unavailable") != (xy is None)
                    or (xy is not None and not point_in_frame(xy, frame)) or not score(confidence)
                    or (state == "observed" and not detected)):
                raise ValueError("Invalid legacy body keypoint")
            points.append({"name": name, "state": state, "xy": xy, "xy_normalized": normalized(xy, frame),
                           "raw_xy": raw, "raw_xy_normalized": normalized(raw, frame),
                           "confidence": confidence, "flag": joint["flag"]})
        crop_start = perf_counter()
        head = face_candidate(frame, points, box) if detected else None
        head_description = head.describe(frame) if head else None
        stages["face_candidate_ms"] = 1000*(perf_counter() - crop_start)
        posture = legacy["posture"]["label"]
        posture_confidence = legacy.get("posture_confidence")
        movement = legacy["movement_score"]
        latency = legacy["inference_ms"]
        if (posture not in POSTURES or not score(posture_confidence) or
                (posture == "unknown" and posture_confidence is not None)
                or (movement is not None and (not number(movement) or movement < 0))
                or not number(latency) or latency < 0):
            raise ValueError("Invalid legacy posture or movement")
        subject = self.subject if detected else None
        candidate = (posture, posture_confidence) if posture!="unknown" else None
        if self.posture_classifier is not None:
            started = perf_counter()
            quality = frame_quality(frame) if quality is None else quality
            candidate = None if quality["low_light"] else self.posture_classifier(legacy)
            stages["posture_classifier_ms"] = 1000*(perf_counter()-started)
        posture_fields = self.posture_stabilizer.update(
            frame.timestamp, subject, candidate,
            observed_fraction=legacy["quality"]["observed_fraction"], adequate=detected and
            all(points[i]["state"]=="observed" for i in (5,6,11,12)),
        )
        probe = self.posture_probe(legacy) if self.posture_probe is not None else None
        if probe is not None:
            stages["posture_probe_ms"] = probe["latency_ms"]
        from .posture_runtime import position_observation

        posture_fields["position_observation"] = position_observation(
            posture_fields,legacy["tracking"],experimental=self.posture_classifier is not None,
        )
        # PoseMotion describes legacy posture. Keep its diagnostics in legacy_pose only.
        events = [event for event in legacy["events"]
                  if event["type"] not in {"unknown_posture", "posture_changed"}]
        return {
            "schema": BODY, **frame.metadata(), "subject_id": subject,
            "body_bbox": box, "body_bbox_normalized": normalized(box, frame), "body_detected": detected,
            "body_keypoints": points, "visibility_mask": [p["state"] == "observed" for p in points],
            "keypoint_confidences": [p["confidence"] for p in points], **posture_fields,
            **({"posture_probe": probe} if probe is not None else {}), "movement_score": movement,
            "movement_level": legacy["movement_level"], "pose_quality": legacy["quality"],
            "tracking_status": legacy["tracking"], "events": events,
            "inference_latency_ms": latency,
            "anatomical_features": legacy["features"], "movement_quality": legacy["movement_quality"],
            "movement_joints": legacy["movement_joints"],
            "face_candidate": head_description,
            "torso_roi": torso_roi(frame, points) if detected else None,
        }, legacy, head, 1000 * (perf_counter() - begin), stages


def associate(body, legacy, face, crop):
    if face is not None and face["face_count"] > 1:
        return "ambiguous_faces", face
    if face is None or not face["face_detected"]:
        return "not_applicable", face
    asserted = face["subject_id"]
    subject = body["subject_id"] if body else None
    if asserted is not None and asserted != subject:
        return "subject_mismatch", None
    if legacy and legacy["detection"] == "ambiguous_multiple_people":
        return "ambiguous_people", None
    if subject is None:
        return "face_only", face
    fx1, fy1, fx2, fy2 = face["face_bbox"]
    center = ((fx1 + fx2) / 2, (fy1 + fy2) / 2)
    if crop is not None and contains(crop.xyxy, center) and contains(body["body_bbox"], center):
        bx1, by1, bx2, by2 = crop.xyxy
        overlap = max(0, min(fx2, bx2) - max(fx1, bx1)) * max(0, min(fy2, by2) - max(fy1, by1))
        minimum_iou = .20
        if overlap / ((fx2 - fx1) * (fy2 - fy1) + (bx2 - bx1) * (by2 - by1) - overlap) >= minimum_iou:
            return "linked_by_head_geometry", {**face, "subject_id": subject}
    # Keep a standalone observation inspectable without asserting a common identity.
    return "unassociated", {**face, "subject_id": None}


def aicha_inputs(frame, packet):
    """Local RGB payload for Aicha. The image is deliberately outside the JSON contract."""
    if not same_frame(packet, frame):
        raise ValueError("Aicha's RGB and observations must refer to the same frame")
    body = packet["body"]
    inputs = deepcopy({**frame.metadata(), "subject_id": packet["subject_id"],
                       "torso_roi": body["torso_roi"] if body else None,
                       "observed_keypoints": [p for p in body["body_keypoints"] if p["state"] == "observed"] if body else [],
                       "movement_score": body["movement_score"] if body else None,
                       "movement_quality": body["movement_quality"] if body else None,
                       "pose_quality": body["pose_quality"] if body else None,
                       "frame_quality": packet["frame_quality"]})
    return {**inputs, "rgb": frame.rgb}


class WebcamObservations:
    def __init__(self, body, face=None, *, face_source="adapter", auxiliary=None, parallel=False, on_observation=None):
        self.body = body
        self.face = face
        self.face_source = face_source
        self.auxiliary = auxiliary
        self.parallel = parallel
        self.on_observation = on_observation
        self.stack = ExitStack()
        self.pool = None
        self.last_frame = None

    def __enter__(self):
        if self.parallel:
            self.pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=2))
        return self

    def __exit__(self, *exceptions):
        return self.stack.__exit__(*exceptions)

    def interrupt(self):
        if self.body is not None:
            self.body.interrupt()
        reset_face = getattr(self.face, "interrupt", None)
        if reset_face is not None:
            reset_face()

    def body_result(self, frame, quality):
        if self.body is None:
            return "unavailable", None, None, None, None, {}
        try:
            return ("available", *self.body(frame,quality=quality))
        except Exception as exc:
            self.body.interrupt()
            return f"error:{type(exc).__name__}", None, None, None, None, {}

    def face_result(self, frame, hint):
        if self.face is None:
            return "unavailable", None, None
        started = perf_counter()
        try:
            payload = self.face(frame, hint)
            if payload is None:
                return "unavailable", None, 1000 * (perf_counter() - started)
            if (isinstance(payload, dict) and all(key in payload for key in FRAME_FIELDS)
                    and not same_frame(payload, frame)):
                return "incompatible_frame", None, 1000 * (perf_counter() - started)
            return "available", adapt_face(payload, frame, source=self.face_source), 1000 * (perf_counter() - started)
        except Exception as exc:
            return f"error:{type(exc).__name__}", None, 1000 * (perf_counter() - started)

    def __call__(self, frame):
        start = perf_counter()
        session, index = frame.frame_id.rsplit(":", 1)
        index = int(index)
        if index < 0 or not number(frame.timestamp) or frame.timestamp < 0 or (
                self.last_frame is not None and (
                    session != self.last_frame[0] or index <= self.last_frame[1]
                    or frame.timestamp <= self.last_frame[2])):
            raise ValueError("Capture frames must progress monotonically within one session")
        self.last_frame = session, index, frame.timestamp
        quality = frame_quality(frame)
        if self.parallel and self.pool is None:
            raise RuntimeError("Use a context manager for parallel inference")
        if self.pool is not None:
            # Materialize the shared RGB once before handing the frame to two threads.
            _ = frame.rgb
            pending = self.pool.submit(self.face_result, frame, None)
            body_status, body, legacy, crop, body_ms, stages = self.body_result(frame,quality)
            waiting = perf_counter()
            face_status, face, face_ms = pending.result()
            wait_ms = 1000*(perf_counter() - waiting)
        else:
            body_status, body, legacy, crop, body_ms, stages = self.body_result(frame,quality)
            face_status, face, face_ms = self.face_result(frame, crop)
            wait_ms = 0.
        matching = perf_counter()
        association, face = associate(body, legacy, face, crop)
        stages["association_ms"] = 1000*(perf_counter() - matching)
        stages["face_join_wait_ms"] = wait_ms
        if association in {"subject_mismatch", "ambiguous_people"}:
            face_status = f"rejected:{association}"
        auxiliary = None
        auxiliary_ms = None
        if self.auxiliary is not None and body and body["body_detected"]:
            started = perf_counter()
            try:
                auxiliary = self.auxiliary(frame)
            except Exception as exc:
                auxiliary = {"status": f"error:{type(exc).__name__}"}
            auxiliary_ms = 1000 * (perf_counter() - started)
        packet = {
            "schema": PACKET, **frame.metadata(), "subject_id": body["subject_id"] if body else None,
            "frame_quality": quality, "body_status": body_status, "face_status": face_status,
            "association_status": association, "body": body, "face": face, "legacy_pose": legacy,
            "body_auxiliary": auxiliary,
            "timing": {**stages, "body_ms": body_ms, "face_ms": face_ms, "body_auxiliary_ms": auxiliary_ms,
                       "analysis_ms": 1000 * (perf_counter() - start)},
            "extensions": {
                "aicha": {"torso_roi": body["torso_roi"] if body else None,
                          "movement_score": body["movement_score"] if body else None,
                          "movement_level": body["movement_level"] if body else None,
                          "movement_quality": body["movement_quality"] if body else None,
                          "respiration_signal": None},
                "samia": {"psg": {"status": "unavailable", "signal": None}, "decision": None},
            },
        }
        if self.on_observation is not None:
            begin = perf_counter()
            self.on_observation(frame, packet)
            packet["timing"]["local_sink_ms"] = 1000*(perf_counter()-begin)
        return packet
