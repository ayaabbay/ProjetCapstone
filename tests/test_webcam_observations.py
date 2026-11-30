"""Synthetic contract and synchronization fixtures. No capture or reserved data."""

import json

import numpy as np
import pytest

from scripts.nannycare_webcam import run_capture
from src.models.operational_pose import CONFIG, PoseTracker
from src.models.pose_motion import PoseMotion
from src.models.webcam_contract import BODY, BODY_FIELDS, FACE, PACKET, FrameClock, PixelCrop, adapt_face
from src.models.webcam_observations import BodyAdapter, WebcamObservations


BOX = [20, 8, 115, 114]
POSE = [[60, 30], [58, 28], [63, 28], [51, 30], [69, 30], [48, 50], [72, 50],
        [42, 64], [78, 64], [40, 72], [80, 72], [49, 78], [71, 78], [51, 91],
        [69, 91], [52, 104], [68, 104]]


def person(hidden=()):
    return {"xyxy": BOX, "score": .8, "points": [[*xy, .1 if i in hidden else .95] for i, xy in enumerate(POSE)]}


class FakeBody:
    """Actual tracking and movement logic driven by deterministic detections."""

    def __init__(self, detections):
        cfg = json.loads(CONFIG.read_text())
        self.tracker = PoseTracker(cfg)
        self.motion = PoseMotion(cfg["movement"])
        self.detections = iter(detections)
        self.frames = []

    def interrupt(self):
        self.tracker.clear()
        self.motion.interrupt()

    def process_rgb(self, rgb, ts):
        self.frames.append(rgb)
        pose = self.tracker.update(next(self.detections), ts, rgb.shape[1], rgb.shape[0])
        return {**self.motion.update(rgb[..., ::-1].copy(), pose), "inference_ms": .1}


def new_frame(clock, t=0., light=110):
    frame = np.full((120, 140, 3), light, np.uint8)
    frame[0, 0] = [3, 2, 1]
    return clock.from_bgr(frame, clock.origin + t)


def fake_face(frame, *, detected=True, subject=None, box=(47, 17, 73, 42)):
    return {
        **frame.metadata(), "schema": FACE, "subject_id": subject,
        "face_detected": detected, "face_count": int(detected), "face_bbox": list(box) if detected else None,
        "facial_landmarks": [[60, 30]] + [None] * 67 if detected else [None] * 68,
        "visibility_mask": [True] + [None] * 67 if detected else [None] * 68,
        "landmark_confidences": [.9] + [None] * 67 if detected else [None] * 68,
        "face_obstruction": None, "nose_visibility": True if detected else None, "mouth_visibility": None,
        "face_quality": None, "inference_latency_ms": .2,
    }


@pytest.mark.parametrize("parallel", (False, True))
def test_same_rgb_frame_legacy_contract_and_association(parallel):
    model = FakeBody([[person()]])
    frame = new_frame(FrameClock())
    seen = []

    def simulated_face(current, crop):
        seen.append((current, crop))
        return fake_face(current)

    with WebcamObservations(BodyAdapter(model), simulated_face, face_source="simulated_test", parallel=parallel) as pipeline:
        packet = json.loads(json.dumps(pipeline(frame), allow_nan=False))
    body, face = packet["body"], packet["face"]
    assert seen[0][0] is frame and model.frames[0] is frame.rgb
    assert not frame.rgb.flags.writeable and frame.rgb[0, 0].tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        frame.rgb.flags.writeable = True
    assert (seen[0][1] is None) == parallel
    assert packet["schema"] == PACKET and body["schema"] == BODY and set(BODY_FIELDS) <= set(body)
    assert packet["legacy_pose"]["schema"] == "nannycare.pose.v1"
    assert packet["association_status"] == "linked_by_head_geometry"
    assert body["subject_id"] == face["subject_id"] == packet["subject_id"]
    assert body["body_keypoints"][0]["raw_xy"] == [60, 30]
    assert body["body_keypoints"][0]["xy_normalized"] == pytest.approx([60 / 140, 30 / 120])
    assert face["source"] == "simulated_test"
    assert face["facial_landmarks_normalized"][0] == pytest.approx([60 / 140, 30 / 120])
    assert len(body["visibility_mask"]) == 17
    assert len(face["visibility_mask"]) == 68
    assert packet["extensions"]["aicha"]["torso_roi"] == body["torso_roi"]
    assert packet["extensions"]["samia"]["psg"] == {"status": "unavailable", "signal": None}
    assert body["posture"] == "unknown" and body["posture_confidence"] is None
    assert body["movement_score"] is None


def test_partial_occlusion_and_lost_tracking_distinguish_held_from_observed():
    model = FakeBody([[person()], [person(set(range(5)) | {5})], [], [], [person()]])
    clock = FrameClock()
    with WebcamObservations(BodyAdapter(model)) as pipeline:
        packets = [pipeline(new_frame(clock, t)) for t in (0., .08, .14, 1.0, 1.1)]
    first, partial, missing, lost, recovered = [p["body"] for p in packets]
    assert first["face_candidate"] and first["torso_roi"]
    assert partial["face_candidate"] is None and partial["torso_roi"] is None
    assert partial["body_keypoints"][0]["state"] == "held"
    assert partial["body_keypoints"][0]["xy"] == first["body_keypoints"][0]["xy"]
    assert partial["visibility_mask"][0] is False
    assert missing["body_detected"] is False and missing["body_keypoints"][0]["state"] == "held"
    assert lost["body_keypoints"][0]["state"] == "unavailable"
    assert lost["body_keypoints"][0]["xy"] is None
    assert lost["subject_id"] is None and recovered["subject_id"] != first["subject_id"]
    assert all(p["face_status"] == "unavailable" for p in packets)


def test_stable_prone_does_not_publish_legacy_unknown_as_body_event():
    clock = FrameClock()
    adapter = BodyAdapter(FakeBody([[person()]] * 4), posture_classifier=lambda _: ("prone", .95))
    with WebcamObservations(adapter) as pipeline:
        packets = [pipeline(new_frame(clock, t)) for t in (0., .2, .4, .6)]
    packet = packets[-1]
    body = packet["body"]
    assert packets[-2]["body"]["posture"] == "unknown"
    assert body["posture"] == "prone" and body["posture_available"]
    assert body["posture_events"] == [
        {"type": "posture_observed", "timestamp_s": packet["timestamp"],
         "previous": None, "current": "prone"}
    ]
    assert packet["legacy_pose"]["posture"]["label"] == "unknown"
    legacy_unknown = {"type": "unknown_posture", "timestamp_s": packet["timestamp"]}
    assert legacy_unknown in packet["legacy_pose"]["events"]
    assert legacy_unknown not in body["events"]


def test_stable_posture_is_invalidated_on_loss_and_restarts_on_new_track():
    clock = FrameClock()
    detections = [[person()]] * 4 + [[]] * 4 + [[person()]] * 4
    adapter = BodyAdapter(FakeBody(detections), posture_classifier=lambda _: ("prone", .95))
    times = (0., .2, .4, .6, .7, .9, 1.1, 1.3, 1.4, 1.6, 1.8, 2.)
    with WebcamObservations(adapter) as pipeline:
        bodies = [pipeline(new_frame(clock, t))["body"] for t in times]
    assert bodies[3]["posture"] == "prone"
    assert bodies[4]["tracking_status"] == "temporarily_missing"
    assert all(b["subject_id"] is None for b in bodies[4:8])
    assert {"tracking_lost", "subject_not_visible"} <= {e["type"] for e in bodies[7]["events"]}
    assert bodies[8]["tracking_status"] == "acquired"
    assert bodies[8]["subject_id"] and bodies[8]["subject_id"] != bodies[3]["subject_id"]
    for body in bodies[4:-1]:
        assert body["posture"] == "unknown" and not body["posture_available"]
        assert body["posture_confidence"] is None and body["posture_duration"] is None
        assert not body["posture_events"]
    assert bodies[-1]["posture"] == "prone" and bodies[-1]["posture_available"]
    assert bodies[-1]["subject_id"] == bodies[8]["subject_id"]
    assert bodies[-1]["posture_events"][0]["previous"] is None


@pytest.mark.parametrize(
    "detections, detected, association, keep_face",
    [([person()], False, "not_applicable", True), ([], True, "face_only", True),
     ([person(), person()], True, "ambiguous_people", False), ([], False, "not_applicable", True)],
)
def test_body_and_face_can_be_independently_unobserved(detections, detected, association, keep_face):
    def face(frame, hint):
        return fake_face(frame, detected=detected)
    with WebcamObservations(BodyAdapter(FakeBody([detections])), face, face_source="simulated_test") as pipeline:
        packet = pipeline(new_frame(FrameClock(), light=5))
    assert packet["body"]["body_detected"] == (len(detections) == 1)
    assert packet["frame_quality"]["low_light"]
    assert (packet["face"] is not None) == keep_face
    assert packet["association_status"] == association
    if packet["face"] is not None:
        assert packet["face"]["subject_id"] is None
        assert packet["face"]["face_obstruction"] is None
    assert packet["extensions"]["aicha"]["respiration_signal"] is None


@pytest.mark.parametrize("field,value", (("frame_id", "old"), ("timestamp", 10), ("image_width", 41)))
def test_different_frame_observations_are_discarded(field, value):
    def face(frame, hint):
        return {**fake_face(frame), field: value}
    with WebcamObservations(BodyAdapter(FakeBody([[person()]])), face) as pipeline:
        packet = pipeline(new_frame(FrameClock()))
    assert packet["face_status"] == "incompatible_frame"
    assert packet["face"] is None and packet["body"]["body_detected"]


def test_mismatched_subject_and_nonoverlapping_face_do_not_join():
    model = BodyAdapter(FakeBody([[person()], [person()]]))
    clock = FrameClock()

    def face(frame, hint):
        return (fake_face(frame, subject="other-person") if frame.timestamp == 0
                else fake_face(frame, box=(91, 52, 111, 83)))

    with WebcamObservations(model, face) as pipeline:
        mismatch = pipeline(new_frame(clock))
        distant = pipeline(new_frame(clock, .10))
    assert mismatch["association_status"] == "subject_mismatch" and mismatch["face"] is None
    assert distant["association_status"] == "unassociated" and distant["face"]["subject_id"] is None


def test_crop_offsets_inverse_and_clipping():
    frame = new_frame(FrameClock())
    crop = PixelCrop.inside([-4, 12.2, 16.2, 200], frame, minimum=8)
    assert crop.xyxy == (0, 12, 17, 120)
    p = [2.25, 24.5]
    assert crop.to_frame(crop.from_frame(p)) == p
    assert crop.rgb(frame).shape == (108, 17, 3)
    props = crop.describe(frame)
    np.testing.assert_allclose(np.array(props["crop_to_frame"]) @ props["frame_to_crop"], np.eye(3))
    assert props["xyxy_normalized"] == pytest.approx([0, .1, 17 / 140, 1])
    assert PixelCrop.inside([138, 116, 175, 150], frame, minimum=24) is None


def test_multiple_faces_report_ambiguity_without_choosing_one():
    def face(frame, hint):
        return {**fake_face(frame, detected=False), "face_count": 2}

    with WebcamObservations(BodyAdapter(FakeBody([[person()]])), face) as pipeline:
        packet = pipeline(new_frame(FrameClock()))
    assert packet["association_status"] == "ambiguous_faces"
    assert packet["face"]["subject_id"] is None and not packet["face"]["face_detected"]
    assert packet["face"]["face_count"] == 2


@pytest.mark.parametrize("field,value", (
    ("facial_landmarks", [[141, 1]] + [None] * 67),
    ("landmark_confidences", [float("nan")] + [None] * 67),
    ("visibility_mask", [True, True] + [None] * 66),
    ("face_obstruction", .9),
    ("face_count", 2),
))
def test_face_rejects_invalid_contract(field, value):
    frame = new_frame(FrameClock())
    with pytest.raises(ValueError):
        adapt_face({**fake_face(frame), field: value}, frame, source="simulated_test")


def test_faceless_producer_and_body_failure_are_isolated():
    def failed_face(frame, hint):
        raise RuntimeError("error in facial module")

    def simulated_face(frame, hint):
        return fake_face(frame)

    clock = FrameClock()
    with WebcamObservations(BodyAdapter(FakeBody([[person()]])), failed_face) as pipeline:
        first = pipeline(new_frame(clock))
    assert first["face_status"] == "error:RuntimeError" and first["body"]["body_detected"]
    with WebcamObservations(BodyAdapter(FakeBody([])), simulated_face) as pipeline:
        second = pipeline(new_frame(clock, .1))
    assert second["body_status"] == "error:StopIteration" and second["association_status"] == "face_only"
    assert second["face"]["subject_id"] is None
    with WebcamObservations(None, simulated_face) as pipeline:
        a = new_frame(clock, .2)
        third = pipeline(a)
        with pytest.raises(ValueError):
            pipeline(a)
        with pytest.raises(ValueError):
            pipeline(new_frame(FrameClock(), 10.))
    assert third["body_status"] == "unavailable" and third["association_status"] == "face_only"


def test_one_camera_read_per_packet_and_monotone_clock():
    class Camera:
        reads = 0

        def read(self):
            self.reads += 1
            return True, np.full((80, 80, 3), 80, np.uint8)

    camera = Camera()
    out = []
    with WebcamObservations(None) as pipeline:
        summary = run_capture(camera, FrameClock(), pipeline, 4, out.append)
    assert camera.reads == summary["frames"] == len(out) == 4
    assert len({p["frame_id"] for p in out}) == 4
    assert all(a["timestamp"] < b["timestamp"] for a, b in zip(out, out[1:]))
    assert summary["fps_after_first"] > 0


def test_wiame_example_loads_once_and_remaps_mock_decoding():
    from src.models.webcam_contract import FrameClock
    from src.models.wiame_adapter import FaceDetection, WiameAdapter

    calls = []
    model = object()

    def load():
        calls.append("load")
        return model

    def detect(backend, rgb, hint):
        assert backend is model and not rgb.flags.writeable
        calls.append("detect")
        return [FaceDetection((47, 17, 73, 42))]

    def preprocess(rgb, detection):
        assert detection.bbox_xyxy == (47, 17, 73, 42)
        return rgb[17:42, 47:73], np.array([[2,0,50], [0,2,20], [0,0,1]])

    def infer(backend, tensor):
        assert backend is model and tensor.shape == (25, 26, 3)
        return object()

    def decode(_raw):
        return {"facial_landmarks": [[5,5], [500,5]] + [None]*66,
                "visibility_mask": [True, True] + [None]*66,
                "landmark_confidences": [.7, .8] + [None]*66}

    adapter = WiameAdapter(load_backend=load, detect=detect, prepare=preprocess, infer=infer, decode=decode,
                           source="simulated_test")
    clock = FrameClock()
    with WebcamObservations(BodyAdapter(FakeBody([[person()], [person()]])), adapter,
                            face_source=adapter.source, parallel=True) as pipeline:
        packets = [pipeline(new_frame(clock, t)) for t in (.1,.2)]
    assert calls == ["load", "detect", "detect"]
    for packet in packets:
        face = packet["face"]
        assert packet["association_status"] == "linked_by_head_geometry"
        assert face["source"] == "simulated_test"
        assert face["facial_landmarks"][:2] == [[60,30], None]
        assert face["visibility_mask"][:2] == [True, False]
        assert face["landmark_confidences"][:2] == [.7, None]
        assert face["face_obstruction"] is None


def test_aicha_rgb_references_same_frame_and_geometry_cannot_mutate_packet():
    from src.models.webcam_observations import aicha_inputs

    frame = new_frame(FrameClock())
    seen = []

    def consume(shared, packet):
        inputs = aicha_inputs(shared, packet)
        assert inputs["rgb"] is frame.rgb and inputs["frame_id"] == frame.frame_id
        assert not inputs["rgb"].flags.writeable and len(inputs["observed_keypoints"]) == 17
        inputs["torso_roi"]["xyxy"][0] = -20
        seen.append(inputs)

    with WebcamObservations(BodyAdapter(FakeBody([[person()]])), on_observation=consume) as pipeline:
        packet = pipeline(frame)
    assert len(seen) == 1 and packet["body"]["torso_roi"]["xyxy"][0] >= 0
    assert packet["timing"]["local_sink_ms"] >= 0
    with pytest.raises(ValueError):
        aicha_inputs(new_frame(FrameClock()), packet)


def test_async_capture_discards_stale_frames_and_preserves_capture_ids():
    from time import sleep

    class Camera:
        def read(self):
            sleep(.001)
            return True, np.zeros((60,60,3), np.uint8)

    out = []

    def serialize(packet):
        sleep(.012)
        out.append(json.dumps(packet, allow_nan=False))

    with WebcamObservations(None) as pipeline:
        stats = run_capture(Camera(), FrameClock(), pipeline, 5, serialize, asynchronous=True)
    indexes = [int(json.loads(item)["frame_id"].rsplit(":",1)[1]) for item in out]
    assert stats["frames"] == 5 and stats["capture_queue_replaced"] > 0
    assert len(set(indexes)) == 5 and indexes[-1]-indexes[0] > 4
    assert stats["stage_p50_p95_ms"]["json_and_output_ms"][0] > 0


def test_common_display_paints_simulated_face_without_requiring_gui(monkeypatch):
    from scripts import nannycare_webcam as cli

    frame = new_frame(FrameClock())
    with WebcamObservations(BodyAdapter(FakeBody([[person()]])),
                            lambda frame, crop: fake_face(frame), face_source="simulated_test") as pipeline:
        packet = pipeline(frame)
    frames = []
    monkeypatch.setattr(cli.cv2, "imshow", lambda name, canvas: frames.append(canvas))
    monkeypatch.setattr(cli.cv2, "waitKey", lambda duration: -1)
    before, gui, quit_requested = cli.render(frame.bgr, packet, 24., 36.)
    assert len(frames) == 1 and frames[0].shape == frame.bgr.shape
    assert not np.array_equal(frames[0], frame.bgr) and not quit_requested
    assert min(before, gui) >= 0
