import json
from queue import Empty

import cv2
import numpy as np
import pytest

from src.models.operational_pose import CONFIG, COCO17
from src.models.pose_motion import PoseMotion, background_transform
from src.models.pose_stream import Latest
from src.models.posture import ANATOMY_SIZE, anatomy, classify


def config():
    return json.loads(CONFIG.read_text())["movement"]


def observation(time, offset=0., *, visible=True, held=False, label="unknown", tracking="tracking"):
    return {"timestamp_s":time,"detection":"single_person_age_unknown" if visible else "no_person_detected",
            "tracking":tracking,"usable_joints":17 if visible and not held else 0,
            "box_xyxy":[70,40,130,130] if visible else None,
            "features":{"torso_scale_px":40 if visible else None,"angles_deg":{},"distances_torso":{},
                        "orientations_deg_image":{}},
            "joints":[{"name":name,"xy":[80+i+(offset if i<8 else -offset),65+i],"state":"observed" if visible and not held else "held"}
                      for i,name in enumerate(COCO17)],
            "quality":{"observed_fraction":float(visible and not held)},"posture":{"label":label}}


def test_temporal_score_uses_time_and_stops_on_gaps():
    frame = np.zeros((160,220,3),np.uint8)
    results = []
    for dt in (.04,.08):
        tracker = PoseMotion(config())
        trace = [tracker.update(frame,observation(n*dt,n*dt*24)) for n in range(30)]
        results.append(trace[-1]["movement_score"])
        assert trace[-1]["movement_quality"]["reference"]=="body_relative_only"
        assert trace[-1]["movement_joints"]
        paused = tracker.update(frame,observation(8.,2.))
        assert paused["movement_score"] is None and paused["events"]==[]
        held = tracker.update(frame,observation(8.05,held=True))
        assert not held["movement_joints"] and held["movement_level"]=="unknown"
        json.dumps(held,allow_nan=False)
    assert results[0]==pytest.approx(results[1],abs=1e-6)


def test_camera_translation_and_false_motion():
    rng = np.random.default_rng(42)
    src = (rng.random((160,220))>.91).astype(np.uint8)*255
    src = cv2.GaussianBlur(src,(3,3),0)
    affine = np.array([[1.,0.,4.],[0.,1.,-3.]])
    moved = cv2.warpAffine(src,affine,(220,160))
    alignment = background_transform(src,moved,[70,40,130,130],[1,1])
    assert alignment is not None
    np.testing.assert_allclose(alignment[:2,2],[4,-3],atol=.25)
    motion = PoseMotion(config())
    first = observation(0.)
    second = observation(.05)
    for j in second["joints"]:
        j["xy"] = [j["xy"][0]+4,j["xy"][1]-3]
    motion.update(cv2.cvtColor(src,cv2.COLOR_GRAY2BGR),first)
    end = motion.update(cv2.cvtColor(moved,cv2.COLOR_GRAY2BGR),second)
    assert end["movement_quality"]["reference"]=="background_compensated"
    assert max(np.linalg.norm(p["delta_torso"]) for p in end["movement_joints"].values())<.02


def test_hysteresis_and_missing_tracking_are_distinct():
    frame = np.zeros((160,220,3),np.uint8)
    p = PoseMotion(config())
    events = []
    for t in np.linspace(0,1.5,31):
        events.extend(e["type"] for e in p.update(frame,observation(t))["events"])
    assert events.count("low_movement")==1 and events.count("unknown_posture")==1
    for t in np.linspace(1.55,2.4,18):
        out=p.update(frame,observation(t,visible=False))
        events.extend(e["type"] for e in out["events"])
        assert out["movement_score"] is None
    for t in np.linspace(2.45,3.15,15):
        events.extend(e["type"] for e in p.update(frame,observation(t))["events"])
    assert events.count("tracking_lost")==1
    assert events.count("subject_not_visible")==1
    assert events.count("tracking_recovered")==1


def test_posture_changes_require_validated_labels():
    frame = np.zeros((160,220,3),np.uint8)
    p = PoseMotion(config())
    events = []
    for n in range(31):
        output = p.update(frame,observation(n/20,label="supine" if n<15 else "prone"))
        events.extend(e["type"] for e in output["events"])
        assert output["posture_confidence"] is None
        assert output["posture"]["label"]=="unknown"
    assert "posture_changed" not in events
    p = PoseMotion(config())
    found = [e for n in range(31) for e in p.update(frame,observation(n/20,label="supine" if n<15 else "prone"),
                                                    posture_validated=True)["events"] if e["type"]=="posture_changed"]
    assert [(e["previous"],e["current"]) for e in found]==[("supine","prone")]


def test_high_movement_persists_and_tracking_jump_does_not_become_motion():
    frame = np.zeros((160,220,3),np.uint8)
    p = PoseMotion(config())
    good = [p.update(frame,observation(n/20,n*2.5)) for n in range(36)]
    assert sum(e["type"]=="high_movement" for row in good for e in row["events"])==1
    jump = p.update(frame,observation(1.8,400.,tracking="reset_subject_jump"))
    assert jump["movement_level"]=="unknown" and jump["movement_score"] is None
    events = [e["type"] for n in range(37,55) for e in p.update(frame,observation(n/20,held=True))["events"]]
    assert events.count("low_pose_quality")==1 and "low_movement" not in events


def test_bounded_latest_mailbox_and_abstention():
    m = Latest()
    for n in range(5):
        m.push(n)
    assert m.pop()==4 and m.replaced==4
    with pytest.raises(Empty):
        m.pop()
    p = observation(0.,held=True)
    vector = anatomy(p)
    assert len(vector)==ANATOMY_SIZE and np.isfinite(vector).all() and not vector.any()
    cfg = {"classes":["supine","prone","lateral"],"minimum_confidence":.7}
    assert classify([.5,.2,.3],cfg)=="unknown"
    assert classify([.2,.75,.05],cfg)=="prone"
