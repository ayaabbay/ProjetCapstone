import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts import syrip_infer
from src.models.operational_pose import CONFIG, COCO17, OperationalPose, PointFilter, PoseTracker


@pytest.fixture
def policy():
    return json.loads(CONFIG.read_text())


def detection():
    points = [[20+i*2,40+i, .9] for i in range(17)]
    return {"xyxy":[5.,10.,150.,180.],"score":.9,"points":points}


def test_missing_joint_is_held_then_expired_without_live_features(policy):
    tracker = PoseTracker(policy)
    first = tracker.update([detection()],0.,200,200)
    assert [p["name"] for p in first["joints"]] == list(COCO17)
    d = detection()
    d["points"][9][2] = .1
    second = tracker.update([d],.1,200,200)
    assert second["joints"][9]["state"] == "held"
    assert second["usable_joints"] == 16
    assert second["features"]["angles_deg"]["left_elbow"] is None
    third = tracker.update([d],.3,200,200)
    assert third["joints"][9]["xy"] is None
    json.dumps(third,allow_nan=False)


def test_ambiguity_loss_and_time_discontinuity_reset_track(policy):
    tracker = PoseTracker(policy)
    assert tracker.update([detection()],0,200,200)["tracking"] == "acquired"
    assert tracker.update([], .07,200,200)["tracking"] == "temporarily_missing"
    ambiguous = tracker.update([detection(),detection()],.10,200,200)
    assert ambiguous["detection"] == "ambiguous_multiple_people" and ambiguous["usable_joints"] == 0
    fresh = tracker.update([detection()],.12,200,200)
    assert fresh["tracking"] == "acquired" and fresh["subject_age"] == "unknown"
    assert tracker.update([detection()],2.,200,200)["tracking"] == "acquired"
    assert tracker.update([detection()],1.,200,200)["tracking"] == "acquired"
    assert tracker.update([detection()],1.01,300,200)["tracking"] == "acquired"


def test_possible_side_swap_does_not_replace_observations(policy):
    tracker = PoseTracker(policy)
    d = detection()
    d["points"][9],d["points"][10]=[32,54,.9],[110,54,.9]
    tracker.update([d],0.,200,200)
    d["points"][9],d["points"][10]=d["points"][10],d["points"][9]
    pose = tracker.update([d],.05,200,200)
    assert pose["joints"][9]["flag"] == "possible_side_swap"
    assert pose["joints"][9]["state"] == "held" and pose["joints"][9]["raw_xy"] == [110.,54.]


def test_filter_coordinates_and_video_clock(policy):
    for method in ("ema","one_euro"):
        cfg = {**policy["tracking"],"method":method}
        f = PointFilter([7,13],0.)
        np.testing.assert_array_equal(f.update([7,13],.033,100,cfg),[7,13])
        assert 7 < f.update([17,13],.066,100,cfg)[0] < 17
    clock = syrip_infer.VideoClock(25)
    assert [clock.timestamp(x) for x in (0,0,80,12,float("nan"))] == pytest.approx([0,.04,.08,.12,.16])


def test_invalid_image_and_reserved_file_are_rejected(tmp_path, monkeypatch):
    instance = object.__new__(OperationalPose)
    with pytest.raises(ValueError,match="H×W×3"):
        instance.process_rgb(np.zeros((12,12,4),np.uint8),0.)
    blocked = tmp_path/"test_manifest.csv"
    blocked.touch()
    monkeypatch.setattr(syrip_infer,"ROOT",tmp_path)
    with pytest.raises(ValueError,match="Reserved"):
        syrip_infer.approved_source(blocked)


def test_premature_decode_resets_and_writes_jsonl(policy,capsys):
    class Capture:
        count = 0
        def get(self,prop):
            return {cv2.CAP_PROP_FPS:30,cv2.CAP_PROP_FRAME_COUNT:12,cv2.CAP_PROP_POS_MSEC:0}.get(prop,0)
        def read(self):
            self.count += 1
            return (True,np.zeros((200,200,3),np.uint8)) if self.count==1 else (False,None)
    tracker = PoseTracker(policy)
    def process(frame,time):
        return {**tracker.update([detection()],time,200,200),"inference_ms":1.}
    args = SimpleNamespace(frames=12,video="dummy",webcam=None,show=False,render=True)
    syrip_infer.stream(Capture(),SimpleNamespace(tracker=tracker,process_bgr=process),args)
    terminal = capsys.readouterr()
    rows = [json.loads(line) for line in terminal.out.splitlines()]
    assert rows[0]["frame"] == 0 and rows[1]["event"]=="decode_interrupted"
    assert tracker.points == {}
