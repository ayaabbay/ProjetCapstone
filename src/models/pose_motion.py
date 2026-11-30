"""Experimental movement summaries from temporally adjacent observations."""

from collections import deque

import cv2
import numpy as np


def background_transform(previous, current, box, factor_xy):
    """Estimate global image motion from points outside the previous subject box."""
    mask = np.full(previous.shape, 255, np.uint8)
    a, b = np.asarray(box,dtype=float).reshape(2,2)*factor_xy
    a, b = (a-8).astype(int), (b+8).astype(int)
    cv2.rectangle(mask,tuple(a),tuple(b),0,-1)
    corners = cv2.goodFeaturesToTrack(previous,48,.025,8,mask=mask)
    if corners is None or len(corners)<9:
        return None
    moved, found, errors = cv2.calcOpticalFlowPyrLK(previous,current,corners,None,maxLevel=2)
    if moved is None:
        return None
    good = (found.ravel()==1)&(errors.ravel()<24)
    src, dst = corners[good,0], moved[good,0]
    if len(src)<9:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=1.8)
    if matrix is None or not np.isfinite(matrix).all() or inliers.sum()<8 or inliers.mean()<.65:
        return None
    used = src[inliers.ravel()>0]
    if (np.ptp(used,axis=0) < .24*np.asarray(previous.shape[::-1])).any():
        return None
    if not .8 < np.linalg.norm(matrix[:,0]) < 1.25:
        return None
    transform = np.vstack((matrix,[0,0,1]))
    scale = np.diag([*factor_xy,1.])
    return np.linalg.inv(scale)@transform@scale


class Latch:
    def __init__(self):
        self.value = self.candidate = None
        self.since = None

    def update(self, candidate, now, duration):
        if candidate != self.candidate:
            self.candidate, self.since = candidate,now
        if candidate != self.value and now-self.since >= duration:
            self.value = candidate
            return True
        return False


class PoseMotion:
    def __init__(self, config):
        self.cfg = config
        self.window = deque()
        self.last = None
        self.observable = 0.
        self.activity = Latch()
        self.visibility = Latch()
        self.absence = Latch()
        self.low_quality = Latch()
        self.had_stable_track = False
        self.was_lost = False
        self.last_time = None
        self.posture = Latch()
        self.posture_start = None
        self.previous_known_posture = None

    def interrupt(self):
        self.last = None
        self.window.clear()
        self.activity = Latch()
        self.visibility = Latch()
        self.absence = Latch()
        self.low_quality = Latch()
        self.posture = Latch()
        self.posture_start = self.previous_known_posture = None
        self.last_time = None

    def update(self, frame, pose, *, posture_validated=False):
        now = pose["timestamp_s"]
        cfg = self.cfg
        if self.last_time is not None and (now<self.last_time or now-self.last_time>cfg["max_gap_seconds"]):
            self.interrupt()
        self.last_time = now
        visible = pose["detection"]=="single_person_age_unknown"
        events = []
        def event(kind, **values):
            events.append({"type":kind,"timestamp_s":now,**values})
        if self.visibility.update(visible,now,cfg["status_persistence_seconds"]):
            if visible:
                if self.was_lost:
                    event("tracking_recovered")
                self.had_stable_track = True
                self.was_lost = False
            else:
                if self.had_stable_track:
                    event("tracking_lost")
                    self.was_lost = True
        absent = pose["detection"]=="no_person_detected"
        if self.absence.update(absent,now,cfg["status_persistence_seconds"]) and absent:
            event("subject_not_visible")
        low_quality = visible and pose["usable_joints"]<cfg["minimum_usable_joints"]
        if self.low_quality.update(low_quality,now,cfg["status_persistence_seconds"]) and low_quality:
            event("low_pose_quality")
        label = pose["posture"]["label"] if posture_validated and visible else "unknown"
        if not visible:
            self.posture = Latch()
            self.posture_start = self.previous_known_posture = None
        elif self.posture.update(label,now,cfg["status_persistence_seconds"]):
            self.posture_start = self.posture.since
            if label=="unknown":
                event("unknown_posture")
            elif self.previous_known_posture is not None and label != self.previous_known_posture:
                event("posture_changed",previous=self.previous_known_posture,current=label)
            self.previous_known_posture = label if label!="unknown" else None
        actual = {j["name"]:np.asarray(j["xy"],dtype=float) for j in pose["joints"] if j["state"]=="observed"}
        scale = pose["features"]["torso_scale_px"]
        ready = visible and scale is not None and len(actual)>=cfg["min_joints"]
        sample = None
        camera = "unavailable"
        reason = "insufficient_observed_pose"
        estimated = {}
        if ready:
            h,w = frame.shape[:2]
            small = cv2.resize(frame,(min(240,w),max(1,round(h*min(240,w)/w))),interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
            factor = np.asarray(gray.shape[::-1])/np.array([w,h])
            if self.last is not None and pose["tracking"]=="tracking":
                then, old, old_gray, old_box, old_scale = self.last
                dt = now-then
                shared = [key for key in actual if key in old]
                if 0 < dt <= cfg["max_gap_seconds"] and old_gray.shape==gray.shape and len(shared)>=cfg["min_joints"] and .67<=scale/old_scale<=1.5:
                    transform = background_transform(old_gray,gray,old_box,factor)
                    prior = np.asarray([old[j] for j in shared])
                    current = np.asarray([actual[j] for j in shared])
                    if transform is not None:
                        expected = (np.c_[prior,np.ones(len(prior))]@transform.T)[:,:2]
                        displacement = current-expected
                        camera = "background_compensated"
                    else:
                        displacement = current-prior
                        displacement -= np.median(displacement,axis=0)
                        camera = "body_relative_only"
                    relative = displacement/((old_scale+scale)/2)
                    lengths = np.linalg.norm(relative,axis=1)
                    keep = lengths<=cfg["max_residual_torso"]
                    # A broadly implausible jump is an unobservable interval.
                    if keep.sum()>=cfg["min_joints"] and keep.mean()>=.7:
                        estimated = {j:{"delta_torso":d.tolist(),"velocity_torso_per_second":(d/dt).tolist()}
                                     for j,d,good in zip(shared,relative,keep,strict=True) if good}
                        sample = float(np.quantile(lengths[keep],.75)/dt)
                        self.observable += dt
                        self.window.append((now,dt,sample,camera))
                        reason = None
                    else:
                        reason = "incoherent_displacements"
                else:
                    reason = "no_compatible_previous_observation"
            self.last = (now,actual,gray,pose["box_xyxy"],scale)
        else:
            self.last = None
        if sample is None:
            self.window.clear()
            self.activity = Latch()
        while self.window and (now-self.window[0][0]>cfg["window_seconds"] or self.window[0][3]!=camera):
            self.window.popleft()
        duration = sum(r[1] for r in self.window)
        score = sum(r[1]*r[2] for r in self.window)/duration if duration>=cfg["min_window_seconds"] else None
        if score is not None:
            old_level = self.activity.value
            level = ("high" if score>=cfg["high_enter"] or (old_level=="high" and score>=cfg["high_exit"])
                     else "low" if score<=cfg["low_enter"] or (old_level=="low" and score<=cfg["low_exit"])
                     else "moderate")
            if self.activity.update(level,now,cfg["activity_persistence_seconds"]) and level in ("high","low"):
                event(f"{level}_movement",reference=camera)
        return {**pose,"posture":{**pose["posture"],"label":label},
                "posture_confidence":pose["posture"].get("confidence") if label!="unknown" else None,
                "posture_duration_seconds":now-self.posture_start if label!="unknown" and self.posture.value==label else None,
                "movement_score":score,"movement_level":self.activity.value or "unknown",
                "movement_quality":{"reference":camera,"matched_joints":len(estimated),"reason":reason,
                                    "window_observable_seconds":duration,"total_observable_seconds":self.observable},
                "movement_joints":estimated,"tracking_status":pose["tracking"],
                "signal_quality":pose["quality"],"events":events,"clinical_status":"not_assessed"}
