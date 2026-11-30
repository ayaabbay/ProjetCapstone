"""Local COCO17 inference and temporal filtering for a single person of unknown age."""

import math
from time import perf_counter

import numpy as np

from src.data.common import PROJECT_ROOT, checked_path, sha256
from src.data.syrip_finetuning import COCO17, load_model, predict, settings
from .pose_motion import PoseMotion

CONFIG = PROJECT_ROOT / "configs/yolo_syrip/operational.json"
EDGES = ((0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
         (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16))
POSTURES = ("supine", "prone", "lateral", "unknown")


def alpha(cutoff, dt):
    return -math.expm1(-2*math.pi*cutoff*dt)


class PointFilter:
    def __init__(self, coords, time):
        self.xy = self.raw = np.asarray(coords, dtype=float)
        self.derivative = np.zeros(2)
        self.time = time

    def update(self, coords, time, scale, cfg):
        dt = time - self.time
        if dt <= 0:
            return self.xy
        coords = np.asarray(coords, dtype=float)
        if cfg["method"] == "ema":
            gain = -math.expm1(-dt/cfg["ema_tau_seconds"])
        else:
            speed = (coords-self.raw)/(dt*scale)
            self.derivative += alpha(cfg["derivative_cutoff_hz"],dt)*(speed-self.derivative)
            gain = alpha(cfg["min_cutoff_hz"]+cfg["beta"]*np.linalg.norm(self.derivative),dt)
        self.xy = self.xy + gain*(coords-self.xy)
        self.raw, self.time = coords, time
        return self.xy


def box_diagonal(box):
    return max(1., float(np.linalg.norm(np.asarray(box[2:])-box[:2])))


def angle(a, b, c):
    u, v = a-b, c-b
    if not np.linalg.norm(u) or not np.linalg.norm(v):
        return None
    return math.degrees(math.atan2(abs(float(u[0]*v[1]-u[1]*v[0])), float(u@v)))


def features(points, previous, dt):
    actual = {i:np.asarray(p["xy"],float) for i,p in enumerate(points) if p["state"]=="observed"}
    def vector(a,b):
        return actual[b]-actual[a] if a in actual and b in actual else None
    shoulders, hips = vector(5,6), vector(11,12)
    torso = (actual[11]+actual[12]-actual[5]-actual[6])/2 if shoulders is not None and hips is not None else None
    scale = float(np.linalg.norm(torso)) if torso is not None else 0.
    def orientation(v):
        return math.degrees(math.atan2(v[1],v[0])) if v is not None and np.linalg.norm(v)>0 else None
    names = {"left_elbow":(5,7,9),"right_elbow":(6,8,10),"left_knee":(11,13,15),"right_knee":(12,14,16),
             "left_hip":(5,11,13),"right_hip":(6,12,14)}
    velocity = {COCO17[i]:((p-previous[i])/(scale*dt)).tolist()
                for i,p in actual.items() if i in previous and scale>1 and dt and dt>0}
    return {"torso_scale_px":scale if scale>1 else None,
            "angles_deg":{name:angle(*(actual[i] for i in idx)) if all(i in actual for i in idx) else None
                          for name,idx in names.items()},
            "orientations_deg_image":{"shoulders":orientation(shoulders),"hips":orientation(hips),"torso":orientation(torso)},
            "distances_torso":{f"{COCO17[a]}__{COCO17[b]}":float(np.linalg.norm(actual[a]-actual[b])/scale)
                               for a,b in EDGES if a in actual and b in actual and scale>1},
            "velocity_torso_per_second":velocity,"observed_mask":[i in actual for i in range(17)]},actual


def qualify_detections(detections, wh, threshold):
    accepted = []
    for d in detections:
        box = np.asarray(d["xyxy"],float)
        if (threshold <= float(d["score"]) <= 1. and box.shape==(4,) and np.isfinite(box).all()
                and ((box[2:]-box[:2])>=2).all() and (box[:2]<wh).all() and (box[2:]>0).all()):
            accepted.append(d)
    return accepted


class PoseTracker:
    def __init__(self, policy):
        self.policy = policy
        if policy["tracking"]["method"] not in ("ema","one_euro"):
            raise ValueError("Unknown filter")
        self.last_frame = None
        self.clear()

    def clear(self):
        self.points = {}
        self.box = self.last_subject = self.previous_at = None
        self.previous = {}

    def update(self, detections, time, width, height):
        if not math.isfinite(time) or time<0 or width<=0 or height<=0:
            raise ValueError("Invalid image dimensions or timestamp")
        cfg = self.policy["tracking"]
        changed_raster = getattr(self,"raster",None) != (width,height)
        if changed_raster or (self.last_frame is not None and (time<self.last_frame or time-self.last_frame>cfg["max_gap_seconds"])):
            self.clear()
        self.raster = width,height
        self.last_frame = time
        if self.last_subject is not None and time-self.last_subject>cfg["max_gap_seconds"]:
            self.clear()
        people = qualify_detections(detections,(width,height),self.policy["person_score"])
        status = {0:"no_person_detected",1:"single_person_age_unknown"}.get(len(people),"ambiguous_multiple_people")
        tracking = "untracked"
        box = score = None
        flagged = {}
        raw = np.zeros((17,3))
        if len(people)==1:
            person = people[0]
            box, score = person["xyxy"], float(person["score"])
            raw = np.asarray(person["points"],float)
            if raw.shape != (17,3):
                raise ValueError("Expected 17 COCO keypoint triplets")
            scale = box_diagonal(box)
            if self.box is not None:
                jump = np.linalg.norm((np.array(box[:2])+box[2:]-np.array(self.box[:2])-self.box[2:])/2)/scale
                if jump>cfg["box_max_jump"]:
                    self.clear()
                    tracking = "reset_subject_jump"
            valid = np.isfinite(raw).all(1)&(raw[:,2]>=self.policy["joint_score"])&(raw[:,2]<=1.)
            valid &= ((raw[:,:2]>=0)&(raw[:,:2]<[width,height])).all(1)
            for i in range(1,17,2):
                if not (valid[i] and valid[i+1] and i in self.points and i+1 in self.points):
                    continue
                old = np.array([self.points[j].raw for j in (i,i+1)])
                new = raw[i:i+2,:2]
                direct, swapped = np.linalg.norm(new-old,axis=1),np.linalg.norm(new-old[::-1],axis=1)
                if np.linalg.norm(old[0]-old[1])>.08*scale and (swapped<.6*direct).all():
                    flagged.update({i:"possible_side_swap",i+1:"possible_side_swap"})
            for i in np.flatnonzero(valid):
                old = self.points.get(i)
                if old and time-old.time<=cfg["joint_hold_seconds"] and np.linalg.norm(raw[i,:2]-old.raw)>cfg["joint_max_jump"]*scale:
                    flagged.setdefault(i,"incoherent_jump")
            if tracking=="untracked":
                tracking = "tracking" if self.box is not None else "acquired"
            self.box,self.last_subject = box,time
        else:
            valid = np.zeros(17,bool)
            if len(people)>1:
                self.clear()
            elif self.box is not None:
                tracking = "temporarily_missing"
        results = []
        for i,name in enumerate(COCO17):
            old = self.points.get(i)
            if valid[i] and i not in flagged:
                if old is None or time-old.time>cfg["joint_hold_seconds"]:
                    old = self.points[i] = PointFilter(raw[i,:2],time)
                xy = old.update(raw[i,:2],time,scale,cfg).tolist()
                state = "observed"
            elif old is not None and time-old.time<=cfg["joint_hold_seconds"]:
                xy,state = old.xy.tolist(),"held"
            else:
                xy,state = None,"missing"
            finite = np.isfinite(raw[i]).all() and len(people)==1
            results.append({"name":name,"xy":xy,"state":state,"score":float(raw[i,2]) if finite else None,
                            "raw_xy":raw[i,:2].tolist() if finite else None,"flag":flagged.get(i)})
        extraction,self.previous = features(results,self.previous,time-self.previous_at if self.previous_at is not None else None)
        self.previous_at = time
        usable = sum(p["state"]=="observed" for p in results)
        return {"schema":"nannycare.pose.v1","timestamp_s":time,"image_wh":[width,height],"box_xyxy":box,
                "person_score":score,"detection":status,"person_detections":len(people),"subject_age":"unknown",
                "tracking":tracking,"joints":results,"usable_joints":usable,
                "quality":{"observed_fraction":usable/17,"meaning":"heuristic point coverage"},
                "features":extraction,"posture":{"label":"unknown","status":"classifier_unavailable"}}


class OperationalPose:
    def __init__(self, policy, *, runtime_dir=None):
        self.policy = policy
        self.cfg = settings()
        self.cfg["image_size"] = policy["resolution"]
        path = checked_path(PROJECT_ROOT, policy["checkpoint"])
        if sha256(path)!=policy["sha256"]:
            raise ValueError("The selected checkpoint SHA-256 changed")
        self.model,self.digest = load_model(path,self.cfg,baseline=policy.get("baseline",False),runtime_dir=runtime_dir)
        self.tracker = PoseTracker(policy)
        self.motion = PoseMotion(policy["movement"])

    def interrupt(self):
        self.tracker.clear()
        self.motion.interrupt()

    def process_bgr(self, frame, time):
        pose, _ = self.process_bgr_profiled(frame, time)
        return pose

    def process_bgr_profiled(self, frame, time):
        if (not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8 or frame.ndim!=3
                or frame.shape[2]!=3 or not frame.size):
            raise ValueError("Expected a nonempty uint8 H×W×3 image")
        begin = perf_counter()
        result, detections = predict(self.model,frame,self.cfg,confidence=self.policy["person_score"])
        predicted = perf_counter()
        pose = self.tracker.update(detections,time,frame.shape[1],frame.shape[0])
        tracked = perf_counter()
        observation = self.motion.update(frame,pose)
        stages = {f"yolo_{k}_ms": result.speed.get(k) for k in ("preprocess", "inference", "postprocess")}
        stages.update(tracking_ms=1000*(tracked-predicted), movement_ms=1000*(perf_counter()-tracked))
        return {**observation,"checkpoint_sha256":self.digest,"inference_ms":1000*(predicted-begin)}, stages

    def process_rgb(self, image, time):
        return self.process_bgr(image[...,::-1].copy(),time) if isinstance(image,np.ndarray) and image.ndim==3 else self.process_bgr(image,time)
