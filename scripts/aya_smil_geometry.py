"""Experimental local SMIL rendering with rigid-plane contact screening."""

import argparse
from collections import Counter
import io
import json
import pickle
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts.mini_posture_geometry import smil_parameters
from src.data.common import require_local, sha256
from src.data.mini_pose import SOURCE, partition
from src.data.syrip_release import verified_bytes

ARCHIVE = ROOT/"weights/smil-fraunhofer-official.zip"
DIGEST = "f338888f990ce013f5d36d5e26ffaf9882b947ac0ab80cbda2ef944215f9e213"
LABELS = ("supine","prone","left_lateral","right_lateral")


class LegacyArray:
    """Inert holder for numeric fields in the two legacy Chumpy containers."""


class ModelArrays(pickle.Unpickler):
    allowed = {("__builtin__","set"):set, ("numpy","dtype"):np.dtype, ("numpy","ndarray"):np.ndarray,
               ("numpy.core.multiarray","_reconstruct"):np._core.multiarray._reconstruct,
               ("scipy.sparse.csc","csc_matrix"):sparse.csc_matrix,
               ("chumpy.ch","Ch"):LegacyArray, ("chumpy.reordering","Select"):LegacyArray}

    def find_class(self, module, name):
        if (module,name) not in self.allowed:
            raise pickle.UnpicklingError(f"Unexpected official model object {module}.{name}")
        return self.allowed[module,name]


class Smil:
    def __init__(self):
        if sha256(ARCHIVE)!=DIGEST:
            raise ValueError("Unexpected SMIL archive")
        with zipfile.ZipFile(ARCHIVE) as archive:
            data = ModelArrays(io.BytesIO(archive.read("smil/smil_web.pkl")),encoding="latin1").load()
        packed = data["shapedirs"]
        self.shapes = packed.a.x.reshape(-1)[packed.idxs].reshape(packed.preferred_shape).astype(np.float32)
        self.faces = data["f"].astype(np.int32)
        self.weights = data["weights"].astype(np.float32)
        self.pose_dirs = data["posedirs"].astype(np.float32)
        self.template = data["v_template"]
        self.regressor = data["J_regressor"]
        self.parents = data["kintree_table"][0].tolist()
        if (self.shapes.shape!=(6890,3,20) or self.pose_dirs.shape!=(6890,3,207)
                or self.weights.shape!=(6890,24) or data["bs_type"]!="lrotmin" or data["bs_style"]!="lbs"):
            raise ValueError("Unexpected SMIL geometry")

    def skin(self, shape, rotations):
        rest = self.template+self.shapes@shape.astype(np.float32)
        joints = self.regressor@rest
        transforms = np.zeros((24,4,4))
        transforms[:,3,3]=1
        transforms[0,:3,:3],transforms[0,:3,3] = rotations[0],joints[0]
        for child,parent in enumerate(self.parents[1:],1):
            transforms[child,:3,:3] = rotations[child]
            transforms[child,:3,3] = joints[child]-joints[parent]
            transforms[child] = transforms[parent]@transforms[child]
        moved = transforms[:,:3,3].copy()
        transforms[:,:3,3] -= np.einsum("nij,nj->ni",transforms[:,:3,:3],joints)
        posed = rest+self.pose_dirs@(rotations[1:]-np.eye(3)).reshape(-1).astype(np.float32)
        blended = (self.weights@transforms[:,:3].reshape(24,12).astype(np.float32)).reshape(-1,3,4)
        vertices = np.einsum("nij,nj->ni",blended[:,:,:3],posed)+blended[:,:,3]
        return vertices,moved


def unit(values):
    norm = np.linalg.norm(values)
    if norm<1e-8:
        raise ValueError("Degenerate anatomical axis")
    return values/norm


def body_axes(joints, sign):
    head = unit(joints[12]-joints[0])
    left = (joints[16]-joints[17]+joints[1]-joints[2])/2
    left = unit(left-(left@head)*head)
    return np.array([left,head,sign*unit(np.cross(left,head))]).T


def oriented(axes,label):
    front = np.array({"supine":[0,0,1],"prone":[0,0,-1],
                      "left_lateral":[1,0,0],"right_lateral":[-1,0,0]}[label])
    head = np.array([0,1,0])
    left = np.sign(np.linalg.det(axes))*np.cross(head,front)
    if label.endswith("lateral") and left[2]*(-1 if label.startswith("left") else 1)<0:
        front,left = -front,-left
    return np.array([left,head,front]).T@axes.T


def orientation_agrees(axes,root,label):
    side,head,front = (root@axes)[2]
    if abs(head)>.4:
        return False
    if label=="supine":
        return front>.8
    if label=="prone":
        return front<-.8
    return abs(front)<.4 and side*(-1 if label=="left_lateral" else 1)>.8


def support(vertices, weights):
    near = vertices[:,2]<=.012
    part = weights.argmax(axis=1)
    zones = {"torso":(3,6,9,12,13,14,16,17), "pelvis":(0,1,2),"head":(15,),
             "limbs":(4,5,7,8,10,11,18,19,20,21,22,23)}
    contacts = {name:int((near&np.isin(part,ids)).sum()) for name,ids in zones.items()}
    if vertices[:,2].min()<-1e-8 or near.sum()<18 or min(contacts["torso"],contacts["pelvis"])<3:
        return None
    hull = cv2.convexHull(vertices[near,:2].astype(np.float32))
    if cv2.contourArea(hull)<.00025:
        return None
    margin = cv2.pointPolygonTest(hull,tuple(vertices[:,:2].mean(axis=0)),True)
    return (contacts,float(margin)) if margin>=.002 else None


def crosses_limb(joints):
    """Screen severe centerline crossings between opposite limbs."""
    bones = ((16,18),(18,20),(17,19),(19,21),(1,4),(4,7),(2,5),(5,8))
    interior = np.array([np.linspace(joints[i],joints[j],17)[3:-3] for i,j in bones])
    pairs = ((0,2),(0,3),(1,2),(1,3),(4,6),(4,7),(5,6),(5,7),(1,5),(3,7))
    return any(np.linalg.norm(interior[i,:,None]-interior[j,None,:],axis=-1).min()<.012 for i,j in pairs)


def project(vertices,joints,faces, tilt, occluder, *, distance=.95, azimuth=0., gain=1., contrast=1., offset=(0.,0.)):
    angle = np.radians(tilt)
    camera = distance*np.array([np.sin(angle)*np.sin(azimuth),-np.sin(angle)*np.cos(azimuth),np.cos(angle)])
    look = unit(np.array([0.,0.,.05])-camera)
    horizontal = unit(np.cross(look,[0,1,0]))
    extrinsic = np.array([horizontal,np.cross(look,horizontal),look])
    def pixels(p):
        rays = (p-camera)@extrinsic.T
        return 385.*rays[:,:2]/rays[:,2:]+np.array([240,180])+offset,rays[:,2]
    xy,depth = pixels(vertices)
    kp,_ = pixels(joints)
    if not np.isfinite(xy).all() or (depth<=0).any() or not ((kp>=0)&(kp<[480,360])).all():
        raise ValueError("Camera crops the scene")
    canvas = np.full((360,480,3),(222,227,223),dtype=np.uint8)
    normals = np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],vertices[faces[:,2]]-vertices[faces[:,0]])
    light = .65+.35*np.abs((normals@unit(np.array([-.4,-.5,1.])))/np.maximum(np.linalg.norm(normals,axis=1),1e-9))
    polygons = np.rint(xy[faces]).astype(np.int32)
    shades = (np.array([148,179,227])*light[:,None]).astype(int).tolist()
    for i in depth[faces].mean(axis=1).argsort()[::-1]:
        cv2.fillConvexPoly(canvas,polygons[i],shades[i])
    blocked = [False]*len(kp)
    if occluder:
        x1,y1,x2,y2 = 188,194,305,222
        cv2.rectangle(canvas,(x1,y1),(x2,y2),(157,176,179),-1)
        blocked = [bool(x1<=x<=x2 and y1<=y<=y2) for x,y in kp]
    canvas = np.clip(((canvas.astype(np.float32)-128)*contrast+128)*gain,0,255).astype(np.uint8)
    return canvas,kp,blocked


def seeds():
    config = json.loads((ROOT/"configs/mini_rgbd/finetuning.json").read_text())
    for row in partition("train",config):
        seq = row["sequence"]
        if seq not in {"02","04","05","06","07"} or row["frame_id"] not in {"00120","00310","00530","00760"}:
            continue
        values = smil_parameters(row)
        if values is None:
            continue
        shape_path = SOURCE/seq/"smil_shape_betas.txt"
        if shape_path.resolve()!=shape_path:
            raise ValueError("Redirected SMIL shape")
        require_local(shape_path)
        raw = verified_bytes(SOURCE,row["joints_3D"],row["joints_3D_sha256"])
        yield row,np.loadtxt(shape_path),*values,np.loadtxt(raw.decode().splitlines())[:24,:3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--per-group",type=int,default=0)
    args = parser.parse_args()
    if not 0<=args.per_group<=16:
        parser.error("Expected 0–16 configurations per class and group")
    output = args.output.resolve()
    if output.parent!=ROOT/"runs/finetuning/syrip-posture" or output.exists():
        raise ValueError("Use a fresh run under runs/finetuning/syrip-posture")
    smil,rng = Smil(),np.random.default_rng(2026)
    source = list(seeds())
    if not source:
        raise ValueError("No authorized SMIL motion seeds")
    residuals, centered, eligible = {},{},[]
    for item in source:
        row,shape,pose,translation,truth = item
        _,joints = smil.skin(shape,Rotation.from_rotvec(pose.reshape(-1,3)).as_matrix())
        delta = joints+translation-truth
        residual = float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
        residuals[row["sample_id"]] = residual
        centered[row["sample_id"]] = float(np.sqrt(np.mean(np.sum((delta-delta.mean(0))**2,axis=1))))
        if residual<=.010:
            eligible.append(item)
    _,rest = smil.skin(np.zeros(20),np.repeat(np.eye(3)[None],24,axis=0))
    toe = ((rest[10]+rest[11])-(rest[7]+rest[8]))/2
    sign = np.sign(toe@body_axes(rest,1)[:,2])
    output.mkdir()
    examples,failures,failures_by_class = [],Counter(),{}
    for label in LABELS:
        accepted = 0
        reasons = Counter()
        groups = sorted({entry[0]["sequence"] for entry in eligible})
        quotas = Counter()
        limit = args.per_group or 3
        for trial in range(11000 if args.per_group else 240):
            row,shape,pose,_,_ = eligible[trial%len(eligible)]
            group = row["sequence"] if args.per_group else "all"
            if quotas[group]>=limit:
                continue
            pose = pose.reshape(24,3).copy()
            pose[0] = 0
            active = [1,2,4,5,16,17,18,19]
            pose[active] += rng.normal(0,.11,(len(active),3)).clip(-.23,.23)
            shape = shape+rng.normal(0,.16,20).clip(-.35,.35)
            vertices,joints = smil.skin(shape,Rotation.from_rotvec(pose).as_matrix())
            axes = body_axes(joints,sign)
            root = Rotation.from_rotvec(rng.uniform(-.23,.23,3)).as_matrix()@oriented(axes,label)
            if not orientation_agrees(axes,root,label) or crosses_limb(joints):
                reasons["orientation_or_limb_crossing"] += 1
                continue
            vertices,joints = vertices@root.T,joints@root.T
            offset = np.r_[vertices[:,:2].mean(0),vertices[:,2].min()]
            vertices,joints = vertices-offset,joints-offset
            static = support(vertices,smil.weights)
            if static is None:
                reasons["insufficient_static_support"] += 1
                continue
            contacts,margin = static
            views = []
            try:
                settings = [{"tilt":tilt, "occluder":view==1} for view,tilt in enumerate((12.,32.))]
                if args.per_group:
                    for setting in settings:
                        setting.update(tilt=float(rng.uniform(8,37)),distance=float(rng.uniform(.88,1.15)),
                                       azimuth=float(rng.uniform(-.75,.75)),gain=float(rng.uniform(.55,1.05)),
                                       contrast=float(rng.uniform(.8,1.25)),offset=rng.uniform(-22,22,2).tolist())
                views = [project(vertices,joints,smil.faces,**setting) for setting in settings]
            except ValueError:
                reasons["camera_crop"] += 1
                continue
            descriptors = []
            for view,(image,xy,blocked) in enumerate(views):
                name = f"{label}-{accepted:02d}-{view}.jpg"
                if not cv2.imwrite(str(output/name),image):
                    raise OSError(name)
                descriptors.append({"rgb":name,"camera":settings[view],"projected_24_xy":xy.tolist(),
                                    "blocked_by_synthetic_panel":blocked})
            examples.append({"posture":label,"kind":"synthetic_controlled_prototype","qualified_for_training":False,
                             "source_group":row["sequence"],"source_sample":row["sample_id"],
                             "pose_local_axis_angle":pose.tolist(),"shape":shape.tolist(),
                             "root_rotation":root.tolist(),"world_offset":offset.tolist(),"support_vertices":contacts,
                             "surface_centroid_margin_m":margin,"joints_3d_world":joints.tolist(),"views":descriptors})
            accepted += 1
            quotas[group] += 1
            if len(quotas)==(len(groups) if args.per_group else 1) and min(quotas.values())>=limit:
                break
        failures.update(reasons)
        failures_by_class[label] = dict(reasons)
    report = {"scope":"experimental static geometric screening, no deployment qualification",
              "smil_sha256":DIGEST,"reconstruction_24_rmse_m":residuals,
              "reconstruction_centered_24_rmse_m":centered,"seeds_accepted":len(eligible),
              "postures":dict(Counter(x["posture"] for x in examples)),"rejection_counts":dict(failures),
              "rejection_counts_by_class":failures_by_class,
              "limits":["surface centroid is a proxy, not a mass or pressure model",
                        "no full mesh collision solver, dynamics or anatomical visibility validation",
                        "camera projections and simulated panel occlusion only",
                        "no generated candidate enters real training or independent real validation"],
              "examples":examples}
    (output/"geometry.json").write_text(json.dumps(report,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="examples"},allow_nan=False))


if __name__=="__main__":
    main()
