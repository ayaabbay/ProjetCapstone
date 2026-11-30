"""SMIL posture renders v4: many source frames, full in-plane orientation, varied occluders.

Labels are constructed by rigidly orienting a SMIL articulation (from MINI-RGBD motion) on a
support plane. They are synthetic and controlled, never human annotations. Partition is by
MINI-RGBD sequence (one synthetic infant per sequence); sequence 03 is never read.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.aya_smil_geometry import Smil, body_axes, crosses_limb, oriented, orientation_agrees, support, unit
from scripts.mini_posture_geometry import smil_parameters
from src.data.common import require_local
from src.data.mini_pose import SOURCE, partition
from src.data.syrip_release import verified_bytes

LABELS = ("supine", "prone", "left_lateral", "right_lateral")
# 05 fails the 10 mm reconstruction gate, 08 has no SMIL parameters, 03 is reserved.
SEQUENCES = {"01": "validation", "02": "train", "04": "train", "06": "train", "07": "train"}
OUTPUT_PARENT = ROOT / "runs/finetuning/syrip-posture"


def seeds(sequence, per_sequence):
    config = json.loads((ROOT / "configs/mini_rgbd/finetuning.json").read_text())
    rows = [r for r in partition(SEQUENCES[sequence], config) if r["sequence"] == sequence]
    rows.sort(key=lambda r: r["frame_id"])
    picked = rows[:: max(1, len(rows) // per_sequence)][:per_sequence]
    shape_path = SOURCE / sequence / "smil_shape_betas.txt"
    require_local(shape_path)
    shape = np.loadtxt(shape_path)
    for row in picked:
        values = smil_parameters(row)
        if values is None:
            continue
        raw = verified_bytes(SOURCE, row["joints_3D"], row["joints_3D_sha256"])
        yield row, shape, *values, np.loadtxt(raw.decode().splitlines())[:24, :3]


def project(vertices, joints, faces, rng, *, tilt, distance, azimuth, occluders, skin, background, gain, contrast, offset):
    angle = np.radians(tilt)
    camera = distance * np.array([np.sin(angle) * np.sin(azimuth), -np.sin(angle) * np.cos(azimuth), np.cos(angle)])
    look = unit(np.array([0., 0., .05]) - camera)
    horizontal = unit(np.cross(look, [0, 1, 0]))
    extrinsic = np.array([horizontal, np.cross(look, horizontal), look])

    def pixels(p):
        rays = (p - camera) @ extrinsic.T
        return 385. * rays[:, :2] / rays[:, 2:] + np.array([240, 180]) + offset, rays[:, 2]

    xy, depth = pixels(vertices)
    kp, _ = pixels(joints)
    if not np.isfinite(xy).all() or (depth <= 0).any() or not ((kp >= 4) & (kp < [476, 356])).all():
        raise ValueError("Camera crops the scene")
    canvas = np.empty((360, 480, 3), dtype=np.uint8)
    canvas[:] = background
    normals = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    light_dir = unit(np.array([rng.uniform(-.6, .6), rng.uniform(-.6, .6), 1.]))
    light = .6 + .4 * np.abs((normals @ light_dir) / np.maximum(np.linalg.norm(normals, axis=1), 1e-9))
    polygons = np.rint(xy[faces]).astype(np.int32)
    shades = (np.asarray(skin)[None] * light[:, None]).astype(int).tolist()
    for i in depth[faces].mean(axis=1).argsort()[::-1]:
        cv2.fillConvexPoly(canvas, polygons[i], shades[i])
    blocked = np.zeros(len(kp), bool)
    for _ in range(occluders):
        # A rotated "blanket" rectangle placed over a random body region.
        center = kp[rng.choice([0, 1, 2, 4, 5, 7, 8, 3, 6])] + rng.normal(0, 8, 2)
        size = np.array([rng.uniform(.30, .65), rng.uniform(.15, .35)]) * np.ptp(kp, axis=0).max()
        box = cv2.boxPoints(((float(center[0]), float(center[1])), (float(size[0]), float(size[1])), float(rng.uniform(0, 180))))
        color = tuple(int(c) for c in rng.integers(90, 235, 3))
        cv2.fillConvexPoly(canvas, np.rint(box).astype(np.int32), color)
        blocked |= np.array([cv2.pointPolygonTest(box.astype(np.float32), (float(x), float(y)), False) >= 0 for x, y in kp])
    canvas = np.clip(((canvas.astype(np.float32) - 128) * contrast + 128) * gain, 0, 255).astype(np.uint8)
    return canvas, kp, blocked.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=50, help="source frames sampled per sequence")
    parser.add_argument("--train-configs", type=int, default=40, help="configurations per class and training sequence")
    parser.add_argument("--eval-configs", type=int, default=30, help="configurations per class and evaluation sequence")
    parser.add_argument("--eval", nargs="+", default=["06", "07"], help="sequences rendered upright for evaluation")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != OUTPUT_PARENT or output.exists():
        raise ValueError("Use a fresh run under runs/finetuning/syrip-posture")
    if not set(args.eval) <= set(SEQUENCES):
        raise ValueError("Unknown evaluation sequence")
    smil = Smil()
    _, rest = smil.skin(np.zeros(20), np.repeat(np.eye(3)[None], 24, axis=0))
    toe = ((rest[10] + rest[11]) - (rest[7] + rest[8])) / 2
    sign = np.sign(toe @ body_axes(rest, 1)[:, 2])
    output.mkdir()
    examples, report = [], {"sequences": {}, "rejections": {}}
    for sequence in sorted(SEQUENCES):
        evaluation = sequence in args.eval
        eligible, residuals = [], []
        for item in seeds(sequence, args.frames):
            row, shape, pose, translation, truth = item
            _, joints = smil.skin(shape, Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix())
            residual = float(np.sqrt(np.mean(np.sum((joints + translation - truth) ** 2, axis=1))))
            residuals.append(residual)
            if residual <= .010:
                eligible.append(item)
        report["sequences"][sequence] = {"role_hint": "evaluation" if evaluation else "train",
                                         "frames_sampled": len(residuals), "frames_eligible": len(eligible),
                                         "median_residual_m": float(np.median(residuals)) if residuals else None}
        if not eligible:
            continue
        quota = args.eval_configs if evaluation else args.train_configs
        for li, label in enumerate(LABELS):
            rng = np.random.default_rng([2026, int(sequence), li])
            reasons, accepted, trial = Counter(), 0, 0
            while accepted < quota and trial < 400 * quota:
                row, shape, pose, _, _ = eligible[int(rng.integers(len(eligible)))]
                trial += 1
                pose = pose.reshape(24, 3).copy()
                pose[0] = 0
                for joints_idx, sd, clip in (([1, 2, 4, 5, 16, 17, 18, 19], .14, .30), ([12, 15], .30, .60),
                                             ([3, 6, 9], .05, .10), ([13, 14, 20, 21], .12, .25)):
                    pose[joints_idx] += rng.normal(0, sd, (len(joints_idx), 3)).clip(-clip, clip)
                shape_i = shape + rng.normal(0, .16, 20).clip(-.35, .35)
                vertices, joints = smil.skin(shape_i, Rotation.from_rotvec(pose).as_matrix())
                axes = body_axes(joints, sign)
                tilt_noise = Rotation.from_rotvec(np.r_[rng.uniform(-.23, .23, 2), 0.]).as_matrix()
                yaw = rng.uniform(-15, 15) if evaluation else rng.uniform(0, 360)
                root = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ tilt_noise @ oriented(axes, label)
                if not orientation_agrees(axes, root, label) or crosses_limb(joints):
                    reasons["orientation_or_limb_crossing"] += 1
                    continue
                v, j = vertices @ root.T, joints @ root.T
                offset = np.r_[v[:, :2].mean(0), v[:, 2].min()]
                v, j = v - offset, j - offset
                static = support(v, smil.weights)
                if static is None:
                    reasons["insufficient_static_support"] += 1
                    continue
                skin = np.array([rng.uniform(95, 175), rng.uniform(140, 200), rng.uniform(190, 240)])
                background = rng.integers(150, 245, 3)
                views = []
                try:
                    for view in (0, 1):
                        setting = {"tilt": float(rng.uniform(8, 37)), "distance": float(rng.uniform(.88, 1.15)),
                                   "azimuth": float(rng.uniform(-.75, .75)), "gain": float(rng.uniform(.55, 1.05)),
                                   "contrast": float(rng.uniform(.8, 1.25)), "offset": rng.uniform(-18, 18, 2).tolist(),
                                   "occluders": 0 if view == 0 else int(rng.integers(1, 3))}
                        image, xy, blocked = project(v, j, smil.faces, rng, skin=skin, background=background, **setting)
                        views.append((setting, image, xy, blocked))
                except ValueError:
                    reasons["camera_crop"] += 1
                    continue
                descriptors = []
                for view, (setting, image, xy, blocked) in enumerate(views):
                    name = f"{sequence}-{label}-{accepted:03d}-{view}.jpg"
                    if not cv2.imwrite(str(output / name), image):
                        raise OSError(name)
                    descriptors.append({"rgb": name, "camera": setting, "projected_24_xy": xy.tolist(),
                                        "blocked_by_synthetic_occluder": blocked})
                examples.append({"posture": label, "kind": "synthetic_controlled", "source_group": sequence,
                                 "source_sample": row["sample_id"], "yaw_deg": float(yaw),
                                 "upright_render": evaluation, "support_vertices": static[0], "views": descriptors})
                accepted += 1
            report["rejections"][f"{sequence}:{label}"] = {"accepted": accepted, "trials": trial, **reasons}
    report.update({"scope": "experimental static geometric screening; constructed labels; no real qualification",
                   "eval_sequences": args.eval,
                   "postures": {f"{s}:{p}": n for (s, p), n in Counter((e["source_group"], e["posture"]) for e in examples).items()},
                   "examples": examples})
    (output / "geometry.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, allow_nan=False))


if __name__ == "__main__":
    main()
