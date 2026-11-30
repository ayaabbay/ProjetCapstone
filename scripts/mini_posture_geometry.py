"""Measure posture cues on authorized MINI-RGBD development geometry without assigning labels."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.mini_archive_recover import TARGET, GROUPS, KIND
from src.data.common import require_local
from src.data.mini_pose import SOURCE, partition, source_path
from src.data.syrip_release import verified_bytes


def geometry(points, plane):
    shoulders = points[16:18]
    hips = points[1:3]
    transverse = (shoulders[0]-shoulders[1] + hips[0]-hips[1])/2
    longitudinal = shoulders.mean(0)-hips.mean(0)
    normal = np.cross(transverse, longitudinal)
    length = np.linalg.norm(normal)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError("Degenerate torso reference")
    if plane is None:
        return None
    axes = [normal/length, transverse/np.linalg.norm(transverse)]
    return {
        "unsigned_torso_normal_to_support_deg": float(np.degrees(np.arccos(np.clip(abs(axes[0]@plane), 0, 1)))),
        "abs_shoulder_and_hip_height_delta_native": [abs(float((pair[0]-pair[1])@plane)) for pair in (shoulders, hips)],
        "nose_minus_head_toward_camera_native": float((points[24]-points[15])@plane),
    }


def support_plane(sequence):
    path = SOURCE/sequence/"bg_plane.txt"
    if not path.is_file():
        return None
    if path.resolve(strict=True) != path:
        raise ValueError("Redirected support plane")
    require_local(path)
    name, *values = path.read_text().split()
    plane = np.array(values, float)
    if name != "BGPLANE" or plane.shape != (4,) or not np.isfinite(plane).all() or not np.linalg.norm(plane[:3]) or not plane[3]:
        raise ValueError(f"Invalid support plane for {sequence}")
    return plane[:3]*np.sign(plane[3])/np.linalg.norm(plane[:3])


def smil_parameters(row):
    sequence, frame = row["sequence"], row["frame_id"]
    values = []
    for field, count in (("pose", 72), ("trans", 3)):
        relative = f"{sequence}/smil_params/{frame}_{field}.txt"
        path = SOURCE/relative
        if row.get(field) != relative or not path.is_file():
            return None
        if path.resolve(strict=True) != path:
            raise ValueError("Redirected SMIL parameters")
        require_local(path)
        array = np.loadtxt(path)
        if array.shape != (count,) or not np.isfinite(array).all():
            raise ValueError(f"Invalid SMIL parameters for {row['sample_id']}")
        values.append(array)
    return values


def rows():
    import csv

    config = json.loads((ROOT/"configs/mini_rgbd/finetuning.json").read_text())
    for role in ("train", "validation"):
        for row in partition(role, config):
            expected = source_path(row["joints_3D"])
            yield SOURCE, row, expected
    receipt = json.loads((TARGET/"qualification.json").read_text())
    text = verified_bytes(TARGET, "qualified.csv", receipt["manifest_sha256"]).decode()
    for row in csv.DictReader(text.splitlines()):
        sequence, frame = row["sequence"], row["frame_id"]
        expected = f"MINI-RGBD_web/{sequence}/joints_3D/{KIND['joints_3D'].format(frame=frame)}"
        if (GROUPS.get(sequence) != row["role"] or not frame.isascii() or len(frame)!=5 or not frame.isdecimal()
                or row["joints_3D"] != expected or row["sample_id"] != f"MINI:{sequence}:{frame}"):
            raise ValueError("Invalid qualified extension row")
        yield TARGET, row, TARGET/expected


def review_grid(candidates, samples):
    import cv2

    lines = []
    for sequence, ids in candidates.items():
        tiles = []
        for sample_id in ids:
            root, row = samples[sample_id]
            frame = row["frame_id"]
            relative = (f"{sequence}/rgb/syn_{frame}.png" if root == SOURCE
                        else f"MINI-RGBD_web/{sequence}/rgb/{KIND['rgb'].format(frame=frame)}")
            if row["rgb"] != relative:
                raise ValueError("Unexpected review raster")
            rgb = verified_bytes(root, relative, row["rgb_sha256"])
            image = cv2.imdecode(np.frombuffer(rgb, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (480,640,3):
                raise ValueError(f"Invalid review raster {sample_id}")
            tile = cv2.resize(image, (230,172), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, sample_id, (5,15), cv2.FONT_HERSHEY_SIMPLEX, .44, (255,255,255), 1)
            tiles.append(tile)
        lines.append(cv2.hconcat(tiles))
    destination = ROOT/"runs/finetuning/syrip-posture/mini-posture-review-grid.png"
    encoded, png = cv2.imencode(".png", cv2.vconcat(lines))
    if not encoded:
        raise ValueError("Could not encode review grid")
    with destination.open("xb") as stream:
        stream.write(png.tobytes())
    return {"path": str(destination.relative_to(ROOT)), "raster_count": sum(map(len,candidates.values()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", action="store_true", help="Write a thumbnail grid of 33 authorized synthetic frames")
    args = parser.parse_args()
    expected = {f"{i:02}": 1000 for i in (1,2,4,5,6,7,8,9,10,11,12)}
    planes = {seq: support_plane(seq) for seq in expected}
    by_sequence = defaultdict(list)
    seen = set()
    pose_metadata = defaultdict(int)
    samples = {}
    for root, row, path in rows():
        sequence = row["sequence"]
        sample_id = row["sample_id"]
        if sequence not in expected or sample_id in seen:
            raise ValueError("Unexpected role or duplicate frame")
        seen.add(sample_id)
        samples[sample_id] = root, row
        blob = verified_bytes(root, path.relative_to(root), row["joints_3D_sha256"])
        points = np.loadtxt(blob.decode().splitlines())
        if points.shape not in ((25,3), (25,4)) or not np.isfinite(points).all():
            raise ValueError(f"Unexpected 3D annotation {sample_id}")
        by_sequence[sequence].append((sample_id, geometry(points[:,:3], planes[sequence])))
        # The published global rotations are separate; metadata presence is not an anatomical sign calibration.
        if root == SOURCE and smil_parameters(row) is not None:
            pose_metadata[sequence] += 1
    if {seq: len(group) for seq, group in by_sequence.items()} != expected:
        raise ValueError("Unexpected official development inventory")
    sequences, candidates = {}, {}
    for sequence, group in sorted(by_sequence.items()):
        stats = {"frames_3d_verified": len(group), "support_plane": planes[sequence] is not None,
                 "finite_smil_pose72_translation3": pose_metadata[sequence],
                 "mapped_model_frames": 0}
        if planes[sequence] is not None:
            result = [row for _, row in group]
            quantiles = (.05, .5, .95)
            for key in result[0]:
                stats[key+"_p05_p50_p95"] = np.quantile([r[key] for r in result], quantiles, axis=0).tolist()
            ordered = sorted(group, key=lambda r: r[1]["unsigned_torso_normal_to_support_deg"])
            candidates[sequence] = [ordered[i][0] for i in (0,len(ordered)//2,-1)]
            stats["review_candidates_low_median_high"] = candidates[sequence]
        else:
            ordered = sorted(group)
            candidates[sequence] = [ordered[i][0] for i in (249,499,749)]
        sequences[sequence] = stats
    grid = review_grid(candidates, samples) if args.grid else None
    print(json.dumps({
        "official_images": 12000, "authorized_3d_checked": len(seen), "sealed_images_not_read": 1000,
        "support_plane_images": sum(expected[s] for s, plane in planes.items() if plane is not None),
        "complete_smil_parameters_checked": sum(pose_metadata.values()),
        "sequences": sequences, "review_grid": grid,
        "qualified_labels": dict.fromkeys(("supine","prone","lateral","unknown"), 0),
        "limitations": ["torso-plane angle is unsigned; nose direction is head-specific",
                        "do not assign a class without calibrated ventral axis and independent human evidence",
                        "recovered frames may have no local scene or global SMIL parameters"],
    }, allow_nan=False))


if __name__ == "__main__":
    main()
