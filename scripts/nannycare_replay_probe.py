"""Paired CPU check of the previous and current color paths on authorized images."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.syrip_infer import read_image
from src.models.operational_pose import CONFIG, OperationalPose
from src.models.pose_stream import measured
from src.models.webcam_contract import FrameClock
from src.models.webcam_observations import BodyAdapter, WebcamObservations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("Use at least two repeats")
    source = cv2.resize(read_image(args.image), (1920, 1080), interpolation=cv2.INTER_AREA)
    muted = (source.astype(np.float32)*.22).astype(np.uint8)
    sequence = (source, muted, source, source)
    policy = json.loads(CONFIG.read_text())
    model = OperationalPose(policy)
    for _ in range(4):
        model.process_bgr(source, 0.)
    results = {"previous": [], "current": []}
    measured_rgb = {"previous": [], "current": []}
    active_stages = {key: [] for key in ("face_candidate_ms", "movement_ms", "tracking_ms")}
    checked = 0
    total_poses = 0
    for repeat in range(args.repeats):
        receipts = {}
        for mode in (("previous", "current") if repeat%2==0 else ("current", "previous")):
            model.interrupt()
            with WebcamObservations(BodyAdapter(model)) as integration:
                clock = FrameClock()
                output = []
                for i, image in enumerate(sequence):
                    start = perf_counter()
                    current_bgr = image
                    if mode=="previous":
                        rgb = np.frombuffer(image[..., ::-1].tobytes(), dtype=np.uint8).reshape(image.shape)
                        current_bgr = rgb[..., ::-1].copy()
                    frame = clock.from_bgr(current_bgr, clock.origin+i*.07)
                    measured_rgb[mode].append(1000*(perf_counter()-start))
                    packet = integration(frame)
                    if mode=="current":
                        for key, values in active_stages.items():
                            values.append(packet["timing"][key])
                    json.dumps(packet, allow_nan=False)
                    results[mode].append(1000*(perf_counter()-start))
                    legacy = {k:v for k,v in packet["legacy_pose"].items() if k!="inference_ms"}
                    # Float addition to the clock origin can differ within a few picoseconds.
                    legacy.pop("timestamp_s")
                    output.append(legacy)
                receipts[mode] = output
        for before, after in zip(receipts["previous"], receipts["current"], strict=True):
            # Timing-dependent derived features can differ by clock rounding; geometry must agree.
            fixed_fields = ("detection", "box_xyxy", "person_score", "tracking", "joints", "posture")
            if not all(before[k]==after[k] for k in fixed_fields):
                raise AssertionError("Conversion path changed checkpoint outputs or tracking")
            checked += 1
            total_poses += before["detection"]=="single_person_age_unknown"
    print(json.dumps({
        "scope": "paired replay, same authorized raster and simulated dimming; no webcam or display",
        "matched_pose_frames": total_poses, "identical_geometry_frames": checked, "resolution": 320, "raster_wh": [1920,1080],
        "previous": {"frame_preparation_ms": measured(measured_rgb["previous"]), "analysis_ms": measured(results["previous"])},
        "current": {"frame_preparation_ms": measured(measured_rgb["current"]), "analysis_ms": measured(results["current"])},
        "current_tracking_stages_p50_p95_ms": {key: measured(values) for key, values in active_stages.items()},
        "previous_semantics": "historical BGR to RGB to BGR copies replayed before the shared frame wrapper; both modes include that wrapper",
    }, allow_nan=False))


if __name__ == "__main__":
    main()
