"""Measure the MLP's incremental cost on an identical in-memory webcam sequence."""

import argparse
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.models.external_posture import ExternalProbe
from src.models.operational_pose import CONFIG, OperationalPose
from src.models.pose_stream import measured
from src.models.webcam_contract import Frame
from src.models.webcam_observations import BodyAdapter, WebcamObservations
from scripts.syrip_infer import read_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--webcam", type=int, default=0)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--image", type=Path, help="Control replay with visible, authorized body joints")
    parser.add_argument("--three-class", action="store_true", help="Measure the experimental three-class model")
    args = parser.parse_args()
    if not 8 <= args.frames <= 90 or args.webcam < 0:
        parser.error("Use 8–90 frames and a nonnegative webcam index")
    model = OperationalPose(json.loads(CONFIG.read_text()))
    if args.three_class:
        from src.models.posture_runtime import ExperimentalPosture
        probe = ExperimentalPosture(model.digest)
    else:
        probe = ExternalProbe()
    frames, reads = [], []
    if args.image:
        raster = cv2.resize(read_image(args.image), (1920,1080), interpolation=cv2.INTER_AREA)
        raster.setflags(write=False)
        frames = [Frame(f"benchmark:{index}",index/30,raster) for index in range(args.frames)]
    else:
        camera = cv2.VideoCapture(args.webcam,cv2.CAP_AVFOUNDATION)
        first = None
        try:
            if not camera.isOpened():
                raise OSError("Camera unavailable")
            for index in range(args.frames):
                start = perf_counter()
                ok, raster = camera.read()
                end = perf_counter()
                if not ok:
                    raise OSError(f"Camera failed at frame {index+1}")
                first = end if first is None else first
                reads.append(1000*(end-start))
                raster.setflags(write=False)
                frames.append(Frame(f"benchmark:{index}",end-first,raster))
        finally:
            camera.release()

    model.process_bgr(frames[0].bgr,0.)
    if not args.three_class:
        probe.probabilities(np.zeros(24,dtype=np.float32))
    series, hashes, calls = {False:[],True:[]}, {}, []
    for enabled in (False, True, True, False):
        model.interrupt()
        session = []
        kwargs = {"posture_classifier" if args.three_class else "posture_probe":probe} if enabled else {}
        with WebcamObservations(BodyAdapter(model, **kwargs)) as path:
            for frame in frames:
                start = perf_counter()
                packet = path(frame)
                assert packet["body_status"] == "available", packet["body_status"]
                json.dumps(packet,allow_nan=False)
                series[enabled].append(1000*(perf_counter()-start))
                body = packet["body"]
                session.append((body["body_bbox"],body["body_keypoints"]))
                if enabled and args.three_class:
                    calls.append(packet["timing"]["posture_classifier_ms"])
                elif enabled and body["posture_probe"]["label"] is not None:
                    calls.append(packet["timing"]["posture_probe_ms"])
        hashes.setdefault(enabled,session)
        if hashes[enabled]!=session:
            raise ValueError("A repeat changed body observations")
    if hashes[True]!=hashes[False]:
        raise ValueError("Enabling the MLP changed body detections")
    print(json.dumps({
        "scope":"same in-memory frames, no display or disk recording; post-capture FPS equivalent",
        "source":"authorized still repeated" if args.image else "one live webcam acquisition",
        "order":["off","on","on","off"],"frames_per_pass":len(frames),"image_wh":[frames[0].width,frames[0].height],
        "resolution":model.policy["resolution"],"threads":torch.get_num_threads(),"checkpoint":model.digest,
        "captured_p50_p95_ms":measured(reads),"frames_with_body":sum(r[0] is not None for r in hashes[True]),
        "eligible_mlp_calls":len(calls),"mlp_p50_p95_ms":measured(calls),
        "arms":{("on" if enabled else "off"):{"p50_p95_ms":measured(times),"equivalent_fps":1000/float(np.mean(times))}
                for enabled,times in series.items()},
        "paired_delta_on_minus_off_ms":measured((np.array(series[True])-series[False]).tolist()),
        "peak_rss_mib_including_in_memory_frames":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        "identical_detection_and_points":True,
    },allow_nan=False))


if __name__=="__main__":
    main()
