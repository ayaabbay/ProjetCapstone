"""Run the local, single-capture NANNYCARE observation pipeline."""

import argparse
from contextlib import redirect_stdout
from importlib import import_module
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from scripts.syrip_infer import draw, read_image
from src.models.operational_pose import CONFIG, OperationalPose
from src.models.webcam_capture import run_capture
from src.models.webcam_contract import FrameClock, describe_contracts, normalized, point_in_frame
from src.models.webcam_observations import BodyAdapter, WebcamObservations, aicha_inputs


class ExperimentalMini:
    """Historical 25-point model on the full RGB raster, using its training transform."""

    def __init__(self):
        import torch
        from src.data.common import sha256
        from src.data.mini_rgbd_loader import JOINT_NAMES
        from src.models.mini_pose import MiniPose

        checkpoint = ROOT / "runs/finetuning/mini-fit-v1/best.pt"
        expected = "441028b6adcc4080e45d12dca20de2f5d13527bc75a8726a3a2f18d63b3ac02c"
        if sha256(checkpoint) != expected:
            raise ValueError("Unexpected historical MobileNetV2 checkpoint")
        self.size = json.loads((ROOT / "configs/mini_rgbd/finetuning.json").read_text())["size_hw"]
        self.names = JOINT_NAMES
        self.digest = expected
        self.model = MiniPose().eval()
        self.model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"], strict=True)

    def __call__(self, frame):
        import numpy as np
        import torch
        from src.data.mini_pose import prepare_rgb
        from src.models.mini_pose_decoders import decode_method

        with torch.inference_mode():
            inputs, affine = prepare_rgb(frame.rgb, self.size)
            inverse = torch.from_numpy(np.linalg.inv(affine).astype("float32"))[None]
            prediction = decode_method(self.model(inputs[None]), self.size, inverse, "historical_local3")[0]
        points = []
        for name, point in zip(self.names, prediction.tolist(), strict=True):
            xy = point if point_in_frame(point, frame) else None
            points.append({"name": name, "xy": xy, "xy_normalized": normalized(xy, frame)})
        return {"status": "experimental", "schema": "nannycare.mini_rgbd_pose.v1", **frame.metadata(),
                "checkpoint_sha256": self.digest, "subject_id": None, "keypoints": points}


def load_adapter(spec):
    if spec is None:
        return None
    module, separator, factory = spec.partition(":")
    if not module or not separator or not factory:
        raise ValueError("Expected the path of a local module and its factory, module:factory")
    adapter = getattr(import_module(module), factory)()
    if not callable(adapter):
        raise TypeError("Adapter factory must return a callable")
    return adapter


class LegacyBody:
    """Enables the original pose path under the same camera and display harness."""

    parallel = False

    def __init__(self, model):
        self.model = model

    def interrupt(self):
        self.model.interrupt()

    def __call__(self, frame):
        pose, timings = self.model.process_bgr_profiled(frame.bgr, frame.timestamp)
        return {"legacy_pose": pose, "timing": timings, "body": None, "face": None, "body_auxiliary": None,
                "frame_quality": {"low_light": False}, "body_status": "available",
                "face_status": "unavailable", "association_status": "not_applicable"}


def render(frame, packet, fps, age, *, matched_benchmark=False):
    begin = perf_counter()
    pose, face = packet["legacy_pose"], packet["face"]
    scale = min(1., 640 / frame.shape[1])
    canvas = draw(frame, pose, fps, age, compact=True) if pose is not None else cv2.resize(
        frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if not matched_benchmark:
        face_note = "face indisponible"
        if face is not None:
            face_note = f"face {packet['association_status']}"
            if face["face_detected"]:
                x1, y1, x2, y2 = (round(v*scale) for v in face["face_bbox"])
                cv2.rectangle(canvas, (x1,y1), (x2,y2), (215,155,230), 2)
                for xy, visible in zip(face["facial_landmarks"], face["visibility_mask"], strict=True):
                    if xy is not None:
                        cv2.circle(canvas, tuple(round(v*scale) for v in xy), 2,
                                   (120,230,125) if visible is True else (220,165,220), -1 if visible else 1)
                face_note += f" | {sum(v is True for v in face['visibility_mask'])}/68 visibles"
                if face["face_quality"] is not None:
                    face_note += f" | qualite {face['face_quality']:.0%}"
                if face["nose_visibility"] is not None or face["mouth_visibility"] is not None:
                    symbols = {True: "+", False: "-", None: "?"}
                    face_note += f" | nez {symbols[face['nose_visibility']]} bouche {symbols[face['mouth_visibility']]}"
                if face["face_obstruction"] is not None:
                    face_note += f" | obstruction evaluee: {face['face_obstruction']}"
        body = packet["body"]
        posture = body["posture"] if body else "unknown"
        if body and body.get("posture_available"):
            posture += f" {body['posture_confidence']:.0%} / {body['posture_duration']:.1f}s"
        quality = f"{pose['quality']['observed_fraction']:.0%}" if pose else "-"
        light = " | faible lumiere" if packet["frame_quality"]["low_light"] else ""
        lines = (f"Posture {posture} | qualite corporelle {quality}{light}", face_note)
        for i, line in enumerate(lines):
            point = (8, max(11, canvas.shape[0]-27+17*i))
            cv2.putText(canvas, line, point, cv2.FONT_HERSHEY_SIMPLEX, .42, (20,20,20), 3, cv2.LINE_AA)
            cv2.putText(canvas, line, point, cv2.FONT_HERSHEY_SIMPLEX, .42, (240,245,245), 1, cv2.LINE_AA)
    rasterized = perf_counter()
    cv2.imshow("NANNYCARE", canvas)
    key = cv2.waitKey(1)&255
    end = perf_counter()
    return 1000*(rasterized-begin), 1000*(end-rasterized), key in (27, ord("q"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe-contracts", action="store_true")
    mode.add_argument("--webcam", type=int)
    mode.add_argument("--image", type=Path)
    parser.add_argument("--face-adapter", metavar="MODULE:FACTORY")
    parser.add_argument("--aicha-adapter", metavar="MODULE:FACTORY", help="Local callable consuming synchronized RGB and observations")
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--pipeline", choices=("sync", "async"), default="async")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--display-fps", type=int, default=15)
    parser.add_argument("--benchmark", action="store_true", help="Matched legacy/common × sync/async comparison")
    parser.add_argument("--experimental-mini", action="store_true", help="Compute a separate MINI-RGBD prediction")
    parser.add_argument("--external-posture-probe", action="store_true", help="Expose the upstream four-class diagnostic separately")
    parser.add_argument("--experimental-posture", action="store_true", help="Enable the synthetic-validated three-class classifier")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--summary-only", action="store_true", help="Print aggregated timings without frame observations")
    parser.add_argument("--legacy-pose", action="store_true", help="Emit only the original nannycare.pose.v1 payloads")
    args = parser.parse_args()
    if args.describe_contracts:
        print(json.dumps(describe_contracts(), indent=2, allow_nan=False))
        return
    if args.frames < 1 or (args.webcam is not None and args.webcam < 0):
        parser.error("Positive frame limit and nonnegative webcam index required")
    if args.parallel and not args.face_adapter:
        parser.error("Parallel execution requires a local face adapter")
    if args.display_fps < 0:
        parser.error("--display-fps must be nonnegative")
    if (args.show or args.benchmark) and args.webcam is None:
        parser.error("--show and --benchmark require --webcam")
    if args.benchmark and (args.face_adapter or args.aicha_adapter or args.experimental_mini or args.legacy_pose or
                           args.external_posture_probe or args.experimental_posture):
        parser.error("The matched benchmark isolates the historical body path")
    if args.summary_only and args.image is not None:
        parser.error("--summary-only applies to the webcam benchmark")
    policy = json.loads(CONFIG.read_text())
    with redirect_stdout(sys.stderr):
        model = OperationalPose(policy)
        probe = None
        if args.external_posture_probe:
            from src.models.external_posture import ExternalProbe

            probe = ExternalProbe()
        classifier = None
        if args.experimental_posture:
            from src.models.posture_runtime import ExperimentalPosture

            classifier = ExperimentalPosture(model.digest)
        body = BodyAdapter(model, posture_probe=probe, posture_classifier=classifier)
        face = load_adapter(args.face_adapter)
        aicha = load_adapter(args.aicha_adapter)
        auxiliary = ExperimentalMini() if args.experimental_mini else None
    clock = FrameClock()

    def emit(packet, *, legacy=False):
        payload = packet["legacy_pose"] if args.legacy_pose or legacy else packet
        if payload is not None:
            encoded = json.dumps(payload, allow_nan=False)
            if not args.summary_only and not args.benchmark:
                print(encoded, flush=True)

    def forward(frame, packet):
        aicha(aicha_inputs(frame, packet))

    with WebcamObservations(body, face, parallel=args.parallel, auxiliary=auxiliary,
                            face_source=getattr(face, "source", "adapter"),
                            on_observation=forward if aicha is not None else None) as pipeline:
        if args.image:
            packet = pipeline(clock.from_bgr(read_image(args.image)))
            if packet["body"] is None:
                raise RuntimeError(packet["body_status"])
            emit(packet)
            return
        camera = cv2.VideoCapture(args.webcam, cv2.CAP_AVFOUNDATION)
        try:
            if not camera.isOpened():
                raise OSError("Camera unavailable. Check its index and macOS camera permission.")
            from functools import partial
            import torch

            display = partial(render, matched_benchmark=args.benchmark) if args.show else None
            if args.benchmark:
                # Warm the same model and camera before measuring; keep GUI and encoder policies fixed.
                for _ in range(8):
                    ok, bgr = camera.read()
                    if not ok:
                        raise OSError("Camera failed during benchmark warmup")
                    model.process_bgr(bgr, 0.)
                variants = [
                    ("legacy_sync", LegacyBody(model), False, True),
                    ("common_sync", WebcamObservations(BodyAdapter(model)), False, False),
                    ("common_async", WebcamObservations(BodyAdapter(model)), True, False),
                    ("legacy_async", LegacyBody(model), True, True),
                ]
                print(json.dumps({"checkpoint_sha256": model.digest, "resolution": policy["resolution"],
                                  "torch_threads": torch.get_num_threads(), "opencv_threads": cv2.getNumThreads(),
                                  "camera_index": args.webcam, "camera_wh": [camera.get(cv2.CAP_PROP_FRAME_WIDTH),
                                       camera.get(cv2.CAP_PROP_FRAME_HEIGHT)], "camera_fps": camera.get(cv2.CAP_PROP_FPS),
                                  "frames_per_variant": args.frames, "display": args.show,
                                  "display_fps_limit": args.display_fps if display else None}))
                for name, variant, asynchronous, legacy in variants:
                    variant.interrupt()
                    stats = run_capture(camera, FrameClock(), variant, args.frames, partial(emit, legacy=legacy),
                                        asynchronous=asynchronous, display=display, display_fps=args.display_fps)
                    print(json.dumps({"variant": name, **stats}, allow_nan=False), flush=True)
                    if stats["frames"] != args.frames:
                        break
            else:
                summary = run_capture(camera, clock, pipeline, args.frames, emit, asynchronous=args.pipeline=="async",
                                      display=display, display_fps=args.display_fps)
                print(json.dumps(summary, allow_nan=False), file=sys.stderr, flush=True)
                if not summary["body_status"]["available"]:
                    raise RuntimeError("No body observations produced")
        finally:
            camera.release()
            if args.show:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
