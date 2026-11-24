"""Run local pose inference on an image or a Mac webcam."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.common import require_local
from src.data.syrip_finetuning import load_model, pilot_views, predict, raw_bgr, run_directory, settings


def load_image(path, cfg):
    source = path.resolve(strict=True)
    require_local(source)
    if source.is_relative_to(ROOT / "Data"):
        train, val, _ = pilot_views(cfg)
        for row in train.rows + val.rows:
            if source == ROOT / "Data/syrip" / row["image"]:
                return raw_bgr(row)
        raise ValueError("For project data, inference accepts only the authorized real SyRIP train/validation images")
    image = cv2.imdecode(np.frombuffer(source.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {source}")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--webcam", type=int, metavar="INDEX")
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--baseline", type=Path)
    weights.add_argument("--finetuned", type=Path)
    parser.add_argument("--frames", type=int, default=300, help="Maximum webcam frames")
    parser.add_argument("--show", action="store_true", help="Display live results locally. Esc or q closes webcam.")
    parser.add_argument("--preview-run", help="Save an annotated still image under a new run directory")
    args = parser.parse_args()
    if args.frames < 1 or (args.webcam is not None and args.webcam < 0):
        parser.error("A positive frame limit and a nonnegative camera index are required")
    if args.preview_run and args.image is None:
        parser.error("Saving a preview is available for a still image")
    cfg = settings()
    model, digest = load_model(args.baseline or args.finetuned, cfg, baseline=args.baseline is not None)
    confidence = cfg["evaluation"]["diagnostic_confidence"]
    if args.image is not None:
        frame = load_image(args.image, cfg)
        result, detections = predict(model, frame, cfg, confidence=confidence)
        if args.preview_run:
            path = run_directory(args.preview_run) / "preview.png"
            if not cv2.imwrite(str(path), result.plot()):
                raise OSError(f"Could not save preview: {path}")
        if args.show:
            cv2.imshow("NANNYCARE pose", result.plot())
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        print(json.dumps({"checkpoint_sha256": digest, "detections": detections}, allow_nan=False))
        return

    camera = cv2.VideoCapture(args.webcam, cv2.CAP_AVFOUNDATION)
    try:
        if not camera.isOpened():
            raise OSError("Camera unavailable. Check the index and camera permission for your terminal.")
        for index in range(args.frames):
            ok, frame = camera.read()
            if not ok:
                raise OSError(f"Camera capture failed at frame {index}")
            result, detections = predict(model, frame, cfg, confidence=confidence)
            print(json.dumps({"frame": index, "checkpoint_sha256": digest, "detections": detections},
                             allow_nan=False), flush=True)
            if args.show:
                cv2.imshow("NANNYCARE pose", result.plot())
                if (cv2.waitKey(1) & 0xff) in (27, ord("q")):
                    break
    finally:
        camera.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
