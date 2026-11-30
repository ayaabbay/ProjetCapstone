"""Run the frozen HRNet-W18 facial-landmark model on one image."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch

from src.data.phase2c_common import image_tensor, rgb
from src.face.crop import crop_affine
from src.face.heatmap import decode_heatmaps, map_back
from src.face.hrnet import build_hrnet_w18


CHECKPOINT = PROJECT_ROOT / "weights" / "face_hrnet_best.pth"
VISUAL_DIR = PROJECT_ROOT / "reports" / "face_final" / "inference_visuals"
INPUT_SIZE = 256
FACE_MARGIN = 1.3
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _crop_points(image, crop_box):
    height, width = image.shape[:2]
    if crop_box is None:
        corners = np.array(
            [[0, 0], [width - 1, height - 1]], dtype=np.float32
        )
        margin = 1.0
    else:
        x, y, box_width, box_height = crop_box
        if (
            x < 0
            or y < 0
            or box_width <= 0
            or box_height <= 0
            or x + box_width > width
            or y + box_height > height
        ):
            raise ValueError("Crop box x,y,width,height must be inside the image")
        corners = np.array(
            [
                [x, y],
                [x + box_width - 1, y + box_height - 1],
            ],
            dtype=np.float32,
        )
        margin = FACE_MARGIN
    affine, inverse = crop_affine(
        corners,
        np.ones(2, dtype=bool),
        out_size=INPUT_SIZE,
        margin=margin,
    )
    return affine, inverse


def _draw_landmarks(image_rgb, points, output_path):
    annotated = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)
    for index, (x, y) in enumerate(points):
        if not np.isfinite([x, y]).all():
            continue
        center = (int(round(float(x))), int(round(float(y))))
        cv2.circle(annotated, center, 2, (0, 0, 255), thickness=-1)
        if index % 8 == 0:
            cv2.putText(
                annotated,
                str(index),
                (center[0] + 2, center[1] - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), annotated):
        raise OSError(f"Could not save visualization: {output_path}")


def infer(image_path, crop_box=None, device="cpu", visualize=False):
    source = Path(image_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    image = rgb(source)
    affine, inverse = _crop_points(image, crop_box)
    crop_rgb = cv2.warpAffine(
        image,
        affine[:2].astype(np.float32),
        (INPUT_SIZE, INPUT_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    tensor = image_tensor(crop_rgb).unsqueeze(0)
    model = build_hrnet_w18(68).to(device).eval()
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise TypeError("Fine-tuned checkpoint is missing model_state_dict")
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Strict checkpoint load failed: {incompatible}")
    model.to(device)
    normalized = (tensor.to(device) - MEAN.to(device)) / STD.to(device)
    with torch.inference_mode():
        model(normalized)
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        heatmaps = model(normalized)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
    predicted_crop, confidence = decode_heatmaps(
        heatmaps[0].detach().cpu().numpy(), input_size=INPUT_SIZE
    )
    predicted_original = map_back(predicted_crop, inverse)

    result = {
        "image": str(source),
        "checkpoint": str(CHECKPOINT.relative_to(PROJECT_ROOT)),
        "crop_box_xywh": list(crop_box) if crop_box is not None else None,
        "points_original_xy": predicted_original.tolist(),
        "confidence": confidence.tolist(),
        "inference_seconds": elapsed,
        "device": device,
    }
    if visualize:
        output_path = VISUAL_DIR / f"{source.stem}_landmarks.png"
        _draw_landmarks(image, predicted_original, output_path)
        result["visualization"] = str(output_path)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Path to the source image")
    parser.add_argument(
        "--crop",
        nargs=4,
        type=float,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="Optional face detector box in source pixels; expanded by 1.3",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    result = infer(
        args.image,
        crop_box=args.crop,
        device=args.device,
        visualize=args.visualize,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
