"""Compare a COCO baseline and an optional fine-tuned checkpoint on real validation."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.syrip_finetuning import load_model, pilot_views, run_directory, settings
from src.data.syrip_pose_metrics import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--finetuned", type=Path)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    cfg = settings()
    _, validation, _ = pilot_views(cfg)
    baseline, digest = load_model(args.baseline, cfg, baseline=True)
    result = {"cohort": "real", "role": "validation", "examples": len(validation),
              "evaluation": cfg["evaluation"], "image_size": cfg["image_size"], "device": cfg["device"],
              "view_manifest_sha256": cfg["view_manifest_sha256"],
              "baseline": {"sha256": digest, **evaluate(baseline, validation.rows, cfg)}}
    if args.finetuned:
        model, digest = load_model(args.finetuned, cfg)
        result["finetuned"] = {"sha256": digest, **evaluate(model, validation.rows, cfg)}
        result["delta_ap50_95"] = {
            key: result["finetuned"]["coco_ap"][key]["ap50_95"] - result["baseline"]["coco_ap"][key]["ap50_95"]
            for key in ("bbox", "keypoints")
        }
    output = run_directory(args.run) / "evaluation.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
