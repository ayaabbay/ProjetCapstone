"""Command-line entry point for face HRNet fine-tuning."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.face.train import run_smoke, train_model  # noqa: E402
import torch  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "face_finetune.json"),
        help="Training configuration JSON",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", help="Resume from a face_hrnet_last.pth checkpoint")
    parser.add_argument(
        "--smoke", action="store_true",
        help="Run the 16-sample, 30-iteration smoke test instead of full training",
    )
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    if args.smoke:
        if args.resume:
            parser.error("--resume cannot be combined with --smoke")
        run_smoke(config, ROOT, device)
    else:
        resume_path = Path(args.resume) if args.resume else None
        if resume_path is not None and not resume_path.is_absolute():
            resume_path = ROOT / resume_path
        train_model(config, ROOT, device, resume_path=resume_path)


if __name__ == "__main__":
    main()
