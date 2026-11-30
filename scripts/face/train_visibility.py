"""Train the visibility head using only synthetic train-role occlusions."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.face.train_visibility import run_smoke, train_visibility


def _set_execution_state(prevent_sleep):
    if os.name != "nt":
        raise OSError("--prevent-sleep is supported only on Windows")
    continuous = 0x80000000
    system_required = 0x00000001
    flags = continuous | system_required if prevent_sleep else continuous
    result = ctypes.windll.kernel32.SetThreadExecutionState(flags)
    if not result:
        raise ctypes.WinError()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "face_visibility.json"),
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", help="Resume from weights/face_vis_last.pth")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--prevent-sleep",
        action="store_true",
        help="Temporarily request Windows to keep the system awake until exit",
    )
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    if args.smoke and args.resume:
        parser.error("--resume cannot be combined with --smoke")
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if args.prevent_sleep:
        _set_execution_state(True)
    try:
        if args.smoke:
            run_smoke(config, ROOT, torch.device(args.device))
        else:
            resume_path = Path(args.resume) if args.resume else None
            if resume_path is not None and not resume_path.is_absolute():
                resume_path = ROOT / resume_path
            result = train_visibility(
                config, ROOT, torch.device(args.device), resume_path=resume_path
            )
            print(json.dumps(result, indent=2), flush=True)
            if result["best_epoch"] > 0:
                from scripts.face.eval_visibility import evaluate_final

                evaluate_final(config, ROOT, torch.device(args.device))
    finally:
        if args.prevent_sleep:
            _set_execution_state(False)


if __name__ == "__main__":
    main()
