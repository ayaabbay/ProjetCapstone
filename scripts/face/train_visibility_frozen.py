"""Train the face visibility head with localization fully frozen."""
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

from src.face.train_visibility_frozen import (
    run_smoke,
    train_visibility_frozen,
    verify_heatmap_identity,
)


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
    parser.add_argument("--config", default=str(ROOT / "configs" / "face_visibility_frozen.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resume")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--identity-only", action="store_true")
    parser.add_argument("--prevent-sleep", action="store_true")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    if args.smoke and (args.resume or args.identity_only):
        parser.error("--smoke cannot be combined with --resume or --identity-only")
    if args.identity_only and args.resume:
        parser.error("--identity-only cannot be combined with --resume")
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    if args.prevent_sleep:
        _set_execution_state(True)
    try:
        if args.identity_only:
            result = verify_heatmap_identity(config, ROOT, device)
            print(json.dumps(result, indent=2), flush=True)
            return
        if args.smoke:
            run_smoke(config, ROOT, device)
            return
        resume_path = Path(args.resume) if args.resume else None
        if resume_path is not None and not resume_path.is_absolute():
            resume_path = ROOT / resume_path
        result = train_visibility_frozen(
            config, ROOT, device, resume_path=resume_path
        )
        print(json.dumps(result, indent=2), flush=True)
        if result["best_epoch"] > 0:
            from scripts.face.eval_visibility_frozen import evaluate_final

            evaluate_final(config, ROOT, device)
    finally:
        if args.prevent_sleep:
            _set_execution_state(False)


if __name__ == "__main__":
    main()
