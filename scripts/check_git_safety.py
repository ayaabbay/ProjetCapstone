"""Inspect Git candidates and tracked paths without staging or publishing.

The temporary index evaluates ignores; the real index is read separately so
already-tracked private data cannot be hidden by .gitignore.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.common import write_json

IGNORE_PROBES = [
    "Data/infanface-public/images/ads/example.jpg", "Data/signals001.edf",
    "reports/source_baseline.csv", "reports/figures/example.png",
    "notebooks/executed/01_air400_exploration.ipynb", ".venv/bin/python",
    ".venv-yolo/bin/python", "runs/pose/train/results.csv", "weights/model.pt",
    "weights/model.pth", "weights/model.safetensors", "weights/model.onnx",
    ".env", ".env.local", ".aws/credentials", ".codex/session.json", "private.key",
    "local_data_config.json",
]


def inspect_path(root, name):
    """No opening symlink targets, dataless files, or large binary payloads."""
    path = root / name
    if path.is_symlink():
        return [name + ": symlink requires manual review"]
    if not path.is_file():
        return [name + ": missing or nonregular"]
    s = path.stat()
    if getattr(s, "st_flags", 0) & 0x40000000:
        return [name + ": dataless; not opened"]
    if s.st_size > 5 * 1024**2:
        return [name + ": exceeds 5 MiB"]
    if path.suffix == ".ipynb":
        try:
            data = json.loads(path.read_text())
            if any(c.get("outputs") or c.get("execution_count") is not None
                   or c.get("attachments") for c in data["cells"]):
                return [name + ": notebook output, attachment or execution state"]
        except (ValueError, KeyError):
            return [name + ": unreadable notebook"]
    return []


def audit(root=ROOT):
    root = Path(root).resolve()
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    def run(args, **kwargs):
        return subprocess.run(args, cwd=root, env=env, check=True,
                              capture_output=True, **kwargs)
    with tempfile.TemporaryDirectory(prefix="nannycare-git-") as temp:
        run(["git", "init", "--quiet", temp])
        command = ["git", f"--git-dir={Path(temp)/'.git'}", f"--work-tree={root}"]
        names = run(command + ["ls-files", "--others", "--exclude-standard", "-z"])
        candidates = sorted(n for n in names.stdout.decode().split("\0") if n)
        real = (root / ".git").exists()
        tracked = run(["git", "ls-files", "-z"]).stdout.decode().split("\0") if real else []
        tracked = sorted(n for n in tracked if n)
        def ignored(names):
            if not names:
                return []
            result = subprocess.run(command + ["check-ignore", "--no-index", "--stdin"],
                input="\n".join(names)+"\n", text=True, capture_output=True, cwd=root, env=env)
            if result.returncode not in [0, 1]:
                raise RuntimeError(result.stderr)
            return result.stdout.splitlines()
        risks = [n + ": tracked but ignored/private" for n in ignored(tracked)]
        for name in sorted(set(candidates + tracked)):
            risks.extend(inspect_path(root, name))
        probes = ignored(IGNORE_PROBES)
        return {"real_git_repository_present": real,
            "method": "temporary index plus real tracked paths; no add/commit/push",
            "source_files_eligible_for_git": len(candidates), "tracked_files": len(tracked),
            "risky_candidates": sorted(set(risks)), "ignore_examples_checked": IGNORE_PROBES,
            "ignore_examples_passed": sorted(probes) == sorted(IGNORE_PROBES),
            "manual_review_required": "Secrets, rights, identifiers and document contents still need human review",
            "no_git_add_or_commit_performed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional report; no historical output overwritten by default")
    args = parser.parse_args()
    result = audit()
    if args.output:
        if args.output.exists():
            raise SystemExit("Refusing to overwrite an existing Git safety report")
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["risky_candidates"] or not result["ignore_examples_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
