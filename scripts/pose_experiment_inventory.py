"""Index local training receipts without inspecting any test dataset."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.common import sha256

RUNS = ROOT / "runs/finetuning"


def inventory():
    records = []
    for receipt in sorted(RUNS.glob("*/run.json")) + sorted((RUNS / "syrip-professional").glob("*/run.json")):
        if receipt.parent.name.startswith("syrip-deep-"):
            continue
        run = json.loads(receipt.read_text())
        history = next((run[key] for key in ("history", "milestones", "epochs")
                        if isinstance(run.get(key), list)), [])
        updates = run.get("updates", run.get("steps"))
        if updates is None and history and all(isinstance(item.get("updates"), int) for item in history):
            updates = sum(item["updates"] for item in history)
        checkpoints = {}
        for name in ("best.pt", "last.pt", "best_resume.pt", "best_exploratory.pt"):
            path = receipt.parent / name
            if path.is_file():
                digest = sha256(path)
                expected = run.get("checkpoints", {}).get(name)
                checkpoints[name] = {"sha256": digest, "manifest_verification": digest == expected if expected else None}
        records.append({"receipt": str(receipt.relative_to(ROOT)), "receipt_sha256": sha256(receipt),
                        "status": run.get("status"), "stop_reason": run.get("stop_reason", run.get("error")),
                        "reported_updates": updates, "checkpoints": checkpoints,
                        "checkpoint_file_hashes_do_not_prove_parameter_changes": True,
                        "metrics_rows": len(history), "receipt_fields": run})
    return records


if __name__ == "__main__":
    records = inventory()
    target = RUNS / "pose-deep-v1-audit/history.json"
    target.write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    for record in records:
        print(record["receipt"], record["status"], record["reported_updates"], record["metrics_rows"])
