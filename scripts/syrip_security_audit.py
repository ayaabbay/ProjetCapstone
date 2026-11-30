"""Audit past SyRIP exposure using receipts only. No reserved image or label is opened."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.common import sha256
from src.data.syrip_release import MANIFEST, DIGEST, released_rows, verified_bytes

RUNS = ROOT / "runs/finetuning"
DEST = RUNS / "syrip-security-v2"
MASTER = ROOT / "reports/phase2d/v3/syrip_manifest.csv"
MASTER_SHA = "29ff6a0908fbe7815449dfa88dfefb90b6d6160be2d9142232e9346d4a261517"
REPAIR = ROOT / "reports/syrip_annotation_repair/dataset_manifest_corrected.csv"
REPAIR_SHA = "cd622df4a51ee01f7b0c98566c7a03390351e9298f2163a70dcef975b9669256"
HISTORICAL = RUNS / "pose-deep-v1-audit"


def rows(path, digest):
    return list(csv.DictReader(verified_bytes(path.parent,path.name,digest).decode().splitlines()))


def signed_inventories():
    return rows(MASTER, MASTER_SHA), rows(REPAIR, REPAIR_SHA)


def audit():
    master, repaired = signed_inventories()
    reserved = {r["image"]: r for r in master if r["role"] == "test"}
    published = [r for role in ("train","validation") for r in released_rows(role)]
    assert not set(reserved) & {r["image"] for r in published}
    assert not {r["sha256"] for r in reserved.values() if r["sha256"]} & {r["sha256"] for r in published}
    assert len(master) == len({r["image"] for r in master}) == 5357
    repaired_ids = {r["sample_id"] for r in repaired if r["corrected_role"] in ("train","validation")}
    assert repaired_ids == {r["sample_id"] for r in published}
    previous = json.loads((HISTORICAL/"inventory_reconciliation.json").read_text())
    with (HISTORICAL/"syrip_inventory.csv").open() as stream:
        dev = list(csv.DictReader(stream))
    unknown = [r for r in dev if r["domain"] == "unreferenced"]
    from collections import defaultdict
    aliases = defaultdict(list)
    for row in dev:
        aliases[row["sha256"]].append(row["path"])
    duplicates = [names for names in aliases.values() if len(names) > 1]
    proofs = {}
    for name in ("syrip-deep-v1-coco", "syrip-deep-v1-historical", "syrip-deep-v1-seed-2027"):
        directory = RUNS/name
        record = json.loads((directory/"run.json").read_text())
        evaluation = json.loads((directory/record["history"][-1]["metrics"]).read_text())
        seen = {r["sample_id"] for r in evaluation["images"]}
        assert seen == {r["sample_id"] for r in published if r["corrected_role"] == "validation"}
        assert record["train"] == 139 and record["validation"] == 40
        assert record["provenance"]["sources"][str(REPAIR.relative_to(ROOT))] == REPAIR_SHA
        proofs[name] = {"validated_ids_match_release":len(seen), "training_count":record["train"],
                        "checkpoint_sha256_verified": sha256(directory/"last.pt")==record["checkpoints"]["last.pt"],
                        "individual_training_reads_logged":False}
    data = {"physical_jpeg_inventory": previous["total"], "historical_classes":previous["all_historical_files_by_domain"],
            "indexed_jpeg_paths":len(master), "unresolved_quarantined":len(unknown),
            "reserved_physical_paths":len(reserved),
            "reserved_eligible_references":sum(r["eligible"]=="True" for r in reserved.values()),
            "reserved_roles_via_metadata_only":dict(Counter(r["evaluation_cohort"] for r in reserved.values())),
            "unique_development_jpeg_byte_fingerprints":len(aliases), "duplicate_development_paths":duplicates,
            "n_unique_reserved_payloads":"unverified without reading payloads",
            "coco_instances_by_public_document_count":None,
            "cohort":{"train":139,"validation":40,"manifest_sha256":DIGEST},
            "proofs":proofs,
            "incident":{"initial_algorithm":"scripts/syrip_deep_audit.py selected directories and decoded with cv2.imdecode before checking historical roles",
                        "exposure":115, "montage_frames":15,
                        "payload_categories_inferred_from_metadata":{"synthetic":100,"real_aliases":15},
                        "affected_outputs":["syrip_inventory.csv","syrip.json","real-review/all-20.jpg"],
                        "first_outputs":"First inventory overwritten by filtered rerun. Original montage was replaced by the five-case development montage.",
                        "preserved_here":"Available receipts and later source revision are retained. No reconstruction of removed protected pixels.",
                        "decision_effect":"No known admission or model selection used the initial output. Exact earlier transient logs are unavailable.",
                        "historical_training_reader":"Old training path checked the original mixed COCO JSON for source metadata and geometry. Allowed sample IDs alone selected targets; the JSON file-level read had broader scope."},
            "recovery":{"real_sealed":0,"unreferenced_approved":0,"new_usable_examples":0}}
    with (DEST/"incident_and_inventory.json").open("x") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
    comparison = {"frozen_historical":{"train":139,"validation":40},
                  "alternative_development_only":{"train":141,"validation":39,
                   "move_together":["syrip:train_infant:18","syrip:train_infant:150"],
                   "group":"scene_real_150_18","use":"paired retraining only, loses historical comparison for moved frame"},
                  "independent":{"status":"awaiting_consent_and_rights","rows":[],"locked_before_use":True,
                   "separate_by":["infant","household","recording","scene","source"],
                   "strata":["supine","lateral","prone","low_light","blanket_occlusion","unoccluded","empty_scene"],
                   "required":["consent_reference","license","sha256","provenance","role","second_annotation_review"],
                   "use":"one frozen final comparison, never for threshold or checkpoint selection"}}
    with (DEST/"cohort_design.json").open("x") as stream:
        json.dump(comparison,stream,indent=2)
    print(json.dumps(data,ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    audit()
