"""Read-only qualification of the current training-only domains."""

from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.mini_pose_prepare_transfer import SYRIP_SOURCE, read_csv
from scripts.mini_pose_train import partition, read_json, save_json
from scripts.syrip_transfer import inputs
from src.data.common import checked_path, sha256
from src.data.mini_pose import source_path


def audit_pool(label, rows, reference, keys):
    return {"count": len(rows), "groups": len({r["group_id"] for r in rows}),
            "missing_provenance": sum(not r["provenance_id"] for r in rows),
            **{key: {"missing": sum(not r[key] for r in rows),
                     "duplicates": len(rows) - len({r[key] for r in rows}),
                     "validation_overlaps": len({r[key] for r in rows if r[key]} &
                                                {r[key] for r in reference if r[key]})} for key in keys}}


def qualify(cfg, real, *, verify_files=True):
    train, validation = ([r for r in real if r["corrected_role"] == role] for role in ("train", "validation"))
    mini_train, mini_validation = (partition(role, cfg) for role in ("train", "validation"))
    annotated = read_json(SYRIP_SOURCE / "annotations/person_keypoints_train_pre_infant.json")
    original = {Path(r["file_name"]).name: r for r in annotated["images"]}
    raw = ROOT / "reports/phase2d/v3/syrip_manifest.csv"
    candidates = [r for r in read_csv(raw) if r["role"] == "train" and r["pool"] == "pretrain_mixed"
                  and r["exclusion_reason"] == "labeled_keypoints_outside_actual_image"]
    pools = {"adult_synthetic": [], "coco_adults": []}
    for row in candidates:
        meta = original[Path(row["image"]).name]
        pool = "coco_adults" if meta.get("coco_url") else "adult_synthetic"
        pools[pool].append((row, meta))
    if [len(pools[key]) for key in pools] != [1617, 408]:
        raise ValueError("The two previous domain-only candidate pools do not match")
    keys = ("sha256", "pixel_sha256", "provenance_id")
    result = {"real_training": audit_pool("real", train, validation, keys),
              "mini_training": audit_pool("mini", mini_train, validation + mini_validation, keys),
              "real_validation": {"count": len(validation), "use": "evaluation-only, no domain labels during training"}}
    if any(result[k][key]["validation_overlaps"] for k in ("real_training", "mini_training") for key in keys):
        raise ValueError("Known development leakage between training domains and validation")
    result["real_training"].update(pose_channels=17, domain_admissible=len(train),
                                   terms="Existing local academic scope. SyRIP release has no general image redistribution grant.")
    result["mini_training"].update(pose_channels=12, domain_admissible=len(mini_train),
                                   terms="CC BY-NC-SA 4.0, cite Hesse et al. Only 12 verified correspondences for pose.")
    for name, pool in pools.items():
        result[name] = audit_pool(name, [r for r, _ in pool], validation, keys)
        result[name].update(pose_admissible=0, domain_admissible=0,
                            licenses=dict(Counter(str(meta.get("license", "unrecorded")) for _, meta in pool)),
                            decision=("Separate possible adult-real domain. Confirm each Flickr licence, attribution and identity."
                                      if name == "coco_adults" else "Likely adult synthetic. Per-render source and rights are unverified."))
    if verify_files:
        for row in train + validation:
            image = checked_path(SYRIP_SOURCE, row["image"])
            label = checked_path(ROOT / "reports/syrip_annotation_repair", row["derived_label"])
            if sha256(image) != row["sha256"] or sha256(label) != row["derived_label_sha256"]:
                raise ValueError(f"Changed real training/validation input: {row['sample_id']}")
        result["real_training"]["verified_files"] = 2 * len(train)
        result["real_validation"]["verified_files"] = 2 * len(validation)
        for row in mini_train:
            for key in ("rgb", "joints_2Ddep", "joints_3D"):
                if sha256(source_path(row[key])) != row[f"{key}_sha256"]:
                    raise ValueError(f"Changed MINI training input: {row['sample_id']}")
        result["mini_training"]["verified_files"] = 3 * len(mini_train)
        for name, pool in pools.items():
            valid = sum(sha256(checked_path(SYRIP_SOURCE, row["image"])) == row["sha256"] for row, _ in pool)
            result[name]["verified_images"] = valid
    result["sources"] = {"syrip": "https://coe.northeastern.edu/Research/AClab/SyRIP/README.md",
                         "mini": "https://obj-web.iosb.fraunhofer.de/content/sensornetze/bewegungsanalyse/mini-rgbd-license.txt",
                         "coco": "https://cocodataset.org/dataset/termsofuse.htm",
                         "fidip": "https://github.com/ostadabbas/Infant-Pose-Estimation#license"}
    return result


if __name__ == "__main__":
    config, _, released = inputs()
    stats = qualify(config, released)
    output = ROOT / "runs/finetuning/syrip-next-preflight"
    output.mkdir(exist_ok=True)
    save_json(output / "data_qualification.json", stats)
    for key, value in stats.items():
        print(key, value, flush=True)
