"""Prepare disjoint MINI folds and matched COCO17 transfer initializations without training."""

import argparse
import csv
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn

from scripts.mini_pose_train import (
    load_checkpoint, load_config, loader, model_from, partition, read_json, run_path, save_checkpoint, save_json,
)
from src.data.common import checked_path, sha256
from src.data.mini_pose import MiniPoseDataset, sample_from_rgb
from src.data.mini_rgbd_loader import COCO_BODY_MAPPING
from src.data.phase2c_common import rgb
from src.data.syrip_yolo import decode_label
from src.models.mini_pose import heatmap_loss

SYRIP_AUDIT = ROOT / "reports/syrip_annotation_repair"
SYRIP_SOURCE = ROOT / "Data/syrip"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_folds(cfg, output):
    rows = partition("train", cfg)
    groups = sorted({r["sequence"] for r in rows})
    base = output / "folds"
    base.mkdir(exist_ok=True)
    official = torch.load(ROOT / cfg["backbone_weights"], map_location="cpu", weights_only=True)
    info = []
    for held in groups:
        train = [i for i, row in enumerate(rows) if row["sequence"] != held]
        validation = sorted((i for i, row in enumerate(rows) if row["sequence"] == held),
                            key=lambda i: int(rows[i]["frame_id"]))
        if not train or not validation:
            raise ValueError("Empty fold")
        for key in ("sequence", "sample_id", "rgb_sha256", "pixel_sha256"):
            if {rows[i][key] for i in train} & {rows[i][key] for i in validation}:
                raise ValueError(f"Sequence fold has shared {key}: {held}")
        # Verify the actual loader routes and fresh ImageNet initialization for every fold.
        train_set = MiniPoseDataset("train", cfg, indices=train, augment=True)
        validation_set = MiniPoseDataset("train", cfg, indices=validation)
        if held in {r["sequence"] for r in train_set.rows} or {r["sequence"] for r in validation_set.rows} != {held}:
            raise ValueError(f"Bad dataset route for fold {held}")
        for subset in (train_set, validation_set):
            batch = next(iter(loader(subset, cfg["batch_size"])))
            if (batch["image"].shape != (cfg["batch_size"], 3, *cfg["size_hw"])
                    or not batch["mask"].any(dim=1).all() or not torch.isfinite(batch["points"][batch["mask"]]).all()):
                raise ValueError(f"Invalid MINI pose batch in fold {held}")
        torch.manual_seed(cfg["seed"])
        fresh = model_from(cfg)
        if not all(torch.equal(value, official["features." + key])
                   for key, value in fresh.backbone.state_dict().items()):
            raise ValueError(f"Fold {held} did not start from ImageNet")
        head_sha = hashlib.sha256(fresh.head[-1].weight.detach().numpy().tobytes()).hexdigest()
        counts = {"held_out": held, "training_frames": len(train), "validation_frames": len(validation)}
        save_json(base / f"hold-{held}.json", {**counts, "partition_sha256": cfg["train_sha256"],
                                              "training_indices": train, "validation_indices": validation,
                                              "excluded_from_all_folds": ["01"],
                                              "seed": cfg["seed"], "init": "ImageNet independently for each fold",
                                              "init_head_sha256": head_sha,
                                              "fixed_stages": cfg["stages"], "batch_size": cfg["batch_size"],
                                              "optimizer_updates": 0})
        info.append(counts)
    print("Folds groupés préparés", info, flush=True)


class SyripTransferView(torch.utils.data.Dataset):
    """RGB-only, single-infant view over the released real COCO17 labels."""

    def __init__(self, rows, cfg, role, *, augment=False):
        if role not in ("train", "validation") or (augment and role != "train"):
            raise ValueError("SyRIP transfer uses only train and validation; augmentation is train-only")
        self.rows = [row for row in rows if row["corrected_role"] == role]
        self.cfg, self.augment, self.epoch = cfg, augment, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        from src.data.syrip_release import read_label, read_rgb

        frame = read_rgb(row)
        height, width = frame.shape[:2]
        if (width, height) != (int(row["width"]), int(row["height"])):
            raise ValueError(f"Wrong dimensions: {row['sample_id']}")
        encoded = read_label(row)
        box, keypoints = encoded[1:5], encoded[5:].reshape(17, 3)
        visible = keypoints[:, 2] > 0
        xy = np.where(visible[:, None], keypoints[:, :2] * [width, height], np.nan)
        rng = np.random.default_rng(np.random.SeedSequence([self.cfg["seed"], self.epoch, index]))
        sample = sample_from_rgb(frame, xy, self.cfg["size_hw"],
                                 policy=self.cfg["augmentation"] if self.augment else None, rng=rng)
        if not np.array_equal(sample["source_mask"].numpy(), visible):
            raise ValueError(f"Incompatible SyRIP visibility coordinates: {row['sample_id']}")
        return {**sample, "id": row["sample_id"],
                "box_cxcywh": torch.tensor(box * [width, height, width, height], dtype=torch.float32),
                "visibility": torch.from_numpy(keypoints[:, 2].astype(np.int64))}


def initialize_transfer(cfg, output, chosen):
    file = SYRIP_AUDIT / "dataset_manifest_corrected.csv"
    audit = read_json(ROOT / "configs/yolo_syrip/progressive.json")
    if sha256(file) != audit["audited_manifest_sha256"]:
        raise ValueError("The released real SyRIP cohort changed")
    allowed = [r for r in read_csv(file) if r["corrected_role"] in ("train", "validation")]
    if len(allowed) != 179 or any(row["domain"] != "infant_real" for row in allowed):
        raise ValueError("Unexpected released SyRIP cohort")
    counts = {role: sum(r["corrected_role"] == role for r in allowed) for role in ("train", "validation")}
    if counts != {"train": 139, "validation": 40}:
        raise ValueError("Unexpected released SyRIP partitions")
    for key in ("sample_id", "provenance_id", "scene_group", "sha256", "pixel_sha256"):
        split = [{r[key] for r in allowed if r["corrected_role"] == role} for role in counts]
        if "" in split[0] | split[1] or split[0] & split[1]:
            raise ValueError(f"Known train–validation overlap or missing metadata: {key}")
    mini = partition("train", cfg) + partition("validation", cfg)
    overlap = {name: len({r[name] for r in mini if r[name]} & {r[name] for r in allowed if r[name]})
               for name in ("sha256", "pixel_sha256", "provenance_id")}
    if any(overlap.values()):
        raise ValueError(f"Known MINI–SyRIP leakage: {overlap}")
    links = read_csv(SYRIP_AUDIT / "mini_source_links.csv")
    mini_roles = {(row["sequence"], row["frame_id"]): row["role"] for row in mini}
    linked = {role: sum(mini_roles.get((row["mini_sequence"], row["mini_frame"])) == role for row in links)
              for role in ("train", "validation")}
    # Both models start with the same newly seeded nonhomologous output channels.
    torch.manual_seed(cfg["seed"])
    a = model_from(cfg)
    a.head[-1] = nn.Conv2d(a.head[-1].in_channels, 17, 1)
    nn.init.normal_(a.head[-1].weight, std=.01)
    nn.init.zeros_(a.head[-1].bias)
    common = {key: value.clone() for key, value in a.state_dict().items()}
    mini_checkpoint = load_checkpoint(chosen)["model"]
    b = {k: v.clone() for k, v in common.items()}
    for key, value in b.items():
        old = mini_checkpoint[key]
        if key not in ("head.3.weight", "head.3.bias"):
            value.copy_(old)
        else:
            for coco, mini_index in COCO_BODY_MAPPING.items():
                value[coco].copy_(old[mini_index])
            other = [i for i in range(17) if i not in COCO_BODY_MAPPING]
            assert torch.equal(common[key][other], value[other])
            assert all(torch.equal(value[coco], old[index]) for coco, index in COCO_BODY_MAPPING.items())
    views = {role: SyripTransferView(allowed, cfg, role) for role in counts}
    annotation_counts = {role: [0, 0, 0] for role in counts}
    for role, view in views.items():
        for sample in view:
            for visibility, count in enumerate(torch.bincount(sample["visibility"], minlength=3).tolist()):
                annotation_counts[role][visibility] += count
    probes = {role: next(iter(loader(view, cfg["batch_size"]))) for role, view in views.items()}
    with torch.inference_mode():
        for params in (common, b):
            a.load_state_dict(params, strict=True)
            for batch in probes.values():
                heatmaps = a.eval()(batch["image"])
                loss = heatmap_loss(heatmaps, batch["points"], batch["mask"], cfg["size_hw"],
                                    cfg["gaussian_sigma_heatmap"])
                if heatmaps.shape != (cfg["batch_size"], 17, 48, 64) or not torch.isfinite(loss):
                    raise ValueError("COCO17 transfer shape or heatmap loss failed")
    plan_cfg = read_json(ROOT / "configs/mini_rgbd/optimization.json")["transfer"]
    yolo = ROOT / "runs/finetuning/syrip-aya-phase1-fit/best.pt"
    plan = {"seed": cfg["seed"], "cohort_manifest_sha256": sha256(file), "cohort_counts": counts,
            "input_batches": {role: list(batch["image"].shape) for role, batch in probes.items()},
            "coco_visibility_0_1_2": annotation_counts, "common_protocol": plan_cfg,
            "yolo_reference_path": str(yolo.relative_to(ROOT)), "yolo_reference_sha256": sha256(yolo),
            "mini_initialization": str(chosen.relative_to(ROOT)), "mini_initialization_sha256": sha256(chosen),
            "imagenet_initialization_sha256": cfg["backbone_sha256"], "copied_coco17_channels": COCO_BODY_MAPPING,
            "identical_new_channels": [i for i in range(17) if i not in COCO_BODY_MAPPING],
            "known_exact_overlap_with_released_syrip_real": overlap, "syrip_synthetic_links_excluded": linked,
            "outside_mini_train_validation_links_excluded": len(links) - sum(linked.values()),
            "optimizer_updates": 0}
    metadata = output / "transfer"
    metadata.mkdir()
    save_json(metadata / "cohort.json", {role: [{key: row[key] for key in ("sample_id", "image", "group_id", "scene_group",
                                                    "provenance_id", "sha256", "pixel_sha256", "derived_label",
                                                    "derived_label_sha256", "width", "height", "corrected_role")}
                                                for row in allowed if row["corrected_role"] == role]
                                         for role in ("train", "validation")})
    for name, params in (("A-imagenet", common), ("B-mini", b)):
        save_checkpoint(metadata / f"{name}.pt", {"model": params, "experiment": name, "provenance": plan})
    plan["sha256"] = {f.name: sha256(f) for f in sorted(metadata.glob("*.pt"))}
    save_json(metadata / "initializations.json", plan)
    print("Initialisations COCO17 produites", plan, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--mini", default="runs/finetuning/mini-fit-v1/best.pt")
    parser.add_argument("--folds-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    output = run_path(args.run)
    chosen = checked_path(ROOT / "runs/finetuning", Path(args.mini).relative_to("runs/finetuning"))
    if chosen.name != "best.pt" or "test" in chosen.parts:
        raise ValueError("Use the selected local MINI best checkpoint")
    write_folds(cfg, output)
    if not args.folds_only:
        initialize_transfer(cfg, output, chosen)


if __name__ == "__main__":
    main()
