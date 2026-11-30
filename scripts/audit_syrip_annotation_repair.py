"""Trace SyRIP targets to native MINI frames and audit shared scenes offline."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image

from scripts.audit_syrip_full import DEST as FULL, fingerprints, panel, write_csv
from src.data.common import check_disk_space, checked_path, is_local
from src.data.mini_rgbd_loader import COCO_BODY_MAPPING, load_joints
from src.data.syrip_yolo import FLIP17, SOURCE, clip_box, decode_label, local_bytes, validate_image_readonly

DEST = ROOT / "reports/syrip_annotation_repair"
MINI = ROOT / "Data/MINI-RGBD_web"
COCO = "annotations/person_keypoints_train_infant.json"
MAP = {0: 24, **COCO_BODY_MAPPING}
COCO_IDS, MINI_IDS = list(MAP), list(MAP.values())
REFS = (10020, 10033, 10165, 10398, 10486, 10546, 10603, 10736, 10882, 10997)
REAL_LABEL_REVIEW = {279, 479, 1, 146}


def rows_at(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def row_id(row):
    return int(row["sample_id"].rsplit(":", 1)[1])


def read_image(path):
    with Image.open(io.BytesIO(local_bytes(path))) as im:
        return np.asarray(im.convert("RGB"))[:, :, ::-1].copy()


def read_syrip(row):
    h, w = int(row["height"]), int(row["width"])
    path = checked_path(SOURCE, row["image"])
    blob = validate_image_readonly(path, row["sha256"], (w, h))
    with Image.open(io.BytesIO(blob)) as im:
        array = np.asarray(im.convert("RGB"))
    pixel_sha = hashlib.sha256(np.asarray(array.shape, dtype="<i8").tobytes() + array.tobytes()).hexdigest()
    if pixel_sha != row["pixel_sha256"]:
        raise ValueError(f"Changed pixel content: {row['sample_id']}")
    return array[:, :, ::-1].copy()


def native_files(original):
    match = re.fullmatch(r"(\d{2})/syn_(\d{5})\.png", original)
    if match is None or match[1] == "03":
        raise ValueError("Invalid or reserved MINI provenance")
    sequence, frame = match.groups()
    base = MINI / sequence
    return sequence, frame, {
        "rgb": base / "rgb" / f"syn_{frame}.png",
        "depth": base / "depth" / f"syn_{frame}_depth.png",
        "mask": base / "fg_mask" / f"mask_{frame}.png",
        "joints_2d": base / "joints_2Ddep" / f"syn_joints_2Ddep_{frame}.txt",
        "joints_3d": base / "joints_3D" / f"syn_joints_3D_{frame}.txt",
        "pose": base / "smil_params" / f"{frame}_pose.txt",
        "translation": base / "smil_params" / f"{frame}_trans.txt",
        "shape": base / "smil_shape_betas.txt",
        "background_plane": base / "bg_plane.txt",
    }


def rms(first, second):
    return float(np.sqrt(np.square(first - second).sum(axis=-1).mean()))


def native_probe(synthetic, images, annotations, visual):
    out = []
    proposals = defaultdict(list)
    matched_z = []
    matched_xy = []
    for row in synthetic:
        sample = row_id(row)
        record = images[sample]
        ann = annotations[sample]
        if (record["file_name"], record["original_file_name"], ann["id"]) != (
            Path(row["image"]).name, row["original_file_name"], int(row["annotation_id"])
        ):
            raise ValueError(f"COCO source join mismatch for {sample}")
        sequence, frame, paths = native_files(record["original_file_name"])
        avail = {kind: is_local(path) for kind, path in paths.items()}
        result = {"sample_id": row["sample_id"], "role": row["role"], "mini_sequence": sequence, "mini_frame": frame,
                  "syrip_image": row["image"], "original_file_name": record["original_file_name"],
                  **{f"{k}_path": str(p.relative_to(ROOT)) for k, p in paths.items()},
                  **{f"{k}_local": v for k, v in avail.items()},
                  "render_camera_local": False, "render_transform_local": False}
        points = np.asarray(ann["keypoints"], dtype=float).reshape(17, 3)
        if not np.array_equal(np.flatnonzero(points[:, 2]), COCO_IDS):
            raise ValueError(f"Unexpected source visibility for {sample}")
        if avail["joints_2d"]:
            native = load_joints(paths["joints_2d"])
            source_xy = native[MINI_IDS, :2]
            target_xy = points[COCO_IDS, :2]
            direct = rms(source_xy, target_xy)
            proposals["identity"].append(direct)
            proposals["swap_xy"].append(rms(source_xy[:, ::-1], target_xy))
            proposals["mirror_x"].append(rms(source_xy * [-1, 1] + [639, 0], target_xy))
            proposals["mirror_y"].append(rms(source_xy * [1, -1] + [0, 479], target_xy))
            proposals["normalized_misinterpreted"].append(rms(source_xy / [640, 480], target_xy))
            design = np.c_[source_xy, np.ones(len(source_xy))]
            transform = np.linalg.lstsq(design, target_xy, rcond=None)[0]
            result.update({"mini_2d_exact_13": bool(np.array_equal(source_xy, target_xy)),
                           "mini_2d_direct_rmse_px": direct, "mini_2d_nose_error_px": float(np.linalg.norm(source_xy[0]-target_xy[0])),
                           "affine_minus_identity_max": float(np.abs(transform - np.array([[1,0],[0,1],[0,0]])).max())})
            if avail["joints_3d"]:
                xyz = load_joints(paths["joints_3d"])[:, :3]
                if np.all(np.abs(xyz[:, 2]) > 1e-8):
                    matched_z.append(xyz[:, :2] / xyz[:, 2:3])
                    matched_xy.append(native[:, :2])
        if avail["rgb"]:
            native_rgb = read_image(paths["rgb"])
            rendered = read_syrip(row)
            if native_rgb.shape == rendered.shape:
                result["mini_rgb_exact_pixels"] = bool(np.array_equal(native_rgb, rendered))
                result["mini_rgb_mean_abs_difference"] = float(
                    np.abs(native_rgb.astype(np.int16) - rendered.astype(np.int16)).mean())
                nh, dh = fingerprints(native_rgb)
                nr, dr = fingerprints(rendered)
                result["mini_rgb_phash_distance"] = (nh ^ nr).bit_count()
                result["mini_rgb_dhash_distance"] = (dh ^ dr).bit_count()
        if sample in REFS:
            rendered = read_syrip(row)
            box = np.array(clip_box(ann["bbox"], rendered.shape[1], rendered.shape[0]))
            right = panel(rendered, box, points, f"SyRIP {sample} / cibles publiees", 520, 390)
            if avail["rgb"]:
                left = panel(native_rgb, box, points, f"MINI {sequence}/{frame} / memes coordonnees", 520, 390)
            else:
                left = np.full_like(right, 32)
                cv2.putText(left, f"MINI {sequence}/{frame} indisponible localement", (12,36),
                            cv2.FONT_HERSHEY_SIMPLEX, .64, (240,240,240), 1, cv2.LINE_AA)
            cv2.imwrite(str(visual / f"source_{sample}.png"), np.hstack((left, right)))
        out.append(result)
    p, q = np.asarray(matched_z), np.asarray(matched_xy)
    holdout = np.arange(len(p)) % 2 == 1
    projection, residuals = {}, []
    for axis, label in enumerate(("x", "y")):
        x, y = p[~holdout, :, axis].ravel(), q[~holdout, :, axis].ravel()
        slope, offset = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
        projection[label] = [float(slope), float(offset)]
        residuals.append(p[holdout, :, axis] * slope + offset - q[holdout, :, axis])
    return out, {
        "mini_frames_by_modality": {k: sum(row[f"{k}_local"] for row in out) for k in paths},
        "mini_2d_exact_13": sum(r.get("mini_2d_exact_13", False) for r in out),
        "residuals_mini_to_published_coco": {
            name: {"median_px": float(np.median(x)), "max_px": float(max(x))}
            for name, x in proposals.items()},
        "max_fitted_affine_difference_from_identity": max(
            r.get("affine_minus_identity_max", 0.) for r in out),
        "native_pinhole_regression": {"params": projection, "held_out_frames": int(holdout.sum()),
            "held_out_rmse_px": float(np.sqrt(np.mean(np.square(residuals).sum(axis=0)))),
            "held_out_max_px": float(np.sqrt(np.square(residuals).sum(axis=0)).max()),
            "use": "diagnostic on MINI native 3D versus 2D only"},
        "syrip_rgb_equal_native_count": sum(r.get("mini_rgb_exact_pixels", False) for r in out),
        "native_rgb_compared": sum("mini_rgb_exact_pixels" in r for r in out),
        "median_mean_abs_diff_syrip_vs_mini_rgb": float(np.median(
            [r["mini_rgb_mean_abs_difference"] for r in out if "mini_rgb_mean_abs_difference" in r])),
    }


def tiles(image, size):
    im = cv2.resize(image, (size * 8, size * 6), interpolation=cv2.INTER_AREA)
    return im.reshape(6, size, 8, size, 3).transpose(0,2,1,3,4).reshape(48, -1)


def scene_probe(samples, *,
                coarse_pixel_threshold=5., minimum_coarse_tiles=16,
                fine_pixel_threshold=4., minimum_fine_tiles=22):
    """Measure homologous background patches at the same raster positions."""
    fine, low, complexity, hashes = [], [], [], []
    for row in samples:
        im = read_syrip(row)
        entry = tiles(im, 12).astype(np.int16)
        fine.append(entry)
        low.append(tiles(im, 4).astype(np.int16))
        complexity.append(entry.reshape(48, -1, 3).std(axis=1).mean(axis=1))
        hashes.append(fingerprints(im))
    low = np.asarray(low, dtype=np.int16)
    complexity = np.asarray(complexity)
    results = []
    suspects = []
    quad = (np.arange(48).reshape(6,8) // 8 >= 3).astype(int) * 2
    quad += (np.arange(48).reshape(6,8) % 8 >= 4).astype(int)
    quad = quad.ravel()
    for i, left in enumerate(samples):
        shortlist = np.flatnonzero((np.abs(low[i + 1:] - low[i]).mean(axis=2) < coarse_pixel_threshold)
                                  .sum(axis=1) >= minimum_coarse_tiles) + i + 1
        for j in shortlist:
            right = samples[j]
            errors = np.abs(fine[i] - fine[j]).mean(axis=1)
            agreement = (errors < fine_pixel_threshold) & (complexity[i] >= 7) & (complexity[j] >= 7)
            support = [int(agreement[quad == q].sum()) for q in range(4)]
            n = sum(support)
            record = {
                "left": left["sample_id"], "right": right["sample_id"],
                "left_role": left["role"], "right_role": right["role"],
                "left_group": left["group_id"], "right_group": right["group_id"],
                "fine_tiles": n, "quadrant_tiles": support,
                "phash": (hashes[i][0] ^ hashes[j][0]).bit_count(),
                "dhash": (hashes[i][1] ^ hashes[j][1]).bit_count(),
            }
            if n >= minimum_fine_tiles and min(support) >= 2:
                results.append(record)
            elif n >= 15 and left["role"] != right["role"]:
                suspects.append(record)
    return results, suspects


def write_scene_figure(name, pairs, rows, annotations=None):
    selected = []
    for pair in pairs:
        plates = []
        for key in (pair["left"], pair["right"]):
            row = rows[key]
            src = read_syrip(row)
            ann = annotations.get(row_id(row)) if annotations is not None else None
            if ann is None:
                h,w = src.shape[:2]
                box, points = np.array([0,0,w-1,h-1]), np.zeros((17,3))
            else:
                box = np.array(clip_box(ann["bbox"], src.shape[1], src.shape[0]))
                points = np.array(ann["keypoints"]).reshape(17,3)
            label = f"{row['role']} {row_id(row)} - {row['group_id'].split(':')[0]} - {pair['fine_tiles']}/48"
            plates.append(panel(src, box, points, label, 390, 205))
        selected.append(np.hstack(plates))
    if selected:
        cv2.imwrite(str(name), np.vstack(selected))


def real_scene_registration(real, annotations, visual):
    """Register the perceptually closest real train/val pairs for visual review."""
    features, signatures, sizes = {}, {}, {}
    sift = cv2.SIFT_create(nfeatures=450)
    for row in real:
        key = row["sample_id"]
        image = read_syrip(row)
        signatures[key] = fingerprints(image)
        h, w = image.shape[:2]
        scale = 432 / max(h, w)
        gray = cv2.cvtColor(cv2.resize(image, (round(w*scale), round(h*scale))), cv2.COLOR_BGR2GRAY)
        features[key] = sift.detectAndCompute(gray, None)
        sizes[key] = gray.size
    train, val = ([r["sample_id"] for r in real if r["role"] == role] for role in ("train", "validation"))
    def hamming(keys):
        return [(a ^ b).bit_count() for a, b in zip(signatures[keys[0]], signatures[keys[1]])]
    all_pairs = sorted(((a,b) for a in train for b in val), key=lambda pair: (sum(hamming(pair)), pair))
    explicit = ("syrip:train_infant:150", "syrip:train_infant:18")
    selected = list(dict.fromkeys([*all_pairs[:120], explicit]))
    lookup = {row["sample_id"]: row for row in real}
    matcher = cv2.BFMatcher()
    results = []
    for a, b in selected:
        kp1, desc1 = features[a]
        kp2, desc2 = features[b]
        if desc1 is None or desc2 is None or len(desc2) < 2:
            continue
        best = [m for m, n in matcher.knnMatch(desc1, desc2, k=2) if m.distance < .72*n.distance]
        strong = 0
        f1, f2 = 0., 0.
        if len(best) >= 4:
            xy1 = np.array([kp1[m.queryIdx].pt for m in best], np.float32)
            xy2 = np.array([kp2[m.trainIdx].pt for m in best], np.float32)
            _, inliers = cv2.findHomography(xy1, xy2, cv2.RANSAC, 2.5)
            if inliers is not None:
                kept = inliers.ravel().astype(bool)
                strong = int(kept.sum())
                if strong >= 3:
                    f1, f2 = (float(cv2.contourArea(cv2.convexHull(xy[kept]))) / sizes[key]
                              for xy, key in ((xy1, a), (xy2, b)))
        hp, hd = hamming((a, b))
        results.append({"left": a, "right": b, "inliers": strong, "matches": len(best),
                        "support_area_train": f1, "support_area_validation": f2, "phash": hp, "dhash": hd})
    results.sort(key=lambda r: (-r["inliers"], r["phash"] + r["dhash"]))
    for offset in range(0, min(len(results), 12), 6):
        plates = []
        for pair in results[offset:offset+6]:
            two = []
            for k in ("left", "right"):
                row = lookup[pair[k]]
                image = read_syrip(row)
                ann = annotations[row_id(row)]
                box = np.array(clip_box(ann["bbox"], image.shape[1], image.shape[0]))
                points = np.array(ann["keypoints"]).reshape(17,3)
                title = f"{row['role']} {row_id(row)} - SIFT {pair['inliers']} inliers"
                two.append(panel(image, box, points, title, 410, 245))
            plates.append(np.hstack(two))
        cv2.imwrite(str(visual / f"possible_real_scenes_{offset//6+1}.jpg"), np.vstack(plates))
    return {"train_val_pairs_screened_by_hash": len(all_pairs), "registered_pairs": len(results),
            "pairs": results}


def scene_components(samples, matches, *, add_source_groups=False):
    parents = {r["sample_id"]: r["sample_id"] for r in samples}
    def root(value):
        while parents[value] != value:
            value = parents[value]
        return value
    def merge(a, b):
        ra, rb = sorted((root(a), root(b)))
        parents[rb] = ra
    if add_source_groups:
        found = {}
        for row in samples:
            key, group = row["sample_id"], row["group_id"]
            merge(key, found.setdefault(group, key))
    for pair in matches:
        merge(pair["left"], pair["right"])
    return {key: root(key) for key in parents}


def export_audited_view(data, visual):
    source = {r["sample_id"]: r for r in rows_at(DEST / "mini_source_links.csv")}
    scene = {r["sample_id"]: r for r in rows_at(DEST / "synthetic_scene_groups.csv")}
    geometry = json.loads((DEST / "geometry_measurements.json").read_text())
    scene_measure = json.loads((DEST / "scene_measurements.json").read_text())
    real_measure = json.loads((DEST / "real_scene_registration.json").read_text())
    if (len(source), geometry["mini_2d_exact_13"], len(scene)) != (854, 694, 854):
        raise ValueError("Recheck visual decisions on this changed evidence")
    if set(scene_measure["synthetic"]["training_groups_linked_to_validation"]) != {
        "MINI:02", "MINI:04", "MINI:05", "MINI:06", "MINI:07", "MINI:08", "MINI:09", "MINI:10"
    }:
        raise ValueError("Recheck scene decisions on this changed evidence")
    pair = next(p for p in real_measure["pairs"] if p["left"] == "syrip:train_infant:150"
                and p["right"] == "syrip:train_infant:18")
    if pair["inliers"] < 20:
        raise ValueError("Recheck the real pair registration")
    if not all((visual / f"source_{i}.png").exists() for i in REFS):
        raise ValueError("Missing inspected source overlays")
    view = DEST / "yolo_validated_v1"
    view.mkdir(exist_ok=False)
    records = []
    lists = defaultdict(list)
    for row in data:
        sample, domain = row_id(row), row["domain"]
        key = row["sample_id"]
        corrected_role = ""
        evidence = ""
        group = row["group_id"]
        if domain == "infant_synthetic_mini":
            group = scene[key]["sequence_and_decoration_component"]
            evidence = "mini_source_links.csv"
            if sample in REFS:
                status = "EXCLUE"
                reason = "Projection publiée visiblement discordante avec le corps rendu"
                evidence = f"visual_comparisons/source_{sample}.png"
            elif source[key].get("mini_2d_exact_13") == "True":
                status = "INCERTAINE"
                reason = "13 coordonnées recopiées à l’identique du repère MINI, sans projection du rendu vérifiée"
            else:
                status = "INCERTAINE"
                reason = "Pas de frame MINI locale ni de paramètres du rendu permettant de démontrer l’alignement"
            action = "quarantaine_synthetique"
        elif domain == "coco_val2017":
            status, action = "INCERTAINE", "cohorte_auxiliaire_non_admise"
            reason = "Conversion numérique valide, couverture d’instances et provenance non validées pour le benchmark nourrisson"
            evidence = "../finetuning_syrip_full/dataset_audit.md"
        elif domain == "infant_real":
            evidence = "../audit_finetuning_syrip/DATASET_AUDIT.md"
            if sample == 300:
                status, action = "EXCLUE", "cibles_anatomiques_incoherentes"
                reason = "L’épaule et le coude droits sont visiblement désalignés"
            elif sample in REAL_LABEL_REVIEW:
                status, action = "INCERTAINE", "revue_visibilite_necessaire"
                reason = "Emplacements ou visibilité déclarée difficiles à confirmer sur le raster"
            else:
                status = "VALIDÉE"
                reason = "Contrôles COCO et revue existante, sans anomalie bloquante identifiée"
                if sample in {150,18}:
                    group, evidence = "scene_real_150_18", "visual_comparisons/possible_real_scenes_1.jpg"
                if sample == 150:
                    action = "train_retenu_hors_vue_scene_validation_18"
                    reason = "Cibles conservées, image train retirée pour décor commun avec la validation 18"
                else:
                    action = "admis"
                    corrected_role = row["role"]
        else:
            raise ValueError(f"Unknown audited domain {domain}")
        output = {**row, "status": status, "reason": reason, "evidence": evidence,
                  "scene_group": group, "corrected_role": corrected_role,
                  "split_action": action, "eligible_for_training": corrected_role == "train",
                  "eligible_for_validation": corrected_role == "validation",
                  "derived_image": "", "derived_label": "", "derived_label_sha256": ""}
        if corrected_role:
            raw_path = checked_path(SOURCE, row["image"])
            annotation = local_bytes(checked_path(FULL, row["yolo_label"]))
            digest = hashlib.sha256(annotation).hexdigest()
            if digest != row["converted_sha256"]:
                raise ValueError(f"Changed audited label: {key}")
            decode_label(annotation.decode())
            stem = key.replace(":", "__")
            image = view / "images" / corrected_role / f"{stem}.jpg"
            label = view / "labels" / corrected_role / f"{stem}.txt"
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            image.symlink_to(os.path.relpath(raw_path, image.parent))
            label.write_bytes(annotation)
            lists[corrected_role].append("./" + str(image.relative_to(view)))
            output.update(derived_image=str(image.relative_to(DEST)), derived_label=str(label.relative_to(DEST)),
                          derived_label_sha256=digest)
        records.append(output)
    chosen = [r for r in records if r["corrected_role"]]
    for key in ("scene_group", "group_id", "provenance_id", "sha256", "pixel_sha256"):
        a,b = ({r[key] for r in chosen if r["corrected_role"] == role} for role in ("train", "validation"))
        if a & b:
            raise ValueError(f"Cross-role overlap in proposed {key}")
    for role in ("train", "validation"):
        (view / f"{role}.txt").write_text("\n".join(lists[role]) + "\n")
    (view / "dataset.yaml").write_text(
        "# SyRIP réel admis, aucune cible synthétique reprojetée et aucun test.\n"
        f"path: {view}\ntrain: train.txt\nval: validation.txt\n"
        f"names: {{0: person}}\nkpt_shape: [17, 3]\nflip_idx: {FLIP17}\n")
    write_csv(DEST / "dataset_manifest_corrected.csv", records)
    summary = {"scope_previous_train_validation_eligible": len(records),
               "status_counts": dict(Counter(r["status"] for r in records)),
               "by_domain_status": {"|".join(k): v for k,v in Counter(
                   (r["domain"],r["status"]) for r in records).items()},
               "released_roles": dict(Counter(r["corrected_role"] for r in chosen)),
               "synthetic_admitted": 0, "test_opened": 0, "optimizer_updates": 0}
    write_json(DEST / "repair_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("source", "scenes", "real-scenes", "export"), required=True)
    args = parser.parse_args()
    check_disk_space(ROOT, 3 * 2**30 + 64 * 2**20)
    DEST.mkdir(exist_ok=True)
    visual = DEST / "visual_comparisons"
    visual.mkdir(exist_ok=True)
    data = rows_at(FULL / "dataset_manifest.csv")
    if Counter(r["role"] for r in data) != {"train": 2128, "validation": 433}:
        raise ValueError("The audited non-test manifest was changed")
    if any(r["image"].startswith("images/validate_infant/") or r["conversion_status"] != "valid" for r in data):
        raise ValueError("Unexpected source role or bad conversion")
    synthetic = [r for r in data if r["domain"] == "infant_synthetic_mini"]
    real = [r for r in data if r["domain"] == "infant_real"]
    source = local_bytes(SOURCE / COCO)
    if {r["annotation_sha256"] for r in synthetic + real} != {hashlib.sha256(source).hexdigest()}:
        raise ValueError("Original SyRIP COCO source was changed")
    document = json.loads(source)
    image_map = {i["id"]: i for i in document["images"]}
    annotations = {a["image_id"]: a for a in document["annotations"]}
    if args.stage == "export":
        export_audited_view(data, visual)
    elif args.stage == "source":
        manifest, metrics = native_probe(synthetic, image_map, annotations, visual)
        write_csv(DEST / "mini_source_links.csv", manifest)
        write_json(DEST / "geometry_measurements.json", metrics)
        print(json.dumps(metrics, ensure_ascii=False), flush=True)
    elif args.stage == "real-scenes":
        output = real_scene_registration(real, annotations, visual)
        write_json(DEST / "real_scene_registration.json", output)
        print(json.dumps(output["pairs"][:8], ensure_ascii=False), flush=True)
    else:
        lookup = {row["sample_id"]: row for row in synthetic + real}
        results = {}
        for domain, items in (("synthetic", synthetic), ("real", real)):
            pairs, suspects = scene_probe(items)
            cross = [x for x in pairs if x["left_role"] != x["right_role"]]
            ranked = sorted(cross, key=lambda x: (-x["fine_tiles"], x["phash"] + x["dhash"]))
            excluded = sorted({x[k + "_group"] for x in ranked for k in ("left", "right") if x[k + "_role"] == "train"})
            results[domain] = {"images": len(items), "pairs_screened": len(items) * (len(items)-1)//2,
                               "strong_pairs": pairs, "cross_role_strong_pairs": ranked,
                               "cross_role_candidates": sorted(suspects, key=lambda x: -x["fine_tiles"]),
                               "training_groups_linked_to_validation": excluded}
            for i in range(0, min(len(ranked),24), 6):
                write_scene_figure(visual / f"shared_{domain}_{i//6+1}.jpg", ranked[i:i+6], lookup, annotations)
            print(domain, "strong pairs", len(pairs), "cross role", len(cross), "suspect cross role", len(suspects),
                  "train groups", excluded, flush=True)
        pairs = results["synthetic"]["strong_pairs"]
        decor = scene_components(synthetic, pairs)
        group = scene_components(synthetic, pairs, add_source_groups=True)
        write_csv(DEST / "synthetic_scene_groups.csv",
                  [{"sample_id": r["sample_id"], "role": r["role"], "sequence": r["group_id"],
                    "decoration_component": decor[r["sample_id"]],
                    "sequence_and_decoration_component": group[r["sample_id"]]} for r in synthetic])
        exact = {}
        for field in ("sha256","pixel_sha256","group_id","provenance_id"):
            tr, va = ({r[field] for r in data if r["role"] == role} for role in ("train","validation"))
            exact[field] = sorted(tr & va)
        results["exact_train_val_intersections_full"] = exact
        write_json(DEST / "scene_measurements.json", results)


if __name__ == "__main__":
    raise SystemExit("Historical audit retired. See scripts/syrip_security_audit.py for the role-gated audit.")
