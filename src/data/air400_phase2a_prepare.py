"""Audit AIR-400 de phase 2A, sans écrire dans les données ni les rapports de phase 1.

Exécution : python -m src.data.air400_phase2a_prepare [--workers 2]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .air400_loader import label_peak_indices, load_respiration, load_via_csv, load_via_json, subject_provenance
from .common import PROJECT_ROOT, check_disk_space, checked_path, dataset_root, is_local, sha256, write_json

OUT = PROJECT_ROOT / "reports/air400_phase2a"


def decode_video(path):
    """Décode chaque image, une à la fois ; ne conserve aucune vidéo en mémoire."""
    if not is_local(path):
        return {"video_status": "excluded_not_local", "decode_error": "macOS dataless / absent"}
    cap = cv2.VideoCapture(str(path))
    row = {"video_status": "invalid", "fps": float(cap.get(cv2.CAP_PROP_FPS)),
           "declared_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), "decoded_frames": 0,
           "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    timestamps = []
    try:
        if not cap.isOpened() or not np.isfinite(row["fps"]) or row["fps"] <= 0:
            raise ValueError("MP4 non ouvert ou fréquence invalide")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape != (row["height"], row["width"], 3):
                raise ValueError("Dimensions variables ou image invalide")
            timestamps.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000)
            row["decoded_frames"] += 1
        if row["decoded_frames"] != row["declared_frames"] or row["decoded_frames"] < 2:
            raise ValueError("Nombre d'images décodées différent de l'en-tête")
        pts = np.asarray(timestamps)
        delta = np.diff(pts)
        row.update(duration_s=row["decoded_frames"] / row["fps"],
                   pts_monotonic=bool(np.all(delta > 0)), pts_start_s=float(pts[0]),
                   pts_max_deviation_s=float(np.max(np.abs(pts - np.arange(len(pts)) / row["fps"]))),
                   pts_step_min_s=float(delta.min()), pts_step_max_s=float(delta.max()))
        row["nominal_clock_usable"] = bool(row["pts_monotonic"] and row["pts_max_deviation_s"] <= .002)
        row["video_status"] = "ok" if row["nominal_clock_usable"] else "review_video_clock"
        row["decode_error"] = ""
    except Exception as exc:
        row["decode_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        cap.release()
    return row


def annotation_versions(source):
    rows, unavailable = [], []
    for path in sorted(source.glob("S*/*")):
        if path.suffix not in {".csv", ".json"}:
            continue
        if not is_local(path):
            unavailable.append(str(path.relative_to(source)))
            continue
        frame = load_via_csv(path) if path.suffix == ".csv" else load_via_json(path)
        for name, group in frame.groupby("video"):
            video = str(checked_path(path.parent, name).relative_to(source))
            rows.append({"video": video, "annotation_source": str(path.relative_to(source)),
                         "source_sha256": sha256(path), "starts": sorted(group.start_s.tolist()),
                         "ends": sorted(group.end_s.tolist()), "kind": path.suffix})
    return rows, unavailable


def compare_peaks(signal, starts):
    """Diagnostic à 10 Hz uniquement : aucun rééchantillonnage ni correction."""
    peaks = set(label_peak_indices(signal).tolist())
    expected = set(np.floor(np.asarray([v for v in starts if 0 <= v < len(signal)/10])*10 + 1e-8).astype(int).tolist())
    # Appariement 1:1 ordonné ; tolérance ±1 indice, pas une nouvelle annotation.
    left, right, i, j, matches = sorted(peaks), sorted(expected), 0, 0, 0
    while i < len(left) and j < len(right):
        if abs(left[i]-right[j]) <= 1:
            matches += 1; i += 1; j += 1
        elif left[i] < right[j]:
            i += 1
        else:
            j += 1
    return {"hypothesis_hz": 10, "label_peaks": len(peaks), "via_bins": len(expected),
            "exact_match": bool(peaks and peaks == expected), "shared_bins": len(peaks & expected),
            "one_to_one_within_one_bin": matches,
            "all_within_one_bin": bool(peaks and matches == len(peaks) == len(expected)),
            "label_only_bins": json.dumps(sorted(peaks-expected)), "via_only_bins": json.dumps(sorted(expected-peaks)),
            "starts_outside_60s": sum(not 0 <= v < len(signal)/10 for v in starts)}


def temporal_audit(source, pairs):
    versions, unavailable = annotation_versions(source)
    old = json.loads((PROJECT_ROOT / "reports/air400_phase2_readiness.json").read_text())
    unresolved = set(old["clips_without_exact_via_timebase_match"])
    comparisons, selected, investigations = [], {}, []
    for item in pairs:
        video = item["video"]
        candidates = [v for v in versions if v["video"] == video]
        # Politique indépendante des cibles : export CSV local prioritaire, puis chemin lexical.
        # Aucune autorité clinique n'est attribuée à cet export.
        candidates.sort(key=lambda v: (v["kind"] != ".csv", v["annotation_source"]))
        signal = load_respiration(source / item["label"])["signal"]
        for version in candidates:
            comparison = {"video": video, "annotation_source": version["annotation_source"],
                          "source_sha256": version["source_sha256"], **compare_peaks(signal, version["starts"])}
            comparisons.append(comparison)
        chosen = candidates[0] if candidates else None
        diagnostic = compare_peaks(signal, chosen["starts"]) if chosen else {}
        selected[video] = {"via_reference": chosen["annotation_source"] if chosen else "",
                           "via_reference_sha256": chosen["source_sha256"] if chosen else "",
                           "via_reference_policy": "local_csv_then_lexical_not_ground_truth_selection",
                           "via_reference_intervals": len(chosen["starts"]) if chosen else 0,
                           "via_reference_exact_10hz": diagnostic.get("exact_match", False),
                           "via_any_version_exact_10hz": any(compare_peaks(signal, v["starts"])["exact_match"] for v in candidates),
                           "via_reference_outside_video": sum(end > item["duration_s"] for end in chosen["ends"]) if chosen and np.isfinite(item.get("duration_s", float("nan"))) else None,
                           "annotation_version_count": len(candidates),
                           "annotation_versions_conflict": len({tuple(v["starts"]) for v in candidates}) > 1}
        if video in unresolved:
            reviews = [c for c in comparisons if c["video"] == video]
            best = max(reviews, key=lambda r: (r["all_within_one_bin"], r["shared_bins"]), default={})
            category = "within_one_bin_in_a_version" if best.get("all_within_one_bin") else "marker_or_version_disagreement"
            investigations.append({"video": video, "available_video": is_local(source/video),
                                   "diagnostic_category": category, "diagnostic_source_not_selected_by_policy": best.get("annotation_source", ""),
                                   **{key: value for key, value in best.items() if key not in {"video", "annotation_source"}},
                                   "selected_reference": selected[video]["via_reference"], "resolved_clock": False})
    return selected, comparisons, investigations, unavailable


def detail_unresolved(source):
    """Teste une explication numérique des écarts, sans créer de nouvelles cibles."""
    frame = pd.read_csv(OUT/"unresolved_37_review.csv")
    versions, _ = annotation_versions(source)
    lookup = {(v["video"], v["annotation_source"]): v for v in versions}
    kernel = np.exp(-np.arange(-8, 9, dtype=float)**2 / 8)
    kernel /= kernel.sum()
    boundary, residuals, binary_residuals, duplicate_bins = [], [], [], []
    for row in frame.itertuples():
        difference = set(json.loads(row.label_only_bins) + json.loads(row.via_only_bins))
        boundary.append(difference <= {0, 1, 598, 599})
        starts = np.asarray(lookup[(row.video, row.diagnostic_source_not_selected_by_policy)]["starts"])
        impulses = np.zeros(600)
        bins = np.floor(starts[(starts >= 0) & (starts < 60)]*10 + 1e-8).astype(int)
        np.add.at(impulses, bins, 1)
        duplicate_bins.append(json.dumps(np.flatnonzero(impulses > 1).tolist()))
        # Hypothèse diagnostique : impulsions à 10 Hz, gaussienne sigma=2 indices,
        # troncature 4 sigma, bord réfléchi. Ne jamais enregistrer ce signal simulé.
        diagnostic = np.convolve(np.pad(impulses, (8, 8), mode="symmetric"), kernel, mode="valid")
        path = Path(row.video)
        signal = load_respiration(source/path.parent/"out"/(path.stem+".hdf5"))["signal"]
        residuals.append(float(np.max(np.abs(signal-diagnostic))))
        binary = np.convolve(np.pad(np.minimum(impulses, 1), (8, 8), mode="symmetric"), kernel, mode="valid")
        binary_residuals.append(float(np.max(np.abs(signal-binary))))
    frame["peak_difference_boundary_only"] = boundary
    frame["gaussian_diagnostic_max_abs_error"] = residuals
    frame["gaussian_diagnostic_matches_1e_7"] = np.asarray(residuals) <= 1e-7
    frame["duplicate_10hz_marker_bins"] = duplicate_bins
    frame["binary_gaussian_max_abs_error"] = binary_residuals
    frame["binary_gaussian_matches_1e_7"] = np.asarray(binary_residuals) <= 1e-7
    frame.to_csv(OUT/"unresolved_37_review.csv", index=False)
    result = {"boundary_only_clips": int(sum(boundary)), "interior_peak_difference_clips": frame.loc[~frame.peak_difference_boundary_only, "video"].tolist(),
              "gaussian_diagnostic_exact_within_1e_7": int(frame.gaussian_diagnostic_matches_1e_7.sum()),
              "binary_gaussian_exact_within_1e_7": int(frame.binary_gaussian_matches_1e_7.sum()),
              "description": "Comparaison numérique hypothétique uniquement ; aucun signal diagnostique enregistré ni substitué aux HDF5.",
              "acquisition_clock_validated": False}
    write_json(OUT/"unresolved_diagnostics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    source = dataset_root("AIR_400")
    OUT.mkdir(parents=True, exist_ok=True)
    before = check_disk_space(PROJECT_ROOT)
    baseline = json.loads((OUT/"integrity_before.json").read_text())
    hashes = {r["path"]: r["sha256"] for r in baseline["air400_sources"]}
    pairs = []
    for path in sorted(source.glob("S*/out/*.hdf5")):
        video = path.parent.parent / (path.stem + ".mp4")
        pairs.append({"video": str(video.relative_to(source)), "label": str(path.relative_to(source))})
    if len(pairs) != 275:
        raise ValueError(f"Inventaire inattendu : {len(pairs)} paires au lieu de 275")
    cv2.setNumThreads(1)
    disk_log = [before]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = executor.map(lambda item: decode_video(source/item["video"]), pairs)
        for i, (item, result) in enumerate(zip(pairs, results), 1):
            item.update(result)
            label = load_respiration(source/item["label"])
            item.update(signal_samples=len(label["signal"]), signal_min=float(label["signal"].min()),
                        signal_max=float(label["signal"].max()), signal_std=float(label["signal"].std()),
                        signal_fs_hz=label["sampling_rate_hz"], internal_filename=label["filename"],
                        filename_matches=label["filename"] == Path(item["video"]).name,
                        video_sha256=hashes.get(item["video"]), label_sha256=hashes.get(item["label"]))
            if i % 10 == 0 or i == len(pairs):
                disk_log.append(check_disk_space(PROJECT_ROOT))
                print(f"Décodage intégral : {i}/{len(pairs)}", flush=True)
    selected, comparisons, investigations, unavailable = temporal_audit(source, pairs)
    provenance = subject_provenance()
    groups = provenance.set_index("subject_folder")["conservative_group_id"].to_dict()
    for item in pairs:
        item.update(selected[item["video"]])
        item["subject_folder"] = Path(item["video"]).parts[0]
        item["group_id"] = groups[item["subject_folder"]]
        item["subject_identity_verified"] = False
        item["split"] = "unassigned_pending_review"
        item["alignment_required"] = "explicit_official_clip_linear_or_documented_fixed_rate"
        item["physiological_alignment_verified"] = False
        item["eligible_exploration"] = bool(item["video_status"] == "ok" and item["filename_matches"] and item["signal_std"] > 0)
        item["eligible_training"] = False
        item["exclusion_reason"] = ("" if item["eligible_exploration"] else
                                    item["video_status"] if item["video_status"] != "ok" else
                                    "invalid_pair" if not item["filename_matches"] else "constant_label")
    manifest = pd.DataFrame(pairs)
    manifest.to_csv(PROJECT_ROOT/"reports/air400_clean_manifest.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT/"via_version_comparison.csv", index=False)
    pd.DataFrame(investigations).to_csv(OUT/"unresolved_37_review.csv", index=False)
    provenance.to_csv(OUT/"subject_provenance.csv", index=False)
    group_counts = manifest.groupby("group_id").agg(pairs=("video", "size"), local=("eligible_exploration", "sum")).reset_index().to_dict("records")
    group_names = sorted(groups.values())
    group_names = sorted(set(group_names))
    folds = []
    for test in group_names:
        for validation in group_names:
            if test != validation:
                folds.append({"test_groups": [test], "validation_groups": [validation],
                              "train_groups": [g for g in group_names if g not in {test, validation}]})
    write_json(OUT/"proposed_group_folds.json", {"status": "proposal_not_frozen_partitions", "subject_independence_verified": False,
                                               "folds": folds, "group_counts": group_counts})
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(), "pairs": len(pairs),
               "fully_decoded_local_videos": int(manifest.eligible_exploration.sum()),
               "excluded_videos": manifest.loc[~manifest.eligible_exploration, "video"].tolist(),
               "video_statuses": manifest.video_status.value_counts().to_dict(),
               "signal_lengths": manifest.signal_samples.value_counts().to_dict(),
               "explicit_signal_fs": int(manifest.signal_fs_hz.notna().sum()),
               "filename_mismatches": manifest.loc[~manifest.filename_matches, "video"].tolist(),
               "unavailable_annotations": unavailable,
               "previously_unresolved_clips": len(investigations),
               "unresolved_categories": pd.DataFrame(investigations).diagnostic_category.value_counts().to_dict(),
               "any_version_exact_10hz": int(manifest.via_any_version_exact_10hz.sum()),
               "reference_exact_10hz": int(manifest.via_reference_exact_10hz.sum()),
               "conflicting_annotation_versions": int(manifest.annotation_versions_conflict.sum()),
               "groups": group_counts, "fixed_partitions_created": False, "training_started": False,
               "ready_for_training": False, "disk_checks": disk_log,
               "clean_manifest_sha256": sha256(PROJECT_ROOT/"reports/air400_clean_manifest.csv")}
    write_json(OUT/"preparation_summary.json", summary)
    detail_unresolved(source)
    print({k: v for k, v in summary.items() if k != "disk_checks"}, flush=True)


if __name__ == "__main__":
    main()
