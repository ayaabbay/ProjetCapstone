"""AIR_400 : vidéos, HDF5 et versions d'annotations VGG VIA, sans resynchronisation implicite."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .common import checked_path, dataset_root,require_local,is_local,DataNotLocalError

VIA_COLUMNS = ["metadata_id", "file_list", "start_s", "end_s", "metadata"]


def subject_provenance(root=None) -> pd.DataFrame:
    """Repère des sessions potentiellement liées, sans affirmer une identité clinique."""
    source=dataset_root("AIR_400",root)
    rows=[]
    for folder in sorted(p for p in source.glob("S*") if p.is_dir()):
        projects=set()
        for path in folder.glob("*.json"):
            if is_local(path):
                projects.add(str(json.loads(path.read_text(encoding="utf-8")).get("project",{}).get("pname","")))
        csv_names=sorted(p.name for p in folder.glob("*.csv"))
        project_hints={match.group(1) for name in projects if (match:=re.match(r"^(S\d+)_\d+",name))}
        csv_hints={match.group(1) for name in csv_names if (match:=re.match(r"^(S\d+)_\d+",name))}
        rows.append({"subject_folder":folder.name,"via_project_names":";".join(sorted(projects)),
                     "csv_files":";".join(csv_names),"annotation_subject_hints":";".join(sorted(project_hints|csv_hints)),
                     "hints_conflict_within_folder":bool(project_hints and csv_hints and project_hints!=csv_hints),
                     "subject_identity_verified":False})
    parents={row["subject_folder"]:row["subject_folder"] for row in rows}
    def find(name):
        while parents[name]!=name:
            name=parents[name]
        return name
    owners={}
    for row in rows:
        for hint in filter(None,row["annotation_subject_hints"].split(";")):
            if hint in owners:
                parents[find(row["subject_folder"])]=find(owners[hint])
            else:
                owners[hint]=row["subject_folder"]
    for row in rows:
        members=sorted(name for name in parents if find(name)==find(row["subject_folder"]))
        row["conservative_group_id"]="AIR400:provenance:"+"+".join(members)
        row["group_basis"]="shared_annotation_name_hint_review_required" if len(members)>1 else "folder_identity_review_required"
    return pd.DataFrame(rows)


def label_peak_indices(signal):
    """Pics de la cible stockée, uniquement pour l'audit de ses horodatages."""
    signal=np.asarray(signal,dtype=float)
    if not signal.size or np.ptp(signal)==0 or signal.max()<=0:
        return np.array([],dtype=int)
    return np.flatnonzero((signal>np.r_[-np.inf,signal[:-1]]) & (signal>=np.r_[signal[1:],-np.inf]) & (signal>=.2*signal.max()))


def timebase_review(root,videos,intervals):
    """Teste l'hypothèse de cibles à 10 Hz contre les débuts VIA, sans rééchantillonner."""
    source=dataset_root("AIR_400",root)
    signals={row.video:load_respiration(source/row.label)["signal"] for row in videos[videos["paired"]].itertuples() if is_local(source/row.label)}
    reviews=[]
    for (video,annotation_file),group in intervals.groupby(["video","source"]):
        if video not in signals:
            continue
        signal=signals[video]
        peaks=set(label_peak_indices(signal).tolist())
        starts=np.asarray(group["start_s"],dtype=float)
        within=(starts>=0)&(starts<len(signal)/10)
        expected=set(np.floor(starts[within]*10+1e-8).astype(int).tolist())
        shared=peaks&expected
        reviews.append({"video":video,"annotation_source":annotation_file,"hypothesis_fs_hz":10.0,
                        "hypothesis_signal_duration_s":len(signal)/10,"label_peaks":len(peaks),
                        "via_start_bins":len(expected),"shared_bins":len(shared),
                        "markers_outside_hypothesis_window":int((~within).sum()),
                        "exact_peak_set_match":bool(peaks and peaks==expected),
                        "precision":len(shared)/len(peaks) if peaks else None,
                        "recall":len(shared)/len(expected) if expected else None,
                        "timebase_status":"numerical_hypothesis_only_not_an_acquisition_metadata",
                        "automatic_resampling_performed":False})
    return pd.DataFrame(reviews)


def load_respiration(path: Path) -> dict:
    require_local(path)
    with h5py.File(path, "r") as handle:
        if "respiration" not in handle:
            raise ValueError(f"Clé respiration absente : {path}")
        signal = np.asarray(handle["respiration"][()], dtype=float)
        if signal.ndim != 1 or not signal.size or not np.isfinite(signal).all():
            raise ValueError(f"Signal respiratoire invalide : {path}")
        filename = handle["filename"][()] if "filename" in handle else None
        if isinstance(filename, bytes):
            filename = filename.decode("utf-8")
        attrs = dict(handle.attrs) | dict(handle["respiration"].attrs)
        explicit_fs = next((float(attrs[key]) for key in ("fs", "sfreq", "sampling_rate", "sample_rate") if key in attrs), None)
        return {"signal": signal, "filename": str(filename) if filename is not None else None,
                "sampling_rate_hz": explicit_fs, "sampling_rate_source": "HDF5 attribute" if explicit_fs else "absent",
                "attrs": attrs}


def load_via_csv(path: Path) -> pd.DataFrame:
    require_local(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(line for line in stream if not line.startswith("#")))
    frame = pd.DataFrame(rows, columns=VIA_COLUMNS)
    frame["start_s"] = pd.to_numeric(frame["start_s"], errors="raise")
    frame["end_s"] = pd.to_numeric(frame["end_s"], errors="raise")
    frame["video"] = frame["file_list"].map(lambda value: json.loads(value)[0])
    frame["metadata"].map(json.loads)  # contrôler le JSON des attributs
    return frame


def load_via_json(path: Path) -> pd.DataFrame:
    require_local(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for key, annotation in data.get("metadata", {}).items():
        interval = annotation.get("z", [])
        if len(interval) != 2:
            continue
        ids = data.get("view", {}).get(annotation["vid"], {}).get("fid_list", [annotation["vid"]])
        for file_id in ids:
            rows.append({"metadata_id": key, "video": data["file"][file_id]["fname"],
                         "start_s": float(interval[0]), "end_s": float(interval[1]),
                         "metadata": json.dumps(annotation.get("av", {}))})
    return pd.DataFrame(rows, columns=["metadata_id", "video", "start_s", "end_s", "metadata"])


def video_manifest(root=None, inventory=None) -> pd.DataFrame:
    source = dataset_root("AIR_400", root)
    provenance=subject_provenance(root).set_index("subject_folder").to_dict("index")
    if inventory is not None:
        probes = inventory.set_index("path").to_dict("index")
    else:
        probes = {}
    from .audit import inspect_video
    rows = []
    for subject in sorted(source.glob("S*")):
        for path in sorted(subject.rglob("*.mp4")):
            rel = str(path.relative_to(source))
            role = "clip" if path.parent == subject else path.parent.name
            label = subject / "out" / (path.stem + ".hdf5") if role == "clip" else None
            probe = probes.get("AIR_400/" + rel)
            if probe is None:
                try:
                    probe = inspect_video(path)
                except Exception as exc:
                    probe = {"error": str(exc)}
            row = {"subject": subject.name, "video": rel, "role": role,
                   "group_id": provenance[subject.name]["conservative_group_id"],
                   "subject_identity_verified":False,
                   "label": str(label.relative_to(source)) if label and label.exists() else "",
                   "split": "unassigned_subject_group_required",
                   **{k: probe.get(k) for k in ("fps", "frames", "width", "height", "duration_s", "error")}}
            row["paired"] = bool(row["label"])
            if row["paired"]:
                try:
                    annotation = load_respiration(label)
                    row.update(signal_samples=annotation["signal"].size, internal_filename=annotation["filename"],
                               filename_matches=annotation["filename"] == path.name,
                               signal_fs_hz=annotation["sampling_rate_hz"],
                               signal_fs_source=annotation["sampling_rate_source"],
                               nonzero_samples=int(np.count_nonzero(annotation["signal"])),
                               signal_std=float(annotation["signal"].std()))
                    row["frame_sample_difference"] = row["frames"] - row["signal_samples"] if row["frames"] is not None else None
                    row["one_sample_per_frame_confirmed"] = bool(row["filename_matches"] and row["frame_sample_difference"] == 0)
                    # Le ratio ne démontre pas la synchronisation ; conserver uniquement comme diagnostic.
                    row["duration_based_fs_hypothesis_hz"] = row["signal_samples"] / row["duration_s"] if row["duration_s"] else None
                    row["preparation_status"] = "needs_timebase_review" if not row["one_sample_per_frame_confirmed"] or not annotation["sampling_rate_hz"] else "candidate_after_manual_review"
                except Exception as exc:
                    row.update(error=str(exc), preparation_status="exclude_invalid_label")
            else:
                row["preparation_status"] = "exclude_unpaired_or_auxiliary"
            if not is_local(path):
                row["preparation_status"]="exclude_not_local_video"
            rows.append(row)
    return pd.DataFrame(rows)


def annotation_manifest(root=None, videos=None) -> pd.DataFrame:
    source = dataset_root("AIR_400", root)
    durations = {} if videos is None else {row.video: row.duration_s for row in videos.itertuples()}
    rows = []
    for path in sorted(source.rglob("*")):
        if path.suffix not in {".csv", ".json"} or not is_local(path):
            continue
        frame = load_via_csv(path) if path.suffix == ".csv" else load_via_json(path)
        for item in frame.to_dict("records"):
            target = checked_path(path.parent, item["video"])
            video = str(target.relative_to(source))
            duration = durations.get(video)
            valid = 0 <= item["start_s"] <= item["end_s"]
            within = bool(valid and item["end_s"] <= duration + 1e-3) if duration is not None and pd.notna(duration) else None
            rows.append({"source": str(path.relative_to(source)), "subject": path.parent.name,
                         "video": video, "start_s": item["start_s"], "end_s": item["end_s"],
                         "target_exists": target.is_file(), "valid_interval": valid, "within_video": within})
    return pd.DataFrame(rows)


def analyze(root, out, inventory):
    source = dataset_root("AIR_400", root)
    videos = video_manifest(root, inventory)
    intervals = annotation_manifest(root, videos)
    provenance=subject_provenance(root)
    provenance.to_csv(out/"air400_subject_provenance.csv",index=False)
    timebases=timebase_review(root,videos,intervals)
    timebases.to_csv(out/"air400_timebase_review.csv",index=False)
    videos.to_csv(out / "air400_manifest.csv", index=False)
    intervals.to_csv(out / "air400_via_intervals.csv", index=False)
    labels = {str(p.relative_to(source)) for p in source.rglob("*.hdf5")}
    paired = videos[videos["paired"]]
    versions = intervals.groupby(["subject", "source"]).size().to_dict()
    return {"video_files": len(videos), "root_clips": int((videos["role"] == "clip").sum()),
            "subject_provenance":provenance.to_dict("records"),
            "conservative_provenance_groups":int(provenance["conservative_group_id"].nunique()),
            "timebase_review":{"hypothesis_hz":10,"versions_reviewed":len(timebases),"exact_matching_versions":int(timebases["exact_peak_set_match"].sum()),"videos_with_any_exact_match":int(timebases[timebases["exact_peak_set_match"]]["video"].nunique()),"clock_validated":False,"interpolation_performed":False},
            "paired_clips": len(paired), "unpaired_root_clips": videos[(videos["role"] == "clip") & ~videos["paired"]]["video"].tolist(),
            "orphan_hdf5": sorted(labels - set(paired["label"])), "subjects": sorted(videos["subject"].unique()),
            "fps_counts": {str(k): int(v) for k, v in videos["fps"].value_counts().items()},
            "signal_lengths": {str(k): int(v) for k, v in paired["signal_samples"].value_counts().items()},
            "labels_with_explicit_fs": int(paired["signal_fs_hz"].notna().sum()),
            "internal_filename_mismatches": paired[paired["filename_matches"] == False][["video", "label", "internal_filename"]].to_dict("records"),
            "frame_sample_mismatches": int((paired["frame_sample_difference"].notna() & paired["frame_sample_difference"].ne(0)).sum()),
            "frame_sample_comparisons_unavailable": int(paired["frame_sample_difference"].isna().sum()),
            "deferred_via_files": [str(p.relative_to(source)) for p in source.rglob("*") if p.suffix in {".csv",".json"} and not is_local(p)],
            "constant_signals": int((paired["signal_std"] == 0).sum()),
            "annotation_versions": {"/".join(k): int(v) for k, v in versions.items()},
            "via_intervals": len(intervals), "via_missing_videos": int((~intervals["target_exists"]).sum()),
            "via_outside_video": int((intervals["within_video"] == False).sum()),
            "split": "aucun manifeste officiel local ; regrouper par sujet, puis vidéo source et duplicats",
            "population": "documentation officielle AIR-400 : nourrissons ; aucun âge individuel vérifiable dans les HDF5 locaux",
            "annotation_nature": "VIA : segments temporels manuels ; HDF5 : cibles respiration, unités et fs absentes si non documentées. Ne pas assimiler à un capteur physiologique."}
