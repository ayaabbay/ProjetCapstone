"""EDF et événements externes : métadonnées natives, lecture bornée et audit temporel explicite."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from .common import dataset_root,is_local,require_local

RESPIRATORY_TOKENS = ("nasal", "thorax", "abdomen", "thermistor", "atemfluss", "resp", "flow")


def read_edf_header(path: Path) -> dict:
    """Lit les champs EDF par canal sans le rééchantillonnage commun effectué par MNE.

    Les champs patient/enregistrement ne sont volontairement pas exportés.
    """
    require_local(path)
    with path.open("rb") as stream:
        header = stream.read(256)
        if len(header) != 256 or header[:8].strip() != b"0":
            raise ValueError("En-tête EDF standard invalide/tronqué")
        n_channels = int(header[252:256])
        header_bytes = int(header[184:192])
        n_records = int(header[236:244])
        record_duration = float(header[244:252])
        if n_channels <= 0 or record_duration <= 0 or header_bytes < 256 + 256*n_channels:
            raise ValueError("Dimensions EDF invalides")
        fields = {}
        for key, width in [("label",16), ("transducer",80), ("unit",8), ("physical_min",8), ("physical_max",8),
                           ("digital_min",8), ("digital_max",8), ("prefilter",80), ("samples_per_record",8), ("reserved",32)]:
            block = stream.read(width * n_channels)
            if len(block) != width * n_channels:
                raise ValueError("En-tête de canaux EDF tronqué")
            fields[key] = [block[i*width:(i+1)*width].decode("latin-1").strip() for i in range(n_channels)]
    channels = []
    for index in range(n_channels):
        values = {key: fields[key][index] for key in ("label", "unit", "prefilter")}
        samples = int(fields["samples_per_record"][index])
        if samples <= 0:
            raise ValueError("Nombre d'échantillons EDF invalide")
        values.update(samples_per_record=samples, native_sfreq_hz=samples / record_duration,
                      physical_min=float(fields["physical_min"][index]), physical_max=float(fields["physical_max"][index]))
        values["respiratory_candidate"] = any(token in values["label"].lower() for token in RESPIRATORY_TOKENS)
        channels.append(values)
    date = header[168:176].decode("ascii").strip()
    time = header[176:184].decode("ascii").strip()
    day, month, year = map(int, date.split("."))
    year = 1900 + year if year >= 85 else 2000 + year
    start = datetime(year, month, day, *map(int, time.split(".")))
    bytes_per_record = 2 * sum(c["samples_per_record"] for c in channels)
    if n_records == -1:
        n_records = (path.stat().st_size - header_bytes) // bytes_per_record
    expected = header_bytes + n_records * bytes_per_record
    return {"start": start.isoformat(), "start_time_timezone": "unspecified_in_EDF",
            "n_records": n_records, "record_duration_s": record_duration, "duration_s": n_records * record_duration,
            "expected_bytes": expected, "actual_bytes": path.stat().st_size, "size_matches": expected == path.stat().st_size,
            "channels": channels}


def load_annotations(path: Path, header=None) -> pd.DataFrame:
    require_local(path)
    frame = pd.read_csv(path, sep="\t")
    if set(("timestamp", "type", "duration")) - set(frame):
        raise ValueError("Colonnes timestamp/type/duration absentes")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], format="ISO8601", errors="raise")
    frame["duration"] = pd.to_numeric(frame["duration"], errors="raise")
    if frame["timestamp"].isna().any() or frame["type"].isna().any() or not np.isfinite(frame["duration"]).all() or (frame["duration"] < 0).any():
        raise ValueError("Événements incomplets, non finis ou à durée négative")
    if header:
        # EDF ne donne pas de fuseau : comparer les horloges naïves telles que stockées, sans décalage inventé.
        origin = pd.Timestamp(header["start"])
        frame["onset_s"] = (frame["timestamp"] - origin).dt.total_seconds()
        frame["end_s"] = frame["onset_s"] + frame["duration"]
        frame["within_edf"] = (frame["onset_s"] >= 0) & (frame["end_s"] <= header["duration_s"])
    return frame


def recording_manifest(root=None):
    source = dataset_root("neonatal_robin_polysomnography", root)
    ids = {p.stem.removeprefix("signals") for p in source.glob("signals*.edf")}
    ids.update(p.stem.removeprefix("annotations") for p in source.glob("annotations*.txt"))
    return pd.DataFrame([{"recording": identifier, "edf": f"signals{identifier}.edf",
                          "annotations": f"annotations{identifier}.txt", "edf_exists": (source / f"signals{identifier}.edf").is_file(),
                          "annotations_exist": (source / f"annotations{identifier}.txt").is_file(),
                          "edf_local":is_local(source/f"signals{identifier}.edf"),"annotations_local":is_local(source/f"annotations{identifier}.txt"),
                          "group_id": "ROBIN:" + identifier, "split": "unassigned_patient_group_required"} for identifier in sorted(ids)])


def read_segment(path: Path, channels=None, start_s=0., duration_s=20.):
    require_local(path)
    if not np.isfinite([start_s, duration_s]).all() or start_s < 0 or duration_s <= 0:
        raise ValueError("Début/durée du segment invalides")
    header = read_edf_header(path)
    selected = [channel for channel in header["channels"] if channel["label"] != "EDF Annotations" and (channels is None or channel["label"] in channels)]
    if channels is not None and set(channels) - {channel["label"] for channel in selected}:
        raise ValueError("Canal EDF demandé absent")
    if len({channel["native_sfreq_hz"] for channel in selected}) > 1:
        raise ValueError("Fréquences natives différentes : lire chaque canal séparément pour éviter le rééchantillonnage implicite et les artefacts de bord")
    kwargs = {"include": list(channels)} if channels is not None else {}
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR", **kwargs)
    try:
        fs = raw.info["sfreq"]
        start, stop = int(start_s * fs), min(raw.n_times, int((start_s + duration_s) * fs))
        if start >= stop:
            raise ValueError("Segment hors de l'enregistrement EDF")
        signal = raw.get_data(start=start, stop=stop)
        return {"data": signal, "times_s": np.arange(start, stop) / fs,
                "channels": list(raw.ch_names), "mne_sfreq_hz": fs,
                "native_metadata": header["channels"]}
    finally:
        raw.close()


def analyze(root, out, inventory):
    source = dataset_root("neonatal_robin_polysomnography", root)
    records = recording_manifest(root)
    channels, events, checks = [], [], []
    for row in records.to_dict("records"):
        identifier = row["recording"]
        if not row["edf_exists"]:
            checks.append({"recording": identifier, "error": "missing_edf"})
            continue
        try:
            header = read_edf_header(source / row["edf"])
            entry = {"recording": identifier, "duration_s": header["duration_s"], "edf_start": header["start"],
                     "size_matches": header["size_matches"], "channel_count": len(header["channels"])}
            channels.extend({"recording": identifier, **channel} for channel in header["channels"])
            # Parcourir tous les échantillons via MNE, un canal à sa fréquence native, blocs bornés.
            total, nonfinite, constant = 0, 0, []
            for channel in header["channels"]:
                if channel["label"] == "EDF Annotations":
                    continue
                raw = mne.io.read_raw_edf(source / row["edf"], include=[channel["label"]], preload=False, verbose="ERROR")
                try:
                    minimum, maximum = np.inf, -np.inf
                    step = max(1, min(1_200_000, int(raw.info["sfreq"] * 600)))
                    for start in range(0, raw.n_times, step):
                        values = raw.get_data(start=start, stop=min(start+step, raw.n_times))
                        total += values.size
                        nonfinite += int((~np.isfinite(values)).sum())
                        minimum = min(minimum, float(np.nanmin(values)))
                        maximum = max(maximum, float(np.nanmax(values)))
                    if minimum == maximum:
                        constant.append(channel["label"])
                finally:
                    raw.close()
            entry.update(mne_values_read=total, mne_nonfinite_values=nonfinite, constant_channels=";".join(constant))
            if row["annotations_local"]:
                annotations = load_annotations(source / row["annotations"], header)
                entry.update(events=len(annotations), events_outside_edf=int((~annotations["within_edf"]).sum()),
                             timestamps_sorted=bool(annotations["timestamp"].is_monotonic_increasing),
                             duplicate_event_rows=int(annotations.duplicated(["timestamp", "type", "duration"]).sum()),
                             max_annotation_end_s=float(annotations["end_s"].max()),
                             max_end_to_edf_duration_ratio=float(annotations["end_s"].max() / header["duration_s"]))
                events.extend({"recording": identifier, **event} for event in annotations.to_dict("records"))
            else:
                entry["annotation_status"] = "not_local_dataless" if row["annotations_exist"] else "missing_annotations"
            checks.append(entry)
            print(f"  EDF {identifier} : {total} valeurs lues", flush=True)
        except Exception as exc:
            checks.append({"recording": identifier, "error": f"{type(exc).__name__}: {exc}"})
    channel_frame, event_frame, check_frame = pd.DataFrame(channels), pd.DataFrame(events), pd.DataFrame(checks)
    status_by_recording = {row["recording"]: "exclude_read_error" if row.get("error") else "exclude_not_local_annotations" if row.get("annotation_status")=="not_local_dataless" else "blocked_temporal_alignment" if row.get("events_outside_edf",0)>0 else "review_timebase_and_native_frequencies" for row in checks}
    records["preparation_status"] = records["recording"].map(status_by_recording).fillna("review_required")
    records.to_csv(out / "neonatal_psg_manifest.csv", index=False)
    channel_frame.to_csv(out / "neonatal_psg_channels.csv", index=False)
    event_frame.to_csv(out / "neonatal_psg_events.csv", index=False)
    check_frame.to_csv(out / "neonatal_psg_checks.csv", index=False)
    distribution = event_frame.groupby("type")["duration"].agg(["count", "sum", "min", "median", "max"]).reset_index() if len(event_frame) else pd.DataFrame(columns=["type","count","sum","min","median","max"])
    distribution.to_csv(out / "neonatal_psg_event_distribution.csv", index=False)
    return {"recordings": len(records), "missing_edf": int((~records["edf_exists"]).sum()),
            "local_annotation_files":int(records["annotations_local"].sum()),"not_local_annotation_files":int((records["annotations_exist"] & ~records["annotations_local"]).sum()),
            "missing_annotations": int((~records["annotations_exist"]).sum()), "checks": checks,
            "native_sample_rates_by_channel": {name: sorted(group["native_sfreq_hz"].unique().tolist()) for name, group in channel_frame.groupby("label")},
            "respiratory_channels": sorted(channel_frame[channel_frame["respiratory_candidate"]]["label"].unique()),
            "events": distribution.to_dict("records"),
            "timing": "horloge naïve EDF comparée aux timestamps TXT, sans correction ; tout événement hors plage est bloquant. Les fréquences stockées priment dans l'audit, même si différentes de la publication.",
            "scope": "cohorte Robin de 19 nouveau-nés (Zenodo) ; signaux physiologiques distincts des vidéos, aucun appariement webcam",
            "split": "grouper par patient/enregistrement avant fenêtrage ; aucun split officiel local ni identifiant de patient répété vérifiable"}
