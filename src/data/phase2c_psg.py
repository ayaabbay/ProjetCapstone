"""Bounded native EDF reads in declared physical units; external event labels blocked."""
from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import torch

from .common import dataset_root, require_local
from .neonatal_psg_loader import read_edf_header, load_annotations
from .phase2c_common import CheckedDataset, manifest


def native_header(path):
    path = Path(path)
    h = read_edf_header(path)
    with path.open("rb") as stream:
        base = stream.read(256)
        n = int(base[252:256])
        stream.seek(256 + n * (16 + 80 + 8 + 8 + 8))
        blocks = [stream.read(8 * n), stream.read(8 * n)]
        for i, c in enumerate(h["channels"]):
            c["digital_min"] = int(blocks[0][i*8:(i+1)*8])
            c["digital_max"] = int(blocks[1][i*8:(i+1)*8])
            if c["digital_max"] <= c["digital_min"]:
                raise ValueError("Invalid EDF calibration")
        h["header_bytes"] = int(base[184:192])
        h["edf_mode"] = base[192:236].decode("ascii").strip()
    if not h["size_matches"]:
        raise ValueError("EDF size mismatch")
    h["record_bytes"] = sum(c["samples_per_record"] for c in h["channels"]) * 2
    return h


def tal_clock_probe(path, header=None):
    """Sparse check of EDF+ timekeeping records; never changes the timebase."""
    path = Path(path)
    require_local(path)
    h = native_header(path) if header is None else header
    matches = [i for i,c in enumerate(h["channels"]) if c["label"] == "EDF Annotations"]
    if not matches:
        return {"status": "absent", "records_checked": 0}
    i = matches[0]
    offset = 2 * sum(c["samples_per_record"] for c in h["channels"][:i])
    count = 2 * h["channels"][i]["samples_per_record"]
    indices = sorted(set([0, min(1, h["n_records"]-1), h["n_records"]//2, h["n_records"]-1]))
    onsets = []
    with path.open("rb") as stream:
        for k in indices:
            stream.seek(h["header_bytes"] + k * h["record_bytes"] + offset)
            raw = stream.read(count).split(b"\x14", 1)[0].split(b"\x15", 1)[0]
            onsets.append(float(raw))
    error = np.asarray(onsets) - np.asarray(indices) * h["record_duration_s"]
    return {"status": "matches_header_sparse" if np.allclose(error, 0, atol=1e-6) else "contradicts_header",
            "records_checked": len(indices), "record_indices": indices, "onsets_s": onsets,
            "max_abs_error_s": float(np.abs(error).max())}


def read_native_segment(path, channels=("Thorax", "Abdomen"), start_s=0., duration_s=10.):
    """Read only requested native channels, no MNE upsampling/SI conversion.

    Missing channels have NaNs and false masks. At least one selected channel must
    exist; differing native rates are rejected rather than implicitly resampled.
    EDF+D is rejected because record gaps require a separate clock mapping.
    """
    path = Path(path)
    h = native_header(path)
    if "EDF+D" in h["edf_mode"]:
        raise ValueError("Discontinuous EDF requires explicit gap alignment")
    if not channels or len(set(channels)) != len(channels) or "EDF Annotations" in channels:
        raise ValueError("Unique physiological channel names required")
    lookup = {c["label"]: (i,c) for i,c in enumerate(h["channels"])}
    selected = [lookup[c][1] for c in channels if c in lookup]
    rates = {c["native_sfreq_hz"] for c in selected}
    if len(rates) != 1:
        raise ValueError("Select present channels at one native sampling rate")
    fs = rates.pop()
    if not np.isfinite([start_s, duration_s]).all() or start_s < 0 or duration_s <= 0 or start_s + duration_s > h["duration_s"] + 1e-9:
        raise ValueError("Invalid or out-of-range EDF segment")
    a, b = round(start_s * fs), round((start_s + duration_s) * fs)
    if not np.allclose([a/fs,b/fs], [start_s,start_s+duration_s], atol=1e-9, rtol=0) or b <= a:
        raise ValueError("Segment endpoints must fall on the native sample grid")
    values = np.full((len(channels), b-a), np.nan, dtype=np.float32)
    offsets = np.cumsum([0]+[c["samples_per_record"]*2 for c in h["channels"]])
    units = []
    with path.open("rb") as stream:
        for out_idx, label in enumerate(channels):
            if label not in lookup:
                units.append(None)
                continue
            i, c = lookup[label]
            units.append(c["unit"])
            spr = c["samples_per_record"]
            for rec in range(a//spr, (b-1)//spr+1):
                lo, hi = max(a,rec*spr), min(b,(rec+1)*spr)
                stream.seek(h["header_bytes"] + rec*h["record_bytes"] + int(offsets[i]) + (lo-rec*spr)*2)
                raw = stream.read((hi-lo)*2)
                if len(raw) != (hi-lo)*2:
                    raise ValueError("Truncated EDF segment")
                digital = np.frombuffer(raw, dtype="<i2").astype(np.float64)
                physical = (digital-c["digital_min"])*(c["physical_max"]-c["physical_min"])/(c["digital_max"]-c["digital_min"])+c["physical_min"]
                values[out_idx,lo-a:hi-a] = physical
    return {"signal": torch.from_numpy(values), "signal_mask": torch.from_numpy(np.isfinite(values)),
            "times_s": torch.from_numpy(np.arange(a,b,dtype=float)/fs), "sfreq_hz": fs,
            "channels": list(channels), "units": units}


class RobinPSGDataset(CheckedDataset):
    def __init__(self, frame=None, root=None, role=None, channels=("Thorax","Abdomen"),
                 duration_s=10., stride_s=10., supervised_events=False, verify_hashes=False):
        if supervised_events:
            raise ValueError("External TXT/EDF alignment unverified: event supervision BLOCKED")
        if duration_s <= 0 or stride_s <= 0 or not np.isfinite([duration_s,stride_s]).all():
            raise ValueError("Positive finite window duration/stride required")
        super().__init__(manifest("robin_psg") if frame is None else frame,
                         dataset_root("neonatal_robin_polysomnography") if root is None else root, role, verify_hashes)
        self.channels, self.duration_s = tuple(channels), duration_s
        self.windows = []
        self.events = {}
        rates = set()
        for i,row in enumerate(self.rows):
            h = native_header(self.path(row,"edf"))
            selected = [c for c in h["channels"] if c["label"] in self.channels]
            if not selected or len({c["native_sfreq_hz"] for c in selected}) != 1:
                raise ValueError("Selected EDF channels need one native rate")
            rates.add(selected[0]["native_sfreq_hz"])
            if str(row["annotations_local"]).lower() == "true":
                events = load_annotations(self.path(row,"annotations","annotations_sha256"), h)
                events["timestamp"] = events.timestamp.astype(str)
                self.events[i] = events.to_dict("records")
            else:
                self.events[i] = None
            n = max(0,math.floor((h["duration_s"]-duration_s)/stride_s+1e-9)+1)
            self.windows.extend((i,k*stride_s) for k in range(n))
        if len(rates)>1:
            raise ValueError("Cross-recording native rates differ; make separate loaders")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self,index):
        i,start = self.windows[index]
        row = self.rows[i]
        result = read_native_segment(self.path(row,"edf"),self.channels,start,self.duration_s)
        # No absent annotation or unsynchronised event is a negative label.
        result["event_target"] = torch.full((result["signal"].shape[1],),float("nan"))
        result["event_mask"] = torch.zeros(result["signal"].shape[1],dtype=torch.bool)
        result["metadata"] = {**row,"channels":result.pop("channels"),"units":result.pop("units"),
                              "sfreq_hz":result.pop("sfreq_hz"),"start_s":start,
                              "external_events_available":self.events[i] is not None,
                              "alignment_verified":False,"clock":"native_EDF_header"}
        return result
