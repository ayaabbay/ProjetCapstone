"""Separate, opt-in reproduction of the authors' Robin PSG indexing convention.

The native EDF reader is unchanged. This clock is experimental, not a claim
about physiological synchronization. Original TXT timestamps are never scaled.
No fetched program is executed; only its already pinned contract is used.
"""
from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import checked_path, require_local, sha256, dataset_root
from .phase2c_psg import native_header
from .phase2d_blockers import ROOT, read_json, read_csv, txt_events
from .phase2d_pilot_validation import official_contract, official_indices

CLOCK="official_author_200hz_v1"
OUT=ROOT/"reports/phase2d/v3"
PINNED_PUBLIC_CONTRACT_SHA256='d1ee4f951de3fefbc4e3d0f5a4b2c6d2f02250cfaf6657570dcc81f071d78c1b'


def load_pinned_author_contract(path=None):
    """Public literal contract, so a clone need not ship private report archives.

    The source SHA/commit are inherited from the verified 2D contract. This
    loads data only and never executes the external program.
    """
    p=ROOT/'configs/robin_author_clock.json' if path is None else Path(path)
    require_local(p)
    blob=p.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=PINNED_PUBLIC_CONTRACT_SHA256:
        raise ValueError('Pinned public author contract hash changed')
    result=json.loads(blob)
    result['external_code_executed']=False
    return result


def check_clock(clock):
    if clock!=CLOCK:
        raise ValueError(f"Explicit experimental clock={CLOCK!r} required; native and physiological clocks are distinct")


def author_layout(header,contract):
    if "EDF+D" in header["edf_mode"]:
        raise ValueError("Discontinuous EDF requires a separately documented gap mapping")
    channels={c["label"]:c for c in header["channels"]}
    supported={}
    lengths=[]
    for label,(key,freq) in contract["signal_type"].items():
        if label not in channels:continue
        c=channels[label]
        if not isinstance(freq,int) or freq<=0 or contract["grid_hz"]%freq:
            raise ValueError("Unsupported official repetition factor")
        count=header["n_records"]*c["samples_per_record"]
        repeat=contract["grid_hz"]//freq
        supported[label]={"code_key":key,"official_hz":freq,"repeat":repeat,"samples":count,"channel":c}
        lengths.append(count*repeat)
    if not lengths or len(set(lengths))!=1:
        raise ValueError("Official supported channels do not share one sample grid")
    # The official program allocates event arrays with zeros_like(signals[0]).
    # Refuse layouts for which that first raw array has another length.
    first_count=header["n_records"]*header["channels"][0]["samples_per_record"]
    if first_count!=lengths[0]:
        raise ValueError("Official first-channel event array length differs from the common grid")
    return {"channels":supported,"common_samples":lengths[0],"grid_hz":contract["grid_hz"],
            "duration_official_s":lengths[0]/contract["grid_hz"]}


def _read_channel_samples(path,header,channel,start,stop):
    """Bounded native sample-index read and calibration in the declared units."""
    if start<0 or stop<=start or stop>header["n_records"]*channel["samples_per_record"]:
        raise ValueError("Native sample range outside EDF")
    i=next(i for i,c in enumerate(header["channels"]) if c["label"]==channel["label"])
    offset=sum(c["samples_per_record"]*2 for c in header["channels"][:i])
    spr=channel["samples_per_record"]
    out=np.empty(stop-start,dtype=np.float32)
    require_local(Path(path))
    with Path(path).open("rb") as stream:
        for rec in range(start//spr,(stop-1)//spr+1):
            lo,hi=max(start,rec*spr),min(stop,(rec+1)*spr)
            stream.seek(header["header_bytes"]+rec*header["record_bytes"]+offset+(lo-rec*spr)*2)
            raw=stream.read((hi-lo)*2)
            if len(raw)!=(hi-lo)*2:raise ValueError("Truncated physiological channel segment")
            d=np.frombuffer(raw,dtype="<i2").astype(np.float64)
            out[lo-start:hi-start]=(d-channel["digital_min"])*(channel["physical_max"]-channel["physical_min"])/(channel["digital_max"]-channel["digital_min"])+channel["physical_min"]
    return out


def read_author_segment(path,channels=("Thorax","Abdomen"),start_s=0.,duration_s=30.,*,clock=None,header=None,contract=None):
    check_clock(clock)
    if not channels or len(set(channels))!=len(channels):raise ValueError("Unique channels required")
    if not np.isfinite([start_s,duration_s]).all() or start_s<0 or duration_s<=0:
        raise ValueError("Invalid experimental window bounds")
    path=Path(path);require_local(path)
    h=native_header(path) if header is None else header
    c=official_contract() if contract is None else contract
    layout=author_layout(h,c)
    a,b=round(start_s*layout["grid_hz"]),round((start_s+duration_s)*layout["grid_hz"])
    if not math.isclose(a/layout["grid_hz"],start_s,abs_tol=1e-9,rel_tol=0) or not math.isclose(b/layout["grid_hz"],start_s+duration_s,abs_tol=1e-9,rel_tol=0):
        raise ValueError("Window endpoints must lie on the documented 200 Hz grid")
    if b<=a or b>layout["common_samples"]:
        raise ValueError("Experimental window outside EDF sample arrays")
    values=np.full((len(channels),b-a),np.nan,dtype=np.float32)
    raw_indices=np.full((len(channels),b-a),-1,dtype=np.int64)
    units=[];rates=[];native_rates=[]
    for i,label in enumerate(channels):
        if label not in c["signal_type"]:
            raise ValueError("Requested channel has no official clock convention")
        if label not in layout["channels"]:
            units.append(None);rates.append(None);native_rates.append(None);continue
        info=layout["channels"][label]
        r=info["repeat"]
        first,last=a//r,(b-1)//r+1
        samples=_read_channel_samples(path,h,info["channel"],first,last)
        index=np.arange(a,b,dtype=np.int64)//r
        values[i]=samples[index-first]
        raw_indices[i]=index
        units.append(info["channel"]["unit"]);rates.append(info["official_hz"])
        native_rates.append(info["channel"]["native_sfreq_hz"])
    return {"signal":torch.from_numpy(values),"signal_mask":torch.from_numpy(np.isfinite(values)),
            "native_sample_indices":torch.from_numpy(raw_indices),
            "times_official_s":torch.from_numpy(np.arange(a,b,dtype=np.float64)/layout["grid_hz"]),
            "metadata":{"clock":CLOCK,"grid_hz":layout["grid_hz"],"channels":list(channels),"units":units,
                "official_channel_hz":rates,"native_header_channel_hz":native_rates,"start_grid_index":a,
                "stop_grid_index_exclusive":b,"physical_units_source":"unaltered_EDF_header_calibration",
                "physiological_alignment_verified":False,"official_code_commit":c["commit"],
                "signal_processing":"integer repetition exactly as the official input reader; no feature extraction or filtering"}}


def index_annotations(path,header,contract,layout):
    """Preserve every row and reproduce official float/rint and inclusive endings."""
    events=txt_events(path)
    origin=datetime.fromisoformat(header["start"])
    rows=[];starts=[];stops=[]
    for number,e in enumerate(events,1):
        a,b=official_indices(e,origin)
        marker=e["type"] in {"ANALYSIS-START","ANALYSIS-STOP"}
        valid=0<=a<=b<=layout["common_samples"] if marker else 0<=a<=b<layout["common_samples"]
        if not valid:raise ValueError("Annotation outside the documented official sample grid")
        if e["type"]=="ANALYSIS-START":starts.append(a)
        elif e["type"]=="ANALYSIS-STOP":stops.append(b)
        elif e["type"] not in contract["event_types"]:raise ValueError("Unrecognized official event type")
        if marker and a!=b:raise ValueError("Nonzero analysis marker duration")
        rows.append({"row_number":number,"timestamp_raw":e["timestamp"],"type_raw":e["type"],
                     "duration_raw":e["duration"],"official_start_index":a,"official_end_index_inclusive":b,
                     "within_official_grid":True,"timestamp_divisor":1,"arbitrary_offset_s":0,
                     "physiological_alignment_verified":False})
    if len(starts)!=1 or len(stops)!=1 or not 0<=starts[0]<stops[0]<=layout["common_samples"]:
        raise ValueError("Unique, valid ANALYSIS START/STOP markers required")
    return rows,starts[0],stops[0]


class RobinAuthorWindowDataset(Dataset):
    """Fixed windows on the explicitly selected authors' grid.

    Event indicators are the ten source types, not a new clinical target.
    A zero inside the annotation mask is the official absent-event convention.
    Outside that mask, especially for missing TXT, indicators are NaN.
    """
    def __init__(self,manifest=None,root=None,role=None,*,clock=None,channels=("Thorax","Abdomen"),
                 window_s=30.,stride_s=30.,include_unannotated=False,verify_hashes=False,contract=None):
        check_clock(clock)
        self.root=dataset_root("neonatal_robin_polysomnography") if root is None else Path(root)
        self.contract=official_contract() if contract is None else contract
        self.channels=tuple(channels)
        if not self.channels or len(set(self.channels))!=len(self.channels) or any(k not in self.contract["signal_type"] for k in self.channels):
            raise ValueError("Unique channels with a documented official convention required")
        self.clock=clock
        if not np.isfinite([window_s,stride_s]).all() or window_s<=0 or stride_s<=0:
            raise ValueError("Positive finite window and stride required")
        n,step=round(window_s*200),round(stride_s*200)
        if n<=0 or step<=0 or not math.isclose(n,window_s*200,abs_tol=1e-8,rel_tol=0) or not math.isclose(step,stride_s*200,abs_tol=1e-8,rel_tol=0):
            raise ValueError("Window and stride must use integer grid points")
        self.window_samples=n;self.window_s=window_s
        if manifest is None:manifest=OUT/"robin_psg_manifest.csv"
        rows=read_csv(manifest) if isinstance(manifest,(str,Path)) else manifest.to_dict("records") if hasattr(manifest,"to_dict") else list(manifest)
        from .phase2d_blockers import no_known_leaks
        no_known_leaks(rows)
        self.records=[];self.windows=[];self.exclusions=[]
        for r in rows:
            if role is not None and r["role"]!=role:continue
            available=str(r["annotations_local"]).lower()=="true"
            if not available and not include_unannotated:
                self.exclusions.append({"recording":r["recording"],"reason":"missing_TXT_not_negative"});continue
            path=checked_path(self.root,r["edf"]);require_local(path)
            if verify_hashes and sha256(path)!=r["sha256"]:raise ValueError("EDF hash changed")
            header=native_header(path);layout=author_layout(header,self.contract)
            if available:
                ann=checked_path(self.root,r["annotations"]);require_local(ann)
                if verify_hashes and sha256(ann)!=r["annotations_sha256"]:raise ValueError("TXT hash changed")
                events,start,stop=index_annotations(ann,header,self.contract,layout)
            else:
                events=[];start=0;stop=layout["common_samples"]
            record={"row":r,"header":header,"layout":layout,"events":events,"analysis_start":start,
                    "analysis_stop":stop,"annotations_available":available}
            i=len(self.records);self.records.append(record)
            self.windows.extend((i,k) for k in range(start,stop-n+1,step))

    def __len__(self):return len(self.windows)

    def __getitem__(self,index):
        rec_idx,start=self.windows[index];r=self.records[rec_idx];row=r["row"]
        result=read_author_segment(checked_path(self.root,row["edf"]),self.channels,start/200,self.window_s,
                                  clock=CLOCK,header=r["header"],contract=self.contract)
        types=self.contract["event_types"];n=self.window_samples
        mask=np.zeros((len(types),n),dtype=bool)
        indicators=np.full((len(types),n),np.nan,dtype=np.float32)
        active=[]
        if r["annotations_available"]:
            require_local(checked_path(self.root,row["annotations"]))
            mask[:]=True;indicators[:]=0
            for event in r["events"]:
                if event["type_raw"] not in types:continue
                a=max(start,event["official_start_index"])
                b=min(start+n,event["official_end_index_inclusive"]+1)
                if b>a:
                    indicators[types.index(event["type_raw"]),a-start:b-start]=1
                    active.append(dict(event))
        result["event_indicators"]=torch.from_numpy(indicators)
        result["annotation_mask"]=torch.from_numpy(mask)
        result["metadata"].update({**row,"analysis_start_index":r["analysis_start"],"analysis_stop_index_exclusive":r["analysis_stop"],
            "annotations_available":r["annotations_available"],"event_types":types,"active_original_event_rows":active,
            "annotation_semantics":"source event indicators; not clinical diagnoses or a selected prediction task",
            "subject_independence_verified":False})
        return result
