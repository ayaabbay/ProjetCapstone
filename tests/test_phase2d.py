"""Phase 2D: local evidence and guards; fixtures are never dataset replacements."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
import struct

import pytest

from src.data.phase2d_blockers import (OUT, DATA, state, local, validate_joints,
    matching_frame_paths, no_known_leaks, edf_header, parse_tals, full_tal_audit,
    txt_events, temporal_evidence, read_csv, read_json)


def test_dataless_guard_never_opens(monkeypatch,tmp_path):
    import src.data.phase2d_blockers as m
    monkeypatch.setattr(m,"state",lambda p:"dataless")
    def forbidden(*args,**kwargs):
        raise AssertionError("Attempted opening a placeholder")
    monkeypatch.setattr(Path,"open",forbidden)
    with pytest.raises(OSError,match="Refused nonlocal"):
        local(tmp_path/"pose.txt")
    with pytest.raises(OSError,match="Refused nonlocal"):
        txt_events(tmp_path/"events.txt")


def test_absent_and_empty_are_distinct(tmp_path):
    p=tmp_path/"empty.txt";p.write_bytes(b"")
    assert state(p)=="empty" and state(tmp_path/"absent.txt")=="absent"
    with pytest.raises(ValueError):validate_joints(p,25)


@pytest.mark.parametrize("count",[24,25])
def test_original_joint_schema_validation_fixture(tmp_path,count):
    p=tmp_path/"fixture.txt"
    p.write_text("\n".join(f"1 2 3 {i}" for i in range(count)))
    points=validate_joints(p,count)
    assert len(points)==count and points[-1][3]==count-1
    with pytest.raises(ValueError,match="Expected"):
        validate_joints(p,49-count)


@pytest.mark.parametrize("bad",["nan 2 3 0","1 2 3 99","1 2 0"])
def test_corrupt_joint_annotation_rejected(tmp_path,bad):
    p=tmp_path/"fixture.txt";p.write_text("\n".join([bad]+[f"1 2 3 {i}" for i in range(1,25)]))
    with pytest.raises(ValueError):validate_joints(p,25)


def test_pairing_by_sequence_and_frame_not_list_position():
    row={"frame_id":"00012","sequence":"02","rgb":"02/rgb/syn_00012.png",
         "depth":"02/depth/syn_00012_depth.png","joints_2Ddep":"02/joints_2Ddep/syn_joints_2Ddep_00012.txt",
         "joints_3D":"02/joints_3D/syn_joints_3D_00012.txt"}
    assert matching_frame_paths(row)
    for bad in ["02/depth/syn_00013_depth.png","03/depth/syn_00012_depth.png"]:
        with pytest.raises(ValueError):matching_frame_paths({**row,"depth":bad})


@pytest.mark.parametrize("key",["group_id","sha256","pixel_sha256"])
def test_known_leaks_rejected(key):
    a=dict(group_id="a",sha256="1",pixel_sha256="x",role="train")
    b=dict(group_id="b",sha256="2",pixel_sha256="y",role="test")
    assert no_known_leaks([a,b])
    with pytest.raises(ValueError,match="leakage"):no_known_leaks([a,{**b,key:a[key]}])


def make_edf(path,wrong_last_onset=False):
    """Tiny generated EDF+C with two native records, not a real data annotation."""
    def field(value,n):return str(value).ljust(n).encode("ascii")
    base=b"".join(field(v,n) for v,n in [(0,8),("",80),("",80),("01.01.23",8),("00.00.00",8),
        (768,8),("EDF+C",44),(2,8),(1,8),(2,4)])
    fields=[(16,["Thorax","EDF Annotations"]),(80,["",""]),(8,["u",""]),(8,[-1,-1]),
            (8,[1,1]),(8,[-32768,-32768]),(8,[32767,32767]),(80,["",""]),(8,[4,16]),(32,["",""])]
    header=b"".join(field(v,n) for n,values in fields for v in values)
    with path.open("wb") as f:
        f.write(base+header)
        for k in range(2):
            f.write(struct.pack("<4h",1,2,3,4))
            tal=f"+{3 if wrong_last_onset and k==1 else k}".encode()+b"\x14\x14\x00"
            f.write(tal.ljust(32,b"\x00"))


def test_edf_read_and_every_TAL_checked(tmp_path):
    p=tmp_path/"fixture.edf";make_edf(p)
    h=edf_header(p)
    assert h["duration_s"]==2 and h["channels"][0]["native_sfreq_hz"]==4
    result=full_tal_audit(p,h)
    assert result["records_checked"]==2 and result["status"]=="internally_consistent"
    assert result["embedded_event_text_count"]==0
    make_edf(p,wrong_last_onset=True)
    result=full_tal_audit(p)
    assert result["status"]=="internal_clock_inconsistent" and result["onset_mismatch_records"]==1


def test_truncated_edf_is_not_valid(tmp_path):
    p=tmp_path/"fixture.edf";make_edf(p);p.write_bytes(p.read_bytes()[:-2])
    with pytest.raises(ValueError,match="bytes inconsistent"):edf_header(p)


def test_TAL_labels_are_not_assumed_to_be_external_events():
    r=parse_tals(b"+1\x14\x14\x00+1.25\x150.5\x14label\x14\x00")
    assert r[0]["texts"]==[] and r[1]["onset"]==Decimal("1.25")
    assert r[1]["duration"]==Decimal(".5") and r[1]["texts"]==["label"]


@pytest.mark.parametrize("raw",["timestamp,type,duration\nx,y,1", "timestamp\ttype\tduration\n2023-01-01T00:00:00\tA\t-1", "timestamp\ttype\tduration\n2023-01-01T00:00:00\tA\tnan"])
def test_bad_TXT_structure_or_duration_rejected(tmp_path,raw):
    p=tmp_path/"events.txt";p.write_text(raw)
    with pytest.raises((ValueError,ArithmeticError)):txt_events(p)


def test_TXT_exact_time_and_duration_preserved(tmp_path):
    p=tmp_path/"events.txt"
    p.write_text("timestamp\ttype\tduration\n2023-01-01T04:10:40.944707\tAPNEA-OBSTRUCTIVE\t6.52\n")
    events=txt_events(p);copy=deepcopy(events)
    r=temporal_evidence({"start":"2023-01-01T00:00:00","duration_s":3524},events)
    assert events==copy and events[0]["duration"]=="6.52"
    assert r["earliest_onset_from_edf_start_s"]==15040.944707
    assert r["transformation_applied"]=="none" and not r["alignment_verified"] and r["events_discarded"]==0


def test_offset_cannot_change_annotation_span():
    origin=datetime(2023,1,1)
    def events(offset):
        return [{"timestamp":(origin+timedelta(seconds=s+offset)).isoformat(),"type":"A","duration":"0",
                 "parsed_timestamp":origin+timedelta(seconds=s+offset),"parsed_duration":Decimal(0)} for s in [0,1000]]
    for shift in [0,7200,-8000]:
        r=temporal_evidence({"start":origin.isoformat(),"duration_s":100},events(shift))
        assert r["constant_offset_alone_ruled_out"] and r["annotation_span_s"]==1000
        assert not r["alignment_verified"]


def test_translation_proof_does_not_depend_on_unverified_duration_unit():
    t=datetime(2023,1,1)
    event={"timestamp":t.isoformat(),"type":"A","duration":"999999",
           "parsed_timestamp":t,"parsed_duration":Decimal(999999)}
    r=temporal_evidence({"start":t.isoformat(),"duration_s":100},[event])
    assert r["annotation_span_s"]==0 and not r["constant_offset_alone_ruled_out"]
    assert "NOT_locally_certified" in r["end_diagnostic_assumption"]


def test_timezone_not_silently_guessed(tmp_path):
    p=tmp_path/"events.txt";p.write_text("timestamp\ttype\tduration\n2023-01-01T00:00:00+01:00\tA\t1\n")
    r=temporal_evidence({"start":"2023-01-01T00:00:00","duration_s":100},txt_events(p))
    assert not r["alignment_verified"] and "ambiguity" in r["reason"]


def test_missing_annotations_do_not_become_negative_labels(tmp_path):
    with pytest.raises(OSError):txt_events(tmp_path/"absent.txt")
    assert temporal_evidence({"start":"2023-01-01T00:00:00","duration_s":1},[])["alignment_verified"] is False


def test_real_local_mini_availability_and_recovery_scope():
    plan=read_csv(OUT/"mini_rgbd_recovery_plan.csv")
    assert len(plan)==16000
    assert all(r["current_state"]=="dataless" for r in plan)
    core=[r for r in plan if r["needed_for_complete_rgbd_pose"]=="True"]
    assert len(core)==15014 and len({r["relative_path"] for r in core})==15014
    assert sum(r["pilot"]=="True" for r in core)==6
    assert all(r["phase1_sha256"] for r in core if r["pilot"]=="True")
    assert {r["role"] for r in core if r["pilot"]=="True"}=={"train","validation","test"}
    tposes=read_csv(OUT/"mini_rgbd_tpose24_status.csv")
    assert len(tposes)==14 and all(r["schema_points"]=="24" for r in tposes)


def test_real_inherited_mini_syrip_roles_have_no_known_leaks():
    r=read_csv(OUT/"mini_rgbd_snapshot_manifest.csv")
    used=[row for row in r if row["phase2d_eligible_rgb_depth"]=="True"]
    syr=[row for row in read_csv(OUT.parents[1]/"phase2c/v1/manifests/syrip.csv") if row["eligible"]=="True"]
    assert len(used)==7507 and no_known_leaks(used+syr)
    for row in r:assert matching_frame_paths(row)


def test_real_robin_evidence_is_unmodified_and_blocked():
    rows=read_csv(OUT/"robin_psg_alignment_evidence.csv")
    assert len(rows)==19
    present=[r for r in rows if r["txt_state"]=="local_unvalidated"]
    assert len(present)==15
    assert all(r["constant_offset_alone_ruled_out"]=="True" for r in present)
    assert all(r["transformation_applied"]=="none" and r["alignment_verified"]=="False" and r["events_discarded"]=="0" for r in rows)
    assert all(r["internal_TAL_status"]=="internally_consistent" for r in rows)
    assert sum(int(r["TAL_event_text_count"]) for r in rows)==0


def test_real_TXT_rows_preserved_in_counts():
    types=read_json(OUT/"robin_psg_external_event_types.json")
    evidence = read_csv(OUT / "robin_psg_alignment_evidence.csv")
    names = [r["annotations"] for r in evidence if r["txt_state"] == "local_unvalidated"]
    n = sum(len(txt_events(DATA / "neonatal_robin_polysomnography" / name)) for name in names)
    assert sum(types.values())==n
    assert types["ANALYSIS-START"]==types["ANALYSIS-STOP"]==15
