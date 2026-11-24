"""v3 contracts, independent numerical fixtures and current local integration.

Fixtures are explicitly artificial and are never saved as dataset annotations.
Old availability snapshots are preserved rather than updated to this new state.
"""
from datetime import datetime,timezone
from decimal import Decimal
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.phase2d_blockers import ROOT,DATA,read_csv,read_json,digest,no_known_leaks
from src.data.phase2d_pilot_validation import official_contract,official_indices
from src.data.phase2d_v3_recovery import authorized_plan,request_file,read_joints_bytes
from src.data.phase2d_v3_prepare import OUT,frame
from src.data.robin_psg_experimental import (CLOCK,author_layout,read_author_segment,
    index_annotations,RobinAuthorWindowDataset)
from src.data.phase2c_psg import native_header,read_native_segment,RobinPSGDataset
from src.data.phase2c_common import make_loader,transform_points,validate_splits
from src.data.phase2c_mini import MINIRGBDDataset


def fixture_edf(path):
    """Two 1-second EDF records, native Thorax 500, Abdomen 500 and EKG 2000 Hz."""
    labels=["EKG","Thorax","Abdomen"];spr=[2000,500,500]
    base=b"".join(str(v).ljust(n).encode() for v,n in [(0,8),("fixture",80),("artificial",80),
        ("01.01.23",8),("00.00.00",8),(1024,8),("",44),(2,8),(1,8),(3,4)])
    fields=[(16,labels),(80,[""]*3),(8,["uV"]*3),(8,[-100]*3),(8,[100]*3),
        (8,[-1000]*3),(8,[1000]*3),(80,[""]*3),(8,spr),(32,[""]*3)]
    with path.open("wb") as f:
        f.write(base+b"".join(str(v).ljust(n).encode() for n,values in fields for v in values))
        for record in range(2):
            for c,n in enumerate(spr):
                f.write((np.arange(record*n,(record+1)*n,dtype=np.int16)+10*c).astype("<i2").tobytes())


def fixture_txt(path):
    path.write_text("timestamp\ttype\tduration\n"
        "2023-01-01T00:00:00.020000\tANALYSIS-START\t0.0\n"
        "2023-01-01T00:00:00.030000\tAPNEA-CENTRAL\t0.01\n"
        "2023-01-01T00:00:00.080000\tANALYSIS-STOP\t0.0\n")


def fixture_manifest(tmp_path):
    fixture_edf(tmp_path/"signals.edf");fixture_txt(tmp_path/"annotations.txt")
    return [dict(recording="artificial",edf="signals.edf",annotations="annotations.txt",annotations_local=True,
        sha256=digest(tmp_path/"signals.edf"),annotations_sha256=digest(tmp_path/"annotations.txt"),
        group_id="artificial",sample_id="artificial",role="train",eligible=True)]


def test_exact_whitelist_frozen_from_preexisting_plan():
    policy = read_json(OUT / "recovery_policy.json")
    source = ROOT / "reports/phase2d/v1"
    plan = source / "mini_rgbd_recovery_plan.csv"
    pilot = source / "mini_rgbd_recovery_pilot.csv"
    assert digest(plan) == policy["plan_sha256"] and digest(pilot) == policy["pilot_sha256"]
    core = [r["relative_path"] for r in read_csv(plan) if r["needed_for_complete_rgbd_pose"] == "True"]
    pilot_paths = {r["relative_path"] for r in read_csv(pilot)}
    remaining = sorted(set(core) - pilot_paths)
    assert hashlib.sha256("\n".join(remaining).encode()).hexdigest() == policy["authorized_sorted_paths_sha256"]
    before=read_json(OUT/"integrity_before.json")
    assert len(core)==15014 and len(remaining)==15008
    assert set(remaining)==set(before["authorized_paths"])
    assert not set(before["pilot_paths"]) & set(before["authorized_paths"])
    assert policy["batch_frames"]==64 and policy["request_concurrency"]==4


def test_completed_run_has_no_more_downloads(monkeypatch):
    import src.data.phase2d_v3_recovery as module
    before = read_json(OUT / "integrity_before.json")
    path = sorted(before["authorized_paths"])[0]
    def forbidden(*args,**kwargs):raise AssertionError("No request should be necessary")
    monkeypatch.setattr(module.subprocess,"run",forbidden)
    assert request_file({"relative_path": path},read_json(OUT/"recovery_policy.json"))["requested"] is False


@pytest.mark.parametrize("free,initial",[(100,100),(3*2**30,4*2**30)])
def test_recovery_stops_on_low_space_or_unexpected_consumption(monkeypatch,free,initial):
    from types import SimpleNamespace
    import src.data.phase2d_v3_recovery as module
    policy=read_json(OUT/"recovery_policy.json")
    monkeypatch.setattr(module.shutil,"disk_usage",lambda path:SimpleNamespace(free=free))
    with pytest.raises(OSError,match="STOP"):
        module.guard_disk(policy,{"disk_before":{"free":initial}},set())


def test_recovery_refuses_changed_authorization_plan(monkeypatch):
    import src.data.phase2d_v3_recovery as module
    monkeypatch.setattr(module,"digest",lambda path:"changed")
    with pytest.raises(ValueError,match="sources changed"):module.authorized_plan()


def test_invalid_original_joint_schema_is_not_repaired(tmp_path):
    path=tmp_path/"artificial.txt"
    path.write_text("0 0 0 0\n")
    with pytest.raises(ValueError,match="STOP"):read_joints_bytes(path)


def test_all_recovered_annotations_hashes_schema_and_scope():
    rows=read_csv(OUT/"mini_annotation_integrity.csv")
    frames = read_csv(OUT / "mini_rgbd_validated_manifest.csv")
    expected = {f"Data/MINI-RGBD_web/{r[key]}" for r in frames for key in ("joints_2Ddep", "joints_3D")}
    assert len(rows) == 15014 and {r["path"] for r in rows} == expected
    for r in rows:
        p,sha=read_joints_bytes(ROOT/r["path"])
        assert sha==r["sha256"] and p.shape==(25,4)
        if r["phase1_reference_available"]=="True":assert r["phase1_reference_match"]=="True"


def test_complete_mini_frames_and_original_roles():
    rows=read_csv(OUT/"mini_rgbd_validated_manifest.csv")
    old={r["sample_id"]:r for r in read_csv(ROOT/"reports/phase2c/v1/manifests/mini_rgbd.csv")}
    assert len(rows)==7507 and len({r["sample_id"] for r in rows})==7507
    for r in rows:
        original=old[r["sample_id"]]
        assert original["eligible_rgb_depth"]=="True"
        assert r["role"]==original["role"] and r["group_id"]==original["group_id"]
        assert r["joint_count"]==r["joints_in_bounds"]=="25"
        assert r["depth_units_verified"]=="False"


@pytest.mark.parametrize("role,count",[("train",5507),("validation",1000),("test",1000)])
def test_real_mini_strict_batches_inverse_geometry_and_seed(role,count):
    ds=MINIRGBDDataset(frame(OUT/"mini_rgbd_validated_manifest.csv"),role=role,size=(96,96),verify_hashes=True)
    assert len(ds)==count
    a=next(iter(make_loader(ds,shuffle=True,seed=2026)));b=next(iter(make_loader(ds,shuffle=True,seed=2026)))
    assert a["image"].shape==(2,3,96,96) and a["depth"].shape==(2,96,96)
    assert a["keypoints"].shape==(2,25,2) and a["joints_3d_raw"].shape==(2,25,3)
    assert a["loss_mask"].all() and a["joints_3d_mask"].all()
    assert torch.equal(a["image"],b["image"]) and torch.equal(a["keypoints"],b["keypoints"])
    for i,r in enumerate(a["metadata"]):
        raw,_=read_joints_bytes(DATA/"MINI-RGBD_web"/r["joints_2Ddep"])
        inverse=transform_points(a["keypoints"][i].numpy(),np.linalg.inv(a["affine"][i].numpy()))
        np.testing.assert_allclose(inverse,raw[:,:2],atol=5e-5)


def test_joint_mini_syrip_roles_no_known_content_or_provenance_leak():
    mini=read_csv(OUT/"mini_rgbd_validated_manifest.csv")
    sy=[r for r in read_csv(OUT/"syrip_manifest.csv") if r["eligible"]=="True"]
    assert no_known_leaks(mini+sy)
    with pytest.raises(ValueError):no_known_leaks([mini[0],{**mini[0],"role":"test" if mini[0]["role"]!="test" else "train"}])


def test_official_clock_is_explicit_not_default_native(tmp_path):
    p=tmp_path/"fixture.edf";fixture_edf(p)
    with pytest.raises(ValueError,match="Explicit"):read_author_segment(p)
    with pytest.raises(ValueError,match="Explicit"):RobinAuthorWindowDataset([])
    with pytest.raises(ValueError,match="BLOCKED"):RobinPSGDataset(supervised_events=True)
    assert native_header(p)["duration_s"]==2
    assert author_layout(native_header(p),official_contract())["duration_official_s"]==20


def test_reference_repetition_and_calibration_across_record_boundary(tmp_path):
    p=tmp_path/"fixture.edf";fixture_edf(p)
    # Official Thorax index 1996 maps to raw sample 499, across native record 0/1.
    result=read_author_segment(p,("Thorax","Abdomen","EKG"),9.98,.04,clock=CLOCK)
    ids=np.arange(1996,2004)
    expected=np.stack([(ids//4+10)*.1,(ids//4+20)*.1,ids*.1]).astype(np.float32)
    np.testing.assert_allclose(result["signal"],expected,atol=2e-5)
    np.testing.assert_array_equal(result["native_sample_indices"][0],ids//4)
    np.testing.assert_array_equal(result["native_sample_indices"][2],ids)
    native=read_native_segment(p,("Thorax","Abdomen"),.998,.004)
    np.testing.assert_allclose(result["signal"][:2],np.repeat(native["signal"].numpy(),4,axis=1),atol=2e-5)
    assert result["metadata"]["native_header_channel_hz"]==[500,500,2000]
    assert result["metadata"]["official_channel_hz"]==[50,50,200]


@pytest.mark.parametrize("start,duration",[(-1,1),(0,0),(19.99,.02),(.0001,.1),(0,float("nan"))])
def test_outside_or_fractional_official_grid_refused(tmp_path,start,duration):
    p=tmp_path/"fixture.edf";fixture_edf(p)
    with pytest.raises(ValueError):read_author_segment(p,start_s=start,duration_s=duration,clock=CLOCK)


def test_inclusive_event_end_and_exclusive_analysis_stop(tmp_path):
    rows=fixture_manifest(tmp_path)
    ds=RobinAuthorWindowDataset(rows,tmp_path,clock=CLOCK,window_s=.03,stride_s=.03,verify_hashes=True)
    assert ds.windows==[(0,4),(0,10)]
    sample=ds[0];k=ds.contract["event_types"].index("APNEA-CENTRAL")
    np.testing.assert_array_equal(sample["event_indicators"][k],[0,0,1,1,1,0])
    assert sample["annotation_mask"].all() and sample["metadata"]["analysis_stop_index_exclusive"]==16
    assert ds[1]["metadata"]["stop_grid_index_exclusive"]==16
    assert rows[0]["annotations_sha256"]==digest(tmp_path/"annotations.txt")
    assert not sample["metadata"]["physiological_alignment_verified"]


def test_missing_channels_and_missing_txt_are_nan_not_negative(tmp_path):
    rows=fixture_manifest(tmp_path);rows[0]["annotations_local"]=False
    default=RobinAuthorWindowDataset(rows,tmp_path,clock=CLOCK,window_s=1)
    assert len(default)==0 and default.exclusions
    ds=RobinAuthorWindowDataset(rows,tmp_path,clock=CLOCK,window_s=1,include_unannotated=True,channels=("Thorax","SpO2 Radical"))
    sample=ds[0]
    assert sample["signal"][1].isnan().all() and not sample["signal_mask"][1].any()
    assert sample["event_indicators"].isnan().all() and not sample["annotation_mask"].any()
    assert torch.all(sample["native_sample_indices"][1]==-1)


def test_invalid_hash_unknown_channel_grid_and_record_gaps_refused(tmp_path):
    rows=fixture_manifest(tmp_path)
    rows[0]["sha256"]="tampered"
    with pytest.raises(ValueError,match="hash"):RobinAuthorWindowDataset(rows,tmp_path,clock=CLOCK,verify_hashes=True)
    with pytest.raises(ValueError,match="channels"):RobinAuthorWindowDataset([],clock=CLOCK,channels=("unknown",))
    with pytest.raises(ValueError,match="grid"):RobinAuthorWindowDataset([],clock=CLOCK,window_s=30.00001)
    h=native_header(tmp_path/"signals.edf");h["edf_mode"]="EDF+D"
    with pytest.raises(ValueError,match="Discontinuous"):author_layout(h,official_contract())


def test_file_unavailable_after_construction_does_not_become_zeros(tmp_path):
    rows=fixture_manifest(tmp_path)
    ds=RobinAuthorWindowDataset(rows,tmp_path,clock=CLOCK,window_s=.03)
    (tmp_path/"signals.edf").unlink()  # artificial fixture only
    with pytest.raises((FileNotFoundError,OSError)):ds[0]


def test_timezone_not_guessed():
    with pytest.raises(ValueError,match="timezone"):
        official_indices({"parsed_timestamp":datetime(2023,1,1,tzinfo=timezone.utc),"parsed_duration":Decimal(0)},datetime(2023,1,1))


def test_all_11132_rows_exactly_match_raw_and_previous_diagnostics():
    rows=read_csv(OUT/"robin_psg_annotation_audit.csv")
    prior=read_csv(ROOT/"reports/phase2d/v2/robin_event_index_diagnostics.csv")
    assert len(rows)==len(prior)==11132
    for r,p in zip(rows,prior,strict=True):
        assert all(r[k]==p[k] for k in ("recording","timestamp_raw","type_raw","duration_raw"))
        assert r["official_start_index"]==p["candidate_official_start_index"]
        assert r["official_end_index_inclusive"]==p["candidate_official_end_index_inclusive"]
        assert r["within_official_grid"]=="True" and r["timestamp_divisor"]=="1" and r["arbitrary_offset_s"]=="0"
        assert r["physiological_alignment_verified"]=="False"
    assert sum(int(r[k])!=0 for r in rows for k in ("float_minus_decimal_start","float_minus_decimal_end"))==4
    assert len({r["recording"] for r in rows})==15


@pytest.mark.parametrize("role,count",[("train",11),("validation",2),("test",2)])
def test_real_robin_batches_and_recording_splits(role,count):
    ds=RobinAuthorWindowDataset(role=role,clock=CLOCK)
    assert len(ds.records)==count
    a=next(iter(make_loader(ds,shuffle=True,seed=2026)));b=next(iter(make_loader(ds,shuffle=True,seed=2026)))
    assert a["signal"].shape==(2,2,6000) and a["event_indicators"].shape==(2,10,6000)
    assert a["signal_mask"].all() and a["annotation_mask"].all()
    assert torch.equal(a["signal"],b["signal"]) and torch.equal(a["event_indicators"],b["event_indicators"])
    for rec in ds.records:
        windows=[a for j,a in ds.windows if ds.records[j] is rec]
        assert all(rec["analysis_start"]<=a and a+6000<=rec["analysis_stop"] for a in windows)


def test_historical_missing_txt_policy_and_native_clock_preserved():
    rows=read_csv(OUT/"robin_psg_manifest.csv")
    assert len(rows)==19 and sum(r["annotations_local"]=="False" for r in rows)==4
    assert {r["recording"] for r in rows if r["annotations_local"] == "False"} == {"001", "004", "014", "018"}
    p=DATA/"neonatal_robin_polysomnography/signals003.edf"
    h=native_header(p)
    assert next(c for c in h["channels"] if c["label"]=="Thorax")["native_sfreq_hz"]==500
    assert read_native_segment(p,duration_s=.02)["signal"].shape==(2,10)


@pytest.mark.parametrize("name",["air400","syrip","infanface","robin_psg","mini_rgbd_validated"])
def test_all_five_grouped_manifests(name):
    path=OUT/("mini_rgbd_validated_manifest.csv" if name=="mini_rgbd_validated" else f"{name}_manifest.csv" if name!="robin_psg" else "robin_psg_manifest.csv")
    assert validate_splits(frame(path))


def test_face_validation_uses_only_original_training_groups():
    rows=read_csv(OUT/"infanface_manifest.csv")
    assert any(r["role"]=="validation" for r in rows)
    for r in rows:
        if r["inherited_role_2c"]=="test":assert r["role"]=="test"
        if r["role"]=="validation":assert r["inherited_role_2c"]=="train"
    assert no_known_leaks([r for r in rows if r["eligible"]=="True"])


def test_actual_loader_smoke_checks_cover_five_datasets_and_roles():
    rows=read_json(OUT/"loader_checks.json")
    for name in ("air400","syrip_infant","infanface","mini_rgbd","robin_author_events"):
        assert {r["role"] for r in rows if r["dataset"]==name}=={"train","validation","test"}
    assert all(r["repeated_batches_identical"] for r in rows)


def test_historical_preservation_allows_only_authorized_changes():
    report = read_json(OUT / "integrity_after.json")
    assert report["preserved_except_authorized_residency"]
    assert not report["unexpected_changes"] and report["authorized_hydration_count"]==15008
    assert report["previous_artifact_count"]==399 and report["original_file_count"]==60992
