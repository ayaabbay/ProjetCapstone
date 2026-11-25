"""v3 contracts, independent numerical fixtures and current local integration.

Fixtures are explicitly artificial and are never saved as dataset annotations.
Old availability snapshots are preserved rather than updated to this new state.
"""
import hashlib

import numpy as np
import pytest
import torch

from src.data.phase2d_blockers import ROOT,DATA,read_csv,read_json,digest,no_known_leaks
from src.data.phase2d_v3_recovery import request_file, read_joints_bytes
from src.data.phase2d_v3_prepare import OUT,frame
from src.data.phase2c_common import make_loader, transform_points
from src.data.phase2c_mini import MINIRGBDDataset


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


def test_historical_preservation_allows_only_authorized_changes():
    report = read_json(OUT / "integrity_after.json")
    assert report["preserved_except_authorized_residency"]
    assert not report["unexpected_changes"] and report["authorized_hydration_count"]==15008
    assert report["previous_artifact_count"]==399 and report["original_file_count"]==60992
