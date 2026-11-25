"""Phase 2D: local evidence and guards; fixtures are never dataset replacements."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.data.phase2d_blockers import OUT, state, local, validate_joints, matching_frame_paths, no_known_leaks, read_csv


def test_dataless_guard_never_opens(monkeypatch,tmp_path):
    import src.data.phase2d_blockers as m
    monkeypatch.setattr(m,"state",lambda p:"dataless")
    def forbidden(*args,**kwargs):
        raise AssertionError("Attempted opening a placeholder")
    monkeypatch.setattr(Path,"open",forbidden)
    with pytest.raises(OSError,match="Refused nonlocal"):
        local(tmp_path/"pose.txt")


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
