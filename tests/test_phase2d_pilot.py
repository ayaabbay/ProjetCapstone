"""Approved six-file pilot and diagnostic reproduction of the official clock."""
import ast

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.phase2d_pilot_validation import OUT, ROOT, DATA, approved_files
from src.data.phase2d_blockers import read_csv, read_json, digest, state, validate_joints, no_known_leaks
from src.data.phase2c_mini import MINIRGBDDataset
from src.data.phase2c_common import make_loader,transform_points


def test_recovery_whitelist_is_exactly_the_approved_six():
    tree=ast.parse((ROOT/'scripts/run_phase2d_pilot_recovery.py').read_text())
    values=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='APPROVED' for t in n.targets))
    assert tuple(r['relative_path'] for r in approved_files())==values
    assert len(values)==6 and len(set(values))==6


@pytest.mark.parametrize('index',range(6))
def test_each_recovered_file_has_original_hash_and_25_points(index):
    r=approved_files()[index];p=ROOT/r['relative_path']
    assert state(p)=='local_unvalidated'
    assert digest(p)==r['phase1_sha256']
    points=np.asarray(validate_joints(p,25))
    assert points.shape==(25,4) and np.isfinite(points).all()
    np.testing.assert_array_equal(points[:,3],np.arange(25))
    with pytest.raises(ValueError,match='Expected 24'):validate_joints(p,24)


def test_real_strict_multimodal_batch_geometry_and_seed():
    frame=pd.DataFrame(read_csv(OUT/'mini_rgbd_pilot_manifest.csv'))
    ds=MINIRGBDDataset(frame=frame,root=DATA/'MINI-RGBD_web',size=(96,96),verify_hashes=True)
    a=next(iter(make_loader(ds,batch_size=3,shuffle=True,seed=2026)))
    b=next(iter(make_loader(ds,batch_size=3,shuffle=True,seed=2026)))
    assert a['image'].shape==(3,3,96,96) and a['depth'].shape==(3,96,96)
    assert a['keypoints'].shape==(3,25,2) and a['joints_3d_raw'].shape==(3,25,3)
    assert a['loss_mask'].all() and a['joints_3d_mask'].all()
    assert torch.equal(a['image'],b['image']) and torch.equal(a['keypoints'],b['keypoints'])
    for i,meta in enumerate(a['metadata']):
        original=np.asarray(validate_joints(DATA/'MINI-RGBD_web'/meta['joints_2Ddep'],25))
        inverse=transform_points(a['keypoints'][i].numpy(),np.linalg.inv(a['affine'][i].numpy()))
        np.testing.assert_allclose(inverse,original[:,:2],atol=4e-5)
        assert not meta['depth_units_verified'] or str(meta['depth_units_verified']).lower()=='false'


def test_pilot_partition_roles_inherited_without_known_leak():
    f=read_csv(OUT/'mini_rgbd_pilot_manifest.csv')
    sy=[r for r in read_csv(ROOT/'reports/phase2c/v1/manifests/syrip.csv') if r['eligible']=='True']
    assert no_known_leaks(f+sy)
    assert {r['sequence']:r['role'] for r in f}=={'01':'validation','02':'train','03':'test'}


def test_disk_allocation_is_measured_per_file_not_global_free_delta():
    r=read_json(OUT/'mini_pilot_result.json')
    files=read_csv(OUT/'mini_pilot_file_validation.csv')
    actual=sum((ROOT/f['path']).stat().st_blocks*512 for f in files)
    assert r['allocated_bytes']==actual==24576
    assert r['logical_bytes']==3635 and r['allocated_increase_bytes']==24576
    assert r['remaining_required_files']==15008 and not r['additional_recovery_authorized']


def test_integrity_allows_only_the_six_authorized_residency_changes():
    report=read_json(OUT/'integrity_after.json')
    assert report['preserved_except_authorized_residency'] and not report['unexpected_changes']
    assert set(report['authorized_hydrations'])=={r['relative_path'] for r in approved_files()}
