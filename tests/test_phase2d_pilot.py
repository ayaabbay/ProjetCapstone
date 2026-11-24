"""Approved six-file pilot and diagnostic reproduction of the official clock."""
from datetime import datetime
from decimal import Decimal
from pathlib import Path
import ast

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.phase2d_pilot_validation import OUT,V1,ROOT,DATA,approved_files,official_contract,official_indices
from src.data.phase2d_blockers import read_csv,read_json,digest,state,validate_joints,txt_events,edf_header,no_known_leaks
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


def test_official_source_is_pinned_and_parsed_without_execution():
    c=official_contract()
    assert c['commit']=='9ddbc04b6d9486ef9f99b311e0ff3f94344645c5'
    assert c['signal_type']['Thorax'][1]==50 and c['signal_type']['Nasal Pressure'][1]==200
    assert not c['external_code_executed'] and c['grid_hz']==200


def test_tampered_official_source_refused(monkeypatch):
    import src.data.phase2d_pilot_validation as module
    monkeypatch.setattr(module,'digest',lambda path:'changed')
    with pytest.raises(ValueError,match='source hash changed'):module.official_contract()


def test_official_indices_add_duration_in_seconds_without_time_division():
    t=datetime(2023,1,1,0,0,1,7000)
    event={'parsed_timestamp':t,'parsed_duration':Decimal('.02')}
    a,b=official_indices(event,datetime(2023,1,1))
    assert (a,b)==(201,205)
    assert event['parsed_timestamp']==t and event['parsed_duration']==Decimal('.02')


def test_timezone_is_not_guessed_for_a_different_input():
    from datetime import timezone
    with pytest.raises(ValueError,match='timezone'):
        official_indices({'parsed_timestamp':datetime(2023,1,1,tzinfo=timezone.utc),'parsed_duration':Decimal(0)},datetime(2023,1,1))


def test_all_supported_channels_agree_on_one_official_grid():
    channels=read_csv(OUT/'robin_official_channel_comparison.csv')
    assert len(channels)==152
    for rid in {r['recording'] for r in channels}:
        group=[r for r in channels if r['recording']==rid]
        assert len({r['common_grid_samples'] for r in group})==1
        assert all(float(r['header_over_code_ratio'])==10 for r in group)
        for r in group:
            assert int(r['native_samples'])/int(r['official_code_hz'])==float(r['implied_duration_official_s'])


def test_all_event_rows_are_preserved_and_only_diagnostic():
    rows=read_csv(OUT/'robin_event_index_diagnostics.csv')
    assert len(rows)==11132 and all(r['within_official_grid']=='True' for r in rows)
    assert all(r['timestamp_divisor_applied']=='1' and r['offset_applied_s']=='0' and r['used_as_supervised_target']=='False' for r in rows)
    stored={}
    for r in rows:stored.setdefault(r['recording'],[]).append((r['timestamp_raw'],r['type_raw'],r['duration_raw']))
    for rid,group in stored.items():
        native=txt_events(DATA/'neonatal_robin_polysomnography'/f'annotations{rid}.txt')
        assert group==[(e['timestamp'],e['type'],e['duration']) for e in native]


def test_rounding_differences_are_exposed_not_silently_corrected():
    rows=read_csv(OUT/'robin_event_index_diagnostics.csv')
    differences=[int(r[key]) for r in rows for key in ['official_float_minus_decimal_start','official_float_minus_decimal_end'] if int(r[key])]
    assert len(differences)==4 and max(map(abs,differences))==1


def test_native_EDF_clock_and_historical_missing_TXT_policy():
    h=edf_header(DATA/'neonatal_robin_polysomnography/signals003.edf')
    assert next(c['native_sfreq_hz'] for c in h['channels'] if c['label']=='Thorax')==500
    comparison=read_csv(OUT/'robin_official_clock_comparison.csv')
    missing=[r for r in comparison if r['txt_state']=='dataless']
    assert len(missing)==4 and all(r['annotation_mask']=='missing_not_negative' for r in missing)
    assert {r["recording"] for r in missing} == {"001", "004", "014", "018"}


def test_integrity_allows_only_the_six_authorized_residency_changes():
    report=read_json(OUT/'integrity_after.json')
    assert report['preserved_except_authorized_residency'] and not report['unexpected_changes']
    assert set(report['authorized_hydrations'])=={r['relative_path'] for r in approved_files()}
