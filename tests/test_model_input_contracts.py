"""Missing model-boundary and repository-safety coverage; no learned model.

Synthetic arrays/JPEGs here are test fixtures, never dataset annotations.
Existing geometry/split/source audit tests remain the reference.
"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.data import model_inputs as mi
from src.data.common import PROJECT_ROOT, checked_path
from src.data.robin_psg_experimental import CLOCK, load_pinned_author_contract
from src.data.syrip_yolo import PreparedDataset, validate_image_readonly, yolo_runtime_config


@pytest.fixture(scope='module',autouse=True)
def bounded_cpu_threads():
    previous=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_readonly_image_guard_no_repair(tmp_path):
    p=tmp_path/'fixture.jpg';Image.new('RGB',(24,16),'red').save(p)
    blob=p.read_bytes();before=p.stat().st_mtime_ns
    assert validate_image_readonly(p,hashlib.sha256(blob).hexdigest(),(24,16))==blob
    assert p.read_bytes()==blob and p.stat().st_mtime_ns==before
    with pytest.raises(ValueError,match='hash'):validate_image_readonly(p,'wrong')
    p.write_bytes(blob[:-2]);damaged=p.read_bytes();before=p.stat().st_mtime_ns
    with pytest.raises(ValueError,match='repair'):validate_image_readonly(p)
    assert p.read_bytes()==damaged and p.stat().st_mtime_ns==before


def test_readonly_image_rejects_implicit_exif_geometry(tmp_path):
    p=tmp_path/'exif.jpg';e=Image.Exif();e[274]=6
    Image.new('RGB',(16,24)).save(p,exif=e)
    before=p.read_bytes()
    with pytest.raises(ValueError,match='EXIF'):validate_image_readonly(p)
    assert p.read_bytes()==before


def test_explicit_synthetic_optin_and_test_seal():
    with pytest.raises(ValueError,match='opt-in'):PreparedDataset(cohort='synthetic')
    with pytest.raises(ValueError,match='sealed'):PreparedDataset(role='test')
    for name in mi.contracts()['datasets']:
        with pytest.raises(ValueError,match='test pixels'):mi.load_dataset(name,'test')


def test_yolo_runtime_config_not_machine_bound(tmp_path,monkeypatch):
    view=tmp_path/'view';view.mkdir()
    for name in ['train_real.txt','validation_real.txt']:(view/name).write_text('./images/train/fixture.jpg\n')
    monkeypatch.chdir(tmp_path)
    c=yolo_runtime_config(view)
    assert c['path']==str(view.resolve()) and c['kpt_shape']==[17,3]
    assert 'test'not in c and 'download'not in c
    assert sorted(c['flip_idx'])==list(range(17))


def test_yolo_escaping_label_refused(tmp_path):
    # Shared existing checked_path is used for both original images and labels.
    with pytest.raises(ValueError):checked_path(tmp_path,'../outside.txt')
    out=tmp_path/'outside';out.mkdir();root=tmp_path/'root';root.mkdir()
    (root/'link').symlink_to(out,target_is_directory=True)
    with pytest.raises(ValueError):checked_path(root,'link/data.txt')


def pose_fixture(n):
    points=torch.arange(n*2,dtype=torch.float32).reshape(1,n,2)
    mask=torch.ones((1,n),dtype=torch.bool);mask[:,0]=False;points[:,0]=float('nan')
    return {'image':torch.full((1,3,32,24),.5),'keypoints':points,'loss_mask':mask,
            'affine':torch.eye(3)[None], 'content_mask':torch.ones(1,32,24,dtype=torch.bool)}


@pytest.mark.parametrize('n',[25,68])
def test_pose_input_fixed_stats_preserves_geometry_and_missing(n):
    batch=pose_fixture(n);before=batch['image'].clone();out=mi.vision_pose_inputs(batch,n)
    assert torch.equal(batch['image'],before)
    assert out['keypoints_px']is batch['keypoints'] and out['affine']is batch['affine']
    assert torch.isnan(out['keypoints_px'][:,0]).all() and not out['loss_mask'][:,0].any()
    expected=(.5-.485)/.229
    assert out['image'][0,0,0,0].item()==pytest.approx(expected)
    assert out['normalization_fitted_on_dataset']is False


def test_pose_nonfinite_supervision_rejected():
    batch=pose_fixture(25);batch['loss_mask'][:,0]=True
    with pytest.raises(ValueError,match='Non-finite'):mi.vision_pose_inputs(batch,25)
    batch=pose_fixture(68);batch['image'][0,0,0,0]=2
    with pytest.raises(ValueError,match='RGB'):mi.vision_pose_inputs(batch,68)


def air_fixture():
    return {'video':torch.full((1,3,80,8,8),.5),'respiration':torch.zeros((1,80)),
            'times_s':torch.arange(80)[None]/10,'alignment':['official_clip_linear']}


def test_air_input_order_and_clock_no_fitted_normalizer():
    batch=air_fixture();out=mi.air_mobilenet_inputs(batch)
    assert out['video_btchw'].shape==(1,80,3,8,8)
    assert out['target']is batch['respiration'] and out['target_mask'].all()
    assert out['physiological_alignment_verified']is False
    batch['alignment']=['fixed_rate']
    with pytest.raises(ValueError,match='alignment|official'):mi.air_mobilenet_inputs(batch)
    batch=air_fixture();batch['respiration'][0,0]=float('nan')
    with pytest.raises(ValueError,match='Non-finite'):mi.air_mobilenet_inputs(batch)


@pytest.mark.parametrize('value',['608.0','608.25','nan'])
def test_air_csv_counts_are_parsed_without_truncation(value):
    import pandas as pd
    frame=pd.DataFrame({'decoded_frames':[value],'signal_samples':['600']})
    if value=='608.0':
        mi._air_count_columns(frame)
        assert frame.decoded_frames.iloc[0]==608 and frame.decoded_frames.dtype=='int64'
    else:
        with pytest.raises(ValueError):mi._air_count_columns(frame)


def robin_fixture():
    types=load_pinned_author_contract()['event_types']
    t=torch.arange(6000,dtype=torch.float32)/200
    signal=torch.stack([torch.sin(2*torch.pi*t),2*torch.sin(2*torch.pi*t)])[None]
    return {'signal':signal,'signal_mask':torch.ones_like(signal,dtype=torch.bool),
            'event_indicators':torch.zeros((1,len(types),6000)),
            'annotation_mask':torch.ones((1,len(types),6000),dtype=torch.bool),
            'metadata':[{'clock':CLOCK,'event_types':types}]}


def test_moment_resampling_padding_and_channels():
    batch=robin_fixture();out=mi.robin_moment_inputs(batch)
    assert out['x_enc'].shape==(1,2,512) and out['input_mask'].shape==(1,512)
    assert out['input_mask'][:,:480].all() and not out['input_mask'][:,480:].any()
    assert (out['x_enc'][:,:,480:]==0).all()
    assert torch.isnan(out['target'][:,480:]).all() and not out['target_mask'][:,480:].any()
    t=np.arange(480)/16
    np.testing.assert_allclose(out['x_enc'][0,0,8:472],np.sin(2*np.pi*t[8:472]),atol=.003)
    torch.testing.assert_close(out['x_enc'][0,1],2*out['x_enc'][0,0])
    assert out['source_bin_start'][0]==0 and out['source_bin_stop_exclusive'][-1]==6000
    assert not out['physiological_alignment_verified']
    second=mi.robin_moment_inputs(batch)
    for k in ['x_enc','input_mask','target','target_mask']:
        torch.testing.assert_close(out[k],second[k],equal_nan=True,rtol=0,atol=0)


def test_moment_antialias_not_naive_decimation():
    b=robin_fixture();t=torch.arange(6000,dtype=torch.float32)/200
    b['signal'][:]=torch.sin(2*torch.pi*40*t)
    out=mi.robin_moment_inputs(b)
    assert out['x_enc'][:,:,8:472].abs().max()<.01


def test_moment_target_halfopen_cells_and_no_naive_negative():
    b=robin_fixture();k=b['metadata'][0]['event_types'].index('APNEA-CENTRAL')
    b['event_indicators'][:,k,12]=1  # cell[12,13) overlaps bins[0,12.5),[12.5,25)
    out=mi.robin_moment_inputs(b)
    assert out['target'][0,:3].tolist()==[1,1,0]
    b['annotation_mask'][:,k,12]=False;b['event_indicators'][:,k,12]=float('nan')
    out=mi.robin_moment_inputs(b)
    assert not out['target_mask'][0,:2].any() and torch.isnan(out['target'][0,:2]).all()
    b['annotation_mask'][:]=False;b['event_indicators'][:]=float('nan')
    out=mi.robin_moment_inputs(b)
    assert not out['target_mask'].any() and torch.isnan(out['target']).all()


@pytest.mark.parametrize('change',['missing_signal','nonfinite_signal','clock','event_order','indicator'])
def test_moment_rejects_unusable_contract(change):
    b=robin_fixture()
    if change=='missing_signal':b['signal_mask'][0,0,0]=False
    elif change=='nonfinite_signal':b['signal'][0,0,0]=float('nan')
    elif change=='clock':b['metadata'][0]['clock']='native'
    elif change=='event_order':b['metadata'][0]['event_types']=b['metadata'][0]['event_types'][::-1]
    else:b['event_indicators'][0,1,0]=.5
    with pytest.raises(ValueError):mi.robin_moment_inputs(b)


def test_public_clock_pinned_and_tamper_refused(tmp_path):
    c=load_pinned_author_contract()
    assert c['grid_hz']==200 and len(c['event_types'])==10 and not c['external_code_executed']
    p=tmp_path/'clock.json';p.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='hash changed'):load_pinned_author_contract(p)


def test_reader_accepts_public_contract_without_report_archive(monkeypatch):
    from src.data import robin_psg_experimental as r
    # An empty fixture manifest proves constructor contract resolution without
    # opening recordings or relying on archived third-party source code.
    monkeypatch.setattr(r,'official_contract',lambda:pytest.fail('Private archive used'))
    reader=r.RobinAuthorWindowDataset([],clock=CLOCK,root=Path('.'),contract=load_pinned_author_contract())
    assert len(reader)==0 and reader.contract['grid_hz']==200


def git_module():
    spec=importlib.util.spec_from_file_location('git_safety',PROJECT_ROOT/'scripts/check_git_safety.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def test_git_scan_rejects_dataset_link_and_notebook_payload(tmp_path):
    m=git_module();p=tmp_path/'payload.ipynb'
    p.write_text(json.dumps({'cells':[{'outputs':[], 'attachments':{'embedded.png':{}}}]}))
    assert m.inspect_path(tmp_path,p.name)
    (tmp_path/'link').symlink_to(p)
    assert 'symlink'in m.inspect_path(tmp_path,'link')[0]
    p.write_text(json.dumps({'cells':[{'cell_type':'code','outputs':[],'execution_count':None}]}))
    assert not m.inspect_path(tmp_path,p.name)


def test_git_scan_catches_already_tracked_private_file(tmp_path):
    import subprocess
    m=git_module();(tmp_path/'.gitignore').write_text((PROJECT_ROOT/'.gitignore').read_text())
    subprocess.run(['git','init','--quiet',str(tmp_path)],check=True)
    (tmp_path/'Data').mkdir();(tmp_path/'Data/fixture.txt').write_text('fixture')
    subprocess.run(['git','-C',str(tmp_path),'add','-f','Data/fixture.txt'],check=True)
    out=m.audit(tmp_path)
    assert out['ignore_examples_passed'] and out['tracked_files']==1
    assert any('tracked but ignored/private'in r for r in out['risky_candidates'])
