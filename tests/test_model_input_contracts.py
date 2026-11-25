"""Missing model-boundary and repository-safety coverage; no learned model.

Synthetic arrays/JPEGs here are test fixtures, never dataset annotations.
Existing geometry/split/source audit tests remain the reference.
"""
import hashlib
import importlib.util
import json

import pytest
import torch
from PIL import Image

from src.data import model_inputs as mi
from src.data.common import PROJECT_ROOT, checked_path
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
