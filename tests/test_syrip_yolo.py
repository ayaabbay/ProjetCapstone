"""Phase4A contracts; no model or test pixels. Artificial cases are fixtures."""
from pathlib import Path
import sys
import json
from collections import defaultdict,Counter
import numpy as np
import pytest

from src.data.syrip_yolo import (OUT,ROOT,SOURCE,FLIP17,local_bytes,csv_rows,sha,clip_box,
                         normalize,decode_label,letterbox,flip_normalized,PreparedDataset,batch_loader)

LOCAL_VIEW=OUT/'view_manifest.csv'
local_view=pytest.mark.skipif(not LOCAL_VIEW.is_file(),reason='Private prepared view is not distributed')


def artificial_points():
    return [float(c)for j in range(17)for c in [10+j,20+j,[0,1,2][j%3]]]


@pytest.mark.parametrize('box,expected',[
    ([-5,-10,115,90],[0,0,100,80]),([10,20,30,40],[10,20,40,60]),
    ([-100,0,110,80],[0,0,10,80])])
def test_clip_intersection(box,expected):assert clip_box(box,100,80)==expected


@pytest.mark.parametrize('box',[[0,0,0,1],[101,2,3,4],[0,0,-1,2],[float('nan'),1,2,3]])
def test_invalid_boxes_not_silently_repaired(box):
    with pytest.raises(ValueError):clip_box(box,100,80)


def test_visibility_and_normalization_do_not_invent_points():
    a=np.array(normalize([-1,-1,99,79],artificial_points(),100,80))
    k=a[5:].reshape(17,3);source=np.array(artificial_points()).reshape(17,3)
    np.testing.assert_array_equal(k[:,2],source[:,2])
    np.testing.assert_allclose(k[k[:,2]>0,:2]*[100,80],source[source[:,2]>0,:2])
    assert (k[k[:,2]==0,:2]==0).all()
    np.testing.assert_allclose(decode_label(' '.join(map(str,a))),a)


def test_labeled_out_of_bounds_rejected_but_missing_not_supervised():
    p=artificial_points();p[3]=101
    with pytest.raises(ValueError):normalize([0,0,50,50],p,100,80)
    p=artificial_points();p[0]=-100
    assert normalize([0,0,50,50],p,100,80)[5:8]==[0,0,0]


@pytest.mark.parametrize('shape',[(100,160),(161,97),(31,173)])
def test_geometry_inverse_and_padding(shape):
    h,w=shape;im=np.zeros((h,w,3),dtype=np.uint8)
    p=[c for _ in range(17)for c in [w/2,h/2,2]]
    label=np.array(normalize([0,0,w,h],p,w,h))
    img,b,k,mask,A=letterbox(im,label,320)
    assert img.shape==(320,320,3)and mask.shape==(320,320)
    assert (img[~mask]==114).all()
    original=np.c_[k[:,:2]*320,np.ones(17)]@np.linalg.inv(A).T
    np.testing.assert_allclose(original[:,:2],np.array(p).reshape(17,3)[:,:2],atol=1e-9)
    np.testing.assert_allclose((b[:2]*320-A[:2,2])/A[0,0],[w/2,h/2])
    np.testing.assert_allclose(b[2:]*320/A[0,0],[w,h])


def test_double_flip_preserves_labels_and_masks():
    label=np.array(normalize([1,2,50,60],artificial_points(),100,80))
    b,k=label[1:5],label[5:].reshape(17,3)
    bb,kk=flip_normalized(*flip_normalized(b,k))
    np.testing.assert_allclose(bb,b);np.testing.assert_allclose(kk,k)
    assert sorted(FLIP17)==list(range(17))


def test_missing_files_and_dataless_are_never_opened(tmp_path,monkeypatch):
    p=tmp_path/'missing.jpg'
    with pytest.raises(OSError):local_bytes(p)
    p.write_bytes(b'fixture')
    real_stat=Path.stat
    def fake_stat(path,*args,**kwargs):
        if path==p:return type('Stat',(),{'st_flags':0x40000000,'st_mode':0o100644})()
        return real_stat(path,*args,**kwargs)
    monkeypatch.setattr(Path,'stat',fake_stat)
    with pytest.raises(OSError,match='no hydration'):local_bytes(p)


@local_view
@pytest.mark.integration
def test_every_label_matches_its_source_including_closed_test_metadata():
    rows=csv_rows(OUT/'view_manifest.csv');cache={}
    for r in rows:
        if r['status']!='included':continue
        path=SOURCE/r['annotation_file']
        if str(path)not in cache:
            assert sha(path)==r['annotation_sha256']
            d=json.loads(local_bytes(path));cache[str(path)]={int(a['id']):a for a in d['annotations']}
        a=cache[str(path)][int(float(r['annotation_id']))]
        expected=normalize(a['bbox'],a['keypoints'],int(r['width']),int(r['height']))
        actual=decode_label(local_bytes(OUT/r['label_path']).decode())
        np.testing.assert_allclose(actual,expected,atol=6e-11,rtol=0)
        assert sha(OUT/r['label_path'])==r['label_sha256']
        link=OUT/r['view_image'];assert link.is_symlink()and link.resolve()==path.parents[1]/r['image']


@local_view
@pytest.mark.integration
def test_original_roles_and_known_leaks():
    original={r['sample_id']:r for r in csv_rows(ROOT/'reports/phase2d/v3/syrip_manifest.csv')}
    rr=csv_rows(OUT/'view_manifest.csv');sets=defaultdict(set)
    for r in rr:
        old=original[r['sample_id']];assert old['eligible']=='True'and old['pool']=='infant'
        assert (r['role'],r['group_id'])==(old['role'],old['group_id'])
        for col in ['sample_id','group_id','source_sha256','pixel_sha256']:
            if r[col]:sets[(col,r[col])].add(r['role'])
    assert all(len(s)==1 for s in sets.values())
    mini=csv_rows(ROOT/'reports/phase2d/v3/mini_rgbd_validated_manifest.csv')
    for r in mini:
        if ('group_id',r['group_id'])in sets:assert sets[('group_id',r['group_id'])]=={r['role']}


@local_view
@pytest.mark.integration
def test_test_pixels_sealed_and_no_download_directives():
    with pytest.raises(ValueError,match='sealed'):PreparedDataset(role='test')
    assert not any(r['role']=='test'for r in csv_rows(OUT/'image_reads.csv'))
    for p in (OUT/'yolo_view').glob('*.yaml'):
        s=p.read_text();assert '\ndownload:'not in s and '\ntest:'not in s


@local_view
@pytest.mark.integration
def test_real_batches_and_loading_reproducibility():
    import torch
    picks=[r['sample_id']for r in csv_rows(OUT/'overfit4_manifest.csv')]
    ds=PreparedDataset(sample_ids=picks);assert len(ds)==4
    aa=list(batch_loader(ds,seed=2026,shuffle=True));bb=list(batch_loader(ds,seed=2026,shuffle=True))
    for a,b in zip(aa,bb):
        assert a['image'].shape==(2,3,320,320)
        assert a['boxes'].shape==(2,1,4)and a['keypoints'].shape==(2,1,17,3)
        assert torch.equal(a['supervision_mask'],a['keypoints'][...,2]>0)
        assert torch.equal(a['visible_mask'],a['keypoints'][...,2]==2)
        for k in ['image','boxes','keypoints','content_mask','affine']:assert torch.equal(a[k],b[k])
    v=next(iter(batch_loader(PreparedDataset('validation'),batch_size=2)))
    assert v['image'].shape==(2,3,320,320)


@local_view
@pytest.mark.integration
def test_overfit_four_train_only_distinct_groups_cohorts():
    rows=csv_rows(OUT/'overfit4_manifest.csv')
    assert len(rows)==4 and len({r['group_id']for r in rows})==4
    assert {r['role']for r in rows}=={'train'}
    assert Counter(r['cohort']for r in rows)=={'real':4}


@local_view
@pytest.mark.integration
def test_real_pilot_views_and_synthetic_scope():
    assert len(PreparedDataset('train'))==143 and len(PreparedDataset('validation'))==42
    for r in csv_rows(OUT/'view_manifest.csv'):
        if r['cohort']=='synthetic':assert r['pilot_eligible']=='False'
        if r['role']=='test':assert r['usage_scope']=='test_sealed'
    assert len((OUT/'yolo_view/train_real.txt').read_text().splitlines())==143
    s=(OUT/'yolo_view/pilot_real_validation.yaml').read_text()
    assert 'train: train_real.txt'in s and 'val: validation_real.txt'in s


@local_view
@pytest.mark.integration
def test_freeze_and_strategy_comparison_before_test_export():
    policy=json.loads(local_bytes(OUT/'annotation_policy.json'))
    assert policy['decision_input_role']=='train_only'
    assert policy['decision_input_sha256']==sha(OUT/'train_strategy_comparison.csv')
    assert {r['role']for r in csv_rows(OUT/'train_strategy_comparison.csv')}=={'train'}
    audit=csv_rows(OUT/'bbox_strategy_audit.csv')
    assert len(audit)==2760 and sum(r['clipped']=='True'for r in audit)==234


@local_view
@pytest.mark.integration
def test_environment_proposal_complete_metadata_only():
    data=json.loads(local_bytes(OUT/'environment_metadata.json'))
    assert data['all_edges_satisfied']and not data['wheel_binaries_requested']
    assert all(e['satisfied']for e in data['dependency_edges'])
    assert all(p['wheel']['digests']['sha256']for p in data['packages'])
    c=json.loads(local_bytes(OUT/'checkpoint_metadata.json'));assert not c['binary_requested']
