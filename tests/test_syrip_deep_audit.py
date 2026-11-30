"""The active SyRIP audit and training views fail before touching sealed media."""

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import syrip_deep_audit as audit
from src.data import syrip_release as release
from src.data.syrip_occlusion import OccludedTrain, erase, stress


@pytest.mark.parametrize('forged', ['image', 'role', 'derived_label', 'sample_id'])
def test_role_and_asset_rejected_before_file_io(monkeypatch, forged):
    row = release.released_rows('train')[0]
    row.update({forged: {'image':'images/train_infant/alias.jpg', 'role':'test',
                        'derived_label':'annotations/person_keypoints_validate_infant.json',
                        'sample_id':'reserved:alias'}[forged]})
    monkeypatch.setattr(Path, 'read_bytes', lambda _: pytest.fail('opened a rejected path'))
    with pytest.raises(ValueError, match='signed development|signed release'):
        release.read_label(row)


def test_symlink_rejected_before_payload_read(tmp_path, monkeypatch):
    target = tmp_path/'hidden.jpg'
    target.write_bytes(b'protected')
    (tmp_path/'approved.jpg').symlink_to(target)
    monkeypatch.setattr(Path, 'read_bytes', lambda _: pytest.fail('opened a redirected path'))
    with pytest.raises(ValueError, match='redirects'):
        release.verified_bytes(tmp_path,'approved.jpg','unused')


def test_training_and_audit_never_open_raw_coco(monkeypatch):
    real_read = Path.read_bytes
    files = set()
    def tracked(path):
        assert not path.name.startswith('person_keypoints_')
        assert 'validate_infant' not in path.parts
        files.add(path)
        return real_read(path)

    monkeypatch.setattr(Path,'read_bytes',tracked)
    # Use a small explicitly signed sample in the audit probe, then exercise the real loader.
    select = release.released_rows
    monkeypatch.setattr(release,'released_rows',lambda role:select(role)[:1])
    assert audit.inspect_syrip([])['read_only_signed_release']=={'train':1,'validation':1}
    assert release.ReleasedPoseView('train',480)[0]['image'].shape == (3,480,480)
    assert sum(p.suffix=='.jpg' for p in files)==2
    assert sum(p.suffix=='.txt' for p in files)==2


def test_erasure_preserves_bbox_and_visibility_contract():
    seed = np.random.default_rng(412)
    sample = {'image':torch.rand(3,64,64),'boxes':torch.tensor([[.5,.5,.8,.8]]),
              'keypoints':torch.full((1,17,3),.5),'visible_mask':torch.ones((1,17),dtype=torch.bool),
              'supervision_mask':torch.ones((1,17),dtype=torch.bool),'content_mask':torch.ones((64,64),dtype=torch.bool)}
    sample['keypoints'][...,2]=2
    changed=erase(sample,seed)
    torch.testing.assert_close(changed['boxes'],sample['boxes'])
    assert not torch.equal(changed['image'],sample['image'])
    assert torch.equal(changed['synthetically_hidden'],~changed['supervision_mask'])
    assert not changed['keypoints'][changed['synthetically_hidden']].any()
    with pytest.raises(ValueError,match='train'):
        OccludedTrain(release.ReleasedPoseView('validation',480),1,2027)
    kinds=[stress(np.zeros((60,90,3),dtype=np.uint8),mode)[1] for mode in ('stripes','ellipse_mild','ellipse_severe')]
    assert kinds[2].sum()>kinds[1].sum()
    assert not np.array_equal(kinds[0],kinds[1])


def test_legacy_bytes_cannot_open_mixed_or_reserved_raw_sources(monkeypatch):
    from src.data import syrip_yolo
    release.released_rows("train")
    monkeypatch.setattr(Path, "read_bytes", lambda _: pytest.fail("opened a raw reserved or mixed file"))
    for name in ("annotations/person_keypoints_train_infant.json",
                 "annotations/person_keypoints_validate_infant.json","images/train_infant/not-allowed.jpg"):
        with pytest.raises(ValueError,match="outside"):
            syrip_yolo.local_bytes(syrip_yolo.SOURCE/name)


def test_mini_direct_path_cannot_reach_sealed_sequence():
    from src.data.mini_pose import source_path
    with pytest.raises(ValueError,match="outside signed"):
        source_path("03/joints_3D/syn_joints_3D_00000.txt")
