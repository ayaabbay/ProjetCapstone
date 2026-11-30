"""Tests for the external posture port and the closed development replay."""

import numpy as np
import pytest
import torch

from scripts.posture_model_comparison import metrics, transferred_head
from scripts.syrip_external_posture import archived_poses
from src.data.syrip_release import released_rows
from src.models.external_posture import CHECKPOINT, CHECKPOINT_ROOT, ExternalProbe, ORIGINAL_CLASSES, SHA256, encode
from src.models.posture import PostureStabilizer


def fixture_points():
    index = np.arange(17)
    return np.column_stack((40+5.*index, 20+3.*index)), np.ones(17,dtype=bool)


def test_faithful_normalization_order_and_translation():
    xy, seen = fixture_points()
    seen[7] = False
    zero_filled = np.where(seen[5:,None],xy[5:],0.)
    legacy = zero_filled/np.ptp(zero_filled,axis=0)-.5
    np.testing.assert_allclose(encode(xy,seen).reshape(12,2), legacy, atol=1e-7)
    shift = np.array([17.,29.])
    assert not np.allclose(encode(xy,seen),encode(xy+shift,seen))
    np.testing.assert_allclose(encode(xy,seen,mode="centered"),encode(xy+shift,seen,mode="centered"),atol=1e-7)
    seen[5] = False
    assert encode(xy,seen,guard=True) is None
    assert encode(np.zeros((17,2)),np.ones(17,bool)) is None


@pytest.mark.integration
def test_published_weights_and_compatible_transfer_head():
    if not (CHECKPOINT_ROOT/CHECKPOINT).is_file():
        pytest.skip("Official optional checkpoint has not been acquired")
    probe = ExternalProbe()
    assert probe.provenance["sha256"]==SHA256 and probe.provenance["parameters"]==12980
    xy,seen = fixture_points()
    p = probe.probabilities(encode(xy,seen))
    assert ORIGINAL_CLASSES==("supine","prone","sitting","standing")
    assert p.shape==(1,4)
    np.testing.assert_allclose(p.sum(axis=1),1.,atol=2*np.finfo(np.float32).eps,rtol=0)
    transferred = transferred_head(True).eval()
    torch.testing.assert_close(probe.model.fc_layer[:11].state_dict(),transferred.fc_layer[:11].state_dict())
    assert transferred(torch.zeros(1,24)).shape==(1,3)


def test_wrong_weight_hash_is_rejected_before_deserialization(monkeypatch):
    from src.models import external_posture
    def refuse(*args):
        raise ValueError("Unexpected blob SHA-256")
    monkeypatch.setattr(external_posture, "verified_bytes", refuse)
    monkeypatch.setattr(torch, "load", lambda *a,**k: pytest.fail("unverified checkpoint deserialized"))
    with pytest.raises(ValueError,match="SHA-256"):
        external_posture.load_original()


def test_temporal_posture_drops_state_on_uncertainty_gaps_and_subject_change():
    model = PostureStabilizer(persistence=.3,max_gap=.25)
    take = lambda t,subject,label,confidence=.95: model.update(t,subject,(label,confidence),
                                                            observed_fraction=.8,adequate=True)
    assert take(0.,"a","supine")["posture"]=="unknown"
    assert take(.2,"a","supine")["posture"]=="unknown"
    result = take(.4,"a","supine")
    assert result["posture"]=="supine" and result["posture_duration"]==pytest.approx(.4)
    assert result["posture_events"][0]["type"]=="posture_observed"
    assert take(.5,"a","lateral")["posture"]=="unknown"
    assert take(.68,"a","lateral")["posture"]=="unknown"
    changed = take(.83,"a","lateral")
    assert changed["posture"]=="lateral" and changed["posture_events"][0]["type"]=="posture_changed"
    assert take(.85,"a","sitting")["posture"]=="unknown"
    assert take(.9,"b","lateral")["posture"]=="unknown"
    assert take(1.8,"b","lateral")["posture"]=="unknown"
    assert take(1.9,"b","lateral",.4)["posture_quality"]["reason"]=="low_evidence"


def test_evaluation_counts_abstention_and_unknown_separately():
    out = metrics([0,1,2,3],[0,3,2,3],[1.,2.,3.,4.])
    assert out["coverage"]==.5 and out["accuracy"]==.75
    assert out["confusion"][1]==[0,0,0,1]
    assert out["macro_f1_targets"]==pytest.approx(2/3)


@pytest.mark.integration
def test_signed_replay_rejects_a_cohort_substitution():
    from scripts.mini_pose_train import read_json
    from src.models.operational_pose import CONFIG

    validation = released_rows("validation")
    policy = read_json(CONFIG)
    assert len(archived_poses(validation,policy))==40
    wrong = validation[:-1]+[released_rows("train")[0]]
    with pytest.raises(ValueError,match="signed development cohort"):
        archived_poses(wrong,policy)


def test_masked_features_distinguish_missing_from_observed_zero_and_preserve_anchors():
    from scripts.posture_model_comparison import masked_dropout
    from src.models.external_posture import TORSO, encode_masked

    xy, seen = fixture_points()
    xy[5:7] = [[40,40],[60,40]]
    xy[11:13] = [[40,80],[60,80]]
    seen[7] = False
    original = encode_masked(xy,seen)
    assert len(original)==36 and original[24+2]==0
    np.testing.assert_allclose(original,encode_masked(xy+100,seen))
    source = torch.tensor(np.stack([original]*32))
    modified = masked_dropout(source,torch.Generator().manual_seed(4))
    assert torch.equal(modified[:,[24+i for i in TORSO]],source[:,[24+i for i in TORSO]])
    assert (modified[:,24:].sum(1)>=8).all()
    assert not torch.equal(modified,source)
    seen[5] = False
    assert encode_masked(xy,seen) is None


def test_review_eligibility_without_writing_annotations():
    from scripts.posture_annotation import ReviewQueue
    pending = {"reviewer":"Alix","status":"pending_second_review"}
    assert ReviewQueue.allowed(None,"first","Alix")
    assert not ReviewQueue.allowed(pending,"second","ALIX")
    assert ReviewQueue.allowed(pending,"second","Noa")
    assert not ReviewQueue.allowed(pending,"first","Noa")
    assert not ReviewQueue.allowed({"status":"disagreement"},"metadata","Noa")
