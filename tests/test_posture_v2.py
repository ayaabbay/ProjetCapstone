import numpy as np
import pytest
import torch

from src.models.posture_v2 import (ANCHORS, Ensemble, Head, RobustPosture, SIZES, canonical_points, encode, geometry,
                                   lr_swap, mirror_swap)


def skeleton(side=1.):
    """Head-up body seen from above. side=+1 (supine): the person's left is on the image right."""
    xy = np.zeros((17, 2))
    xy[0] = (0, -1.6)
    for left, right, y, w in ((1, 2, -1.7, .2), (3, 4, -1.6, .5), (5, 6, -1., 1.), (7, 8, -.4, 1.3),
                              (9, 10, .1, 1.2), (11, 12, 0., .6), (13, 14, .8, .7), (15, 16, 1.5, .8)):
        xy[left], xy[right] = (.5 * w * side, y), (-.5 * w * side, y)
    xy = xy * 40 + (200, 150)
    return xy, np.ones(17, bool), np.full(17, .9)


def rotate(xy, degrees, centre=(200, 150)):
    t = np.radians(degrees)
    r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return (xy - centre) @ r.T + centre


@pytest.mark.parametrize("kind", ["canonical", "canonical_geometry", "canonical_face"])
@pytest.mark.parametrize("degrees", [37, 90, 180, 270])
def test_canonical_encoders_are_invariant_to_in_plane_rotation_translation_and_scale(kind, degrees):
    xy, seen, scores = skeleton()
    moved = rotate(xy, degrees) * 1.7 + (31, -12)
    np.testing.assert_allclose(encode(xy, seen, scores, kind=kind), encode(moved, seen, scores, kind=kind), atol=1e-5)


def test_previous_image_encoder_is_not_rotation_invariant():
    xy, seen, scores = skeleton()
    assert not np.allclose(encode(xy, seen, scores, kind="image"), encode(rotate(xy, 180), seen, scores, kind="image"))


def test_context_encoder_only_changes_the_orientation_context_under_rotation():
    xy, seen, scores = skeleton()
    a, b = encode(xy, seen, scores, kind="canonical_context"), encode(rotate(xy, 90), seen, scores, kind="canonical_context")
    np.testing.assert_allclose(a[:-2], b[:-2], atol=1e-5)
    assert not np.allclose(a[-2:], b[-2:])


def test_rotation_keeps_chirality_while_mirror_or_label_swap_reverses_it():
    xy, seen, scores = skeleton(1.)
    sign = np.sign(geometry(canonical_points(xy, seen))[0])
    assert sign == -1
    for degrees in (45, 90, 135, 180, 225, 270):
        assert np.sign(geometry(canonical_points(rotate(xy, degrees), seen))[0]) == sign
    swapped, seen2, _ = lr_swap(xy, seen, scores)
    assert np.sign(geometry(canonical_points(swapped, seen2))[0]) == -sign
    mirrored = xy.copy(); mirrored[:, 0] = -mirrored[:, 0]
    assert np.sign(geometry(canonical_points(mirrored, seen))[0]) == -sign
    # Mirror plus anatomical relabelling is a label-preserving symmetry.
    sym, seen3, _ = mirror_swap(xy, seen, scores)
    assert np.sign(geometry(canonical_points(sym, seen3))[0]) == sign


@pytest.mark.parametrize("missing", ANCHORS)
def test_any_missing_anchor_means_no_feature_vector(missing):
    xy, seen, scores = skeleton()
    seen[missing] = False
    for kind in SIZES:
        assert encode(xy, seen, scores, kind=kind) is None


def test_degenerate_torso_is_rejected():
    xy, seen, scores = skeleton()
    xy[[5, 6, 11, 12]] = xy[5]
    assert encode(xy, seen, scores, kind="canonical") is None


def biased_member(kind, winner):
    torch.manual_seed(0)
    head = Head(SIZES[kind])
    state = head.state_dict()
    state["net.5.weight"].zero_()
    state["net.5.bias"].copy_(torch.tensor([0., 0., 0.]))
    state["net.5.bias"][winner] = 10.
    return state


def test_ensemble_abstains_on_member_disagreement_and_low_confidence():
    xy, seen, scores = skeleton()
    agree = Ensemble("canonical", [biased_member("canonical", 0)] * 2, 1., .9)
    assert agree.decide(xy, seen, scores)[0] == "supine"
    disagree = Ensemble("canonical", [biased_member("canonical", 0), biased_member("canonical", 1)], 1., .5)
    label, _, reason = disagree.decide(xy, seen, scores)
    assert label is None and reason == "ensemble_or_symmetry_disagreement"
    strict = Ensemble("canonical", [biased_member("canonical", 0)], 50., .9)  # high temperature flattens
    label, _, reason = strict.decide(xy, seen, scores)
    assert label is None and reason == "low_confidence"
    seen[5] = False
    assert agree.decide(xy, seen, scores)[2] == "insufficient_keypoints"


def test_runtime_rejects_an_unpinned_checkpoint(tmp_path):
    path = tmp_path / "fake.pt"
    torch.save({"schema": RobustPosture.SCHEMA}, path)
    with pytest.raises(ValueError, match="fingerprint"):
        RobustPosture(path, "0" * 64, "y")
