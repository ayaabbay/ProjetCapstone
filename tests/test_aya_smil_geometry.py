"""SMIL construction and provenance guard numerical fixtures."""

import numpy as np
import pytest

from scripts.aya_smil_geometry import LABELS, ModelArrays, orientation_agrees, oriented, support


@pytest.mark.parametrize("label", LABELS)
def test_orientations_are_proper_rotations(label):
    axes=np.eye(3)
    rotation=oriented(axes,label)
    np.testing.assert_allclose(rotation.T@rotation,np.eye(3))
    np.testing.assert_allclose(np.linalg.det(rotation),1.)
    assert orientation_agrees(axes,rotation,label)
    assert sum(orientation_agrees(axes,rotation,other) for other in LABELS)==1


def test_support_screen_requires_distinct_trunk_and_pelvis_contacts():
    xx,yy=np.meshgrid(np.linspace(-.1,.1,5),np.linspace(-.12,.12,5))
    vertices=np.column_stack((xx.ravel(),yy.ravel(),np.zeros(xx.size)))
    weights=np.zeros((len(vertices),24))
    weights[:13,3]=1.
    weights[13:,1]=1.
    details=support(vertices,weights)
    assert details is not None and details[0]["torso"]==13 and details[0]["pelvis"]==12
    shifted=vertices.copy()
    shifted[13:,2]=.03
    assert support(shifted,weights) is None
    shifted=vertices.copy()
    shifted[0,2]=-.01
    assert support(shifted,weights) is None


def test_pickle_rejects_objects_outside_fixed_model_schema():
    import io
    import pickle
    with pytest.raises(pickle.UnpicklingError):
        ModelArrays(io.BytesIO(b"cos\nsystem\n.")).load()
