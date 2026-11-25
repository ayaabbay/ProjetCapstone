
import cv2
import numpy as np
import pandas as pd
import pytest

from src.data.audit import inspect_file
from src.data.common import checked_path,data_root,output_dir,read_image,is_local,sha256,DataNotLocalError
from src.data.mini_rgbd_loader import load_joints,sequence_manifest
from src.data.preparation import assert_group_disjoint
from src.data.syrip_loader import infer_group,keypoints,load_annotations as load_coco


def test_outputs_cannot_overlap_source(tmp_path):
    source=tmp_path/"Data"
    source.mkdir()
    for path in (source,source/"reports",tmp_path):
        with pytest.raises(ValueError):
            output_dir(path,source)
    assert output_dir(tmp_path/"reports",source).is_dir()


def test_annotation_paths_cannot_escape(tmp_path):
    with pytest.raises(ValueError):
        checked_path(tmp_path,"../private.txt")


def test_configurable_data_root(tmp_path,monkeypatch):
    monkeypatch.setenv("NANNYCARE_DATA_ROOT",str(tmp_path))
    assert data_root()==tmp_path


def test_mini_joints_ids_and_shape(tmp_path):
    path=tmp_path/"joints.txt"
    joints=np.column_stack([np.zeros((25,3)),np.arange(25)])
    np.savetxt(path,joints)
    assert load_joints(path).shape==(25,4)
    joints[0,3]=1
    np.savetxt(path,joints)
    with pytest.raises(ValueError):
        load_joints(path)


def test_tpose_24_and_sequence_25_remain_distinct(tmp_path):
    folder=tmp_path/"MINI-RGBD_web/01/tpose"
    folder.mkdir(parents=True)
    path=folder/"syn_joints_2Ddep_tpose.txt"
    np.savetxt(path,np.column_stack([np.zeros((24,3)),np.arange(24)]))
    assert load_joints(path,schema="tpose").shape==(24,4)
    assert inspect_file(path)["numeric_values"]==96
    with pytest.raises(ValueError):
        load_joints(path,schema="sequence")


def test_mini_frame_join_keeps_missing_modalities(tmp_path):
    source=tmp_path/"MINI-RGBD_web/01"
    for modality,filename in [("rgb","syn_00000.png"),("depth","syn_00001_depth.png")]:
        folder=source/modality
        folder.mkdir(parents=True)
        (folder/filename).write_bytes(b"placeholder")
    frame=sequence_manifest(tmp_path)
    assert list(frame["frame_id"])==["00000","00001"]
    assert not frame["rgb_depth_pose_complete"].any()


def test_coco_missing_face_points_stay_masked():
    annotation={"keypoints":[0.,0.,0.]*17}
    points=keypoints(annotation)
    assert not (points[:,2]>0).any()
    annotation["keypoints"][2]=3
    with pytest.raises(ValueError):
        keypoints(annotation)


def test_syrip_mini_provenance_cross_dataset_group():
    assert infer_group({"image_source":"MINI_dataset","original_file_name":"08/syn_00500.png","file_name":"train100.jpg"})=="MINI:08"


def test_known_group_cannot_cross_partitions():
    frame=pd.DataFrame({"group_id":["MINI:01","MINI:01"],"split_role":["train","test"]})
    with pytest.raises(ValueError):
        assert_group_disjoint(frame)


def test_official_splits_disjoint_for_known_groups():
    assert assert_group_disjoint(pd.DataFrame({"group_id":["MINI:01","MINI:02"],"split_role":["train","test"]}))


def test_depth_preserves_16bit_and_corrupt_image_detected(tmp_path):
    path=tmp_path/"depth.png"
    cv2.imwrite(str(path),np.array([[900,1000]],dtype=np.uint16))
    assert read_image(path,unchanged=True).dtype==np.uint16
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        inspect_file(path)


def test_dataless_file_is_not_opened():
    from types import SimpleNamespace
    placeholder=SimpleNamespace(is_file=lambda:True,stat=lambda:SimpleNamespace(st_flags=0x40000000))
    assert not is_local(placeholder)
    with pytest.raises(DataNotLocalError):
        sha256(placeholder)


@pytest.mark.integration
@pytest.mark.parametrize("dataset",["MINI-RGBD_web","syrip"])
def test_real_loaders(dataset):
    try:
        root=data_root()
    except FileNotFoundError:
        pytest.skip("Dossier Data absent")
    if not (root/dataset).is_dir():
        pytest.skip("Dataset absent : "+dataset)
    if dataset=="MINI-RGBD_web":
        path=next((p for p in (root/dataset/"01/joints_3D").glob("*.txt") if is_local(p)),None)
        if path is None:
            pytest.skip("Aucune annotation MINI 3D locale dans 01")
        assert load_joints(path).shape==(25,4)
    elif dataset=="syrip":
        coco=load_coco(root/"syrip/annotations/person_keypoints_train_infant.json")
        assert keypoints(coco["annotations"][0]).shape==(17,3)
