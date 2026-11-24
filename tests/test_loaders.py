import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import pytest

from src.data.air400_loader import load_respiration,load_via_csv,load_via_json,subject_provenance,label_peak_indices
from src.data.audit import inspect_file,inspect_video
from src.data.common import checked_path,data_root,output_dir,read_image,is_local,sha256,DataNotLocalError
from src.data.infanface_loader import landmarks,load_labels
from src.data.mini_rgbd_loader import load_joints,sequence_manifest
from src.data.neonatal_psg_loader import load_annotations,read_edf_header,read_segment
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


def test_hdf5_no_sampling_rate_is_invented(tmp_path):
    path=tmp_path/"1.hdf5"
    with h5py.File(path,"w") as handle:
        handle["respiration"]=np.arange(5.)
        handle["filename"]=np.bytes_("1.mp4")
    result=load_respiration(path)
    assert result["filename"]=="1.mp4"
    assert result["sampling_rate_hz"] is None
    assert result["signal"].shape==(5,)


def test_hdf5_rejects_nonfinite_targets(tmp_path):
    path=tmp_path/"bad.h5"
    with h5py.File(path,"w") as handle:
        handle["respiration"]=[np.nan,0.]
    with pytest.raises(ValueError):
        load_respiration(path)


def test_via_export_comment_header_is_not_a_data_header(tmp_path):
    path=tmp_path/"export.csv"
    path.write_text('# Export\n# CSV_HEADER=...\n"id","[""1.mp4""]",1.5,2.5,"{}"\n')
    frame=load_via_csv(path)
    assert len(frame)==1
    assert frame.iloc[0]["video"]=="1.mp4"
    assert frame.iloc[0]["start_s"]==1.5


def test_via_json_resolves_view_file_ids(tmp_path):
    path=tmp_path/"via.json"
    path.write_text(json.dumps({"file":{"5":{"fname":"x.mp4"}},"view":{"1":{"fid_list":["5"]}},
                               "metadata":{"x":{"vid":"1","z":[0.,1.],"av":{}}}}))
    assert load_via_json(path).iloc[0]["video"]=="x.mp4"


def test_shared_via_subject_hints_do_not_become_independent_subjects(tmp_path):
    for folder,project in [("S01","S013_1"),("S02","S013_2"),("S03","S08_1")]:
        source=tmp_path/"AIR_400"/folder
        source.mkdir(parents=True)
        (source/"via.json").write_text(json.dumps({"project":{"pname":project}}))
    result=subject_provenance(tmp_path).set_index("subject_folder")
    assert result.loc["S01","conservative_group_id"]==result.loc["S02","conservative_group_id"]
    assert result.loc["S01","conservative_group_id"]!=result.loc["S03","conservative_group_id"]
    assert not result["subject_identity_verified"].any()


def test_label_peak_review_does_not_invent_peaks_for_constant_targets():
    assert label_peak_indices([0,0,0]).size==0
    assert label_peak_indices([0,.1,.2,.1,0]).tolist()==[2]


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


def test_mixed_edf_frequencies_are_not_resampled_implicitly(tmp_path,monkeypatch):
    import src.data.neonatal_psg_loader as loader
    path=tmp_path/"x.edf"
    path.write_bytes(b"fixture")
    monkeypatch.setattr(loader,"read_edf_header",lambda _: {"channels":[{"label":"Thorax","native_sfreq_hz":50},{"label":"Nasal Pressure","native_sfreq_hz":200}]})
    with pytest.raises(ValueError,match="Fréquences natives différentes"):
        loader.read_segment(path,channels=["Thorax","Nasal Pressure"])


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


def test_infanface_landmarks_nonfinite_rejected():
    row={f"gt-{axis}{i}":1. for i in range(68) for axis in ("x","y")}
    assert landmarks(row).shape==(68,2)
    row["gt-x0"]=np.nan
    with pytest.raises(ValueError):
        landmarks(row)


def minimal_edf(path):
    def field(value,width):
        return str(value).encode("ascii").ljust(width,b" ")
    fixed=b"".join(field(v,w) for v,w in [(0,8),("anonymous",80),("record",80),("01.01.23",8),("00.00.00",8),
                                         (512,8),("",44),(1,8),(1,8),(1,4)])
    channel=b"".join(field(v,w) for v,w in [("Thorax",16),("",80),("mV",8),(-1,8),(1,8),(-32768,8),(32767,8),("",80),(4,8),("",32)])
    path.write_bytes(fixed+channel+np.array([0,1,-1,0],dtype="<i2").tobytes())


def test_edf_native_rate_and_length(tmp_path):
    path=tmp_path/"x.edf"
    minimal_edf(path)
    result=read_edf_header(path)
    assert result["duration_s"]==1
    assert result["size_matches"]
    assert result["channels"][0]["native_sfreq_hz"]==4
    path.write_bytes(path.read_bytes()[:-2])
    assert not read_edf_header(path)["size_matches"]


def test_psg_annotations_use_edf_origin_without_arbitrary_shift(tmp_path):
    path=tmp_path/"events.txt"
    path.write_text("timestamp\ttype\tduration\n2023-01-01T00:00:00.5\tAPNEA-CENTRAL\t0.25\n2023-01-01T00:00:02\tDESAT\t1\n")
    result=load_annotations(path,{"start":"2023-01-01T00:00:00","duration_s":1})
    assert result["onset_s"].tolist()==[.5,2]
    assert result["within_edf"].tolist()==[True,False]


def test_psg_negative_duration_rejected(tmp_path):
    path=tmp_path/"events.txt"
    path.write_text("timestamp\ttype\tduration\n2023-01-01T00:00:00\tDESAT\t-1\n")
    with pytest.raises(ValueError):
        load_annotations(path)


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
@pytest.mark.parametrize("dataset",["AIR_400","MINI-RGBD_web","syrip","infanface-public","neonatal_robin_polysomnography"])
def test_real_loaders(dataset):
    try:
        root=data_root()
    except FileNotFoundError:
        pytest.skip("Dossier Data absent")
    if not (root/dataset).is_dir():
        pytest.skip("Dataset absent : "+dataset)
    if dataset=="AIR_400":
        assert load_respiration(root/"AIR_400/S01/out/1.hdf5")["signal"].size>0
    elif dataset=="MINI-RGBD_web":
        path=next((p for p in (root/dataset/"01/joints_3D").glob("*.txt") if is_local(p)),None)
        if path is None:
            pytest.skip("Aucune annotation MINI 3D locale dans 01")
        assert load_joints(path).shape==(25,4)
    elif dataset=="syrip":
        coco=load_coco(root/"syrip/annotations/person_keypoints_train_infant.json")
        assert keypoints(coco["annotations"][0]).shape==(17,3)
    elif dataset=="infanface-public":
        assert landmarks(load_labels(root).iloc[0]).shape==(68,2)
    else:
        segment=read_segment(root/"neonatal_robin_polysomnography/signals001.edf",channels=["Thorax"],duration_s=1.)
        assert segment["data"].shape[0]==1 and np.isfinite(segment["data"]).all()
