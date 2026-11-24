"""Geometry, leakage, native EDF calibration, missingness and real loading checks."""
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from src.data.common import is_local
from src.data.phase2c_common import (OUT, letterbox, transform_points, image_tensor,
    masked_mse, validate_splits, manifest, make_loader)
from src.data.phase2c_pose import SyRIPDataset, InfAnFaceDataset
from src.data.phase2c_mini import MINIRGBDDataset, load_tpose24
from src.data.phase2c_psg import read_native_segment, native_header, RobinPSGDataset
from src.data.phase2c_air import air_dataset, normalize_video
from src.data.phase2c_prepare import provenance


@pytest.mark.parametrize("shape,size", [((40,80),(224,224)),((31,17),(96,64)),((12,12),(12,12))])
def test_letterbox_round_trip(shape,size):
    im=np.zeros((*shape,3),np.uint8)
    result,a,mask=letterbox(im,size)
    p=np.array([[0,0],[shape[1]-1,shape[0]-1],[5.2,4.3]])
    q=transform_points(p,a)
    np.testing.assert_allclose(transform_points(q,np.linalg.inv(a)),p,atol=2e-5)
    assert result.shape==(*size,3) and mask.any()
    # Geometric centre remains at the centre of the resized real content.
    centre=transform_points(np.array([[(shape[1]-1)/2,(shape[0]-1)/2]]),a)[0]
    yy,xx=np.where(mask)
    np.testing.assert_allclose(centre,[xx.mean(),yy.mean()],atol=1e-5)


def test_depth_nearest_keeps_raw_codes():
    d=np.array([[1000,2000],[3000,0]],np.uint16)
    out,_,_=letterbox(d,(7,9),nearest=True)
    assert out.dtype==np.uint16 and set(np.unique(out)) <= set(np.unique(d))


def test_absent_points_and_masked_loss():
    p=transform_points(np.array([[0.,0.],[99.,99.]]),np.eye(3),[False,True])
    assert np.isnan(p[0]).all() and np.isfinite(p[1]).all()
    target=torch.tensor(p); pred=torch.zeros_like(target,requires_grad=True)
    mask=torch.tensor([False,True])
    loss=masked_mse(pred,target,mask);loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(pred.grad).all()
    with pytest.raises(ValueError,match="No supervised"):
        masked_mse(pred,target,torch.zeros_like(mask))


def test_explicit_normalization():
    x=image_tensor(np.full((4,4,3),255,np.uint8),[.5]*3,[.5]*3)
    assert torch.all(x==1)
    with pytest.raises(ValueError): image_tensor(np.zeros((4,4,3),np.uint8),[0]*3,[0]*3)
    video=torch.ones(2,3,4,5,6)
    assert normalize_video(video,[.5]*3,[.5]*3).shape==video.shape


@pytest.mark.parametrize("key",["group_id","sha256","pixel_sha256","sample_id"])
def test_leakage_rejected(key):
    f=pd.DataFrame([dict(eligible=True,role="train",group_id="a",sha256="1",pixel_sha256="x",sample_id="a"),
                    dict(eligible=True,role="test",group_id="b",sha256="2",pixel_sha256="y",sample_id="b")])
    f.loc[1,key]=f.loc[0,key]
    with pytest.raises(ValueError,match="leakage"): validate_splits(f)


def test_youtube_time_query_not_new_group():
    assert provenance({"image_source":"https://www.youtube.com/watch?v=abc&t=20s"},"a","x")==provenance({"image_source":"youtube.com/watch?v=abc"},"b","y")


def write_edf(path):
    """Two records, three channels at 4,4,2 Hz; exact digital/physical fixture."""
    fields=[("label",16,["Thorax","Abdomen","Slow"]), ("transducer",80,[""]*3),
            ("unit",8,["uV","u","m"]), ("physical_min",8,[-100,-100,-100]),
            ("physical_max",8,[100,100,100]),("digital_min",8,[-1000]*3),
            ("digital_max",8,[1000]*3),("prefilter",80,[""]*3),
            ("samples",8,[4,4,2]),("reserved",32,[""]*3)]
    base=b"".join(str(v).ljust(n).encode() for v,n in [(0,8),("",80),("",80),("01.01.23",8),("00.00.00",8),(1024,8),("",44),(2,8),(1,8),(3,4)])
    header=b"".join(str(v).ljust(n).encode() for _,n,vals in fields for v in vals)
    with path.open("wb") as stream:
        stream.write(base+header)
        for rec in range(2):
            for c,spr in enumerate([4,4,2]):
                stream.write(np.arange(rec*spr,(rec+1)*spr,dtype="<i2").tobytes())


def test_native_edf_calibration_and_record_boundary(tmp_path):
    p=tmp_path/"fixture.edf";write_edf(p)
    sample=read_native_segment(p,start_s=.5,duration_s=1.)
    np.testing.assert_allclose(sample["signal"][0],[.2,.3,.4,.5],atol=1e-5)
    assert sample["units"]==["uV","u"] and sample["sfreq_hz"]==4
    assert native_header(p)["size_matches"]
    with pytest.raises(ValueError,match="one native"):read_native_segment(p,["Thorax","Slow"],0,1)
    with pytest.raises(ValueError,match="out-of-range"):read_native_segment(p,start_s=1.5,duration_s=1)
    with pytest.raises(ValueError,match="sample grid"):read_native_segment(p,start_s=.1,duration_s=1)


def test_missing_channel_is_not_zero(tmp_path):
    p=tmp_path/"fixture.edf";write_edf(p)
    sample=read_native_segment(p,["Thorax","Absent"],0,1)
    assert torch.isnan(sample["signal"][1]).all() and not sample["signal_mask"][1].any()
    with pytest.raises(ValueError):read_native_segment(p,["Absent"],0,1)


def test_psg_supervised_events_blocked():
    with pytest.raises(ValueError,match="BLOCKED"): RobinPSGDataset(supervised_events=True)


@pytest.mark.parametrize("name",["air400","syrip","mini_rgbd","infanface","robin_psg"])
def test_actual_partitions(name):
    assert validate_splits(manifest(name))


def test_joint_mini_syrip_partition_is_consistent():
    f=pd.read_csv(OUT/"joint_pose_partition_audit.csv",keep_default_na=False)
    assert validate_splits(f)
    for _,g in f[f.provenance_id.str.startswith("MINI:")].groupby("provenance_id"):
        assert g.role.nunique()==1


@pytest.mark.parametrize("cls,shape,n",[(SyRIPDataset,(2,3,64,64),17),
                                       (InfAnFaceDataset,(2,3,64,64),68),
                                       (MINIRGBDDataset,(2,3,64,64),25)])
def test_real_pose_batches(cls,shape,n):
    ds=cls(size=(64,64),verify_hashes=True,**({"require_pose":False} if cls is MINIRGBDDataset else {}))
    b=next(iter(make_loader(ds)))
    assert b["image"].shape==shape and b["keypoints"].shape==(2,n,2)
    assert torch.isfinite(b["image"]).all()
    assert torch.isfinite(b["keypoints"][b["loss_mask"]]).all()
    assert isinstance(b["metadata"],list)
    if cls is SyRIPDataset:
        assert torch.isnan(b["keypoints"][~b["loss_mask"]]).all()
        assert (b["loss_mask"]==(b["visibility"]>0)).all()
    if cls is MINIRGBDDataset:
        assert b["depth"].dtype==torch.int32 and b["depth"].shape==(2,64,64)
        for index, row in enumerate(b["metadata"]):
            if not row["joints_2Ddep"] or not is_local(ds.root / row["joints_2Ddep"]):
                assert not b["loss_mask"][index].any() and torch.isnan(b["keypoints"][index]).all()
            else:
                assert b["loss_mask"][index].any()


def test_real_psg_batch_no_false_negative_labels():
    ds=RobinPSGDataset(duration_s=2,stride_s=10)
    b=next(iter(make_loader(ds)))
    assert b["signal"].shape==(2,2,1000)
    assert b["signal_mask"].all() and not b["event_mask"].any()
    assert torch.isnan(b["event_target"]).all()
    assert b["metadata"][0]["alignment_verified"] is False


def test_tpose_separate_schema(tmp_path):
    # Synthetic fixture only: unavailable original T-poses are not opened.
    p=tmp_path/"tpose.txt"
    np.savetxt(p,np.c_[np.ones((24,3)),np.arange(24)])
    t=load_tpose24(p)
    assert t.shape==(24,4)
    from src.data.mini_rgbd_loader import load_joints
    with pytest.raises(ValueError,match="25 lignes"):load_joints(p)


def test_real_air_batch_unchanged_convention():
    ds=air_dataset(role="test",image_size=(32,32),window_s=2)
    from src.data.air400_dataset import make_dataloader
    b=next(iter(make_dataloader(ds,batch_size=2)))
    assert b["video"].shape==(2,3,20,32,32) and b["respiration"].shape==(2,20)
    assert ds.alignment=="official_clip_linear"


def test_seeded_loader_reproducible():
    ds=SyRIPDataset(size=(32,32))
    a=next(iter(make_loader(ds,shuffle=True,seed=42)))
    b=next(iter(make_loader(ds,shuffle=True,seed=42)))
    assert [r["sample_id"] for r in a["metadata"]]==[r["sample_id"] for r in b["metadata"]]
    assert torch.equal(a["image"],b["image"])


def test_source_disappears_after_manifest(monkeypatch):
    import src.data.phase2c_common as common
    ds=SyRIPDataset(size=(32,32))
    def missing(path): raise FileNotFoundError("dataless guard")
    monkeypatch.setattr(common,"require_local",missing)
    with pytest.raises(FileNotFoundError,match="dataless guard"): ds[0]


def test_no_original_split_membership_changed():
    f=manifest("infanface")
    assert f.original_split.value_counts().to_dict()=={"infanface-train":210,"infanface-test":200}
    assert not (f[f.original_split.eq("infanface-test")].role!="test").any()
    s=manifest("syrip_original_reference")
    assert s.original_split.value_counts().to_dict()=={"train_pre_infant":4057,"train_infant":1200,"validate_infant":100}
    assert len(manifest("syrip_unannotated"))==300


def test_mini_unavailable_pose_never_supervised():
    f=manifest("mini_rgbd")
    assert len(MINIRGBDDataset())==int(f.eligible.sum())
    assert not f.eligible.any()  # current local snapshot, no download authorized
    assert len(MINIRGBDDataset(require_pose=False))==int(f.eligible_rgb_depth.sum())


def test_complete_multimodal_fixture_and_join_guard(tmp_path):
    # Generated test fixture, never used as a replacement dataset annotation.
    im=np.zeros((20,40,3),np.uint8)
    depth=np.full((20,40),1234,np.uint16)
    cv2.imwrite(str(tmp_path/"syn_00001.png"),im)
    cv2.imwrite(str(tmp_path/"syn_00001_depth.png"),depth)
    p=np.c_[np.full(25,10.),np.full(25,5.),np.full(25,1000.),np.arange(25)]
    for key in ["2d","3d"]: np.savetxt(tmp_path/f"{key}_00001.txt",p)
    f=pd.DataFrame([dict(eligible=True,role="train",group_id="MINI:fixture",sample_id="fixture:1",
                         frame_id="00001",rgb="syn_00001.png",depth="syn_00001_depth.png",
                         joints_2Ddep="2d_00001.txt",joints_3D="3d_00001.txt")])
    ds=MINIRGBDDataset(frame=f,root=tmp_path,size=(40,40))
    sample=ds[0]
    assert sample["keypoints"].shape==(25,2) and sample["loss_mask"].all()
    np.testing.assert_allclose(sample["joints_3d_raw"].numpy(),p[:,:3])
    assert set(torch.unique(sample["depth"]).tolist())=={0,1234}
    f.loc[0,"depth"]="syn_00002_depth.png"
    with pytest.raises(ValueError,match="identifiers"):MINIRGBDDataset(frame=f,root=tmp_path)
