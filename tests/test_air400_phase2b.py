"""Contrats de la baseline : échantillonnage, isolation des groupes, apprentissage et métriques."""
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from src.data.air400_dataset import AIR400WindowDataset, PROVENANCE_GROUPS
from src.data.air400_phase2a_prepare import decode_video
from src.data.common import PROJECT_ROOT, sha256, DataNotLocalError
from src.experiments.air400_phase2b.data import extract_clip, validate_fold, indices_for_groups, fixed_grid_frame
from src.experiments.air400_phase2b.metrics import signal_metrics, per_clip_metrics, group_metrics, macro_summary
from src.experiments.air400_phase2b.model import TemporalBaseline, compress_video, compress_grid, seed_everything
from src.experiments.air400_phase2b.protocol import configuration, load_protocol, BASE
from src.experiments.air400_phase2b.train import normalize_from_train, update, validation_score


@pytest.fixture
def local_video(tmp_path):
    folder = tmp_path/"S01"
    (folder/"out").mkdir(parents=True)
    path = folder/"1.mp4"
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),15.,(64,48))
    assert writer.isOpened()
    rng = np.random.default_rng(2)
    for i in range(60):writer.write(rng.integers(0,256,size=(48,64,3),dtype=np.uint8))
    writer.release()
    label = folder/"out/1.hdf5"
    with h5py.File(label,"w") as h:
        h["filename"] = np.bytes_("1.mp4")
        h["respiration"] = np.sin(np.linspace(0,10,40))*.1+.1
    row = {"video":"S01/1.mp4","label":"S01/out/1.hdf5","signal_samples":40,
           "group_id":PROVENANCE_GROUPS["S01"],"eligible_exploration":True,
           "video_sha256":sha256(path),"label_sha256":sha256(label),**decode_video(path)}
    cfg = configuration() | {"window_s":2.,"stride_s":2.}
    return tmp_path,row,cfg


def test_streaming_matches_phase2a_reader(local_video):
    root,row,cfg = local_video
    extracted = extract_clip(row,root,cfg)
    reference = AIR400WindowDataset([row],root,alignment="official_clip_linear",window_s=2.,stride_s=2.,output_fps=10.,image_size=(32,32))
    for i in range(len(reference)):
        item = reference[i]
        np.testing.assert_allclose(extracted["targets"][i],item["respiration"],atol=1e-8)
        np.testing.assert_allclose(extracted["times"][i],item["times_s"],atol=1e-9)
    assert extracted["features"].shape == (2,96,20)
    assert np.isfinite(extracted["features"]).all()


def test_native_grid_matches_known_spatial_means():
    image = np.zeros((48,64,3),np.uint8)
    image[:12,:16] = [10,20,30]
    grid = fixed_grid_frame(image)
    np.testing.assert_allclose(grid[:,0,0],np.array([30,20,10])/255,atol=2e-6)
    assert np.count_nonzero(grid[:,1:]) == 0
    assert torch.equal(compress_video(torch.ones(1,3,5,32,32)),compress_grid(torch.ones(1,3,5,4,4)))


def test_feature_grid_keeps_spatial_order():
    v = torch.zeros(1,3,3,32,32)
    v[0,0,1,:8,:8] = 1
    f = compress_video(v)
    assert f.shape == (1,96,3)
    assert f[0,0,1] > 0 and torch.count_nonzero(f[0,1:48]) == 0
    assert torch.all(f[...,48:,0] == 0)
    assert torch.isfinite(compress_video(torch.ones_like(v))).all()


def test_source_hash_mismatch_refused(local_video):
    root,row,cfg = local_video
    with pytest.raises(ValueError,match="Source différente"):
        extract_clip(dict(row,video_sha256="incorrect"),root,cfg)


def test_dataless_refused_without_opening(local_video,monkeypatch):
    def unavailable(path):raise DataNotLocalError("dataless")
    monkeypatch.setattr("src.experiments.air400_phase2b.data.require_local",unavailable)
    monkeypatch.setattr(cv2,"VideoCapture",lambda *a:pytest.fail("Contenu indisponible ouvert"))
    with pytest.raises(DataNotLocalError):extract_clip(local_video[1],local_video[0],local_video[2])


def test_constant_correlation_is_undefined():
    result = signal_metrics([0,1,2],[1,1,1])
    assert result["mae"] == pytest.approx(2/3)
    assert result["rmse"] == pytest.approx(np.sqrt(2/3))
    assert result["pearson_r"] is None


@pytest.mark.parametrize("prediction",[[0,1],[0,float("nan"),1]])
def test_bad_metrics_refused(prediction):
    with pytest.raises(ValueError):signal_metrics([0,1,2],prediction)


def test_correlation_and_raw_units():
    result = signal_metrics([0,1,2],[0,2,4])
    assert result["pearson_r"] == pytest.approx(1)
    assert result["mae"] == 1


def test_target_normalization_uses_train_only():
    y = np.array([[0.,2.],[1000.,-1000.],[1.,3.]])
    a = normalize_from_train(y,[0,2])
    y[1] = 1e9
    assert normalize_from_train(y,[0,2]) == a
    assert a == pytest.approx((1.5,np.std([0,2,1,3])))


def test_group_macro_does_not_weight_largest_group():
    clips = [{"method":"m","group_id":"a","mae":1.,"rmse":2.,"pearson_r":.5},
             {"method":"m","group_id":"a","mae":1.,"rmse":2.,"pearson_r":.5},
             {"method":"m","group_id":"b","mae":3.,"rmse":4.,"pearson_r":None}]
    summary = macro_summary(group_metrics(clips))[0]
    assert summary["group_macro_mae"] == 2.
    assert summary["group_macro_rmse"] == 3.
    assert summary["group_macro_pearson_r"] == .5


def test_clip_indexing_and_validation_score():
    meta = pd.DataFrame({"clip_id":["a","b","a"],"group_id":["g","g","g"]})
    y = np.array([[0.,1.],[2.,3.],[4.,5.]])
    p = y+1
    rows = per_clip_metrics(meta.iloc[[0,2]],y,p,method="m",fold="f")
    assert len(rows) == 1 and rows[0]["samples"] == 4 and rows[0]["mae"] == 1
    assert validation_score(meta,y,p[[0,2]],[0,2]) == 1.


def test_all_twelve_group_splits_and_known_leaks():
    frame = pd.read_csv(PROJECT_ROOT/"reports/air400_clean_manifest.csv")
    rows = frame[frame.eligible_exploration].to_dict("records")
    folds = json.loads((PROJECT_ROOT/"reports/air400_phase2a/proposed_group_folds.json").read_text())["folds"]
    for fold in folds:
        parts = validate_fold(rows,fold)
        assert sum(map(len,parts.values())) == 271
        assert not set(parts["train"].video)&set(parts["test"].video)
    bad = dict(folds[0],test_groups=folds[0]["train_groups"])
    with pytest.raises(ValueError):validate_fold(rows,bad)


def test_model_shape_finite_gradient_and_seed_reproducibility():
    runs = []
    for _ in range(2):
        seed_everything(13)
        x,y = torch.randn(4,96,80),torch.randn(4,80)*.1
        model = TemporalBaseline(.03,.1)
        before = model(x).detach().clone()
        opt = torch.optim.AdamW(model.parameters(),lr=.01)
        for _ in range(3):update(model,opt,x,y,.1)
        after = model(x).detach()
        assert after.shape == (4,80) and torch.isfinite(after).all()
        assert not torch.equal(before,after)
        assert sum(p.numel() for p in model.parameters()) == 19105
        runs.append(after)
    assert torch.equal(*runs)


def test_model_accepts_video_not_metadata():
    seed_everything(2)
    model = TemporalBaseline()
    assert model.from_video(torch.rand(2,3,80,32,32)).shape == (2,80)
    with pytest.raises(ValueError):model(torch.rand(2,3,80,32,32))


def test_protocol_settings_preserve_uncertainty():
    cfg = configuration()
    assert cfg["alignment"] == "official_clip_linear"
    assert not cfg["subject_independence_verified"]
    assert not cfg["physiological_alignment_verified"]
    assert cfg["inner_folds"] == 12 and cfg["outer_groups"] == 4


def test_frozen_protocol_if_present():
    if (BASE/"v2/protocol.json").exists():
        assert load_protocol(BASE/"v2")["protocol_sha256"]


def test_completed_run_separates_test_from_training():
    out = BASE/"v2"
    if not (out/"run_summary.json").exists():return
    summary = json.loads((out/"run_summary.json").read_text())
    locked = json.loads((out/"training_locked_before_test.json").read_text())
    assert locked["fits"] == 12 and summary["training_performed"]
    assert locked["utc"] < summary["created_utc"]
    assert len(locked["checkpoints"]) == 12
    cfg = json.loads((out/"protocol.json").read_text())
    for fold in cfg["folds"]:
        name = fold["fold_id"]+".pt"
        assert sha256(out/"checkpoints"/name) == locked["checkpoints"][name]
        state = torch.load(out/"checkpoints"/name,weights_only=True,map_location="cpu")
        assert state["training_finished_utc"] < locked["utc"]
        history = pd.read_csv(out/"histories"/(fold["fold_id"]+".csv"))
        assert state["validation_clip_macro_rmse"] == pytest.approx(history.validation_clip_macro_rmse.min(),abs=1e-8)
    clips = pd.read_csv(out/"metrics_by_clip.csv")
    assert clips[clips.method == "temporal_cnn"].clip_id.nunique() == 271
    assert not summary["subject_independence_verified"]
