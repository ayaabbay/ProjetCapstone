"""Contrats du lecteur 2A ; données minuscules synthétiques, aucune écriture Data/."""
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from src.data.air400_dataset import (AIR400WindowDataset, PROVENANCE_GROUPS, align_targets,
                                     make_dataloader, validate_partitions, window_indices)
from src.data.air400_phase2a_prepare import compare_peaks, decode_video
from src.data.common import PROJECT_ROOT, DataNotLocalError, dataset_root


@pytest.fixture
def tiny(tmp_path):
    folder = tmp_path/"S01"
    (folder/"out").mkdir(parents=True)
    path = folder/"1.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15., (32, 24))
    assert writer.isOpened()
    for i in range(60):
        writer.write(np.full((24, 32, 3), i*3, dtype=np.uint8))
    writer.release()
    with h5py.File(folder/"out/1.hdf5", "w") as handle:
        handle["filename"] = np.bytes_("1.mp4")
        handle["respiration"] = np.linspace(0, 1, 40)
    row = {"video": "S01/1.mp4", "label": "S01/out/1.hdf5", "signal_samples": 40,
           "group_id": PROVENANCE_GROUPS["S01"], "eligible_exploration": True,
           **decode_video(path)}
    assert row["video_status"] == "ok"
    return tmp_path, row


def reader(tiny, **kwargs):
    root, row = tiny
    return AIR400WindowDataset([row], root, alignment="official_clip_linear", window_s=2,
                               stride_s=2, output_fps=10, image_size=(12, 16), **kwargs)


def test_alignment_must_be_explicit(tiny):
    with pytest.raises(ValueError, match="explicitement"):
        AIR400WindowDataset([tiny[1]], tiny[0])


@pytest.mark.parametrize("frames", [600, 608, 904])
def test_official_endpoint_equivalence(frames):
    signal = np.sin(np.arange(600)*.3)
    reference = np.interp(np.linspace(1, len(signal), frames), np.linspace(1, len(signal), len(signal)), signal)
    actual = align_targets(signal, np.arange(frames), frames, 15., alignment="official_clip_linear")
    np.testing.assert_allclose(actual, reference, atol=4e-8)
    assert actual[0] == pytest.approx(signal[0])
    assert actual[-1] == pytest.approx(signal[-1])


def test_fixed_rate_requires_evidence_parameter():
    with pytest.raises(ValueError, match="label_hz"):
        align_targets([0., 1.], [0], 20, 10., alignment="fixed_rate")
    with pytest.raises(ValueError, match="Extrapolation"):
        align_targets([0., 1.], [19], 20, 10., alignment="fixed_rate", label_hz=10.)
    np.testing.assert_allclose(align_targets(np.arange(40), [0, 15, 30], 60, 15., alignment="fixed_rate", label_hz=10.), [0, 10, 20])


@pytest.mark.parametrize("fps,frames", [(10., 608), (15., 902)])
def test_windows_complete_in_bounds(fps, frames):
    windows = list(window_indices(frames, fps, window_s=8, stride_s=8, output_fps=10))
    assert len(windows) == 7
    for start, indices in windows:
        assert len(indices) == 80
        assert 0 <= indices[0] < indices[-1] < frames
        assert np.all(np.diff(indices) > 0)
        assert start+8 <= frames/fps + 1e-8


@pytest.mark.parametrize("kwargs", [{"output_fps": 20}, {"window_s": -1}, {"stride_s": 0}, {"window_s": .25}])
def test_bad_windows_rejected(kwargs):
    options = {"window_s": 2., "stride_s": 2., "output_fps": 10.} | kwargs
    with pytest.raises(ValueError):
        list(window_indices(60, 15., **options))


def test_tensor_shapes_and_temporal_labels(tiny):
    data = reader(tiny)
    assert len(data) == 2
    item = data[1]
    assert item["video"].shape == (3, 20, 12, 16)
    assert item["video"].dtype == torch.float32
    assert 0 <= item["video"].min() <= item["video"].max() <= 1
    assert item["respiration"].shape == (20,)
    assert item["times_s"][0] == 2.
    np.testing.assert_allclose(item["respiration"], item["frame_indices"]/59, atol=6e-8)
    batch = next(iter(make_dataloader(data, batch_size=2)))
    assert batch["video"].shape == (2, 3, 20, 12, 16)
    assert batch["respiration"].shape == (2, 20)


def test_reproducible_shuffle_and_values(tiny):
    data = reader(tiny)
    a = list(make_dataloader(data, seed=123, shuffle=True, batch_size=1))
    b = list(make_dataloader(data, seed=123, shuffle=True, batch_size=1))
    for x, y in zip(a, b):
        assert torch.equal(x["video"], y["video"])
        assert torch.equal(x["frame_indices"], y["frame_indices"])
        assert torch.equal(x["respiration"], y["respiration"])


def test_wrong_filename_rejected(tiny):
    with h5py.File(tiny[0]/tiny[1]["label"], "r+") as handle:
        handle["filename"][...] = np.bytes_("2.mp4")
    with pytest.raises(ValueError, match="Correspondance"):
        reader(tiny)


def test_unavailable_filtered_before_open(tiny, monkeypatch):
    root, row = tiny
    missing = dict(row, video="S01/2.mp4", label="S01/out/2.hdf5")
    data = AIR400WindowDataset([row, missing], root, alignment="official_clip_linear", window_s=2)
    assert data.exclusions == [{"video": "S01/2.mp4", "reason": "not_local_or_missing"}]
    monkeypatch.setattr("src.data.air400_dataset.is_local", lambda path: False)
    with pytest.raises(ValueError, match="Aucune fenêtre"):
        AIR400WindowDataset([row], root, alignment="official_clip_linear")


def test_dataless_never_decoded(tiny, monkeypatch):
    monkeypatch.setattr("src.data.air400_phase2a_prepare.is_local", lambda path: False)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: pytest.fail("Dataless ouvert"))
    assert decode_video(tiny[0]/tiny[1]["video"])["video_status"] == "excluded_not_local"


def test_disappearance_after_init_is_explicit_error(tiny, monkeypatch):
    data = reader(tiny)
    def gone(path):
        raise DataNotLocalError("Indisponible")
    monkeypatch.setattr("src.data.air400_dataset.require_local", gone)
    with pytest.raises(DataNotLocalError):
        data[0]


def test_path_escape_rejected(tiny):
    row = dict(tiny[1], label="../outside.hdf5")
    with pytest.raises(ValueError, match="hors du dataset"):
        AIR400WindowDataset([row], tiny[0], alignment="official_clip_linear")


def test_group_leak_and_identity_relabel_rejected():
    a = {"video": "S03/1.mp4", "label": "S03/out/1.hdf5", "group_id": PROVENANCE_GROUPS["S03"]}
    b = {"video": "S04/2.mp4", "label": "S04/out/2.hdf5", "group_id": PROVENANCE_GROUPS["S04"]}
    with pytest.raises(ValueError, match="Fuite"):
        validate_partitions({"train": [a], "test": [b]})
    with pytest.raises(ValueError, match="conservatrice"):
        validate_partitions({"train": [a], "test": [dict(b, group_id="new_subject")]})


def test_hash_leak_rejected_and_valid_groups_accepted():
    a = {"video": "S01/1.mp4", "label": "S01/out/1.hdf5", "group_id": PROVENANCE_GROUPS["S01"], "video_sha256": "same"}
    b = {"video": "S02/1.mp4", "label": "S02/out/1.hdf5", "group_id": PROVENANCE_GROUPS["S02"], "video_sha256": "same"}
    with pytest.raises(ValueError, match="Fuite"):
        validate_partitions({"train": [a], "test": [b]})
    assert validate_partitions({"train": [a], "test": [dict(b, video_sha256="different")]})


def test_tolerance_matching_is_one_to_one():
    result = compare_peaks([0, 1, 0, 1, 0], [.2])
    assert result["one_to_one_within_one_bin"] == 1
    assert not result["all_within_one_bin"]


def test_real_prepared_pairs_and_proposed_folds():
    path = PROJECT_ROOT/"reports/air400_clean_manifest.csv"
    if not path.exists():
        pytest.skip("Exécuter d'abord l'audit local 2A")
    frame = pd.read_csv(path)
    assert len(frame) == 275
    assert frame.video.is_unique and frame.label.is_unique
    assert frame.filename_matches.all()
    assert not frame.eligible_training.any()
    assert frame.loc[~frame.eligible_exploration, "via_reference_outside_video"].isna().all()
    root = dataset_root("AIR_400")
    for row in frame.itertuples():
        assert Path(row.label).stem == Path(row.video).stem
        assert (root/row.label).is_file() and (root/row.video).is_file()
    proposal = json.loads((PROJECT_ROOT/"reports/air400_phase2a/proposed_group_folds.json").read_text())
    local = frame[frame.eligible_exploration]
    for fold in proposal["folds"]:
        parts = {split: local[local.group_id.isin(fold[split+"_groups"])] for split in ("train", "validation", "test")}
        assert sum(len(part) for part in parts.values()) == len(local)
        assert validate_partitions(parts)


def test_real_batch_and_exclusions():
    path = PROJECT_ROOT/"reports/air400_clean_manifest.csv"
    if not path.exists():
        pytest.skip("Exécuter d'abord l'audit local 2A")
    data = AIR400WindowDataset(path, dataset_root("AIR_400"), alignment="official_clip_linear", window_s=2, stride_s=60, output_fps=10, image_size=(24, 24))
    batch = next(iter(make_dataloader(data)))
    assert batch["video"].shape == (2, 3, 20, 24, 24)
    assert torch.isfinite(batch["respiration"]).all()
    assert len(data.exclusions) == 4
