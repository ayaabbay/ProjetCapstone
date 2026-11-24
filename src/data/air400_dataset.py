"""Fenêtres AIR-400 en lecture seule, destinées à l'exploration avant entraînement.

L'alignement est obligatoire : ``official_clip_linear`` reproduit l'interpolation
normalisée du lecteur officiel ; ``fixed_rate`` exige une fréquence fournie par
l'appelant. Aucun des deux modes ne certifie une synchronisation physiologique.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .air400_loader import load_respiration
from .common import checked_path, is_local, require_local, sha256

PROVENANCE_GROUPS = {
    **{name: "AIR400:provenance:"+name for name in ("S01", "S02")},
    **{name: "AIR400:provenance:S03+S04" for name in ("S03", "S04")},
    **{f"S{i:02d}": "AIR400:provenance:S05+S06+S07+S08+S09+S10" for i in range(5, 11)},
}


def truth(value):
    return str(value).lower() in {"true", "1"}


def align_targets(signal, indices, frames, fps, *, alignment, label_hz=None):
    signal = np.asarray(signal, dtype=np.float64)
    indices = np.asarray(indices, dtype=np.int64)
    if signal.ndim != 1 or len(signal) < 2 or not np.isfinite(signal).all():
        raise ValueError("Cible invalide")
    if frames < 2 or not math.isfinite(fps) or fps <= 0 or np.any((indices < 0) | (indices >= frames)):
        raise ValueError("Indices vidéo hors plage")
    if alignment == "official_clip_linear":
        if label_hz is not None:
            raise ValueError("label_hz n'est pas utilisé par la convention officielle")
        coordinates = indices.astype(float) * (len(signal)-1) / (frames-1)
    elif alignment == "fixed_rate":
        if label_hz is None or not math.isfinite(label_hz) or label_hz <= 0:
            raise ValueError("fixed_rate exige label_hz explicite et positif")
        coordinates = indices / fps * label_hz
    else:
        raise ValueError("Choisir explicitement official_clip_linear ou fixed_rate")
    if np.any(coordinates < -1e-9) or np.any(coordinates > len(signal)-1 + 1e-9):
        raise ValueError("Extrapolation de la cible interdite")
    return np.interp(np.clip(coordinates, 0, len(signal)-1), np.arange(len(signal)), signal).astype(np.float32)


def window_indices(frames, fps, *, window_s, stride_s, output_fps):
    """Fenêtres complètes uniquement, sans padding ; indices natifs les plus proches."""
    values = (fps, window_s, stride_s, output_fps)
    if not all(math.isfinite(v) and v > 0 for v in values) or output_fps > fps + 1e-6:
        raise ValueError("Paramètres temporels invalides ou suréchantillonnage vidéo")
    count = round(window_s * output_fps)
    if count < 2 or not math.isclose(count, window_s*output_fps, abs_tol=1e-8):
        raise ValueError("La fenêtre doit contenir un nombre entier d'images, au moins deux")
    starts = math.floor((frames/fps-window_s + 1e-9)/stride_s)+1
    for index in range(max(0, starts)):
        start = index * stride_s
        times = start + np.arange(count) / output_fps
        indices = np.floor(times*fps + .5 + 1e-9).astype(np.int64)
        if indices[-1] < frames and np.all(np.diff(indices) > 0):
            yield start, indices


def validate_partitions(partitions):
    """Refuse groupes, vidéos, étiquettes ou contenus identiques partagés.

    Toutes les partitions d'une expérience doivent être soumises ensemble.
    Les groupes de provenance doivent déjà avoir été fixés avant le fenêtrage.
    """
    seen = {key: {} for key in ("group_id", "video", "label", "video_sha256", "label_sha256")}
    folder_groups = {}
    for split, rows in partitions.items():
        records = rows.to_dict("records") if isinstance(rows, pd.DataFrame) else rows
        if not records:
            raise ValueError(f"Partition vide : {split}")
        local_videos = set()
        for row in records:
            if row["video"] in local_videos:
                raise ValueError("Vidéo répétée dans une partition")
            local_videos.add(row["video"])
            if not row.get("group_id"):
                raise ValueError("Groupe de provenance absent")
            folder = Path(row["video"]).parts[0]
            if folder in PROVENANCE_GROUPS and row["group_id"] != PROVENANCE_GROUPS[folder]:
                raise ValueError("Groupe différent de la provenance conservatrice documentée")
            old_group = folder_groups.setdefault(folder, row["group_id"])
            if old_group != row["group_id"]:
                raise ValueError("Un dossier a plusieurs groupes")
            for key, owners in seen.items():
                value = row.get(key)
                if value is None or pd.isna(value) or value == "":
                    continue
                if value in owners and owners[value] != split:
                    raise ValueError(f"Fuite entre partitions : {key}={value}")
                owners[value] = split
    return True


class AIR400WindowDataset(Dataset):
    """RGB float32 [3,T,H,W] dans [0,1], cible brute [T], temps réels [T].

    Le manifeste inclut aussi les exclusions. Les contenus indisponibles sont
    filtrés à l'initialisation et listés dans ``exclusions``. Une disparition
    après initialisation déclenche une erreur et ne change pas silencieusement
    la composition d'un lot. Aucun cache vidéo ni handle persistant.
    """

    def __init__(self, manifest, air_root, *, alignment=None, label_hz=None,
                 window_s=8., stride_s=8., output_fps=10., image_size=(96, 96),
                 groups=None, verify_hashes=False):
        # Valider la convention même lorsque le manifeste ne contient aucun clip.
        align_targets([0., 1.], [0], 2, 10., alignment=alignment, label_hz=label_hz)
        if len(image_size) != 2 or any(not isinstance(v, int) or v <= 0 for v in image_size):
            raise ValueError("image_size doit être (hauteur, largeur), entiers positifs")
        self.root = Path(air_root).resolve()
        self.alignment, self.label_hz = alignment, label_hz
        self.image_size = image_size
        self.output_fps = output_fps
        self.exclusions, self.clips, self.windows = [], [], []
        rows = pd.read_csv(manifest).to_dict("records") if isinstance(manifest, (str, Path)) else list(manifest)
        validate_partitions({"exploration": rows})
        requested_groups = None if groups is None else set(groups)
        if requested_groups is not None and not requested_groups <= {r["group_id"] for r in rows}:
            raise ValueError("Groupe demandé absent du manifeste")
        for original in rows:
            row = dict(original)
            if requested_groups is not None and row["group_id"] not in requested_groups:
                continue
            video, label = checked_path(self.root, row["video"]), checked_path(self.root, row["label"])
            reason = None
            if not is_local(video) or not is_local(label):
                reason = "not_local_or_missing"
            elif not truth(row.get("eligible_exploration", False)):
                reason = "manifest_exclusion"
            if reason:
                self.exclusions.append({"video": row["video"], "reason": reason})
                continue
            if not truth(row.get("nominal_clock_usable", False)):
                raise ValueError("Horloge nominale non vérifiée")
            if verify_hashes:
                for key, path in (("video_sha256", video), ("label_sha256", label)):
                    if not row.get(key) or sha256(path) != row[key]:
                        raise ValueError(f"SHA-256 différent ou absent : {path}")
            annotation = load_respiration(label)
            self._validate_label(row, annotation)
            frames, fps = int(row["decoded_frames"]), float(row["fps"])
            clip_index = len(self.clips)
            for start, indices in window_indices(frames, fps, window_s=window_s, stride_s=stride_s, output_fps=output_fps):
                if alignment == "fixed_rate" and indices[-1]/fps*label_hz > len(annotation["signal"])-1 + 1e-9:
                    continue
                self.windows.append((clip_index, start, indices))
            self.clips.append(row)
        if not self.windows:
            raise ValueError("Aucune fenêtre complète accessible")

    @staticmethod
    def _validate_label(row, annotation):
        if annotation["filename"] != Path(row["video"]).name or Path(row["label"]).stem != Path(row["video"]).stem:
            raise ValueError("Correspondance vidéo/HDF5 invalide")
        if len(annotation["signal"]) != int(row["signal_samples"]) or np.ptp(annotation["signal"]) == 0:
            raise ValueError("Longueur modifiée ou cible constante")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        clip_index, start, indices = self.windows[index]
        row = self.clips[clip_index]
        video_path, label_path = checked_path(self.root, row["video"]), checked_path(self.root, row["label"])
        require_local(video_path); require_local(label_path)
        annotation = load_respiration(label_path)
        self._validate_label(row, annotation)
        fps, frames = float(row["fps"]), int(row["decoded_frames"])
        targets = align_targets(annotation["signal"], indices, frames, fps, alignment=self.alignment, label_hz=self.label_hz)
        cap = cv2.VideoCapture(str(video_path))
        images = []
        try:
            if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != frames or abs(cap.get(cv2.CAP_PROP_FPS)-fps) > 1e-6:
                raise ValueError("Métadonnées vidéo différentes du manifeste")
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(indices[0]))
            if abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-indices[0]) > .1:
                raise ValueError("Position de décodage non vérifiée")
            next_wanted = 0
            for native_index in range(int(indices[0]), int(indices[-1])+1):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("Image vidéo inaccessible dans la fenêtre")
                if native_index == indices[next_wanted]:
                    if abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-native_index/fps) > .002:
                        raise ValueError("Horodatage vidéo différent de l'horloge auditée")
                    resized = cv2.resize(frame, self.image_size[::-1], interpolation=cv2.INTER_AREA)
                    images.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
                    next_wanted += 1
        finally:
            cap.release()
        video = np.stack(images).transpose(3, 0, 1, 2).astype(np.float32) / 255.
        return {"video": torch.from_numpy(video), "respiration": torch.from_numpy(targets),
                "frame_indices": torch.from_numpy(indices.copy()), "times_s": torch.from_numpy(indices/fps),
                "clip_id": row["video"], "group_id": row["group_id"], "window_start_s": start,
                "alignment": self.alignment, "physiological_alignment_verified": False}


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(1)


def make_dataloader(dataset, *, batch_size=2, shuffle=False, seed=2026, num_workers=0):
    """Même manifeste, paramètres, version logicielle et graine → même ordre."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
                      worker_init_fn=seed_worker, num_workers=num_workers, drop_last=False,
                      persistent_workers=False)
