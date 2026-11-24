"""Extraction de représentations compactes en RAM, sans copie vidéo ni cache disque."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import torch

from src.data.air400_dataset import align_targets, window_indices, validate_partitions
from src.data.air400_loader import load_respiration
from src.data.common import checked_path, require_local, sha256, check_disk_space
from .model import compress_grid


def fixed_grid_frame(image):
    """Moyenne de surface 4×4 native en float32 ; BGR → RGB après réduction."""
    return cv2.resize(image.astype(np.float32),(4,4),interpolation=cv2.INTER_AREA)[...,::-1].transpose(2,0,1)/255.


def extract_clip(row, root, config):
    root = Path(root)
    video, label = checked_path(root, row["video"]), checked_path(root, row["label"])
    require_local(video); require_local(label)
    for path, key in ((video, "video_sha256"), (label, "label_sha256")):
        if sha256(path) != row[key]:
            raise ValueError(f"Source différente du manifeste : {row['video']}")
    annotation = load_respiration(label)
    if annotation["filename"] != video.name or label.stem != video.stem or len(annotation["signal"]) != row["signal_samples"]:
        raise ValueError("Paire vidéo/HDF5 non concordante")
    fps, frames = float(row["fps"]), int(row["decoded_frames"])
    windows = list(window_indices(frames, fps, window_s=config["window_s"], stride_s=config["stride_s"], output_fps=config["output_fps"]))
    wanted = {int(index):(w, t) for w, (_, ids) in enumerate(windows) for t,index in enumerate(ids)}
    if sum(len(ids) for _,ids in windows) != len(wanted):
        raise ValueError("L'extraction 2B exige des fenêtres disjointes")
    rgb = np.empty((len(windows),3,len(windows[0][1]),4,4),dtype=np.float32)
    cap = cv2.VideoCapture(str(video))
    started = time.perf_counter()
    try:
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != frames or abs(cap.get(cv2.CAP_PROP_FPS)-fps) > 1e-6:
            raise ValueError("Métadonnées vidéo modifiées")
        for index in range(max(wanted)+1):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Image {index} indisponible : {video}")
            if index in wanted:
                if abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-index/fps) > .002:
                    raise ValueError("Horloge vidéo différente de l'audit")
                w,t = wanted[index]
                rgb[w,:,t] = fixed_grid_frame(image)
    finally:
        cap.release()
    with torch.no_grad():
        features = compress_grid(torch.from_numpy(rgb)).numpy()
    targets, times, metadata = [], [], []
    for start, indices in windows:
        targets.append(align_targets(annotation["signal"], indices, frames, fps, alignment="official_clip_linear"))
        times.append(indices/fps)
        metadata.append({"clip_id":row["video"], "group_id":row["group_id"], "start_s":start,
                         "coverage_end_s":start+config["window_s"], "subject_identity_verified":False,
                         "alignment":"official_clip_linear"})
    return {"features":features, "targets":np.stack(targets), "times":np.stack(times),
            "metadata":metadata, "seconds":time.perf_counter()-started}


def extract_all(rows, root, config, output, existing=None):
    cv2.setNumThreads(1)
    existing = existing or {}
    results = []
    disk = []
    # Deux décodeurs simultanés au maximum ; chaque résultat conserve seulement les tuiles.
    with ThreadPoolExecutor(max_workers=config["decode_workers"]) as pool:
        pending_rows = [r for r in rows if r["video"] not in existing]
        futures = {r["video"]:pool.submit(extract_clip,r,root,config) for r in pending_rows}
        for i,row in enumerate(rows,1):
            result = existing[row["video"]] if row["video"] in existing else futures[row["video"]].result()
            results.append(result)
            if i%10 == 0 or i == len(rows):
                disk.append(check_disk_space(output, minimum_bytes=3*1024**3))
                print(f"Représentations vidéo en RAM : {i}/{len(rows)}",flush=True)
    return {"features":np.concatenate([r["features"] for r in results]),
            "targets":np.concatenate([r["targets"] for r in results]),
            "times":np.concatenate([r["times"] for r in results]),
            "metadata":pd.DataFrame([m for r in results for m in r["metadata"]]),
            "disk_checks":disk, "clip_decode_seconds":[r["seconds"] for r in results]}


def indices_for_groups(metadata, groups):
    return np.flatnonzero(metadata.group_id.isin(groups).to_numpy())


def validate_fold(rows, fold):
    frame = pd.DataFrame(rows)
    parts = {split:frame[frame.group_id.isin(fold[split+"_groups"])] for split in ("train","validation","test")}
    if sum(map(len, parts.values())) != len(frame):
        raise ValueError("Partition incomplète ou groupe répété")
    validate_partitions(parts)
    return parts
