"""Figures reproductibles ; les images et signaux restent dans les sorties locales ignorées par Git."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import dataset_root, output_dir, read_image, read_video_frame,is_local


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def air400(root, reports):
    from .air400_loader import load_respiration, load_via_csv
    source = dataset_root("AIR_400", root)
    out = output_dir(reports, root) / "figures"
    out.mkdir(exist_ok=True)
    manifest = pd.read_csv(Path(reports) / "air400_manifest.csv")
    usable=manifest[manifest["paired"]].copy()
    usable=usable[[is_local(source/row.video) and is_local(source/row.label) for row in usable.itertuples()]]
    sample = usable.groupby("subject").head(1).head(3)
    frames, axes = plt.subplots(1, len(sample), figsize=(14, 4), squeeze=False)
    signals, signal_axes = plt.subplots(len(sample), 1, figsize=(12, 7), squeeze=False)
    for index, row in enumerate(sample.to_dict("records")):
        axes[0,index].imshow(read_video_frame(source / row["video"]))
        axes[0,index].set_title(row["video"] + " — frame 0")
        axes[0,index].axis("off")
        signal = load_respiration(source / row["label"])["signal"]
        signal_axes[index,0].plot(np.arange(signal.size), signal, linewidth=.9)
        signal_axes[index,0].set(xlabel="Indice d'échantillon (fréquence HDF5 non déclarée)", ylabel="Cible, unité inconnue", title=row["label"])
    _save(frames, out / "air400_frames.png")
    _save(signals, out / "air400_signals.png")
    first = sample.iloc[0]
    csv_path = next((source / first["subject"]).glob("*.csv"))
    intervals = load_via_csv(csv_path)
    intervals = intervals[intervals["video"] == Path(first["video"]).name]
    temporal, ax = plt.subplots(figsize=(12, 2.6))
    ax.broken_barh([(r.start_s,r.end_s-r.start_s) for r in intervals.itertuples()], (0,1), facecolors="#217a82")
    ax.set(xlabel="Temps vidéo (s) déclaré dans le CSV VIA", yticks=[], title="Segments VIA — " + first["video"])
    _save(temporal, out / "air400_via_intervals.png")
    return [frames, signals, temporal]


def mini_rgbd(root, reports):
    from .mini_rgbd_loader import load_sample, SKELETON
    out = output_dir(reports, root) / "figures"
    out.mkdir(exist_ok=True)
    frame = pd.read_csv(Path(reports)/"mini_rgbd_manifest.csv",dtype={"sequence":str,"frame_id":str}).fillna("")
    sample = frame[frame["rgb_depth_pose_validated"] & frame["rgb_depth_pose_local_complete"]].groupby("sequence").head(1).head(3)
    fig, axes = plt.subplots(len(sample), 3, figsize=(13, 11), squeeze=False)
    for index, row in enumerate(sample.to_dict("records")):
        data = load_sample(row, root)
        joints = data["joints_2d"]
        axes[index,0].imshow(cv2.cvtColor(data["rgb"], cv2.COLOR_BGR2RGB))
        for left,right in SKELETON:
            axes[index,0].plot(joints[[left,right],0], joints[[left,right],1], color="#54ff99", linewidth=1)
        axes[index,0].scatter(joints[:,0], joints[:,1], s=8, color="yellow")
        for number, (x,y,*_) in enumerate(joints):
            axes[index,0].text(x+2,y,str(number),fontsize=6,color="white")
        axes[index,0].set_title(f"Séquence {row['sequence']} frame {row['frame_id']} — 25 joints")
        depth = axes[index,1].imshow(data["depth"], cmap="viridis")
        fig.colorbar(depth, ax=axes[index,1], shrink=.7, label="Valeur profondeur native (uint16)")
        axes[index,1].set_title("Profondeur")
        points = data["joints_3d"]
        axes[index,2].scatter(points[:,0], points[:,2], s=14)
        axes[index,2].set(xlabel="x 3D natif", ylabel="z 3D natif", title="Projection X/Z des joints 3D")
        for ax in axes[index,:2]:
            ax.axis("off")
    return [_save(fig, out / "mini_rgbd_keypoints_depth.png")]


def syrip(root, reports):
    from .syrip_loader import load_annotations, keypoints
    source = dataset_root("syrip", root)
    out = output_dir(reports, root) / "figures"
    out.mkdir(exist_ok=True)
    examples = []
    for filename in ("person_keypoints_train_infant.json", "person_keypoints_validate_infant.json", "person_keypoints_train_pre_infant.json"):
        path = source / "annotations" / filename
        data = load_annotations(path)
        split = path.stem.removeprefix("person_keypoints_")
        candidates = [data["images"][0]]
        if split == "train_infant":
            candidates += [next(image for image in data["images"] if image.get("is_synthetic") is False)]
        for image in candidates:
            annotation = next(a for a in data["annotations"] if a["image_id"] == image["id"])
            examples.append((split,image,annotation,data["categories"][0]["skeleton"]))
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax,(split,image,annotation,skeleton) in zip(axes.flat,examples):
        ax.imshow(cv2.cvtColor(read_image(source / "images" / split / image["file_name"]),cv2.COLOR_BGR2RGB))
        points = keypoints(annotation)
        for left,right in skeleton:
            left,right=left-1,right-1
            if points[left,2] > 0 and points[right,2] > 0:
                ax.plot(points[[left,right],0],points[[left,right],1],linewidth=1,color="lime")
        valid=points[:,2]>0
        ax.scatter(points[valid,0],points[valid,1],c=points[valid,2],cmap="cool",vmin=1,vmax=2,s=12)
        ax.set_title(f"{split}/{image['file_name']}\nsynthetic={image.get('is_synthetic')}",fontsize=10)
        ax.axis("off")
    return [_save(fig, out / "syrip_keypoints.png")]


def infanface(root, reports):
    from .infanface_loader import load_labels, image_path, landmarks
    out = output_dir(reports, root) / "figures"
    out.mkdir(exist_ok=True)
    frame = load_labels(root)
    examples = frame.groupby(["partition","occluded"]).head(1).head(4)
    fig,axes = plt.subplots(2,2,figsize=(12,10))
    for ax,row in zip(axes.flat,examples.to_dict("records")):
        ax.imshow(cv2.cvtColor(read_image(image_path(row,root)),cv2.COLOR_BGR2RGB))
        points=landmarks(row)
        ax.scatter(points[:,0],points[:,1],s=7,color="lime")
        ax.set_title(f"{row['partition']} — occluded={int(row['occluded'])}\n{row['image-set']}/{row['filename']}",fontsize=9)
        ax.axis("off")
    return [_save(fig, out / "infanface_landmarks.png")]


def neonatal_psg(root, reports):
    from .neonatal_psg_loader import read_segment
    source = dataset_root("neonatal_robin_polysomnography", root)
    out = output_dir(reports, root) / "figures"
    out.mkdir(exist_ok=True)
    segments = [read_segment(source / "signals001.edf", channels=[label], duration_s=20) for label in ["Nasal Pressure","Thorax","Abdomen"]]
    fig,axes=plt.subplots(3,1,figsize=(12,7),sharex=True)
    for ax,data in zip(axes,segments):
        ax.plot(data["times_s"],data["data"][0],linewidth=.7)
        ax.set(ylabel="Amplitude MNE",title=f"{data['channels'][0]} — {data['mne_sfreq_hz']:g} Hz natifs")
    axes[-1].set_xlabel("Secondes selon l'en-tête EDF stocké (base temporelle à vérifier)")
    _save(fig,out / "neonatal_psg_signals.png")
    distribution=pd.read_csv(Path(reports)/"neonatal_psg_event_distribution.csv")
    events,ax=plt.subplots(figsize=(11,5))
    ax.barh(distribution["type"],distribution["count"],color="#217a82")
    ax.set(xlabel="Nombre d'annotations TXT (inclut marqueurs de début/fin)",title="Distribution des événements — annotations TXT disponibles")
    _save(events,out/"neonatal_psg_events.png")
    checks=pd.read_csv(Path(reports)/"neonatal_psg_checks.csv",dtype={"recording":str})
    timing,ax=plt.subplots(figsize=(11,4))
    ax.bar(checks["recording"],checks["duration_s"]/3600,label="Durée en-tête EDF")
    ax.scatter(checks["recording"],checks["max_annotation_end_s"]/3600,color="#c24444",label="Dernière fin d'annotation TXT")
    ax.set(xlabel="Enregistrement",ylabel="Heures depuis l'origine EDF",title="Contrôle des bases temporelles, sans correction")
    ax.legend()
    _save(timing,out/"neonatal_psg_timing.png")
    return [fig,events,timing]


VISUALIZERS = {"AIR_400": air400,"MINI-RGBD_web": mini_rgbd,"syrip": syrip,
               "infanface-public": infanface,"neonatal_robin_polysomnography": neonatal_psg}


def visualize_all(root, reports):
    for name,function in VISUALIZERS.items():
        print("Visualisation " + name,flush=True)
        for figure in function(root,reports):
            plt.close(figure)
