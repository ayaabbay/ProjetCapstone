"""Figures reproductibles ; les images et signaux restent dans les sorties locales ignorées par Git."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd

from .common import dataset_root, output_dir, read_image


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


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


VISUALIZERS = {"MINI-RGBD_web": mini_rgbd, "syrip": syrip}


def visualize_all(root, reports):
    for name,function in VISUALIZERS.items():
        print("Visualisation " + name,flush=True)
        for figure in function(root,reports):
            plt.close(figure)
