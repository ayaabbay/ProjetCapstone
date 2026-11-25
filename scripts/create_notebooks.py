"""Construit les deux notebooks source, sans sorties contenant des données."""
import sys
from pathlib import Path

import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

SETUP='''from pathlib import Path
import os, sys

# Fonctionne depuis la racine, notebooks/ ou notebooks/executed/.
PROJECT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src/data").is_dir())
sys.path.insert(0, str(PROJECT))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / "reports/.matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT / "reports/.cache"))
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
get_ipython().run_line_magic("matplotlib", "inline")
from IPython.display import display
from src.data.common import data_root

DATA = data_root()
REPORTS = Path(os.environ.get("NANNYCARE_REPORTS", str(PROJECT / "reports"))).resolve()
assert (REPORTS / "annotation_analysis.json").is_file(), "Exécuter d'abord audit et analyze_datasets.py"
ANALYSIS = json.loads((REPORTS / "annotation_analysis.json").read_text())
pd.set_option("display.max_columns", 20)
print("Sources en lecture seule :", DATA)
'''

NOTEBOOKS = [
    ("02_mini_rgbd_exploration.ipynb","MINI-RGBD_web","MINI-RGBD : modalités RGB/profondeur et joints","mini_rgbd_manifest.csv",'''
from src.data.mini_rgbd_loader import load_sample, load_joints, JOINT_NAMES
display(MANIFEST.groupby("sequence")[["rgb_depth_pose_complete"]].agg(["count", "sum"]))
print("Articulations :", dict(enumerate(JOINT_NAMES)))
item = MANIFEST[MANIFEST["rgb_depth_pose_local_complete"] & MANIFEST["rgb_depth_pose_validated"]].iloc[0].fillna("")
sample = load_sample(item, DATA)
print({key: (value.shape, str(value.dtype)) for key, value in sample.items()})
display(pd.read_csv(REPORTS / "mini_rgbd_issues.csv").head(15))
display(pd.read_csv(REPORTS / "mini_syrip_provenance.csv").head(10))
tposes = pd.read_csv(REPORTS / "mini_rgbd_tpose_manifest.csv")
display(tposes)
print("T-pose : 24 points (0..23). Séquences : 25 (0..24). Aucun ajout ni fusion.")
local_tposes = tposes[tposes["status"] == "ok"]
if len(local_tposes):
    from src.data.common import dataset_root
    tpose = load_joints(dataset_root("MINI-RGBD_web", DATA) / local_tposes.iloc[0]["path"], schema="tpose")
    print("T-pose réellement lue :", tpose.shape)
''',"mini_rgbd", "Les séquences sont synthétiques. Conserver les frames manquantes dans le manifeste ; filtrer explicitement les modalités nécessaires. Ne pas utiliser d'indices de frames comme temps sans fréquence documentée. Les dérivés SyRIP d'une séquence doivent suivre le même groupe."),
    ("03_syrip_exploration.ipynb","syrip","SyRIP : domaines, annotations COCO et provenance","syrip_manifest.csv",'''
from src.data.syrip_loader import load_annotations, keypoints
from src.data.common import dataset_root
SOURCE = dataset_root("syrip", DATA)
display(MANIFEST.groupby(["split", "domain", "source"]).size().rename("images").to_frame())
data = load_annotations(SOURCE / "annotations/person_keypoints_train_infant.json")
print("Keypoints :", data["categories"][0]["keypoints"])
print("Premier exemple :", keypoints(data["annotations"][0]))
display(pd.read_csv(REPORTS / "syrip_annotation_issues.csv").head(15))
links = pd.read_csv(REPORTS / "mini_syrip_provenance.csv")
display(links.groupby("group_id")["mini_annotation_exists"].agg(["count", "sum"]))
''',"syrip", "Préserver les splits officiels. validate_infant correspond à Test100 dans le dépôt, et ne doit pas servir au réglage des hyperparamètres. train_pre_infant comprend des personnes COCO. Respecter les masques de visibilité ; les yeux et oreilles absents ne sont pas des cibles à (0,0). Pas de fusion MINI/SyRIP automatique.")
]


def main():
    directory=ROOT/"notebooks"
    directory.mkdir(exist_ok=True)
    for filename,name,title,manifest,exploration,visualizer,limitations in NOTEBOOKS:
        cells=[nbf.v4.new_markdown_cell(f"# {title}\n\nNANNYCARE — Phase 1, exploration uniquement. Sources conservées en lecture seule. Aucun entraînement."),
               nbf.v4.new_markdown_cell("## 1. Configuration et rapport d'audit"),nbf.v4.new_code_cell(SETUP),
               nbf.v4.new_code_cell(f'MANIFEST = pd.read_csv(REPORTS / "{manifest}", dtype={{"sequence": str, "frame_id": str, "recording": str}})\ndisplay(MANIFEST.head())\ndisplay(ANALYSIS["{name}"])'),
               nbf.v4.new_markdown_cell("## 2. Lecture des annotations et contrôles de cohérence"),nbf.v4.new_code_cell(exploration.strip()),
               nbf.v4.new_markdown_cell("## 3. Exemples et visualisations"),
               nbf.v4.new_code_cell(f'from src.data.visualize import {visualizer}\nfigures = {visualizer}(DATA, REPORTS)\nfor figure in figures:\n    display(figure)\n    plt.close(figure)'),
               nbf.v4.new_markdown_cell("## 4. Préparation et limites\n\n"+limitations),
               nbf.v4.new_code_cell(f'preparation = pd.read_csv(REPORTS / "preparation_metadata.csv")\ndisplay(preparation[preparation["dataset"] == "{name}"].head(10))\nassert not preparation["training_authorized_in_phase1"].any()')]
        notebook=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3 (NANNYCARE)","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.12"}})
        nbf.validate(notebook)
        target=directory/filename
        if target.exists():
            previous=nbf.read(target,as_version=4)
            same=len(previous.cells)==len(cells) and all(old.cell_type==new.cell_type and old.source==new.source for old,new in zip(previous.cells,cells))
            if same:
                print(filename+" — inchangé")
                continue
            # Préserver les identifiants de cellules existantes lors des mises à jour.
            for old,new in zip(previous.cells,cells):
                new.id=old.id
        nbf.write(notebook,target)
        print(filename+" — mis à jour")


if __name__=="__main__":
    main()
