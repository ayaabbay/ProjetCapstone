"""Construit les cinq notebooks source, sans sorties contenant des données."""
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
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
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

NOTEBOOKS=[
 ("01_air400_exploration.ipynb","AIR_400","AIR-400 : vidéos et cibles respiratoires","air400_manifest.csv",'''
from src.data.air400_loader import load_respiration, load_via_csv, load_via_json
from src.data.common import dataset_root
SOURCE = dataset_root("AIR_400", DATA)
display(MANIFEST.groupby(["subject", "role"])["video"].count().unstack(fill_value=0))
paired = MANIFEST[MANIFEST["paired"]]
display(paired[["video", "signal_samples", "frames", "frame_sample_difference", "signal_fs_source", "preparation_status"]].head(15))
item = paired.iloc[0]
label = load_respiration(SOURCE / item["label"])
print("HDF5 :", {k: v for k, v in label.items() if k != "signal"})
print("Signal :", label["signal"].shape, "valeurs finies :", np.isfinite(label["signal"]).all())
display(pd.read_csv(REPORTS / "air400_via_intervals.csv").head(10))
display(pd.read_csv(REPORTS / "air400_subject_provenance.csv"))
display(pd.read_csv(REPORTS / "air400_timebase_review.csv").head(15))
display(json.loads((REPORTS / "air400_phase2_readiness.json").read_text()))
''',"air400", "Comparer les versions VIA avant de choisir une référence. Les pics de cible sont comparés aux débuts VIA sous une hypothèse à 10 Hz, sans rééchantillonnage ni affirmation d'une fréquence d'acquisition. Les tracés HDF5 gardent un axe en indices. Les noms S013_1…S013_6 relient potentiellement S05…S10 : les dossiers ne sont pas des identités indépendantes prouvées. Aucun split n'est créé ; la provenance doit être confirmée avant entraînement."),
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
''',"syrip", "Préserver les splits officiels. validate_infant correspond à Test100 dans le dépôt, et ne doit pas servir au réglage des hyperparamètres. train_pre_infant comprend des personnes COCO. Respecter les masques de visibilité ; les yeux et oreilles absents ne sont pas des cibles à (0,0). Pas de fusion MINI/SyRIP automatique."),
 ("04_infanface_exploration.ipynb","infanface-public","InfAnFace : 68 landmarks et attributs d'occlusion","infanface_manifest.csv",'''
from src.data.infanface_loader import load_labels, landmarks, image_path
labels = load_labels(DATA)
print("Annotations :", labels.shape, "points par visage :", landmarks(labels.iloc[0]).shape)
display(labels.groupby(["partition", "subpartition"]).size().rename("images").to_frame())
display(labels.groupby("partition")[["turned", "occluded", "expressive", "tilted"]].sum())
display(pd.read_csv(REPORTS / "infanface_issues.csv"))
print("Premier fichier image présent :", image_path(labels.iloc[0], DATA).is_file())
''',"infanface", "Les images sont présentes. L'occlusion est une propriété de l'image, pas un masque de visibilité par landmark. Conserver train/test et Common/Challenging. La licence locale limite l'usage à la recherche non commerciale et exclut l'incorporation dans un produit ; ne pas déduire une validation médicale."),
 ("05_neonatal_psg_exploration.ipynb","neonatal_robin_polysomnography","Robin : signaux EDF et événements respiratoires","neonatal_psg_manifest.csv",'''
from src.data.neonatal_psg_loader import read_edf_header, load_annotations, read_segment
from src.data.common import dataset_root
SOURCE = dataset_root("neonatal_robin_polysomnography", DATA)
item = MANIFEST[MANIFEST["edf_local"] & MANIFEST["annotations_local"]].iloc[0]
header = read_edf_header(SOURCE / item["edf"])
display(pd.DataFrame(header["channels"])[["label", "unit", "native_sfreq_hz", "respiratory_candidate"]])
events = load_annotations(SOURCE / item["annotations"], header)
display(events.head(10))
display(pd.read_csv(REPORTS / "neonatal_psg_checks.csv"))
display(pd.read_csv(REPORTS / "neonatal_psg_event_distribution.csv"))
print("Les segments sont lus canal par canal à leur fréquence native ; le lecteur refuse le mélange de fréquences sans convention explicite.")
''',"neonatal_psg", "Les contrôles temporels utilisent l'origine EDF sans décalage arbitraire. Examiner tous les événements hors plage avant de créer des fenêtres supervisées. Cette cohorte physiologique Robin demeure distincte des vidéos : elle ne fournit aucune supervision d'apnée synchronisée avec une webcam.")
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
