"""Produit uniquement les documents et le notebook de phase 2A à partir de l'audit."""
from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
import xml.etree.ElementTree as ET

import nbformat as nbf
import pandas as pd

from .air400_phase2a_prepare import OUT
from .common import PROJECT_ROOT, check_disk_space, sha256, write_json

OFFICIAL_BASE = "https://raw.githubusercontent.com/michaelwwan/air-400/main/dataloaders/base_dataset.py"
OFFICIAL_READER = "https://raw.githubusercontent.com/michaelwwan/air-400/main/dataloaders/air400_dataset.py"


def make_notebook():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    notebook = nbf.v4.new_notebook(cells=[
        md("# AIR-400 — préparation 2A\n\nAudit figé des fichiers locaux, fenêtres et lots exploratoires. Aucun modèle ni entraînement. Les 600 valeurs HDF5 sont conservées ; leur horloge physiologique n'est pas certifiée. Les quatre MP4 dataless ne sont jamais ouverts."),
        code('''from pathlib import Path
import os, sys, json
ROOT = Path.cwd()
if not (ROOT / "src").is_dir(): ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports/air400_phase2a"
os.environ["MPLCONFIGDIR"] = str(OUT / ".matplotlib")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from src.data.common import dataset_root, check_disk_space, write_json, sha256
from src.data.air400_dataset import AIR400WindowDataset, make_dataloader, validate_partitions, align_targets
from src.data.air400_loader import load_respiration, load_via_csv
source = dataset_root("AIR_400")
manifest = pd.read_csv(ROOT / "reports/air400_clean_manifest.csv")
summary = json.loads((OUT / "preparation_summary.json").read_text())
disk_before = check_disk_space(ROOT)
display(manifest.groupby("video_status").size().rename("clips").to_frame())
display(manifest.loc[~manifest.eligible_exploration, ["video", "exclusion_reason"]])'''),
        md("## Provenance et disponibilité\n\nLes noms de dossiers ne démontrent pas des identités distinctes. Les sessions S03/S04 et S05…S10 restent regroupées ; les nombres suivants sont des clips, pas des nourrissons vérifiés."),
        code('''counts = pd.DataFrame(summary["groups"]).set_index("group_id")[["pairs", "local"]]
display(counts)
ax = counts.rename(columns={"pairs":"paires présentes", "local":"vidéos décodées"}).plot.bar(figsize=(10, 4))
ax.set_ylabel("Clips")
ax.set_xticklabels(["S01", "S02", "S03 + S04", "S05 à S10"], rotation=0)
ax.set_title("Groupes conservateurs de provenance — identités non confirmées")
plt.tight_layout(); plt.show()'''),
        md("## Les 37 désaccords sous l'hypothèse 10 Hz\n\nL'égalité de listes de maxima n'est pas une validation complète des cibles. La simulation gaussienne sert seulement à examiner le mécanisme numérique : aucun signal simulé n'est enregistré ni utilisé comme annotation. Les désaccords restants ne sont pas corrigés."),
        code('''review = pd.read_csv(OUT / "unresolved_37_review.csv")
display(review[["video", "peak_difference_boundary_only", "all_within_one_bin", "binary_gaussian_max_abs_error"]])
row = manifest.set_index("video").loc["S03/2.mp4"]
signal = load_respiration(source / row.label)["signal"]
via = load_via_csv(source / row.via_reference)
starts = via.loc[via.video == "2.mp4", "start_s"].to_numpy()
fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(np.arange(len(signal))/10, signal, label="HDF5 sur une horloge hypothétique 10 Hz")
for j, start in enumerate(starts): ax.axvline(start, color="tab:orange", alpha=.5, label="début VIA" if j == 0 else None)
ax.set_xlim(1.3, 2.8); ax.set_xlabel("Secondes — hypothèse non certifiée")
ax.set_title("S03/2 : deux marqueurs proches, maximum lissé fusionné")
ax.legend(); plt.tight_layout(); plt.show()'''),
        md("## Convention du lecteur officiel\n\nLe lecteur officiel étire le signal entre ses deux extrémités vers toutes les images. Ce choix est reproduit explicitement par `official_clip_linear`. Il ne démontre pas une fréquence HDF5 de 10 Hz. `fixed_rate` reste une analyse de sensibilité nécessitant un `label_hz` explicite, sans extrapolation."),
        code('''row = manifest.set_index("video").loc["S01/11.mp4"]
signal = load_respiration(source / row.label)["signal"]
indices = np.arange(min(int(row.decoded_frames), int(np.floor(59.9*row.fps))+1))
official = align_targets(signal, indices, int(row.decoded_frames), row.fps, alignment="official_clip_linear")
hypothesis = align_targets(signal, indices, int(row.decoded_frames), row.fps, alignment="fixed_rate", label_hz=10.)
fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(indices/row.fps, official, label="interpolation officielle entre extrémités")
ax.plot(indices/row.fps, hypothesis, "--", label="hypothèse 10 Hz, non confirmée")
ax.set_xlim(45, 59.9); ax.set_xlabel("Temps vidéo nominal (s)")
ax.set_ylabel("Cible HDF5 — unités non documentées"); ax.legend()
plt.tight_layout(); plt.show()'''),
        md("## Fenêtres et chargement par lots\n\nExemple technique explicite : fenêtres complètes de 8 s, cadence de sortie vidéo 10 images/s, RGB 96×96, lots de deux, graine 2026. Cette cadence de sortie n'est pas une fréquence d'acquisition des annotations. Les images natives les plus proches et leurs temps effectifs sont renvoyés. Aucune augmentation ni normalisation de cible n'est ajustée sur les données."),
        code('''dataset = AIR400WindowDataset(ROOT / "reports/air400_clean_manifest.csv", source,
    alignment="official_clip_linear", window_s=8., stride_s=8., output_fps=10., image_size=(96,96), verify_hashes=True)
loader = make_dataloader(dataset, batch_size=2, seed=2026, shuffle=False)
batch = next(iter(loader))
assert tuple(batch["video"].shape) == (2,3,80,96,96)
assert tuple(batch["respiration"].shape) == (2,80)
print("Clips :", len(dataset.clips), "fenêtres :", len(dataset), "exclusions :", dataset.exclusions)
print("Vidéo :", tuple(batch["video"].shape), "cible :", tuple(batch["respiration"].shape))
fig, axes = plt.subplots(1,2,figsize=(7,3))
for i, ax in enumerate(axes):
    ax.imshow(batch["video"][i,:,0].permute(1,2,0).numpy())
    ax.set_title(batch["clip_id"][i]); ax.axis("off")
plt.tight_layout(); plt.show()
write_json(OUT / "notebook_batch_check.json", {"clips":len(dataset.clips), "windows":len(dataset),
    "manifest_sha256":sha256(ROOT / "reports/air400_clean_manifest.csv"),
    "video_shape":list(batch["video"].shape), "target_shape":list(batch["respiration"].shape),
    "exclusions":dataset.exclusions, "alignment":"official_clip_linear", "seed":2026,
    "training_started":False, "disk_before":disk_before, "disk_after":check_disk_space(ROOT)})'''),
        md("## Proposition de validation par groupes\n\nDouze combinaisons train/validation/test sont proposées en mémoire : un groupe externe de test, un de validation, les deux autres en entraînement. Aucune partition définitive n'est écrite. Cette proposition ne garantit pas l'indépendance des nourrissons."),
        code('''proposal = json.loads((OUT / "proposed_group_folds.json").read_text())
local = manifest[manifest.eligible_exploration]
for fold in proposal["folds"]:
    parts = {name: local[local.group_id.isin(fold[name+"_groups"])] for name in ("train","validation","test")}
    assert validate_partitions(parts)
print(len(proposal["folds"]), "combinaisons vérifiées sans fuite connue de groupe, chemin ou SHA-256")
print("Prêt pour entraînement validé :", summary["ready_for_training"])
assert not summary["training_started"]'''),
        md("**Bilan :** lecteur et fenêtres utilisables pour un prototype explicitement hypothétique. L'entraînement et une évaluation inter-sujets restent bloqués par l'horloge physiologique non certifiée, l'autorité des versions d'annotations et les identités non résolues. Respecter les groupes avant tout fenêtrage ; aucune partition aléatoire par image."),
    ])
    notebook.metadata.kernelspec = {"display_name":"NANNYCARE AIR-400 2A", "language":"python", "name":"nannycare-air400-2a"}
    nbf.write(notebook, PROJECT_ROOT/"notebooks/06_air400_preparation.ipynb")


def main():
    disk = check_disk_space(PROJECT_ROOT)
    summary = json.loads((OUT/"preparation_summary.json").read_text())
    diagnostic = json.loads((OUT/"unresolved_diagnostics.json").read_text())
    frame = pd.read_csv(PROJECT_ROOT/"reports/air400_clean_manifest.csv")
    tests = ET.parse(OUT/"pytest_results.xml").getroot()
    suites = tests.findall("testsuite") if tests.tag != "testsuite" else [tests]
    checks = {key: sum(int(s.get(key, 0)) for s in suites) for key in ("tests", "failures", "errors", "skipped")}
    write_json(OUT/"verification_summary.json", {"tests": checks, "disk":disk})
    versions = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "pandas", "opencv-python-headless", "h5py", "pytest", "nbclient", "nbformat", "jupyter-client", "ipykernel", "filelock", "fsspec", "networkx", "sympy", "mpmath", "setuptools")}
    dependency_check = OUT/"dependency_check.json"
    if dependency_check.exists():
        versions = json.loads(dependency_check.read_text()).get("package_versions", versions)
    write_json(OUT/"environment.json", {"python":sys.version, "platform":platform.platform(), "packages":versions})
    (PROJECT_ROOT/"requirements-air400.lock.txt").write_text("# Environnement 2A observé ; complément du verrou de phase 1.\n"+"".join(f"{k}=={v}\n" for k,v in sorted(versions.items())))
    write_json(OUT/"official_timebase_evidence.json", {"reviewed_date":"2026-11-06", "repository":"https://github.com/michaelwwan/air-400",
        "sources":[OFFICIAL_BASE,OFFICIAL_READER], "functions":["BaseDataset._preprocess_subjects", "BaseDataset._resample_ppg", "AIR400Dataset.get_raw_data"],
        "formula_zero_based":"label_coordinate = native_frame_index * (n_labels - 1) / (n_decoded_frames - 1)",
        "input": "600 HDF5 values; target_length = number of decoded video frames",
        "native_label_sampling_rate_declared":False, "physiological_synchronization_proven":False,
        "immutable_upstream_commit_captured":False,
        "reproducibility":"Formule indépendante figée dans le lecteur local et testée contre la formule NumPy officielle ; URLs main susceptibles de changer."})
    groups = "\n".join(f"| {g['group_id'].split(':')[-1]} | {g['pairs']} | {g['local']} |" for g in summary["groups"])
    integrity = json.loads((OUT/"integrity_after.json").read_text()) if (OUT/"integrity_after.json").exists() else None
    integrity_text = (f"Contrôle SHA-256 final : {integrity['phase1_results']['hashes_verified']}/78 résultats de phase 1 et {integrity['air400_sources']['hashes_verified']}/1310 fichiers AIR vérifiés. Changements observés : "
                      f"{not (integrity['phase1_results']['no_observed_changes'] and integrity['air400_sources']['no_observed_changes'])}. Les cinq contenus AIR dataless ainsi que le fichier de phase 1 `src/data/__init__.py` (vide, marqué dataless) restent non vérifiables par hash.") if integrity else "Contrôle final d'intégrité à consulter dans air400_phase2a/integrity_after.json après exécution."
    nb = json.loads((OUT/"notebook_execution.json").read_text()) if (OUT/"notebook_execution.json").exists() else {"status":"pending"}
    text = f"""# NANNYCARE — AIR-400, préparation 2A

État : **préparation technique exploitable pour exploration ; entraînement validé non prêt**. Aucun entraînement ni téléchargement de données ou de modèle. Les sorties de phase 1 restent séparées.

## Données réellement vérifiées

- 275 paires MP4/HDF5 présentes ; **271 vidéos intégralement décodées**, {int(frame.decoded_frames.sum())} images contrôlées, dimensions constantes et horodatages OpenCV croissants compatibles avec l'horloge nominale (tolérance 2 ms).
- Quatre MP4 temporairement exclus : `S08/3.mp4`, `S08/11.mp4`, `S08/12.mp4`, `S08/19.mp4`. Les placeholders macOS sont inventoriés sans ouverture ni hydratation. Les copies à suffixe « 2 » ne sont pas substituées.
- 275 signaux `respiration` de 600 valeurs, finis, non constants ; aucun nom interne HDF5 discordant. Aucun attribut explicite de fréquence pour ces cibles. Leurs unités et leur statut de mesure physiologique ne sont pas établis par ces fichiers.
- Un export VIA dataless : `S08/S013_427Feb2025_08h35m04s_export.csv`. L'export local distinct « export 2.csv » est référencé par son propre chemin et SHA-256.
- Le manifeste conserve **toutes les 275 paires**, leurs hash, erreurs, exclusions et statut d'exploration ; `eligible_training=False` et `split=unassigned_pending_review` pour toutes.

## Convention temporelle et versions

Le [lecteur officiel]({OFFICIAL_BASE}) interpole les valeurs HDF5 entre les deux extrémités du clip vers toutes les images décodées. Notre mode explicite `official_clip_linear` applique, en indices partant de zéro, `i × (L−1)/(F−1)`. Ce comportement logiciel ne prouve pas une acquisition des annotations à 10 Hz. Le [lecteur AIR-400]({OFFICIAL_READER}) utilise les fichiers de même nom et arrondit le FPS vidéo ; notre lecteur conserve le FPS observé et les temps effectifs des images retenues. Consulté le 6 novembre 2026, branche main : aucun commit amont immuable n'a pu être capturé ; la formule locale et son test de régression sont figés.

Le choix d'un export VIA de travail est déterministe et indépendant de l'accord avec la cible : CSV local prioritaire, puis chemin lexical ; sinon JSON lexical. Il s'agit d'une **référence d'audit**, pas d'une déclaration d'autorité clinique ni d'une régénération des HDF5. {summary['conflicting_annotation_versions']} clips possèdent des versions dont les listes de débuts diffèrent. `via_version_comparison.csv` conserve chaque comparaison et le hash de sa source.

Sous la seule hypothèse 10 Hz, 238/275 clips ont une version VIA dont les débuts quantifiés correspondent exactement aux maxima HDF5. Les **37 autres** ont été examinés individuellement dans `air400_phase2a/unresolved_37_review.csv` :

- 33 présentent des différences de listes de maxima uniquement aux indices de bord 0/1 ou 598/599 ; 16 ont un appariement 1:1 complet à ±1 indice dans une version. Cela ne démontre pas l'égalité de tous les échantillons.
- Quatre ont aussi des différences de maxima à l'intérieur : `S03/2`, `S04/12`, `S04/23`, `S06/29`.
- Une hypothèse diagnostique d'impulsions binaires quantifiées à 10 Hz puis lissées par une gaussienne sigma=2 indices reproduit {diagnostic['binary_gaussian_exact_within_1e_7']}/37 signaux à 1e−7 près. `S03/2` illustre des marqueurs proches dont les maxima fusionnent ; `S04/12` et `S06/29` sont également reproduits avec la convention binaire (plusieurs marqueurs dans un même bin comptent une fois). `S04/23` conserve un désaccord en fin de clip. Ces résultats sont des indices sur la fabrication des cibles, **pas une preuve d'horloge ni une correction**. Aucun signal diagnostique n'est sauvegardé ou utilisé comme cible.
- Les désaccords restants, dont `S09/6`, nécessitent une revue des bordures et versions avec la procédure de génération originale. Ne pas qualifier automatiquement les 37 HDF5 de corrompus.

`fixed_rate` accepte seulement une fréquence explicitement fournie ; aucune valeur par défaut, aucun padding ni extrapolation. Une expérience devra déclarer la convention avant l'évaluation. Une analyse de sensibilité entre conventions ne remplace pas la confirmation de la synchronisation.

## Provenance

| Groupe conservateur | Paires | Vidéos locales validées |
| --- | ---: | ---: |
{groups}

S01 porte l'indice VIA S03 ; S02 l'indice S08. S03 et S04 partagent S09 ; dans S04, le nom de projet S05_2 contredit le nom CSV S09_2. S05…S10 portent tous S013 avec des suffixes de session. Ces indices appartiennent à l'espace des annotations : ils ne doivent pas être assimilés automatiquement aux numéros de dossiers. Le [README officiel](https://github.com/michaelwwan/air-400#readme) décrit dix sujets pour AIR-400 ; les identités des fichiers locaux restent non confirmées. Les quatre groupes sont une précaution contre les liens connus ; des liens supplémentaires restent possibles.

## DataLoader et reproductibilité

`src/data/air400_dataset.py` lit MP4 et HDF5 à la demande. Fenêtres complètes avant mise en lot, RGB ramené à [0,1], cible brute float32, aucun ajustement statistique sur l'ensemble des données. Valeurs par défaut : fenêtre/stride 8 s, sortie vidéo 10 images/s, taille 96×96. Formes : vidéo `[B,3,T,H,W]`, cible `[B,T]`, indices natifs et temps vidéo renvoyés. La sélection de l'image native la plus proche peut rendre les temps effectifs légèrement irréguliers à 15 FPS ; ils sont fournis et doivent être pris en compte par une future métrique fréquentielle. Aucun ROI anatomique n'est encore validé.

L'alignement est obligatoire à la construction. Les fichiers indisponibles sont exclus explicitement ; toute disparition après initialisation provoque une erreur. `verify_hashes=True` vérifie le manifeste contre les sources. La graine du générateur et des workers est explicite ; aucune augmentation aléatoire. `num_workers=0` est le défaut vérifié ; la reproductibilité entre versions, matériels et décodeurs n'est pas garantie. Les groupes et hash sont vérifiés avant tout fenêtrage. L'environnement observé est enregistré dans `requirements-air400.lock.txt` et `air400_phase2a/environment.json`.

```python
from src.data.air400_dataset import AIR400WindowDataset, make_dataloader
from src.data.common import dataset_root
dataset = AIR400WindowDataset('reports/air400_clean_manifest.csv', dataset_root('AIR_400'),
    alignment='official_clip_linear', verify_hashes=True)
loader = make_dataloader(dataset, batch_size=2, seed=2026)
batch = next(iter(loader))  # exploration technique ; aucun modèle
```

## Vérifications et exécution

Tests : {checks['tests']}, échecs {checks['failures']}, erreurs {checks['errors']}, ignorés {checks['skipped']}. Ils couvrent formule d'alignement, absence d'extrapolation, bornes temporelles, appariement HDF5, dimensions, reproductibilité, indisponibilité et fuites par groupe/chemin/hash ; les tests de phase 1 sont aussi rejoués. Notebook 06 : **{nb['status']}** ; copie avec sorties dans `notebooks/executed/06_air400_preparation.ipynb`.

{integrity_text}

Espace disponible initial : {summary['disk_checks'][0]['free_bytes']/1024**3:.2f} Gio ; minimum pendant l'audit : {min(v['free_bytes'] for v in summary['disk_checks'])/1024**3:.2f} Gio ; dernier contrôle : {disk['free_bytes']/1024**3:.2f} Gio. Garde d'arrêt à 2 Gio ; aucun nettoyage automatique. Les sorties sont légères ; aucune copie vidéo ni cache de fenêtres. PyTorch a été ajouté au `.venv` existant, sans installation de modèle. Le téléchargement pip a d'abord échoué dans le sandbox (résolution réseau), puis l'installation autorisée a réussi. Les imports initiaux ont été lents. La commande générique `pip check` restait sans résultat et a été interrompue ; son validateur interne a ensuite contrôlé les 120 paquets installés : aucune dépendance manquante, aucun conflit ni erreur de métadonnées (`dependency_check.json`). Le démarrage Jupyter par socket IPC est interdit dans le sandbox (`Operation not permitted`) ; l'exécution locale TCP sur 127.0.0.1 a été relancée avec autorisation. L'espace disque disponible est celui du volume du Mac ; ces restrictions du sandbox ne signalaient pas un disque saturé.

Commandes reproductibles depuis la racine, sans toucher aux sorties de phase 1 :

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m src.data.air400_phase2a_prepare --workers 2
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest tests/test_air400_phase2a.py tests/test_loaders.py -q -p no:cacheprovider --junitxml=reports/air400_phase2a/pytest_results.xml
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m src.data.air400_phase2a_report
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/run_air400_preparation_notebook.py --transport tcp
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m src.data.air400_phase2a_integrity --verify
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m src.data.air400_phase2a_report
```

La référence d'intégrité 2A initiale existe déjà ; ne pas la recréer. Les commandes d'audit régénèrent uniquement les sorties 2A. Aucun manifeste train/validation/test définitif n'a été créé.

## Décision pour l'entraînement futur

**Non prêt pour un entraînement présenté comme validé et une évaluation inter-sujets.** Le lecteur peut servir à des essais techniques explicitement hypothétiques. Restent à confirmer : procédure de création des cibles/horloge, autorité des annotations divergentes, identités ou portée admise des groupes, puis gel du protocole et de ses partitions. Voir `air400_split_strategy.md`. L'absence des quatre clips peut être assumée dans un protocole versionné limité aux 271 ; elle n'oblige pas à télécharger les fichiers.
"""
    (PROJECT_ROOT/"reports/air400_preparation.md").write_text(text, encoding="utf-8")
    strategy = f"""# AIR-400 — stratégie de partitions 2A

**Aucun manifeste train/validation/test définitif créé.** `air400_clean_manifest.csv` est un inventaire de paires, avec exclusions et groupe, pas une partition d'entraînement. Tous les statuts de partition restent non assignés.

## Pourquoi ne pas figer un split

Les indices VIA relient plusieurs dossiers et présentent un conflit dans S04. Aucune table locale de sujets/session/source ne certifie l'indépendance des nourrissons. L'autorité des versions et la synchronisation physique ne sont pas établies. Une séparation aléatoire de clips ou d'images pourrait placer des observations liées de part et d'autre du test. Le découpage officiel par nom de dossier ne lève pas ces ambiguïtés locales.

| Groupe à conserver intégralement | Paires | Vidéos utilisables localement |
| --- | ---: | ---: |
{groups}

## Proposition exploratoire, sans indépendance inter-sujets certifiée

`air400_phase2a/proposed_group_folds.json` décrit **12 combinaisons proposées**, non figées : quatre choix de groupe externe de test ; pour chacun, trois choix de groupe de validation interne et les deux groupes restants d'entraînement. Elles sont générées sans tirage aléatoire. Les tests et le notebook vérifient les groupes, chemins et hash sur chaque combinaison, sans écrire de partitions ni entraîner de modèle.

1. Déclarer et figer la convention d'alignement, les exclusions et l'autorité des cibles avant toute évaluation. Conserver les SHA-256 des données et du manifeste.
2. Affecter les clips aux groupes avant le fenêtrage ; garder chaque groupe entier dans une partition. Ne jamais utiliser une frame d'un clip dans un autre rôle.
3. Si la portée « généralisation entre groupes de provenance connus » est retenue, utiliser les plis externes avec validation interne ; sélectionner les hyperparamètres uniquement en interne. Les résultats de test ne servent pas au choix des paramètres ni de la convention temporelle.
4. Calculer les métriques par clip puis par groupe et présenter les quatre résultats externes séparément, avec leurs effectifs. Éviter de traiter les fenêtres corrélées comme des sujets indépendants. Définir à l'avance l'agrégation des validations internes ; ne pas retenir celle ayant le meilleur test.
5. Apprendre toute normalisation future sur le train uniquement. Contrôler de nouveau les groupes/vidéos/hash avec `validate_partitions` avant de construire les DataLoader. La détection de quasi-duplicats et les identités réelles restent hors de la preuve actuelle.

## Limites

Quatre groupes seulement, dont un contenant 176/271 vidéos : forte asymétrie et variance entre plis. Absence de lien connu ne prouve pas une identité distincte entre les groupes. Les quatre contenus exclus peuvent introduire une sélection. Les métriques quantifieraient l'accord avec les cibles HDF5 et une convention d'interpolation déclarée, pas une mesure clinique étalonnée. Aucun résultat ne pourra être annoncé comme test inter-sujets vérifié sans provenance supplémentaire. Aucune comparaison stricte à un benchmark officiel n'est revendiquée.

Pour une future évaluation inter-sujets défendable, obtenir une table de correspondance fiable entre sujets réels, sources et sessions, la procédure de génération des HDF5 et la version d'annotations retenue. Recalculer alors les groupes et figer les partitions avant l'entraînement. Aucun nouveau dataset n'est nécessaire pour mener cette revue documentaire.
"""
    (PROJECT_ROOT/"reports/air400_split_strategy.md").write_text(strategy, encoding="utf-8")
    notebook_path = PROJECT_ROOT/"notebooks/06_air400_preparation.ipynb"
    if not notebook_path.exists():
        make_notebook()
    files = [PROJECT_ROOT/name for name in ("requirements-air400.txt", "requirements-air400.lock.txt", "src/data/air400_dataset.py", "src/data/air400_phase2a_prepare.py", "src/data/air400_phase2a_report.py", "src/data/air400_phase2a_integrity.py", "scripts/run_air400_preparation_notebook.py", "tests/test_air400_phase2a.py", "notebooks/06_air400_preparation.ipynb")]
    write_json(OUT/"implementation_hashes.json", {str(p.relative_to(PROJECT_ROOT)):sha256(p) for p in files})
    print({"report":"reports/air400_preparation.md", "tests":checks, "notebook":nb["status"]})


if __name__ == "__main__":
    main()
