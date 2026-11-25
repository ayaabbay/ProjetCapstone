# NANNYCARE — Estimation de pose du nourrisson

Branche personnelle `aya-pose-estimation` · Abbay Aya

Cette branche porte sur les repères corporels et l’analyse expérimentale des postures pendant le sommeil. Le CLI webcam RGB renvoie des détections COCO17 dans le raster d’origine. Le suivi temporel des articulations, la classification des postures et l’intégration avec les autres modules restent à développer. Le système n’a pas de validation clinique.

## Données locales et contrats

| Dataset | Vue de travail | Rôles |
| --- | --- | --- |
| SyRIP · `Data/syrip/` | `reports/phase4/syrip/v1/view_manifest.csv` · pilote COCO17 | 143 train, 42 validation réelles |
| SyRIP · audit des scènes | `reports/syrip_annotation_repair/dataset_manifest_corrected.csv` | 139 train, 40 validation réelles dans une vue distincte |
| MINI-RGBD · `Data/MINI-RGBD_web/` | `reports/phase2d/v3/mini_rgbd_validated_manifest.csv` · RGB, profondeur brute et 25 indices | 5 507 train, 1 000 validation, 1 000 test réservées |

Les lecteurs réutilisent les manifestes et chargent les données à la volée. Les 199 références SyRIP réservées et la séquence MINI 03 restent hors des vérifications train et validation. Le chargeur SyRIP 2C exige un rôle explicite. Les géométries COCO17 et MINI à 25 indices gardent leurs conventions et leurs masques.

`src/data/model_inputs.py` fournit les lots train/validation et l’adaptateur RGB pour les points de pose. Les formes et conventions se trouvent dans `configs/model_input_contracts.json`. La sortie NDJSON du CLI d’inférence fournit boîtes, points et scores en coordonnées image, ainsi que l’identifiant de frame en mode webcam. Ces sorties constituent le point d’intégration de la branche. Les autres modules de l’équipe sont maintenus sur `main`.

Les originaux, partitions, figures, poids et exécutions restent des ressources locales ignorées par Git. Les artefacts historiques mixtes qui documentent les décisions de préparation sont conservés dans `reports/`. [Sources, licences et résultats historiques](docs/dataset_sources.md)

## Environnement local

Python 3.12, PyTorch, NumPy, Pillow, OpenCV et Ultralytics. Le profil pose utilise OpenCV avec interface graphique pour la webcam macOS. Installer un seul fournisseur OpenCV.

```sh
uv venv --python 3.12 .venv
sed '/^opencv-python-headless/d' requirements.txt |
  uv --no-config pip install --default-index https://pypi.org/simple --only-binary :all: \
    --python .venv/bin/python -r - -r configs/yolo_syrip/requirements.finetuning.txt
uv --no-cache pip check --python .venv/bin/python
```

Les dépendances Jupyter du profil permettent d’ouvrir les notebooks SyRIP et MINI-RGBD. Les scripts de préparation et les lectures historiques doivent être choisis en fonction de leur périmètre avant exécution.

## SyRIP · contrôle, évaluation et inférence

Utiliser `weights/yolo11n-pose.pt` avec le SHA-256 fixé dans `configs/yolo_syrip/finetuning.json`. Les scripts d’évaluation et de fine-tuning réutilisent la vue épinglée. Les options d’entraînement demandent une autorisation explicite. Les évaluations écrivent dans un nouveau dossier `runs/finetuning/`.

```sh
.venv/bin/python -B scripts/syrip_train.py check
.venv/bin/python -B scripts/syrip_train.py --help
.venv/bin/python -B scripts/syrip_professional.py --help

.venv/bin/python -B scripts/syrip_evaluate.py --baseline weights/yolo11n-pose.pt \
  --run comparaison-validation

.venv/bin/python -B scripts/syrip_infer.py --baseline weights/yolo11n-pose.pt \
  --image /path/to/authorized-image.jpg

.venv/bin/python -B scripts/syrip_infer.py --baseline weights/yolo11n-pose.pt \
  --webcam 0 --frames 30 --show
```

Pour le contrôle webcam, autoriser la caméra sur macOS et quitter avec Q ou Échap. Les 42 images de validation servent à comparer les checkpoints. Le modèle COCO reste la référence avec 45,95 % d’AP OKS, contre 13,81 % pour le pilote et 31,61 % pour le meilleur checkpoint de fin d’époque de l’expérience A. Les métriques et états de reprise sont conservés dans `reports/finetuning_*/` et `runs/finetuning/`. L’audit a maintenu les rendus synthétiques SyRIP en quarantaine.

## MINI-RGBD · limites du modèle

Le chargeur produit les 25 points 2D indexés, leurs masques, l’affine et les codes de profondeur bruts. Les unités métriques et la correspondance anatomique complète restent à démontrer. Le backbone de pose, la tête à 25 sorties et la boucle de fine-tuning restent à sélectionner ou implémenter.

## Vérifications sans test réservé

Le garde du chargeur SyRIP protège les appels train et validation. Certains tests de reproductibilité historiques sont conservés pour vérifier, sur autorisation distincte, les références de test et les fichiers de récupération. La suite train/validation utilise la sélection suivante.

```sh
.venv/bin/python -B -m pytest -q -p no:cacheprovider \
  -k 'not including_closed_test_metadata and not all_recovered_annotations_hashes_schema_and_scope and not each_recovered_file_has_original_hash and not real_strict_multimodal_batch_geometry_and_seed and not (real_mini_strict_batches_inverse_geometry_and_seed and test-1000)'
```
