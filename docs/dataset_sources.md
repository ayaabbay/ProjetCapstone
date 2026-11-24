# Sources primaires consultées — 5 novembre 2026

Ces liens documentent les formats et le contexte scientifique. Aucun dataset ni modèle supplémentaire n'a été téléchargé. Les observations chiffrées du rapport proviennent des fichiers locaux, pas des effectifs annoncés en ligne.

| Jeu | Source primaire | Informations utiles et limites de la vérification |
|---|---|---|
| AIR-400 | [Dépôt des auteurs](https://github.com/michaelwwan/air-400) | Le nom AIR-400 désigne AIR-125 + une extension de 275 clips, 10 sujets supplémentaires. Les identifiants S01… sont indépendants entre les deux jeux. Le dossier fourni correspond à la structure de l'extension. Le dépôt est MIT ; le dossier de données local ne contient pas de licence dédiée. Ne pas déduire les droits des vidéos à partir de la seule licence du code. |
| AIR-400 | [Lecteur officiel](https://raw.githubusercontent.com/michaelwwan/air-400/main/dataloaders/air400_dataset.py), [base du lecteur](https://raw.githubusercontent.com/michaelwwan/air-400/main/dataloaders/base_dataset.py) | Appariement par nom dans `out/`, prise du FPS vidéo, puis interpolation des labels à la longueur vidéo. Cette convention de prétraitement ne prouve pas l'alignement précis des annotations locales. Notre audit ne l'applique pas. |
| MINI-RGBD | [Page Fraunhofer](https://www.iosb.fraunhofer.de/de/kompetenzen/bildauswertung/objekterkennung/sensornetze/bewegungsanalyse.html), [article original](https://obj-web.iosb.fraunhofer.de/content/sensornetze/bewegungsanalyse/Hesse-MINI-RGBD-ECCVW2018.pdf) | Nourrissons synthétiques SMIL, mouvements transférés de captures réelles ; 12 séquences annoncées. README décrivant les formats attendu dans l'archive ; absent de la copie locale. |
| MINI-RGBD | [Licence publiée par Fraunhofer](https://obj-web.iosb.fraunhofer.de/content/sensornetze/bewegungsanalyse/mini-rgbd-license.txt) | Creative Commons BY-NC-SA 4.0 ; attribution, usage non commercial et partage sous les mêmes conditions. Le fichier n'est pas présent dans Data. |
| SyRIP | [Dépôt officiel FiDIP](https://github.com/ostadabbas/Infant-Pose-Estimation) | Jeu hybride synthétique/réel, domaine adulte de préentraînement, évaluation Test100 ; la section Licence vise le code non commercial. Les licences détaillées des images COCO et des différentes sources restent à retrouver ; aucune licence globale locale. |
| InfAnFace | `Data/infanface-public/readme.md`, [article des auteurs](https://arxiv.org/abs/2110.08935) | Le README local décrit 410 images, 68 repères Multi-PIE, attributs binaires, partitions officielles ; conditions non commerciales et exclusion de l'incorporation dans un produit. Les images locales ont été vérifiées. |
| Robin PSG | [Notice Zenodo v0.1.1](https://zenodo.org/records/7711137) | 19 enregistrements nocturnes de nouveau-nés atteints de séquence de Robin, EDF + TXT. Aucun fichier de licence local. La rubrique Licence du rendu consulté ne permet pas d'identifier les termes ; licence des données non confirmée. |
| Robin PSG | [Article original PLOS Digital Health](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000678), [code des auteurs](https://github.com/mackelab/neonatal_apnea_prediction) | L'article décrit notamment pression nasale à 200 Hz et efforts thoraciques/abdominaux à 50 Hz. Comparer aux valeurs réellement stockées dans les EDF. La licence de l'article n'est pas la licence du dataset. |

Le PDF WACV 2026 d'AIR-400 a renvoyé HTTP 403 ; la vérification de ce jeu s'appuie sur le README et les lecteurs officiels accessibles. Les noms complets des joints MINI suivent l'ordre SMIL/SMPL et restent à confirmer avec le README manquant ; les correspondances corporelles avec SyRIP sont contrôlées numériquement sur leur provenance commune. Les documents externes ne sont pas une preuve de complétude du téléchargement local.

## Complément de reprise — 6 novembre 2026

Le README AIR-400 et `dataloaders/base_dataset.py` ont été consultés de nouveau. Le code interpole la cible à la longueur vidéo ; l'audit local n'effectue pas cette conversion. Les noms des projets VIA/exports CSV locaux relient potentiellement plusieurs dossiers Sxx à des sessions communes et comportent un conflit dans S04. Cette observation locale ne permet pas de confirmer les identités réelles ni de reprendre sans réserve l'effectif de sujets annoncé par le dépôt. Les tableaux de provenance sont exportés dans les rapports ; aucun dataset supplémentaire ni modèle n'a été téléchargé.

## Synthèse scientifique

Les chemins techniques ci-dessous désignent des artefacts privés du checkout de recherche. Les données, les poids, les visualisations et les manifestes détaillés sont obtenus séparément pour toute reproduction autorisée.

### Estimation de pose SyRIP

Le diagnostic sur quatre images a apparié les quatre boîtes. Après correction de l’inversion du padding entier, la RMSE normalisée reste **0,04747**, au-dessus du seuil **0,03**, et la PCK reste **52/67**. Le décalage maximal corrigé est de **0,1252 px**. Le cas difficile atteint **4/17** points au seuil PCK. Les erreurs préexistent au retour dans le raster source, avec un étirement de la pose et des points hors cadre. Les contrôles par articulation et la preuve avant/après sont conservés dans `reports/finetuning_plan/syrip_diagnostic_assets/`. Une revue indépendante des repères difficiles et une comparaison d’inférence à résolution fixe par essai permettraient d’isoler une partie de cette incertitude.

Sur les mêmes **42 images réelles** de validation historique, COCO atteint **77,91 % AP boîte**, **45,95 % AP OKS**, **64,01 % PCK** et 42/42 appariements. Le premier pilote atteint **62,12 % / 13,81 %** en AP boîte/OKS. L’expérience A abaisse le taux d’apprentissage initial de 0,001 à 0,0001. Elle améliore le premier relevé à 72 pas par rapport au pilote (**23,62 % contre 0,93 % AP OKS**) et finit à **79,19 % AP boîte**, **31,61 % AP OKS** et **57,56 % PCK**. Son meilleur instantané mesuré dépasse son score de fin d’époque à **43,24 %**, sous la référence COCO. Le résultat retient COCO pour la pose. Une expérience B reste proposée pour isoler le rôle des statistiques BatchNorm à taux comparable. Les configurations, métriques, états d’optimisation et checkpoints restent dans `configs/yolo_syrip/`, `reports/finetuning_yolo_syrip/`, `reports/finetuning_syrip_professional/` et `runs/finetuning/`.

### Audit des annotations et des scènes

Les **694** rendus SyRIP appariables localement reprennent à l’identique les **13** points MINI-RGBD renseignés sur la frame source. Les quatre landmarks faciaux absents restent masqués. Les coordonnées d’origine correspondent à la caméra native, dont la projection reproduit les points à **0,0284 px RMSE** sur les frames de contrôle. Le changement de pose et de caméra lors du rendu composite ne se réduit pas à une conversion YOLO. Les données locales ne suffisent pas pour reconstituer la projection de chaque rendu. L’audit a écarté les **854** synthétiques, avec **10** désalignements démontrés, **844** cas incertains et **zéro** réparation validée. [Code de rendu des auteurs](https://raw.githubusercontent.com/ostadabbas/Infant-Pose-Estimation/master/syn_generation/render/image_generation.py)

Le détecteur de décors a relevé **118** paires synthétiques train–validation à forte similarité. La combinaison des liens de décor et de séquence forme une seule composante synthétique. La vue réelle exclut un doublon de scène train–validation et quelques cas d’annotation incertains. Elle admet **139 train et 40 validation**, distincts du pilote historique 143/42. L’entraînement complet reste bloqué. Les données de provenance, mesures, figures et manifestes de décision restent dans `reports/syrip_annotation_repair/` et `reports/finetuning_syrip_full/`. Les **199 références réservées** sont exclues des workflows train/validation.

### Autres jeux et baselines

- **AIR-400**. La vue conserve **271 clips** et **1 897 fenêtres** de huit secondes. La RMSE macroscopique des quatre groupes est **0,064018** pour le CNN, **0,063378** pour la moyenne du train et **0,074365** pour zéro. Les unités HDF5 sont non étalonnées et le CNN ne démontre pas d’amélioration hors groupe sur ce critère. La convention `official_clip_linear` laisse la synchronisation physiologique inconnue. Le protocole, les scores par pli et les vérifications indépendantes sont dans `reports/air400_phase2b/v2/`.
- **MINI-RGBD et InfAnFace**. La vue stricte MINI valide **7 507** frames à 25 joints indexés. Calibration, cadence et interprétation 3D métrique restent non qualifiées. La vue InfAnFace admet **409** images et **68** repères, avec usage de recherche non commercial et provenance parfois incomplète.
- **Robin PSG**. La vue finale comprend **19** paires EDF/TXT et **22 242** fenêtres sur la grille d’indexation auteurs, dont **5 311** provenant de quatre annotations réintégrées. Les fréquences déclarées dans les EDF diffèrent de l’interprétation de la grille auteurs. La synchronisation avec l’horloge physiologique native reste non établie. La vue, le contrat littéral attribué et les contrôles restent dans `reports/preprocessing_final/`, `reports/phase2d/v3/` et `configs/robin_author_clock.json`.

### Chargeur SyRIP 2C

`CheckedDataset` conserve l’ensemble des rôles éligibles si l’appel ne fournit pas de rôle. `SyRIPDataset` filtre ensuite la cohorte et ouvre les JSON référencés dès le constructeur. Trois tests historiques sans rôle atteignent ainsi un chemin réservé. La tâche à traiter séparément consiste à exiger un rôle explicite, filtrer les lignes avant de calculer la liste des JSON, contrôler tous les chemins et refuser le rôle ou chemin réservé avant ouverture. La recette doit utiliser des fixtures synthétiques avec un espion des lectures. Les vues train et validation doivent garder leurs identifiants, masques et géométrie.

En attendant, conserver le garde d’ouverture SyRIP et les quatre désélections suivantes.

- `tests/test_syrip_yolo.py::test_every_label_matches_its_source_including_closed_test_metadata`
- `tests/test_phase2c.py::test_real_pose_batches[SyRIPDataset-shape0-17]`
- `tests/test_phase2c.py::test_seeded_loader_reproducible`
- `tests/test_phase2c.py::test_source_disappears_after_manifest`

### Attribution et redistribution

Ultralytics YOLO11n-Pose est la référence COCO17 épinglée dans `configs/yolo_syrip/finetuning.json`. Le code Ultralytics 8.3.199 et `ultralytics-thop` indiquent AGPL-3.0. L’éditeur propose aussi une voie Enterprise selon le périmètre. Les notices et empreintes de la revue locale restent avec les éléments de phase 4. Le contrat Robin cite le commit et le SHA du code amont, sous licence MIT, et reprend des noms, cadences et expressions littérales. Les droits de la bibliothèque, du checkpoint et des données sont distincts. La licence NANNYCARE reste à choisir avant publication. [Ultralytics](https://www.ultralytics.com/license) · [Code Robin](https://github.com/mackelab/neonatal_apnea_prediction)
