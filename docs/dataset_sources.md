# Sources primaires consultées — 5 novembre 2026

Ces liens documentent les formats et le contexte scientifique. Aucun dataset ni modèle supplémentaire n'a été téléchargé. Les observations chiffrées du rapport proviennent des fichiers locaux, pas des effectifs annoncés en ligne.

| Jeu | Source primaire | Informations utiles et limites de la vérification |
|---|---|---|
| MINI-RGBD | [Page Fraunhofer](https://www.iosb.fraunhofer.de/de/kompetenzen/bildauswertung/objekterkennung/sensornetze/bewegungsanalyse.html), [article original](https://obj-web.iosb.fraunhofer.de/content/sensornetze/bewegungsanalyse/Hesse-MINI-RGBD-ECCVW2018.pdf) | Nourrissons synthétiques SMIL, mouvements transférés de captures réelles ; 12 séquences annoncées. README décrivant les formats attendu dans l'archive ; absent de la copie locale. |
| MINI-RGBD | [Licence publiée par Fraunhofer](https://obj-web.iosb.fraunhofer.de/content/sensornetze/bewegungsanalyse/mini-rgbd-license.txt) | Creative Commons BY-NC-SA 4.0 ; attribution, usage non commercial et partage sous les mêmes conditions. Le fichier n'est pas présent dans Data. |
| SyRIP | [Dépôt officiel FiDIP](https://github.com/ostadabbas/Infant-Pose-Estimation) | Jeu hybride synthétique/réel, domaine adulte de préentraînement, évaluation Test100 ; la section Licence vise le code non commercial. Les licences détaillées des images COCO et des différentes sources restent à retrouver ; aucune licence globale locale. |


## Synthèse scientifique

Les chemins techniques ci-dessous désignent des artefacts privés du checkout de recherche. Les données, les poids, les visualisations et les manifestes détaillés sont obtenus séparément pour toute reproduction autorisée.

### Estimation de pose SyRIP

Le diagnostic sur quatre images a apparié les quatre boîtes. Après correction de l’inversion du padding entier, la RMSE normalisée reste **0,04747**, au-dessus du seuil **0,03**, et la PCK reste **52/67**. Le décalage maximal corrigé est de **0,1252 px**. Le cas difficile atteint **4/17** points au seuil PCK. Les erreurs préexistent au retour dans le raster source, avec un étirement de la pose et des points hors cadre. Les contrôles par articulation et la preuve avant/après sont conservés dans `reports/finetuning_plan/syrip_diagnostic_assets/`. Une revue indépendante des repères difficiles et une comparaison d’inférence à résolution fixe par essai permettraient d’isoler une partie de cette incertitude.

Sur les mêmes **42 images réelles** de validation historique, COCO atteint **77,91 % AP boîte**, **45,95 % AP OKS**, **64,01 % PCK** et 42/42 appariements. Le premier pilote atteint **62,12 % / 13,81 %** en AP boîte/OKS. L’expérience A abaisse le taux d’apprentissage initial de 0,001 à 0,0001. Elle améliore le premier relevé à 72 pas par rapport au pilote (**23,62 % contre 0,93 % AP OKS**) et finit à **79,19 % AP boîte**, **31,61 % AP OKS** et **57,56 % PCK**. Son meilleur instantané mesuré dépasse son score de fin d’époque à **43,24 %**, sous la référence COCO. Le résultat retient COCO pour la pose. Une expérience B reste proposée pour isoler le rôle des statistiques BatchNorm à taux comparable. Les configurations, métriques, états d’optimisation et checkpoints restent dans `configs/yolo_syrip/`, `reports/finetuning_yolo_syrip/`, `reports/finetuning_syrip_professional/` et `runs/finetuning/`.

### Audit des annotations et des scènes

Les **694** rendus SyRIP appariables localement reprennent à l’identique les **13** points MINI-RGBD renseignés sur la frame source. Les quatre landmarks faciaux absents restent masqués. Les coordonnées d’origine correspondent à la caméra native, dont la projection reproduit les points à **0,0284 px RMSE** sur les frames de contrôle. Le changement de pose et de caméra lors du rendu composite ne se réduit pas à une conversion YOLO. Les données locales ne suffisent pas pour reconstituer la projection de chaque rendu. L’audit a écarté les **854** synthétiques, avec **10** désalignements démontrés, **844** cas incertains et **zéro** réparation validée. [Code de rendu des auteurs](https://raw.githubusercontent.com/ostadabbas/Infant-Pose-Estimation/master/syn_generation/render/image_generation.py)

Le détecteur de décors a relevé **118** paires synthétiques train–validation à forte similarité. La combinaison des liens de décor et de séquence forme une seule composante synthétique. La vue réelle exclut un doublon de scène train–validation et quelques cas d’annotation incertains. Elle admet **139 train et 40 validation**, distincts du pilote historique 143/42. L’entraînement complet reste bloqué. Les données de provenance, mesures, figures et manifestes de décision restent dans `reports/syrip_annotation_repair/` et `reports/finetuning_syrip_full/`. Les **199 références réservées** sont exclues des workflows train/validation.

### MINI-RGBD

La vue stricte valide **7 507** frames à 25 joints indexés. Les partitions séparent les séquences et préservent la provenance conjointe MINI/SyRIP. Les résultats figurent dans `reports/phase2d/v3/`. La cadence, la calibration, les unités 3D et la correspondance anatomique complète restent à établir.

### Chargeur SyRIP 2C

`SyRIPDataset` exige `role="train"` ou `role="validation"` avant de lire un fichier d’annotations. Les références réservées restent disponibles dans les manifestes historiques pour les contrôles de provenance. Voir le README pour la sélection de tests train et validation.

### Attribution et redistribution

Ultralytics YOLO11n-Pose est la référence COCO17 épinglée dans `configs/yolo_syrip/finetuning.json`. Le code Ultralytics 8.3.199 et `ultralytics-thop` indiquent AGPL-3.0. L’éditeur propose aussi une voie Enterprise selon le périmètre. Les notices et empreintes de la revue locale restent avec les éléments de phase 4. Les droits de la bibliothèque, du checkpoint et des données sont distincts. La licence NANNYCARE reste à choisir avant publication. [Ultralytics](https://www.ultralytics.com/license)
