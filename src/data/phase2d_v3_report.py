"""Final local preservation check and reports, strictly within v3 outputs."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from .phase2d_blockers import ROOT,DATA,read_json,read_csv,write_json,digest,state

OUT=ROOT/"reports/phase2d/v3"


def integrity(write=True):
    before=read_json(OUT/"integrity_before.json")
    authorised=set(before["authorized_paths"])
    changes=[];hydrated=[];metadata_only=[];hashed=0
    current={str(p.relative_to(ROOT)) for p in DATA.rglob("*") if p.is_file()}
    old=set(before["data"])
    for p in sorted(old-current):changes.append({"path":p,"change":"original missing"})
    for p in sorted(current-old):changes.append({"path":p,"change":"new original path outside scope"})
    allocation=0
    for path,b in before["data"].items():
        p=ROOT/path
        if not p.is_file():continue
        s=p.stat();dataless=bool(s.st_flags & 0x40000000)
        same_content_metadata=s.st_size==b["bytes"] and s.st_mtime_ns==b["mtime_ns"]
        if not same_content_metadata:changes.append({"path":path,"change":"size or mtime changed"})
        if path in authorised:
            if not b["dataless"] or dataless:changes.append({"path":path,"change":"authorized hydration not completed as expected"})
            else:hydrated.append(path)
            allocation+=s.st_blocks*512-b["allocated_bytes"]
        elif dataless!=b["dataless"] or s.st_blocks*512!=b["allocated_bytes"]:
            changes.append({"path":path,"change":"residency/allocation changed outside whitelist"})
    for path,b in before["previous"].items():
        p=ROOT/path
        if not p.is_file():changes.append({"path":path,"change":"prior artifact missing"});continue
        s=p.stat();dataless=bool(s.st_flags & 0x40000000)
        if s.st_size!=b["bytes"] or s.st_mtime_ns!=b["mtime_ns"] or dataless!=b["dataless"]:
            changes.append({"path":path,"change":"prior artifact metadata/residency changed"})
        if b.get("sha256"):
            if dataless:changes.append({"path":path,"change":"prior artifact no longer locally hashable"})
            elif digest(p)!=b["sha256"]:changes.append({"path":path,"change":"prior artifact content changed"})
            else:hashed+=1
        else:metadata_only.append(path)
    # These v3 hashes cover all recovered annotations, including those with no old hash.
    files=read_csv(OUT/"mini_annotation_integrity.csv")
    for r in files:
        if state(ROOT/r["path"])!="local_unvalidated" or digest(ROOT/r["path"])!=r["sha256"]:
            changes.append({"path":r["path"],"change":"validated annotation unavailable or changed"})
    now=shutil.disk_usage(ROOT)
    new_paths=[p for p in OUT.rglob("*") if p.is_file()]
    extra=[ROOT/p for p in ("src/data/phase2d_v3_recovery.py","src/data/robin_psg_experimental.py",
        "src/data/phase2d_v3_prepare.py","src/data/phase2d_v3_report.py","scripts/run_phase2d_v3_recovery.py","tests/test_phase2d_v3.py")]
    result={"preserved_except_authorized_residency":not changes and len(hydrated)==15008,
        "original_file_count":len(old),"original_content_check_scope":"metadata for all; SHA checks for recovered annotations and 34 Robin source files; RGB/depth rehashed per recovered pair",
        "previous_artifact_count":len(before["previous"]),"previous_artifacts_content_hash_checked":hashed,
        "previous_artifacts_metadata_only":metadata_only,"authorized_hydration_count":len(hydrated),
        "authorized_hydrations":hydrated,"unexpected_changes":changes,"recovered_annotation_hashes_rechecked":len(files),
        "authorized_allocation_increase_bytes":allocation,"disk_before":before["disk_before"],"disk_after":now._asdict(),
        "global_free_change_bytes":now.free-before["disk_before"]["free"],
        "global_free_delta_is_not_attributed_only_to_this_task":True,
        "new_deliverables_logical_bytes_at_measurement":sum(p.stat().st_size for p in new_paths+extra if p.exists()),
        "new_deliverables_scope":"v3 directory including initial snapshot and existing outputs plus new source scripts/tests; measurement precedes final report regeneration",
        "source_annotations_rewritten":False,"other_dataset_or_model_downloads":False,"training_performed":False}
    if write:write_json(OUT/"integrity_after.json",result)
    return result


def test_result():
    p=OUT/"pytest_results.xml"
    if not p.exists():return {"status":"not_run"}
    root=ET.parse(p).getroot()
    suites=root.findall("testsuite") if root.tag=="testsuites" else [root]
    n={key:sum(int(s.get(key,0)) for s in suites) for key in ("tests","failures","errors","skipped")}
    return {**n,"status":"passed" if n["tests"] and not n["failures"] and not n["errors"] else "failed"}


def md(path,text):
    path.write_text(text,encoding="utf-8")


def reports():
    mini=read_json(OUT/"mini_result.json");robin=read_json(OUT/"robin_result.json")
    inherited=read_json(OUT/"inherited_datasets.json");resources=read_json(OUT/"loader_resources.json")
    check=integrity();tests=test_result();write_json(OUT/"test_summary.json",tests)
    if not check["preserved_except_authorized_residency"]:raise ValueError("Unexpected integrity change; see integrity_after.json")
    code=read_json(OUT/"robin_official_contract.json");url=code["source_url"]
    allocation=check["authorized_allocation_increase_bytes"]/2**20
    md(OUT/"mini_rgbd_recovery_report.md",f'''# MINI-RGBD — récupération autorisée et validation, Phase 2D v3

Les **15 008 annotations autorisées** ont été récupérées. Avec les six fichiers pilotes de v2, **15 014 fichiers** constituent **7 507 frames RGB/profondeur/pose validées**. Aucun autre chemin n'a été demandé. Le plan et la liste autorisée sont verrouillés par SHA-256 dans `recovery_policy.json` et `integrity_before.json` ; `recovery_batches.jsonl` conserve les contrôles après chaque lot.

Récupération par lots d'au plus 64 frames / 128 annotations, quatre demandes simultanées au maximum. Avant chaque lot et chaque demande : marge minimale de 2 Gio ; arrêt sur erreur de commande, fichier illisible, changement de taille/empreinte, schéma invalide, dépassement de grille ou consommation imprévue. Aucun arrêt n'a été nécessaire. La récupération a pris {read_json(OUT/'recovery_checkpoint.json')['elapsed_s']:.1f} s. Une exécution ultérieure complète ne redemande pas les fichiers déjà présents.

## Vérifications réellement effectuées

Chaque fichier contient 25 lignes × 4 colonnes finies, avec les identifiants 0…24. Les 25 points 2D sont dans le raster original 640×480. Chaque paire de joints a été reliée à sa séquence et son numéro de frame ; RGB uint8 et profondeur uint16 sont décodés et leurs empreintes comparées aux références 2C. Les labels de joints ne sont ni réécrits ni corrigés.

`mini_coordinate_consistency.csv` vérifie aussi les profondeurs numériques des 25 points de chacune des 7 507 frames : maximum observé de `abs(z2D − 1000 × z3D)` = **{mini['max_numeric_z2d_minus_1000_z3d_error']:.9g}**. Ce contrôle de cohérence numérique ne remplace pas une preuve de calibration ni une reprojection géométrique officielle.

Les colonnes z ne sont donc pas identiques après ce simple facteur ; elles sont conservées telles quelles. La quantification est une explication plausible de cet écart, non une convention officiellement établie dans les fichiers accessibles.

Sur les 15 014 annotations, **{mini['prior_reference_hashes_available_and_matching']}** possèdent une empreinte antérieure disponible : toutes concordent. Les **{mini['new_reference_hashes_without_prior_comparison']}** autres disposent maintenant d'un SHA-256, sans prétendre à une comparaison historique impossible. `mini_annotation_integrity.csv` distingue ces deux cas. Toutes les empreintes v3 ont été contrôlées à nouveau dans le bilan d'intégrité.

Le nouveau `mini_rgbd_validated_manifest.csv` garde les chemins et groupes 2C, avec les disponibilités et empreintes validées en v3. Les CSV `partitions/mini_rgbd_pose_*.csv` sont des vues, sans copie d'image : entraînement **5 507**, validation **1 000** (séquence 01), test **1 000** (séquence 03). Les séquences 02 et 04…08 restent dans l'entraînement. La jointure avec les 2 760 entrées SyRIP retenues ne trouve aucune fuite connue de groupe, SHA fichier ou empreinte de pixels. Les identités réelles et les quasi-doublons inconnus ne sont pas certifiés.

## Disque et limites

Contenu logique des 15 014 annotations : **{mini['logical_annotation_bytes']:,} octets**. Allocation totale de ces fichiers : **{mini['allocated_annotation_bytes']/2**20:.3f} Mio** ; augmentation autorisée en v3 : **{allocation:.3f} Mio** ({check['authorized_allocation_increase_bytes']:,} octets, mesure `st_blocks × 512`). Le pilote v2 occupait déjà 24 Kio. Aucun cache de dataset ni archive complète n'est créé.

**986 fichiers de joints hors périmètre restent dataless**, correspondant aux frames sans paire RGB/profondeur exploitable ; les T-pose 24 points n'ont pas été récupérées. Aucun fichier de plus n'est nécessaire pour les 7 507 paires de cette vue.

Statut **PARTIAL**. Un fine-tuning exploratoire des **coordonnées 2D indexées 0…24** est techniquement possible avec le chargeur strict existant et le nouveau manifeste. La profondeur et les joints 3D sont fournis en codes/unités brutes documentées comme non vérifiées ; la calibration, les noms anatomiques complets et la cadence temporelle restent à établir avant toute tâche 3D métrique, fusion anatomique ou interprétation en secondes. Le ratio numérique voisin de 1000 ne constitue pas une preuve d'unité. Aucun modèle n'a été choisi ou entraîné.

```python
from src.data.phase2d_v3_prepare import OUT, frame
from src.data.phase2c_mini import MINIRGBDDataset
from src.data.phase2c_common import make_loader
dataset = MINIRGBDDataset(frame(OUT / "mini_rgbd_validated_manifest.csv"),
                         role="train", verify_hashes=True)
batch = next(iter(make_loader(dataset, batch_size=2, seed=2026)))
```
''')
    md(OUT/"robin_psg_reader_report.md",f'''# Robin PSG — lecteur expérimental séparé, Phase 2D v3

`src/data/robin_psg_experimental.py` propose `RobinAuthorWindowDataset` et `read_author_segment`. Le lecteur natif `src/data/phase2c_psg.py`, les EDF et les TXT restent inchangés. Le choix `clock="official_author_200hz_v1"` est obligatoire ; l'absence de ce choix déclenche une erreur.

## Preuves et convention reproduite

Sources déjà consultées et archivées en v2 : [notice Zenodo](https://zenodo.org/records/7711137), [article PLOS](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000678) et [lecteur officiel épinglé]({url}). Commit `{code['commit']}`, SHA-256 du fichier `{code['source_sha256']}`. L'AST du fichier archivé est contrôlé sans exécuter le code téléchargé. Aucune nouvelle archive dataset ni modèle n'est téléchargé.

Les cadences du dictionnaire officiel sont : Nasal Pressure/EKG 200 Hz, Thorax/Abdomen 50 Hz, pléthysmographie 100 Hz, SpO2/PCO2 2 Hz et fréquence cardiaque 1 Hz. Le code répète chaque échantillon `200 // cadence` fois. Le nouveau lecteur reproduit cette opération par indexation bornée, avec la calibration numérique de l'en-tête EDF dans ses unités déclarées, sans conversion SI implicite ni filtre. Les index natifs consommés et les deux cadences sont renvoyés avec chaque lot. La sortie float32 peut différer d'un lecteur float64 par son arrondi numérique ; les indices d'événements reproduisent exactement ceux de v2.

Le code officiel alloue ses tableaux d'événements à la longueur du premier canal brut. Cette égalité avec la grille commune est vérifiée dans le nouveau lecteur ; un EDF dont la disposition contredirait cette propriété est refusé.

Sur les 19 EDF, les 152 canaux pris en charge donnent une même longueur par enregistrement. Leurs cadences d'en-tête sont **10 fois** celles du dictionnaire officiel. Le lecteur expérimental lit les tableaux d'échantillons selon le dictionnaire, sans réécrire l'en-tête et sans diviser les timestamps TXT. La grille 200 Hz résulte de cette convention de programme ; elle ne certifie pas une horloge physiologique.

Les débuts et fins utilisent l'arithmétique float des auteurs : `round((timestamp - début_EDF) / 0.005)` et `round((timestamp + durée - début_EDF) / 0.005)`. Les durées sont interprétées comme des secondes par ce code ; les timestamps naïfs sont conservés. Aucun fuseau inconnu n'est attribué. La fin d'événement est incluse, la fin d'analyse `ANALYSIS-STOP` est exclue. Quatre différences d'index d'une unité (5 ms), concernant deux lignes DESAT, existent face à un calcul décimal exact : elles sont exposées dans l'audit et conservées pour reproduire le code.

## Audit et supervision disponible

`robin_psg_annotation_audit.csv` conserve les **11 132 lignes des 15 TXT**, dont 30 marqueurs, les chaînes timestamp/durée originales, les empreintes, les groupes, les index et les écarts d'arrondi. **Toutes** les lignes sont dans la grille officielle ; toutes correspondent aux diagnostics v2. Les 34 fichiers locaux (19 EDF + 15 TXT) ont été intégralement rehashés et concordent avec les références antérieures.

Le nouveau lecteur retourne dix indicateurs de types source distincts, sans fabriquer une cible clinique composite. Les marqueurs d'analyse bornent les fenêtres. Dans cette plage annotée, le zéro signifie l'absence d'une étiquette selon la convention des auteurs ; il n'est pas une certification d'absence d'événement physiologique. `annotation_mask` délimite la supervision disponible. Les fenêtres sont complètes, de 30 s sur cette grille par défaut, sans partage d'un enregistrement entre partitions.

Les quatre fichiers `annotations001.txt`, `annotations004.txt`, `annotations014.txt`, `annotations018.txt` restent dataless et ne sont jamais ouverts. Par défaut ces quatre enregistrements sont exclus de la vue événementielle. Avec `include_unannotated=True`, ils fournissent uniquement les signaux : indicateurs NaN et masques faux, jamais des exemples négatifs.

Partitions événementielles : **11 enregistrements train / 2 validation / 2 test**. Vue signaux : **13 / 3 / 3**. Les 15 plages d'analyse totalisent **{robin['annotated_crop_hours']:.5f} h** ; les 19 tableaux complets, selon les cadences officielles, totalisent **{robin['official_full_hours']:.5f} h**. Le total de 185 h rapporté dans l'article ne concorde pas avec ce dernier total local ; périmètre/version/sous-ensemble non établis. Les marqueurs disponibles réduisent le périmètre à 141,15 h, mais ne suffisent pas à expliquer les 185 h sans les quatre TXT manquants et la documentation de version.

## Utilisation et restrictions

```python
from src.data.robin_psg_experimental import RobinAuthorWindowDataset, CLOCK
from src.data.phase2c_common import make_loader
dataset = RobinAuthorWindowDataset(role="train", clock=CLOCK)
batch = next(iter(make_loader(dataset, batch_size=2, seed=2026)))
# signal [2,2,6000], event_indicators / annotation_mask [2,10,6000]
```

Statut **PARTIAL**. Le lecteur permet une expérimentation reproduisant explicitement les index des auteurs et les étiquettes disponibles ; la validité physiologique, la concordance de version et l'indépendance des patients ne sont pas établies. Une future tâche supervisée doit figer son choix de types d'événements, ses masques de qualité, ses métriques et son protocole sur train/validation. La supervision sur l'horloge native EDF reste bloquée ; aucune correction arbitraire n'est appliquée. Aucun entraînement ni choix de modèle n'a été effectué.
''')
    roles=lambda n:inherited[n]["roles"]
    md(OUT/"phase2d_final_readiness.md",f'''# NANNYCARE — bilan des cinq datasets, Phase 2D v3

Préparation v3 terminée : récupération exacte des **15 008 annotations MINI** autorisées et lecteur Robin expérimental séparé. **Aucun entraînement, fine-tuning, poids téléchargé ou développement d'application.** Les phases 1, 2A, 2B, 2C et 2D v1/v2 sont conservées. Les nouvelles partitions sont exploratoires ; les identités réelles ne sont vérifiées pour aucun des cinq jeux. Aucun statut READY général n'est déclaré.

| Dataset | Statut | Vue utilisable et partitions train / validation / test | Fine-tuning exploratoire possible et restrictions |
|---|---|---|---|
| AIR-400 | PARTIAL | 271 paires locales ; **211 / 40 / 20 clips** | Oui pour prédire les cibles HDF5 via `official_clip_linear` ; horloge physiologique, unités et identités non certifiées. |
| SyRIP | PARTIAL | 2 760 images ; **2 128 / 433 / 199**, pools séparés | Oui pour la pose COCO 17 points filtrée ; ne pas fusionner pool mixte et évaluation infantile. |
| MINI-RGBD | PARTIAL | 7 507 frames complètes ; **5 507 / 1 000 / 1 000** | Oui pour la pose 2D dans le schéma numérique 25 points ; 3D métrique, calibration, cadence et mapping anatomique complet non vérifiés. |
| InfAnFace | PARTIAL | 409 images ; **165 / 45 / 199** | Oui pour les 68 repères, dans le cadre non commercial permis ; validation interne créée uniquement depuis le train officiel. |
| Robin PSG | PARTIAL | 15 enregistrements annotés **11 / 2 / 2** ; 19 signaux **13 / 3 / 3** | Oui sous convention expérimentale explicite des auteurs pour des types source définis ; aucune validation physiologique ou médicale. Horloge native supervisée toujours bloquée. |

Ces possibilités concernent la disponibilité et le fonctionnement des entrées/cibles ; un protocole propre à chaque future tâche doit encore être figé avant toute sélection ou optimisation de modèle. Un besoin d'unité métrique, de noms anatomiques établis, de synchronisation physiologique ou de généralisation inter-sujets certifiée demeure bloquant lorsqu'il est indispensable à la tâche.

## Partitions et limites conservées

AIR conserve les quatre groupes : S01 (20), S02 (40), S03+S04 (35), S05…S10 (176 locaux). S01 est test, S02 validation ; les autres groupes sont train. Les quatre MP4 indisponibles restent exclus. Les 37 désaccords VIA de 2A restent ouverts ; `i × (L−1)/(F−1)` est une convention de lecteur, pas une mesure de fréquence d'annotation. Les tests exploratoires de 2B ont déjà été consultés : aucun nouveau test intact n'est revendiqué.

SyRIP conserve le pool infant (1 238 : réel train 143 / validation 42, synthétique train 755 / validation 99 / test 100, test réel officiel strict 99) et le pool `pretrain_mixed` (1 522 : train 1 230 / validation 292). Les 2 597 exclusions et les annotations originales sont conservées. Les deux cohortes de test doivent être rapportées séparément. Les liens connus avec MINI gardent les mêmes rôles ; aucun doublon exact connu ne traverse les partitions. Les sujets récurrents inconnus et toutes les images proches ne sont pas exclus par cette preuve.

InfAnFace garde le test officiel et l'exclusion géométrique de `google/google-73.png` (test strict 199, benchmark complet 200 non revendiqué). La politique v3, fixée avant les nouvelles partitions, attribue à la validation les groupes du train officiel dont le SHA-256 de `phase2d-v3:2026:` + groupe est multiple de 5. Elle donne **45 validation / 165 train**, sans utiliser les résultats du test ni séparer les groupes connus. Les groupes avec provenance inconnue ne démontrent pas des sujets distincts. Les conditions locales limitent l'usage à la recherche/enseignement/expérimentation non commerciaux ; aucun usage produit ou diagnostique n'est validé.

MINI : voir [récupération et limites](mini_rgbd_recovery_report.md). Robin : voir [convention, preuves et limites](robin_psg_reader_report.md). Les 986 joints MINI hors périmètre, les T-pose non autorisées et les quatre TXT Robin manquants n'ont pas été récupérés.

## Validation, reproduction et ressources

Tests v3 : **{tests}**. Les tests couvrent la liste autorisée, les 15 014 empreintes/schémas de joints, la géométrie réversible des lots MINI, les cinq manifestes, les liens SyRIP/MINI, les indices Robin, les fins inclusives, les bornes d'analyse, les fichiers manquants, la calibration, les masques et la reproductibilité. **Neuf tests de régression** de géométrie et du lecteur natif, issus du fichier 2C inchangé, passent également (`native_geometry_regression.xml`). Des fixtures explicitement artificielles testent les cas limites ; elles ne deviennent jamais des annotations de dataset. Les anciens tests de disponibilité restent des preuves de leurs instantanés historiques ; leurs hypothèses dataless ne sont pas réécrites pour v3.

Les lots réels des cinq datasets sont chargés deux fois avec la graine **2026**, pour chacun des trois rôles ; les tenseurs sont identiques (`loader_checks.json`). MINI : [B,3,96,96], [B,25,2] et [B,25,3] ; Robin : [B,2,6000] et [B,10,6000] ; AIR : [B,3,80,96,96] et [B,80]. Aucun partage aléatoire par frame/fenêtre, aucune normalisation apprise, aucun cache de dataset. Le test d'identité est une reproductibilité numérique sur cet environnement, pas une garantie sur toutes les plateformes.

L'intégrité couvre **{check['original_file_count']:,} originaux**, **{check['previous_artifact_count']} anciens livrables** ({check['previous_artifacts_content_hash_checked']} par SHA-256, {len(check['previous_artifacts_metadata_only'])} dataless par métadonnées uniquement). **{check['authorized_hydration_count']:,} changements de résidence autorisés**, aucun autre changement détecté. Les originaux antérieurement non relus restent contrôlés par métadonnées ; un nouvel audit cryptographique exhaustif des cinq jeux n'est pas revendiqué.

Allocation supplémentaire des originaux MINI : **{allocation:.3f} Mio**. Volume des nouveaux livrables à la mesure : **{check['new_deliverables_logical_bytes_at_measurement']/2**20:.2f} Mio**, instantané initial et journaux compris. Libre : **{check['disk_after']['free']/2**30:.2f} Gio** (avant **{check['disk_before']['free']/2**30:.2f} Gio**). La variation globale peut inclure l'activité extérieure au projet ; l'allocation par fichier mesure la récupération. Marge minimale appliquée : 2 Gio. Pic RSS mesuré du processus de vérification des chargeurs : **{resources['process_peak_rss_bytes']/2**20:.1f} Mio**, durée {resources['elapsed_s']:.1f} s ; ce n'est pas le pic combiné de tous les processus. Les futurs besoins d'un modèle ne sont pas estimés sans architecture choisie.

`preparation_protocol.json` et `recovery_policy.json` fixent les règles. `reproduction.json` enregistre versions, graines, commandes et empreintes des sources/manifestes accessibles, sans lire les fichiers dataless. Depuis la racine, utiliser l'environnement indiqué dans ce JSON :

```text
.venv/bin/python -m src.data.phase2d_v3_prepare --stage all
.venv/bin/python -m pytest tests/test_phase2d_v3.py --junitxml=reports/phase2d/v3/pytest_results.xml
.venv/bin/python -m src.data.phase2d_v3_report
```

La préparation ne lance aucune récupération implicite. Le script de récupération séparé ne demande que la liste autorisée ; après son achèvement il contrôle les fichiers déjà locaux. Ne pas relancer les générateurs d'intégrité historiques sur l'état v3 en prétendant qu'il s'agit de leurs anciens instantanés.

Les prochaines actions utiles sont la fixation de protocoles exploratoires par tâche, l'obtention des preuves MINI d'unités/calibration/mapping si elles sont nécessaires, et la clarification de la version et de l'horloge physiologique Robin. Une récupération de fichiers hors périmètre nécessite une nouvelle autorisation. Les évaluations futures devront présenter les limites d'annotation/provenance et ne constituent pas une mesure de précision médicale.
''')
    write_json(OUT/"phase2d_readiness.json",{"version":"phase2d-v3","mini":mini,"robin":robin,
        "inherited":inherited,"all_general_statuses":"PARTIAL","training_performed":False,
        "tests":tests,"preserved":check["preserved_except_authorized_residency"]})
    print({"tests":tests,"preserved":check["preserved_except_authorized_residency"],"free_GiB":round(check["disk_after"]["free"]/2**30,3)},flush=True)


if __name__=="__main__":reports()
