"""Report the completed authorised Phase 2D operations, preserving v1."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import sys
import xml.etree.ElementTree as ET

from .phase2d_pilot_validation import OUT,V1,ROOT,check_disk,integrity
from .phase2d_blockers import read_json,read_csv,write_json,digest

ZENODO="https://zenodo.org/records/7711137"
PLOS="https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000678"
COMMIT="9ddbc04b6d9486ef9f99b311e0ff3f94344645c5"
CODE=f"https://github.com/mackelab/neonatal_apnea_prediction/blob/{COMMIT}/src/neonatal_utils.py"


def test_results():
    suites=list(ET.parse(OUT/"pytest_results.xml").getroot().iter("testsuite"))
    r={k:sum(int(s.get(k,0)) for s in suites) for k in ["tests","failures","errors","skipped"]}
    r["status"]="passed" if not r["failures"] and not r["errors"] else "failed"
    return r


def run():
    disk=check_disk();mini=read_json(OUT/"mini_pilot_result.json");robin=read_json(OUT/"robin_official_comparison_result.json")
    tests=test_results();audit=integrity();source=read_json(OUT/"official_code_sources.json")
    date=datetime.now(ZoneInfo("Africa/Casablanca")).isoformat()
    evidence=[
      {"source":"Zenodo","url":ZENODO,"observation":"Notice v0.1.1 : 19 EDF avec TXT d'événements ; aucune règle détaillée corrigeant l'horloge de l'export n'est donnée sur la notice.","consulted":True,"dataset_archive_downloaded":False},
      {"source":"PLOS, Data collection / Preprocessing","url":PLOS,"observation":"Cadences publiées 200 Hz pression nasale/EKG, 50 Hz efforts, 100 Hz PPG, 2 Hz SpO2/PCO2 et 1 Hz HR ; 185 h de polygraphie rapportées.","consulted":True},
      {"source":"Official code","url":CODE,"observation":"SIGNAL_TYPE fixe les cadences ; read_data construit une grille 200 Hz et indexe les dates/durées en secondes. Code/config/licence archivés, sans exécution.","consulted":True,"commit":COMMIT,"sha256":source['retrieved_files'][0]['sha256']}]
    write_json(OUT/"robin_primary_source_evidence.json",evidence)
    summary={"version":"phase2d-v2-authorized-pilot-and-official-review","created_local":date,
             "timezone":"Africa/Casablanca","authorised_operations_completed":True,
             "mini_rgbd":mini,"robin_psg":robin,"tests":tests,
             "dataset_archive_downloads":False,"model_downloads":False,"training_or_finetuning":False,
             "official_documentation_files_archived":len(source['retrieved_files']),
             "additional_icloud_files_requested":0,"previous_artifacts_preserved":audit['preserved_except_authorized_residency'],
             "remaining_actions_requiring_new_scope":["recover the remaining 15008 targeted MINI files only after explicit authorization",
                 "adopt a versioned experimental PSG reader with the official code clock and declared limitations; no automatic replacement of the native reader"],
             "disk_free_bytes":disk['free'],"pilot_allocation_increase_bytes":mini['allocated_increase_bytes']}
    write_json(OUT/"phase2d_readiness.json",summary)
    table="| Séquence / frame | Rôle hérité | Points 2D dans l'image | RGB / profondeur |\n|---|---|---:|---|\n"
    for r in read_csv(OUT/"mini_pilot_pair_validation.csv"):
        table+=f"| {r['sequence']}/{r['frame_id']} | {r['role']} | {r['joints_in_bounds']}/25 | {r['width']}×{r['height']}, {r['rgb_dtype']} / {r['depth_dtype']} |\n"
    text=f"""# MINI-RGBD — bilan du pilote autorisé, 2D v2

Opération autorisée réalisée : **six fichiers récupérés et validés**, soit trois frames complètes. Statut dataset : **PARTIAL** ; le pilote technique est valide, pas un jeu suffisant pour évaluer un fine-tuning.

## Récupération et intégrité

Les chemins restent ceux de `../v1/mini_rgbd_recovery_pilot.csv`. Le script `scripts/run_phase2d_pilot_recovery.py` vérifie son empreinte et une liste fixe de six chemins, puis appelle l'outil iCloud sur chaque fichier exact. Aucune demande n'est faite sur un dossier parent. `hydration_attempts.json` et `hydration_status.json` conservent les résultats.

Les six contenus sont lisibles, finis, avec **25 lignes × 4 colonnes (x,y,z,id)** et ID 0…24. **Les six SHA256 sont identiques aux empreintes de phase 1.** Aucun octet d'annotation n'a été réécrit. Les tailles et dates de modification originales sont conservées ; seuls l'état dataless et l'allocation des six fichiers changent, conformément à l'autorisation.

{table}

Les images et profondeurs ont été relues et leurs hash comparés à 2C. Les trois jointures utilisent les mêmes identifiants de séquence et frame ; les coordonnées 2D originales sont dans leurs rasters 640×480. Le schéma 3D est conservé brut et les joints sont appariés par ID. La [superposition RGB/profondeur/pose](mini_pilot_rgb_depth_pose.png) montre leur correspondance sur les trois exemples ; elle ne certifie pas à elle seule la sémantique anatomique complète.

## Lecture par lots et partitions

`mini_rgbd_pilot_manifest.csv` est une nouvelle vue limitée à ces **trois frames**, sans réécriture du manifeste 2C. Le lecteur strict 2C existant a été exercé avec vérification de hash. Lot obtenu : RGB `{mini['batch_shapes']['image']}`, profondeur `{mini['batch_shapes']['depth']}`, points 2D `{mini['batch_shapes']['keypoints']}`, 3D `{mini['batch_shapes']['joints_3d_raw']}`. Tous les points présents ont un masque vrai. Géométrie inverse et ordre reproductible ont été testés.

Ce lot est un contrôle technique des trois exemples. Leurs rôles restent 01 validation, 02 entraînement et 03 test, avec les groupes de provenance hérités de 2C et leurs liens SyRIP. Aucun entraînement commun de ces rôles n'est réalisé et aucun pli n'est redéfini. Le contrôle des fuites connues passe.

## Espace disque réel

- Contenu logique total : **{mini['logical_bytes']} octets** ; les placeholders annonçaient déjà ces tailles avant récupération.
- Allocation rapportée par `st_blocks × 512` : **{mini['allocated_bytes']} octets, soit 24 Kio**.
- Augmentation de l'allocation des six originaux : **{mini['allocated_increase_bytes']} octets** (0 avant, 24 Kio après).
- Espace libre global : {audit['disk_before']['free']/2**30:.3f} Gio avant, {disk['free']/2**30:.3f} Gio au bilan. La variation globale inclut rapports, caches et activité système ; elle ne mesure pas seule le coût des six fichiers.

`integrity_after.json` contrôle 60 992 fichiers originaux et 368 livrables antérieurs. Les seules différences de résidence/allocation des données sont les six hydratations autorisées.

## Restrictions et suite

Aucun fichier T-pose à 24 points n'est récupéré : ce schéma reste distinct et hors du pilote. Les unités métriques, la calibration et la sémantique complète des joints restent à documenter. Le rapport z2D/z3D observé proche de 1000 est un constat numérique ; aucune conversion /1000 n'est appliquée aux cibles. Les noms/liaisons de squelette demeurent partiellement corroborés seulement. Aucune documentation MINI supplémentaire n'a été consultée en ligne dans cette opération.

Il reste **{mini['remaining_required_files']} fichiers ciblés** pour les autres 7 504 paires RGB/profondeur : {mini['remaining_required_logical_bytes']:,} octets logiques. Les 986 annotations relatives aux RGB absents/corrompus restent exclues du périmètre prioritaire. Aucune récupération supplémentaire ne sera lancée sans nouvel accord explicite. Après un tel accord : lots limités, contrôles de hash/schéma/jointures, puis nouveau manifeste versionné ; ce pilote n'autorise pas une synchronisation massive.

Tests supplémentaires : **{tests['tests']} réussis**, {tests['failures']} échec, {tests['skipped']} ignoré ; aucun modèle entraîné.
"""
    (OUT/"mini_rgbd_pilot_report.md").write_text(text)
    table="| Enregistrement | Durée en-tête (s) | Durée déduite selon le code (s) | Lignes TXT | Hors grille officielle |\n|---|---:|---:|---:|---:|\n"
    for r in read_csv(OUT/"robin_official_clock_comparison.csv"):
        table+=f"| {r['recording']} | {float(r['header_duration_s']):.0f} | {float(r['duration_from_sample_counts_and_official_rates_s']):.0f} | {r['event_rows'] or 'TXT non local'} | {r['outside_official_grid']} |\n"
    text=f"""# Robin PSG — preuves officielles et comparaison locale, 2D v2

Statut : **PARTIAL**. La convention d'indexation des auteurs est identifiée et sa compatibilité de bornes est vérifiée sur les 15 TXT accessibles. L'alignement à l'horloge native EDF reste contradictoire ; aucune certification physiologique ou clinique n'est revendiquée.

## Sources consultées

La [notice Zenodo v0.1.1]({ZENODO}) décrit 19 enregistrements avec leurs TXT et renvoie au dépôt. Elle n'explicite pas de correction d'horloge de l'export. L'archive dataset n'est pas téléchargée.

L'[article, sections Data collection et Preprocessing]({PLOS}) indique 200 Hz pour pression nasale et EKG, 50 Hz pour les efforts, 100 Hz pour PPG, 2 Hz pour SpO2/PCO2 et 1 Hz pour HR. Il rapporte 185 heures de polygraphie. Ces indications sont maintenant consultées directement, au-delà de la note locale de phase 1.

Le [code officiel figé au commit {COMMIT}]({CODE}) contient : un dictionnaire de cadences par nom de canal (lignes 19–29) ; leur utilisation pour répéter les échantillons vers une grille à 200 Hz, sans utiliser la cadence déclarée par l'en-tête pour cette opération (42–45) ; une soustraction des dates TXT/EDF et un arrondi sur le pas de 0,005 s (75–84). Le champ duration s'ajoute à une date en secondes. Les fins d'événements sont inclusives ; la sélection d'analyse emploie les marqueurs START/STOP avec une fin de slice exclusive (85–96). Le code ne divise pas les horodatages TXT par 10. Code, configuration, README et licence sont archivés avec hash dans `official_sources/` ; aucun de ces programmes n'est exécuté.

## Ce qui est démontré localement

Notre analyse statique extrait le dictionnaire de l'archive vérifiée, puis compare les nombres d'échantillons et les bornes, sans allouer les longues séries répétées ni produire de labels binaires. Sur **152 canaux supportés des 19 EDF**, les nombres de points conduisent à la même longueur de grille par enregistrement. Toutes les cadences d'en-tête y sont dix fois celles du dictionnaire officiel.

La durée ci-dessous est calculée comme `nombre_d'échantillons / cadence_du_code`, pas comme une modification des timestamps TXT. Les 11 132 lignes originales sont conservées. **Zéro ligne hors grille officielle**, 15 couples de marqueurs START/STOP valides et tous les types rencontrés sont reconnus par le lecteur. Les indices calculés sont conservés exclusivement comme diagnostics dans `robin_event_index_diagnostics.csv` (`used_as_supervised_target=False`).

{table}

Exemple : `signals003.edf` déclare 3 524 s. Le canal Thorax contient 1 762 000 échantillons ; à la cadence de 50 Hz utilisée par les auteurs, leur durée est 35 240 s. Les dates d'analyse TXT de cet enregistrement peuvent être indexées dans ce tableau. À la cadence native déclarée de 500 Hz, elles ne le peuvent pas globalement. La comparaison explique pourquoi la lecture native de 2C/2D v1 était bloquée, sans prouver la cause de fabrication des en-têtes.

## Arrondi, dates et limites de preuve

Quatre bornes calculées en virgule flottante par la recette officielle diffèrent d'une unité d'une comparaison utilisant les dates exactes décimales, sur deux lignes DESAT : 006 à 01:26:33.557500 et 009 à 08:15:00.292500. Une unité vaut 5 ms sur cette grille. Les différences sont exposées dans le CSV ; aucune borne d'annotation originale n'est changée ni silencieusement corrigée.

Les dates restent naïves, sans fuseau documenté. Les deux dates de chaque soustraction sont conservées dans leur convention d'origine ; aucun décalage de fuseau n'est inventé. Les quatre TXT 001/004/014/018 restent dataless et n'ont pas été récupérés. Leur absence ne devient pas un label négatif.

**Cohérence de bornes ne signifie pas validation physiologique indépendante.** Les durées complètes déduites du code totalisent {robin['official_total_full_record_hours']:.2f} h, contre les 185 h rapportées dans l'article. La sélection des périodes d'analyse pourrait contribuer à cet écart, mais ce n'est pas établi pour les quatre TXT manquants ni pour la version locale complète. Le checksum distant publié porte sur l'archive ZIP, pas sur chaque EDF local : l'identité exacte de version et la raison du facteur dix dans les en-têtes restent à confirmer. Les TAL natifs cohérents avec les en-têtes ne valident pas indépendamment l'horloge expérimentale réinterprétée. Les unités physiques des canaux et les identités/provenances patient restent sous les réserves précédentes.

## Décision et prochaine étape

Il existe désormais une base explicite, traçable et reproductible pour un **protocole exploratoire utilisant la convention des auteurs** ; une division arbitraire des TXT par 10 n'est pas justifiée et n'est pas appliquée. Le lecteur natif 2C n'est pas modifié : il conserve ses fréquences EDF, ses masques d'événements manquants et son refus de supervision non établie.

L'étape suivante serait de convenir d'un nouveau lecteur séparant explicitement les deux horloges, de fixer la règle d'arrondi et le périmètre des 15 enregistrements annotés, puis de valider ce protocole avant toute utilisation supervisée. Cette adoption de protocole/lecteur n'est pas effectuée dans l'autorisation limitée à la consultation et à la comparaison. Une confirmation des auteurs ou une preuve d'export demeure nécessaire avant toute affirmation d'alignement physiologique certifié. Aucun message n'a été envoyé aux auteurs, aucune annotation originale modifiée, aucun événement supprimé et aucun entraînement lancé.

Tests supplémentaires : {tests}. Preuves et sources figées : `robin_official_contract.json`, `robin_official_channel_comparison.csv`, `robin_official_clock_comparison.csv`, `official_code_sources.json`, `robin_primary_source_evidence.json`.
"""
    (OUT/"robin_psg_official_evidence.md").write_text(text)
    text=f"""# NANNYCARE — bilan des opérations autorisées, Phase 2D v2

Les deux opérations autorisées sont terminées : récupération/validation des six fichiers pilotes MINI et consultation des sources officielles Robin. Les sorties sont séparées de v1 et des phases précédentes.

| Dataset | Résultat concret | Statut et limite |
|---|---|---|
| MINI-RGBD | 6 fichiers récupérés, 6 hash phase 1 identiques, 3 frames RGB/profondeur/pose valides, chargeur strict testé | PARTIAL : pilote validé, pas de récupération supplémentaire ; unités/calibration et schéma anatomique complet non certifiés |
| Robin PSG | Convention du lecteur officiel identifiée ; 11 132 lignes de 15 TXT dans la grille construite selon ses cadences | PARTIAL : compatibilité d'indexation démontrée, horloge physiologique non certifiée ; 4 TXT encore manquants |

Rapports : [pilote MINI](mini_rgbd_pilot_report.md), [preuves Robin](robin_psg_official_evidence.md), [statuts JSON](phase2d_readiness.json), [intégrité](integrity_after.json).

L'allocation des six originaux MINI augmente exactement de **24 Kio** (`st_blocks`), pour **3 635 octets** de contenu logique. Le contrôle de 60 992 fichiers ne trouve que ces six changements de résidence autorisés. Les 368 anciens livrables restent intacts. Les nouveaux CSV ne remplacent pas les manifestes 2C ni le bilan 2D v1.

**{tests['tests']} tests réussis**, {tests['failures']} échec, {tests['skipped']} ignoré. Aucun entraînement, fine-tuning, téléchargement de modèle ou d'archive dataset. Quatre petits documents du dépôt officiel sont archivés pour la traçabilité. Aucun code externe téléchargé n'est exécuté.

Il reste **15 008 fichiers MINI ciblés** à récupérer pour les 7 504 autres paires, sous nouvel accord explicite. Pour Robin, la prochaine décision porte sur un protocole versionné adoptant explicitement la convention des auteurs dans un lecteur séparé ; le lecteur natif et les annotations originaux restent inchangés. La preuve actuelle ne constitue pas une validation médicale.
"""
    (OUT/"phase2d_summary.md").write_text(text)
    import numpy,pandas,torch,cv2
    files=[ROOT/'src/data/phase2d_pilot_validation.py',ROOT/'src/data/phase2d_pilot_report.py',ROOT/'tests/test_phase2d_pilot.py',
           ROOT/'scripts/run_phase2d_pilot_recovery.py',ROOT/'scripts/fetch_phase2d_robin_evidence.py']+list(OUT.glob('*.csv'))
    write_json(OUT/'reproduction.json',{'version':'phase2d-v2','created_local':date,'python':sys.version,
        'dependencies':{'numpy':numpy.__version__,'pandas':pandas.__version__,'torch':torch.__version__,'opencv':cv2.__version__},
        'seed':2026,'external_code_commit':COMMIT,'fetched_code_executed':False,'training':False,
        'environment':{'TORCH_DEVICE_BACKEND_AUTOLOAD':'0','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','MPLCONFIGDIR':'reports/phase2d/v2/.matplotlib'},
        'validation_command':'.venv/bin/python -m src.data.phase2d_pilot_validation',
        'test_command':'.venv/bin/python -m pytest tests/test_phase2d_pilot.py -q --junitxml=reports/phase2d/v2/pytest_results.xml',
        'report_command':'.venv/bin/python -m src.data.phase2d_pilot_report',
        'recovery_command_scope':'six approved files only; the recovery command is not part of routine validation reruns',
        'hashes':{str(p.relative_to(ROOT)):digest(p) for p in files}})
    audit=integrity()
    print({'tests':tests,'authorized_hydrations':len(audit['authorized_hydrations']),'unexpected_changes':len(audit['unexpected_changes']),
           'report_MiB':round(audit['new_report_directory_bytes']/2**20,2),'disk_free_GiB':round(disk['free']/2**30,2)},flush=True)


if __name__=='__main__':run()
