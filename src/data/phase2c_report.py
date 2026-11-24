"""Phase 2C reports and notebook sources, generated from versioned manifests."""
from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import nbformat as nb
import pandas as pd

from .common import PROJECT_ROOT, write_json, check_disk_space
from .phase2c_common import OUT, manifest


DETAILS={
"air400":("AIR-400","PARTIAL","paires vidéo/HDF5",
"Prédiction exploratoire des cibles HDF5 avec `official_clip_linear`.",
"Les 275 paires restent dans le manifeste, dont quatre MP4 indisponibles S08/3, 11, 12 et 19. Les 271 vidéos validées de 2A sont réutilisées sans nouveau décodage exhaustif. Les empreintes vidéo/HDF5 sont revérifiées. Les signaux conservent leurs 600 valeurs originales.",
"Le lecteur et les tests 2A sont conservés. `phase2c_air.air_dataset` expose taille spatiale, durée et cadence. Sorties RGB float32 C×T×H×W, cible T, indices et temps natifs. La normalisation RGB est optionnelle et exige des statistiques choisies explicitement par l'appelant. Aucun poids ni modèle n'est choisi. Le redimensionnement AIR existant étire directement vers la taille fournie ; choisir une taille de même ratio ou assumer cette déformation, contrairement aux nouveaux chargeurs pose qui utilisent un letterbox.",
"Exemple de pli déjà proposé en 2B : S01 test, S02 validation, S03+S04 et S05…S10 entraînement. Tous les 12 plis imbriqués 2B restent dans leurs fichiers précédents. Le pli illustratif 2C ne définit aucun nouvel ensemble de test vierge : ces données ont déjà été examinées en 2B.",
"Horloge physiologique HDF5 et identités non vérifiées. L'interpolation i×(L−1)/(F−1) reproduit une convention de lecteur, pas un capteur certifié ; aucune fréquence HDF5 de 10 Hz n'est déclarée. Les 37 désaccords VIA de 2A restent ouverts, sans correction. Avant un fine-tuning exploratoire : fixer architecture et protocole sur l'entraînement/validation, conserver les groupes et l'alignement explicite. Pour des conclusions physiologiques ou inter-sujets, résoudre ces deux incertitudes."),
"syrip":("SyRIP","PARTIAL","images annotées retenues",
"Pose COCO 17 points, pools infant et pré-entraînement mixte séparés.",
"Les 5 357 références COCO sont gardées dans un manifeste complet avec le split d'origine ; les 300 JPEG sans référence sont inventoriés à part, jamais considérés comme des négatifs. Chaque image référencée est décodée, ses dimensions et coordonnées contrôlées. Les compteurs `num_keypoints` incorrects sont consignés ; le masque vient des triplets réellement fournis. Toute ambiguïté de dimensions ou tout point étiqueté hors image met l'exemple en quarantaine, sans permutation d'axes, déplacement ni clipping des points.",
"`phase2c_pose.SyRIPDataset` renvoie RGB 3×H×W, points 17×2, visibilité COCO originale, masques de perte et de visibilité, matrice affine et métadonnées. v=0 reste NaN sous masque, v=1 est étiqueté mais occulté et v=2 visible. Les boîtes ne sont pas utilisées par ce chargeur ; leurs défauts sont documentés. Le pool `pretrain_mixed` n'est pas un échantillon exclusivement infantile et doit être demandé explicitement.",
"Splits originaux conservés comme référence. Les partitions corrigées v1 réunissent les provenances documentées, identifiants YouTube normalisés et empreintes fichier/pixels décodés. Les membres provenant de l'entraînement d'un composant lié au Test100 sont exclus. Un seul exemple identique par contenu et dataset est retenu. MINI:01 validation, MINI:03 test synthétique, autres MINI entraînement, sous réserve de priorité test en cas de liaison ; les rôles effectifs du manifeste font foi. Pour les sources réelles restantes, le hachage déterministe du groupe donne la validation (~20 % des groupes, pas des images). Le test réel officiel et le test synthétique doivent être rapportés séparément.",
"La correction enlève les fuites connues par contenu/provenance, pas les sujets récurrents inconnus ni les quasi-doublons non établis. Pas d'indépendance inter-sujets certifiée. Avant fine-tuning : choisir le pool, le masque de supervision et les cohortes d'évaluation sur ce protocole ; examiner ou corriger à la source les annotations mises en quarantaine et archiver les droits d'usage/provenances manquants. Ne pas choisir un modèle à partir du test."),
"mini_rgbd":("MINI-RGBD","BLOCKED","frames RGB/profondeur/pose complètes",
"Pose supervisée bloquée ; exploration RGB/profondeur locale possible.",
"Les huit séquences et les 8 000 identifiants de frame sont conservés. Au début de 2C, tous les fichiers de joints 2D/3D sont déjà dataless : les 383 frames complètes de phase 1 ne sont plus chargeables. La vue stricte exige les quatre modalités et ne contient aucun exemple. La vue partielle RGB/profondeur est vérifiée séparément (`eligible_rgb_depth`). Le PNG illisible 08/rgb/syn_00507.png reste exclu. Aucun placeholder n'est ouvert et aucun fichier téléchargé.",
"`phase2c_mini.MINIRGBDDataset` joint par identifiant de frame. Mode strict par défaut vide ; `require_pose=False` fournit de vrais lots RGB/profondeur, avec joints manquants NaN sous masques faux. RGB float32 3×H×W, profondeur int32 conservant les codes uint16, contenu/pixels non nuls sous masque et interfaces 25×2/25×3. La profondeur utilise le plus proche voisin et la même géométrie que RGB, sans /1000. `load_tpose24` garde 24 joints séparés : son contrat est testé sur fixture car les T-poses originales sont aussi dataless. Ni nez ajouté ni fusion automatique.",
"Rôles communs avec les dérivés SyRIP, fixés par séquence/provenance : 01 validation, 03 test, autres entraînement pour la vue RGB/profondeur, sauf liaison de contenu exigeant une priorité test. Le contrôle de fuites s'applique à cette vue partielle. Aucune partition de pose non vide n'est prétendue disponible. Les séquences synthétiques ne constituent pas des nourrissons indépendants vérifiés.",
"Formats locaux vérifiés : RGB uint8, profondeur uint16 et dimensions 640×480 pour la vue partielle. Le ratio z2D/z3D proche de 1000 constaté en phase 1 n'est pas revérifiable actuellement et ne certifie pas mm/m. Schéma SMIL/SMPL présumé, seulement partiellement corroboré en phase 1. FPS non documenté : aucun indice converti en seconde. Avant fine-tuning de pose : rendre les annotations originales accessibles avec autorisation explicite, les revalider puis versionner un nouveau manifeste ; avant tâche métrique, obtenir README, calibration, unités et schéma anatomique officiels."),
"infanface":("InfAnFace","PARTIAL","images avec 68 points dans l'image",
"Repères faciaux Multi-PIE sur la référence officielle, avec une exclusion géométrique explicite.",
"Les 410 images sont décodées et leurs 68 coordonnées finies vérifiées. La référence reste exactement 210 entraînement / 200 test. images/google/google-73.png (test) a au moins un point hors image et reste dans la référence avec exclusion de la vue stricte ; aucun point n'est déplacé pour le rendre valide. Ce filtre ne doit pas être présenté comme le benchmark complet de 200 tests.",
"`phase2c_pose.InfAnFaceDataset` renvoie RGB, 68×2 points, masque de perte, contenu et affine, attributs d'image et coordonnées originales. Le letterbox conserve le ratio et transforme les coordonnées avec la même matrice ; aucune augmentation aléatoire. Tous les chargeurs pose lisent le raster stocké sans auto-rotation EXIF, pour respecter le repère des annotations. L'attribut occluded porte sur l'image et ne devient pas une visibilité point par point.",
"Le rôle officiel train/test reste inchangé. Les empreintes fichier/pixels et indices de vidéo dans les noms sont vérifiés ; un éventuel lien vers le test exclut seulement les membres train de la vue préparée. Aucune validation n'est prélevée dans le test. Pour régler des hyperparamètres : validation par provenance à l'intérieur des 210 entraînements, à figer avant tout entraînement futur.",
"Identifiants des personnes et toutes les vidéos sources non établis, généralisation inter-sujets inconnue. Le readme local limite l'usage à la recherche/enseignement/expérimentation non commerciaux et décrit un jeu expérimental, pas destiné au diagnostic ou à l'incorporation dans un produit. Avant fine-tuning : fixer la validation interne par groupe, traiter l'exclusion ou faire corriger son annotation à la source et distinguer score strict de benchmark complet ; vérifier les conditions d'usage pour l'usage futur envisagé."),
"robin_psg":("Robin PSG","BLOCKED","EDF lisibles pour segments non supervisés",
"Exploration de signaux natifs possible ; supervision temporelle des événements bloquée.",
"Les 19 EDF sont accessibles ; 15 TXT sont parsés, annotations001/004/014/018 restent manquantes localement. Les types/durées/horodatages originaux sont conservés séparément. Les limites des 228 canaux sont archivées, dont le canal EDF Annotations qui n'est pas un signal physiologique. Les en-têtes et tailles sont contrôlés ainsi que quatre marqueurs EDF+ par enregistrement. Ces sondes ne constituent pas une vérification exhaustive de tous les TAL.",
"`phase2c_psg.read_native_segment` lit directement des blocs EDF int16 puis applique la calibration physique déclarée par canal. Unités conservées telles que déclarées (notamment u, m, uV), sans conversion SI implicite. Lecture bornée, ni cache ni rééchantillonnage automatique ; des fréquences différentes sont refusées dans un même tenseur. `RobinPSGDataset` propose Thorax/Abdomen à leur cadence native, fenêtres complètes 10 s et lots B×2×5000. Les canaux absents valent NaN avec masque faux. Toutes les cibles d'événements sont NaN avec masque faux : aucune absence de TXT ou absence de marqueur ne devient un négatif. `supervised_events=True` est refusé.",
"Proposition exploratoire par enregistrement complet : 001…013 train, 014…016 validation, 017…019 test, puis fenêtrage. Aucun sujet répété n'est identifiable avec certitude localement : ce découpage ne garantit pas l'indépendance patient. Il est réservé à l'exploration des signaux ; aucun score clinique n'est calculé.",
"Les 15 fichiers TXT ont des événements hors durée EDF, avec un rapport de fin maximal proche de 9–10. L'horloge interne échantillonnée concorde avec l'en-tête EDF ; aucune preuve n'autorise une division par 10 ou un décalage arbitraire des TXT. Les annotations restent donc non alignées dans leur totalité, même lorsqu'un événement tombe numériquement dans la plage. Les canaux constants signalés en phase 1 sont conservés comme indicateurs de qualité, pas corrigés. Avant supervision/fine-tuning événementiel : obtenir une correspondance temporelle démontrée, définir événements réellement visés et qualité des canaux, puis vérifier la provenance patient. Pour signaux non supervisés, le chargeur est opérationnel avec ses unités/horloges natives et réserves de provenance.")}


def test_status():
    p=OUT/"pytest_results.xml"
    if not p.exists():return {"status":"pending"}
    root=ET.parse(p).getroot()
    suites=[root] if root.tag=="testsuite" else list(root.findall("testsuite"))
    result={k:sum(int(s.get(k,0)) for s in suites) for k in ["tests","failures","errors","skipped"]}
    result["status"]="passed" if not result["failures"] and not result["errors"] else "failed"
    return result


def reports():
    counts=json.loads((OUT/"manifest_summary.json").read_text())
    tests=test_status()
    summaries=[]
    for key,(title,status,unit,scope,facts,loader,splits,limits) in DETAILS.items():
        f=manifest(key)
        split_dir=OUT/"partitions"
        split_dir.mkdir(exist_ok=True)
        for role in ("train","validation","test"):
            f.loc[f.eligible & f.role.eq(role)].to_csv(split_dir/f"{key}_{role}.csv",index=False)
        if key=="mini_rgbd":
            for role in ("train","validation","test"):
                f.loc[f.eligible_rgb_depth & f.role.eq(role)].to_csv(split_dir/f"mini_rgb_depth_{role}.csv",index=False)
        roles=counts[key]["roles_usable"]
        exclusions=f.loc[~f.eligible].exclusion_reason.value_counts().to_dict()
        report=f"# {title} — préparation Phase 2C v1\n\nDécision : **{status}**. {scope}\n\n"
        report+=f"Manifeste : `manifests/{key}.csv`. {len(f)} lignes ; **{counts[key]['usable']} {unit}** utilisables dans la vue préparée ; {counts[key]['excluded']} exclusions. Rôles utilisables : {roles}.\n\n"
        if key=="mini_rgbd":
            report+=f"Vue partielle RGB/profondeur : **{counts[key]['rgb_depth_usable']} frames** ; rôles {counts[key]['rgb_depth_roles']}. Ce nombre ne représente pas des annotations de pose accessibles.\n\n"
        for heading,body in [("Données et annotations",facts),("Prétraitement et chargeur",loader),("Partitions",splits),("Limites et conditions de fine-tuning",limits)]:
            report+=f"## {heading}\n\n{body}\n\n"
        report+=f"## Vérifications\n\nTests automatisés globaux : `{json.dumps(tests,ensure_ascii=False)}`. Les tests 2C couvrent géométrie inverse, masques et valeurs absentes, fuites par source/contenu, calibration EDF, lots réels pour les cinq datasets et graines identiques. Les tests 1/2A/2B sont exécutés sans réécrire leurs anciens résultats.\n\nExclusions par motif combiné : `{json.dumps(exclusions,ensure_ascii=False)}`. Les empreintes complètes relues sont consignées dans `source_fingerprints.csv`, comparées aux empreintes de phase 1. `integrity_after.json` vérifie les métadonnées des originaux et les hash des anciens livrables.\n"
        (OUT/f"{key}_preparation.md").write_text(report)
        summaries.append({"dataset":title,"key":key,"decision":status,"usable":counts[key]["usable"],"unit":unit,
                          "scope":scope,"counts":counts[key],"partitions":roles,"loader":"implemented_and_real_batch_tested" if tests["status"]=="passed" else "implemented_validation_pending",
                          "subject_independence_verified":False,"limitations":limits,"exclusions":exclusions,"tests":tests})
        if key=="mini_rgbd":
            summaries[-1]["loader"]="strict_pose_empty_partial_rgb_depth_real_batch_tested" if tests["status"]=="passed" else "validation_pending"
    summary={"version":"phase2c-v1","training_executed":False,"model_selection_executed":False,"downloads":False,
             "originals_modified":False,"datasets":summaries,"tests":tests,"disk_current":check_disk_space(PROJECT_ROOT)}
    execution=OUT/"notebook_execution.json"
    summary["notebooks"]=json.loads(execution.read_text()) if execution.exists() else {"status":"pending"}
    integrity=OUT/"integrity_after.json"
    if integrity.exists():summary["integrity"]=json.loads(integrity.read_text())
    write_json(PROJECT_ROOT/"reports/datasets_phase2c_summary.json",summary)
    pd.DataFrame([{"dataset":r["dataset"],"decision":r["decision"],"usable":r["usable"],"unit":r["unit"],
                   "rows":r["counts"]["rows"],"excluded":r["counts"]["excluded"],"loader":r["loader"],
                   "tests":r["tests"]["status"],"scope":r["scope"],"limitations":r["limitations"]} for r in summaries]).to_csv(PROJECT_ROOT/"reports/datasets_phase2c_readiness.csv",index=False)
    text="# NANNYCARE — préparation des cinq datasets, Phase 2C v1\n\n"
    text+="Infrastructure de préparation créée séparément des phases 1, 2A et 2B. Aucun entraînement, téléchargement, choix de modèle ou développement d'application n'a été effectué. Les décisions ci-dessous portent sur les tâches explicitement décrites. Les personnes réelles ne sont pas identifiées de façon vérifiée.\n\n"
    text+="| Dataset | Décision | Données utilisables | Train / validation / test |\n|---|---|---:|---|\n"
    for r in summaries:
        text+=f"| {r['dataset']} | {r['decision']} | {r['usable']} {r['unit']} | {r['partitions']} |\n"
    text+="\nREADY signifie que les éléments nécessaires à une expérimentation définie sont établis ; PARTIAL signifie que le chargeur fonctionne avec des restrictions ; BLOCKED s'applique ici à la pose MINI et à la supervision d'événements Robin, malgré les segments de signaux lisibles. Aucun de ces statuts ne certifie un usage médical.\n\n"
    text+=f"MINI propose séparément **{counts['mini_rgbd']['rgb_depth_usable']} frames RGB/profondeur sans pose locale**, réparties {counts['mini_rgbd']['rgb_depth_roles']}. La disponibilité a changé avant le début de 2C : 7 254 fichiers MINI auparavant locaux ne le sont plus (`availability_changes.csv`). Les compteurs de phase 1 restent intacts et ne décrivent pas la disponibilité courante.\n\n"
    for r in summaries:
        text+=f"## {r['dataset']}\n\n{r['scope']}\n\n{r['limitations']}\n\n[Rapport détaillé](phase2c/v1/{r['key']}_preparation.md), [manifeste](phase2c/v1/manifests/{r['key']}.csv).\n\n"
    sy=manifest("syrip")
    text+="## SyRIP : population effectivement retenue\n\n"
    text+=sy[sy.eligible].groupby(["pool","evaluation_cohort","role"]).size().to_string()+"\n\n"
    text+="Les quantités des pools ne doivent pas être fusionnées en une métrique infantile unique. Les exclusions documentées réduisent fortement le pool mixte ; aucune correction géométrique automatique n'a été tentée.\n\n"
    text+="## Reproduction et ressources\n\n"
    text+="Les CSV `partitions/` sont des vues filtrées des manifestes, pas des copies des données. Les CSV de pose MINI sont volontairement vides ; `mini_rgb_depth_*` représente la seule vue locale non vide. Les manifestes complets gardent les exclusions et les appartenances d'origine.\n\n"
    text+="`reports/phase2c/v1/preparation_policy.json` fixe les règles v1 avant création des partitions. `reproduction.json` enregistre dépendances, graines et hash des modules/manif estes. Le seed du DataLoader est 2026, travailleurs par défaut 0. `joint_pose_partition_audit.csv` contrôle les liens MINI/SyRIP ; les empreintes de pixels complètent les SHA fichier. Cela ne détecte pas toutes les images proches ni les personnes récurrentes inconnues.\n\n"
    text+="Commandes depuis la racine, avec `TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=reports/phase2c/v1/.matplotlib MNE_DONTWRITE_HOME=true` :\n\n```text\n.venv/bin/python -m src.data.phase2c_prepare\n.venv/bin/python -m pytest tests --junitxml=reports/phase2c/v1/pytest_results.xml\n.venv/bin/python -m src.data.phase2c_report\n.venv/bin/python scripts/run_phase2c_notebooks.py\n.venv/bin/python -m src.data.phase2c_integrity\n.venv/bin/python -m src.data.phase2c_report\n```\n\n"
    text+="Aucune vidéo dupliquée et aucun cache de dataset ; seuls CSV/JSON, notebooks et figures sont produits. Chargement par défaut : deux images 224×224 (~1,15 Mio RGB float32), MINI ajoute profondeur/masques/joints, AIR deux fenêtres 3×80×96×96 (~16,9 Mio RGB), Robin deux fenêtres 2×5000 (~78 Kio float32). Ces volumes excluent le décodage, Python et la bibliothèque PyTorch. Des tailles plus grandes ou plusieurs travailleurs augmentent la mémoire ; aucun besoin mémoire d'un modèle futur n'est estimé sans modèle défini. Les vérifications utilisent une marge disque minimale de 2 Gio.\n\n"
    text+=f"Tests : `{json.dumps(tests)}`. Exécution notebooks : `{summary['notebooks'].get('status','pending')}`. Espace libre courant : {summary['disk_current'].get('free_bytes',summary['disk_current'].get('free',0))/2**30:.2f} Gio. Le bilan précis avant/après et les contrôles de préservation figurent dans `integrity_after.json`.\n\n"
    if "integrity" in summary:
        audit=summary["integrity"]
        text+=f"Préservation : {audit['original_files_metadata_checked']} originaux contrôlés par métadonnées inchangées et {audit['previous_files_current_content_checked']} anciens livrables contrôlés par contenu. {len(audit['previous_content_unverified'])} anciens livrables déjà dataless restent contrôlés par métadonnées seulement, sans tentative de téléchargement. Les six changements d'arrondi d'horodatage de fichiers source chargés par Python sont consignés séparément ; leurs hash correspondent aux références antérieures. Volume des nouveaux livrables : environ {audit['all_phase2c_deliverable_bytes']/2**20:.1f} Mio.\n\n"
    text+="Les cinq notebooks 08…12, leurs versions exécutées et figures sont dans `notebooks/` et `reports/phase2c/v1/figures/`. Les hash réutilisés de phase 1 pour les fichiers non relus ne sont pas présentés comme de nouveaux contrôles exhaustifs. Le test de lecture MINI 3D historique est désormais ignoré car la donnée locale manque ; les contrats 24/25 points sont vérifiés sur fixtures explicitement synthétiques, jamais utilisées comme annotations de dataset. Avant un fine-tuning, figer le protocole de chaque tâche et résoudre ses blocages indispensables ; la phase 2C s'arrête à cette préparation.\n"
    (PROJECT_ROOT/"reports/datasets_phase2c_preparation.md").write_text(text.replace("manif estes","manifestes"))


SETUP='''from pathlib import Path
import os, sys, json
ROOT=Path.cwd()
while not (ROOT / "src").is_dir(): ROOT=ROOT.parent
sys.path.insert(0,str(ROOT))
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"]="0"
os.environ["MPLCONFIGDIR"]=str(ROOT/"reports/phase2c/v1/.matplotlib")
os.environ["MNE_DONTWRITE_HOME"]="true"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display
from src.data.phase2c_common import OUT, manifest, make_loader
torch.set_num_threads(2)
np.random.seed(2026); torch.manual_seed(2026)
def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT/"figures"/name,dpi=130,bbox_inches="tight")
    plt.show()
'''


def notebooks():
    examples={
"air400":'''from src.data.phase2c_air import air_dataset
from src.data.air400_dataset import make_dataloader
ds=air_dataset(role="test")
batch=next(iter(make_dataloader(ds,batch_size=2,seed=2026)))
print("Vidéo",tuple(batch["video"].shape),"cible",tuple(batch["respiration"].shape))
fig,axes=plt.subplots(1,2,figsize=(10,3))
axes[0].imshow(batch["video"][0,:,0].permute(1,2,0)); axes[0].axis("off")
axes[1].plot(batch["respiration"][0].numpy()); axes[1].set_xlabel("Indice de frame de sortie")
axes[1].set_title("Cible HDF5 interpolée — convention officielle")
savefig("air400_batch.png")
''',
"syrip":'''from src.data.phase2c_pose import SyRIPDataset, COCO_EDGES
ds=SyRIPDataset(role="train")
batch=next(iter(make_loader(ds,seed=2026)))
print("RGB",tuple(batch["image"].shape),"points",tuple(batch["keypoints"].shape))
print("Points absents :",int((~batch["loss_mask"]).sum()),"restent NaN sous masque")
fig,axes=plt.subplots(1,2,figsize=(8,4))
for i,ax in enumerate(axes):
    ax.imshow(batch["image"][i].permute(1,2,0))
    p=batch["keypoints"][i].numpy(); m=batch["loss_mask"][i].numpy()
    ax.scatter(p[m,0],p[m,1],s=12,c="yellow")
    for a,b in COCO_EDGES:
        if m[a] and m[b]: ax.plot(p[[a,b],0],p[[a,b],1],c="lime",lw=1)
    ax.axis("off");ax.set_title(batch["metadata"][i]["evaluation_cohort"])
savefig("syrip_skeletons.png")
''',
"mini_rgbd":'''from src.data.phase2c_mini import MINIRGBDDataset, load_tpose24
from src.data.mini_rgbd_loader import SKELETON
from src.data.common import dataset_root
ds=MINIRGBDDataset(role="train",require_pose=False)
batch=next(iter(make_loader(ds)))
print("RGB",tuple(batch["image"].shape),"profondeur",tuple(batch["depth"].shape),batch["depth"].dtype)
print("3D bruts",tuple(batch["joints_3d_raw"].shape),"unités non vérifiées")
tposes=manifest("mini_tpose24")
print("T-poses locales",int(tposes.status.eq("ok").sum()),"— aucune pose originale inventée")
print("Pose stricte :",len(MINIRGBDDataset()),"; pose absente sous masque :",int((~batch["loss_mask"]).sum()))
fig,axes=plt.subplots(1,2,figsize=(9,4))
axes[0].imshow(batch["image"][0].permute(1,2,0))
p=batch["keypoints"][0].numpy();m=batch["loss_mask"][0].numpy()
for a,b in SKELETON:
    if m[a] and m[b]: axes[0].plot(p[[a,b],0],p[[a,b],1],c="lime",lw=1)
axes[0].scatter(p[m,0],p[m,1],s=10,c="yellow");axes[0].set_title("RGB — pose indisponible, masque faux")
im=axes[1].imshow(batch["depth"][0],cmap="viridis")
axes[1].set_title("Codes profondeur bruts, pas des mètres")
fig.colorbar(im,ax=axes[1]);savefig("mini_multimodal.png")
''',
"infanface":'''from src.data.phase2c_pose import InfAnFaceDataset
ds=InfAnFaceDataset(role="train")
batch=next(iter(make_loader(ds)))
print("RGB",tuple(batch["image"].shape),"landmarks",tuple(batch["keypoints"].shape))
fig,axes=plt.subplots(1,2,figsize=(8,4))
for i,ax in enumerate(axes):
    ax.imshow(batch["image"][i].permute(1,2,0))
    p=batch["keypoints"][i].numpy();m=batch["loss_mask"][i].numpy()
    ax.scatter(p[m,0],p[m,1],s=7,c="lime");ax.axis("off")
    ax.set_title("68 points ; visibilité individuelle inconnue")
savefig("infanface_landmarks.png")
''',
"robin_psg":'''from src.data.phase2c_psg import RobinPSGDataset
ds=RobinPSGDataset(role="train")
batch=next(iter(make_loader(ds)))
print("Signaux",tuple(batch["signal"].shape),"fenêtres",len(ds))
print("Cibles d'événements toutes manquantes :",bool(torch.isnan(batch["event_target"]).all()))
fig,axes=plt.subplots(2,1,figsize=(10,4),sharex=True)
for i,ax in enumerate(axes):
    ax.plot(batch["times_s"][0],batch["signal"][0,i],lw=.7)
    ax.set_ylabel(batch["metadata"][0]["channels"][i]+" ("+batch["metadata"][0]["units"][i]+")")
axes[-1].set_xlabel("Secondes selon l'en-tête EDF ; TXT non aligné")
savefig("robin_native_segments.png")
channels=pd.read_csv(OUT/"manifests/robin_channels.csv")
display(channels.groupby(["label","unit","native_sfreq_hz"]).size().rename("enregistrements").to_frame())
events=pd.read_csv(OUT/"manifests/robin_external_events_unaligned.csv")
display(events.groupby("type").size().rename("événements bruts non alignés").to_frame())
'''}
    for number,(key,detail) in enumerate(DETAILS.items(),8):
        title,status,unit,scope,facts,loader,splits,limits=detail
        book=nb.v4.new_notebook(metadata={"kernelspec":{"name":"nannycare-phase2c","display_name":"NANNYCARE Phase 2C","language":"python"},"language_info":{"name":"python"}})
        code=f'''f=manifest("{key}")
display(f.groupby(["role","eligible"]).size().rename("échantillons").to_frame())
print("Références",len(f),"retenues",int(f.eligible.sum()),"exclusions",int((~f.eligible).sum()))
display(f.loc[~f.eligible,["sample_id","exclusion_reason"]].head(12))
'''
        book.cells=[nb.v4.new_markdown_cell(f"# {title} — préparation Phase 2C v1\n\n**{status}**. {scope}\n\nAucun entraînement, modèle ni téléchargement.\n\n{facts}"),
                    nb.v4.new_code_cell(SETUP),nb.v4.new_code_cell(code),
                    nb.v4.new_markdown_cell("## Chargeur et visualisation\n\n"+loader),
                    nb.v4.new_code_cell(examples[key]),
                    nb.v4.new_markdown_cell("## Partitions et limites\n\n"+splits+"\n\n"+limits),
                    nb.v4.new_code_cell('''from src.data.phase2c_common import validate_splits
assert validate_splits(f)
print("Aucune fuite connue par groupe/contenu dans les lignes retenues.")
print("Identités réelles non certifiées ; métadonnées et valeurs originales conservées.")
''')]
        path=PROJECT_ROOT/"notebooks"/f"{number:02d}_{key}_phase2c.ipynb"
        nb.write(book,path)


if __name__=="__main__":
    (OUT/"figures").mkdir(parents=True,exist_ok=True)
    reports()
    # Do not rewrite sources on a final report refresh after execution.
    if not list((PROJECT_ROOT/"notebooks").glob("08_*phase2c.ipynb")):
        notebooks()
