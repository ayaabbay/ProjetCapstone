"""Build the local French NANNYCARE research report from recorded evidence."""

import csv
import json
from pathlib import Path
import sys
import textwrap
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from src.data.common import sha256
from src.models.operational_pose import EDGES

OUT = ROOT/"reports/aya_final"
RUN = ROOT/"runs/finetuning"
INK, MUTED, ACCENT = "#152737","#465d6c","#097767"
BLUE, GRAY = "#123f5a","#e8f0f2"
PDF = OUT/"Rapport_Final_Aya_NANNYCARE.pdf"
DATE = "29 novembre 2026"

def read(path):
    return json.loads(path.read_text())


def pct(value):
    return f"{value*100:.2f} %".replace(".",",")


def n(value):
    return f"{value:.2f}".replace(".",",")


def text(fig,y,message,width=90, size=10.7,color=INK):
    lines = []
    for line in message.split("\n"):
        lines.extend(textwrap.wrap(line,width=width,break_long_words=False,break_on_hyphens=False) or [""])
    height = .020 if size>=10 else .017
    for i,line in enumerate(lines):
        fig.text(.085,y-i*height,line,size=size,color=color,va="top")
    end = y-len(lines)*height
    if end<.055:
        raise ValueError("Page content exceeds available height")
    return end


def section(fig,y,title,paragraph):
    fig.text(.085,y,title,size=13,color=ACCENT,weight="bold",va="top")
    return text(fig,y-.03,paragraph)-.014


def page(pdf, title, topic, index):
    fig = plt.figure(figsize=(8.27,11.69),facecolor="#f9fcfc")
    fig.text(.085,.95,"NANNYCARE  /  CONTRIBUTION D’AYA",size=9.5,color=ACCENT,weight="bold")
    fig.text(.085,.904,title,size=23,color=INK,weight="bold")
    fig.text(.085,.867,topic,size=10,color=MUTED)
    fig.text(.085,.038,"Projet académique  ·  aya-pose-estimation",size=9,color=MUTED)
    fig.text(.905,.038,f"{index:02}",size=11,color=ACCENT,ha="right",weight="bold")
    return fig


def table(fig, bottom, height, columns, rows):
    ax=fig.add_axes([.083,bottom,.834,height]);ax.axis("off")
    obj=ax.table(cellText=rows,colLabels=columns,cellLoc="left",colLoc="left",bbox=[0,0,1,1])
    obj.auto_set_font_size(False);obj.set_fontsize(9.2)
    for (row,col),cell in obj.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(BLUE if row==0 else GRAY if row%2 else "white")
        cell.set_text_props(color="white" if row==0 else INK,weight="bold" if row==0 or col==0 else "normal")


def plot_image(fig, bounds, path):
    ax=fig.add_axes(bounds)
    ax.imshow(plt.imread(path))
    ax.axis("off")


def save(pdf,fig):
    pdf.savefig(fig)
    plt.close(fig)


def build():
    OUT.mkdir(parents=True,exist_ok=True)
    fit=read(RUN/"syrip-aya-phase1-fit/run.json")
    mini=read(RUN/"mini-fit-v1/evaluation/metrics.json")
    extension=read(RUN/"mini-extension-v1-fit/run.json")
    holdout=read(RUN/"mini-extension-v1-fit/synthetic_holdout.json")
    deep=read(RUN/"syrip-deep-v1-seed-2027-matched/comparison.json")
    donor=read(RUN/"syrip-security-v2/donor_combined.json")
    stress=read(RUN/"syrip-security-v2/occlusion_comparison.json")
    e2=read(RUN/"syrip-next-E2-replications/aggregate.json")
    labels=read(OUT/"posture_evidence.json")
    e2e=read(OUT/"e2e.json")
    smil_dir=RUN/"syrip-posture/smil-support-v2"
    smil=read(smil_dir/"geometry.json")
    pilots=[read(OUT/name) for name in ("smil_pilot.json","smil_pilot_seed2027.json")]
    webcam=read(OUT/"webcam_final.json")
    release_path=OUT/"posture_metrics.json"
    release=read(release_path) if release_path.is_file() else None
    history=read(ROOT/"reports/finetuning_syrip_professional/metrics.json")
    st=ET.parse(OUT/"tests.xml").getroot().find("testsuite").attrib
    passed=int(st["tests"])-int(st["failures"])-int(st["errors"])-int(st["skipped"])
    matrix=np.array([[11,0,0,1],[2,18,1,0],[1,0,4,1],[0,1,0,0]])
    sources=read(OUT/"sources.json")
    selected_paths={
        "yolo_operational":"runs/finetuning/syrip-aya-phase1-fit/best.pt",
        "yolo_research":"runs/finetuning/syrip-deep-v1-seed-2027-matched/best.pt",
        "mini_historical":"runs/finetuning/mini-fit-v1/best.pt",
        "mini_extension_research":"runs/finetuning/mini-extension-v1-fit/best.pt",
        "posture_four_class_probe":"weights/external-infant-posture/ckpts/2D_pose_based_model/kpts_ckpt.pth",
    }
    if release is not None:
        selected_paths["posture_three_class_experimental"]="reports/aya_final/checkpoints/posture_experimental_v1.pt"
    checkpoints={k:{"path":v,"sha256":sha256(ROOT/v)} for k,v in selected_paths.items()}
    (OUT/"checkpoints.json").write_text(json.dumps(checkpoints,indent=2)+"\n")
    summary={"status":"PARTIALLY COMPLETE","yolo_operational":{k:fit["selection"][k] for k in ("pose_ap","pck","box_ap","matched","epoch","step")},
             "deep_yolo_validation":deep["metrics"],"mini_synthetic_holdout":{k:holdout[k] for k in ("epoch","holdout_gates","qualified_on_both_synthetic_splits")},
             "posture":labels,"weak_pose_matrix":matrix.tolist(),"smil_prototypes":smil["postures"],
             "smil_posture_pilots":pilots,"posture_three_class":release,"webcam":webcam,
             "unit_functional_tests":st,"e2e":e2e,"weights":checkpoints}
    (OUT/"resultats.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    rows=[]
    for label,key in (("COCO","coco"),("Pilote 143/42","historical"),("Taux réduit A","A")):
        v=history["models"][key]["coco_ap"]
        rows.append([label,"42",pct(v["keypoints"]["ap50_95"]),pct(v["bbox"]["ap50_95"])])
    rows.append(["Opérationnel Aya","40",pct(fit["selection"]["pose_ap"]),pct(fit["selection"]["box_ap"])])
    for key,label in (("historical","Historique à 480"),("seed_2026","Approfondi 2026"),("seed_2027","Approfondi 2027")):
        v=deep["metrics"][key]
        rows.append([label,"40",pct(v["pose_ap"]),pct(v["box_ap"])])
    with (OUT/"comparaisons_pose.csv").open("w",newline="",encoding="utf-8") as stream:
        out=csv.writer(stream,delimiter=";")
        out.writerow(("modèle","validation réelle","AP OKS","AP boîte"))
        out.writerows(rows)

    draft = PDF.with_suffix(".tmp")
    with PdfPages(draft,metadata={"Title":"NANNYCARE — Rapport final de la contribution d’Aya",
                                "Author":"Aya Abbay","Subject":"Estimation de pose, mouvement et postures du nourrisson"}) as pdf:
        fig=page(pdf,"Rapport final","Vision RGB locale · estimation de pose et intégration du prototype",1)
        fig.text(.085,.771,"PARTIALLY COMPLETE",size=23,color=ACCENT,weight="bold")
        y=section(fig,.705,"Périmètre","Préparer les données corporelles, adapter des estimateurs de pose préentraînés et transmettre des observations horodatées au pipeline webcam de NANNYCARE.")
        y=section(fig,y,"Composants retenus",
                  f"YOLO11n-Pose à 320 px est le modèle opérationnel. Sur la validation SyRIP de développement, il obtient {pct(fit['selection']['pose_ap'])} AP OKS, {pct(fit['selection']['pck'])} PCK et 40/40 appariements. Le modèle 2027 à 480 px reste un candidat recherche à {pct(deep['metrics']['seed_2027']['pose_ap'])} AP OKS.")
        y=section(fig,y,"Ce qui reste ouvert","La sortie des trois postures reste unknown. Les rendus SMIL et les propositions géométriques sont expérimentaux. Le corpus final humain ou officiel indépendant est vide.")
        y=section(fig,y,"Lecture des résultats","Les performances réelles de développement, synthétiques, et les mesures techniques de webcam ont des périmètres différents. Les pages suivantes précisent les cohortes et les critères de sélection.")
        text(fig,.206,DATE+"  ·  Branche aya-pose-estimation",size=10,color=MUTED)
        save(pdf,fig)

        fig=page(pdf,"Données et licences","Sources, partitions et éligibilité",2)
        y=section(fig,.811,"SyRIP · annotations COCO17","Le pilote historique utilise 143 images réelles train et 42 validation. L’audit de provenance et de scènes fixe ensuite 139 train et 40 validation. L’inventaire trace 5 657 JPEG, 5 357 chemins référencés et 300 fichiers en quarantaine. Les 199 références éligibles du test historique sont restées fermées pendant les nouvelles expériences.")
        y=section(fig,y,"MINI-RGBD · RGB, profondeur et pose","Fraunhofer publie 12 séquences synthétiques. La vue historique contient 7 507 trames complètes. L’extension ajoute 4 493 trames et porte l’entraînement à 9 000. La séquence 01 sert au développement, la 12 à une évaluation synthétique indépendante, la 03 reste réservée.")
        y=section(fig,y,"Cohortes et interfaces d’équipe","InfAnFace, AIR-400 et Robin PSG ont été étudiés dans la préparation globale. Cette contribution utilise SyRIP et MINI-RGBD pour la pose. Les interfaces transmettent des observations aux modules facial, RGB torse et fusion. Les résultats d’entraînement des autres modules sont hors périmètre.")
        y=section(fig,y,"Droits d’usage","MINI-RGBD est sous CC BY-NC-SA 4.0. SMIL v0.11 est réservé ici à la recherche académique non commerciale. Le code FiDIP et le MLP externe indiquent une restriction non commerciale. Les droits des images SyRIP, des poids et du code Ultralytics restent distincts.")
        text(fig,y,"Références et décisions d’usage dans sources.json et docs/dataset_sources.md.",size=9,color=MUTED)
        save(pdf,fig)

        fig=page(pdf,"Préparation et intégrité","Récupération ciblée, géométrie et séparation des rôles",3)
        y=section(fig,.811,"Décodage et annulation du letterbox","Les points COCO17 gardent leur ordre latéralisé. Les tailles originales, les centres de pixels et le padding entier sont utilisés pour la carte inverse. Le diagnostic à quatre images atteint 4/4 boîtes et réduit la perte de 88,37 %, avec RMSE normalisée 0,04747, au-dessus du seuil 0,03000. L’image 279 atteint 4/17 au PCK.")
        y=section(fig,y,"Annotations synthétiques SyRIP","Les 694 composites appariables aux sources reprennent les 13 repères MINI-RGBD de la caméra source. La projection vers le rendu composite manque. Le périmètre étudié a écarté 854 synthétiques, avec 10 défauts démontrés et 844 cas incertains. Les 118 paires proches par décor ont motivé un regroupement de scènes.")
        y=section(fig,y,"Vérification MINI-RGBD","Les 22 465 membres récupérés ont été joints par identifiant, contrôlés CRC et SHA-256, puis validés par modalité. Le maximum d’erreur de reprojection sur les membres récupérés est de 0,077 px. Les transformations sont calculées à la volée.")
        y=section(fig,y,"Incident historique et séparation","Un audit ancien a ouvert 115 fichiers réservés, dont 15 dans un montage. Les traces disponibles ont été conservées. Les manifestes retrouvés ne montrent aucune inclusion dans les étapes d’entraînement examinées. Les lectures individuelles historiques n’étaient pas entièrement journalisées. Les lecteurs actuels contrôlent liste et rôle avant ouverture.")
        text(fig,y,"Sources locales : rapports de réparation, phase2d/v3 et incident_and_inventory.json.",size=9,color=MUTED)
        save(pdf,fig)

        fig=page(pdf,"Fine-tuning YOLO11n-Pose","CPU FP32 · lots et partitions historiques séparés",4)
        table(fig,.555,.25,("Modèle","Val.","AP OKS","AP boîte"),rows)
        y=section(fig,.515,"Du premier pilote à la reprise progressive","Pilote : 320 px, 5 époques, 360 mises à jour, gel initial de 10 couches. A abaisse le LR de 0,001 à 0,0001. L’instantané A à 43,24 % AP OKS améliore les fins d’époque du pilote, et reste sous le COCO de sa cohorte.")
        y=section(fig,y,"Checkpoint opérationnel","Sur 139/40 : lot 2, graine 2026, LR tête 3e-5, 8 mises à jour de warmup et gel initial du backbone et de BatchNorm. Le meilleur checkpoint est l’époque 2, mise à jour 140, tête de pose seule. Les étapes de dégel ultérieures n’ont pas remplacé ce modèle.")
        y=section(fig,y,"Expériences E2 à E5","Les augmentations photométriques E2 et géométriques E3, ainsi que le candidat 480 E5, n’ont pas atteint les critères de promotion de la série contrôlée. E4 était conditionnée au bénéfice des composants. Le protocole approfondi ultérieur compare deux graines avec le même développement.")
        text(fig,y,"Le passage de 42 à 40 images interdit une comparaison directe entre ces deux blocs.",size=9,color=MUTED)
        save(pdf,fig)

        fig=page(pdf,"Robustesse et transfert","Résultats de développement et intervalles par groupes de provenance",5)
        plot_image(fig,[.07,.537,.86,.27],RUN/"syrip-deep-v1-comparison/learning_curves.png")
        y=section(fig,.506,"Deux graines YOLO à 480 px",
                  "Gain moyen apparié de 4,82 points AP OKS sur l’historique à 480 px, IC95 [0,65 ; 9,47] sur 25 groupes. Le candidat 2027 atteint 71,32 % PCK et 40/40 appariements. Le COCO approfondi atteint 59,71 % AP sur 39/40 et reste un contrôle.")
        y=section(fig,y,"Occultation et donnateurs","L’occultation elliptique sévère passe de 27/40 à 29/40 après augmentation. Le gain AP de 1,05 point reste incertain, IC95 [−1,75 ; 4,67]. Sous bandes centrales les deux bras sont à 7/40. Le donneur MobileNet approfondi donne +1,40 point de PCK, IC95 [−0,10 ; 2,52].")
        y=section(fig,y,"Transfert top-down et contrôles FiDIP","Les réplications à trois graines donnent 32,89 % PCK pour A, 35,59 % pour B et 43,04 % pour E2 boîte annotée. La référence YOLO du même protocole donne 63,68 %. La variante E2 avec boîte YOLO atteint 42,89 %, et échoue sur une articulation essentielle et la latence hybride. FiDIP reste un contrôle externe.")
        save(pdf,fig)

        fig=page(pdf,"MobileNetV2 sur MINI-RGBD","25 points natifs · évaluation exclusivement synthétique",6)
        plot_image(fig,[.07,.515,.86,.29],RUN/"mini-extension-v1-fit/learning_curves.png")
        table(fig,.339,.15,("Évaluation","PCK@10 initial","PCK@10 final","RMSE finale"),[
            ["Historique · séq. 01",pct(mini["metrics"]["all_25"]["before"]["pck_px"]["10"]),pct(mini["metrics"]["all_25"]["after"]["pck_px"]["10"]),"45,31 px"],
            ["Extension, séq. 01","53,24 %",pct(extension["best"]["metrics"]["all_25"]["pck_px"]["10"]),"30,25 px"],
            ["Extension, séq. 12",pct(holdout["reference"]["all_25"]["pck_px"]["10"]),pct(holdout["best"]["all_25"]["pck_px"]["10"]),"40,58 px"],
        ])
        y=section(fig,.308,"Architecture et entraînement","Backbone ImageNet, tête de 25 cartes de chaleur et décodage subpixel. Entrée 192×256, lot 8, dégel progressif et BatchNorm figées. L’extension finit 6 750 mises à jour en 6 époques. L’époque 3 est choisie sur la séquence 01.")
        y=section(fig,y,"Décision","La séquence 12 gagne 3,22 points de PCK@10, mais les deux genoux, le coude gauche et la main droite échouent aux tolérances. L’extension reste expérimentale. Douze articulations sont homologues avec SyRIP. Les points non homologues restent séparés.")
        save(pdf,fig)

        fig=page(pdf,"Prédictions et erreurs","Exemple réel de validation en coordonnées anonymisées et rendu MINI-RGBD",7)
        pose=read(RUN/"syrip-aya-phase1-fit/validation_140.json")["poses"]
        candidate=next(v for k,v in pose.items() if k=="syrip:train_infant:106")
        ax=fig.add_axes([.09,.505,.79,.29])
        for key,idx,color in (("Repères annotés",candidate["truth"],ACCENT),("YOLO à 320 px",candidate["candidate"]["points"],"#b15b2f")):
            arr=np.array(idx)
            for i,j in EDGES:
                ax.plot(arr[[i,j],0],arr[[i,j],1],c=color,alpha=.65,lw=1.1)
            ax.scatter(arr[:,0],arr[:,1],c=color,s=14,label=key)
        ax.set_aspect("equal");ax.invert_yaxis();ax.legend(loc="lower left",fontsize=8);ax.set_xlabel("x (px)");ax.set_ylabel("y (px)")
        plot_image(fig,[.086,.205,.82,.25],RUN/"mini-extension-v1-fit/best-1-12-00306.png")
        text(fig,.163,"Au-dessus : pose réelle de développement issue de validation_140.json, sans pixels de l’image source. En dessous : exemple synthétique de la séquence 12, généré au moment de l’évaluation MINI-RGBD.",size=9)
        save(pdf,fig)

        fig=page(pdf,"Postures · baseline externe","MLP original, incertitude et revue à l’aveugle",8)
        ax=fig.add_axes([.16,.515,.67,.283]);ax.imshow(matrix,cmap="GnBu",vmin=0)
        four=["Dos","Ventre","Assis","Debout"]
        ax.set_xticks(range(4),four);ax.set_yticks(range(4),four)
        ax.set_xlabel("Classe prédite avec points YOLO");ax.set_ylabel("Classe prédite avec points annotés")
        for (r,c),value in np.ndenumerate(matrix):
            ax.text(c,r,str(value),color="white" if value>10 else INK,ha="center",va="center")
        y=section(fig,.46,"Architecture et limite","MLP officiel 24→128→64→16→4, 12 980 paramètres, CPU, SHA-256 vérifié. La normalisation par étendue des coordonnées absolues est reproduite. La matrice indique l’accord des entrées, 33/40, sur une cohorte sans labels de posture. Assis et debout ne deviennent jamais latéral.")
        y=section(fig,y,"Pseudo-labels · deux stress tests",
                  f"Des 92 propositions (41 dos, 51 ventre), {sum(labels['pseudo_stability']['dimmed'].values())} restent stables sous assombrissement simulé. Aucune ne conserve sa classe et son score sur les quatre masquages distaux et l’assombrissement. Le classement géométrique des 15 trames latérales conserve une stabilité médiane de {pct(labels['geometric_stress_p05_p50_p95'][1])} sous perturbation.")
        y=section(fig,y,"Qualification et stratégie","La file de 179 images est locale. Première lecture avec suggestion après choix provisoire, seconde lecture aveugle, désaccord exclu. Le MLP masqué ajoute 12 bits de visibilité, augmentation des absences et abstention. MLP transféré et aléatoire, SVM et forêt sont préparés. XGBoost et hybride RGB restent conditionnels.")
        save(pdf,fig)

        fig=page(pdf,"Synthèse SMIL et accès","Un prototype 3D avec mesures de support et limites explicites",9)
        for index,label in enumerate(("supine","prone","left_lateral","right_lateral")):
            plot_image(fig,[.087+.417*(index%2),.605-.18*(index//2),.396,.157],smil_dir/f"{label}-00-0.jpg")
            fig.text(.095+.417*(index%2),.607-.18*(index//2),label,color=INK,size=9,weight="bold")
        y=section(fig,.405,"Prototype expérimental","12 maillages, 24 vues : rotations locales, morphologies, deux angles et un panneau d’occultation. Le support doit inclure le tronc et le bassin avec une marge géométrique.")
        y=section(fig,y,"Échecs et limite physique","La première passe a rejeté 51 vues pour cadrage et 907 candidats pour support. La reconstruction de 16 références sur 20 reste sous 10 mm. Pression, collisions complètes et stabilité dynamique restent inconnues.")
        y=section(fig,y,"Nouvelles données","AIR-400 compte 120 clips latéraux dans l’étude secondaire. Jointure des labels RGB et droits à obtenir, comme pour Cambridge et Semmelweis.")
        text(fig,y,"SMIL : Fraunhofer IOSB et Max Planck Institute for Intelligent Systems.",size=8.5,color=MUTED)
        save(pdf,fig)

        fig=page(pdf,"Pilote de classification SMIL","24 rendus · 12 configurations · quatre groupes de séquences",10)
        methods=(("Transfer Learning","transfer"),("MLP aléatoire","scratch"),("MLP masqué","masked"),
                 ("SVM","svm"),("Random Forest","random_forest"))
        lines=[]
        for title,name in methods:
            first,second=(p["metrics"][f"{name}:all"]["selective"] for p in pilots)
            lines.append([title,pct(first["macro_f1_targets"]),pct(second["macro_f1_targets"]),pct(first["coverage"])])
        table(fig,.63,.176,("Modèle","F1 · 2026","F1 · 2027","Couverture 2026"),lines)
        m=np.array(pilots[0]["metrics"]["transfer:all"]["selective"]["confusion"])
        ax=fig.add_axes([.13,.326,.77,.227])
        ax.imshow(m,cmap="GnBu",vmin=0)
        names=["Dos","Ventre","Latéral","Unknown"]
        ax.set_xticks(range(4),names);ax.set_yticks(range(4),names)
        ax.set_xlabel("Sortie du MLP transféré · 2026");ax.set_ylabel("Classe construite")
        for (r,c),v in np.ndenumerate(m):
            ax.text(c,r,str(v),color="white" if v>5 else INK,ha="center",va="center")
        y=section(fig,.271,"Protocole et décision","Partitions par groupe de mouvement source. Les deux vues d’un même maillage restent ensemble. Sur 60 époques fixes, le MLP transféré utilise LR 0,001 et tête seule pendant 20 époques. Les MLP aléatoire et masqué utilisent LR 0,002, le SVM utilise C=1 et la forêt 120 arbres.")
        y=text(fig,y,"Seuil de score 0,70 et marge 0,15. Le MLP transféré atteint 88,89 % de balanced accuracy et 87,50 % d’accuracy à la graine 2026. Deux rendus latéraux sont pris pour un dos. L’écart entre graines et les quatre groupes limitent la comparaison. Aucun modèle trois classes n’est promu.",size=10)
        save(pdf,fig)

        fig=page(pdf,"Webcam et mouvement","Un flux RGB local pour les trois modules",11)
        y=section(fig,.811,"Architecture","Webcam unique → file de la dernière trame → détecteur et suivi One Euro → caractéristiques et mouvement → observations synchronisées. La capture et l’affichage sont découplés. Le RGB est matérialisé à la demande et les pertes de trames restent observables.")
        y=section(fig,y,"Incertitude et événements","Le mouvement repose sur les points effectivement observés et des fenêtres temporelles. Les transitions de qualité et de suivi ont un délai de persistance. Les points absents, maintenus et observés sont distincts. Les événements ne dérivent ni une respiration ni une obstruction en l’absence de signal.")
        y=section(fig,y,"Contrats d’intégration","nannycare.pose.v1 demeure disponible. nannycare.observations.v1 partage timestamp, frame_id, pistes et coordonnées originales/normalisées. Le crop de tête est optionnel. Wiame peut utiliser son détecteur ; Aicha reçoit les régions du torse ; Samia reçoit les événements, qualité et disponibilités. Le vrai HRNet-W18 facial reste à brancher.")
        y=section(fig,y,"Mesures",
                  f"Webcam locale sans affichage : {n(webcam['fps_after_first'])} FPS, {webcam['body_detected_frames']}/90 détections, {webcam['capture_failures']} erreur de capture, {n(webcam['p50_p95_ms']['capture_to_output'][1])} ms p95 capture→sortie et {n(webcam['peak_rss_mib'])} Mio. Le comparatif précédent avec affichage atteignait 25,14 FPS. Les conditions diffèrent.")
        text(fig,y,"Sur le rejeu apparié 1080p, 41,39 FPS équivalents sans MLP et 41,60 avec MLP. Le MLP avec préparation médiane prenait 0,168 ms.",size=9)
        save(pdf,fig)

        fig=page(pdf,"Vérifications et livrables","Tests, modèles retenus et limites de déploiement",12)
        y=section(fig,.811,"Tests réellement exécutés",
                  f"{passed} tests réussis, {st['failures']} échec et {st['errors']} erreur dans la suite contrôlée. Quatorze cas historiques contenant des accès potentiels hors périmètre ont été désélectionnés. Le rejeu de bout en bout sur 34 trames a confirmé le suivi perdu puis retrouvé, la disponibilité intermittente du mouvement et la sortie unknown.")
        y=section(fig,y,"Poids sélectionnés","Opérationnel : syrip-aya-phase1-fit/best.pt. Recherche 480 : syrip-deep-v1-seed-2027-matched/best.pt. MINI : mini-fit-v1/best.pt, avec l’extension séparée. Le MLP 4 classes reste une sonde à part. Les fichiers existants et leurs empreintes figurent dans checkpoints.json.")
        y=section(fig,y,"Limites scientifiques","La validation SyRIP sert au développement. Les scores MINI et SMIL ne mesurent pas la généralisation sur les nourrissons réels. Il manque une cohorte indépendante autorisée avec plusieurs sujets et séquences par classe. Un épisode latéral de 15 trames représente un seul groupe.")
        y=section(fig,y,"Conclusion","Le composant de pose corporelle et ses interfaces sont prêts pour le prototype local. Le pilote trois classes reste strictement contrôlé et synthétique. Les labels géométriques et pseudo-labels sont isolés. La validation réelle reste à obtenir et la posture opérationnelle reste unknown.")
        save(pdf,fig)

        fig=page(pdf,"Reproduction et références","Commandes à lancer depuis la racine du projet",13)
        y=.813
        commands=[
            ".venv/bin/python -B scripts/nannycare_webcam.py --webcam 0 --show",
            ".venv/bin/python -B scripts/syrip_external_posture.py --replay",
            ".venv/bin/python -B scripts/posture_annotation.py --open",
            ".venv/bin/python -B scripts/posture_model_comparison.py",
            ".venv/bin/python -B scripts/aya_final_report.py",
        ]
        for command in commands:
            fig.text(.085,y,command,size=8.6,family="monospace",color=BLUE);y-=.036
        y=section(fig,y-.015,"Rejouer sans écraser les expériences","aya_smil_geometry.py demande un nouveau dossier. aya_smil_posture_pilot.py accepte --seed et --output-stem. L’environnement local du pilote ajoute scikit-learn 1.7.2, joblib 1.5.2 et threadpoolctl 3.6.0 sous .venv/aya_research. Les JSON/CSV et tests.xml documentent les expériences.")
        reference_names={"smil":"SMIL · modèle officiel et licence","mini_rgbd":"MINI-RGBD · publication et licence",
                         "syrip_and_open_posture":"SyRIP Posture · code, poids et documentation",
                         "air400":"AIR-400 · archive et étude secondaire","cambridge":"Cambridge · données sous accord",
                         "semmeIweis":"Semmelweis · positions latérales séparées","infantnet":"InfantNet · annotations de pose",
                         "rousey":"Rousey · limites du regroupement des classes","infact":"InFact · accès conditionnel",
                         "ultralytics":"Ultralytics · licences logicielles"}
        for key,description in reference_names.items():
            fig.text(.085,y,description,size=9.4,color=ACCENT,url=sources[key]["url"]);y-=.023
        text(fig,y,"Les liens supplémentaires et conditions détaillées sont enregistrés dans sources.json.",size=9,color=MUTED)
        save(pdf,fig)
        if release is not None:
            selected=release["selected"]
            test=release["internal_test"]
            fig=page(pdf,"Mise à jour · postures","Mise en service expérimentale du modèle trois classes",14)
            y=section(fig,.811,"Modèle expérimental",
                      f"80 configurations et 160 rendus SMIL, séparés en 80 train, 40 validation et 40 test synthétique. "
                      f"Le MLP masqué, graine {selected['seed']}, est retenu à l’époque {selected['epoch']} sur la validation synthétique "
                      f"avec {pct(selected['validation']['macro_f1_targets'])} de Macro-F1.")
            y=section(fig,y,"Test interne",
                      f"Macro-F1 {pct(test['macro_f1_targets'])}, balanced accuracy {pct(test['balanced_accuracy_targets'])}, "
                      f"couverture {pct(test['coverage'])}. Les quatre abstentions sont latérales. Un seul groupe source "
                      "est présent dans le test synthétique, et aucun label réel n’est qualifié.")
            y=section(fig,y,"Webcam et intégration","Le mode --experimental-posture relie le classificateur à la sortie YOLO et au filtre temporel. Le mode normal conserve unknown. Le contrat position_observation transmet un statut expérimental et une durée. Le contexte de sommeil reste indisponible.")
            y=section(fig,y,"Qualification réelle","La présélection SyRIP comprend 34 groupes de provenance. MINI-RGBD fournit cinq trames prioritaires du même épisode latéral. Ces indices guident la revue indépendante. Voir Rapport_Posture_Classification.pdf pour les résultats détaillés.")
            save(pdf,fig)
    draft.replace(PDF)
    print(f"{PDF} · {PDF.stat().st_size} octets · {14 if release else 13} pages")


if __name__=="__main__":
    build()
