"""Generate the posture-specific evidence and PDF."""

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.aya_final_report import OUT, PdfPages, page, pct, plot_image, plt, save, section, table, text, read
import numpy as np

PDF=OUT/"Rapport_Posture_Classification.pdf"
SMIL=ROOT/"runs/finetuning/syrip-posture/smil-posture-v3"


def confusion(matrix, ax):
    values=np.asarray(matrix)
    ax.imshow(values,cmap="GnBu",vmin=0)
    axes=["Dos","Ventre","Côté","Unknown"]
    ax.set_xticks(range(4),axes)
    ax.set_yticks(range(4),axes)
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Posture construite")
    for (i,j),value in np.ndenumerate(values):
        ax.text(j,i,str(value),ha="center",va="center",color="white" if value>values.max()*.6 else "#142537")


def main():
    data=read(OUT/"posture_metrics.json")
    web=read(OUT/"posture_webcam.json") if (OUT/"posture_webcam.json").exists() else {}
    replay=read(OUT/"posture_replay.json")
    stress=read(OUT/"posture_robustness.json")
    picked,test=data["selected"],data["internal_test"]
    for folder in ("confusion_matrices","learning_curves","qualitative_results"):
        (OUT/folder).mkdir(exist_ok=True)
    for part,values in (("validation",picked["validation"]),("synthetic_internal_test",test)):
        fig,ax=plt.subplots(figsize=(5,4),layout="constrained")
        confusion(values["confusion"],ax)
        fig.savefig(OUT/"confusion_matrices"/f"{part}.png",dpi=160)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.8,3.0),layout="constrained")
    for arm in sorted({r["arm"] for r in data["curves"]}):
        rows=[r for r in data["curves"] if r["seed"]==picked["seed"] and r["arm"]==arm]
        epochs=[r["epoch"] for r in rows]
        axes[0].plot(epochs,[r["loss"] for r in rows],label=arm)
        axes[1].plot(epochs,[r["val_f1"] for r in rows],label=arm)
    axes[0].set_ylabel("Entropie croisée")
    axes[1].set_ylabel("Macro-F1 de validation")
    for ax in axes:
        ax.set_xlabel("Époque")
        ax.legend(fontsize=7)
        ax.grid(alpha=.2)
    curves=OUT/"learning_curves/posture_neural.png"
    fig.savefig(curves,dpi=160)
    plt.close(fig)
    chosen=[]
    for target in (0,1,2):
        chosen.append(next(r for r in data["holdout_predictions"] if r["target"]==target and r["prediction"]==target))
    chosen.append(next(r for r in data["holdout_predictions"] if r["prediction"]==3))
    fig,axes=plt.subplots(2,2,figsize=(7,5),layout="constrained")
    names=("dos","ventre","côté","unknown")
    for ax,row in zip(axes.flat,chosen,strict=True):
        ax.imshow(plt.imread(SMIL/row["image"]))
        ax.set_title(f'{names[row["target"]]} → {names[row["prediction"]]}')
        ax.axis("off")
    qualitative=OUT/"qualitative_results/synthetic_predictions.png"
    fig.savefig(qualitative,dpi=160)
    plt.close(fig)
    draft=PDF.with_suffix(".tmp")
    with PdfPages(draft,metadata={"Title":"NANNYCARE — Posture Classification","Author":"Aya Abbay"}) as pdf:
        fig=page(pdf,"Classification des postures","État au 29 novembre 2026 · évaluation synthétique expérimentale",1)
        y=section(fig,.81,"Décision","Le MLP avec masques de visibilité est intégré en mode expérimental. Le mode par défaut conserve unknown. La validation réelle à trois classes reste ouverte.")
        y=section(fig,y,"Cohortes et choix de provenance","Le nouveau corpus comprend 80 configurations et 160 rendus SMIL. Entraînement 80 rendus des séquences 02 et 04. Validation 40 de la 06. Test interne 40 de la 07. Les vues d’une configuration et les variantes d’une même séquence restent ensemble.")
        y=section(fig,y,"Niveaux de preuve","Les classes construites de SMIL encadrent le test synthétique interne. Les 92 propositions SyRIP restent des pseudo-labels et les 15 trames MINI-RGBD de l’épisode 05 restent des labels faibles. Les catégories humaines et officielles qualifiées pour ce travail ont chacune un effectif nul.")
        y=section(fig,y,"Contrôles géométriques","L’orientation utilise le tronc et le bassin par rapport au plan de support. Le prototype confronte les 24 articulations SMIL à la source, puis filtre les références au-delà de 10 mm de RMSE. Les contacts du tronc et du bassin, la pénétration du support et les croisements sévères des segments sont contrôlés.")
        text(fig,y,"La stabilité dynamique, les collisions complètes du maillage et la visibilité anatomique restent non validées. La projection et le masquage par panneau sont enregistrés. SMIL est utilisé localement dans le cadre de sa licence de recherche non commerciale.")
        save(pdf,fig)

        fig=page(pdf,"Méthodes et apprentissage","YOLO opérationnel figé · 320 px · aucune mise à jour de la pose",2)
        lines=[]
        for row in data["experiments"]:
            if row["seed"]==2026:
                other=next(r for r in data["experiments"] if r["seed"]==2027 and r["model"]==row["model"])
                lines.append([row["model"],pct(row["validation"]["macro_f1_targets"]),pct(other["validation"]["macro_f1_targets"])])
        table(fig,.562,.242,("Modèle","Macro-F1 2026","Macro-F1 2027"),lines)
        plot_image(fig,[.059,.288,.886,.23],curves)
        y=section(fig,.249,"Hyperparamètres","AdamW, 120 époques maximum, patience 20 après l’époque 40. Tête seule à 0,001. Fine-tuning avec dégel après 20 époques et LR 0,0003. Les bras aléatoire et masqué utilisent 0,002. Seuil de score 0,70 et marge 0,15.")
        text(fig,y,"L’entrée masquée combine 24 coordonnées centrées et mises à l’échelle par le torse avec 12 bits de visibilité. Le masquage aléatoire des points distaux conserve les quatre ancrages et huit observations. SVM équilibré et forêt de 120 arbres. XGBoost et RGB hybride non retenus à ce stade.")
        save(pdf,fig)

        fig=page(pdf,"Test interne synthétique","Séquence 07 isolée · évaluation après sélection",3)
        plot_image(fig,[.17,.465,.66,.344],OUT/"confusion_matrices/synthetic_internal_test.png")
        rows=[[k,pct(v["precision"]),pct(v["recall"]),str(v["support"])] for k,v in test["per_class"].items() if v["support"]]
        table(fig,.284,.152,("Classe","Précision","Rappel","N"),rows)
        y=section(fig,.247,"Résultats",f"Macro-F1 {pct(test['macro_f1_targets'])}, balanced accuracy {pct(test['balanced_accuracy_targets'])}, accuracy {pct(test['accuracy'])} et couverture {pct(test['coverage'])}. Quatre latéraux ont produit unknown. Le jeu ne comporte aucune vérité terrain unknown.")
        text(fig,y,f"Après suppression simulée de deux points distaux, la couverture est de {pct(stress['distal_missing']['coverage'])}. "
                   "La suppression d’une épaule ou une inversion signalée provoque 40 abstentions. "
                   "Le test concerne une seule séquence et des vues corrélées.",size=9.5)
        save(pdf,fig)

        fig=page(pdf,"Prédictions et revue réelle","Étiquettes construites et cas à annoter",4)
        plot_image(fig,[.066,.348,.868,.475],qualitative)
        y=section(fig,.308,"MINI-RGBD","Séquence 05, trames 00920–00934. Le seuil technique de 70 % de stabilité avec erreur médiane du plan au plus à 8 mm retient cinq priorités. L’écart SMIL d’environ 35 mm et la provenance unique imposent un usage de revue.")
        y=section(fig,y,"SyRIP","Une présélection de 34 groupes distincts répartit les suggestions dos/ventre et des géométries à examiner pour le côté. Les catégories de tri ne sont pas des labels. Deux lectures indépendantes et les droits d’usage sont requis. Le test historique reste scellé.")
        save(pdf,fig)

        fig=page(pdf,"Webcam et fusion","Postures temporelles et abstention",5)
        y=section(fig,.81,"Intégration","La webcam appelle le MLP après YOLO et publie une observation par trame. Une faible luminosité, des points essentiels absents ou incohérents, l’ambiguïté ou la perte du suivi entraînent l’abstention. La temporisation remet à zéro l’état lors d’une rupture ou d’un changement de piste.")
        y=section(fig,y,"Temporisation","À 20 Hz sur des scores simulés, l’absence de persistance laisse passer quatre trames erronées. Les durées 0,25 s et 0,55 s suppriment ces quatre sorties. La temporisation conservée produit un retard mesuré de 0,60 s dans ce scénario.")
        if web and all("fps_after_first" in v for v in web.values()):
            a,b=web["baseline"],web["experimental"]
            bench=(f"Passages caméra successifs sans affichage. {a['fps_after_first']:.2f} FPS sans classificateur, "
                   f"{b['fps_after_first']:.2f} avec. Capture vers résultat p95 {a['p50_p95_ms']['capture_to_output'][1]:.2f} / "
                   f"{b['p50_p95_ms']['capture_to_output'][1]:.2f} ms. RAM maximale {a['peak_rss_mib']:.1f} / "
                   f"{b['peak_rss_mib']:.1f} Mio. Les deux passages étaient sombres et sans corps détecté.")
        else:
            bench="Les mesures webcam actualisées ont échoué côté acquisition. Les benchmarks archivés restent disponibles pour le pipeline antérieur."
        y=section(fig,y,"Mesures webcam",bench)
        y=text(fig,y,f"Sur le rejeu SyRIP apparié, le classificateur complet prend {replay['mlp_p50_p95_ms'][0]:.3f} ms en médiane. "
                     "Les points et boîtes YOLO restent identiques. Les FPS de rejeu excluent la capture.",size=9.5)-.014
        y=section(fig,y,"Contrat Samia","Sortie expérimentale avec confiance, qualité, durée et état de suivi. Un indicateur d’observation ventrale/latérale soutenue demande 1,5 s, seuil technique. Le contexte de sommeil et position_concern restent indisponibles. La fusion décide selon ses propres observations.")
        fig.text(.085,y,"Recommandation de positionnement au coucher · American Academy of Pediatrics",size=9,color="#097767",
                 url="https://www.healthychildren.org/English/ages-stages/baby/sleep/Pages/Where-We-Stand-Back-To-Sleep.aspx")
        text(fig,y-.026,"L’AAP recommande de coucher les nourrissons sur le dos. Cette recommandation ne fixe aucun seuil logiciel. Le prototype produit une observation et ne remplace pas l’avis du pédiatre.",size=9)
        save(pdf,fig)
    draft.replace(PDF)
    print(f"{PDF} · 5 pages · {PDF.stat().st_size} octets")


if __name__=="__main__":
    main()
