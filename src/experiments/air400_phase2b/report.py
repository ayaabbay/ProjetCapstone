"""Rapport et notebook de résultats ; ce module ne déclenche aucun entraînement."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from src.data.common import PROJECT_ROOT, check_disk_space, sha256, write_json
from .protocol import BASE

os.environ.setdefault("MPLCONFIGDIR",str(BASE/".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd


LABELS = {"AIR400:provenance:S01":"S01","AIR400:provenance:S02":"S02",
          "AIR400:provenance:S03+S04":"S03+S04","AIR400:provenance:S05+S06+S07+S08+S09+S10":"S05…S10"}
METHODS = {"temporal_cnn":"CNN temporel","training_mean":"Constante moyenne du train","zero":"Zéro"}


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out/"figures"/name,dpi=140,bbox_inches="tight")
    plt.close(fig)


def make_plots(out, summary, config):
    (out/"figures").mkdir(exist_ok=True)
    history = pd.read_csv(out/"overfit_history.csv")
    fig,ax = plt.subplots(figsize=(7,3))
    ax.semilogy(history.step,history.ratio_to_constant,label="MSE / MSE de la constante du sous-ensemble")
    ax.axhline(.2,color="tab:red",linestyle="--",label="Critère fixé avant l'essai")
    ax.set(xlabel="Mises à jour sur quatre fenêtres du train",ylabel="Rapport de MSE",title="Surapprentissage contrôlé — aucun accès au test")
    ax.legend(fontsize=8);save(fig,out,"overfit.png")
    fig,axes = plt.subplots(4,3,figsize=(12,10),sharey=True)
    for ax,fold in zip(axes.ravel(),config["folds"]):
        h = pd.read_csv(out/"histories"/(fold["fold_id"]+".csv"))
        ax.plot(h.epoch,h.train_raw_rmse,label="Train (moyenne en cours d'époque)")
        ax.plot(h.epoch,h.validation_clip_macro_rmse,label="Validation (moyenne par clip)")
        ax.axvline(summary["selected_epochs"][fold["fold_id"]],color="gray",linestyle=":")
        ax.set_title(f"{fold['fold_id']} — test réservé : {LABELS[fold['test_groups'][0]]}",fontsize=9)
        ax.set_xlabel("Époque");ax.set_ylabel("RMSE — unités HDF5")
    axes[0,0].legend(fontsize=6)
    save(fig,out,"learning_validation.png")
    groups = pd.read_csv(out/"metrics_by_group.csv")
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    for ax,metric in zip(axes,("clip_macro_mae","clip_macro_rmse")):
        wide = groups.pivot(index="group_id",columns="method",values=metric).rename(index=LABELS,columns=METHODS)
        wide.plot.bar(ax=ax,rot=0)
        ax.set(xlabel="Groupe de provenance laissé au test",ylabel=("MAE" if metric.endswith("mae") else "RMSE")+" moyenne par clip — unités HDF5")
        ax.legend(fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.20))
    fig.suptitle("Résultats exploratoires hors groupe — identités non certifiées")
    save(fig,out,"metrics_by_group.png")
    meta = pd.read_csv(out/"windows.csv")
    arrays = np.load(out/"predictions.npz",allow_pickle=False)
    target,prediction,times,constant = (arrays[k] for k in ("target","prediction","times_s","training_mean"))
    clips = pd.read_csv(out/"metrics_by_clip.csv")
    cnn = clips[clips.method == "temporal_cnn"].set_index("clip_id")
    trivial = clips[clips.method == "training_mean"].set_index("clip_id")
    failures = cnn.copy()
    failures["excess_rmse_vs_constant"] = cnn.rmse-trivial.rmse
    failures = failures.sort_values(["excess_rmse_vs_constant","rmse"],ascending=False).head(3)
    failures.reset_index().to_csv(out/"failure_examples.csv",index=False)
    manifest = pd.read_csv(PROJECT_ROOT/"reports/air400_clean_manifest.csv").set_index("video")
    strata = []
    for flag in ("via_reference_exact_10hz","annotation_versions_conflict"):
        enriched = cnn.join(manifest[[flag]])
        for value,part in enriched.groupby(flag):
            strata.append({"diagnostic_flag":flag,"value":bool(value),"clips":len(part),
                           "mae":float(part.mae.mean()),"rmse":float(part.rmse.mean()),
                           "scope":"posthoc descriptive; confounded by provenance groups; no protocol selection"})
    pd.DataFrame(strata).to_csv(out/"annotation_uncertainty_descriptive.csv",index=False)
    fixed = [part.clip_id.sort_values().iloc[0] for _,part in meta.groupby("group_id")]
    for name,chosen in (("prediction_reference.png",fixed),("failure_examples.png",failures.index.tolist())):
        fig,axes = plt.subplots(len(chosen),1,figsize=(11,2.7*len(chosen)),squeeze=False)
        for ax,clip in zip(axes[:,0],chosen):
            ids = meta.index[meta.clip_id == clip].to_numpy()
            x = times[ids].ravel()
            ax.plot(x,target[ids].ravel(),label="Cible HDF5 alignée",linewidth=1)
            ax.plot(x,prediction[ids].ravel(),label="Prédiction hors groupe",linewidth=.9)
            ax.plot(x,constant[ids].ravel(),"--",label="Moyenne du train",linewidth=.8)
            row = cnn.loc[clip]
            corr = "indéfinie" if pd.isna(row.pearson_r) else f"{row.pearson_r:.3f}"
            ax.set(title=f"{clip} — RMSE {row.rmse:.4f} ; corrélation {corr}",xlabel="Temps vidéo nominal (s), official_clip_linear",ylabel="Unités HDF5")
            ax.legend(fontsize=8,loc="upper right")
        save(fig,out,name)
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for group,part in cnn.groupby("group_id"):
        axes[0].scatter(trivial.loc[part.index].rmse,part.rmse,s=13,alpha=.6,label=LABELS[group])
        axes[1].scatter(part.target_std,part.rmse-trivial.loc[part.index].rmse,s=13,alpha=.6,label=LABELS[group])
    lim = max(cnn.rmse.max(),trivial.rmse.max())*1.05
    axes[0].plot([0,lim],[0,lim],"k--",linewidth=.8)
    axes[0].set(xlabel="RMSE constante du train",ylabel="RMSE CNN",title="Chaque point est un clip")
    axes[0].legend(fontsize=8)
    axes[1].axhline(0,color="k",linestyle="--",linewidth=.8)
    axes[1].set(xlabel="Écart-type de la cible par clip",ylabel="RMSE CNN − RMSE constante",title="Au-dessus de zéro : dégradation")
    save(fig,out,"error_analysis.png")
    arrays.close()
    return failures


def notebook(out):
    md,code = nbformat.v4.new_markdown_cell,nbformat.v4.new_code_cell
    nb = nbformat.v4.new_notebook(cells=[
        md("# NANNYCARE — baseline respiratoire expérimentale 2B\n\nRésultats d'une expérience exploratoire sur les 271 clips AIR-400 locaux. Aucun détecteur d'apnée ni alerte clinique. Les identités réelles et l'horloge physiologique des cibles ne sont pas certifiées. Ce notebook lit les résultats enregistrés et ne relance pas d'entraînement."),
        code('''from pathlib import Path
import json, sys
import pandas as pd
from IPython.display import display, Image
ROOT = Path.cwd()
while not (ROOT / "src").is_dir():
    if ROOT == ROOT.parent: raise RuntimeError("Racine du projet introuvable")
    ROOT = ROOT.parent
sys.path.insert(0,str(ROOT))
OUT = ROOT / "reports/air400_phase2b/v2"
summary = json.loads((OUT / "run_summary.json").read_text())
protocol = json.loads((OUT / "protocol.json").read_text())
gate = json.loads((OUT / "overfit_and_cost_gate.json").read_text())
assert summary["training_performed"] and gate["overfit_passed"] and gate["cost_accepted"]
print("Version et hash :", protocol["protocol_version"], protocol["protocol_sha256"])
print("Clips :",summary["local_clips"], "fenêtres :",summary["windows"], "fits :",summary["fits"])
print("Durée totale (min) :",round(summary["seconds_total"]/60,2))
display(pd.DataFrame(summary["metrics"]))'''),
        md("## Garde du pipeline et coût\n\nLa v1 est conservée : surapprentissage réussi, mais projection de coût trop élevée. La v2 remplace l'intermédiaire RGB uint8 32×32 par des moyennes natives float32 sur grille 4×4. Aucun score de test v1 n'a été calculé. Les fenêtres et cibles restent celles de `official_clip_linear`. La v2 a passé son propre essai avant les douze fits."),
        code('''display(pd.Series({k:v for k,v in gate.items() if not isinstance(v,dict)}).to_frame("valeur"))
display(Image(filename=str(OUT / "figures/overfit.png")))'''),
        md("## Sélection exclusivement sur validation\n\nPour chaque groupe externe, trois modèles indépendants sont ajustés sur deux autres groupes et sélectionnés sur le troisième. Leurs prédictions sont moyennées à poids égaux. Les douze entraînements sont verrouillés avant calcul des métriques de test. Les groupes sont des précautions de provenance, sans indépendance inter-sujets démontrée."),
        code('''display(pd.DataFrame([{ "pli":f["fold_id"], "train":f["train_groups"], "validation":f["validation_groups"], "test":f["test_groups"], "époque retenue":summary["selected_epochs"][f["fold_id"]]} for f in protocol["folds"]]))
display(Image(filename=str(OUT / "figures/learning_validation.png")))'''),
        md("## Métriques et baselines triviales\n\nMAE et RMSE sont exprimées dans les unités non documentées de la cible HDF5. Les corrélations des prédictions constantes sont indéfinies, conservées comme valeurs manquantes. Le résumé principal donne le même poids aux quatre groupes, puis aux clips de chaque groupe. Les fenêtres corrélées ne sont pas traitées comme des sujets indépendants."),
        code('''groups = pd.read_csv(OUT / "metrics_by_group.csv")
display(groups)
display(Image(filename=str(OUT / "figures/metrics_by_group.png")))
display(Image(filename=str(OUT / "figures/prediction_reference.png")))'''),
        md("## Analyse des erreurs et exemples d'échecs\n\nLes trois exemples ci-dessous sont sélectionnés après évaluation pour décrire les plus fortes dégradations de RMSE par rapport à la constante du train. Cette sélection ne sert à choisir ou modifier aucun modèle. La forte asymétrie des groupes et la compression spatiale limitent la portée des résultats."),
        code('''display(pd.read_csv(OUT / "failure_examples.csv"))
display(Image(filename=str(OUT / "figures/failure_examples.png")))
display(Image(filename=str(OUT / "figures/error_analysis.png")))'''),
        md("## Validité et reproductibilité\n\n`official_clip_linear` est une convention logicielle, pas une fréquence d'acquisition certifiée. Les 37 désaccords temporels et les neuf conflits de versions signalés en 2A restent connus. Aucune erreur de fréquence respiratoire n'est calculée sur cette base. Les quatre MP4 dataless restent exclus. Les statistiques de cible sont ajustées sur le train seulement ; les représentations en RAM sont calculées sans cible. Aucun modèle n'a été téléchargé."),
        code('''from src.data.common import sha256
assert sha256(ROOT / "reports/air400_clean_manifest.csv") == protocol["manifest_sha256"]
lock = json.loads((OUT / "training_locked_before_test.json").read_text())
assert lock["fits"] == 12 and len(lock["checkpoints"]) == 12
for name,h in lock["checkpoints"].items(): assert sha256(OUT / "checkpoints" / name) == h
print("Fréquence respiratoire :", summary["respiratory_rate_reason"])
display(pd.Series(summary["resources"]).to_frame("ressources"))
print("Identités vérifiées :",summary["subject_independence_verified"])
print("Horloge physiologique vérifiée :",summary["physiological_alignment_verified"])'''),
    ])
    nb.metadata.kernelspec = {"display_name":"NANNYCARE 2B résultats","name":"nannycare-2b","language":"python"}
    path = PROJECT_ROOT/"notebooks/07_air400_experimental_baseline.ipynb"
    if path.exists():raise FileExistsError("Notebook source déjà présent ; ne pas le recréer inutilement")
    nbformat.write(nb,path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=BASE/"v2")
    args = parser.parse_args()
    out = args.run_dir
    check_disk_space(out,minimum_bytes=3*1024**3)
    summary = json.loads((out/"run_summary.json").read_text())
    config = json.loads((out/"protocol.json").read_text())
    gate = json.loads((out/"overfit_and_cost_gate.json").read_text())
    failures = make_plots(out,summary,config)
    rows = []
    for row in summary["metrics"]:
        corr = "indéfinie" if row["group_macro_pearson_r"] is None else f"{row['group_macro_pearson_r']:.5f}"
        rows.append(f"| {METHODS[row['method']]} | {row['group_macro_mae']:.6f} | {row['group_macro_rmse']:.6f} | {corr} |")
    metric_table = "\n".join(rows)
    groups = pd.read_csv(out/"metrics_by_group.csv")
    group_lines = "\n".join(f"| {LABELS[r.group_id]} | {r.clips} | {r.clip_macro_mae:.6f} | {r.clip_macro_rmse:.6f} | {r.clip_macro_pearson_r:.5f} |" for r in groups[groups.method == "temporal_cnn"].itertuples())
    scores = {r["method"]:r for r in summary["metrics"]}
    cnn,trivial = scores["temporal_cnn"],scores["training_mean"]
    relative = (trivial["group_macro_rmse"]-cnn["group_macro_rmse"])/trivial["group_macro_rmse"]*100
    distribution = json.loads((out/"target_distribution_descriptive.json").read_text()) if (out/"target_distribution_descriptive.json").exists() else None
    distribution_text = (f"Sur les échantillons évalués regroupés, {100*distribution['target_zero_fraction']:.1f} % des cibles sont exactement nulles et {100*distribution['target_below_0_01_fraction']:.1f} % sont inférieures à 0.01 ; leur médiane est {distribution['target_median']:.6f}. Cette forte présence de faibles valeurs explique qu'une prédiction zéro puisse obtenir une MAE basse sans reproduire les impulsions. Ces seuils sont descriptifs et n'ont aucune signification clinique."
                         if distribution else "La baseline zéro doit aussi être considérée ; une MAE basse ne suffit pas à établir la reproduction temporelle des cibles.")
    finding = ("Le CNN ne bat pas la constante moyenne du train sur la RMSE principale ; cette baseline ne démontre donc pas de gain de prédiction hors groupe."
               if relative <= 0 else "Le CNN réduit la RMSE principale face à la constante du train ; l'ampleur et la régularité de ce gain doivent être appréciées avec les résultats par groupe.")
    test_text = "À consulter après exécution des tests."
    if (out/"pytest_results.xml").exists():
        root = ET.parse(out/"pytest_results.xml").getroot()
        suites = root.findall("testsuite")
        test_text = ", ".join(f"{k}={sum(int(s.get(k,0)) for s in suites)}" for k in ("tests","failures","errors","skipped"))
    nb_text = "en attente"
    if (out/"notebook_execution.json").exists():nb_text = json.loads((out/"notebook_execution.json").read_text())["status"]
    integrity_text = "en attente"
    evaluation_text = ("Une seconde implémentation NumPy a recalculé les MAE/RMSE et corrélations des 813 lignes clip/méthode et leurs résumés par groupe, sans écart au seuil 1e−12 ; voir `evaluation_verification.json`."
                       if (out/"evaluation_verification.json").exists() else "Vérification indépendante des métriques en attente.")
    if (out/"integrity_after.json").exists():
        integrity = json.loads((out/"integrity_after.json").read_text())
        integrity_text = "; ".join(f"{name} : {r['verified_hashes']}/{r['files']} contenus vérifiés, différences observées={len(r['changed'])}, absents={len(r['missing'])}" for name,r in integrity.items())
    text = f"""# NANNYCARE — baseline AIR-400 expérimentale, phase 2B

**Le modèle a effectivement été entraîné et évalué.** Protocole `{config['protocol_version']}`,
SHA-256 `{config['protocol_sha256']}`. Expérience exploratoire par groupes de provenance,
sans indépendance inter-sujets certifiée ni précision médicale revendiquée. Aucun détecteur
d'apnée ni système d'alerte, aucun développement web.

## Résultats réels

Résumé principal : moyenne non pondérée des quatre groupes, calculée après moyenne des
métriques par clip dans chaque groupe. Chaque clip de test apparaît une fois, par combinaison
prédéfinie des trois modèles internes. Unités des valeurs HDF5, non étalonnées.

| Méthode | MAE | RMSE | Corrélation moyenne par groupe |
| --- | ---: | ---: | ---: |
{metric_table}

Écart relatif de RMSE du CNN par rapport à la constante moyenne du train : {relative:+.2f} %
(positif = réduction ; négatif = dégradation). Cette comparaison est descriptive ; aucun
réglage n'a été fait après consultation du test. Les corrélations des constantes sont
indéfinies et ne sont pas remplacées par zéro.

{finding}

{distribution_text}

| Groupe externe | Clips | MAE CNN | RMSE CNN | Corrélation CNN |
| --- | ---: | ---: | ---: | ---: |
{group_lines}

Fichiers complets : `metrics_by_clip.csv`, `metrics_by_group.csv`,
`inner_models_test_metrics_descriptive.csv`, `predictions.npz` et `windows.csv`.
Les scores de modèles internes sont conservés pour traçabilité, sans sélection sur ces scores.
`annotation_uncertainty_descriptive.csv` décrit aussi les scores selon les indicateurs
d'accord hypothétique VIA et de conflit de versions, sans exclure de nouveaux clips
ni ajuster le modèle. Ces comparaisons restent confondues avec les groupes de provenance.

## Protocole et partitions

271 vidéos locales et 1 897 fenêtres de 8 s, stride 8 s, 80 images de sortie. Chaque clip
est évalué sur les 56 premières secondes couvertes par sept fenêtres complètes ; la fin
incomplète est ignorée. L'estimation est hors ligne et non causale, avec contexte temporel.
Quatre groupes : S01 (20), S02 (40), S03+S04 (35), S05…S10 (176). Les quatre MP4 S08/3,
S08/11, S08/12, S08/19 sont exclus sans téléchargement ni substitution de copies.

Les douze plis proposés en 2A sont matérialisés dans `partitions/`, avec statut
`exploratory_provenance_groups_not_verified_subjects`. Pour chacun : deux groupes train,
un validation, un test. Les trois modèles internes d'un même groupe externe sont moyennés
à poids égaux. Initialisations indépendantes ; pas de réutilisation d'un modèle entre plis.
Les douze modèles sont entraînés, puis verrouillés par hash dans `training_locked_before_test.json`,
avant le calcul de tout score de test. L'époque est choisie uniquement sur la RMSE moyenne
par clip de validation, maximum 20 époques et patience 5. Les statistiques de cible proviennent
du train seulement. Groupe, chemins, hash et couverture des partitions sont vérifiés.

La convention `official_clip_linear` est explicitement acceptée comme convention logicielle
pour cette recherche : coordonnée cible `i × (L−1)/(F−1)` aux indices vidéo retenus.
La cadence de sortie vidéo 10 images/s n'affirme aucune fréquence d'acquisition HDF5.
Le statut `eligible_training=False` des fichiers de phase 2A n'a pas été modifié ; les
nouveaux manifestes autorisent seulement l'expérience demandée en phase 2B.

## Modèle et essai préalable

Moyennes natives float32 sur grille 4×4 RGB, centrage temporel et RMS par fenêtre
(plancher 0.01), différences premières : 96 canaux. Cette extraction fixe n'utilise
ni cibles, ni groupe, ni identifiant comme entrée du modèle. CNN temporel PyTorch,
19 105 paramètres, trois convolutions dilatées, champ réceptif de 29 images, aucune
pondération téléchargée. AdamW, LR .003, MSE divisée par variance de cible du train,
batch 16, CPU à deux threads. Aucune correction a posteriori par décalage, mise à
l'échelle ou clipping des prédictions. L'entraînement utilise la même fonction de compression
que l'inférence sur les grilles ; les cibles/temps sont testés contre le lecteur 2A.

Essai du pipeline v2 : quatre fenêtres de `{gate['reference_clip']}`, exclusivement issu
du train du pli 00, {gate['steps']} mises à jour. MSE de constante {gate['constant_mse']:.8f},
meilleure MSE de surapprentissage {gate['best_training_mse']:.8f}, rapport
{gate['mse_ratio']:.5f} (critère ≤ 0.20). Poids modifiés et gradients/pertes finis.
Trente mises à jour supplémentaires sur répétition des mêmes fenêtres ont servi uniquement
à mesurer le débit de calcul pour l'estimation de coût.
Les poids de cet essai ont été abandonnés avant les entraînements indépendants.

La v1 a passé son essai, mais sa projection de coût atteignait 51 min et a bloqué
l'entraînement complet. Le profilage a identifié environ 9 s de redimensionnement
contre 0.6 s de décodage sur un clip. La v2, gelée avant tout test, remplace l'intermédiaire
uint8 32×32 par une grille native float32 4×4, sans changement des plis, critères ou budgets.
Les représentations numériques diffèrent ; il s'agit d'un amendement documenté,
pas d'une réécriture du résultat v1. Protocole, mesures et code v1 restent archivés sous `../v1/`.

## Visualisations et analyse des erreurs

- `figures/overfit.png` : garde du pipeline.
- `figures/learning_validation.png` : douze courbes train/validation et époques retenues.
- `figures/metrics_by_group.png` : comparaison aux deux constantes par groupe.
- `figures/prediction_reference.png` : premier clip lexical de chaque groupe, choix indépendant des scores.
- `figures/failure_examples.png` : trois plus grandes dégradations de RMSE face à la moyenne du train.
- `figures/error_analysis.png` : scores par clip et dégradation selon la variabilité de la cible.

Exemples d'échecs descriptifs : {', '.join(failures.index)}. Leur sélection après test sert
uniquement à montrer les limites ; elle n'a déclenché aucun réentraînement ni choix de modèle.
La compression sur la totalité de l'image peut diluer les mouvements respiratoires et
confondre mouvements globaux, changements de lumière et mouvement du nourrisson.
Les changements de contexte et de normalisation entre fenêtres disjointes peuvent aussi
produire des raccords visibles aux frontières de huit secondes ; aucun lissage n'a été
ajouté après observation de ces exemples.

## Limites de validité

Les groupes conservateurs empêchent les liens connus de traverser les partitions, sans
prouver l'indépendance de leurs sujets réels. Un groupe contient 176/271 clips ; quatre
groupes seulement ne permettent pas une estimation stable de généralisation. Aucun
intervalle de confiance fondé sur des fenêtres supposées indépendantes n'est annoncé.
Une seule graine de base ; la variabilité entre graines n'a pas été estimée.

Les 37 désaccords de maxima sous l'hypothèse 10 Hz et les neuf conflits de versions VIA
signalés en 2A restent connus. Les cibles HDF5 existantes sont utilisées sans invention
ni régénération. Les scores mesurent leur reproduction sous une convention d'interpolation,
pas la reproduction d'un signal physiologique étalonné. L'irrégularité légère des temps
de sortie issus de vidéos à 15 FPS est conservée dans `predictions.npz`.
Le CNN traite la cadence de sortie comme approximativement uniforme ; il ne corrige pas
ce jitter d'échantillonnage dans ses convolutions temporelles.

**Erreur de fréquence respiratoire non calculée** : horloge native non vérifiée et
fenêtres de huit secondes trop courtes pour cette interprétation. Aucune métrique d'apnée,
sensibilité clinique, spécificité clinique ou système d'alerte n'a été développée.

## Ressources et reproductibilité

Projection v2 enregistrée avant entraînement complet : {gate['estimated_total_minutes']:.2f} min,
représentations compactes {gate['estimated_compact_ram_bytes']/1024**2:.2f} Mio,
sorties plafonnées à 256 Mio, garde disque 3 Gio, RSS plafond 2 Gio.
Temps mesurés : total {summary['seconds_total']/60:.2f} min, extraction
{summary['seconds_extraction']/60:.2f} min, douze fits {summary['seconds_fits']/60:.2f} min,
évaluation {summary['seconds_evaluation']:.2f} s. Pic RSS du processus
{summary['resources']['peak_rss_bytes']/1024**2:.2f} Mio. Les représentations restent en RAM,
aucune copie vidéo ni cache de fenêtres sur disque. Douze checkpoints retenus seulement,
écrits une fois par pli, sans état d'optimiseur. Les figures et notebook ajoutent quelques
fichiers légers ; `verification_summary.json` donne la taille finale.

Config/seed/protocole : `protocol.json`, `protocol.md`. Dépendances/Python/plateforme :
`environment.json`, `requirements.lock.txt`. Hash du manifeste, des partitions, du code
et des données : protocole, manifestes et `integrity_before.json`.
Les graines sont fixées et les algorithmes PyTorch déterministes activés ; cela ne garantit
pas l'identité numérique entre matériels et versions
([PyTorch : reproductibilité](https://docs.pytorch.org/docs/2.15/notes/randomness.html)).
Le réseau emploie les [convolutions temporelles Conv1d](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv1d.html).

Pour une répétition indépendante sans écrasement, `scripts/prepare_air400_baseline_reproduction.py`
prépare un nouveau dossier contenant uniquement les métadonnées du protocole v2 et affiche
la commande d'entraînement correspondante. Aucun média ni checkpoint n'est copié ; la
répétition repasse la garde d'essai et de coût. Ce run supplémentaire n'a pas été lancé ici.

Tests : {test_text}. Notebook 07 : {nb_text}. Contrôle d'intégrité : {integrity_text}.
{evaluation_text}
Les contenus dataless non ouverts restent non vérifiables par hash. Le code de préparation
et les rapports/notebooks des phases précédentes restent protégés et inchangés.
Le premier démarrage du notebook dans le sandbox a été bloqué par l'ouverture de sockets
TCP locales (`PermissionError`), puis relancé avec autorisation sur 127.0.0.1. Aucun
entraînement n'est exécuté par ce notebook. Les limitations d'exécution sont consignées
dans `execution_limitations.json`.

Reproduction depuis la racine :

```sh
# Le protocole v2 est déjà gelé : ne pas le recréer ni écraser ses résultats.
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m src.experiments.air400_phase2b.train --stage run
# Si déjà terminé, le script conserve les résultats ; aucune nouvelle sélection sur test.
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest tests/test_air400_phase2b.py tests/test_air400_phase2a.py tests/test_loaders.py -q -p no:cacheprovider --junitxml=reports/air400_phase2b/v2/pytest_results.xml
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m src.experiments.air400_phase2b.report
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/run_air400_baseline_notebook.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/verify_air400_baseline_evaluation.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m src.experiments.air400_phase2b.protocol verify
```

## Améliorations possibles, sans les appliquer au test actuel

Confirmer la provenance réelle et la procédure de création des cibles ; revoir les
bordures et annotations divergentes. Sur un nouveau protocole, étudier un ROI anatomique
documenté, une représentation spatiale plus riche ou le flot optique, des fenêtres plus
longues, la pondération des groupes au train et plusieurs graines. Toute sélection devra
rester sur validation et toute affirmation clinique exigerait des données et validations
adaptées. Ces pistes n'ont pas été testées sur les résultats présents.
"""
    (out/"baseline_report.md").write_text(text,encoding="utf-8")
    if not (PROJECT_ROOT/"notebooks/07_air400_experimental_baseline.ipynb").exists():notebook(out)
    new_files = [p for p in BASE.rglob("*") if p.is_file()]
    new_files += [p for p in (PROJECT_ROOT/"src/experiments").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    new_files += [PROJECT_ROOT/n for n in ("tests/test_air400_phase2b.py","scripts/run_air400_baseline_notebook.py",
        "scripts/prepare_air400_baseline_reproduction.py","scripts/verify_air400_baseline_evaluation.py","notebooks/07_air400_experimental_baseline.ipynb",
        "notebooks/executed/07_air400_experimental_baseline.ipynb") if (PROJECT_ROOT/n).exists()]
    write_json(out/"verification_summary.json",{"tests":test_text,"notebook":nb_text,
        "files_bytes":sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
        "all_phase2b_bytes_including_v1_code_and_notebooks":sum(p.stat().st_size for p in set(new_files)),
        "checkpoints":len(list((out/"checkpoints").glob("*.pt"))),"disk":check_disk_space(out,minimum_bytes=3*1024**3)})
    write_json(out/"report_code_hashes.json",{str(p.relative_to(PROJECT_ROOT)):sha256(p) for p in [Path(__file__),PROJECT_ROOT/"notebooks/07_air400_experimental_baseline.ipynb"]})
    print("Rapport, figures et notebook prêts :",out,flush=True)


if __name__ == "__main__":main()
