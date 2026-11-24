"""Gel du protocole exploratoire avant apprentissage et contrôle des entrées."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.air400_dataset import PROVENANCE_GROUPS
from src.data.air400_loader import subject_provenance
from src.data.air400_phase2a_integrity import fingerprints
from src.data.common import PROJECT_ROOT, check_disk_space, dataset_root, is_local, sha256, write_json
from .data import validate_fold

BASE = PROJECT_ROOT/"reports/air400_phase2b"
MANIFEST = PROJECT_ROOT/"reports/air400_clean_manifest.csv"
FOLDS = PROJECT_ROOT/"reports/air400_phase2a/proposed_group_folds.json"
ALGORITHM_FILES = [Path(__file__).parent/name for name in ("model.py","data.py","metrics.py","train.py","protocol.py")]


def json_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()


def configuration():
    return {"protocol_version":"v2", "study":"AIR400 exploratory provenance-group cross-validation",
            "pre_test_amendment":"v1 overfit passed but projected cost 51 min exceeded 30 min; v2 replaces 32x32 uint8 intermediate by direct native 4x4 float32 area pooling. No v1 test score computed. Model, folds, metrics and budgets unchanged.",
            "subject_independence_verified":False, "physiological_alignment_verified":False,
            "phase2a_eligible_training_flag_overridden_for_exploratory_research_only":True,
            "alignment":"official_clip_linear", "seed":2026, "device":"cpu", "torch_threads":2,
            "window_s":8., "stride_s":8., "output_fps":10., "spatial_pool":"native float32 area means to 4x4 RGB", "spatial_grid":[4,4],
            "features":"48 RGB tile means, per-window temporal centering and RMS floor 0.01; concatenated first differences",
            "feature_channels":96, "model_channels":32, "temporal_dilations":[1,2,4],
            "training_loss":"MSE divided by training-target variance", "epochs":20,
            "batch_size":16, "learning_rate":.003, "weight_decay":.0001, "clip_grad_norm":5.,
            "target_normalization":"mean and std fitted on training windows only",
            "early_stopping_patience":5, "validation_metric":"clip_macro_rmse", "minimum_improvement":1e-8,
            "best_epoch_rule":"lowest validation metric; earliest on ties; never use test scores",
            "outer_rule":"mean predictions of three inner models for each outer held-out group",
            "inner_folds":12, "outer_groups":4, "primary_summary":"unweighted mean of four group means of clip metrics",
            "trivial_baselines":["training_mean","zero"],
            "pearson_constant_signal":"undefined; null, never substitute zero",
            "respiratory_frequency_metric":"not reported: native label clock unverified and eight-second windows too short for reliable respiratory-rate interpretation",
            "prediction_postprocessing":"none; no clipping, no target-informed shift or scale",
            "test_access_rule":"all twelve model fits completed and locked before test evaluation; test metrics never drive any choice",
            "overfit":{"clips":1,"windows":4,"max_steps":1500,"lr":.005,
                       "required_mse_ratio_to_train_mean":.2,"selection":"first lexical clip of fold_00 train, first four windows",
                       "pass_requires":"finite losses and gradients, changed weights, best MSE <= 0.2 x training-mean MSE"},
            "decode_workers":2, "feature_cache":"RAM only; no files, no MP4 copies", "num_workers":0,
            "limits":{"minimum_free_bytes":3*1024**3,"maximum_output_bytes":256*1024**2,
                      "maximum_process_rss_bytes":2*1024**3,"maximum_projected_minutes":30.,
                      "mac_memory_bytes_observed":16*1024**3},
            "checkpoint_rule":"one selected state per inner fold, written once; overfit state not reused",
            "failure_examples_rule":"three largest test clip RMSE minus training-mean RMSE; descriptive analysis only",
            "sources":["https://docs.pytorch.org/docs/2.15/notes/randomness.html",
                       "https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv1d.html"]}


def input_rows():
    frame = pd.read_csv(MANIFEST)
    local = frame[frame.eligible_exploration].copy()
    expected = {"AIR400:provenance:S01":20,"AIR400:provenance:S02":40,"AIR400:provenance:S03+S04":35,
                "AIR400:provenance:S05+S06+S07+S08+S09+S10":176}
    if len(local) != 271 or local.groupby("group_id").size().to_dict() != expected:
        raise ValueError("Population différente des 271 clips validés")
    recomputed = subject_provenance().set_index("subject_folder").conservative_group_id.to_dict()
    if recomputed != PROVENANCE_GROUPS or local.subject_identity_verified.any():
        raise ValueError("Provenance modifiée ou identités indûment certifiées")
    root = dataset_root("AIR_400")
    for row in local.to_dict("records"):
        if not is_local(root/row["video"]) or not is_local(root/row["label"]):
            raise ValueError(f"Contenu validé devenu indisponible : {row['video']}")
    return frame, local.to_dict("records")


def freeze():
    config = configuration()
    out = BASE/config["protocol_version"]
    check_disk_space(PROJECT_ROOT, minimum_bytes=config["limits"]["minimum_free_bytes"])
    if (out/"protocol.json").exists():
        raise FileExistsError("Protocole déjà gelé ; ne pas écraser. Utiliser la reprise du run existant.")
    frame, rows = input_rows()
    proposal = json.loads(FOLDS.read_text())
    folds = []
    out.mkdir(parents=True,exist_ok=True)
    (out/"partitions").mkdir(exist_ok=True)
    for i, fold in enumerate(proposal["folds"]):
        parts = validate_fold(rows,fold)
        named = {"fold_id":f"fold_{i:02d}",**fold}
        folds.append(named)
        for split,part in parts.items():
            part = part.copy()
            part["split"] = split
            part["partition_status"] = "exploratory_provenance_groups_not_verified_subjects"
            part["experimental_training_authorized"] = True
            part.to_csv(out/"partitions"/f"fold_{i:02d}_{split}.csv",index=False)
    config.update(created_utc=datetime.now(timezone.utc).isoformat(),
                  manifest_sha256=sha256(MANIFEST), proposed_folds_sha256=sha256(FOLDS), folds=folds,
                  algorithm_sha256={str(p.relative_to(PROJECT_ROOT)):sha256(p) for p in ALGORITHM_FILES},
                  partition_sha256={p.name:sha256(p) for p in sorted((out/"partitions").glob("*.csv"))})
    config["protocol_sha256"] = json_hash(config)
    write_json(out/"protocol.json",config)
    protected = [p for p in (PROJECT_ROOT/"reports").glob("*") if p.is_file()]
    protected += [p for p in (PROJECT_ROOT/"reports/air400_phase2a").rglob("*") if p.is_file() and not any(s.startswith(".") for s in p.relative_to(PROJECT_ROOT/"reports/air400_phase2a").parts)]
    protected += list((PROJECT_ROOT/"src/data").glob("*.py"))
    protected += [p for p in (PROJECT_ROOT/"notebooks").rglob("0[1-6]_*.ipynb") if p.is_file()]
    protected += [PROJECT_ROOT/name for name in ("requirements.txt","requirements.lock.txt","requirements-air400.txt","requirements-air400.lock.txt","README.md","tests/test_loaders.py","tests/test_air400_phase2a.py")]
    source = dataset_root("AIR_400")
    write_json(out/"integrity_before.json",{"previous_results":fingerprints(set(protected),PROJECT_ROOT),
                                          "air400_sources":fingerprints([p for p in source.rglob("*") if p.is_file()],source)})
    packages = {dist.metadata["Name"]:dist.version for dist in importlib.metadata.distributions()}
    write_json(out/"environment.json",{"python":sys.version,"platform":platform.platform(),"packages":packages})
    (out/"requirements.lock.txt").write_text("".join(f"{k}=={v}\n" for k,v in sorted(packages.items())))
    write_json(out/"resource_start.json",check_disk_space(PROJECT_ROOT, minimum_bytes=config["limits"]["minimum_free_bytes"]))
    (out/"protocol.md").write_text(f"""# AIR-400 — protocole exploratoire 2B {config['protocol_version']}

Gel UTC : {config['created_utc']}. Empreinte : `{config['protocol_sha256']}`.

271 clips locaux, groupes S01 (20), S02 (40), S03+S04 (35), S05…S10 (176).
Identités réelles et synchronisation physiologique non certifiées. Les quatre MP4 dataless
restent exclus. Le statut `eligible_training=False` de phase 2A reste intact : seule
l'utilisation expérimentale demandée en phase 2B est autorisée dans ces nouvelles copies.

Convention obligatoire official_clip_linear ; aucune acquisition HDF5 à 10 Hz n'est affirmée.
Fenêtres disjointes de 8 s, stride 8 s, 80 images de sortie, grille fixe de moyennes de surface
4×4 RGB natives en float32. 48 canaux centrés et divisés par leur RMS avec plancher 0.01, et leurs différences
premières : 96 canaux. Statistiques calculées séparément par fenêtre sans cible.
Petit CNN temporel à 32 canaux, convolutions dilatées 1/2/4, contexte non causal de 29 images.
Aucun modèle pré-entraîné. Moyenne/écart-type de cible ajustés sur le train seulement.

Les 12 plis proposés en 2A sont instanciés en copies exploratoires : un groupe de test,
un de validation, deux d'entraînement. Vérification groupe/chemin/hash avant chaque fit.
Chaque modèle repart d'une initialisation indépendante et déterministe (graine 2026 + indice du pli).
AdamW, LR .003, MSE standardisée, batch 16, maximum 20 époques, patience 5.
Choix d'époque exclusivement sur la moyenne des RMSE par clip de validation, première en cas d'égalité.
Les trois modèles internes d'un même groupe de test sont moyennés avec poids égaux.
Aucun choix du meilleur modèle sur le test. Toutes les phases de fit seront achevées
avant calcul de scores de test ; pas de modification du protocole après consultation.

Garde préalable : premier clip lexical du train du pli 00, quatre premières fenêtres,
maximum 1500 updates AdamW LR .005. Réussite si gradients/pertes finis, poids modifiés
et MSE au plus 20 % de la baseline constante moyenne de ces quatre fenêtres.
Ces poids sont ensuite abandonnés ; ils ne sont ni sauvegardés ni utilisés pour le test.
L'estimation de temps/mémoire/stockage doit être enregistrée et admissible avant les 12 fits.

Métriques : MAE/RMSE en unités brutes HDF5, Pearson nul si signal constant (non remplacé par zéro),
par clip puis groupe. Résumé principal : moyenne non pondérée des quatre groupes.
Baselines zéro et moyenne des seules cibles du train (moyennée entre modèles internes).
Les fenêtres d'un même clip ne sont pas des observations indépendantes.
Pas d'erreur de fréquence respiratoire : horloge native non vérifiée et fenêtres courtes.
Les courbes incluent apprentissage/validation et trois échecs choisis par la plus grande
dégradation RMSE par rapport à la constante de train ; analyse descriptive, sans nouveau fit.

CPU, deux threads et deux décodeurs au maximum, seed fixée, algorithmes PyTorch déterministes.
Les représentations compactes ne sont conservées qu'en RAM. Un seul état retenu par pli,
12 checkpoints légers au total ; aucune copie des vidéos. Garde disque 3 Gio,
sorties plafonnées à 256 Mio, RSS cible/plafond 2 Gio et temps projeté maximal 30 min.
Les limites de déterminisme entre matériels et versions restent applicables
([documentation PyTorch](https://docs.pytorch.org/docs/2.15/notes/randomness.html)).

Toute interruption, garde non satisfaite ou modification est consignée ; les scores ne
constituent pas une précision médicale ni une validation inter-sujets vérifiée.

Amendement avant consultation du test : v1 a réussi son essai mais dépassé le plafond
de coût projeté (51 min). Son code et ses résultats sont archivés sous v1. v2 évite
le redimensionnement intermédiaire uint8 32×32, coûteux : moyennes natives float32 4×4.
Les valeurs d'entrée diffèrent légèrement de v1 ; nouvelle garde de surapprentissage
obligatoire. Modèle, plis, critères de sélection, métriques et budgets inchangés.
""",encoding="utf-8")
    print("Protocole et partitions gelés :",out,flush=True)


def load_protocol(out):
    config = json.loads((Path(out)/"protocol.json").read_text())
    wanted = config["protocol_sha256"]
    if json_hash({k:v for k,v in config.items() if k != "protocol_sha256"}) != wanted:
        raise ValueError("Protocole modifié après gel")
    if sha256(MANIFEST) != config["manifest_sha256"] or sha256(FOLDS) != config["proposed_folds_sha256"]:
        raise ValueError("Manifestes sources modifiés")
    for path, expected in config["algorithm_sha256"].items():
        if sha256(PROJECT_ROOT/path) != expected:
            raise ValueError("Code expérimental modifié après gel : "+path)
    for name,expected in config["partition_sha256"].items():
        if sha256(Path(out)/"partitions"/name) != expected:
            raise ValueError("Partition modifiée après gel : "+name)
    return config


def verify_integrity(out):
    before = json.loads((Path(out)/"integrity_before.json").read_text())
    result = {}
    for name,base in (("previous_results",PROJECT_ROOT),("air400_sources",dataset_root("AIR_400"))):
        missing,changed,unverified,verified = [],[],[],0
        for row in before[name]:
            path = base/row["path"]
            if not path.is_file(): missing.append(row["path"]);continue
            stat = path.stat()
            if stat.st_size != row["bytes"] or stat.st_mtime_ns != row["mtime_ns"]: changed.append(row["path"])
            if row["sha256"] and is_local(path):
                if sha256(path) != row["sha256"]:changed.append(row["path"])
                verified += 1
            else:unverified.append(row["path"])
        result[name] = {"files":len(before[name]),"verified_hashes":verified,"missing":missing,"changed":sorted(set(changed)),"unverified":unverified,"unchanged_observed":not(missing or changed)}
    write_json(Path(out)/"integrity_after.json",result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","verify"))
    args = parser.parse_args()
    if args.action == "freeze":freeze()
    else:print(verify_integrity(BASE/"v2"))
