"""Décision documentée de préparation AIR-400 ; aucune action d'entraînement."""
import pandas as pd


def air400_readiness(analysis, reports, inventory):
    manifest=pd.read_csv(reports/"air400_manifest.csv")
    paired=manifest[manifest["paired"]]
    statuses=inventory.set_index("path")["status"].to_dict()
    readable=paired[[statuses.get("AIR_400/"+row.video)=="ok" and statuses.get("AIR_400/"+row.label)=="ok" for row in paired.itertuples()]].copy()
    readable["candidate_only_not_training_ready"]=True
    readable.to_csv(reports/"air400_candidate_pairs.csv",index=False)
    timebases=pd.read_csv(reports/"air400_timebase_review.csv")
    matched=set(timebases[timebases["exact_peak_set_match"]]["video"])
    unresolved=paired[~paired["video"].isin(matched)]
    unresolved.to_csv(reports/"air400_timebase_unresolved.csv",index=False)
    provenance=analysis["subject_provenance"]
    criteria={
        "paired_video_and_hdf5_present":len(paired)>0,
        "all_paired_contents_locally_decodable":len(readable)==len(paired),
        "nonconstant_targets":analysis["constant_signals"]==0,
        "internal_filenames_consistent":not analysis["internal_filename_mismatches"],
        "subject_identities_resolved":all(row["subject_identity_verified"] for row in provenance),
        "canonical_annotation_versions_selected":False,
        "timebase_convention_validated":analysis["timebase_review"]["clock_validated"],
        "subject_group_split_frozen":not manifest["split"].astype(str).str.startswith("unassigned").any(),
    }
    blocked=[name for name,passed in criteria.items() if not passed]
    return {
        "phase":"phase1_data_only","training_started":False,"ready_for_phase2_training":not blocked,
        "paired_files":len(paired),"locally_decodable_candidate_pairs":len(readable),
        "unavailable_or_invalid_pair_videos":paired[~paired["video"].isin(readable["video"])]["video"].tolist(),
        "criteria":criteria,"blocking_criteria":blocked,
        "numerical_timebase_evidence":analysis["timebase_review"],
        "clips_without_exact_via_timebase_match":unresolved["video"].tolist(),
        "proposed_conservative_provenance_groups":sorted({row["conservative_group_id"] for row in provenance}),
        "required_next_steps":[
            "Confirmer les identités de sujets : les noms VIA/CSV relient plusieurs dossiers et présentent un conflit dans S04.",
            "Choisir et versionner les annotations de référence par clip, en examinant air400_timebase_review.csv.",
            "Valider une convention temporelle explicite : hypothèse 10 Hz des cibles versus interpolation à toute la longueur vidéo dans le code officiel.",
            "Documenter l'exclusion des contenus non locaux, puis figer train/validation/test par sujet ou groupe de provenance avant tout fenêtrage.",
        ],
        "conclusion":f"AIR-400 n'est pas encore prêt pour lancer un entraînement supervisé reproductible. {len(readable)}/{len(paired)} paires sont des candidates localement décodables ; l'identité des sujets, la version canonique des annotations, la convention temporelle et les partitions restent à valider. Les écarts entre nombres de frames et d'échantillons ne prouvent pas seuls un mauvais alignement. Aucun entraînement n'a été exécuté.",
    }
