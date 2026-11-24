"""Audit intégral des fichiers. Exécuter avec python -m src.data.audit."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Semaphore

import cv2
import h5py
import numpy as np
import pandas as pd

from .common import DATASETS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, data_root, output_dir, sha256, write_json,is_local,require_local,DataNotLocalError,check_disk_space

VIDEO_SLOTS = Semaphore(2)


def inspect_video(path: Path, full=False) -> dict:
    require_local(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Impossible d'ouvrir la vidéo")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        result = {"fps": fps, "frames": count, "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                  "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "duration_s": count / fps if fps > 0 else None,
                  "video_check": "full" if full else "first_middle_last"}
        if fps <= 0 or count <= 0 or result["width"] <= 0 or result["height"] <= 0:
            raise ValueError(f"Métadonnées vidéo invalides : {result}")
        decoded = 0
        if full:
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                decoded += 1
            if decoded != count:
                raise ValueError(f"{decoded} frames décodées pour {count} annoncées")
        else:
            for index in sorted({0, count // 2, count - 1}):
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, _ = cap.read()
                if not ok:
                    raise ValueError(f"Frame {index} illisible")
                decoded += 1
        return result | {"frames_decoded": decoded}
    finally:
        cap.release()


def inspect_hdf5(path: Path) -> dict:
    require_local(path)
    datasets = {}
    with h5py.File(path, "r") as handle:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                # Les annotations observées sont petites. Lire par blocs si de futurs HDF5 sont volumineux.
                finite, total = 0, 0
                if obj.ndim == 0:
                    blocks = [obj[()]]
                else:
                    blocks = (obj[start:start + 65536] for start in range(0, obj.shape[0], 65536))
                for block in blocks:
                    values = np.asarray(block)
                    total += values.size
                    finite += int(np.isfinite(values).sum()) if np.issubdtype(values.dtype, np.number) else values.size
                datasets[name] = {"shape": list(obj.shape), "dtype": str(obj.dtype), "values": total,
                                  "nonfinite": total - finite, "attrs": {k: str(v) for k, v in obj.attrs.items()}}
        handle.visititems(visit)
        return {"hdf5_datasets": json.dumps(datasets), "hdf5_attrs": json.dumps({k: str(v) for k, v in handle.attrs.items()})}


def inspect_file(path: Path, full_video=False) -> dict:
    require_local(path)
    suffix = path.suffix.lower()
    if path.name == ".DS_Store":
        return {"check": "ignored_os_metadata"}
    if suffix in IMAGE_EXTENSIONS:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError("Décodage image impossible")
        return {"check": "image_full_decode", "width": image.shape[1], "height": image.shape[0],
                "dtype": str(image.dtype), "channels": 1 if image.ndim == 2 else image.shape[2]}
    if suffix in VIDEO_EXTENSIONS:
        with VIDEO_SLOTS:
            return {"check": "video", **inspect_video(path, full_video)}
    if suffix in {".h5", ".hdf5"}:
        return {"check": "hdf5_all_datasets_read", **inspect_hdf5(path)}
    if suffix == ".json":
        json.loads(path.read_text(encoding="utf-8"))
        return {"check": "json_parsed"}
    if suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(line for line in stream if not line.startswith("#")))
        if rows and len({len(row) for row in rows if row}) != 1:
            raise ValueError("Nombre de colonnes CSV incohérent")
        return {"check": "csv_parsed", "rows_including_header_if_any": len(rows)}
    if suffix == ".txt" and "MINI-RGBD_web" in path.parts:
        text = path.read_text(encoding="utf-8")
        numeric = path.parent.name in {"joints_2Ddep","joints_3D","smil_params","tpose"} or path.name in {"bg_plane.txt","smil_shape_betas.txt"} or path.name.endswith(("_pose.txt","_trans.txt"))
        if not numeric:
            return {"check": "text_read_format_unvalidated"}
        values = np.fromstring(text.removeprefix("BGPLANE "), sep=" ")
        if not values.size or not np.isfinite(values).all():
            raise ValueError("Table numérique vide ou non finie")
        # fromstring doit consommer tous les tokens ; ne pas masquer une fin invalide.
        if len(text.removeprefix("BGPLANE ").split()) != values.size:
            raise ValueError("Tokens numériques invalides")
        expected_joints = 24 if path.stem.endswith("_tpose") else 25
        if path.name.startswith("syn_joints_") and (values.size!=expected_joints*4 or not np.array_equal(values[3::4],np.arange(expected_joints))):
            raise ValueError(f"{expected_joints} joints à identifiants 0…{expected_joints-1} attendus")
        return {"check": "numeric_text_all_values", "numeric_values": values.size}
    if suffix == ".txt":
        pd.read_csv(path, sep="\t")
        return {"check": "tsv_parsed"}
    if suffix == ".edf":
        from .neonatal_psg_loader import read_edf_header
        header = read_edf_header(path)
        return {"check": "edf_header_and_length", "edf_channels": len(header["channels"]),
                "duration_s": header["duration_s"], "edf_size_matches": header["size_matches"]}
    path.read_bytes()  # lecture seulement ; aucun format inconnu n'est déclaré validé
    return {"check": "bytes_read_format_unvalidated"}


def run_audit(root=None, reports="reports", full_video=False, workers=8):
    root, out = data_root(root), output_dir(reports, root)
    records, trees, summaries, disk_checks = [], {}, {}, []
    for name in DATASETS:
        disk_checks.append({"stage": "before_"+name, **check_disk_space(out)})
        source = root / name
        files = sorted(p for p in source.rglob("*") if p.is_file()) if source.exists() else []
        print(f"Audit {name} : {len(files)} fichiers", flush=True)
        directories = defaultdict(lambda: {"files": 0, "bytes": 0})
        def inspect_record(path):
            stat = path.stat()
            row = {"dataset": name, "path": str(path.relative_to(root)), "extension": path.suffix.lower() or "<none>",
                   "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": "", "status": "ok","available_locally":is_local(path)}
            if not row["available_locally"]:
                return row | {"status":"not_local","check":"deferred_dataless","error":"macOS SF_DATALESS : contenu non présent localement ; aucune récupération automatique"}
            try:
                if path.is_symlink():
                    raise ValueError("Lien symbolique à examiner manuellement")
                row["sha256"] = sha256(path)
                if stat.st_size == 0:
                    raise ValueError("Fichier vide")
                row.update(inspect_file(path, full_video))
                if row.get("edf_size_matches") is False:
                    raise ValueError("Longueur EDF incompatible avec son en-tête")
                after = path.stat()
                if (stat.st_size,stat.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
                    raise ValueError("Source modifiée pendant l'audit")
            except DataNotLocalError as exc:
                row.update(status="not_local",available_locally=False,check="deferred_dataless",error=str(exc))
            except Exception as exc:
                row.update(status="error", error=f"{type(exc).__name__}: {exc}")
            return row
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, row in enumerate(pool.map(inspect_record, files),1):
                records.append(row)
                folder = str((root / row["path"]).parent.relative_to(source))
                directories[folder]["files"] += 1
                directories[folder]["bytes"] += row["bytes"]
                if index % 5000 == 0:
                    check_disk_space(out)
                    print(f"  {name} : {index}/{len(files)} contrôlés",flush=True)
        trees[name] = dict(sorted(directories.items()))
        local = [row for row in records if row["dataset"] == name]
        summaries[name] = {"present": source.is_dir(), "files": len(files), "bytes": sum(r["bytes"] for r in local),
                           "extensions": dict(Counter(r["extension"] for r in local)),
                           "unreadable_files": sum(r["status"] == "error" for r in local),
                           "not_local_files": sum(r["status"] == "not_local" for r in local),
                           "license_files": [str(p.relative_to(source)) for p in files if any(token in p.name.lower() for token in ("licen", "readme", "copying"))],
                           "split_candidate_files": [str(p.relative_to(source)) for p in files if p.suffix.lower() in {".txt", ".csv", ".json"} and any(token in p.name.lower() for token in ("train", "test", "valid", "split"))]}
        disk_checks.append({"stage": "after_"+name, **check_disk_space(out)})
    frame = pd.DataFrame(records)
    frame.to_csv(out / "file_inventory.csv", index=False)
    frame[frame["status"] != "ok"].to_csv(out / "unreadable_files.csv", index=False)
    frame[frame["status"] == "not_local"].to_csv(out / "not_local_files.csv",index=False)
    duplicates = frame[(frame["sha256"] != "") & frame.duplicated("sha256", keep=False)].copy()
    duplicates.to_csv(out / "duplicates.csv", index=False)
    for name, summary in summaries.items():
        local = duplicates[duplicates["dataset"] == name]
        summary["exact_duplicate_files"] = len(local)
        summary["exact_duplicate_hashes"] = local["sha256"].nunique()
    pd.DataFrame([{"dataset": name, **{key: value for key, value in s.items() if not isinstance(value, (list, dict))},
                   "extensions": json.dumps(s["extensions"])} for name, s in summaries.items()]).to_csv(out / "dataset_audit.csv", index=False)
    write_json(out / "dataset_summary.json", summaries)
    write_json(out / "directory_tree.json", trees)
    write_json(out / "audit_disk_checks.json", disk_checks)
    lines = []
    for name, dirs in trees.items():
        lines.append(name + "/")
        lines.extend(f"  {folder}/ : {v['files']} fichiers, {v['bytes']} octets" for folder, v in dirs.items())
    (out / "directory_tree.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--full-video", action="store_true", help="Décoder toutes les frames ; sinon première/milieu/dernière")
    parser.add_argument("--workers",type=int,default=8,help="Lectures indépendantes ; au plus deux décodeurs vidéo simultanés")
    args = parser.parse_args()
    if args.workers<1:
        parser.error("--workers doit être positif")
    run_audit(args.data_root, args.reports, args.full_video,args.workers)


if __name__ == "__main__":
    main()
