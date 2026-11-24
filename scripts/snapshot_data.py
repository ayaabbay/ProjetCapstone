"""Empreinte intégrale avant/après les explorations, sans dépendance tierce."""
import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.common import data_root, output_dir, sha256, write_json,check_disk_space


def snapshot(root):
    paths = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Lien symbolique source à examiner manuellement : {path}")
        if path.is_file():
            paths.append(path)
    def fingerprint(path):
        stat = path.stat()
        error = ""
        try:
            digest = sha256(path)
        except OSError as exc:
            digest = ""
            error = f"{type(exc).__name__}: {exc}"
        after = path.stat()
        if (stat.st_size,stat.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
            raise RuntimeError(f"Source modifiée pendant la lecture : {path}")
        return {"path": str(path.relative_to(root)), "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns, "sha256": digest, "error": error}
    records = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, record in enumerate(pool.map(fingerprint, paths),1):
            records.append(record)
            if index % 10000 == 0:
                check_disk_space(root)
                print(f"Empreintes : {index}/{len(paths)}",flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--baseline-name",default="source_baseline.csv",help="Nom de référence distinct pour une nouvelle campagne, sans écraser l'ancienne")
    parser.add_argument("--result-name",default="source_integrity.json")
    args = parser.parse_args()
    root = data_root(args.data_root)
    out = output_dir(args.reports, root)
    if Path(args.baseline_name).name!=args.baseline_name or Path(args.result_name).name!=args.result_name:
        parser.error("Les noms de sortie doivent être des noms de fichier simples")
    check_disk_space(out)
    baseline = out / args.baseline_name
    if baseline.exists() and not args.verify:
        raise FileExistsError("Une référence existe déjà. Utiliser --verify ; ne pas écraser la preuve initiale.")
    current = snapshot(root)
    if args.verify:
        with baseline.open(newline="", encoding="utf-8") as stream:
            original = {row["path"]: row for row in csv.DictReader(stream)}
        after = {row["path"]: {key: str(value) for key, value in row.items()} for row in current}
        names=sorted(set(original) | set(after))
        metadata_differences=[name for name in names if name not in original or name not in after or any(original[name][key]!=after[name][key] for key in ("bytes","mtime_ns"))]
        hash_differences=[name for name in names if original.get(name,{}).get("sha256") and after.get(name,{}).get("sha256") and original[name]["sha256"]!=after[name]["sha256"]]
        differences=sorted(set(metadata_differences+hash_differences))
        unverified = [row["path"] for row in current if not row["sha256"] or not original.get(row["path"],{}).get("sha256")]
        result = {"files_verified": len(current)-len(unverified), "files_total":len(current), "comparison": "path + size + mtime_ns + SHA-256 intégral",
                  "unchanged": not differences and not unverified, "differences": differences,"unverified_files":unverified}
        result.update(metadata_unchanged=not metadata_differences,verified_content_unchanged=not hash_differences,unverified_count=len(unverified),baseline_file=args.baseline_name)
        write_json(out / args.result_name, result)
        print({key:value for key,value in result.items() if key!="unverified_files"})
        if differences or unverified:
            raise SystemExit(1)
    else:
        with baseline.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["path", "bytes", "mtime_ns", "sha256","error"])
            writer.writeheader()
            writer.writerows(current)
        print(f"Référence : {len(current)} fichiers, {sum(row['bytes'] for row in current)} octets.")
        errors=[row for row in current if row["error"]]
        if errors:
            print(f"{len(errors)} fichiers non empreintés : voir la colonne error de source_baseline.csv",flush=True)


if __name__ == "__main__":
    main()
