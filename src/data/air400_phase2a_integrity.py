"""Références séparées de phase 2A : sources AIR et résultats de phase 1 en lecture seule."""
from __future__ import annotations

from pathlib import Path

from .common import PROJECT_ROOT, check_disk_space, dataset_root, is_local, sha256, write_json

OUTPUT = PROJECT_ROOT / "reports/air400_phase2a"
NEW_REPORTS = {"air400_preparation.md", "air400_clean_manifest.csv", "air400_split_strategy.md"}


def fingerprints(paths, relative_to):
    rows = []
    for path in sorted(paths):
        before = path.stat()
        row = {"path": str(path.relative_to(relative_to)), "bytes": before.st_size,
               "mtime_ns": before.st_mtime_ns, "sha256": None, "available_locally": is_local(path)}
        if row["available_locally"]:
            row["sha256"] = sha256(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Fichier modifié pendant sa lecture : {path}")
        rows.append(row)
    return rows


def phase1_files():
    reports = PROJECT_ROOT / "reports"
    paths = [p for p in reports.rglob("*") if p.is_file() and not p.is_relative_to(OUTPUT)
             and p.name not in NEW_REPORTS and not any(part.startswith(".") for part in p.relative_to(reports).parts)]
    paths += [p for p in (PROJECT_ROOT / "notebooks").rglob("0[1-5]_*.ipynb") if p.is_file()]
    paths += [PROJECT_ROOT / name for name in ("requirements.txt", "requirements.lock.txt", "README.md", "tests/test_loaders.py")]
    paths += [p for p in (PROJECT_ROOT / "src/data").glob("*.py") if not p.name.startswith("air400_phase2a") and p.name != "air400_dataset.py"]
    return sorted(set(paths))


def capture_before(root=None):
    check_disk_space(PROJECT_ROOT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "integrity_before.json"
    if path.exists():
        raise FileExistsError("La référence 2A existe déjà : ne pas l'écraser.")
    source = dataset_root("AIR_400", root)
    result = {"phase1_results": fingerprints(phase1_files(), PROJECT_ROOT),
              "air400_sources": fingerprints([p for p in source.rglob("*") if p.is_file()], source)}
    write_json(path, result)
    return result


def verify_after(root=None):
    import json
    source = dataset_root("AIR_400", root)
    before = json.loads((OUTPUT / "integrity_before.json").read_text())
    result = {}
    for name, base in (("phase1_results", PROJECT_ROOT), ("air400_sources", source)):
        old = {row["path"]: row for row in before[name]}
        paths = [base / name for name in old]
        missing = [str(p.relative_to(base)) for p in paths if not p.is_file()]
        now = {row["path"]: row for row in fingerprints([p for p in paths if p.is_file()], base)}
        metadata_changed = [name for name in old if name in now and any(old[name][key] != now[name][key] for key in ("bytes", "mtime_ns"))]
        hash_changed = [name for name in old if name in now and old[name]["sha256"] and now[name]["sha256"] and old[name]["sha256"] != now[name]["sha256"]]
        unverified = [name for name in old if name in now and not (old[name]["sha256"] and now[name]["sha256"])]
        result[name] = {"files": len(old), "missing": missing, "metadata_changed": metadata_changed,
                        "hash_changed": hash_changed, "hashes_verified": len(now) - len(unverified),
                        "unverified_contents": unverified, "no_observed_changes": not (missing or metadata_changed or hash_changed)}
    result["disk"] = check_disk_space(PROJECT_ROOT)
    write_json(OUTPUT / "integrity_after.json", result)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = verify_after() if args.verify else capture_before()
    print({name: value if args.verify else len(value) for name, value in result.items()})
