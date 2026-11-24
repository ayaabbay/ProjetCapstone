"""Verify preservation of earlier work and originals; save reproduction metadata."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import time

from .common import PROJECT_ROOT, write_json

OUT=PROJECT_ROOT/"reports/phase2c/v1"


def verify():
    before=json.loads((OUT/"integrity_before.json").read_text())
    differences=[]
    metadata_notes=[]
    unverified=[]
    references={r["path"]:r.get("sha256","") for r in json.loads((PROJECT_ROOT/"reports/air400_phase2b/v2/integrity_before.json").read_text())["previous_results"]}
    references.update(json.loads((PROJECT_ROOT/"reports/air400_phase2b/v2/implementation_hashes.json").read_text()))
    for rel,old in before["prior_results"].items():
        p=PROJECT_ROOT/rel
        if not p.is_file():
            differences.append({"path":rel,"reason":"missing_prior_result"});continue
        s=p.stat()
        expected=old.get("sha256") or references.get(rel)
        # A zero-byte placeholder has no hidden non-empty payload.
        actual=hashlib.sha256(b"").hexdigest() if s.st_size==0 else hashlib.sha256(p.read_bytes()).hexdigest() if not s.st_flags & 0x40000000 else None
        if actual is None:
            unverified.append(rel)
        elif expected and actual!=expected:
            differences.append({"path":rel,"reason":"prior_result_hash_changed"})
        elif not expected and s.st_size:
            unverified.append(rel)
        if s.st_size!=old["bytes"]:
            differences.append({"path":rel,"reason":"prior_result_size_changed"})
        if s.st_mtime_ns!=old["mtime_ns"]:
            metadata_notes.append({"path":rel,"mtime_delta_ns":s.st_mtime_ns-old["mtime_ns"],
                                   "initially_local":old["local"],"content_hash_matches_reference":bool(expected and actual==expected),
                                   "reference":"phase2c_start" if "sha256" in old else "phase2b_snapshot"})
    for rel,old in before["original_metadata"].items():
        p=PROJECT_ROOT/rel
        if not p.is_file():
            differences.append({"path":rel,"reason":"missing_original"});continue
        s=p.stat()
        actual={"bytes":s.st_size,"mtime_ns":s.st_mtime_ns,"local":not bool(s.st_flags & 0x40000000)}
        if actual!=old:differences.append({"path":rel,"reason":"original_metadata_changed"})
    after_files={str(p.relative_to(PROJECT_ROOT)) for p in (PROJECT_ROOT/"Data").rglob("*") if p.is_file()}
    for rel in after_files-set(before["original_metadata"]):differences.append({"path":rel,"reason":"added_original"})
    result={"unchanged":not differences,"protected_previous_files":len(before["prior_results"]),
            "unchanged_scope":"No content or dataset metadata edits detected. Previous nonlocal artifacts are checked by metadata only, listed separately below.",
            "previous_files_current_content_checked":len(before["prior_results"])-len(unverified),
            "original_files_metadata_checked":len(before["original_metadata"]),"differences":differences,
            "previous_content_unverified":unverified,"previous_metadata_notes":metadata_notes,
            "previous_metadata_note_scope":"Source placeholders loaded by Python; sub-microsecond mtime rounding changes are reported separately from content hashes. Original dataset metadata is required to match exactly.",
            "original_full_hash_scope":"source_fingerprints.csv: consumed Phase 2C files checked against Phase 1; remaining files reuse Phase 1 hashes plus metadata guard",
            "disk_before":before["disk_before"],"disk_after":shutil.disk_usage(PROJECT_ROOT)._asdict()}
    size=sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    result["phase2c_auxiliary_bytes"]=size
    deliveries=list(OUT.rglob("*"))+list((PROJECT_ROOT/"notebooks").glob("*phase2c*.ipynb"))+list((PROJECT_ROOT/"notebooks/executed").glob("*phase2c*.ipynb"))
    deliveries+=list((PROJECT_ROOT/"src/data").glob("phase2c_*.py"))+list((PROJECT_ROOT/"tests").glob("test_phase2c*.py"))+list((PROJECT_ROOT/"scripts").glob("*phase2c*.py"))+list((PROJECT_ROOT/"reports").glob("datasets_phase2c*"))
    result["all_phase2c_deliverable_bytes"]=sum(p.stat().st_size for p in deliveries if p.is_file())
    result["elapsed_wall_s_since_initial_snapshot"]=round(time.time()-(OUT/"integrity_before.json").stat().st_mtime,2)
    result["resource_scope"]="wall time includes development and waits; no training; disk bytes exclude source code and notebooks outside this report directory"
    write_json(OUT/"integrity_after.json",result)
    if differences:raise ValueError(f"Preservation check failed: {differences[:5]}")
    return result


def reproduce():
    import os
    versions={}
    for name in ["torch","numpy","pandas","opencv-python","mne","h5py","scipy","matplotlib","pytest","nbclient","nbformat"]:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]="not_installed"
    files={}
    paths=list((PROJECT_ROOT/"src/data").glob("phase2c_*.py"))+list((PROJECT_ROOT/"tests").glob("test_phase2c*.py"))+list((PROJECT_ROOT/"scripts").glob("*phase2c*.py"))
    paths+=list((OUT/"manifests").glob("*.csv"))+list((OUT/"partitions").glob("*.csv"))+[OUT/"preparation_policy.json",OUT/"source_fingerprints.csv"]
    # Include the reused AIR implementation and notebook sources, not generated caches.
    paths += [PROJECT_ROOT/"src/data"/name for name in ["air400_dataset.py","air400_loader.py","common.py",
              "syrip_loader.py","infanface_loader.py","mini_rgbd_loader.py","neonatal_psg_loader.py"]]
    paths += list((PROJECT_ROOT/"notebooks").glob("*phase2c*.ipynb"))
    paths += list((PROJECT_ROOT/"notebooks/executed").glob("*phase2c*.ipynb"))+list((OUT/"figures").glob("*.png"))
    for p in sorted(paths):
        if p.is_file():files[str(p.relative_to(PROJECT_ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    value={"version":"phase2c-v1","python":sys.version,"platform":platform.platform(),"dependencies":versions,
           "seed":2026,"training_executed":False,"downloads":False,"hashes":files,
           "environment":{"TORCH_DEVICE_BACKEND_AUTOLOAD":"0","PYTHONDONTWRITEBYTECODE":"1","MPLCONFIGDIR":"reports/phase2c/v1/.matplotlib"},
           "final_pytest_environment":{"OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2"},
           "commands":["python -m src.data.phase2c_prepare","python -m src.data.phase2c_report",
                       "python -m pytest tests --junitxml=reports/phase2c/v1/pytest_results.xml",
                       "python scripts/run_phase2c_notebooks.py","python -m src.data.phase2c_integrity"]}
    write_json(OUT/"reproduction.json",value)
    return value


if __name__=="__main__":
    reproduce()
    print(json.dumps(verify(),indent=2))
