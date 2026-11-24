"""Prépare un nouveau run du protocole v2 sans copier de vidéos ni écraser de résultats.

Ce script ne lance aucun entraînement. La commande à lancer ensuite est affichée.
"""
import argparse
import json
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data.common import check_disk_space, sha256, write_json
from src.experiments.air400_phase2b.protocol import BASE, load_protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="reproduction_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in {"v1","v2",".",".."}:
        raise ValueError("Choisir un nouveau nom de run sans chemin")
    source = BASE/"v2"
    config = load_protocol(source)
    check_disk_space(BASE,minimum_bytes=config["limits"]["minimum_free_bytes"])
    target = BASE/args.name
    target.mkdir(exist_ok=False)
    (target/"partitions").mkdir()
    files = [source/n for n in ("protocol.json","protocol.md","environment.json","requirements.lock.txt","integrity_before.json")]
    files += sorted((source/"partitions").glob("*.csv"))
    for path in files:
        new = target/path.relative_to(source)
        new.write_bytes(path.read_bytes())
        assert sha256(new) == sha256(path)
    write_json(target/"reproduction_origin.json",{"source_run":"v2","protocol_sha256":config["protocol_sha256"],
        "created_utc":datetime.now(timezone.utc).isoformat(),"copied_only":"protocol and partition metadata, no checkpoints or videos"})
    load_protocol(target)
    print("Métadonnées préparées, aucun modèle entraîné :",target)
    command = [str(ROOT/".venv/bin/python"),"-m","src.experiments.air400_phase2b.train","--run-dir",str(target)]
    print("PYTHONDONTWRITEBYTECODE=1 "+shlex.join(command))


if __name__ == "__main__":main()
