"""Recover only development members from official MINI-RGBD, without a full ZIP."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.mini_archive_inventory import ZipRanges, OUT

TARGET = OUT/"mini-extension-v1"
KIND = {"rgb": "syn_{frame}.png", "depth": "syn_{frame}_depth.png", "fg_mask":"mask_{frame}.png",
        "joints_2Ddep":"syn_joints_2Ddep_{frame}.txt","joints_3D":"syn_joints_3D_{frame}.txt"}
GROUPS = {"08":"train", "09":"train", "10":"train", "11":"train", "12":"validation_new_synthetic"}
MINIMUM = 3.5 * 2**30


def wanted_files():
    from scripts.syrip_security_audit import signed_inventories
    master,_ = signed_inventories()
    protected_groups = {r["group_id"] for r in master if r["role"] == "test"}
    if protected_groups & {f"MINI:{seq}" for seq in GROUPS}:
        raise ValueError("Archive recovery intersects a reserved cross-dataset provenance group")
    with (ROOT/"reports/phase2d/v3/mini_rgbd_exclusions.csv").open() as stream:
        excluded = {row["frame_id"] for row in csv.DictReader(stream)
                    if row["sequence"] == "08" and row["role"] != "test"}
    if len(excluded) != 493:
        raise ValueError("The sequence 08 recovery scope changed")
    return {f"MINI-RGBD_web/{seq}/{modality}/{template.format(frame=frame)}"
            for seq in GROUPS
            for frame in (excluded if seq == "08" else (f"{i:05}" for i in range(1000)))
            for modality,template in KIND.items()}


def run(resume=False, address=None):
    expected = wanted_files()
    if not resume:
        TARGET.mkdir()
    reader = ZipRanges(address)
    with zipfile.ZipFile(reader) as archive:
        members = sorted(archive.infolist(),key=lambda x:x.header_offset)
        scoped = {m.filename:m for m in members if m.filename in expected}
        if len(scoped) != len(expected):
            raise ValueError("Missing or duplicate members in the official archive")
        allocated = sum(m.file_size for m in scoped.values() if not (TARGET/m.filename).is_file())
        if shutil.disk_usage(ROOT).free < MINIMUM + allocated * 1.04:
            raise OSError("Insufficient space for selected archive members")
        receipt = TARGET/"download.jsonl"
        existing = {}
        if resume and receipt.exists():
            existing = {x["name"]:x for x in map(json.loads,receipt.read_text().splitlines())}
        for name, row in existing.items():
            if name not in expected or hashlib.sha256((TARGET/name).read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Changed or unexpected recovered input")
        windows = []
        chosen = []
        for item in members:
            usable = item.filename in expected and item.filename not in existing
            if chosen and (not usable or item.header_offset - chosen[0].header_offset >= 4*2**20
                           or PurePosixPath(chosen[0].filename).parts[1] != PurePosixPath(item.filename).parts[1]):
                windows.append((chosen[0].header_offset, item.header_offset, chosen))
                chosen = []
            if usable:
                chosen.append(item)
        if chosen:
            windows.append((chosen[0].header_offset, archive.start_dir, chosen))
        if any(not 0 < end-start < 16*2**20 for start,end,_ in windows):
            raise ValueError("Unexpected compressed media window")
        print("Récupération MINI-RGBD", len(existing), "fichiers existants,", len(windows), "plages restantes", flush=True)
        reader.cached_only = True
        with receipt.open("a", buffering=1) as log, ThreadPoolExecutor(max_workers=6) as pool:
            for offset in range(0,len(windows),6):
                batch = windows[offset:offset+6]
                ready = {pool.submit(reader.fetch,start,end):(start,items) for start,end,items in batch}
                for future in as_completed(ready):
                    start,items = ready[future]
                    try:
                        reader.window = (start, future.result())
                    except OSError as error:
                        print("Plage incomplète",start,str(error),flush=True)
                        continue
                    for item in items:
                        if shutil.disk_usage(ROOT).free < MINIMUM:
                            raise OSError("Stopped at the disk reserve")
                        data = archive.read(item)
                        path = TARGET/item.filename
                        path.parent.mkdir(parents=True,exist_ok=True)
                        with path.open("xb") as stream:
                            stream.write(data)
                        log.write(json.dumps({"name":item.filename,"sha256":hashlib.sha256(data).hexdigest(),
                                              "bytes":len(data),"crc32":item.CRC})+"\n")
                        existing[item.filename] = True
                        if len(existing)%1000 == 0:
                            print("MINI-RGBD recovered",len(existing),"/",len(expected),flush=True)
    print("MINI-RGBD recovered and CRC checked",len(existing),"/",len(expected),flush=True)
    if len(existing) != len(expected):
        raise OSError("Incomplete archive recovery. Verified files are kept; resume to retry missing ranges.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--resolved-address",help="Public IPv4 obtained from the official TLS host immediately before recovery")
    args = parser.parse_args()
    run(args.resume,args.resolved_address)
