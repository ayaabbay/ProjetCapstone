"""Request iCloud hydration only for the six explicitly authorised MINI files."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/phase2d/v2"
APPROVED=(
 "Data/MINI-RGBD_web/01/joints_2Ddep/syn_joints_2Ddep_00014.txt",
 "Data/MINI-RGBD_web/01/joints_3D/syn_joints_3D_00014.txt",
 "Data/MINI-RGBD_web/02/joints_2Ddep/syn_joints_2Ddep_00015.txt",
 "Data/MINI-RGBD_web/02/joints_3D/syn_joints_3D_00015.txt",
 "Data/MINI-RGBD_web/03/joints_2Ddep/syn_joints_2Ddep_00001.txt",
 "Data/MINI-RGBD_web/03/joints_3D/syn_joints_3D_00001.txt")


def run():
    snapshot=json.loads((OUT/"integrity_before.json").read_text())
    path=ROOT/"reports/phase2d/v1/mini_rgbd_recovery_pilot.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=snapshot["pilot_manifest_sha256"]:
        raise ValueError("Approved pilot manifest changed")
    rows=list(csv.DictReader(path.open()))
    if tuple(r["relative_path"] for r in rows)!=APPROVED:
        raise ValueError("Refused scope beyond the six approved paths")
    if shutil.disk_usage(ROOT).free<2*2**30:
        raise OSError("Insufficient disk; no recovery requested")
    results=[]
    for relative in APPROVED:
        p=(ROOT/relative).resolve()
        if not p.is_relative_to(ROOT/"Data/MINI-RGBD_web") or not p.is_file():
            raise ValueError("Unsafe or missing approved path")
        if not p.stat().st_flags&0x40000000:
            results.append({"path":relative,"status":"already_local"})
            continue
        try:
            r=subprocess.run(["/usr/bin/brctl","download",str(p)],capture_output=True,text=True,timeout=15)
            results.append({"path":relative,"command":"brctl download exact_file","returncode":r.returncode,
                            "stdout":r.stdout[:4000],"stderr":r.stderr[:4000]})
        except subprocess.TimeoutExpired:
            results.append({"path":relative,"status":"request_timed_out"})
        (OUT/"hydration_attempts.json").write_text(json.dumps(results,indent=2))
        if results[-1].get("returncode",1)!=0:
            print(json.dumps(results[-1]),flush=True)
            break
    deadline=time.monotonic()+40
    while time.monotonic()<deadline:
        states=[not (ROOT/p).stat().st_flags&0x40000000 for p in APPROVED]
        if all(states):break
        if any(r.get("returncode",0)!=0 for r in results):break
        time.sleep(.5)
    status={p:{"local":not (ROOT/p).stat().st_flags&0x40000000,
               "logical_bytes":(ROOT/p).stat().st_size,"allocated_bytes":(ROOT/p).stat().st_blocks*512} for p in APPROVED}
    (OUT/"hydration_status.json").write_text(json.dumps(status,indent=2))
    print(json.dumps(status),flush=True)


if __name__=="__main__":run()
