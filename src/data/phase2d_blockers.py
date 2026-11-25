"""Shared Phase 2D filesystem checks and MINI-RGBD recovery planning."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/phase2d/v1"
DATA = ROOT / "Data"
DATALESS = 0x40000000
MINIMUM_FREE = 2 * 2**30


def disk_check(root=ROOT):
    u = shutil.disk_usage(root)
    if u.free < MINIMUM_FREE:
        raise OSError("Less than 2 GiB free; no cleanup performed")
    return u._asdict()


def state(path):
    p = Path(path)
    if not p.is_file():
        return "absent"
    s = p.stat()
    if getattr(s, "st_flags", 0) & DATALESS:
        return "dataless"
    return "empty" if not s.st_size else "local_unvalidated"


def local(path):
    p = Path(path)
    if state(p) not in {"local_unvalidated", "empty"}:
        raise OSError(f"Refused nonlocal or absent source without opening: {p}")
    return p


def read_json(path):
    return json.loads(local(path).read_text())


def read_csv(path):
    with local(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def digest(path):
    result = hashlib.sha256()
    with local(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            result.update(chunk)
    return result.hexdigest()


def yes(value):
    return str(value).lower() == "true"


def checked(root, relative):
    p = (Path(root) / relative).resolve()
    if not p.is_relative_to(Path(root).resolve()):
        raise ValueError("Source path escapes dataset")
    return p


def validate_joints(path, expected):
    """Validate original 24/25 x,y,z,id schemas; no added/reordered points."""
    if expected not in {24, 25}:
        raise ValueError("Choose schema 24 or 25 explicitly")
    lines = local(path).read_text().splitlines()
    values = [[float(v) for v in line.split()] for line in lines if line.strip()]
    if len(values) != expected or any(len(row) != 4 for row in values):
        raise ValueError(f"Expected {expected} rows of x,y,z,id")
    if any(not math.isfinite(v) for row in values for v in row):
        raise ValueError("Nonfinite joint value")
    if [r[3] for r in values] != list(range(expected)):
        raise ValueError("Joint identifiers must be exactly 0..N-1")
    return values


def matching_frame_paths(row):
    import re
    identifier = str(row["frame_id"]).zfill(5)
    for key in ("rgb", "depth", "joints_2Ddep", "joints_3D"):
        if not row.get(key):
            continue
        name = Path(row[key]).name
        match = re.search(r"\d{5}", name)
        if not match or match.group() != identifier:
            raise ValueError(f"Frame mismatch: {key}")
        if Path(row[key]).parts[0] != str(row["sequence"]).zfill(2):
            raise ValueError(f"Sequence mismatch: {key}")
    return True


def no_known_leaks(rows):
    seen = {key: {} for key in ["group_id", "sha256", "pixel_sha256"]}
    for r in rows:
        for key, lookup in seen.items():
            value = r.get(key)
            if value:
                if value in lookup and lookup[value] != r["role"]:
                    raise ValueError(f"Known partition leakage in {key}")
                lookup[value] = r["role"]
    return True


def mini_analysis():
    disk_check()
    root = DATA / "MINI-RGBD_web"
    old = read_csv(ROOT / "reports/phase2c/v1/manifests/mini_rgbd.csv")
    old_meta = read_json(ROOT / "reports/phase2c/v1/integrity_before.json")["original_metadata"]
    expected = {r["path"]: r["sha256"] for r in read_csv(ROOT / "reports/file_inventory.csv") if r["dataset"] == "MINI-RGBD_web"}
    snapshot, plan, validated_sources = [], [], []
    pilot_ids = {}
    for r in old:
        # Prefer pairs whose two source hashes were already captured in Phase 1.
        known_hashes = all(expected.get("MINI-RGBD_web/" + r[key]) for key in ["joints_2Ddep", "joints_3D"])
        if yes(r["eligible_rgb_depth"]) and known_hashes and r["sequence"] in {"01", "02", "03"}:
            pilot_ids.setdefault(r["sequence"], r["frame_id"])
    for oldrow in old:
        matching_frame_paths(oldrow)
        r = dict(oldrow)
        r["phase2d_eligible_pose"] = False
        image_audit_ok = yes(r["eligible_rgb_depth"])
        for key in ["rgb", "depth"]:
            p = checked(root, r[key]) if r[key] else root / "__absent__"
            current = state(p)
            r[key + "_current_state"] = current
            if current != "local_unvalidated":
                image_audit_ok = False
            elif r[key]:
                before = old_meta.get(str(p.relative_to(ROOT)))
                now = p.stat()
                if not before or before["bytes"] != now.st_size or before["mtime_ns"] != now.st_mtime_ns:
                    # Do not silently reuse an image audit for changed content.
                    image_audit_ok = False
                    r[key + "_current_state"] = "changed_since_validated_2c_requires_revalidation"
            if key == "rgb" and r.get("exclusion_reason", "").startswith("invalid_rgb"):
                r[key + "_current_state"] = "corrupt_known_from_2c"
        pose_ok = True
        for key in ["joints_2Ddep", "joints_3D"]:
            p = checked(root, r[key])
            current = state(p)
            info = {"sample_id": r["sample_id"], "sequence": r["sequence"], "frame_id": r["frame_id"],
                    "role": r["role"], "modality": key, "schema_points": 25,
                    "relative_path": str(p.relative_to(ROOT)), "absolute_path": str(p),
                    "expected_extension": ".txt", "current_state": current,
                    "actual_extension": p.suffix, "mtime_ns": p.stat().st_mtime_ns if p.is_file() else "",
                    "macos_flags_hex": hex(p.stat().st_flags) if p.is_file() else "",
                    "allocated_bytes_now": p.stat().st_blocks*512 if p.is_file() else 0,
                    "logical_bytes": p.stat().st_size if p.is_file() else 0,
                    "phase1_sha256": expected.get(str(p.relative_to(DATA)), ""),
                    "needed_for_complete_rgbd_pose": image_audit_ok,
                    "pilot": image_audit_ok and pilot_ids.get(r["sequence"]) == r["frame_id"],
                    "recovery_requires_authorization": current == "dataless" and image_audit_ok}
            if current == "local_unvalidated":
                try:
                    values = validate_joints(p, 25)
                    actual = digest(p)
                    if info["phase1_sha256"] and actual != info["phase1_sha256"]:
                        raise ValueError("Content differs from Phase 1 hash")
                    if key == "joints_2Ddep":
                        r["joints_in_bounds"] = sum(0 <= v[0] < 640 and 0 <= v[1] < 480 for v in values)
                    info.update(current_state="readable_validated", validated_sha256=actual)
                    validated_sources.append({"path": str(p.relative_to(ROOT)), "sha256": actual})
                except ValueError as error:
                    info.update(current_state="corrupt_or_schema_invalid", error=str(error))
            if info["current_state"] != "readable_validated":
                pose_ok = False
            r[key + "_current_state"] = info["current_state"]
            plan.append(info)
        r["phase2d_eligible_rgb_depth"] = image_audit_ok
        r["phase2d_eligible_pose"] = pose_ok and image_audit_ok
        r["image_audit_basis"] = "phase2c_hashes_plus_unchanged_metadata_no_repeat_decode"
        snapshot.append(r)
    # T-pose is not a replacement for sequence joints.
    tposes = []
    for r in read_csv(ROOT / "reports/phase2c/v1/manifests/mini_tpose24.csv"):
        p = checked(root, r["path"])
        current = state(p)
        entry = {"relative_path": str(p.relative_to(ROOT)), "absolute_path": str(p), "schema_points": 24,
                 "current_state": current, "logical_bytes": p.stat().st_size if p.is_file() else 0}
        if current == "local_unvalidated":
            try:
                validate_joints(p, 24)
                entry["current_state"] = "readable_validated"
            except ValueError as e:
                entry.update(current_state="corrupt_or_schema_invalid", error=str(e))
        tposes.append(entry)
    # Shared sequence/content ownership is inherited from 2C, never randomized.
    syr = [r for r in read_csv(ROOT / "reports/phase2c/v1/manifests/syrip.csv") if yes(r["eligible"])]
    partial = [r for r in snapshot if r["phase2d_eligible_rgb_depth"]]
    no_known_leaks(partial + syr)
    core = [r for r in plan if r["needed_for_complete_rgbd_pose"] and r["current_state"] == "dataless"]
    pilot = [r for r in core if r["pilot"]]
    block = __import__("os").statvfs(ROOT).f_frsize
    allocated = sum(math.ceil(r["logical_bytes"] / block) * block for r in core)
    directories = defaultdict(lambda: {"files": 0, "logical_bytes": 0})
    for r in core:
        d = str(Path(r["absolute_path"]).parent)
        directories[d]["files"] += 1
        directories[d]["logical_bytes"] += r["logical_bytes"]
    write_csv(OUT / "mini_rgbd_snapshot_manifest.csv", snapshot)
    write_csv(OUT / "mini_rgbd_recovery_plan.csv", plan)
    write_csv(OUT / "mini_rgbd_recovery_pilot.csv", pilot)
    write_csv(OUT / "mini_rgbd_tpose24_status.csv", tposes)
    write_csv(OUT / "mini_rgbd_validated_local_annotations.csv", validated_sources, ["path", "sha256"])
    summary = {"frames": len(snapshot), "complete_rgbd_pose": sum(r["phase2d_eligible_pose"] for r in snapshot),
               "rgb_depth_validated_by_reused_2c_audit": len(partial),
               "pose_file_states": dict(Counter(r["current_state"] for r in plan)),
               "tpose_file_states": dict(Counter(r["current_state"] for r in tposes)),
               "required_recovery_files": len(core), "required_logical_bytes": sum(r["logical_bytes"] for r in core),
               "filesystem_block_bytes": block, "projected_file_allocation_bytes": allocated,
               "budget_with_25_percent_margin_bytes": math.ceil(allocated * 1.25),
               "pilot_files": len(pilot), "pilot_logical_bytes": sum(r["logical_bytes"] for r in pilot),
               "recovery_directories": dict(directories), "known_joint_partition_leaks": 0,
               "documentation_in_dataset": [], "status": "PARTIAL" if any(r["phase2d_eligible_pose"] for r in snapshot) else "BLOCKED"}
    return summary
