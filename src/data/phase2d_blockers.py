"""Phase 2D v1: local-only blocker investigation, never hydration or time correction.

Run with the existing environment: python -m src.data.phase2d_blockers.
Only files already local are opened. Earlier manifests and all original data
are read-only. Metadata and validated Phase 2C image audits are reused.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import xml.etree.ElementTree as ET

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


def edf_header(path):
    """Parse native EDF headers; omit identifying patient/recording fields."""
    with local(path).open("rb") as f:
        base = f.read(256)
        if len(base) != 256 or base[:8].strip() != b"0":
            raise ValueError("Unsupported or truncated EDF")
        n, hsize = int(base[252:256]), int(base[184:192])
        records, period = int(base[236:244]), Decimal(base[244:252].decode().strip())
        if n <= 0 or hsize < 256 + 256 * n or period <= 0:
            raise ValueError("Invalid EDF dimensions")
        fields = {}
        for key, width in [("label",16),("transducer",80),("unit",8),("physical_min",8),("physical_max",8),
                           ("digital_min",8),("digital_max",8),("prefilter",80),("samples_per_record",8),("reserved",32)]:
            buf = f.read(width * n)
            if len(buf) != width * n:
                raise ValueError("Truncated channel header")
            fields[key] = [buf[i*width:(i+1)*width].decode("latin-1").strip() for i in range(n)]
    channels = []
    offset = 0
    for i in range(n):
        c = {key: fields[key][i] for key in ["label", "unit", "prefilter"]}
        c["samples_per_record"] = int(fields["samples_per_record"][i])
        c["native_sfreq_hz"] = float(Decimal(c["samples_per_record"]) / period)
        c["offset_bytes"] = offset
        offset += c["samples_per_record"] * 2
        for key in ["physical_min", "physical_max", "digital_min", "digital_max"]:
            c[key] = float(fields[key][i])
        if c["samples_per_record"] <= 0 or c["digital_max"] <= c["digital_min"]:
            raise ValueError("Invalid channel sample count or calibration")
        channels.append(c)
    if records == -1:
        records = (Path(path).stat().st_size - hsize) // offset
    if hsize + offset * records != Path(path).stat().st_size:
        raise ValueError("EDF bytes inconsistent with records")
    date = [int(v) for v in base[168:176].decode().split(".")]
    year = date[2] + (1900 if date[2] >= 85 else 2000)
    start = datetime(year, date[1], date[0], *[int(v) for v in base[176:184].decode().replace(".", ":").split(":")])
    return {"start": start.isoformat(), "record_duration_s": float(period), "n_records": records,
            "duration_s": float(records * period), "header_bytes": hsize, "record_bytes": offset,
            "edf_mode": base[192:236].decode().strip(), "channels": channels}


def parse_tals(raw):
    """EDF+ TAL fields only; keep onset/duration values exactly as stored."""
    result = []
    for part in raw.split(b"\x00"):
        if not part:
            continue
        fields = part.split(b"\x14")
        if len(fields) < 2:
            raise ValueError("TAL missing annotation separator")
        clock = fields[0].split(b"\x15")
        onset = Decimal(clock[0].decode("ascii"))
        duration = Decimal(clock[1].decode("ascii")) if len(clock) == 2 else None
        if not onset.is_finite() or (duration is not None and (not duration.is_finite() or duration < 0)):
            raise ValueError("Invalid TAL time")
        result.append({"onset": onset, "duration": duration,
                       "texts": [v.decode("utf-8", errors="strict") for v in fields[1:] if v]})
    return result


def full_tal_audit(path, header=None):
    h = edf_header(path) if header is None else header
    channel = next((c for c in h["channels"] if c["label"] == "EDF Annotations"), None)
    if channel is None:
        return {"status": "no_internal_TAL", "records_checked": 0}
    missing, mismatches, max_error, texts = 0, 0, Decimal(0), Counter()
    first, last = None, None
    with local(path).open("rb") as f:
        for k in range(h["n_records"]):
            f.seek(h["header_bytes"] + k*h["record_bytes"] + channel["offset_bytes"])
            raw = f.read(channel["samples_per_record"] * 2)
            if len(raw) != channel["samples_per_record"] * 2:
                raise ValueError("Truncated TAL record")
            tals = parse_tals(raw)
            if not tals or tals[0]["texts"]:
                missing += 1
                continue
            onset = tals[0]["onset"]
            first = onset if first is None else first
            last = onset
            error = abs(onset - k*Decimal(str(h["record_duration_s"])))
            max_error = max(max_error, error)
            mismatches += int(error > Decimal("0.000001"))
            for tal in tals:
                texts.update(tal["texts"])
    return {"status": "internally_consistent" if not missing and not mismatches else "internal_clock_inconsistent",
            "records_checked": h["n_records"], "missing_timekeeping_records": missing,
            "onset_mismatch_records": mismatches, "max_onset_error_s": float(max_error),
            "first_onset_s": float(first) if first is not None else None,
            "last_onset_s": float(last) if last is not None else None,
            "embedded_event_text_count": sum(texts.values()), "embedded_event_types": dict(texts)}


def txt_events(path):
    with local(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames != ["timestamp", "type", "duration"]:
            raise ValueError("Expected exact timestamp/type/duration TSV columns")
        result = []
        for row in reader:
            if None in row or any(row.get(k) in {None, ""} for k in reader.fieldnames):
                raise ValueError("Malformed TXT row")
            timestamp = datetime.fromisoformat(row["timestamp"])
            duration = Decimal(row["duration"])
            if not row["type"].strip() or not duration.is_finite() or duration < 0:
                raise ValueError("Invalid event type/duration")
            result.append({**row, "parsed_timestamp": timestamp, "parsed_duration": duration})
    return result


def seconds(delta):
    return Decimal(delta.days*86400 + delta.seconds) + Decimal(delta.microseconds) / 10**6


def temporal_evidence(header, events):
    origin = datetime.fromisoformat(header["start"])
    duration = Decimal(str(header["duration_s"]))
    if not events:
        return {"events": 0, "alignment_verified": False, "reason": "no_external_events"}
    if any(e["parsed_timestamp"].tzinfo is not None for e in events):
        return {"events": len(events), "alignment_verified": False, "reason": "TXT_timezone_EDF_naive_ambiguity"}
    onsets = [seconds(e["parsed_timestamp"]-origin) for e in events]
    ends = [s+e["parsed_duration"] for s,e in zip(onsets,events)]
    lo, hi, latest = min(onsets), max(ends), max(onsets)
    starts = [e["timestamp"] for e in events if e["type"] == "ANALYSIS-START"]
    stops = [e["timestamp"] for e in events if e["type"] == "ANALYSIS-STOP"]
    return {"events": len(events), "timestamps_sorted": onsets == sorted(onsets),
            "timezone": "naive_no_timezone_in_either_source",
            "first_txt_timestamp": min(e["timestamp"] for e in events),
            "last_txt_timestamp": max(e["timestamp"] for e in events),
            "earliest_onset_from_edf_start_s": float(lo), "latest_end_from_edf_start_s": float(hi),
            "annotation_span_s": float(latest-lo),
            "onsets_outside_native_edf": sum(s<0 or s>duration for s in onsets),
            "events_outside_native_edf": sum(s<0 or end>duration for s,end in zip(onsets,ends)),
            "end_diagnostic_assumption": "duration_field_in_seconds_NOT_locally_certified",
            "end_span_diagnostic_assuming_seconds_s": float(hi-lo),
            "annotation_span_over_edf_duration": float((latest-lo)/duration),
            "latest_end_over_edf_duration": float(hi/duration),
            "constant_offset_alone_ruled_out": latest-lo>duration,
            "analysis_start_count": len(starts), "analysis_stop_count": len(stops),
            "analysis_start_raw": ";".join(starts), "analysis_stop_raw": ";".join(stops),
            "duration_field_unit": "not_explicitly_documented_in_local_TXT_header",
            "alignment_verified": False, "transformation_applied": "none", "events_discarded": 0}


def robin_analysis():
    disk_check()
    root = DATA / "neonatal_robin_polysomnography"
    prior_hashes = {r["path"]: r["sha256"] for r in read_csv(ROOT/"reports/phase2c/v1/source_fingerprints.csv")}
    rows, channels, internals, source_hashes = [], [], [], []
    types = Counter()
    for path in sorted(root.glob("signals*.edf")):
        identifier = path.stem.removeprefix("signals")
        h = edf_header(path)
        raw_hash = digest(path)
        if prior_hashes.get(str(path.relative_to(DATA))) != raw_hash:
            raise ValueError("EDF hash differs from Phase 2C")
        source_hashes.append({"path": str(path.relative_to(ROOT)), "sha256": raw_hash, "matches_2c": True})
        for c in h["channels"]:
            # Archived local note is provenance for this comparison, not a new
            # verification of the external article or an authorised resampling.
            reference = 50 if c["label"] in {"Thorax", "Abdomen"} else 200 if c["label"] == "Nasal Pressure" else None
            channels.append({"recording": identifier, **c,
                             "reference_hz_from_archived_local_note": reference,
                             "native_over_archived_reference": c["native_sfreq_hz"]/reference if reference else "",
                             "external_reference_verified_phase2d": False})
        tal = full_tal_audit(path, h)
        internals.append({"recording": identifier, **tal})
        ann = root / f"annotations{identifier}.txt"
        current = state(ann)
        row = {"recording": identifier, "edf": path.name, "annotations": ann.name,
               "edf_start": h["start"], "edf_duration_s": h["duration_s"], "edf_records": h["n_records"],
               "edf_record_duration_s": h["record_duration_s"], "edf_mode": h["edf_mode"],
               "edf_channel_count": len(h["channels"]), "txt_state": current,
               "internal_TAL_status": tal["status"], "TAL_records_checked": tal["records_checked"],
               "TAL_event_text_count": tal.get("embedded_event_text_count", 0),
               "alignment_verified": False, "transformation_applied": "none", "events_discarded": 0}
        if current == "local_unvalidated":
            parsed = txt_events(ann)
            row.update(temporal_evidence(h, parsed))
            types.update(e["type"] for e in parsed)
            ahash = digest(ann)
            if prior_hashes.get(str(ann.relative_to(DATA))) != ahash:
                raise ValueError("TXT hash differs from Phase 2C")
            source_hashes.append({"path": str(ann.relative_to(ROOT)), "sha256": ahash, "matches_2c": True})
        else:
            row["annotation_mask"] = "all_false_missing_not_negative"
        rows.append(row)
        print("Robin", identifier, "TAL", tal["records_checked"], tal["status"], flush=True)
    write_csv(OUT / "robin_psg_alignment_evidence.csv", rows)
    write_csv(OUT / "robin_psg_native_channels.csv", channels)
    write_csv(OUT / "robin_psg_source_hashes.csv", source_hashes)
    write_json(OUT / "robin_psg_internal_TAL_audit.json", internals)
    write_json(OUT / "robin_psg_external_event_types.json", dict(types))
    local_rows = [r for r in rows if r["txt_state"] == "local_unvalidated"]
    return {"edf_files": len(rows), "accessible_txt": len(local_rows),
            "nonlocal_txt": [r["annotations"] for r in rows if r["txt_state"] != "local_unvalidated"],
            "events": sum(types.values()), "events_outside_native_edf": sum(r["events_outside_native_edf"] for r in local_rows),
            "onsets_outside_native_edf": sum(r["onsets_outside_native_edf"] for r in local_rows),
            "constant_offset_ruled_out_recordings": sum(r["constant_offset_alone_ruled_out"] for r in local_rows),
            "internal_TAL_records_checked": sum(r["records_checked"] for r in internals),
            "internally_consistent_edf": sum(r["status"] == "internally_consistent" for r in internals),
            "embedded_event_text_count": sum(r.get("embedded_event_text_count", 0) for r in internals),
            "native_edf_duration_s_range": [min(r["edf_duration_s"] for r in rows), max(r["edf_duration_s"] for r in rows)],
            "annotation_span_over_edf_duration_range": [min(r["annotation_span_over_edf_duration"] for r in local_rows), max(r["annotation_span_over_edf_duration"] for r in local_rows)],
            "status": "BLOCKED", "alignment_verified": False, "transformation_applied": "none"}


def tests_result():
    p = OUT / "pytest_results.xml"
    if not p.exists():
        return {"status": "pending"}
    r = ET.parse(p).getroot()
    suites = list(r.iter("testsuite"))
    value = {k: sum(int(s.get(k,0)) for s in suites) for k in ["tests", "failures", "errors", "skipped"]}
    value["status"] = "passed" if not value["failures"] and not value["errors"] else "failed"
    return value


def preservation():
    before = read_json(OUT / "integrity_before.json")
    changes, unavailable = [], []
    for rel, old in before["data"].items():
        p = ROOT / rel
        if not p.is_file():
            changes.append(rel); continue
        s = p.stat()
        now = {"bytes": s.st_size, "mtime_ns": s.st_mtime_ns, "dataless": bool(s.st_flags&DATALESS)}
        if now != old:
            changes.append(rel)
    current = {str(p.relative_to(ROOT)) for p in DATA.rglob("*") if p.is_file()}
    changes.extend(sorted(current - set(before["data"])))
    for rel, old in before["previous"].items():
        p = ROOT / rel
        if not p.is_file() or p.stat().st_size != old["bytes"] or p.stat().st_mtime_ns != old["mtime_ns"]:
            changes.append(rel); continue
        if "sha256" in old:
            if state(p) == "dataless":
                unavailable.append(rel)
            elif digest(p) != old["sha256"]:
                changes.append(rel)
    result = {"original_files_metadata_checked": len(before["data"]), "previous_artifacts_checked": len(before["previous"]),
              "changes_detected": changes, "previous_hashes_now_unavailable": unavailable,
              "originals_and_prior_phases_preserved": not changes,
              "disk_before": before["disk"], "disk_after": disk_check(),
              "phase2d_report_bytes": sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())}
    write_json(OUT / "integrity_after.json", result)
    if changes:
        raise ValueError("Unexpected preservation changes: " + str(changes[:5]))
    return result


def reports(mini, robin):
    disk = disk_check()
    tests = tests_result()
    summary = {"version": "phase2d-v1", "date_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "local_investigation_only_authorization_required_for_recovery_or_external_consultation",
               "training_executed": False, "downloads_executed": False, "external_consultation_executed": False,
               "mini_rgbd": mini, "robin_psg": robin, "tests": tests, "disk_free_bytes": disk["free"]}
    summary["pending_authorizations"] = {
        "mini_pilot": {"files":mini["pilot_files"],"logical_bytes":mini["pilot_logical_bytes"],
                       "exact_paths":"mini_rgbd_recovery_pilot.csv","authorized":False},
        "mini_full_recovery": {"files":mini["required_recovery_files"],"authorized":False},
        "robin_official_documentation_consultation": {"authorized":False,"scope":"Zenodo record 7711137, PLOS article pdig.0000678, mackelab/neonatal_apnea_prediction code; no dataset download"}}
    write_json(OUT / "phase2d_readiness.json", summary)
    pilot = read_csv(OUT / "mini_rgbd_recovery_pilot.csv")
    paths = "\n".join("- `"+r["absolute_path"]+"`" for r in pilot)
    mini_text = f"""# MINI-RGBD — investigation locale 2D v1

Statut : **{mini['status']} pour la pose supervisée**. Aucun fichier récupéré.

## Cause et preuves

Les 16 000 fichiers de joints attendus existent : états courants {mini['pose_file_states']}. Ils ne sont pas classés corrompus faute de lecture possible. Le drapeau macOS `SF_DATALESS` est vérifié avant toute ouverture. Les tailles non nulles et les noms `.txt` désignent des métadonnées de fichiers dont le contenu est hors du disque ; ils ne constituent pas une pose lisible. La cause et la date de leur éviction locale ne sont pas établies. Un placeholder ne garantit pas qu'une récupération distante réussira.

Les huit séquences/8 000 frames restent inventoriées. {mini['rgb_depth_validated_by_reused_2c_audit']} paires RGB/profondeur conservent les métadonnées et hash de référence 2C ; ce contrôle ne répète pas leur décodage. 492 RGB sont absents dans 08, le RGB `08/rgb/syn_00507.png` est déjà connu illisible : aucun de ces 493 exemples ne motive une récupération de pose à ce stade. Les frames 01…07 et 08/00000…00506 utilisables restent jointes par identifiants, jamais par position de listes.

Il reste {mini['complete_rgbd_pose']} frame RGB/profondeur/pose complète lisible. Les partitions 2C et les groupes communs SyRIP sont hérités sans modification, avec contrôle des fuites connues. Les identités ne sont pas certifiées.

## Fichiers nécessaires et budget

`mini_rgbd_recovery_plan.csv` liste les **16 000 chemins exacts** des joints avec état, rôle, taille logique, hash de phase 1 lorsqu'il existe et indicateur `needed_for_complete_rgbd_pose`. **{mini['required_recovery_files']} fichiers sont nécessaires** aux {mini['rgb_depth_validated_by_reused_2c_audit']} paires locales : un `joints_2Ddep/syn_joints_2Ddep_NNNNN.txt` et un `joints_3D/syn_joints_3D_NNNNN.txt` par frame. Les autres 986 restent différés. Pour une tâche exclusivement 2D, seul le premier fichier est une cible 2D, mais le contrat multimodal strict existant exige les deux ; aucun changement méthodologique n'est appliqué.

Volume logique ciblé : **{mini['required_logical_bytes']:,} octets ({mini['required_logical_bytes']/2**20:.2f} Mio)**. Allocation estimée par fichiers de {mini['filesystem_block_bytes']} octets : {mini['projected_file_allocation_bytes']/2**20:.2f} Mio ; budget avec marge de 25 % : **{mini['budget_with_25_percent_margin_bytes']/2**20:.2f} Mio**. Libre mesuré : {disk['free']/2**30:.2f} Gio. Ce budget utilise les tailles des placeholders, pas une promesse du fournisseur ; il exclut les autres synchronisations iCloud et les caches éventuels. Recontrôler l'espace avant chaque lot, arrêter sous 2 Gio de marge. Aucune copie des vidéos ni des images n'est nécessaire.

## Récupération proposée, non exécutée

1. Obtenir l'autorisation pour les six fichiers pilotes ci-dessous (trois séquences/rôles déjà fixés, pas un nouveau split).
2. Dans Finder, demander explicitement le téléchargement de ces fichiers seulement ; éviter une demande sur Desktop, `Data`, le dataset entier ou tous les dossiers SMIL. Ne déplacer aucun original.
3. Attendre la disparition du drapeau dataless. Vérifier 25 lignes × 4 colonnes finies, ID 0…24, frame/séquence, hash de référence s'il existe, correspondance RGB/profondeur et absence de fuite. Les six fichiers du pilote ont tous un hash de phase 1 connu. La taille seule ne suffit pas.
4. Si le pilote est valide et après autorisation du périmètre complet, récupérer par petits lots les seuls chemins dont `recovery_requires_authorization=True`. Le CSV constitue la liste à approuver, pas un programme de téléchargement.
5. Revalider les annotations devenues locales, conserver leurs hash et créer une nouvelle version de manifeste/rapport. Ne jamais écraser 2C. Un pilote valide ne rend pas le dataset entier READY.

Pilote : {mini['pilot_files']} fichiers, {mini['pilot_logical_bytes']:,} octets logiques :

{paths}

## Schémas, documentation et restrictions

Les 14 fichiers de joints T-pose à **24 points** sont inventoriés dans `mini_rgbd_tpose24_status.csv`, états {mini['tpose_file_states']}. Ils sont séparés des joints de séquence à **25 points**. Les paramètres SMIL locaux (pose/trans), les masques, le fond et les shape betas ne sont pas des substituts aux joints supervisés manquants ; aucune reconstruction n'a été utilisée comme annotation.

Aucun README, licence ou document de calibration n'est présent dans le dossier MINI local. Le document local `docs/dataset_sources.md` répertorie les sources à consulter : [page Fraunhofer](https://www.iosb.fraunhofer.de/de/kompetenzen/bildauswertung/objekterkennung/sensornetze/bewegungsanalyse.html), [article original](https://obj-web.iosb.fraunhofer.de/content/sensornetze/bewegungsanalyse/Hesse-MINI-RGBD-ECCVW2018.pdf), [notice de licence](https://obj-web.iosb.fraunhofer.de/content/sensornetze/bewegungsanalyse/mini-rgbd-license.txt). Ces pages n'ont pas été consultées en 2D. Il faut obtenir le README exact de la version fournie, les unités de z/profondeur/3D, calibration/intrinsèques, conventions d'axes, ordre anatomique 24/25 et provenance des séquences. La concordance numérique mm/m observée en phase 1 ne certifie pas ces informations ; ni division /1000 ni fréquence temporelle n'est ajoutée.

Corrections réalisées : aucun changement de chemin nécessaire ; nouveau manifeste d'état `mini_rgbd_snapshot_manifest.csv`, liste de récupération et contrôles non destructifs uniquement. Tests : {tests}. La disponibilité et la sémantique des annotations restent à vérifier concrètement après récupération autorisée.
"""
    (OUT / "mini_rgbd_blocker_analysis.md").write_text(mini_text)
    evidence = read_csv(OUT / "robin_psg_alignment_evidence.csv")
    table = "| Enregistrement | EDF (s) | Événements TXT | Hors EDF | Étendue TXT (s) | Décalage seul impossible |\n|---|---:|---:|---:|---:|---|\n"
    for r in evidence:
        table += f"| {r['recording']} | {float(r['edf_duration_s']):.0f} | {r.get('events') or 'TXT dataless'} | {r.get('events_outside_native_edf','')} | {r.get('annotation_span_s','')} | {r.get('constant_offset_alone_ruled_out','')} |\n"
    robin_text = f"""# Robin PSG — investigation temporelle locale 2D v1

Statut : **BLOCKED pour les événements supervisés**. Les signaux natifs restent lisibles, sans label clinique aligné.

## Preuves approfondies sans refaire l'audit physiologique

Les {robin['edf_files']} en-têtes EDF et les {robin['accessible_txt']} TXT accessibles ont été examinés. Les hash des 34 fichiers lus correspondent à 2C (`robin_psg_source_hashes.csv`). Les quatre TXT non locaux restent {', '.join(robin['nonlocal_txt'])}, non ouverts.

La structure TXT exacte est `timestamp<TAB>type<TAB>duration`, horodatages ISO avec microsecondes, sans fuseau ; l'en-tête n'explicite pas l'unité du champ duration. Le différentiel de deux dates est calculé en secondes du calendrier naïf, sans réécriture des lignes. Les {robin['events']} lignes sont toutes conservées. Les types et effectifs réellement présents figurent dans `robin_psg_external_event_types.json` ; leurs noms ne constituent pas des diagnostics produits par ce projet.

Les EDF déclarent un début commun 2023-01-01 00:00:00 et des durées {robin['native_edf_duration_s_range'][0]:.0f}…{robin['native_edf_duration_s_range'][1]:.0f} s. Les fréquences et unités des 228 canaux sont archivées, y compris les limites numériques/physiques. Les unités sont celles des fichiers, sans conversion automatique.

Cette phase lit **tous les {robin['internal_TAL_records_checked']} enregistrements du canal EDF Annotations**, au lieu des quatre sondes par fichier en 2C. Les {robin['internally_consistent_edf']} EDF ont une horloge TAL cohérente avec leur en-tête et {robin['embedded_event_text_count']} texte événementiel embarqué : les TAL ne fournissent donc aucune liste d'événements commune pour ancrer les TXT. Le canal est lu par petits blocs ; les signaux physiologiques ne sont pas redécodés. Le contrôle SHA256 parcourt les octets des EDF pour l'intégrité. Une horloge EDF interne cohérente n'est pas une preuve indépendante de sa fidélité au temps d'acquisition réel.

## Incohérences par enregistrement

{table}

{robin['onsets_outside_native_edf']} horodatages de début sont hors plage EDF. Le diagnostic de fin compte {robin['events_outside_native_edf']} lignes hors plage en supposant `duration` en secondes ; cette unité n'est pas localement certifiée et ce diagnostic n'est pas une cible alignée. La preuve suivante n'utilise **pas** le champ duration : sur les **{robin['constant_offset_ruled_out_recordings']} TXT accessibles**, l'étendue des seuls timestamps dépasse la durée EDF. **Aucune translation temporelle constante ne peut faire tenir tous ces timestamps dans leur EDF natif**. La preuve est `max(timestamp)-min(timestamp)>durée_EDF`, invariant par translation, sans facteur 10 ni hypothèse sur l'unité de duration. Les rapports d'étendue sont {robin['annotation_span_over_edf_duration_range'][0]:.3f}…{robin['annotation_span_over_edf_duration_range'][1]:.3f}. Ni suppression des lignes hors plage ni découpe des événements n'a été effectuée.

## Piste identifiée et preuve manquante

La note locale antérieure `docs/dataset_sources.md` attribue à l'article des auteurs 50 Hz pour Thorax/Abdomen et 200 Hz pour pression nasale, alors que les EDF locaux déclarent 500/500/2000 Hz. Le facteur 10 commun est une **discordance entre le document local archivé et les en-têtes**, compatible avec plusieurs erreurs de conversion/export ; ce n'est ni une spécification d'alignement ni une autorisation de diviser les temps TXT par 10. La publication/code ne sont pas consultés de nouveau ici. Le désaccord peut venir d'un rééchantillonnage, d'une horloge d'export EDF, du raccordement des TXT ou d'une autre version du dataset ; aucune cause de production n'est établie localement.

Pour décider scientifiquement, il manque : cadence native effectivement appliquée aux échantillons exportés ; durée réelle et nombre d'échantillons de chaque enregistrement ; chaîne de conversion/rééchantillonnage et version/commit du code ; transformation éventuelle de date/heure/anonymisation appliquée à chaque modalité ; unité officielle de duration et référence des timestamps TXT ; correspondance exacte EDF/TXT et version des fichiers ; ancre temporelle commune indépendante ou validation des auteurs. Les dates identiques ne démontrent pas à elles seules une méthode d'anonymisation.

Sources officielles **à consulter après accord**, identifiées dans la note locale : [notice Zenodo v0.1.1, record 7711137](https://zenodo.org/records/7711137), [article PLOS](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000678), [code des auteurs](https://github.com/mackelab/neonatal_apnea_prediction), notamment les fonctions d'export EDF, resampling et lecture TXT. Il faut une règle explicite applicable à cette version locale et des contrôles de durée/échantillons/événements avant d'autoriser un nouveau manifeste aligné. Si ces sources ne suffisent pas, préparer des questions aux auteurs ; aucun message ne leur sera envoyé sans instruction explicite.

## Corrections et statut

Aucune transformation appliquée : pas de division par 10, pas de décalage, pas de nouvelle cible, pas d'événement supprimé. Le lecteur 2C et ses masques restent inchangés ; ses cibles d'événements demeurent NaN sous masque faux et `supervised_events=True` reste refusé. Aucune partition clinique n'est créée. Les partitions exploratoires par enregistrement de 2C restent intactes, sans indépendance patient certifiée.

Tests supplémentaires : {tests}. Sans preuve externe autorisée ou document local supplémentaire, le blocage ne peut pas être déclaré résolu.
"""
    (OUT / "robin_psg_temporal_analysis.md").write_text(robin_text)
    text = f"""# NANNYCARE — Phase 2D v1 : bilan local

Investigation terminée dans le périmètre autorisé. Aucun téléchargement, entraînement, synchronisation ou consultation externe déclenché. Les originaux et les manifestes des phases précédentes sont préservés ; `integrity_after.json` détaille les contrôles.

Sources locales : rapports/manifestes 2C, `reports/dataset_summary.json` et `docs/dataset_sources.md`. Le Markdown de phase 1 `reports/dataset_analysis.md` est dataless et n'a pas été ouvert ; aucune récupération n'a été tentée pour le lire. `local_evidence_sources.json` conserve les états et empreintes disponibles, et `reproduction.json` les commandes et hash des nouveaux composants.

| Tâche | Cause démontrée ou limite de preuve | État | Prochaine action soumise à accord |
|---|---|---|---|
| MINI, pose supervisée | 16 000 joints existent mais sont dataless ; {mini['complete_rgbd_pose']} frame complète locale | {mini['status']} | Pilote de {mini['pilot_files']} fichiers ({mini['pilot_logical_bytes']:,} octets), puis {mini['required_recovery_files']} fichiers ciblés pour 7 507 paires ; budget prudent {mini['budget_with_25_percent_margin_bytes']/2**20:.2f} Mio |
| Robin, événements supervisés | Les 15 étendues TXT dépassent l'EDF ; un simple décalage ne suffit pas ; cadence réelle non établie | BLOCKED | Consulter notice Zenodo, article et code officiel pour établir la chaîne temporelle |

MINI reste utilisable en RGB/profondeur, Robin en signaux natifs non supervisés, avec les limites de 2C. Aucun des deux blocages supervisés n'est déclaré résolu.

Livrables : [analyse MINI](mini_rgbd_blocker_analysis.md), [liste complète de récupération](mini_rgbd_recovery_plan.csv), [pilote exact](mini_rgbd_recovery_pilot.csv), [analyse Robin](robin_psg_temporal_analysis.md), [preuves par enregistrement](robin_psg_alignment_evidence.csv), [statuts JSON](phase2d_readiness.json).

Les tests 2D vérifient les schémas, jointures, gardes dataless, partitions héritées, EDF/TAL, structure TXT et invariance des horodatages. Résultat : {tests}. Libre mesuré : {disk['free']/2**30:.2f} Gio. Les besoins MINI sont estimés à partir des tailles de métadonnées et de l'allocation par fichiers, sans récupération effective. Aucun réaudit complet des images ou signaux précédemment validés n'a été lancé.

Conformément à votre demande « Attendre mon autorisation avant toute récupération » et à la règle d'accord préalable pour une consultation externe, les deux opérations suivantes restent en attente : récupération des six fichiers pilotes MINI listés et consultation des trois sources officielles Robin. L'autorisation du pilote ne vaut pas autorisation de synchronisation massive ou de transformation temporelle.
"""
    (OUT / "phase2d_summary.md").write_text(text)


def run():
    disk_check()
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT/"integrity_before.json").exists():
        raise ValueError("Create a pre-investigation preservation snapshot first")
    print("MINI metadata-only investigation and existing audit reuse", flush=True)
    mini = mini_analysis()
    print("Robin native header/TXT/full internal TAL investigation", flush=True)
    robin = robin_analysis()
    write_json(OUT/"analysis_results.json", {"mini":mini,"robin":robin})
    reports(mini, robin)
    preservation()
    print(json.dumps({"mini":mini,"robin":robin},ensure_ascii=False),flush=True)


if __name__ == "__main__":
    import sys
    if "--refresh-report" in sys.argv:
        result = read_json(OUT / "analysis_results.json")
        reports(result["mini"], result["robin"])
        preservation()
    else:
        run()
