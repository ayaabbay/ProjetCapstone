"""Validate newly local Robin TXT against the pinned clock and keep EDF roles."""

from __future__ import annotations

from collections import Counter
import csv
import io
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.common import check_disk_space, checked_path, require_local, sha256
from src.data.phase2c_psg import native_header
from src.data.phase2d_blockers import no_known_leaks, read_csv
from src.data.robin_psg_experimental import CLOCK, author_layout, index_annotations, load_pinned_author_contract

HISTORICAL = ROOT / "reports/phase2d/v3/robin_psg_manifest.csv"
MIGRATION = ROOT / "reports/finalization/complete_transfer_20261119/resume_authorized_20261119/new_successes.jsonl"
SOURCE = ROOT / "Data/neonatal_robin_polysomnography"
FINAL = ROOT / "reports/preprocessing_final/robin_psg_manifest.csv"


def updated_manifest():
    rows = read_csv(HISTORICAL)
    supplemental = [row for row in rows if row["annotations_local"] == "False"]
    paths = {str((SOURCE / row["annotations"]).relative_to(ROOT)) for row in supplemental}
    require_local(MIGRATION)
    with MIGRATION.open(encoding="utf-8") as stream:
        migrated = {entry["path"]: entry["sha256"] for line in stream
                    if (entry := json.loads(line))["path"] in paths and entry["verified_local"]}
    contract = load_pinned_author_contract()
    changes = []
    for row in supplemental:
        edf = checked_path(SOURCE, row["edf"])
        txt = checked_path(SOURCE, row["annotations"])
        txt_hash = sha256(txt)
        if sha256(edf) != row["sha256"] or txt_hash != migrated.get(str(txt.relative_to(ROOT))):
            raise ValueError(f"Source hash differs from verified evidence for {row['recording']}")
        header = native_header(edf)
        layout = author_layout(header, contract)
        if (row["clock"] != CLOCK or layout["common_samples"] != int(row["official_grid_samples"])
                or layout["grid_hz"] != int(row["official_grid_hz"])):
            raise ValueError(f"Author grid changed for {row['recording']}")
        events, start, stop = index_annotations(txt, header, contract, layout)
        window_count = (stop - start) // (30 * layout["grid_hz"])
        if not window_count:
            raise ValueError(f"No complete window in analysis range for {row['recording']}")
        row.update(
            annotations_local="True",
            annotations_sha256=txt_hash,
            source_phase="preprocessing_final",
            analysis_start_index=str(start),
            analysis_stop_index_exclusive=str(stop),
            event_rows=str(len(events)),
            experimental_event_view_eligible="True",
            annotation_mask="known only inside analysis crop on authors grid",
        )
        changes.append({
            "recording": row["recording"],
            "role": row["role"],
            "event_rows": len(events),
            "analysis_start_index": start,
            "analysis_stop_index_exclusive": stop,
            "complete_windows": window_count,
        })
    no_known_leaks(rows)
    return rows, changes


def main():
    check_disk_space(ROOT, minimum_bytes=3 * 1024**3)
    rows, changes = updated_manifest()
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    content = buffer.getvalue()
    if not FINAL.exists():
        with NamedTemporaryFile(mode="w", dir=FINAL.parent, encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            try:
                os.link(stream.name, FINAL)
            except FileExistsError:
                pass  # A concurrent run published the view first.
    require_local(FINAL)
    if FINAL.read_text(encoding="utf-8") != content:
        raise ValueError(f"Existing manifest differs: {FINAL}")
    print(json.dumps({
        "manifest": str(FINAL.relative_to(ROOT)),
        "supplemental": changes,
        "annotated_roles": Counter(row["role"] for row in rows if row["annotations_local"] == "True"),
    }, indent=2))


if __name__ == "__main__":
    main()
