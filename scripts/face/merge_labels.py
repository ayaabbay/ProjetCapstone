"""Merge local face-visibility annotator CSVs using the blinded position key."""
from __future__ import annotations

import argparse
import csv
import itertools
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABELING_DIR = PROJECT_ROOT / "reports" / "face_visibility" / "labeling"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "face_visibility"
VALID_LABELS = {"visible", "partial", "covered", "uncertain"}
KEY_COLUMNS = (
    "position",
    "sample_id",
    "occluded",
    "turned",
    "tilted",
    "expressive",
)


def _read_key(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(KEY_COLUMNS).issubset(reader.fieldnames):
            raise ValueError(f"Key file must contain columns: {', '.join(KEY_COLUMNS)}")
        key = {}
        for row in reader:
            position = int(row["position"])
            if position in key:
                raise ValueError(f"Duplicate key position: {position}")
            key[position] = row["sample_id"]
    if not key:
        raise ValueError("The labeling key contains no rows")
    if sorted(key) != list(range(1, len(key) + 1)):
        raise ValueError("Key positions must be contiguous and start at 1")
    return key


def _annotator_name(path: Path):
    match = re.fullmatch(r"labels_(.+)", path.stem, flags=re.IGNORECASE)
    if not match or not match.group(1).strip():
        raise ValueError(
            f"Annotator initials must be in the filename labels_<initials>.csv: {path.name}"
        )
    return match.group(1).strip()


def _read_annotator(path: Path, key):
    annotator = _annotator_name(path)
    answers = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"position", "nose", "mouth", "note"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{path.name} must contain columns: {', '.join(sorted(required))}"
            )
        for row in reader:
            position = int(row["position"])
            if position not in key:
                raise ValueError(f"Position {position} in {path.name} is not in the key")
            if position in answers:
                raise ValueError(f"Duplicate position {position} in {path.name}")
            answer = {}
            for region in ("nose", "mouth"):
                label = (row.get(region) or "").strip().lower()
                if label and label not in VALID_LABELS:
                    raise ValueError(
                        f"Invalid {region} label {label!r} in {path.name}, position {position}"
                    )
                answer[region] = label
            answer["note"] = (row.get("note") or "").strip()
            answers[position] = answer
    return annotator, answers


def _cohen_kappa(first, second):
    pairs = [
        (a, b)
        for a, b in zip(first, second)
        if a and b
    ]
    if not pairs:
        return None, 0
    categories = sorted(VALID_LABELS)
    observed = sum(a == b for a, b in pairs) / len(pairs)
    first_counts = {label: sum(a == label for a, _ in pairs) for label in categories}
    second_counts = {label: sum(b == label for _, b in pairs) for label in categories}
    expected = sum(
        first_counts[label] * second_counts[label] for label in categories
    ) / (len(pairs) ** 2)
    if expected == 1.0:
        return (1.0 if observed == 1.0 else None), len(pairs)
    return (observed - expected) / (1.0 - expected), len(pairs)


def merge(csv_paths, key_path=None, output_dir=None):
    key_path = Path(key_path) if key_path else LABELING_DIR / "labeling_key.csv"
    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    key = _read_key(key_path)
    paths = [Path(path) for path in csv_paths]
    if not paths:
        raise ValueError("Provide at least one annotator CSV")
    annotators = [_read_annotator(path, key) for path in paths]
    names = [name for name, _ in annotators]
    if len(set(name.casefold() for name in names)) != len(names):
        raise ValueError("Annotator filenames must identify distinct annotators")

    output_dir.mkdir(parents=True, exist_ok=True)
    merged_path = output_dir / "real_labels.csv"
    with merged_path.open("w", newline="", encoding="utf-8") as stream:
        fields = ("sample_id", "nose", "mouth", "annotateur", "note")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for annotator, answers in annotators:
            for position in sorted(answers):
                writer.writerow(
                    {
                        "sample_id": key[position],
                        **answers[position],
                        "annotateur": annotator,
                    }
                )

    pairwise = []
    disagreements = []
    for (name_a, answers_a), (name_b, answers_b) in itertools.combinations(
        annotators, 2
    ):
        common_positions = sorted(set(answers_a) & set(answers_b))
        pair_stats = {"annotateurs": [name_a, name_b], "regions": {}}
        labels_by_region = {}
        for region in ("nose", "mouth"):
            first = [answers_a[pos][region] for pos in common_positions]
            second = [answers_b[pos][region] for pos in common_positions]
            kappa, n = _cohen_kappa(first, second)
            pair_stats["regions"][region] = {"cohen_kappa": kappa, "n_paired": n}
            labels_by_region[region] = dict(zip(common_positions, zip(first, second)))
        for position in common_positions:
            nose_a, nose_b = labels_by_region["nose"][position]
            mouth_a, mouth_b = labels_by_region["mouth"][position]
            if (nose_a and nose_b and nose_a != nose_b) or (
                mouth_a and mouth_b and mouth_a != mouth_b
            ):
                disagreements.append(
                    {
                        "sample_id": key[position],
                        "position": position,
                        "annotator_1": name_a,
                        "annotator_2": name_b,
                        "nose_1": nose_a,
                        "nose_2": nose_b,
                        "mouth_1": mouth_a,
                        "mouth_2": mouth_b,
                    }
                )
        pairwise.append(pair_stats)

    if len(annotators) >= 2:
        disagreement_path = output_dir / "disagreements.csv"
        fields = (
            "sample_id",
            "position",
            "annotator_1",
            "annotator_2",
            "nose_1",
            "nose_2",
            "mouth_1",
            "mouth_2",
        )
        with disagreement_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(disagreements)
    else:
        disagreement_path = None

    return {
        "merged_csv": str(merged_path),
        "annotators": names,
        "rows_written": sum(len(answers) for _, answers in annotators),
        "cohen_kappa": pairwise,
        "disagreements_csv": str(disagreement_path) if disagreement_path else None,
        "disagreements": len(disagreements),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", help="labels_<initials>.csv annotator files")
    parser.add_argument("--key", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    result = merge(args.csv, key_path=args.key, output_dir=args.output_dir)
    for pair in result["cohen_kappa"]:
        for region, stats in pair["regions"].items():
            print(
                f"Cohen kappa {region} ({', '.join(pair['annotateurs'])}): "
                f"{stats['cohen_kappa']} (n={stats['n_paired']})"
            )
    print(f"Merged {result['rows_written']} rows to {result['merged_csv']}")
    if result["disagreements_csv"]:
        print(
            f"{result['disagreements']} disagreements written to "
            f"{result['disagreements_csv']}"
        )


if __name__ == "__main__":
    main()
