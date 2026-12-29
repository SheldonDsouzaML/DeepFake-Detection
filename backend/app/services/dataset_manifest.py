from __future__ import annotations

import csv
import random
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

REQUIRED_COLUMNS = {
    "sample_id",
    "path",
    "label",
    "source_dataset",
    "source_id",
}
ALLOWED_SPLITS = {"train", "validation", "test"}


class ManifestValidationError(ValueError):
    """Raised when a dataset manifest is incomplete or leaks source groups."""


def read_manifest(path: str | Path) -> list[dict[str, str]]:
    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - fields
        if missing:
            raise ManifestValidationError(
                f"Manifest is missing required columns: {', '.join(sorted(missing))}."
            )
        return [
            {key: (value or "").strip() for key, value in row.items()}
            for row in reader
        ]


def validate_manifest(
    rows: Iterable[dict[str, str]],
    require_splits: bool = False,
) -> None:
    records = list(rows)
    if not records:
        raise ManifestValidationError("Manifest contains no samples.")

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    group_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    group_labels: dict[tuple[str, str], set[str]] = defaultdict(set)

    for line_number, row in enumerate(records, start=2):
        missing_values = [
            field for field in REQUIRED_COLUMNS if not row.get(field, "").strip()
        ]
        if missing_values:
            raise ManifestValidationError(
                f"Row {line_number} has empty fields: {', '.join(sorted(missing_values))}."
            )

        sample_id = row["sample_id"]
        sample_path = row["path"]
        if sample_id in seen_ids:
            raise ManifestValidationError(f"Duplicate sample_id: {sample_id}.")
        if sample_path in seen_paths:
            raise ManifestValidationError(f"Duplicate sample path: {sample_path}.")
        seen_ids.add(sample_id)
        seen_paths.add(sample_path)

        split = row.get("split", "").strip().lower()
        if require_splits and split not in ALLOWED_SPLITS:
            raise ManifestValidationError(
                f"Row {line_number} has invalid split {split!r}; "
                f"expected one of {', '.join(sorted(ALLOWED_SPLITS))}."
            )
        if split:
            if split not in ALLOWED_SPLITS:
                raise ManifestValidationError(f"Invalid split {split!r} at row {line_number}.")
            group_splits[(row["source_dataset"], row["source_id"])].add(split)
        group_labels[(row["source_dataset"], row["source_id"])].add(row["label"])

    for group, splits in group_splits.items():
        if len(splits) > 1:
            raise ManifestValidationError(
                f"Source group {group[0]}/{group[1]} appears in multiple splits: "
                f"{', '.join(sorted(splits))}."
            )
    for group, labels in group_labels.items():
        if len(labels) > 1:
            raise ManifestValidationError(
                f"Source group {group[0]}/{group[1]} has conflicting labels: "
                f"{', '.join(sorted(labels))}."
            )


def assign_group_splits(
    rows: Iterable[dict[str, str]],
    seed: int = 42,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> list[dict[str, str]]:
    """Assign complete source groups to splits, stratified by group label.

    At least three source groups per class are required to populate all splits.
    """
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1.")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio + validation_ratio must be less than 1.")

    records = [dict(row) for row in rows]
    validate_manifest(records)

    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for row in records:
        group = (row["source_dataset"], row["source_id"])
        if group not in groups[row["label"]]:
            groups[row["label"]].append(group)

    rng = random.Random(seed)
    assignments: dict[tuple[str, str], str] = {}
    for label, label_groups in groups.items():
        if len(label_groups) < 3:
            raise ManifestValidationError(
                f"Class {label!r} has only {len(label_groups)} source groups; "
                "at least 3 are required for train/validation/test splits."
            )
        rng.shuffle(label_groups)
        total = len(label_groups)
        train_count = max(1, int(total * train_ratio))
        validation_count = max(1, int(total * validation_ratio))
        while train_count + validation_count >= total:
            if train_count > validation_count and train_count > 1:
                train_count -= 1
            elif validation_count > 1:
                validation_count -= 1
            else:
                break
        for index, group in enumerate(label_groups):
            if index < train_count:
                split = "train"
            elif index < train_count + validation_count:
                split = "validation"
            else:
                split = "test"
            assignments[group] = split

    output = []
    for row in records:
        row["split"] = assignments[(row["source_dataset"], row["source_id"])]
        output.append(row)
    validate_manifest(output, require_splits=True)
    return output


def write_manifest(rows: Iterable[dict[str, str]], path: str | Path) -> None:
    records = list(rows)
    if not records:
        raise ManifestValidationError("Refusing to write an empty manifest.")
    columns = list(records[0].keys())
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
