import pytest

from backend.app.services.dataset_manifest import (
    ManifestValidationError,
    assign_group_splits,
    validate_manifest,
)


def make_rows(groups_per_label=5):
    rows = []
    for label in ("real", "fake"):
        for group_index in range(groups_per_label):
            for frame_index in range(2):
                rows.append(
                    {
                        "sample_id": f"{label}-{group_index}-{frame_index}",
                        "path": f"images/{label}-{group_index}-{frame_index}.jpg",
                        "label": label,
                        "source_dataset": "testset",
                        "source_id": f"{label}-source-{group_index}",
                    }
                )
    return rows


def test_group_split_is_deterministic_and_keeps_sources_intact():
    rows = make_rows()
    first = assign_group_splits(rows, seed=17)
    second = assign_group_splits(rows, seed=17)

    assert [row["split"] for row in first] == [row["split"] for row in second]
    validate_manifest(first, require_splits=True)

    group_assignments = {}
    for row in first:
        key = (row["source_dataset"], row["source_id"])
        group_assignments.setdefault(key, set()).add(row["split"])
    assert all(len(splits) == 1 for splits in group_assignments.values())


def test_manifest_rejects_source_group_leakage():
    rows = make_rows()
    rows[1]["split"] = "test"
    rows[0]["split"] = "train"

    with pytest.raises(ManifestValidationError, match="multiple splits"):
        validate_manifest(rows)


def test_manifest_rejects_duplicate_paths():
    rows = make_rows()
    rows[1]["path"] = rows[0]["path"]

    with pytest.raises(ManifestValidationError, match="Duplicate sample path"):
        validate_manifest(rows)


def test_split_requires_three_source_groups_per_class():
    with pytest.raises(ManifestValidationError, match="at least 3"):
        assign_group_splits(make_rows(groups_per_label=2))


def test_split_rejects_invalid_ratios():
    with pytest.raises(ValueError, match="less than 1"):
        assign_group_splits(make_rows(), train_ratio=0.8, validation_ratio=0.2)
