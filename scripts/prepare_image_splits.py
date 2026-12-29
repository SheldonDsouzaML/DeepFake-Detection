from __future__ import annotations

import argparse
import sys
from pathlib import Path

from backend.app.services.dataset_manifest import (
    ManifestValidationError,
    assign_group_splits,
    read_manifest,
    validate_manifest,
    write_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate an image CSV manifest and assign deterministic "
            "source-group-aware train/validation/test splits."
        )
    )
    parser.add_argument("--input", required=True, type=Path, help="Input CSV manifest.")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV manifest.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        rows = read_manifest(args.input)
        # Existing split values are intentionally replaced by a fresh deterministic split.
        for row in rows:
            row.pop("split", None)
        validate_manifest(rows)
        output = assign_group_splits(
            rows,
            seed=args.seed,
            train_ratio=args.train_ratio,
            validation_ratio=args.validation_ratio,
        )
        write_manifest(output, args.output)
    except (OSError, ManifestValidationError, ValueError) as exc:
        print(f"Dataset preparation failed: {exc}", file=sys.stderr)
        return 2

    counts: dict[str, int] = {}
    for row in output:
        split = row["split"]
        counts[split] = counts.get(split, 0) + 1
    print(f"Wrote {len(output)} samples to {args.output}")
    print("Sample counts: " + ", ".join(f"{key}={counts.get(key, 0)}" for key in (
        "train", "validation", "test"
    )))
    print("Source groups are kept intact across splits.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
