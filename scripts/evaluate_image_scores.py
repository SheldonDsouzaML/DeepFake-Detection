#!/usr/bin/env python3
"""Evaluate frozen binary image-detector scores from a CSV file."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from backend.app.services.evaluation import evaluate_binary_scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path, help="CSV with sample_id,label,score columns")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--calibration-bins", type=int, default=10)
    args = parser.parse_args()

    try:
        with args.csv_file.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            required = {"sample_id", "label", "score"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}")
            rows = list(reader)
        sample_ids = [row["sample_id"].strip() for row in rows]
        if any(not value for value in sample_ids) or len(set(sample_ids)) != len(sample_ids):
            raise ValueError("sample_id values must be non-empty and unique.")
        labels = [int(row["label"]) for row in rows]
        scores = [float(row["score"]) for row in rows]
        report = evaluate_binary_scores(
            labels, scores, threshold=args.threshold, calibration_bins=args.calibration_bins
        )
    except (OSError, ValueError, TypeError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
