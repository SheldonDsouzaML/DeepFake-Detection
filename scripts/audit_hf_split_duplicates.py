from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit MD5 duplicates across full and tiny Hugging Face dataset splits."
    )
    parser.add_argument("--dataset-id", default="naatee/genimage-subset-9")
    parser.add_argument(
        "--configs",
        default="default,tiny",
        help="Comma-separated configs; 'default' selects the full dataset config.",
    )
    parser.add_argument("--revision", default="435d4ba")
    parser.add_argument("--splits", default="train,validation,test")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/genimage-split-duplicate-audit.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        from datasets import load_dataset

        split_names = [item.strip() for item in args.splits.split(",") if item.strip()]
        config_names = [item.strip() for item in args.configs.split(",") if item.strip()]
        if len(split_names) < 2 or len(set(split_names)) != len(split_names):
            raise ValueError("--splits must contain at least two unique split names.")
        if not config_names or len(set(config_names)) != len(config_names):
            raise ValueError("--configs must contain unique config names.")

        md5_splits: dict[str, set[str]] = defaultdict(set)
        md5_paths: dict[str, set[str]] = defaultdict(set)
        per_split_rows: Counter[str] = Counter()
        per_split_unique: Counter[str] = Counter()
        per_split_duplicate_rows: Counter[str] = Counter()

        for config_name in config_names:
            for split in split_names:
                dataset = load_dataset(
                    args.dataset_id,
                    name=None if config_name == "default" else config_name,
                    split=split,
                    streaming=True,
                    revision=args.revision,
                )
                split_key = f"{config_name}:{split}"
                required = {"md5", "image_path"}
                missing = required - set(dataset.features)
                if missing:
                    raise ValueError(
                        f"Split {split_key!r} is missing metadata columns: {sorted(missing)}"
                    )
                metadata = dataset.select_columns(["md5", "image_path"])
                seen_here: set[str] = set()
                for row in metadata:
                    digest = str(row["md5"]).strip().casefold()
                    if not digest:
                        continue
                    path = str(row.get("image_path", ""))
                    per_split_rows[split_key] += 1
                    md5_splits[digest].add(split_key)
                    if path:
                        md5_paths[digest].add(path)
                    if digest in seen_here:
                        per_split_duplicate_rows[split_key] += 1
                    else:
                        seen_here.add(digest)
                        per_split_unique[split_key] += 1
                print(
                    f"Completed metadata scan for {split_key}: "
                    f"{per_split_rows[split_key]} rows, "
                    f"{per_split_duplicate_rows[split_key]} repeated MD5 rows within split.",
                    flush=True,
                )

        cross_split = {
            digest: sorted(splits)
            for digest, splits in md5_splits.items()
            if len(splits) > 1
        }
        pair_counts: Counter[str] = Counter()
        for splits in cross_split.values():
            for index, left in enumerate(splits):
                for right in splits[index + 1 :]:
                    pair_counts[f"{left}__{right}"] += 1

        payload: dict[str, Any] = {
            "dataset_id": args.dataset_id,
            "dataset_configs": config_names,
            "dataset_revision": args.revision,
            "hash_algorithm": "MD5 as supplied by dataset metadata (byte-identical file check)",
            "metadata_only": True,
            "split_rows": dict(per_split_rows),
            "split_unique_md5": dict(per_split_unique),
            "within_split_duplicate_rows": dict(per_split_duplicate_rows),
            "unique_md5_across_all_splits": len(md5_splits),
            "cross_split_duplicate_hash_count": len(cross_split),
            "cross_split_duplicate_counts_by_pair": dict(sorted(pair_counts.items())),
            "cross_split_duplicates_sample": [
                {
                    "md5": digest,
                    "splits": splits,
                    "image_paths": sorted(md5_paths[digest])[:10],
                }
                for digest, splits in list(sorted(cross_split.items()))[:100]
            ],
            "limitations": [
                "This audit checks exact-file MD5 duplicates only; it does not detect resized, recompressed, cropped, or otherwise transformed near-duplicates.",
                "The dataset publisher's split and metadata claims are not independently certified by this script.",
                "MD5 is used as supplied by the dataset metadata; it is not a cryptographic provenance guarantee.",
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "split_rows": payload["split_rows"],
                    "within_split_duplicate_rows": payload["within_split_duplicate_rows"],
                    "cross_split_duplicate_hash_count": payload["cross_split_duplicate_hash_count"],
                    "cross_split_duplicate_counts_by_pair": payload["cross_split_duplicate_counts_by_pair"],
                    "output": str(args.output),
                },
                indent=2,
            )
        )
        return 0
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"Split duplicate audit failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
