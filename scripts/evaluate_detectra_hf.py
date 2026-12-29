from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from backend.app.services.evaluation import evaluate_binary_scores
from backend.app.services.onnx_detector import MODEL_ID, MODEL_REVISION, preprocess_image

LABELS = {
    "real": 0,
    "authentic": 0,
    "genuine": 0,
    "nature": 0,
    "natural": 0,
    "fake": 1,
    "ai": 1,
    "ai_generated": 1,
    "synthetic": 1,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream a Hugging Face image dataset into Detectra without downloading it all."
    )
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--dataset-revision", default="435d4ba", help="Pinned Hugging Face dataset revision.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--generator-column", default="generator")
    parser.add_argument(
        "--integer-label-map",
        default=None,
        help="Explicit mapping for integer labels, e.g. 0=real,1=fake.",
    )
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/detectra-hf-report.json"))
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument(
        "--threshold-sweep",
        action="store_true",
        help="Evaluate candidate thresholds on validation only; never use this option on test.",
    )
    parser.add_argument(
        "--thresholds",
        default="0.10,0.20,0.30,0.40,0.50,0.60,0.65,0.70,0.80,0.90",
        help="Comma-separated candidate thresholds for --threshold-sweep.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=100,
        help="Maximum streamed examples per class; 0 evaluates the complete split.",
    )
    parser.add_argument("--shuffle-buffer", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inspect-only", action="store_true")
    return parser.parse_args()


def parse_integer_label_map(value: str | None) -> dict[int, int]:
    if value is None:
        return {}
    mapping: dict[int, int] = {}
    for item in value.split(","):
        try:
            raw_label, semantic_label = item.split("=", maxsplit=1)
            numeric_label = int(raw_label.strip())
        except ValueError as exc:
            raise ValueError(
                "--integer-label-map must look like 0=real,1=fake."
            ) from exc
        normalized = semantic_label.strip().casefold().replace("-", "_").replace(" ", "_")
        if normalized not in LABELS:
            raise ValueError(f"Unsupported mapped class name: {semantic_label!r}.")
        if numeric_label in mapping:
            raise ValueError(f"Duplicate integer label mapping: {numeric_label}.")
        mapping[numeric_label] = LABELS[normalized]
    if set(mapping.values()) != {0, 1}:
        raise ValueError("Integer label mapping must explicitly include both authentic and AI classes.")
    return mapping


def resolve_label(value: Any, feature: Any, integer_map: dict[int, int] | None = None) -> int:
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        names = getattr(feature, "names", None)
        if names is not None and 0 <= value < len(names):
            value = names[int(value)]
        elif integer_map and int(value) in integer_map:
            return integer_map[int(value)]
        else:
            raise ValueError(
                f"Integer label {value!r} cannot be mapped. Supply --integer-label-map "
                "or use a ClassLabel feature with class names."
            )
    normalized = str(value).strip().casefold().replace("-", "_").replace(" ", "_")
    if normalized not in LABELS:
        raise ValueError(
            f"Unsupported dataset label {value!r}. Expected real/nature or fake/ai."
        )
    return LABELS[normalized]


def as_pil_image(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.copy()
    if isinstance(value, dict):
        image = value.get("image")
        if isinstance(image, Image.Image):
            return image.copy()
        raw = value.get("bytes")
        if raw:
            import io

            with Image.open(io.BytesIO(raw)) as decoded:
                return decoded.copy()
        path = value.get("path")
        if path:
            with Image.open(path) as decoded:
                return decoded.copy()
    raise ValueError(
        "The selected image column did not decode to a PIL image. "
        "Use a Hugging Face image feature backed by Parquet/WebDataset rather than raw archive files."
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stream_examples(
    dataset: Any,
    image_column: str,
    label_column: str,
    generator_column: str,
    integer_map: dict[int, int],
    max_per_class: int,
    shuffle_buffer: int,
    seed: int,
) -> Iterator[tuple[Image.Image, int, str, dict[str, Any]]]:
    features = dataset.features
    if image_column not in features or label_column not in features:
        raise ValueError(
            f"Dataset columns are {list(features)}; requested image={image_column!r}, "
            f"label={label_column!r}. Set --image-column/--label-column to match."
        )
    label_feature = features[label_column]
    has_generator = generator_column in features
    stream = dataset
    if shuffle_buffer > 1:
        stream = stream.shuffle(seed=seed, buffer_size=shuffle_buffer)

    counts: Counter[int] = Counter()
    for row in stream:
        label = resolve_label(row[label_column], label_feature, integer_map)
        if max_per_class and counts[label] >= max_per_class:
            if counts[0] >= max_per_class and counts[1] >= max_per_class:
                break
            continue
        image = as_pil_image(row[image_column])
        generator = str(row.get(generator_column, "unknown")) if has_generator else "unknown"
        counts[label] += 1
        metadata = {key: row.get(key) for key in ("format", "width", "height", "family", "jpeg_qf", "md5", "image_path") if key in row}
        yield image, label, generator, metadata
        if max_per_class and counts[0] >= max_per_class and counts[1] >= max_per_class:
            break


def main() -> int:
    args = parse_args()
    try:
        if not 0 <= args.threshold <= 1:
            raise ValueError("--threshold must be between 0 and 1.")
        if args.threshold_sweep and args.split.casefold() not in {"validation", "valid", "val"}:
            raise ValueError("--threshold-sweep is restricted to the validation split; never tune on test.")
        thresholds = sorted({float(item.strip()) for item in args.thresholds.split(",") if item.strip()})
        if args.threshold_sweep and (not thresholds or any(not 0 <= item <= 1 for item in thresholds)):
            raise ValueError("--thresholds must contain comma-separated values between 0 and 1.")
        if args.max_per_class < 0:
            raise ValueError("--max-per-class cannot be negative.")
        if args.shuffle_buffer < 1:
            raise ValueError("--shuffle-buffer must be at least 1.")
        integer_map = parse_integer_label_map(args.integer_label_map)

        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                'Could not import Hugging Face Datasets. Confirm the [huggingface] extra is installed. '
                f'Underlying import error: {exc}'
            ) from exc

        dataset = load_dataset(
            args.dataset_id,
            name=args.config,
            split=args.split,
            streaming=True,
            revision=args.dataset_revision,
        )
        features = dataset.features
        print(json.dumps({
            "dataset_id": args.dataset_id,
            "config": args.config,
            "split": args.split,
            "columns": list(features),
            "features": {key: str(value) for key, value in features.items()},
            "streaming": True,
        }, indent=2))
        if args.inspect_only:
            return 0

        if args.model is None or not args.model.is_file():
            raise FileNotFoundError("--model must point to an existing Detectra ONNX file.")
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(args.model), providers=["CPUExecutionProvider"]
        )
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if (
            len(inputs) != 1
            or len(outputs) != 1
            or inputs[0].name != "pixel_values"
            or outputs[0].name != "logit"
        ):
            raise ValueError("Unexpected ONNX signature; expected pixel_values -> logit.")

        labels: list[int] = []
        scores: list[float] = []
        generator_counts: Counter[str] = Counter()
        generators: list[str] = []
        format_counts: Counter[str] = Counter()
        resolution_counts: Counter[str] = Counter()
        for image, label, generator, metadata in stream_examples(
            dataset,
            args.image_column,
            args.label_column,
            args.generator_column,
            integer_map,
            args.max_per_class,
            args.shuffle_buffer,
            args.seed,
        ):
            image = ImageOps.exif_transpose(image.convert("RGB"))
            tensor = preprocess_image(image)
            raw = np.asarray(
                session.run(["logit"], {"pixel_values": tensor})[0],
                dtype=np.float32,
            ).reshape(-1)
            if raw.size != 1 or not np.isfinite(raw[0]):
                raise ValueError("Detectra returned an invalid logit.")
            score = float(1.0 / (1.0 + np.exp(-np.clip(float(raw[0]), -80.0, 80.0))))
            labels.append(label)
            scores.append(score)
            generators.append(generator)
            generator_counts[f"{generator}:{'ai_generated' if label else 'authentic'}"] += 1
            image_format = str(metadata.get("format") or "unknown").upper()
            format_counts[f"{image_format}:{'ai_generated' if label else 'authentic'}"] += 1
            width, height = metadata.get("width"), metadata.get("height")
            if isinstance(width, (int, np.integer)) and isinstance(height, (int, np.integer)):
                longest_edge = max(int(width), int(height))
                if longest_edge < 256:
                    resolution_bin = "<256"
                elif longest_edge < 512:
                    resolution_bin = "256-511"
                elif longest_edge < 1024:
                    resolution_bin = "512-1023"
                else:
                    resolution_bin = ">=1024"
            else:
                resolution_bin = "unknown"
            resolution_counts[f"{resolution_bin}:{'ai_generated' if label else 'authentic'}"] += 1

        report = evaluate_binary_scores(labels, scores, threshold=args.threshold)
        per_generator_metrics = {}
        for generator in sorted({name for name, label in zip(generators, labels) if label == 1}):
            group_labels = [
                label for label, source in zip(labels, generators)
                if label == 0 or (label == 1 and source == generator)
            ]
            group_scores = [
                score for label, source, score in zip(labels, generators, scores)
                if label == 0 or (label == 1 and source == generator)
            ]
            per_generator_metrics[generator] = evaluate_binary_scores(
                group_labels, group_scores, threshold=args.threshold
            ).to_dict()
        threshold_sweep = []
        selected_threshold = None
        if args.threshold_sweep:
            for candidate in thresholds:
                candidate_report = evaluate_binary_scores(labels, scores, threshold=candidate)
                threshold_sweep.append(candidate_report.to_dict())
            # Prefer balanced accuracy, then lower false-positive rate, then higher precision.
            best = max(
                threshold_sweep,
                key=lambda item: (item["balanced_accuracy"], -item["false_positive_rate"], item["precision"]),
            )
            selected_threshold = best["threshold"]

        payload = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "model_sha256": sha256_file(args.model),
            "dataset_id": args.dataset_id,
            "dataset_config": args.config,
            "dataset_revision": args.dataset_revision,
            "split": args.split,
            "streaming": True,
            "sample_count": report.sample_count,
            "class_counts": {
                "authentic": report.negative_count,
                "ai_generated": report.positive_count,
            },
            "generator_class_counts": dict(sorted(generator_counts.items())),
            "per_generator_metrics_vs_shared_authentic_pool": per_generator_metrics,
            "format_class_counts": dict(sorted(format_counts.items())),
            "resolution_class_counts": dict(sorted(resolution_counts.items())),
            "max_per_class": args.max_per_class,
            "shuffle_buffer": args.shuffle_buffer,
            "seed": args.seed,
            "threshold": args.threshold,
            "score_semantics": "sigmoid(logit): AI-generated model score; not calibrated",
            "metrics": report.to_dict(),
            "threshold_sweep": threshold_sweep if args.threshold_sweep else None,
            "validation_selected_threshold": selected_threshold,
            "threshold_selection_rule": (
                "max balanced accuracy, then min false-positive rate, then max precision; validation only"
                if args.threshold_sweep else None
            ),
            "limitations": [
                "This report evaluates only the selected remote split.",
                "A capped run is a sampled benchmark, not a full-split result.",
                "Streaming shuffle uses a finite buffer and is not a global random permutation.",
                "Source-group leakage cannot be ruled out unless source identifiers are audited across splits.",
                "Dataset-specific format, compression and resolution biases may affect results; inspect format_class_counts and resolution_class_counts.",
                "Per-generator metrics compare each generated-image subset against the shared authentic pool and are dataset-specific.",
                "Threshold selection must use validation data, not the test split.",
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "sample_count": report.sample_count,
            "metrics": report.to_dict(),
            "threshold_sweep": threshold_sweep,
            "validation_selected_threshold": selected_threshold,
        }, indent=2))
        return 0
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"Hugging Face Detectra evaluation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
