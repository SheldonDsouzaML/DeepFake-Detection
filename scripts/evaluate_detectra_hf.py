from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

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
    parser.add_argument("--split", default="test")
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/detectra-hf-report.json"))
    parser.add_argument("--threshold", type=float, default=0.65)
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


def resolve_label(value: Any, feature: Any) -> int:
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        names = getattr(feature, "names", None)
        if names is None or value < 0 or value >= len(names):
            raise ValueError(
                f"Integer label {value!r} cannot be mapped: label feature has no valid class names."
            )
        value = names[int(value)]
    normalized = str(value).strip().casefold().replace("-", "_").replace(" ", "_")
    if normalized not in LABELS:
        raise ValueError(
            f"Unsupported dataset label {value!r}. Expected real/nature or fake/ai."
        )
    return LABELS[normalized]


def as_pil_image(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict):
        image = value.get("image")
        if isinstance(image, Image.Image):
            return image
        raw = value.get("bytes")
        if raw:
            import io
            with Image.open(io.BytesIO(raw)) as decoded:\n                return decoded.copy()
        path = value.get("path")
        if path:
            with Image.open(path) as decoded:\n                return decoded.copy()
    raise ValueError(
        "The selected image column did not decode to a PIL image. "
        "This repository may contain archive files rather than a streamable image column."
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stream_examples(dataset: Any, image_column: str, label_column: str,
                    max_per_class: int, shuffle_buffer: int, seed: int
                    ) -> Iterator[tuple[Image.Image, int]]:
    features = dataset.features
    if image_column not in features or label_column not in features:
        raise ValueError(
            f"Dataset columns are {list(features)}; requested image={image_column!r}, "
            f"label={label_column!r}. Set --image-column/--label-column to match."
        )
    label_feature = features[label_column]
    stream = dataset
    if shuffle_buffer > 1:
        stream = stream.shuffle(seed=seed, buffer_size=shuffle_buffer)

    counts: Counter[int] = Counter()
    for row in stream:
        label = resolve_label(row[label_column], label_feature)
        if max_per_class and counts[label] >= max_per_class:
            if counts[0] >= max_per_class and counts[1] >= max_per_class:
                break
            continue
        image = as_pil_image(row[image_column])
        counts[label] += 1
        yield image, label
        if max_per_class and counts[0] >= max_per_class and counts[1] >= max_per_class:
            break


def main() -> int:
    args = parse_args()
    try:
        if not 0 <= args.threshold <= 1:
            raise ValueError("--threshold must be between 0 and 1.")
        if args.max_per_class < 0:
            raise ValueError("--max-per-class cannot be negative.")
        if args.shuffle_buffer < 1:
            raise ValueError("--shuffle-buffer must be at least 1.")

        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                'Install the optional dependency with: pip install ".[huggingface]"'
            ) from exc

        dataset = load_dataset(
            args.dataset_id,
            name=args.config,
            split=args.split,
            streaming=True,
        )
        features = dataset.features
        print(json.dumps({
            "dataset_id": args.dataset_id,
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
        if (len(inputs) != 1 or len(outputs) != 1
                or inputs[0].name != "pixel_values" or outputs[0].name != "logit"):
            raise ValueError("Unexpected ONNX signature; expected pixel_values -> logit.")

        labels: list[int] = []
        scores: list[float] = []
        for image, label in stream_examples(
            dataset, args.image_column, args.label_column,
            args.max_per_class, args.shuffle_buffer, args.seed,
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

        report = evaluate_binary_scores(labels, scores, threshold=args.threshold)
        payload = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "model_sha256": sha256_file(args.model),
            "dataset_id": args.dataset_id,
            "dataset_config": args.config,
            "split": args.split,
            "streaming": True,
            "sample_count": report.sample_count,
            "class_counts": {"authentic": report.negative_count, "ai_generated": report.positive_count},
            "max_per_class": args.max_per_class,
            "shuffle_buffer": args.shuffle_buffer,
            "seed": args.seed,
            "threshold": args.threshold,
            "score_semantics": "sigmoid(logit): AI-generated model score; not calibrated",
            "metrics": report.to_dict(),
            "limitations": [
                "This is an evaluation of the selected remote split, not a proof of generalisation.",
                "A capped run is a sampled benchmark, not a full-split result.",
                "Streaming shuffle uses a finite buffer and is not a global random permutation.",
                "Source-group leakage cannot be ruled out unless the dataset exposes and validates source identifiers.",
                "Threshold selection must use validation data, not the test split.",
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"sample_count": report.sample_count, "metrics": report.to_dict()}, indent=2))
        return 0
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"Hugging Face Detectra evaluation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
