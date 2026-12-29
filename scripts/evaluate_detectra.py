from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from backend.app.services.dataset_manifest import (
    ManifestValidationError,
    read_manifest,
    validate_manifest,
)
from backend.app.services.evaluation import evaluate_binary_scores
from backend.app.services.onnx_detector import MODEL_ID, MODEL_REVISION, preprocess_image


LABELS = {
    "real": 0,
    "authentic": 0,
    "genuine": 0,
    "fake": 1,
    "ai_generated": 1,
    "synthetic": 1,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Detectra ONNX on a leakage-safe held-out test manifest."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Optional smoke-test limit; 0 uses all rows.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    try:
        if not 0 <= args.threshold <= 1:
            raise ValueError("--threshold must be between 0 and 1.")
        if args.limit < 0:
            raise ValueError("--limit cannot be negative.")
        rows = read_manifest(args.manifest)
        validate_manifest(rows, require_splits=True)
        rows = [row for row in rows if row["split"] == "test"]
        if args.limit:
            rows = rows[: args.limit]
        if not rows:
            raise ValueError("The manifest has no test samples.")

        labels: list[int] = []
        scores: list[float] = []
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(args.model),
            providers=["CPUExecutionProvider"],
        )
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Unexpected ONNX signature; expected one input and one output.")
        if inputs[0].name != "pixel_values" or outputs[0].name != "logit":
            raise ValueError("Unexpected ONNX input/output names.")

        root = Path.cwd()
        for row in rows:
            label = row["label"].strip().casefold()
            if label not in LABELS:
                raise ValueError(
                f"Unsupported label {row['label']!r} for sample {row['sample_id']}."
            )
            image_path = Path(row["path"])
            if not image_path.is_absolute():
                image_path = root / image_path
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing image for {row['sample_id']}: {image_path}")
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source)
                tensor = preprocess_image(image)
            raw = np.asarray(
                session.run(["logit"], {"pixel_values": tensor})[0],
                dtype=np.float32,
            ).reshape(-1)
            if raw.size != 1 or not np.isfinite(raw[0]):
                raise ValueError(f"Invalid model output for sample {row['sample_id']}.")
            score = float(1.0 / (1.0 + np.exp(-np.clip(float(raw[0]), -80.0, 80.0))))
            labels.append(LABELS[label])
            scores.append(score)

        report = evaluate_binary_scores(labels, scores, threshold=args.threshold)
        payload = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "model_sha256": sha256_file(args.model),
            "manifest": str(args.manifest),
            "split": "test",
            "sample_count": report.sample_count,
            "threshold": args.threshold,
            "score_semantics": "sigmoid(logit): model score for AI-generated class; not calibrated",
            "metrics": report.to_dict(),
            "limitations": [
                "Metrics describe only this supplied test manifest.",
                "A smoke-test --limit is not a publishable evaluation.",
                "Cross-dataset and generator-held-out evaluation should be reported separately.",
                "Threshold selection belongs on validation data, not this test split.",
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {"sample_count": report.sample_count, "metrics": report.to_dict()},
                indent=2,
            )
        )
        return 0
    except (OSError, ValueError, ImportError, ManifestValidationError) as exc:
        print(f"Detectra evaluation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
