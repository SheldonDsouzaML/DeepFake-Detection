# Streaming a Hugging Face dataset into Detectra

DeepTrace can evaluate a compatible Hugging Face image-classification dataset
without downloading its full contents to local disk. The evaluator uses
Hugging Face Datasets streaming and passes each decoded image directly to the
Detectra ONNX model.

## Install

```bash
pip install ".[onnx,huggingface]"
```

## Inspect the dataset schema first

```bash
python scripts/evaluate_detectra_hf.py \
  --dataset-id jzousz/GenImage \
  --split test \
  --inspect-only
```

This prints the split's column names and feature types without loading images
or requiring a model file. If the dataset cannot be opened in streaming mode,
or if its columns are not image/label fields, stop and inspect the repository
layout rather than assuming that the archive files are directly streamable.

## Run a capped, exploratory evaluation

```bash
python scripts/evaluate_detectra_hf.py \
  --dataset-id jzousz/GenImage \
  --split test \
  --image-column image \
  --label-column label \
  --model models/detectra-v3.onnx \
  --max-per-class 100 \
  --output reports/genimage-stream-smoke.json
```

The default cap is 100 samples per class. Use `--max-per-class 0` only when
you intentionally want to stream the complete split. Streaming avoids
persisting the complete image collection, but images still transfer over the
network and may use temporary/cache storage managed by Hugging Face Datasets.
A finite shuffle buffer provides approximate mixing, not a global shuffle.

Accepted class names are `real`, `authentic`, `genuine`, `nature` for
authentic images and `fake`, `ai`, `ai_generated`, `synthetic` for
AI-generated images. Integer labels are accepted only when the dataset exposes
a ClassLabel feature with corresponding names. Unknown labels fail closed.

## Evaluation integrity

- The selected split must be an untouched test split. Do not tune the threshold
  on it; use a separate validation split for threshold selection.
- A capped run is an exploratory sample, not a publishable full-test benchmark.
- The evaluator records the dataset ID, split, cap, shuffle buffer and seed.
- It cannot establish source-group separation unless source identifiers are
  available and checked. Do not claim leakage-free evaluation based solely on
  a dataset's split name.
- Results apply only to this dataset/split and this AI-generated-image task.
  They do not establish face-swap or video deepfake detection performance.

## Important note about jzousz/GenImage

The Hugging Face repository currently shows a 679 GB repository with generator
directories containing large multipart ZIP archives, and its Dataset Viewer
reports a row-processing error. The presence of a Dataset Viewer tab does not
prove that the raw archive repository is compatible with `load_dataset(...,
streaming=True)`. Run the inspect-only command first. If it fails or reports
no decoded image/label columns, this particular mirror needs an archive-aware
access route or a different compatible dataset representation; do not download
the entire repository as a workaround.

The mirror is not the original GenImage publisher. Check the original dataset's
licence and usage restrictions before using any copy, especially for commercial
work.
