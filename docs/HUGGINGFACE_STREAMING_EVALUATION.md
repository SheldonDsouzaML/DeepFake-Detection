# Streaming a Hugging Face dataset into Detectra

DeepTrace can evaluate compatible Hugging Face image datasets without
persisting the full image collection locally. The evaluator streams decoded
images into the pinned Detectra ONNX model and records metrics and sampling
metadata.

## Recommended GenImage-compatible source

The original `jzousz/GenImage` mirror contains large multipart ZIP archives
rather than directly streamable image records. Its Dataset Viewer reports a
row-processing error. Do not use it with this evaluator as if it were a normal
Parquet image dataset.

A better fit is
[`naatee/genimage-subset-9`](https://huggingface.co/datasets/naatee/genimage-subset-9).
Its dataset card describes a Parquet-backed subset with image bytes, binary
labels, generator names, source paths, MD5 hashes and frozen train/validation/
test splits. It documents approximately 192,000 images and a 46.8 GB total
repository, plus a `tiny` config intended for pipeline smoke tests. The
dataset card states that its split is frozen and that validation is for
threshold calibration while test is held out. This is a third-party subset,
not the original dataset authors' official release.

The dataset inherits CC BY-NC-SA 4.0 restrictions. Review the licence before
use, particularly for commercial deployment, and cite the original GenImage
paper and the subset repository as required by their terms.

## Install

```bash
pip install ".[onnx,huggingface]"
```

## Inspect the schema (no image inference)

```bash
python scripts/evaluate_detectra_hf.py \
  --dataset-id naatee/genimage-subset-9 \
  --config tiny \
  --split test \
  --inspect-only
```

Inspect the default full configuration with the same command after removing
`--config tiny`. Inspection reads dataset metadata; it does not iterate over
the image stream.

## Run a capped evaluation

```bash
python scripts/evaluate_detectra_hf.py \
  --dataset-id naatee/genimage-subset-9 \
  --config tiny \
  --split test \
  --integer-label-map 0=real,1=fake \
  --model models/detectra-v3.onnx \
  --max-per-class 100 \
  --output reports/genimage-tiny-test-smoke.json
```

The default cap is 100 samples per class. Use `--max-per-class 0` only when
you intentionally want to stream the complete selected split. Streaming
avoids persisting the complete image collection, but the selected image bytes
still transfer over the network and may use temporary/cache storage managed
by Hugging Face Datasets. A finite shuffle buffer provides approximate mixing,
not a global random permutation.

The subset uses integer labels 0=real and 1=fake; specify that mapping
explicitly. For datasets with a ClassLabel feature, class names are read from
the feature automatically. Unknown labels fail closed. Generator-level class
counts are included in the report when a generator column is available.

## Evaluation integrity

- Use `validation` to select/calibrate an operating threshold, then evaluate
  once on the untouched `test` split.
- A capped run is an exploratory sample, not a publishable full-test benchmark.
- The report records dataset ID/config/split, cap, shuffle buffer, seed,
  generator/class counts and exact model hash.
- The dataset card reports known differences in image format, compression and
  resolution between authentic and generated images. These can influence
  detector results and must be disclosed.
- Source-group leakage cannot be ruled out by the evaluator alone. The
  dataset card describes frozen splits and provides MD5/source-path metadata;
  a separate cross-split duplicate audit is still required before making a
  strict leakage-free claim.
- Results apply only to AI-generated image classification. They do not
  establish face-swap or video deepfake detection performance.


## Validation-only threshold sweep

Use the validation split to compare candidate operating thresholds. The option is
intentionally rejected for test splits so threshold selection cannot silently
leak test information:

```bash
python scripts/evaluate_detectra_hf.py \\
  --dataset-id naatee/genimage-subset-9 \\
  --config tiny \\
  --split validation \\
  --integer-label-map 0=real,1=fake \\
  --model models/detectra-v3.onnx \\
  --max-per-class 100 \\
  --threshold-sweep \\
  --output reports/genimage-tiny-validation-sweep.json
```

The report retains the configured-threshold metrics and adds metrics for each
candidate threshold. The selected validation threshold maximizes balanced
accuracy, then minimizes false-positive rate, then maximizes precision. This
selection is exploratory when using the tiny config and must be frozen before
any later, independent test evaluation. The sigmoid score is not calibrated;
a selected threshold is an operating point, not a probability calibration.
