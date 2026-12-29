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


## Full benchmark and split-integrity audit

The full configuration is approximately 192,000 images (19,200 validation and
57,600 test according to the dataset card). Pin the dataset revision so later
dataset updates cannot silently change the benchmark. The evaluator reports
per-generator metrics against the shared authentic pool, plus format and
resolution class counts. These subgroup results are descriptive of this
dataset, not evidence of generalisation to every source.

First audit exact-file MD5 overlap across the full and tiny configurations.
The audit projects only metadata columns and does not decode image bytes:

```bash
python scripts/audit_hf_split_duplicates.py \
  --dataset-id naatee/genimage-subset-9 \
  --configs default,tiny \
  --revision 435d4ba \
  --output reports/genimage-split-duplicate-audit.json
```

This identifies whether earlier tiny-config samples overlap the full
validation/test splits. It checks exact-byte MD5 duplicates only, not
near-duplicates created by resizing, cropping, or recompression.

Run the complete validation split and sweep a fine threshold grid:

```bash
THRESHOLDS=$(python -c 'print(",".join(f"{i/100:.2f}" for i in range(1, 100)))')
python scripts/evaluate_detectra_hf.py \
  --dataset-id naatee/genimage-subset-9 \
  --dataset-revision 435d4ba \
  --split validation \
  --integer-label-map 0=real,1=fake \
  --model models/detectra-v3.onnx \
  --max-per-class 0 \
  --shuffle-buffer 1000 \
  --threshold-sweep \
  --thresholds "$THRESHOLDS" \
  --output reports/genimage-full-validation.json
```

Review the validation report, choose an operating threshold according to the
required false-positive/recall trade-off, and freeze it before running test.
Do not use the test split to change the threshold.

Only after recording the chosen threshold, run the complete test split once:

```bash
python scripts/evaluate_detectra_hf.py \
  --dataset-id naatee/genimage-subset-9 \
  --dataset-revision 435d4ba \
  --split test \
  --integer-label-map 0=real,1=fake \
  --model models/detectra-v3.onnx \
  --max-per-class 0 \
  --shuffle-buffer 1000 \
  --threshold 0.65 \
  --output reports/genimage-full-test.json
```

Replace 0.65 only with the threshold frozen from the full validation report.
The earlier tiny test run means the full test must not be described as
strictly untouched if the duplicate audit finds overlap. The full dataset is
large and CPU inference may take many hours; ensure stable power, network, and
disk space before starting. Streaming avoids a full local image copy but still
transfers the evaluated image data.

The dataset card reports an important confound: authentic examples are JPEG
while generated examples are PNG. A high score on this benchmark can partly
reflect file-format or compression cues. Report this limitation prominently
and do not treat this dataset alone as proof of robust real-world detection.
