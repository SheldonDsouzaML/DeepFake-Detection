# Independent image-detector evaluation

This evaluation utility calculates metrics from **frozen predictions on a held-out
manifest**. It does not train a model, download data, select a threshold, or
establish that a checkpoint is suitable for deployment.

## Input format

Create a CSV with one row per independent test sample:

| Column | Meaning |
| --- | --- |
| `sample_id` | Unique stable sample identifier |
| `label` | `0` = authentic/real; `1` = manipulated/synthetic |
| `score` | Model score for class 1, in [0, 1] |

The score must be the same positive-class score for every row. Do not mix
logits, class-0 probabilities and class-1 probabilities. Convert model outputs
to a consistent class-1 score before writing the CSV. Keep source dataset,
source identity/video, generator, and split metadata in your research manifest;
do not discard provenance when preparing the held-out set.

## Run

From the repository root, with the project environment activated:

```bash
python scripts/evaluate_image_scores.py path/to/held_out_scores.csv
python scripts/evaluate_image_scores.py path/to/held_out_scores.csv --threshold 0.6 --calibration-bins 15
```

The command prints machine-readable JSON and exits with code 2 for malformed
input. Metrics include ROC-AUC, average precision, accuracy, balanced accuracy,
precision, recall, F1, false-positive rate, Brier score and expected
calibration error.

## Interpretation and research safeguards

- Select the operating threshold on validation data only; do not tune it on
  the final test set.
- Report the positive-class definition and threshold alongside thresholded
  metrics.
- Keep all derivatives of a source image, source video or identity in one
  split. Use the source-group split tooling in
  [DATASET_SETUP.md](DATASET_SETUP.md).
- Evaluate across datasets and generator families. A random within-dataset
  split alone is not evidence of generalisation.
- Aggregate correlated video frames at source-video level for video claims;
  this utility treats each CSV row as one independent observation.
- ECE depends on the selected bin count. Report the bin count and inspect
  reliability diagrams before claiming calibration.
- Metrics are only as trustworthy as the labels, sampling, and provenance.
  Do not publish results until the held-out predictions and dataset protocol
  have been independently reviewed.

This tool creates an evaluation report, not an accuracy claim for DeepTrace AI.
