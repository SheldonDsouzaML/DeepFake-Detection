# Dataset setup

Do not upload datasets to GitHub. Distribution may be restricted and media may contain personal data.

## Suggested sequence

1. GenImage for AI-generated image detection; review its terms and label definitions.
2. FaceForensics++ for an initial video face-manipulation baseline; follow access terms.
3. DFDC or Celeb-DF for independent video evaluation.

## Local layout

```text
data/
  raw/genimage/
  raw/faceforensics/
  raw/dfdc/
  processed/images/
  processed/video_frames/
  manifests/image_manifest.csv
  manifests/video_manifest.csv
  manifests/splits/
```

## Image manifest

Required CSV columns:

```csv
sample_id,path,label,source_dataset,source_id
img-0001,raw/genimage/real/0001.jpg,real,genimage,source-0001
img-0002,raw/genimage/fake/0002.jpg,fake,genimage,source-0002
```

- `sample_id`: unique media sample identifier.
- `path`: path to the media file, relative to the repository root or an absolute local path.
- `label`: documented class label, for example `real` or `fake`.
- `source_dataset`: dataset name/version identifier.
- `source_id`: source image, source video, identity, or generation-source group. All related crops/frames/derivatives must share this value.

## Generate leakage-safe splits

Run from the repository root:

```bash
python scripts/prepare_image_splits.py \
  --input data/manifests/image_manifest.csv \
  --output data/manifests/splits/image_manifest.csv \
  --seed 42
```

The tool stratifies by class at the source-group level, assigning all samples from one source group to exactly one split. It refuses to split a class with fewer than three independent source groups. Inspect the output before training and keep a separate dataset-level holdout for cross-dataset evaluation.

## Video manifest

Recommended video fields:

```text
sample_id,path,label,source_dataset,source_video_id,identity_id,split,duration_seconds
```

Split by source video and identity before extracting frames. All frames from one video must remain in one split. For identity-sensitive datasets, no identity may cross train/validation/test. The current generic manifest validator enforces `source_id` grouping; video pipelines must set it to the strongest relevant grouping key (for example identity or source video group).

Record dataset version, source, licence, label definitions and acquisition date. Never commit datasets, user uploads, access tokens, or model checkpoints.
