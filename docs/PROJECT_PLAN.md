# DeepTrace AI — Project Plan

## Research objective

Evaluate whether complementary image-level and video-level signals can help identify AI-generated or manipulated media, including media from sources not represented during training.

## Scope and task definitions

Keep these tasks distinct and report them separately:

1. **Synthetic image detection:** real photograph vs AI-generated image.
2. **Image manipulation detection:** manipulated/spliced/face-edited image vs original.
3. **Video face manipulation detection:** manipulated face video vs authentic video.
4. **Video-level aggregation:** aggregate frame predictions while accounting for correlated adjacent frames.

Do not claim a single classifier solves all four tasks.

## Proposed modelling sequence

### Image baseline

- Establish a simple pretrained CNN baseline (e.g. EfficientNet-B0).
- Train with source-aware splits and balanced sampling.
- Compare image-space and frequency-aware features only as controlled experiments.
- Consider localisation as a separate task; binary classification does not provide a valid manipulation mask.

### Video baseline

- Use a frame-level face-manipulation detector (XceptionNet is a reproducible baseline).
- Sample a fixed number of frames per video.
- Aggregate logits or calibrated probabilities with a documented policy (mean/median/trimmed mean).
- Evaluate the video as the unit of prediction.
- Add temporal modelling only after the frame baseline is reliable.

## Evaluation protocol

- Split by source video and, where applicable, identity.
- Prevent frames from the same source video appearing across train/validation/test.
- Keep a held-out dataset for cross-dataset generalisation.
- Report AUROC, average precision, F1, precision, recall, specificity, false-positive rate and calibration.
- For video, report video-level metrics and frame sampling details.
- Include performance by compression, resolution and content category.
- Save random seeds, config, package versions and checkpoint hashes.

## Milestones

1. Data acquisition and licence review.
2. Dataset manifest and leakage-safe split generator.
3. Image baseline, training and evaluation scripts.
4. Video face extraction and baseline.
5. Unified inference interface.
6. API and frontend integration.
7. Robustness evaluation, model card and demo.

## Hardware-aware implementation

Start with 224x224 crops, small batches, mixed precision when supported, and pretrained backbones. Do not load entire videos or datasets into memory. Store datasets outside Git and train from manifests. Use cloud GPU only when local memory or training time becomes a real blocker.

## Product safety

The application should say "potentially manipulated" or "inconclusive", not "fake" as an absolute truth. Avoid identifying people. Do not use output as the sole basis for moderation, legal, employment or other high-impact decisions.
