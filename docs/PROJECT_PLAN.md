# DeepTrace AI project plan

## Research objective
Evaluate image-level and video-level signals for identifying AI-generated or manipulated media, including sources absent during training.

## Distinct tasks
1. Synthetic image detection: photograph vs AI-generated image.
2. Image manipulation detection: splicing, editing and face manipulation.
3. Video face manipulation detection.
4. Video-level aggregation of correlated frame evidence.

Do not claim one binary classifier solves all tasks.

## Modelling sequence
- Image: establish a pretrained EfficientNet-B0 baseline; compare alternatives as controlled experiments.
- Video: begin with frame-level XceptionNet; aggregate scores at video level.
- Add temporal modelling only after the frame baseline is reliable.
- Treat localisation as a separate supervised task; classification alone cannot yield a valid manipulation mask.

## Evaluation
Split by source video and identity before frame extraction. Report AUROC, average precision, precision, recall, F1, specificity, false-positive rate and calibration. Keep an independent cross-dataset test. Report compression, resolution, content coverage, inference latency, seeds, configs and checkpoint hashes.

## Hardware-aware approach
Start with 224x224 crops, pretrained backbones, small batches and mixed precision where supported. Stream video frames. Keep datasets outside Git.

## Responsible use
Say "potentially manipulated" or "inconclusive", not absolute truth. Do not identify people or use the result as the sole basis for consequential decisions.
