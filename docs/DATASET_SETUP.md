# Dataset setup

Do not upload datasets to GitHub. Distribution may be restricted and media may contain personal data.

Suggested sequence:
1. FaceForensics++ for an initial video face-manipulation baseline; follow access terms.
2. GenImage for AI-generated image detection.
3. DFDC or Celeb-DF for independent video evaluation.

Local layout:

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

Image manifest fields: sample_id,path,label,source_dataset,source_id,split,width,height.

Video manifest fields: sample_id,path,label,source_dataset,source_video_id,identity_id,split,duration_seconds.

Split by source video and identity before extracting frames. All frames from one video must remain in one split. Record dataset version, source, licence, label definitions and acquisition date.
