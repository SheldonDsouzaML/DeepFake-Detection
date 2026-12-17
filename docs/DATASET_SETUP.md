# Dataset setup

Do not upload datasets to this repository. Dataset distribution may be restricted and media can contain personal data.

## Recommended initial sequence

1. Start with a small subset of FaceForensics++ for the video face-manipulation baseline, after accepting and following its access terms.
2. Use GenImage for the AI-generated image detection task.
3. Add DFDC or Celeb-DF for independent video evaluation after the first baseline works.
4. Record dataset version, source URL, licence/terms, checksum and acquisition date in your experiment notes.

## Local layout

Create this layout on your machine:

```text
data/
  raw/
    genimage/
    faceforensics/
    dfdc/
  processed/
    images/
    video_frames/
  manifests/
    image_manifest.csv
    video_manifest.csv
    splits/
```

The `data/` folder is ignored by Git.

## Manifest fields

Image manifest: `sample_id,path,label,source_dataset,source_id,split,width,height`

Video manifest: `sample_id,path,label,source_dataset,source_video_id,identity_id,split,duration_seconds`

Use labels consistently and document what "real" and "fake" mean for each dataset. Never mix dataset-specific labels without checking their definitions.

## Leakage prevention

Split by original video/source and identity before extracting frames. All frames derived from one source video must remain in a single split. Do not create a random frame-level split.
