# Pretrained inference architecture

DeepTrace AI is designed so website visitors do not need local Python, model files,
or a capable GPU. The deployed backend/inference host performs model execution.

## Current implementation

- The API accepts and validates the uploaded image.
- The actual RGB image pixels are passed to the detector.
- The Hugging Face Transformers dependency is optional and imported lazily.
- A configured model is loaded on the first inference request and reused by the
  application process.
- Model loading is disabled by default. An unconfigured server returns
  `model_not_configured` rather than inventing a prediction.
- Class labels must be explicitly mapped. Unknown labels return
  `insufficient_evidence`; the application never guesses their meaning.
- Inference runs in a worker thread so model execution does not block the
  asynchronous request event loop.

## Optional dependencies

Install the inference extra on the machine/container that will host the model:

```bash
pip install ".[inference]"
```

The base API and test environment do not install PyTorch or Transformers.

## Model configuration

Set these variables on the inference host only after reviewing a specific
checkpoint's model card, license, label mapping, input preprocessing, and
independent evaluation:

| Variable | Purpose |
| --- | --- |
| `IMAGE_MODEL_ID` | Hugging Face model repository ID |
| `IMAGE_MODEL_REVISION` | Optional immutable commit/revision |
| `IMAGE_REAL_LABEL` | Exact model output label representing real images |
| `IMAGE_MANIPULATED_LABEL` | Exact model output label representing generated/manipulated images |
| `IMAGE_MIN_SCORE` | Below this raw score, return `uncertain` |
| `IMAGE_DEVICE` | Transformers device index; `-1` means CPU, `0` means first CUDA GPU |

Do not configure a checkpoint until its output labels have been checked against
the model configuration. The current generic image endpoint represents a
binary real-versus-generated/manipulated task only; it does not establish
manipulation localisation or identify the manipulation method.

## Scores and limitations

The API's `score` is the selected model class's raw output score. It is not a
calibrated probability that the media is authentic or manipulated. The
`IMAGE_MIN_SCORE` setting is a conservative abstention threshold, not a
calibration procedure. A production release must include independent,
cross-dataset evaluation and calibration analysis.

## Deployment

Keep model weights on the inference host or in its managed model cache. Do not
commit weights, datasets, user uploads, or access tokens to Git. For public
deployment, add request authentication/rate limits as appropriate, strict
upload limits, temporary-file cleanup, retention controls, and monitoring.
For higher traffic, run inference as a separately scalable service rather than
loading large models into every API worker.

Video inference and manipulation localisation are separate milestones and are
not enabled by this image-classifier adapter.
