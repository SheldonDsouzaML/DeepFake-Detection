# Detectra v3 ONNX image detector

DeepTrace AI has an opt-in adapter for **AI-generated image detection** using
[TensorFold/detectra-v1](https://huggingface.co/TensorFold/detectra-v1). The
model card identifies an MIT licence and a ViT-S/16 classifier with a single
ONNX input named `pixel_values` (1×3×384×384) and output named `logit`
(1×1). Its documented preprocessing is shortest edge 440 px, bilinear resize,
384 px center crop, [0,1] scaling and ImageNet normalization.

The adapter pins the model card's v3 commit and records the published SHA-256
for reproducible acquisition. The publisher reports held-out balanced accuracy
of 97.0% on WildRF-test and 99.4% on its modern-generator evaluation. These are
**publisher-reported results**, not results independently reproduced by
DeepTrace AI. Do not present them as our benchmark.

## Download model artifact

Run on the inference host, not during API startup:

```bash
mkdir -p models
curl -L --fail --retry 3 \
  https://huggingface.co/TensorFold/detectra-v1/resolve/d8709d3c39aa69ab862748badce0d4a06e90bf4c/model.onnx \
  -o models/detectra-v3.onnx
echo "1414b9aafaa01a644ed706224973f09b53a1388282104409862df9893b1b962b  models/detectra-v3.onnx" | sha256sum --check
```

Install the optional ONNX runtime dependency and configure:

```bash
pip install ".[onnx]"
IMAGE_DETECTOR_BACKEND=detectra_onnx
IMAGE_MODEL_PATH=./models/detectra-v3.onnx
```

The model is CPU-compatible; no CUDA or local GPU is required. Keep the model
artifact out of Git and mount/provision it on the inference host. The model is
for AI-generated image classification. It is **not** a face-swap detector,
video model, manipulation-localisation model, or forensic proof of origin.

## Threshold and interpretation

The model card describes sigmoid(logit) as the AI-generated score and reports
a 0.65 operating threshold in its extension pipeline. DeepTrace's existing
`IMAGE_MIN_SCORE` setting is an abstention threshold and is not equivalent to
a validated operating threshold. The adapter therefore uses the configured
threshold only as a provisional decision boundary. Independent evaluation,
threshold selection on validation data, calibration and cross-generator testing
are required before a public production claim.

Source: model card and artifact metadata at
https://huggingface.co/TensorFold/detectra-v1

## Reproducible held-out evaluation

After preparing a leakage-safe manifest with `split` values, install the ONNX
extra and run the evaluator from the repository root:

```bash
pip install ".[onnx,dev]"
python scripts/evaluate_detectra.py \
  --manifest data/manifests/splits/image_manifest.csv \
  --model models/detectra-v3.onnx \
  --output reports/detectra-test-report.json \
  --threshold 0.65
```

The script evaluates only rows marked `test`, validates that source groups do
not cross splits, checks model input/output names, hashes the exact ONNX file,
and writes the complete metric report as JSON. Labels accepted for this task
are `real`/`authentic`/`genuine` and `fake`/`ai_generated`/`synthetic`.
Do not label general edits or face swaps as AI-generated unless the dataset's
ground truth explicitly defines that task.

Use `--limit 8` only for a smoke test of the pipeline. Do not report metrics
from a limited sample as model performance. Select the operating threshold on
validation data, then evaluate once on the untouched test set. For cross-dataset
claims, create and report a separate dataset-level holdout.

### Docker Compose deployment

For the Compose-based API, put these values in the repository-root `.env`
file after downloading and verifying the model:

```dotenv
INSTALL_ONNX=true
IMAGE_DETECTOR_BACKEND=detectra_onnx
IMAGE_MODEL_PATH=/app/models/detectra-v3.onnx
DETECTRA_THRESHOLD=0.65
```

Then rebuild the API image and start the stack:

```bash
docker compose up --build -d
docker compose logs -f api
```

The repository's `models/` directory is mounted read-only at `/app/models`.
The optional runtime is installed at image build time; changing
`INSTALL_ONNX` requires rebuilding the API image.
