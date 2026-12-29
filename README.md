# DeepTrace AI

**Explainable image and video authenticity analysis.**

DeepTrace AI is a research-oriented project for analysing images and videos for signs of AI generation or manipulation. It is a decision-support tool: model outputs are estimates, not proof of authenticity or deception.

## Scope

- Synthetic image detection: real photographs vs AI-generated images.
- Image manipulation detection: edited, spliced and face-manipulated images.
- Video face-manipulation detection: frame sampling and video-level aggregation.
- Explainability, uncertainty reporting and independent evaluation.

These are distinct tasks; one binary classifier must not be presented as solving all of them. The application now includes a configurable, lazy-loaded pretrained image-classifier adapter. **No specific detector checkpoint is enabled by default, and no validated accuracy claims are made.**

## Architecture

Website visitors use only a browser and an internet connection. The deployed API/inference host validates uploads and runs centrally hosted pretrained models. Visitors do not download model weights or need a local GPU.

The image inference adapter uses Hugging Face Transformers when a reviewed model is configured. Heavy ML dependencies are optional and are not installed in the lightweight development image. See [pretrained inference setup](docs/PRETRAINED_INFERENCE.md).

## Quick start

Requires Python 3.10–3.12.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp .env.example .env
uvicorn backend.app.main:app --reload
```

Open http://127.0.0.1:8000/docs.

## Docker quick start (recommended)

Docker provides a consistent CPU-first environment across Windows, macOS and Linux. Install Docker Desktop (Windows/macOS) or Docker Engine plus the Compose plugin (Linux), then run:

```bash
docker compose up --build
```

Open the web app at http://localhost:5173 and API docs at http://localhost:8000/docs. Stop with `docker compose down`. See [Docker setup](docs/DOCKER_SETUP.md) and [web application setup](docs/WEB_APPLICATION.md) for configuration and troubleshooting.

The default Docker image contains the lightweight API only. For a deployment image that includes the optional PyTorch/Transformers runtime, build with:

```bash
docker build --build-arg INSTALL_INFERENCE=true -t deeptrace-ai-inference .
```

A model ID and its exact output-label mapping must also be configured on the inference host. Do not enable an unreviewed checkpoint.

## Web application\n\nA responsive React + Vite interface is included in `frontend/`. For local development and Docker instructions, see [Web application setup](docs/WEB_APPLICATION.md). The interface connects to the API and clearly reports when a detector is not configured.\n\n## Research datasets

Review terms, access restrictions and privacy requirements before use:

- [FaceForensics++](https://github.com/ondyari/FaceForensics)
- [DFDC](https://ai.meta.com/datasets/dfdc/)
- [Celeb-DF](https://github.com/yuezunli/celeb-deepfakeforensics)
- [GenImage](https://github.com/GenImage-Dataset/GenImage)

Do not commit datasets, private media, credentials or model checkpoints. The `data/` directory is intentionally ignored by Git.

## Evaluation requirements

Split by source video and identity, never by randomly assigning adjacent frames. Report AUROC, average precision, precision, recall, F1, false-positive rate, calibration and latency. Test cross-dataset generalisation. Heatmaps are model-attention visualisations, not proof.

## Roadmap

- [ ] Review and select a pretrained synthetic-image detector
- [ ] Independently evaluate and calibrate image predictions
- [ ] Image manipulation localisation
- [ ] Video face-manipulation baseline
- [ ] Temporal aggregation and timestamp evidence
- [ ] Explainability and calibrated uncertainty
- [ ] Unified UI, deployment and model card

## Limitations and responsible use

Detectors can fail on unseen generators, compression, resizing, screenshots and distribution shifts. A low score does not prove that content is authentic. Results should be phrased as "potentially manipulated" or "inconclusive" and must not be the sole basis for consequential decisions.

Code license: MIT. Dataset and pretrained-model licences remain separate.
