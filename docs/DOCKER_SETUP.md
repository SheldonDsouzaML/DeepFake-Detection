# Portable development with Docker

DeepTrace AI uses a CPU-first Docker image so the API can run on machines without an NVIDIA GPU. GPU acceleration will be added as an optional runtime; it is not required to run the application.

## Requirements

- Docker Desktop on Windows or macOS, or Docker Engine with the Compose plugin on Linux.
- Git.

## Start

From the repository root:

```bash
docker compose up --build
```

Open:

- API documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health

Stop:

```bash
docker compose down
```

## Configuration

Copy `.env.example` to `.env` and adjust values as required. The Compose file also accepts `DEEPTRACE_API_PORT` to change the host port.

## Data and model files

The local `data/` directory is mounted into `/app/data`. Keep datasets, uploaded media and model checkpoints out of Git. Do not put secrets in the image.

## Troubleshooting

- If port 8000 is already in use, set `DEEPTRACE_API_PORT=8001` in `.env`.
- If Docker Desktop is not running, start it before running Compose.
- To rebuild after dependency or Dockerfile changes, run `docker compose up --build`.
- To inspect logs, run `docker compose logs -f api`.

## Current limitation

The API currently validates uploaded media but does not yet run trained authenticity models. A successful health check or upload validation is not a deepfake prediction.
