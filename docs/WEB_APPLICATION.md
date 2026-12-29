# DeepTrace AI web application

The React + Vite frontend provides a responsive browser interface for image and
video uploads. It uses the existing API contract and displays the returned
model status, prediction, raw score, evidence metadata and limitations.

## Local development

Start the API from the repository root:

```bash
python -m pip install -e ".[dev]"
uvicorn backend.app.main:app --reload
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Vite proxies `/api` and `/health` to
`http://127.0.0.1:8000`. Override the proxy target with
`API_PROXY_TARGET` if the API runs elsewhere.

## Docker Compose

Build and start both services from the repository root:

```bash
docker compose up --build
```

Open http://localhost:5173. The Nginx frontend proxies API requests to the
internal API service, so the browser uses a same-origin API path. Set
`DEEPTRACE_API_PORT` and `DEEPTRACE_WEB_PORT` to change published ports.

## Current functional scope

- Image uploads: JPG, PNG and WEBP, maximum 100 MB.
- Video uploads: MP4, MOV, AVI and MKV, maximum 100 MB.
- Client-side file-type and size checks with server-side validation.
- API health indicator, upload preview, progress state, error handling and
  structured result display.
- Video endpoint currently decodes and samples frames but does not perform
  frame-level deepfake inference. The UI explicitly reports this limitation.
- If no reviewed image checkpoint is configured, the UI shows
  `Model not configured`; it does not invent a classification.

The web interface is an application foundation, not a claim that model
inference or production hosting has been completed.
