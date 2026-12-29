# Transcriber service

This directory contains the FastAPI application, browser UI, Docker image, and tests for Transcribalize.

For the project overview, hardware requirements, quick start, privacy boundary, and user workflows, read the [root README](../README.md). For endpoint details, read the [API reference](docs/API.md).

## Run the published image

No repository checkout is required:

```bash
docker run -d \
  --name transcribalize \
  --restart unless-stopped \
  --gpus all \
  -p 8000:8000 \
  -v transcribalize-models:/models \
  ghcr.io/tech-grandpa/transcribalize:0.1.0
```

## Build with Docker Compose

From the repository root:

```bash
docker compose -f transcriber/docker-compose.yml up --build
```

The service listens on `http://localhost:8000`. The supplied Compose build:

- requests one NVIDIA GPU
- installs the Whisper runtime; the optional Nano, Granite, and Parakeet dependencies only with `INSTALL_GRANITE=true`
- pre-downloads the Whisper model during the image build
- stores Hugging Face models in a persistent Docker volume
- mounts a 4 GiB temporary filesystem at `/tmp`
- reads optional analysis and ASR settings from the repository-root `.env`

Cohere Transcribe 2 Nano, Granite, and Parakeet download their weights on first use. These backends are experimental and file-only. Nano supports optional word timestamps with `word_timestamps=true`.

## Service modules

- `app/main.py`: API routes, upload handling, workflow orchestration, and UI responses
- `app/asr_providers.py`: file-transcription backend registry
- `app/transcriber.py`: faster-whisper file transcription
- `app/cohere_transcriber.py` runs Cohere Transcribe 2 Nano and aligns words
- `app/parakeet_transcriber.py`: NVIDIA Parakeet file transcription
- `app/granite_transcriber.py`: IBM Granite Speech file transcription
- `app/live_transcription.py`: WebSocket live transcription and VAD chunking
- `app/vad.py`: Silero VAD speech detection and chunking through ONNX Runtime; the model and its MIT licence are vendored in `app/assets/`
- `app/websocket_protocol.py`: SansIO message fragment limit, selected by the Docker command
- `app/llm.py`: optional transcript analysis through LiteLLM
- `static/`: browser application and vendored Markdown/sanitizer assets

## Optional ASR dependencies

`requirements-granite.txt` contains PyTorch, TorchAudio, and the shared Transformers dependencies for Nano, Granite, and Parakeet. Nano requires Transformers 5.27 or newer. They add several gigabytes to the image, so the Dockerfile, the Compose build, and the published image leave them out. Build with them through Compose:

```bash
INSTALL_GRANITE=true docker compose -f transcriber/docker-compose.yml up --build
```

Or put `INSTALL_GRANITE=true` in `transcriber/.env`, which Compose reads for build settings. With the Dockerfile directly, pass `--build-arg INSTALL_GRANITE=true`. The deployment workflow and `scripts/deploy.sh` build with them by default.

For a local Python runtime, install the file alongside the base requirements:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-granite.txt
```

Whisper is the default backend and the only backend used for live transcription. Without the optional dependencies, `GET /asr/providers` marks Nano, Parakeet, and Granite as unavailable, the UI disables them, and requests that select them return HTTP 400.

## Tests

The API test environment uses lightweight stubs, so it does not need a GPU, model downloads, or API credentials.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-test.txt ruff
pytest -q tests
ruff check .
python -m compileall -q app tests
docker compose config -q
```

## Documentation

- [Project README](../README.md)
- [API reference](docs/API.md)
- [Deployment guide](../docs/DEPLOYMENT.md)
- [Contributing guide](../CONTRIBUTING.md)
- [Security policy](../SECURITY.md)
