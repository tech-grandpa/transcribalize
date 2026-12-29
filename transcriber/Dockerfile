# GPU-accelerated transcription service using faster-whisper
# Using CUDA 12.x (faster-whisper wheels are built against CUDA 12)
# Driver 580.x is backward compatible with CUDA 12
FROM nvidia/cuda:12.9.2-cudnn-devel-ubuntu24.04

# Prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    libpython3.12t64 \
    python3-pip \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.12 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .
COPY requirements-granite.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

# Optional experimental Cohere Nano, Parakeet, and Granite Speech backends. They
# need PyTorch and Transformers, so they are kept out of the default image.
ARG INSTALL_GRANITE=false
RUN if [ "$INSTALL_GRANITE" = "true" ]; then \
        pip install --no-cache-dir --break-system-packages -r requirements-granite.txt; \
    fi

# Pre-download the Whisper model during build for fast startup
ENV HF_HOME=/models
ENV HF_HUB_CACHE=/models/hub
ENV HF_HUB_DISABLE_XET=1

RUN python -c "from faster_whisper import WhisperModel; WhisperModel('deepdml/faster-whisper-large-v3-turbo-ct2', device='cpu', compute_type='int8', download_root='/models')"

# Copy application code
COPY app/ ./app/
COPY static/ ./static/

# Load the vendored Silero VAD model once so a missing model or broken ONNX
# Runtime fails the build instead of the first live session
RUN python -c "from app.vad import get_vad_session; get_vad_session()"

# Expose port
EXPOSE 8000

# Run the server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--ws", "app.websocket_protocol:BoundedWebSocketsProtocol"]
