FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860
ENV MODEL_DIR=/app/models
ENV EXECUTION_PROVIDERS=cuda,cpu
ENV VIDEO_QUALITY=18
ENV UPSCALE_FACTOR=1
ENV PIP_NO_CACHE_DIR=1
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    python3-tk \
    build-essential \
    ffmpeg \
    git \
    curl \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/bin/python

WORKDIR /app

RUN python3 -m pip install --upgrade "pip<24.2" "setuptools<70" wheel cython

# Install PyTorch CUDA 11.8 and NumPy first so basicsr/insightface setup.py
# find torch, numpy, and cython already present when --no-build-isolation is used.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu118 \
    torch==2.0.1+cu118 \
    torchvision==0.15.2+cu118 \
    numpy==1.23.5

COPY requirements-headless.txt /app/requirements-headless.txt

# Pin Gradio 3.40.1 + NumPy 1.23.5 compatible transitive dependencies so pip
# does not pull incompatible Pydantic 2 / FastAPI / httpx / NumPy 2 releases.
RUN printf '%s\n' \
    'numpy==1.23.5' \
    'scipy==1.10.1' \
    'scikit-image==0.21.0' \
    'matplotlib==3.7.5' \
    'pandas==2.0.3' \
    'numba==0.57.1' \
    'llvmlite==0.40.1' \
    'albumentations==1.3.1' \
    'pydantic==1.10.13' \
    'fastapi==0.103.2' \
    'starlette==0.27.0' \
    'anyio==3.7.1' \
    'uvicorn==0.24.0.post1' \
    'gradio-client==0.5.0' \
    'huggingface-hub==0.19.4' \
    'httpx==0.25.2' \
    'websockets==11.0.3' \
    'typing-extensions==4.5.0' \
    > /tmp/constraints.txt && \
    pip install --no-cache-dir --no-build-isolation -c /tmp/constraints.txt -r /app/requirements-headless.txt && \
    rm -f /tmp/constraints.txt

COPY . /app

# Pre-download all required model weights into the image to avoid slow cold starts
RUN mkdir -p /app/models && \
    python3 -c "\
import os, gfpgan, insightface; \
from roop.utilities import conditional_download; \
conditional_download('/app/models', [ \
    'https://huggingface.co/countfloyd/deepfake/resolve/main/inswapper_128.onnx', \
    'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth' \
]); \
insightface.app.FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'], allowed_modules=['detection', 'recognition', 'genderage']).prepare(ctx_id=-1, det_size=(640, 640)); \
gfpgan.GFPGANer(model_path='/app/models/GFPGANv1.4.pth', upscale=1, device='cpu')"

# Smoke-check app import and Gradio interface wiring
RUN python3 -c "import app, roop.core, onnxruntime; print('Providers:', onnxruntime.get_available_providers()); print('Gradio app:', app.app.title)"

EXPOSE 7860

CMD ["python3", "-u", "app.py"]
