FROM python:3.11-slim

# ffmpeg: audio/video decoding (pydub, audio extraction). libsndfile1: librosa. libgomp1: torch/sklearn.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run the container as uid 1000 - own everything we write to.
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/home/user/.cache/torch \
    HF_HOME=/home/user/.cache/huggingface \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    PORT=7860

WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt

# Bake the deepfake model into the image so the first scan doesn't wait on a 340 MB download.
RUN python -c "from transformers import AutoImageProcessor, AutoModelForImageClassification as M; n='dima806/deepfake_vs_real_image_detection'; AutoImageProcessor.from_pretrained(n); M.from_pretrained(n)"
RUN python -c "from transformers import CLIPModel, CLIPProcessor; n='openai/clip-vit-base-patch16'; CLIPModel.from_pretrained(n); CLIPProcessor.from_pretrained(n)"

COPY --chown=user . .
RUN mkdir -p uploads static/frames static/heatmaps static/audio

EXPOSE 7860

# One worker keeps memory low (models load once); threads handle concurrent requests.
# Long timeout because video scans can take a while on CPU.
CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "600"]
