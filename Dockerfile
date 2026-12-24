# Who said what: speaker diarization + transcription web app
# Build:  docker build -t who-said-what .
# Run:    docker run -p 7860:7860 -v wsw-data:/app/data who-said-what
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    DATA_DIR=/app/data \
    PORT=7860

# ffmpeg: decode mp3/m4a/mp4/webm uploads. libsndfile: soundfile backend.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

# Run as a normal user (required by Hugging Face Spaces, good practice everywhere)
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY *.py ./
COPY static ./static
RUN mkdir -p /app/data /app/models /app/.cache && chown -R user:user /app
USER user

# Bake the models into the image so the first request is not slow and the
# container works without outbound access at runtime.
#   - diarization models (~35 MB) come from GitHub releases
#   - Whisper weights come from Hugging Face. Add sizes with --build-arg WHISPER_MODELS=base,small,medium
ARG WHISPER_MODELS=small
RUN python -c "from stage2_diarization_neural import ensure_models; ensure_models()" \
 && python -c "import sys; from faster_whisper import WhisperModel; [WhisperModel(m, device='cpu', compute_type='int8') for m in sys.argv[1].split(',')]" "$WHISPER_MODELS"

EXPOSE 7860

# IMPORTANT: exactly ONE worker. Job state and the "one pipeline at a time" lock live in
# this process's memory. Threads give concurrency for polling/uploads while a job runs.
# --timeout 0: uploads and long requests must not be killed by gunicorn.
CMD ["sh", "-c", "gunicorn -w 1 --threads 8 --timeout 0 -b 0.0.0.0:${PORT} app:app"]
