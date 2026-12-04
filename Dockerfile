# Runs on Railway (sets $PORT) and Hugging Face Spaces (port 7860, uid 1000).
FROM python:3.12-slim
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH NUMBA_CACHE_DIR=/tmp PYTHONUNBUFFERED=1
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn
# bake Whisper into the image so the first request doesn't wait on a 1.6 GB download
ARG ASR=large-v3-turbo
ENV SPEECHBRIDGE_ASR=$ASR
RUN python -c "from faster_whisper.utils import download_model; download_model('$ASR')"
COPY --chown=user . .
EXPOSE 7860
# one worker: each worker would load its own copy of Whisper
CMD ["sh", "-c", "exec gunicorn -b 0.0.0.0:${PORT:-7860} -w 1 --threads 4 --timeout 300 app:app"]
