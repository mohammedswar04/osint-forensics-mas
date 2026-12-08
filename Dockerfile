# Image for Hugging Face Spaces (Docker SDK). Spaces runs the container as uid 1000 and
# routes traffic to app_port 7860 (declared in README.md).
FROM python:3.11-slim

# Pango/HarfBuzz for WeasyPrint (real PDF export) and fonts for Arabic rendering.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz0b libharfbuzz-subset0 \
        libfontconfig1 fonts-dejavu-core shared-mime-info curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PLAYWRIGHT_BROWSERS_PATH=/home/user/.cache/ms-playwright \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /home/user/app

# CPU-only PyTorch wheels are a fraction of the CUDA build; torch==2.15.0 matches 2.15.0+cpu.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Chromium's system libraries need root; the browser itself goes in the user's cache.
RUN python -m playwright install-deps chromium && rm -rf /var/lib/apt/lists/*

USER user
RUN python -m playwright install chromium

# Download both models at build time so the first visitor does not wait for them.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')" \
 && python -c "from transformers import pipeline; pipeline('image-classification', model='dima806/ai_vs_real_image_detection')"

COPY --chown=user . .

EXPOSE 7860
CMD ["python", "-m", "streamlit", "run", "app.py", \
     "--server.port", "7860", "--server.address", "0.0.0.0", "--server.headless", "true", \
     "--theme.base", "dark", "--browser.gatherUsageStats", "false"]
