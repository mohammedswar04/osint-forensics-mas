#!/usr/bin/env bash
# One-time setup when the codespace is created: system libraries, Python packages,
# the Playwright browser and both models. Takes several minutes the first time.
set -euo pipefail

echo "==> System libraries for WeasyPrint (PDF export)"
sudo rm -f /etc/apt/sources.list.d/yarn.list   # expired signing key breaks apt-get update
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz0b libharfbuzz-subset0 libfontconfig1 fonts-dejavu-core
sudo rm -rf /var/lib/apt/lists/*

echo "==> Python packages (CPU-only PyTorch)"
python -m pip install --upgrade pip
python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

echo "==> Chromium for Playwright"
sudo "$(command -v python)" -m playwright install-deps chromium
python -m playwright install chromium

echo "==> Embedding model and AI-image classifier"
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')"
python -c "from transformers import pipeline; pipeline('image-classification', model='dima806/ai_vs_real_image_detection')"

echo "==> Setup finished"
