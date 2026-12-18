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
# EasyOCR needs torchvision, and no CPU torchvision is built for torch 2.15 (checked 2026-12-18):
# a mismatched one breaks every transformers import (torchvision::nms does not exist). The newest
# matching CPU pair replaces the pinned torch here only.
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple torch==2.14.1+cpu torchvision==0.29.1+cpu
# Safety net: without torchvision OCR reports itself unavailable and the rest of the pipeline runs.
if ! python -c "from transformers import PreTrainedModel" 2>/dev/null; then
    echo "==> torchvision does not match torch; removing it (OCR will be unavailable)"
    python -m pip uninstall -y torchvision
fi

echo "==> Chromium for Playwright"
# Run as the normal user: packages live in the user's site-packages, which root's Python
# does not see. --with-deps calls sudo itself for the apt step.
python -m playwright install --with-deps chromium

echo "==> Embedding model and AI-image classifier"
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')"
python -c "from transformers import pipeline; pipeline('image-classification', model='dima806/ai_vs_real_image_detection')"

echo "==> OCR models (about 300 MB; the app runs without them if the download fails)"
python -m agents.image_text setup || echo "OCR models were not installed" >&2

echo "==> Setup finished"
