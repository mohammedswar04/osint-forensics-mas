#!/usr/bin/env bash
# Runs every time the codespace starts: (re)launches the app in the background on port 8501.
# Log: /tmp/streamlit.log
set -uo pipefail
cd "$(dirname "$0")/.."

pkill -f "streamlit run app.py" 2>/dev/null || true

# The Codespaces port proxy changes the request origin; Streamlit's XSRF check would then
# reject file uploads, so it is turned off here (the port is reached only through GitHub).
nohup python -m streamlit run app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.enableXsrfProtection false \
    --theme.base dark \
    --browser.gatherUsageStats false \
    > /tmp/streamlit.log 2>&1 &

echo "App starting on port 8501 (log: /tmp/streamlit.log)"
