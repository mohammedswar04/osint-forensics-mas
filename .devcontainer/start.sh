#!/usr/bin/env bash
# Runs every time the codespace starts: (re)launches the app in the background on port 8501.
# Log: /tmp/streamlit.log
set -uo pipefail
cd "$(dirname "$0")/.."

# Anchored, so it cannot match a shell whose command line merely mentions the app.
pkill -f "^python -m streamlit run app\.py" 2>/dev/null || true

# Codespaces secrets reach terminal sessions, but not lifecycle commands or `gh codespace ssh`.
# Read only the three keys this app needs from the codespace's own env file (never echoed).
SECRETS_FILE=/workspaces/.codespaces/shared/.env
if [ -f "$SECRETS_FILE" ]; then
    while IFS='=' read -r key value; do
        case "$key" in
            GEMINI_API_KEY|OPENROUTER_API_KEY|APP_ACCESS_CODE)
                value="${value%\"}"; value="${value#\"}"
                if [ -z "${!key:-}" ] && [ -n "$value" ]; then export "$key=$value"; fi
                ;;
        esac
    done < "$SECRETS_FILE"
fi
if [ -z "${APP_ACCESS_CODE:-}" ]; then
    echo "WARNING: APP_ACCESS_CODE is not set; live analysis is open to anyone with the link." >&2
fi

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
