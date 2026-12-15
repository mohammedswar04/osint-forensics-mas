#!/usr/bin/env bash
# Runs every time the codespace starts: (re)launches the app in the background on port 8501.
# The Flask UI is the default; APP_UI=streamlit runs the older Streamlit UI instead.
# Log: /tmp/app.log
set -uo pipefail
cd "$(dirname "$0")/.."

# Anchored, so they cannot match a shell whose command line merely mentions the app.
pkill -f "^python -m streamlit run app\.py" 2>/dev/null || true
pkill -f "^python -m web\.app" 2>/dev/null || true

# Codespaces secrets reach terminal sessions, but not lifecycle commands or `gh codespace ssh`.
# Read only the keys this app needs from the codespace's own env file (never echoed).
SECRETS_FILE=/workspaces/.codespaces/shared/.env
if [ -f "$SECRETS_FILE" ]; then
    while IFS='=' read -r key value; do
        case "$key" in
            GEMINI_API_KEY|OPENROUTER_API_KEY|FACTCHECK_API_KEY|SERPER_API_KEY|APP_ACCESS_CODE|ADMIN_CODE)
                value="${value%\"}"; value="${value#\"}"
                if [ -z "${!key:-}" ] && [ -n "$value" ]; then export "$key=$value"; fi
                ;;
        esac
    done < "$SECRETS_FILE"
fi
if [ -z "${APP_ACCESS_CODE:-}" ]; then
    echo "WARNING: APP_ACCESS_CODE is not set; live analysis is open to anyone with the link." >&2
fi
if [ -z "${ADMIN_CODE:-}" ]; then
    echo "NOTE: ADMIN_CODE is not set; the admin dashboard is closed on the public link." >&2
fi

# setsid puts the app in its own session: Codespaces kills the process group of the
# postStartCommand when it finishes, which took a plain background (nohup ... &) app with it.
if [ "${APP_UI:-flask}" = "streamlit" ]; then
    # The Codespaces port proxy changes the request origin; Streamlit's XSRF check would then
    # reject file uploads, so it is turned off here (the port is reached only through GitHub).
    setsid nohup python -m streamlit run app.py \
        --server.port 8501 \
        --server.address 0.0.0.0 \
        --server.headless true \
        --server.enableXsrfProtection false \
        --theme.base dark \
        --browser.gatherUsageStats false \
        > /tmp/app.log 2>&1 < /dev/null &
    HEALTH=http://localhost:8501/_stcore/health
else
    WEB_HOST=0.0.0.0 WEB_PORT=8501 setsid nohup python -m web.app > /tmp/app.log 2>&1 < /dev/null &
    HEALTH=http://localhost:8501/method
fi

# Wait until the app answers (models load first), so a failed start shows up in the log.
for _ in $(seq 1 90); do
    if curl -s -o /dev/null -f "$HEALTH"; then
        echo "App running on port 8501 (log: /tmp/app.log)"
        exit 0
    fi
    sleep 2
done
echo "App did not answer within 180 s; see /tmp/app.log" >&2
tail -20 /tmp/app.log >&2
exit 1
