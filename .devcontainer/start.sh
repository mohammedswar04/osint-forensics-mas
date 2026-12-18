#!/usr/bin/env bash
# Runs every time the codespace starts: (re)launches the app in the background on port 8501.
# It runs the Flask UI (web/).
# Log: /tmp/app.log
set -uo pipefail
cd "$(dirname "$0")/.."

# Anchored, so it cannot match a shell whose command line merely mentions the app.
pkill -f "^python -m web\.app" 2>/dev/null || true

# Codespaces secrets reach terminal sessions, but not lifecycle commands or `gh codespace ssh`.
# Read only the keys this app needs from the codespace's own env file (never echoed).
SECRETS_FILE=/workspaces/.codespaces/shared/.env
if [ -f "$SECRETS_FILE" ]; then
    while IFS='=' read -r key value; do
        case "$key" in
            GEMINI_API_KEY|OPENROUTER_API_KEY|CLOUDFLARE_API_TOKEN|CLOUDFLARE_ACCOUNT_ID|FACTCHECK_API_KEY|SERPER_API_KEY|APP_ACCESS_CODE|ADMIN_CODE)
                value="${value%$'\r'}"; value="${value%\"}"; value="${value#\"}"
                # A secret saved as "NAME=value" (the name pasted into the value field) reaches us
                # as NAME="NAME=value"; Gemini then answers API_KEY_INVALID. Drop the repeated name.
                if [ "${value#"$key="}" != "$value" ]; then
                    value="${value#"$key="}"
                    echo "NOTE: the $key secret starts with '$key='; fix its value in the GitHub settings." >&2
                fi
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
WEB_HOST=0.0.0.0 WEB_PORT=8501 setsid nohup python -m web.app > /tmp/app.log 2>&1 < /dev/null &
HEALTH=http://localhost:8501/method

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
