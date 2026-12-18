"""Daily usage of the cloud models, for the quota panel of the admin dashboard.

The router records every model answer and failure here. What is left of a free quota comes from
what each provider actually reveals (checked 2026-12-18):

- OpenRouter reports the account's free requests of the day through its API.
- Cloudflare reports the neurons of each answer; they are summed here against the daily 10,000.
- Gemini reports nothing until a quota runs out; its refusal then names the daily limit. The
  limit is remembered, and the requests of the day are counted here. The dashboard also asks
  Google whether the quota is spent (:func:`gemini_quota_open`), because another server with
  the same key may have spent it.

Counts made here cover this server only, so they are an upper bound of what is left.
Only counts and short error codes are stored, never prompts, answers or keys. Recording never
raises, so a storage problem cannot break an analysis.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests

logger = logging.getLogger(__name__)

DB_PATH: Path = Path(__file__).resolve().parents[1] / "chroma_storage" / "llm_usage.sqlite3"
CLOUDFLARE_DAILY_NEURONS = 10_000
OPENROUTER_CACHE_S = 60.0
OPENROUTER_TIMEOUT_S = 4.0
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_CHECK_CACHE_S = 3600.0
GEMINI_CHECKS = 3
GEMINI_CHECK_GAP_S = 2.0
GEMINI_CHECK_TIMEOUT_S = 4.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    day TEXT, provider TEXT, model TEXT, answered INTEGER DEFAULT 0, failed INTEGER DEFAULT 0,
    neurons REAL DEFAULT 0, last_state TEXT DEFAULT '', PRIMARY KEY (day, provider, model));
CREATE TABLE IF NOT EXISTS quotas (
    provider TEXT, model TEXT, day_limit INTEGER, spent_day TEXT, PRIMARY KEY (provider, model));
"""
_DAILY_RE = re.compile(r"per[ -]?day|daily", re.IGNORECASE)
_LIMIT_RE = re.compile(r"\blimit: (\d+)")


@dataclass(frozen=True)
class ModelUsage:
    """One model's calls today on this server."""

    answered: int = 0
    failed: int = 0
    neurons: float = 0.0
    last_state: str = ""  # "ok" or a code of :func:`error_code`; empty when not called today


@dataclass(frozen=True)
class Quota:
    """What a provider's refusals taught us about a daily quota."""

    day_limit: Optional[int] = None
    spent_today: bool = False


def _zone(provider: str) -> tzinfo:
    """Gemini's day ends at midnight Pacific time, the other providers' at midnight UTC."""
    if provider != "gemini":
        return timezone.utc
    try:
        return ZoneInfo("America/Los_Angeles")
    except ZoneInfoNotFoundError:  # no time zone data on this machine: an hour off in summer
        return timezone(timedelta(hours=-8))


def quota_day(provider: str, now: Optional[datetime] = None) -> str:
    return (now or datetime.now(timezone.utc)).astimezone(_zone(provider)).date().isoformat()


def seconds_to_reset(provider: str, now: Optional[datetime] = None) -> int:
    now = now or datetime.now(timezone.utc)
    zone = _zone(provider)
    tomorrow = now.astimezone(zone).date() + timedelta(days=1)
    midnight = datetime(tomorrow.year, tomorrow.month, tomorrow.day, tzinfo=zone)
    return max(0, int((midnight - now).total_seconds()))


def error_code(exc: BaseException) -> str:
    """Short code for a failed call: daily_limit, rate_limit, busy, timeout, refused or error."""
    text = f"{type(exc).__name__}: {exc}"
    if "429" in text or "RESOURCE_EXHAUSTED" in text or "RateLimit" in text:
        return "daily_limit" if _DAILY_RE.search(text) else "rate_limit"
    if "503" in text or "UNAVAILABLE" in text:
        return "busy"
    if "timeout" in text.lower() or "timed out" in text.lower():
        return "timeout"
    if re.search(r"\b40[13]\b", text):
        return "refused"
    return "error"


# Recording ----------------------------------------------------------------------------------


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=3.0)
    connection.executescript(_SCHEMA)
    return connection


def _add(provider: str, model: str, state: str, *, answered: int = 0, failed: int = 0, neurons: float = 0.0) -> None:
    with closing(_connect()) as db, db:
        db.execute(
            "INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (day, provider, model) DO UPDATE SET "
            "answered = answered + excluded.answered, failed = failed + excluded.failed, "
            "neurons = neurons + excluded.neurons, last_state = excluded.last_state",
            (quota_day(provider), provider, model, answered, failed, neurons, state),
        )


def _remember_spent(provider: str, model: str, message: str) -> None:
    """Store that today's quota is spent, and the daily limit a Gemini refusal names."""
    found = _LIMIT_RE.search(message) if provider == "gemini" else None
    # Gemini's quotas are per model; the other providers share one among their models.
    owner = model if provider == "gemini" else ""
    with closing(_connect()) as db, db:
        db.execute(
            "INSERT INTO quotas VALUES (?, ?, ?, ?) ON CONFLICT (provider, model) DO UPDATE SET "
            "day_limit = COALESCE(excluded.day_limit, day_limit), spent_day = excluded.spent_day",
            (provider, owner, int(found.group(1)) if found else None, quota_day(provider)),
        )


def record_answer(label: str, response: Any) -> None:
    """Count an answered call; ``label`` is the router's ``provider:model``."""
    try:
        provider, _, model = label.partition(":")
        metadata = getattr(response, "response_metadata", None) or {}
        if provider == "openrouter":  # the label lists every candidate; the answer names the one that served
            model = str(metadata.get("model_name") or model.split("|")[0])
        neurons = float((metadata.get("token_usage") or {}).get("neurons") or 0.0)
        _add(provider, model, "ok", answered=1, neurons=neurons)
    except Exception as exc:
        logger.warning("Model usage not recorded: %s", type(exc).__name__)


def record_failure(label: str, exc: BaseException) -> None:
    """Count a failed call, and remember a daily quota that the provider says is spent."""
    try:
        provider, _, model = label.partition(":")
        model = model.split("|")[0]
        code = error_code(exc)
        _add(provider, model, code, failed=1)
        if code == "daily_limit":
            _remember_spent(provider, model, str(exc))
    except Exception as error:
        logger.warning("Model failure not recorded: %s", type(error).__name__)


# Reading ------------------------------------------------------------------------------------


def usage_today(provider: str) -> dict[str, ModelUsage]:
    """Today's calls of a provider's models, by model ID."""
    try:
        with closing(_connect()) as db:
            rows = db.execute(
                "SELECT model, answered, failed, neurons, last_state FROM calls WHERE day = ? AND provider = ?",
                (quota_day(provider), provider),
            ).fetchall()
        return {row[0]: ModelUsage(*row[1:]) for row in rows}
    except sqlite3.Error as exc:
        logger.warning("Model usage not readable: %s", exc)
        return {}


def learned_quota(provider: str, model: str = "") -> Quota:
    try:
        with closing(_connect()) as db:
            row = db.execute(
                "SELECT day_limit, spent_day FROM quotas WHERE provider = ? AND model = ?", (provider, model)
            ).fetchone()
    except sqlite3.Error as exc:
        logger.warning("Model quota not readable: %s", exc)
        row = None
    return Quota(row[0], row[1] == quota_day(provider)) if row else Quota()


_gemini_lock = threading.Lock()
_gemini_checks: dict[str, tuple[float, Optional[bool]]] = {}


def gemini_quota_open(model: str, api_key: str) -> Optional[bool]:
    """Ask Google whether today's quota of ``model`` is spent: True open, False spent, None unknown.

    The request names a role that does not exist, so no answer is generated: HTTP 429 when the
    quota is spent, HTTP 400 when it is not. A spent quota lets a request through now and then
    (seen on 2026-12-18 from two machines with one key), so a single refusal settles it but "open"
    takes several checks. Whether a 400 counts against the quota is not documented, so the result
    is kept for an hour.
    """
    with _gemini_lock:
        read_at, value = _gemini_checks.get(model, (0.0, None))
    if read_at and time.monotonic() - read_at < GEMINI_CHECK_CACHE_S:
        return value
    for attempt in range(GEMINI_CHECKS):
        if attempt:
            time.sleep(GEMINI_CHECK_GAP_S)
        value = _gemini_check(model, api_key)
        if value is not True:
            break
    with _gemini_lock:
        _gemini_checks[model] = (time.monotonic(), value)
    return value


def _gemini_check(model: str, api_key: str) -> Optional[bool]:
    try:
        response = requests.post(
            GEMINI_URL.format(model=model),
            headers={"x-goog-api-key": api_key},
            json={"contents": [{"role": "quota-check", "parts": [{"text": "x"}]}]},
            timeout=GEMINI_CHECK_TIMEOUT_S,
        )
        if response.status_code == 400 and "role" in response.text.lower():
            return True
        if response.status_code == 429 and _DAILY_RE.search(response.text):
            _remember_spent("gemini", model, response.text)
            return False
    except (requests.RequestException, sqlite3.Error) as exc:
        logger.warning("Gemini quota not checked: %s", type(exc).__name__)
    return None


_openrouter_lock = threading.Lock()
_openrouter_cache: tuple[float, Optional[tuple[int, int]]] = (0.0, None)


def openrouter_free_requests(base_url: str, api_key: str) -> Optional[tuple[int, int]]:
    """(remaining, limit) of the account's free requests today, or None when it cannot be read."""
    global _openrouter_cache
    with _openrouter_lock:
        read_at, value = _openrouter_cache
        if read_at and time.monotonic() - read_at < OPENROUTER_CACHE_S:
            return value
        try:
            response = requests.get(
                f"{base_url.rstrip('/')}/key", headers={"Authorization": f"Bearer {api_key}"}, timeout=OPENROUTER_TIMEOUT_S
            )
            response.raise_for_status()
            daily = response.json()["data"]["free_model_daily_requests"]
            value = (int(daily["remaining"]), int(daily["limit"]))
        except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
            logger.warning("OpenRouter quota not readable: %s", type(exc).__name__)
            value = None
        _openrouter_cache = (time.monotonic(), value)
        return value
