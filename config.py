"""Project settings and the zero-cost hybrid LLM/VLM router.

Every LLM call in the project goes through :meth:`LLMRouter.invoke_with_fallback`. Agents
never instantiate provider clients themselves.

Routing (each step runs only if the previous one raised, timed out or answered empty):
    default   -> Gemini Flash Lite -> Cloudflare reasoning model -> reserve
    reasoning -> Cloudflare reasoning model -> Gemini Flash Lite -> reserve
    light     -> Gemini Flash Lite -> Cloudflare reasoning model -> Cloudflare Gemma (short timeout) -> reserve
    vision    -> Gemini Flash Lite -> Cloudflare Gemma -> reserve

The reserve is COURT_MODEL (Gemini Flash, 20 requests a day), then OpenRouter's free models (50 a
day): both quotas are too small for regular work (owner's decision, 2026-12-18).

``TASK_TIERS`` assigns each task to a tier. Spreading the tasks over providers spreads them
over separate free quotas. The verdict
itself is computed by fixed rules (agents/decision.py), not by any model.

Model IDs are constants here and can be overridden from ``.env``. Providers retire models;
check that these IDs are still served before relying on them (see requirements.md, NFR-1.6).
"""

from __future__ import annotations

import base64
import logging
import mimetypes
import os
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage

from core import llm_usage

logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

# Gemini (primary for text and vision). gemini-3.5-flash-lite answers in ~2 s.
DEFAULT_REASONING_MODEL = "gemini-3.5-flash-lite"
DEFAULT_VISION_MODEL = "gemini-3.5-flash-lite"
# Reserve for every task: stronger, but only 20 free requests a day. It wrote the reports until
# 2026-12-18; the variable keeps its old name so existing .env files still work.
DEFAULT_COURT_MODEL = "gemini-3.5-flash"

# Free requests a day per Gemini model, shown in the admin dashboard. Google publishes no table;
# 20 is what its refusal named on 2026-12-18. GEMINI_DAILY_LIMITS adds or overrides entries.
DEFAULT_GEMINI_DAILY_LIMITS = {"gemini-3.5-flash": 20}

# Cloudflare Workers AI (free plan: 10,000 neurons a day, shared by both models). Checked on
# 2026-12-18: the free plan refuses DeepSeek V4.1 Flash (HTTP 403) and the older DeepSeek models
# are retired (HTTP 410), so gpt-oss-120b does the reasoning tasks.
CLOUDFLARE_BASE_URL = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"
DEFAULT_CLOUDFLARE_REASONING_MODEL = "@cf/openai/gpt-oss-120b"
DEFAULT_CLOUDFLARE_LIGHT_MODEL = "@cf/google/gemma-4-26b-a4b-it"
# Both models think before they answer; a small limit would cut the JSON short.
CLOUDFLARE_MAX_TOKENS = 8192
# Gemma took 25-44 s on a short same-story check and ran into the 90 s timeout on every real one
# (2026-12-18), so light text tasks try it after the reasoning model and give it less time. Vision calls keep the full timeout:
# there Gemma is the only dependable fallback, and giving up means judging without the image.
CLOUDFLARE_LIGHT_TIMEOUT_SECONDS = 45.0

# OpenRouter free models (last cloud tier). OpenRouter tries them in order through its
# "models" fallback list. Free models change often; verify them before a demo.
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_TEXT_MODELS = (
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "google/gemma-4-26b-a4b-it:free",
)
DEFAULT_OPENROUTER_VISION_MODELS = (
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-26b-a4b-it:free",
)

# 0 for reproducible thesis numbers; Gemini 3.x accepts it (checked 2026-12-12).
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TIMEOUT_SECONDS = 90.0
# Images sent to vision models are downscaled to this many pixels on the longest side.
VLM_MAX_SIDE = 1600
VLM_JPEG_QUALITY = 90

DEFAULT_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_CACHE_PHASH_MAX_DISTANCE = 4
DEFAULT_CACHE_COSINE_MIN = 0.90

CacheMatchMode = Literal["and", "or"]
Tier = Literal["default", "reasoning", "light"]

# Task (name of its Pydantic answer model) -> tier. Tasks not listed keep the caller's tier;
# a call with an image always takes the vision chain.
TASK_TIERS: dict[str, Tier] = {
    "ClaimExtraction": "default",  # every later step depends on it
    "SearchPlan": "light",
    "StoryMatches": "light",
    "StoryCheck": "light",
    "RatingReading": "light",
    "ClaimAssessment": "reasoning",
    "RedTeamOutput": "reasoning",  # another model than the one that wrote the claims and the report
    "ReportText": "default",
}

# Tasks that wait out a temporary refusal (overloaded, HTTP 503, or too many requests a minute,
# HTTP 429): the first model is asked once more before moving on, and when every model failed, the
# temporarily refusing ones get a last round. A spent daily quota is never asked again.
# StoryCheck: the two models label the same image copies differently (2026-12-18: Gemini called
# 5-6 of 8 the same story, gpt-oss-120b 0-2), so the answer should depend less on who is busy.
# ClaimAssessment and ReportText: without an answer the text stays unjudged and the report is the
# fixed template (owner's decision, 2026-12-18, after a run in which no model answered).
BUSY_RETRY_TASKS = frozenset({"StoryCheck", "ClaimAssessment", "ReportText"})
BUSY_RETRY_DELAY_S = 5.0
LAST_ROUND_DELAY_S = 15.0
TEMPORARY_FAILURES = frozenset({"busy", "rate_limit"})

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _env_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _env_limits(name: str, default: dict[str, int]) -> dict[str, int]:
    """``model=number`` pairs separated by commas, on top of ``default``."""
    limits = dict(default)
    for item in _env_list(name, ()):
        model, _, number = (part.strip() for part in item.partition("="))
        if model and number.isdigit() and int(number) > 0:
            limits[model] = int(number)
        else:
            logger.warning("Ignoring %r in %s (expected model=number)", item, name)
    return limits


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        logger.warning("Ignoring non-numeric %s=%r; using %s", name, value, default)
        return default


def _env_optional_float(name: str) -> Optional[float]:
    value = os.getenv(name, "").strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        logger.warning("Ignoring non-numeric %s=%r; leaving it unset", name, value)
        return None


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        logger.warning("Ignoring non-integer %s=%r; using %s", name, value, default)
        return default


def _env_match_mode(name: str, default: CacheMatchMode) -> CacheMatchMode:
    value = os.getenv(name, "").strip().lower()
    if value == "and":
        return "and"
    if value == "or":
        return "or"
    if value:
        logger.warning("Ignoring %s=%r (expected 'and' or 'or'); using %s", name, value, default)
    return default


@dataclass(frozen=True)
class Settings:
    """All runtime settings, read once from the environment and ``.env``."""

    gemini_api_key: str
    openrouter_api_key: str
    openrouter_base_url: str
    cloudflare_api_token: str
    cloudflare_account_id: str
    cloudflare_reasoning_model: str
    cloudflare_light_model: str
    reasoning_model: str
    vision_model: str
    court_model: str
    openrouter_text_models: tuple[str, ...]
    openrouter_vision_models: tuple[str, ...]
    temperature: float
    gemini_temperature: Optional[float]
    request_timeout_s: float
    chroma_path: Path
    temp_workspace_path: Path
    embedding_model: str
    cache_match_mode: CacheMatchMode
    cache_phash_max_distance: int
    cache_cosine_min: float
    factcheck_api_key: str
    serper_api_key: str
    gemini_daily_limits: dict[str, int] = field(default_factory=dict, hash=False)

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
            openrouter_base_url=_env_str("OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL),
            cloudflare_api_token=os.getenv("CLOUDFLARE_API_TOKEN", "").strip(),
            cloudflare_account_id=os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip(),
            cloudflare_reasoning_model=_env_str("CLOUDFLARE_REASONING_MODEL", DEFAULT_CLOUDFLARE_REASONING_MODEL),
            cloudflare_light_model=_env_str("CLOUDFLARE_LIGHT_MODEL", DEFAULT_CLOUDFLARE_LIGHT_MODEL),
            reasoning_model=_env_str("REASONING_MODEL", DEFAULT_REASONING_MODEL),
            vision_model=_env_str("VISION_MODEL", DEFAULT_VISION_MODEL),
            court_model=_env_str("COURT_MODEL", DEFAULT_COURT_MODEL),
            openrouter_text_models=_env_list("OPENROUTER_TEXT_MODELS", DEFAULT_OPENROUTER_TEXT_MODELS),
            openrouter_vision_models=_env_list("OPENROUTER_VISION_MODELS", DEFAULT_OPENROUTER_VISION_MODELS),
            temperature=_env_float("LLM_TEMPERATURE", DEFAULT_TEMPERATURE),
            gemini_temperature=_env_optional_float("GEMINI_TEMPERATURE"),
            request_timeout_s=_env_float("LLM_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS),
            chroma_path=PROJECT_ROOT / "chroma_storage",
            temp_workspace_path=PROJECT_ROOT / "temp_workspace",
            embedding_model=_env_str("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            cache_match_mode=_env_match_mode("CACHE_MATCH_MODE", "and"),
            cache_phash_max_distance=_env_int(
                "CACHE_PHASH_MAX_DISTANCE", DEFAULT_CACHE_PHASH_MAX_DISTANCE
            ),
            cache_cosine_min=_env_float("CACHE_COSINE_MIN", DEFAULT_CACHE_COSINE_MIN),
            # Google Fact Check Tools API (free). A Gemini key works only if that API is enabled
            # on the same Google Cloud project; otherwise set a dedicated key.
            factcheck_api_key=(os.getenv("FACTCHECK_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip()),
            # Optional reverse image search (Google Lens via Serper.dev; free starter credits).
            serper_api_key=os.getenv("SERPER_API_KEY", "").strip(),
            gemini_daily_limits=_env_limits("GEMINI_DAILY_LIMITS", DEFAULT_GEMINI_DAILY_LIMITS),
        )

    @property
    def use_gemini(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def use_openrouter(self) -> bool:
        return bool(self.openrouter_api_key)

    @property
    def use_cloudflare(self) -> bool:
        return bool(self.cloudflare_api_token and self.cloudflare_account_id)


class LLMUnavailableError(RuntimeError):
    """Raised when every configured model failed (or none is configured)."""


Backend = tuple[str, BaseChatModel]


class LLMRouter:
    """Routes text and vision calls through the free cloud tiers (see the module docstring)."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    # Model factories -------------------------------------------------------------------

    def _gemini(self, model: str) -> BaseChatModel:
        from langchain_google_genai import ChatGoogleGenerativeAI

        s = self.settings
        temperature = s.temperature if s.gemini_temperature is None else s.gemini_temperature
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=s.gemini_api_key,
            temperature=temperature,
            timeout=s.request_timeout_s,
            max_retries=1,
        )

    def _cloudflare(self, model: str, timeout_s: Optional[float] = None) -> BaseChatModel:
        """Workers AI through its OpenAI-compatible endpoint."""
        from langchain_openai import ChatOpenAI

        s = self.settings
        return ChatOpenAI(
            model=model,
            base_url=CLOUDFLARE_BASE_URL.format(account_id=s.cloudflare_account_id),
            api_key=s.cloudflare_api_token,
            temperature=s.temperature,
            timeout=min(timeout_s or s.request_timeout_s, s.request_timeout_s),
            max_retries=0,  # a timeout already costs enough; the next provider is the retry
            extra_body={"max_tokens": CLOUDFLARE_MAX_TOKENS},
        )

    def _openrouter(self, models: tuple[str, ...]) -> BaseChatModel:
        """OpenAI-compatible client; extra models go to OpenRouter's own fallback list."""
        from langchain_openai import ChatOpenAI

        s = self.settings
        extra_body = {"models": list(models[1:])} if len(models) > 1 else None
        return ChatOpenAI(
            model=models[0],
            base_url=s.openrouter_base_url,
            api_key=s.openrouter_api_key,
            temperature=s.temperature,
            timeout=s.request_timeout_s,
            max_retries=1,
            extra_body=extra_body,
            default_headers={"X-Title": "OSINT Forensics MAS"},
        )

    def _gemini_backend(self, model: str) -> list[Backend]:
        return [(f"gemini:{model}", self._gemini(model))] if self.settings.use_gemini and model else []

    def _cloudflare_backend(self, model: str, timeout_s: Optional[float] = None) -> list[Backend]:
        return [(f"cloudflare:{model}", self._cloudflare(model, timeout_s))] if self.settings.use_cloudflare and model else []

    def _openrouter_backend(self, models: tuple[str, ...]) -> list[Backend]:
        if not (self.settings.use_openrouter and models):
            return []
        return [(f"openrouter:{'|'.join(models)}", self._openrouter(models))]

    def _chain(self, vision: bool, tier: Tier = "default") -> list[Backend]:
        """Backends for one call, in order; a provider without a key is left out."""
        s = self.settings
        if vision:
            return (
                self._gemini_backend(s.vision_model)
                + self._cloudflare_backend(s.cloudflare_light_model)
                + (self._gemini_backend(s.court_model) if s.court_model != s.vision_model else [])
                + self._openrouter_backend(s.openrouter_vision_models)
            )
        gemini = self._gemini_backend(s.reasoning_model)
        reserve = self._gemini_backend(s.court_model) if s.court_model != s.reasoning_model else []
        reserve += self._openrouter_backend(s.openrouter_text_models)
        reasoning = self._cloudflare_backend(s.cloudflare_reasoning_model)
        if tier == "light":
            light = self._cloudflare_backend(s.cloudflare_light_model, CLOUDFLARE_LIGHT_TIMEOUT_SECONDS)
            return gemini + reasoning + light + reserve
        if tier == "reasoning":
            return reasoning + gemini + reserve
        return gemini + reasoning + reserve

    def chain_labels(self, *, vision: bool = False, tier: Tier = "default") -> list[str]:
        """The ``provider:model`` order of a call, for display."""
        return [label for label, _ in self._chain(vision=vision, tier=tier)]

    # Invocation ------------------------------------------------------------------------

    @staticmethod
    def _encode_image(image_path: Path) -> tuple[str, str]:
        """Return (mime type, base64) for a vision call, downscaled to VLM_MAX_SIDE.

        The clean copy is a lossless PNG at full resolution (11 MB for a 12 MP photo); vision
        models do not need that much, and sending it made every vision call slow. Pixel
        forensics still reads the original file, so nothing is lost for them.
        """
        try:
            from PIL import Image

            with Image.open(image_path) as opened:
                image = opened.convert("RGB")
            image.thumbnail((VLM_MAX_SIDE, VLM_MAX_SIDE))
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=VLM_JPEG_QUALITY)
            return "image/jpeg", base64.b64encode(buffer.getvalue()).decode("ascii")
        except Exception as exc:
            logger.warning("Could not downscale %s for the vision model (%s); sending it as is", image_path, exc)
            mime_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
            return mime_type, base64.b64encode(image_path.read_bytes()).decode("ascii")

    @staticmethod
    def _build_message(prompt: str, image_path: Optional[Path]) -> HumanMessage:
        if image_path is None:
            return HumanMessage(content=prompt)
        mime_type, encoded = LLMRouter._encode_image(image_path)
        return HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}},
            ]
        )

    @staticmethod
    def _response_text(response: BaseMessage) -> str:
        content = response.content
        if isinstance(content, str):
            text = content
        else:
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
            text = "".join(parts)
        text = _THINK_BLOCK_RE.sub("", text).strip()
        if not text:
            raise ValueError("model returned an empty response")
        return text

    @staticmethod
    def json_mode_kwargs(label: str) -> dict[str, Any]:
        """Per-call options that make a backend answer with valid JSON, where it supports that.

        Gemini sometimes broke escapes inside Arabic JSON (2026-12-15); its JSON mode returns
        well-formed JSON. Cloudflare takes the OpenAI ``response_format``. OpenRouter's free models do not all support ``response_format``, so
        they get the prompt-only instruction as before.
        """
        if label.startswith("gemini:"):
            return {"response_mime_type": "application/json"}
        if label.startswith("cloudflare:"):
            return {"response_format": {"type": "json_object"}}
        return {}

    def invoke_with_fallback(
        self,
        prompt: str,
        image_path: Optional[Path] = None,
        *,
        tier: Tier = "default",
        json_mode: bool = False,
        retry_busy: bool = False,
    ) -> str:
        """Run ``prompt`` (with an optional image) and return the model's text.

        ``tier`` picks the order of the backends for text calls (see the module docstring).
        ``json_mode=True`` asks backends that support it for a JSON-only answer.
        ``retry_busy=True`` waits out temporary refusals (``TEMPORARY_FAILURES``): the first
        backend is asked a second time after a short wait, and when every backend failed, those
        that refused temporarily are asked once more. Other failures, such as a spent quota, move
        on at once.

        Backends are tried in order. Any exception
        (API error, quota, rate limit, timeout, empty answer) is logged as a warning and the
        same request goes to the next backend. Raises :class:`LLMUnavailableError` only when
        every backend failed; callers turn that into a ``status="failed"`` report.
        """
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        if image_path is not None:
            image_path = Path(image_path)
            if not image_path.is_file():
                raise FileNotFoundError(f"Image not found: {image_path}")

        message = self._build_message(prompt, image_path)
        chain = self._chain(vision=image_path is not None, tier=tier)
        if not chain:
            raise LLMUnavailableError("No LLM is configured: set GEMINI_API_KEY, the CLOUDFLARE_* pair or OPENROUTER_API_KEY")
        failures: list[str] = []
        refused: list[Backend] = []  # temporarily, so worth a last round
        in_last_round = False
        for position, (label, model) in enumerate(chain):
            try:
                extra = self.json_mode_kwargs(label) if json_mode else {}
                response = model.invoke([message], **extra)
                llm_usage.record_answer(label, response)
                text = self._response_text(response)
                if position == 0:
                    logger.info("LLM call (%s) served by %s", "vision" if image_path else tier, label)
                else:
                    logger.info("LLM call served by fallback %s", label)
                return text
            except Exception as exc:
                llm_usage.record_failure(label, exc)
                temporary = retry_busy and llm_usage.error_code(exc) in TEMPORARY_FAILURES
                wait_s = 0.0
                if temporary and position == 0:
                    chain.insert(1, chain[0])  # the loop reaches it next
                    wait_s = BUSY_RETRY_DELAY_S
                elif temporary and not in_last_round:
                    refused.append(chain[position])
                if refused and not in_last_round and position + 1 == len(chain):
                    chain += refused
                    in_last_round = True
                    wait_s = LAST_ROUND_DELAY_S
                next_label = chain[position + 1][0] if position + 1 < len(chain) else "nothing"
                logger.warning(
                    "Model %s failed (%s: %s); trying %s",
                    label,
                    type(exc).__name__,
                    str(exc)[:300],
                    next_label,
                )
                failures.append(f"{label}: {type(exc).__name__}: {str(exc)[:300]}")
                if wait_s:
                    time.sleep(wait_s)

        raise LLMUnavailableError("All LLM backends failed: " + " | ".join(failures))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, read once."""
    return Settings.from_env()


@lru_cache(maxsize=1)
def get_router() -> LLMRouter:
    """Process-wide router built from :func:`get_settings`."""
    return LLMRouter(get_settings())
