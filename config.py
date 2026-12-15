"""Project settings and the zero-cost hybrid LLM/VLM router.

Every LLM call in the project goes through :meth:`LLMRouter.invoke_with_fallback`. Agents
never instantiate provider clients themselves.

Routing (each step runs only if the previous one raised, timed out or answered empty):
    court  -> Gemini COURT_MODEL -> then the text chain below (tier name kept for .env compatibility)
    text   -> Gemini -> OpenRouter (free models) -> Ollama qwen2.5:14b -> Ollama llama3.1:8b
    vision -> Gemini -> OpenRouter (free vision models) -> Ollama llama3.2-vision

The red team and the report writer reason over the whole evidence matrix, so they get a
stronger model; every other step keeps the fast one. The verdict itself is computed by fixed
rules (agents/decision.py), not by any model.

Model IDs are constants here and can be overridden from ``.env``. Providers retire models;
check that these IDs are still served before relying on them (see requirements.md, NFR-1.6).
"""

from __future__ import annotations

import base64
import logging
import mimetypes
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage

logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

# Gemini (primary for text and vision). gemini-3.5-flash-lite answers in ~2 s.
DEFAULT_REASONING_MODEL = "gemini-3.5-flash-lite"
DEFAULT_VISION_MODEL = "gemini-3.5-flash-lite"
# Stronger model for the red team and the report writer; checked to be served on 2026-12-12.
DEFAULT_COURT_MODEL = "gemini-3.5-flash"

# OpenRouter free models (second cloud tier). OpenRouter tries them in order through its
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

# Local Ollama fallbacks.
DEFAULT_LOCAL_REASONING_MODEL = "qwen2.5:14b"
DEFAULT_LOCAL_REASONING_BACKUP_MODEL = "llama3.1:8b"
DEFAULT_LOCAL_VISION_MODEL = "llama3.2-vision"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"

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
Tier = Literal["default", "court"]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _env_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    logger.warning("Ignoring unrecognised boolean %s=%r; using %s", name, value, default)
    return default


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
    ollama_base_url: str
    force_local_mode: bool
    reasoning_model: str
    vision_model: str
    court_model: str
    openrouter_text_models: tuple[str, ...]
    openrouter_vision_models: tuple[str, ...]
    local_reasoning_model: str
    local_reasoning_backup_model: str
    local_vision_model: str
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

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
            openrouter_base_url=_env_str("OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL),
            ollama_base_url=_env_str("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
            force_local_mode=_env_bool("FORCE_LOCAL_MODE", False),
            reasoning_model=_env_str("REASONING_MODEL", DEFAULT_REASONING_MODEL),
            vision_model=_env_str("VISION_MODEL", DEFAULT_VISION_MODEL),
            court_model=_env_str("COURT_MODEL", DEFAULT_COURT_MODEL),
            openrouter_text_models=_env_list("OPENROUTER_TEXT_MODELS", DEFAULT_OPENROUTER_TEXT_MODELS),
            openrouter_vision_models=_env_list("OPENROUTER_VISION_MODELS", DEFAULT_OPENROUTER_VISION_MODELS),
            local_reasoning_model=_env_str("LOCAL_REASONING_MODEL", DEFAULT_LOCAL_REASONING_MODEL),
            local_reasoning_backup_model=_env_str(
                "LOCAL_REASONING_BACKUP_MODEL", DEFAULT_LOCAL_REASONING_BACKUP_MODEL
            ),
            local_vision_model=_env_str("LOCAL_VISION_MODEL", DEFAULT_LOCAL_VISION_MODEL),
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
        )

    @property
    def use_gemini(self) -> bool:
        return bool(self.gemini_api_key) and not self.force_local_mode

    @property
    def use_openrouter(self) -> bool:
        return bool(self.openrouter_api_key) and not self.force_local_mode


class LLMUnavailableError(RuntimeError):
    """Raised when every cloud model and every local fallback failed."""


Backend = tuple[str, BaseChatModel]


class LLMRouter:
    """Routes text and vision calls through free cloud tiers with a local Ollama fallback."""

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

    def _ollama(self, model: str) -> BaseChatModel:
        from langchain_ollama import ChatOllama

        s = self.settings
        return ChatOllama(
            model=model,
            base_url=s.ollama_base_url,
            temperature=s.temperature,
            client_kwargs={"timeout": s.request_timeout_s},
        )

    def cloud_reasoning_backends(self) -> list[Backend]:
        s = self.settings
        backends: list[Backend] = []
        if s.use_gemini:
            backends.append((f"gemini:{s.reasoning_model}", self._gemini(s.reasoning_model)))
        if s.use_openrouter and s.openrouter_text_models:
            label = f"openrouter:{'|'.join(s.openrouter_text_models)}"
            backends.append((label, self._openrouter(s.openrouter_text_models)))
        return backends

    def cloud_vision_backends(self) -> list[Backend]:
        s = self.settings
        backends: list[Backend] = []
        if s.use_gemini:
            backends.append((f"gemini:{s.vision_model}", self._gemini(s.vision_model)))
        if s.use_openrouter and s.openrouter_vision_models:
            label = f"openrouter:{'|'.join(s.openrouter_vision_models)}"
            backends.append((label, self._openrouter(s.openrouter_vision_models)))
        return backends

    def get_local_reasoning_llms(self) -> list[Backend]:
        """Local text models in fallback order, each paired with a label for logging."""
        s = self.settings
        return [
            (f"ollama:{s.local_reasoning_model}", self._ollama(s.local_reasoning_model)),
            (f"ollama:{s.local_reasoning_backup_model}", self._ollama(s.local_reasoning_backup_model)),
        ]

    def get_local_vision_llm(self) -> BaseChatModel:
        return self._ollama(self.settings.local_vision_model)

    def _chain(self, vision: bool, tier: Tier = "default") -> list[Backend]:
        s = self.settings
        if vision:
            local: list[Backend] = [(f"ollama:{s.local_vision_model}", self.get_local_vision_llm())]
            return self.cloud_vision_backends() + local
        chain = self.cloud_reasoning_backends() + self.get_local_reasoning_llms()
        if tier == "court" and s.use_gemini and s.court_model and s.court_model != s.reasoning_model:
            # If the stronger model is rate-limited, the call still runs on the usual chain.
            chain.insert(0, (f"gemini:{s.court_model}", self._gemini(s.court_model)))
        return chain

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
    def json_mode_kwargs(label: str) -> dict[str, str]:
        """Per-call options that make a backend answer with valid JSON, where it supports that.

        Gemini sometimes broke escapes inside Arabic JSON (2026-12-15); its JSON mode and
        Ollama's ``format="json"`` return well-formed JSON. OpenRouter's free models do not all
        support ``response_format``, so they get the prompt-only instruction as before.
        """
        if label.startswith("gemini:"):
            return {"response_mime_type": "application/json"}
        if label.startswith("ollama:"):
            return {"format": "json"}
        return {}

    def invoke_with_fallback(
        self, prompt: str, image_path: Optional[Path] = None, *, tier: Tier = "default", json_mode: bool = False
    ) -> str:
        """Run ``prompt`` (with an optional image) and return the model's text.

        ``tier="court"`` puts the stronger court model first (text calls only).
        ``json_mode=True`` asks backends that support it for a JSON-only answer.

        Backends are tried in order: Gemini, OpenRouter, then local Ollama. Any exception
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
        failures: list[str] = []
        for position, (label, model) in enumerate(chain):
            try:
                extra = self.json_mode_kwargs(label) if json_mode else {}
                text = self._response_text(model.invoke([message], **extra))
                if position == 0:
                    logger.debug("LLM call served by %s", label)
                else:
                    logger.info("LLM call served by fallback %s", label)
                return text
            except Exception as exc:
                next_label = chain[position + 1][0] if position + 1 < len(chain) else "nothing"
                logger.warning(
                    "Model %s failed (%s: %s); trying %s",
                    label,
                    type(exc).__name__,
                    str(exc)[:300],
                    next_label,
                )
                failures.append(f"{label}: {type(exc).__name__}: {str(exc)[:300]}")

        raise LLMUnavailableError("All LLM backends failed: " + " | ".join(failures))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, read once."""
    return Settings.from_env()


@lru_cache(maxsize=1)
def get_router() -> LLMRouter:
    """Process-wide router built from :func:`get_settings`."""
    return LLMRouter(get_settings())
