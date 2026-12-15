"""LLMRouter: court tier ordering, temperature, and fallback when cloud calls raise (no network)."""

from __future__ import annotations

import dataclasses
from typing import Any, List

import pytest
from langchain_core.messages import AIMessage

import config
from config import LLMRouter, Settings


class FakeModel:
    def __init__(self, name: str, log: List[str], fail: bool = False) -> None:
        self.name, self.log, self.fail = name, log, fail

    def invoke(self, messages: Any) -> AIMessage:
        self.log.append(self.name)
        if self.fail:
            raise RuntimeError(f"{self.name} rate limited")
        return AIMessage(content=f"answer from {self.name}")


def _settings(**overrides: Any) -> Settings:
    base = dataclasses.replace(
        config.Settings.from_env(),
        gemini_api_key="g",
        openrouter_api_key="",
        force_local_mode=False,
        reasoning_model="fast",
        court_model="strong",
    )
    return dataclasses.replace(base, **overrides)


def _router(monkeypatch: pytest.MonkeyPatch, log: List[str], failing: set[str], **overrides: Any) -> LLMRouter:
    router = LLMRouter(_settings(**overrides))
    monkeypatch.setattr(router, "_gemini", lambda model: FakeModel(f"gemini:{model}", log, f"gemini:{model}" in failing))
    monkeypatch.setattr(router, "_ollama", lambda model: FakeModel(f"ollama:{model}", log, f"ollama:{model}" in failing))
    return router


def test_court_tier_uses_the_strong_model_first(monkeypatch: pytest.MonkeyPatch) -> None:
    log: List[str] = []
    router = _router(monkeypatch, log, set())
    assert router.invoke_with_fallback("q", tier="court") == "answer from gemini:strong"
    assert router.invoke_with_fallback("q") == "answer from gemini:fast"


def test_court_falls_back_to_fast_model_then_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    log: List[str] = []
    router = _router(monkeypatch, log, {"gemini:strong", "gemini:fast"})
    answer = router.invoke_with_fallback("q", tier="court")
    assert log[:3] == ["gemini:strong", "gemini:fast", f"ollama:{router.settings.local_reasoning_model}"]
    assert answer.startswith("answer from ollama:")


def test_everything_failing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    log: List[str] = []
    s = _settings()
    failing = {"gemini:strong", "gemini:fast", f"ollama:{s.local_reasoning_model}", f"ollama:{s.local_reasoning_backup_model}"}
    router = _router(monkeypatch, log, failing)
    with pytest.raises(config.LLMUnavailableError):
        router.invoke_with_fallback("q", tier="court")


def test_default_temperature_is_zero() -> None:
    assert config.DEFAULT_TEMPERATURE == 0.0
