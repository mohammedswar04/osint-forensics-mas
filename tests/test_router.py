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
        reasoning_model="fast",
        court_model="strong",
    )
    return dataclasses.replace(base, **overrides)


def _router(monkeypatch: pytest.MonkeyPatch, log: List[str], failing: set[str], **overrides: Any) -> LLMRouter:
    router = LLMRouter(_settings(**overrides))
    monkeypatch.setattr(router, "_gemini", lambda model: FakeModel(f"gemini:{model}", log, f"gemini:{model}" in failing))
    monkeypatch.setattr(router, "_openrouter", lambda models: FakeModel("openrouter", log, "openrouter" in failing))
    return router


def test_court_tier_uses_the_strong_model_first(monkeypatch: pytest.MonkeyPatch) -> None:
    log: List[str] = []
    router = _router(monkeypatch, log, set())
    assert router.invoke_with_fallback("q", tier="court") == "answer from gemini:strong"
    assert router.invoke_with_fallback("q") == "answer from gemini:fast"


def test_court_falls_back_to_fast_model_then_openrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    log: List[str] = []
    router = _router(monkeypatch, log, {"gemini:strong", "gemini:fast"}, openrouter_api_key="o")
    answer = router.invoke_with_fallback("q", tier="court")
    assert log == ["gemini:strong", "gemini:fast", "openrouter"]
    assert answer == "answer from openrouter"


def test_everything_failing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    log: List[str] = []
    router = _router(monkeypatch, log, {"gemini:strong", "gemini:fast", "openrouter"}, openrouter_api_key="o")
    with pytest.raises(config.LLMUnavailableError):
        router.invoke_with_fallback("q", tier="court")


def test_no_key_raises_without_calling_any_model(monkeypatch: pytest.MonkeyPatch) -> None:
    log: List[str] = []
    router = _router(monkeypatch, log, set(), gemini_api_key="", openrouter_api_key="")
    with pytest.raises(config.LLMUnavailableError):
        router.invoke_with_fallback("q")
    assert log == []


def test_default_temperature_is_zero() -> None:
    assert config.DEFAULT_TEMPERATURE == 0.0
