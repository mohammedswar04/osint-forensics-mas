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
        cloudflare_api_token="",
        cloudflare_account_id="",
        reasoning_model="fast",
        court_model="strong",
    )
    return dataclasses.replace(base, **overrides)


def _router(monkeypatch: pytest.MonkeyPatch, log: List[str], failing: set[str], **overrides: Any) -> LLMRouter:
    router = LLMRouter(_settings(**overrides))
    monkeypatch.setattr(router, "_gemini", lambda model: FakeModel(f"gemini:{model}", log, f"gemini:{model}" in failing))
    monkeypatch.setattr(
        router, "_cloudflare", lambda model, timeout_s=None: FakeModel(f"cloudflare:{model}", log, f"cloudflare:{model}" in failing)
    )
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


ALL_KEYS = {
    "openrouter_api_key": "o",
    "cloudflare_api_token": "c",
    "cloudflare_account_id": "a",
    "cloudflare_reasoning_model": "think",
    "cloudflare_light_model": "gemma",
}


@pytest.mark.parametrize(
    ("tier", "vision", "expected"),
    [
        ("default", False, ["gemini:fast", "cloudflare:think", "openrouter"]),
        ("court", False, ["gemini:strong", "gemini:fast", "cloudflare:think", "openrouter"]),
        ("reasoning", False, ["cloudflare:think", "gemini:fast", "openrouter"]),
        ("light", False, ["gemini:fast", "cloudflare:think", "cloudflare:gemma", "openrouter"]),
        ("default", True, ["gemini:look", "cloudflare:gemma", "openrouter"]),
    ],
)
def test_each_tier_has_its_own_order_and_openrouter_is_last(
    monkeypatch: pytest.MonkeyPatch, tier: Any, vision: bool, expected: List[str]
) -> None:
    router = _router(monkeypatch, [], set(), vision_model="look", **ALL_KEYS)
    assert [label.split(":google/")[0] for label, _ in router._chain(vision=vision, tier=tier)] == expected


def test_cloudflare_needs_both_the_token_and_the_account(monkeypatch: pytest.MonkeyPatch) -> None:
    router = _router(monkeypatch, [], set(), **{**ALL_KEYS, "cloudflare_account_id": ""})
    labels = [label for tier in ("light", "reasoning") for label, _ in router._chain(vision=False, tier=tier)]
    assert not any(label.startswith("cloudflare:") for label in labels)


def test_gemma_gets_a_short_timeout_for_light_text_tasks_only(monkeypatch: pytest.MonkeyPatch) -> None:
    router = LLMRouter(_settings(**ALL_KEYS))
    timeouts: List[Any] = []
    monkeypatch.setattr(router, "_gemini", lambda model: FakeModel(model, []))
    monkeypatch.setattr(router, "_openrouter", lambda models: FakeModel("openrouter", []))

    def cloudflare(model: str, timeout_s: Any = None) -> FakeModel:
        timeouts.append((model, timeout_s))
        return FakeModel(model, [])

    monkeypatch.setattr(router, "_cloudflare", cloudflare)
    router._chain(vision=False, tier="light")
    assert ("gemma", config.CLOUDFLARE_LIGHT_TIMEOUT_SECONDS) in timeouts and ("think", None) in timeouts
    timeouts.clear()
    router._chain(vision=True)
    assert timeouts == [("gemma", None)]


def test_every_task_goes_to_its_assigned_tier() -> None:
    from agents import claim_agent, decision, invoke_structured, osint_agent, text_osint

    models = {
        m.__name__: m
        for m in (
            claim_agent.ClaimExtraction, claim_agent.ClaimAssessment, osint_agent.SearchPlan, osint_agent.StoryCheck,
            text_osint.StoryMatches, decision.RedTeamOutput, decision.ReportText,
        )
    }
    assert set(models) == set(config.TASK_TIERS)  # a renamed answer model must not lose its route silently

    class Recorder:
        def invoke_with_fallback(self, prompt: str, *, tier: str, **_: Any) -> str:
            seen.append(tier)
            raise config.LLMUnavailableError("stop")

    for name, model in models.items():
        seen: List[str] = []
        with pytest.raises(config.LLMUnavailableError):
            invoke_structured("q", model, router=Recorder())  # type: ignore[arg-type]
        assert seen == [config.TASK_TIERS[name]]


def test_default_temperature_is_zero() -> None:
    assert config.DEFAULT_TEMPERATURE == 0.0
