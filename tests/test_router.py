"""LLMRouter: order of the models, temperature, and fallback when cloud calls raise (no network)."""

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


def test_the_small_quotas_are_used_only_after_the_base_models_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    log: List[str] = []
    failing = {"gemini:fast", "cloudflare:think", "gemini:strong"}
    router = _router(monkeypatch, log, failing, **ALL_KEYS)
    assert router.invoke_with_fallback("q") == "answer from openrouter"
    assert log == ["gemini:fast", "cloudflare:think", "gemini:strong", "openrouter"]


def test_everything_failing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    log: List[str] = []
    router = _router(monkeypatch, log, {"gemini:strong", "gemini:fast", "openrouter"}, openrouter_api_key="o")
    with pytest.raises(config.LLMUnavailableError):
        router.invoke_with_fallback("q")
    assert log[-1] == "openrouter"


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
        ("default", False, ["gemini:fast", "cloudflare:think", "gemini:strong", "openrouter"]),
        ("reasoning", False, ["cloudflare:think", "gemini:fast", "gemini:strong", "openrouter"]),
        ("light", False, ["gemini:fast", "cloudflare:think", "cloudflare:gemma", "gemini:strong", "openrouter"]),
        ("default", True, ["gemini:look", "cloudflare:gemma", "gemini:strong", "openrouter"]),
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
            osint_agent.RatingReading, text_osint.StoryMatches, decision.RedTeamOutput, decision.ReportText,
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


class FlakyModel(FakeModel):
    """Raises the given errors in turn, then answers."""

    def __init__(self, name: str, log: List[str], errors: List[str]) -> None:
        super().__init__(name, log)
        self.errors = errors

    def invoke(self, messages: Any, **_: Any) -> AIMessage:
        self.log.append(self.name)
        if self.errors:
            raise RuntimeError(self.errors.pop(0))
        return AIMessage(content=f"answer from {self.name}")


@pytest.mark.parametrize(
    ("errors", "retry_busy", "asked", "waits"),
    [
        (["503 UNAVAILABLE"], True, ["gemini", "gemini"], 1),
        (["503 UNAVAILABLE", "503 UNAVAILABLE"], True, ["gemini", "gemini", "cloudflare"], 1),
        (["Error code: 429"], True, ["gemini", "gemini"], 1),
        (["429 RESOURCE_EXHAUSTED requests per day"], True, ["gemini", "cloudflare"], 0),
        (["503 UNAVAILABLE"], False, ["gemini", "cloudflare"], 0),
    ],
)
def test_a_busy_first_model_is_asked_once_more_only_on_request(
    monkeypatch: pytest.MonkeyPatch, errors: List[str], retry_busy: bool, asked: List[str], waits: int
) -> None:
    log: List[str] = []
    slept: List[float] = []
    router = LLMRouter(_settings(cloudflare_api_token="c", cloudflare_account_id="a"))
    gemini = FlakyModel("gemini", log, list(errors))
    monkeypatch.setattr(router, "_gemini", lambda model: gemini)
    monkeypatch.setattr(router, "_cloudflare", lambda model, timeout_s=None: FlakyModel("cloudflare", log, []))
    monkeypatch.setattr(config.time, "sleep", slept.append)
    assert router.invoke_with_fallback("q", tier="light", retry_busy=retry_busy) == f"answer from {asked[-1]}"
    assert log == asked and slept == [config.BUSY_RETRY_DELAY_S] * waits


@pytest.mark.parametrize(
    ("gemini_errors", "cloudflare_errors", "asked", "slept_s"),
    [
        # Both base models refuse for a moment; the last round reaches the first again.
        (["503 UNAVAILABLE"] * 2, ["Error code: 429"], ["gemini", "gemini", "cloudflare", "gemini"], [5.0, 15.0]),
        # Nobody answers: one last round, then the call fails.
        (["503 UNAVAILABLE"] * 9, ["Error code: 429"] * 9, ["gemini", "gemini", "cloudflare", "gemini", "cloudflare"], [5.0, 15.0]),
        # A spent quota or a broken answer is not asked again.
        (["429 RESOURCE_EXHAUSTED requests per day"] * 9, ["bad request"] * 9, ["gemini", "cloudflare"], []),
        (["429 RESOURCE_EXHAUSTED requests per day"] * 9, ["Error code: 429"], ["gemini", "cloudflare", "cloudflare"], [15.0]),
    ],
)
def test_temporary_refusals_get_one_last_round(
    monkeypatch: pytest.MonkeyPatch, gemini_errors: List[str], cloudflare_errors: List[str], asked: List[str], slept_s: List[float]
) -> None:
    log: List[str] = []
    slept: List[float] = []
    router = LLMRouter(_settings(cloudflare_api_token="c", cloudflare_account_id="a"))
    gemini, cloudflare = FlakyModel("gemini", log, list(gemini_errors)), FlakyModel("cloudflare", log, list(cloudflare_errors))
    monkeypatch.setattr(router, "_chain", lambda vision, tier: [("gemini:g", gemini), ("cloudflare:c", cloudflare)])
    monkeypatch.setattr(config.time, "sleep", slept.append)
    if len(cloudflare_errors) > 1:
        with pytest.raises(config.LLMUnavailableError):
            router.invoke_with_fallback("q", retry_busy=True)
    else:
        assert router.invoke_with_fallback("q", retry_busy=True) == f"answer from {asked[-1]}"
    assert log == asked and slept == slept_s


def test_the_tasks_that_wait_out_a_busy_model() -> None:
    from agents import invoke_structured
    from agents.claim_agent import ClaimAssessment
    from agents.decision import ReportText
    from agents.osint_agent import SearchPlan, StoryCheck

    seen: List[bool] = []

    class Router:
        def invoke_with_fallback(self, prompt: str, *, retry_busy: bool, **_: Any) -> str:
            seen.append(retry_busy)
            raise config.LLMUnavailableError("stop")

    for task in (StoryCheck, ClaimAssessment, ReportText, SearchPlan):
        with pytest.raises(config.LLMUnavailableError):
            invoke_structured("q", task, router=Router())  # type: ignore[arg-type]
    assert seen == [True, True, True, False]
