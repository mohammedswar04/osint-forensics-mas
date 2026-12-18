"""Model usage recording and the admin dashboard's quota panel (no network)."""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
from typing import Any

import pytest
from langchain_core.messages import AIMessage

pytest.importorskip("flask")

import config  # noqa: E402
from config import LLMRouter  # noqa: E402
from core import llm_usage  # noqa: E402
from web import app as web_app  # noqa: E402
from web import model_quota  # noqa: E402

GEMINI_DAILY = RuntimeError(
    "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: free_tier_requests, limit: 20, model: gemini-3.6-flash, "
    "description: Generate content requests per day limit exceeded on Free Tier."
)

REAL_CHECK = llm_usage.gemini_quota_open  # conftest replaces it in every test


def _settings(**overrides: Any) -> config.Settings:
    values = dict(
        gemini_api_key="g", openrouter_api_key="o", cloudflare_api_token="c", cloudflare_account_id="a",
        reasoning_model="lite", vision_model="lite", court_model="strong", cloudflare_reasoning_model="think",
        cloudflare_light_model="gemma", openrouter_text_models=("free-a", "free-b"), openrouter_vision_models=("free-a",),
        gemini_daily_limits={},
    )
    return dataclasses.replace(config.Settings.from_env(), **{**values, **overrides})


def _pools(**overrides: Any) -> list[dict[str, Any]]:
    return model_quota.model_quotas(_settings(**overrides))["pools"]


def _answer(**metadata: Any) -> AIMessage:
    return AIMessage(content="ok", response_metadata=metadata)


def test_router_records_answers_and_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    class Model:
        def __init__(self, result: Any) -> None:
            self.result = result

        def invoke(self, messages: Any) -> AIMessage:
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

    router = LLMRouter(_settings())
    monkeypatch.setattr(router, "_gemini", lambda model: Model(RuntimeError("503 UNAVAILABLE")))
    monkeypatch.setattr(router, "_cloudflare", lambda model, timeout_s=None: Model(_answer(token_usage={"neurons": 12.5})))
    monkeypatch.setattr(router, "_openrouter", lambda models: Model(_answer()))
    assert router.invoke_with_fallback("q") == "ok"
    assert llm_usage.usage_today("gemini")["lite"] == llm_usage.ModelUsage(0, 1, 0.0, "busy")
    assert llm_usage.usage_today("cloudflare")["think"] == llm_usage.ModelUsage(1, 0, 12.5, "ok")


def test_cloudflare_models_share_one_neuron_quota() -> None:
    llm_usage.record_answer("cloudflare:think", _answer(token_usage={"neurons": 2000}))
    llm_usage.record_answer("cloudflare:gemma", _answer(token_usage={"neurons": 500.5}))
    pool = next(p for p in _pools() if p["unit"] == "neurons")
    assert (pool["remaining"], pool["percent"], len(pool["models"])) == (7499, 74, 2)
    llm_usage.record_failure("cloudflare:think", RuntimeError("429 you have used up your daily free allocation of 10,000 neurons"))
    assert next(p for p in _pools() if p["unit"] == "neurons")["percent"] == 0


def test_gemini_limit_is_unknown_until_set_or_learned() -> None:
    llm_usage.record_answer("gemini:lite", _answer())
    assert _pools()[0]["percent"] is None
    assert _pools(gemini_daily_limits={"lite": 4})[0]["percent"] == 75
    llm_usage.record_failure("gemini:strong", GEMINI_DAILY)
    strong = _pools()[1]
    assert (strong["remaining"], strong["limit"], strong["level"]) == (0, 20, "bad")
    assert _pools()[0]["percent"] is None  # each Gemini model has its own quota


def test_a_per_minute_limit_does_not_mark_the_day_as_spent() -> None:
    llm_usage.record_failure("gemini:lite", RuntimeError("429 RESOURCE_EXHAUSTED limit: 15, requests per minute"))
    assert llm_usage.learned_quota("gemini", "lite") == llm_usage.Quota()
    assert llm_usage.usage_today("gemini")["lite"].last_state == "rate_limit"


def test_openrouter_uses_the_providers_own_figure(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _pools()[-1]["percent"] is None
    monkeypatch.setattr(llm_usage, "openrouter_free_requests", lambda base_url, api_key: (10, 50))
    pool = _pools()[-1]
    assert (pool["percent"], pool["level"], pool["exact"]) == (20, "warn", True)
    llm_usage.record_answer("openrouter:free-a|free-b", _answer(model_name="free-b"))
    assert [m["answered"] for m in _pools()[-1]["models"]] == [0, 1]


def test_quota_days_end_at_pacific_midnight_for_gemini_and_utc_for_the_others() -> None:
    now = datetime(2026, 12, 18, 7, 0, tzinfo=timezone.utc)
    assert (llm_usage.quota_day("gemini", now), llm_usage.quota_day("cloudflare", now)) == ("2026-12-17", "2026-12-18")
    assert (llm_usage.seconds_to_reset("gemini", now), llm_usage.seconds_to_reset("openrouter", now)) == (3600, 17 * 3600)


def test_every_routed_task_has_a_label() -> None:
    assert set(config.TASK_TIERS) <= set(model_quota.TASK_LABELS)


def test_a_storage_error_never_breaks_a_call(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    monkeypatch.setattr(llm_usage, "DB_PATH", tmp_path)  # a folder, not a file
    llm_usage.record_answer("gemini:lite", _answer())
    llm_usage.record_failure("gemini:lite", GEMINI_DAILY)
    assert llm_usage.usage_today("gemini") == {}


def test_invalid_limit_entries_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_DAILY_LIMITS", "lite=500, broken, x=abc")
    assert config.Settings.from_env().gemini_daily_limits == {**config.DEFAULT_GEMINI_DAILY_LIMITS, "lite": 500}


@pytest.mark.parametrize(("lang", "title"), [("ar", "نماذج الذكاء الاصطناعي"), ("en", "AI models")])
def test_admin_page_shows_the_panel_without_keys(monkeypatch: pytest.MonkeyPatch, lang: str, title: str) -> None:
    class Cases:
        def list_cases(self, query: str = "") -> list[Any]:
            return []

        def list_saved_cases(self) -> list[Any]:
            return []

    settings = _settings(
        gemini_api_key="secret-g", openrouter_api_key="secret-o", cloudflare_api_token="secret-c", cloudflare_account_id="secret-a"
    )
    monkeypatch.setattr(web_app.jobs, "get_shared_cache_manager", lambda: Cases())
    monkeypatch.setattr(model_quota, "get_settings", lambda: settings)
    monkeypatch.setattr(web_app, "ADMIN_CODE", "")
    client = web_app.app.test_client()
    client.set_cookie("lang", lang)
    page = client.get("/admin").get_data(as_text=True)
    assert title in page and "Cloudflare Workers AI" in page and "secret-" not in page


@pytest.mark.parametrize(
    ("status", "text", "expected"),
    [
        (429, str(GEMINI_DAILY), False),
        (400, "Role 'quota-check' is not supported.", True),
        (429, "limit: 15, requests per minute", None),
        (400, "API key not valid", None),
        (503, "UNAVAILABLE", None),
    ],
)
def test_google_is_asked_once_an_hour_whether_the_quota_is_spent(
    monkeypatch: pytest.MonkeyPatch, status: int, text: str, expected: Any
) -> None:
    sent: list[Any] = []

    class Response:
        status_code = status

    Response.text = text

    def post(url: str, **kwargs: Any) -> Response:
        sent.append((url, kwargs["headers"]))
        return Response()

    monkeypatch.setattr(llm_usage.requests, "post", post)
    monkeypatch.setattr(llm_usage, "GEMINI_CHECK_GAP_S", 0.0)
    assert [REAL_CHECK("strong", "key") for _ in range(2)] == [expected] * 2
    assert len(sent) == (3 if expected else 1) and "key" not in sent[0][0]
    assert llm_usage.learned_quota("gemini", "strong") == (llm_usage.Quota(20, True) if expected is False else llm_usage.Quota())


def test_one_request_let_through_does_not_hide_a_spent_quota(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = [True, False]
    monkeypatch.setattr(llm_usage, "_gemini_check", lambda model, api_key: answers.pop(0))
    monkeypatch.setattr(llm_usage, "GEMINI_CHECK_GAP_S", 0.0)
    assert REAL_CHECK("strong", "key") is False


def test_a_quota_spent_on_another_server_shows_as_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    def check(model: str, api_key: str) -> bool:
        if model == "strong":
            llm_usage._remember_spent("gemini", model, str(GEMINI_DAILY))
        return model != "strong"

    monkeypatch.setattr(llm_usage, "gemini_quota_open", check)
    lite, strong = _pools(gemini_daily_limits={"lite": 10, "strong": 20})[:2]
    assert (strong["remaining"], strong["exact"], strong["open"]) == (0, True, False)
    assert (lite["remaining"], lite["exact"], lite["open"]) == (10, False, True)
