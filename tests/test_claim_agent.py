"""Claim-verification agent with the LLM and all searches mocked."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

import agents.claim_agent as claim_mod
from agents.claim_agent import (
    CheckableClaim,
    ClaimAssessment,
    ClaimExtraction,
    SourceJudgement,
    claim_agent,
)

STATEMENT = CheckableClaim(
    statement_ar="سوني سجّلت براءة اختراع باسم Adaptive Super Resolution",
    statement_en="Sony filed a patent named Adaptive Super Resolution",
    query_ar="سوني براءة اختراع Adaptive Super Resolution",
    query_en="Sony patent Adaptive Super Resolution",
)
FACT_CHECK = {
    "kind": "fact_check",
    "title": "No, Sony did not patent this",
    "url": "https://factcheck.example.org/sony",
    "snippet": "Rating: False",
    "publisher": "Example Fact Check",
    "rating": "False",
    "date": "2026-12-01",
}
NEWS = {
    "kind": "news",
    "title": "Sony patent spotted",
    "url": "https://news.example.org/sony",
    "snippet": "A patent filing ...",
    "publisher": "Example News",
    "date": "2026-11-30",
}


def _state() -> Dict[str, Any]:
    return {"case_id": "t", "claim_text": "سوني قد تكون وجدت السر الذي يجعل PS6 يشغّل الألعاب بدقة 4K", "source_metadata": {}}


def _mock_llm(monkeypatch: pytest.MonkeyPatch, extraction: ClaimExtraction, assessment: ClaimAssessment) -> List[str]:
    calls: List[str] = []

    def fake(prompt: str, model: Any, image_path: Any = None, router: Any = None, **kwargs: Any) -> Any:
        calls.append(model.__name__)
        return extraction if model is ClaimExtraction else assessment

    monkeypatch.setattr(claim_mod, "invoke_structured", fake)
    return calls


def test_refuted_by_fact_check_and_invented_urls_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_llm(
        monkeypatch,
        ClaimExtraction(claims=[STATEMENT]),
        ClaimAssessment(
            status="refuted",
            confidence=0.8,
            explanation_ar="جهة تدقيق نفت ذلك.",
            sources=[
                SourceJudgement(url=FACT_CHECK["url"], stance="refutes", note_ar="تنفي"),
                SourceJudgement(url="https://invented.example.org/x", stance="supports", note_ar="مختلق"),
            ],
        ),
    )
    monkeypatch.setattr(claim_mod, "search_fact_checks", lambda q, lang: [FACT_CHECK])
    monkeypatch.setattr(claim_mod, "search_web", lambda q: [NEWS])

    report = claim_agent(_state())["claim_report"]
    assert report["status"] == "completed"
    assert report["overall"] == "refuted"
    assert report["refuted_by_fact_check"] is True
    urls = [s["url"] for s in report["claims"][0]["sources"]]
    assert urls == [FACT_CHECK["url"]]
    assert any("not retrieved" in e for e in report["errors"])


def test_no_sources_means_unverified_not_false(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _mock_llm(monkeypatch, ClaimExtraction(claims=[STATEMENT]), ClaimAssessment(status="refuted", confidence=0.9, explanation_ar="x"))
    monkeypatch.setattr(claim_mod, "search_fact_checks", lambda q, lang: [])
    monkeypatch.setattr(claim_mod, "search_web", lambda q: [])

    report = claim_agent(_state())["claim_report"]
    assert report["overall"] == "unverified"
    assert "ClaimAssessment" not in calls  # nothing to assess, so the model is not asked


def test_verdict_without_a_cited_source_is_downgraded(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_llm(monkeypatch, ClaimExtraction(claims=[STATEMENT]), ClaimAssessment(status="supported", confidence=0.9, explanation_ar="x"))
    monkeypatch.setattr(claim_mod, "search_fact_checks", lambda q, lang: [])
    monkeypatch.setattr(claim_mod, "search_web", lambda q: [NEWS])

    report = claim_agent(_state())["claim_report"]
    assert report["claims"][0]["status"] == "unverified"


def test_all_searches_failing_is_a_failed_report(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_llm(monkeypatch, ClaimExtraction(claims=[STATEMENT]), ClaimAssessment(status="unverified", confidence=0.0, explanation_ar="x"))

    def boom(*args: Any) -> Any:
        raise RuntimeError("network down")

    monkeypatch.setattr(claim_mod, "search_fact_checks", boom)
    monkeypatch.setattr(claim_mod, "search_web", boom)
    assert claim_agent(_state())["claim_report"]["status"] == "failed"


def test_opinion_post_is_not_checkable(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_llm(monkeypatch, ClaimExtraction(claims=[], not_checkable_reason_ar="سؤال رأي."), ClaimAssessment(status="unverified", confidence=0, explanation_ar="x"))
    report = claim_agent(_state())["claim_report"]
    assert report["overall"] == "not_checkable"
    assert report["status"] == "completed"


def test_llm_failure_does_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("rate limited")

    monkeypatch.setattr(claim_mod, "invoke_structured", fail)
    assert claim_agent(_state())["claim_report"]["status"] == "failed"
