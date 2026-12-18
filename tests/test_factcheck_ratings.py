"""Fact-checkers' ratings: denials, other languages and unreadable ones (EVIDENCE_RULES amendment 14)."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from agents import osint_agent
from core.evidence import UNCLEAR_RATING, _osint_items, known_rating_kind, rating_kind


@pytest.mark.parametrize(
    ("rating", "title", "kind"),
    [
        ("Untrue", "", "factcheck_match_false"),
        ("Inaccurate", "", "factcheck_match_false"),
        ("Not entirely accurate", "", "factcheck_match_false"),
        ("غير حقيقي", "", "factcheck_match_false"),
        ("غير دقيق", "", "factcheck_match_false"),
        ("Mostly true", "", "factcheck_match_true"),
        ("Mostly false", "", "factcheck_match_false"),
        ("Half True", "", UNCLEAR_RATING),
        ("صحيح جزئياً", "", UNCLEAR_RATING),
        ("False", "No, this is not a true photo", "factcheck_match_false"),
        ("False", "Is it true? The photo was altered", "factcheck_match_altered"),
        ("Unaltered", "", None),
        ("غير معدلة", "", None),
        ("Большей частью правда", "", None),
        ("Verdadero", "", None),
        ("", "Altered photo of a ship", None),
    ],
)
def test_fixed_words(rating: str, title: str, kind: Any) -> None:
    assert known_rating_kind(rating, title) == kind
    assert rating_kind(rating, title) == (kind or UNCLEAR_RATING)


def _match(rating: str) -> Dict[str, Any]:
    return {"rating": rating, "title": "", "claim_text": "x", "publisher": "P", "review_url": "https://a.example/1", "story": "same_story"}


def _answer(monkeypatch: pytest.MonkeyPatch, *ratings: Dict[str, Any]) -> None:
    monkeypatch.setattr(osint_agent, "invoke_structured", lambda prompt, model, **_: model(ratings=list(ratings)))


def test_a_foreign_rating_is_translated_and_a_known_one_keeps_its_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(
        monkeypatch,
        {"index": 0, "meaning": "true", "same_claim": True},  # the fixed words win
        {"index": 1, "rating_ar": "صحيح في معظمه", "meaning": "true", "same_claim": True},
        {"index": 9, "meaning": "false", "same_claim": True},
    )
    matches = [_match("False"), _match("Большей частью правда")]
    assert osint_agent.read_ratings("x", matches) is None
    assert [m["rating_kind"] for m in matches] == ["factcheck_match_false", "factcheck_match_true"]
    item = _osint_items({"factcheck_image_matches": matches[1:]})[0]
    assert item.stance["Authentic"] == "+" and "صحيح في معظمه" in item.statement_ar


@pytest.mark.parametrize("rating", ["True", "False"])
def test_a_review_of_another_claim_is_neutral(monkeypatch: pytest.MonkeyPatch, rating: str) -> None:
    _answer(monkeypatch, {"index": 0, "meaning": "unknown", "same_claim": False})
    matches = [_match(rating)]
    osint_agent.read_ratings("x", matches)
    item = _osint_items({"factcheck_image_matches": matches})[0]
    assert item.kind == UNCLEAR_RATING and "ادعاء آخر" in item.statement_ar
    assert osint_agent._clear_ratings(matches) == []


def test_an_ai_image_is_one_whatever_the_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(monkeypatch, {"index": 0, "meaning": "ai_generated", "same_claim": False})
    matches = [_match("AI-generated")]
    osint_agent.read_ratings("x", matches)
    assert _osint_items({"factcheck_image_matches": matches})[0].stance["AI-Generated"] == "+"


def test_a_failed_model_leaves_the_rating_neutral(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: Any, **__: Any) -> Any:
        raise RuntimeError("down")

    monkeypatch.setattr(osint_agent, "invoke_structured", fail)
    matches = [_match("Falso")]
    assert "fact-check ratings" in str(osint_agent.read_ratings("x", matches))
    item = _osint_items({"factcheck_image_matches": matches})[0]
    assert item.kind == UNCLEAR_RATING and set(item.stance.values()) == {"0"}


@pytest.mark.parametrize(("kind", "searched"), [(UNCLEAR_RATING, True), ("factcheck_match_true", False)])
def test_reverse_search_runs_unless_a_rating_is_clear(monkeypatch: pytest.MonkeyPatch, kind: str, searched: bool) -> None:
    calls: List[int] = []
    monkeypatch.setattr(osint_agent, "_find_factchecks", lambda *a: ([{"rating_kind": kind}], {"archive_entries": 0}))
    monkeypatch.setattr(osint_agent, "_run_reverse_search", lambda inv: calls.append(1) or ([], {"status": "completed"}))
    osint_agent.factcheck_step({}, "x")  # type: ignore[typeddict-item]
    assert bool(calls) is searched
