"""A photo published with the same story a few days earlier is from the same event, not recycled."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

import pytest

from agents import osint_agent
from agents.osint_agent import SearchPlan, _summary, same_event_copy_date
from core.evidence import _osint_items

CLAIMED = date(2021, 3, 29)


def _copy(day: Optional[str], story: str) -> Dict[str, Any]:
    return {"earliest_date": day, "page_published": day, "story": story, "page_url": "https://a.example/x"}


@pytest.mark.parametrize(
    ("matches", "expected"),
    [
        ([_copy("2021-03-24", "same_story")], date(2021, 3, 24)),
        ([_copy("2021-03-22", "same_story")], date(2021, 3, 22)),  # the seventh day still counts
        ([_copy("2021-03-21", "same_story")], None),
        ([_copy("2021-03-28", "same_story")], None),  # within the ordinary one-day tolerance
        ([_copy("2021-03-24", "unknown")], None),
        ([_copy("2021-03-24", "same_story"), _copy("2021-03-25", "unknown")], date(2021, 3, 24)),
        ([_copy("2021-03-23", "unknown"), _copy("2021-03-24", "same_story")], None),
        ([_copy("2021-03-24", "same_story"), _copy("2019-05-01", "same_story")], None),
        ([_copy("2021-03-24", "same_story"), _copy("2021-03-25", "different_story")], None),
        ([_copy(None, "same_story")], None),
    ],
)
def test_window(matches: List[Dict[str, Any]], expected: Optional[date]) -> None:
    assert same_event_copy_date(matches, CLAIMED) == expected


def test_no_claimed_date_means_no_window() -> None:
    assert same_event_copy_date([_copy("2021-03-24", "same_story")], None) is None


def test_the_photo_supports_the_post_and_the_report_says_it_may_be_outdated() -> None:
    items = _osint_items({
        "confirmed_matches": [_copy("2021-03-24", "same_story")], "is_recycled": False, "same_event_earlier": True,
        "earliest_date": "2021-03-24", "claimed_event_date": "2021-03-29",
    })
    assert [(i.kind, i.strength) for i in items] == [("earlier_copy_consistent", "moderate")]
    assert items[0].stance["Authentic"] == "+" and "آخر تطوراته" in items[0].statement_ar
    assert "لا يُعد ذلك إعادة تدوير" in _summary(False, "2021-03-24", CLAIMED, 1, same_event=True)


@pytest.mark.parametrize(
    ("planned", "asserted", "expected"),
    [(None, "2021-03-29", "2021-03-29"), ("2021-03-24", "2021-03-29", "2021-03-24"), (None, None, None)],
)
def test_the_form_date_survives_when_the_search_plan_has_none(
    monkeypatch: pytest.MonkeyPatch, planned: Optional[str], asserted: Optional[str], expected: Optional[str]
) -> None:
    plan = SearchPlan(queries_ar=["a"], queries_en=["b"], claimed_event_date=planned)
    monkeypatch.setattr(osint_agent, "_plan_queries", lambda *args: (plan, None))
    step = osint_agent.plan_step({"claim_text": "x", "case_context": {"asserted_date": asserted}})  # type: ignore[typeddict-item]
    assert step["claimed_event_date"] == expected
