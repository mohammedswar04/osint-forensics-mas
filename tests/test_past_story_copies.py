"""Same-story copies support a post about a past event (EVIDENCE_RULES amendment 15)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest

from core.evidence import _osint_items


def _copy(day: Optional[str], story: str = "same_story", site: str = "a.example") -> Dict[str, Any]:
    return {"earliest_date": day, "story": story, "page_url": f"https://www.{site}/x"}


def _kinds(matches: List[Dict[str, Any]], **report: Any) -> List[str]:
    base = {"time_sensitive": False, "is_recycled": None, "claimed_event_date": "2021-03-29", "reference_date": "2026-12-18"}
    return [i.kind for i in _osint_items({**base, "confirmed_matches": matches, **report})]


TWO_SITES = [_copy("2021-03-24"), _copy("2021-03-25", site="b.example")]


def test_two_sites_with_the_same_story_support_the_post() -> None:
    assert _kinds(TWO_SITES) == ["earlier_copy_consistent"]
    assert _kinds(TWO_SITES, claimed_event_date=None) == ["earlier_copy_consistent"]


@pytest.mark.parametrize(
    "matches",
    [
        [_copy("2021-03-24"), _copy("2021-03-25")],  # one site only
        [_copy("2021-03-24"), _copy(None, site="b.example")],  # only one is dated
        [_copy("2021-03-24"), _copy("2021-03-25", "unknown", "b.example")],
        TWO_SITES + [_copy("2019-01-01", "unknown", "c.example")],  # older than the event
        [_copy("2021-03-24"), _copy("2027-01-01", site="b.example")],  # published after the post
    ],
)
def test_otherwise_the_copies_stay_neutral(matches: List[Dict[str, Any]]) -> None:
    assert _kinds(matches) == []


def test_a_copy_with_another_story_cancels_it() -> None:
    assert "earlier_copy_consistent" not in _kinds(TWO_SITES + [_copy(None, "different_story", "c.example")])


def test_a_time_sensitive_post_keeps_its_own_rule() -> None:
    assert _kinds(TWO_SITES, time_sensitive=True) == []
