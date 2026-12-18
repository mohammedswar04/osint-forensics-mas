"""Search engine order: the engines that answer come first, the others stay as fallbacks (no network)."""

from __future__ import annotations

from typing import Any, Dict, List

import ddgs
import pytest

from agents import osint_agent


@pytest.mark.parametrize(("method", "first"), [("text", "yahoo"), ("news", "bing"), ("images", "bing")])
def test_first_engine_that_answers_is_the_only_one_asked(monkeypatch: pytest.MonkeyPatch, method: str, first: str) -> None:
    asked = _fake_search(monkeypatch, empty=set())
    assert osint_agent._ddgs_call(method, "q", 3)[0]["engine"] == first
    assert asked == [first]


def test_the_other_engines_are_still_tried_when_yahoo_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _fake_search(monkeypatch, empty={"yahoo", "duckduckgo"})
    assert osint_agent._ddgs_call("text", "q", 3)[0]["engine"] == "brave"
    assert asked == ["yahoo", "duckduckgo", "brave"]


def _fake_search(monkeypatch: pytest.MonkeyPatch, empty: set[str]) -> List[str]:
    asked: List[str] = []

    class FakeDDGS:
        def __init__(self, **_: Any) -> None: ...

        def text(self, query: str, *, max_results: int, backend: str) -> List[Dict[str, str]]:
            asked.append(backend)
            return [] if backend in empty else [{"title": "t", "href": "https://example.com/a"}]

        news = images = text

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    monkeypatch.setattr(osint_agent, "DDGS_DELAY_S", 0.0)
    monkeypatch.setattr(osint_agent, "_FORCED_BACKEND", "")
    return asked
