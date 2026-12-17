"""Outlet ownership from Wikidata: independence by owner and the conflict-of-interest note (offline)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

import agents.osint_agent as osint
import agents.text_osint as text_osint
from agents.decision import decision_agent
from core.media_ownership import DATA_FILE, independence_key, names_party, owner_of, post_outlet_owner
from core.state import new_investigation_state
from exporter.pdf_generator import build_report_context
from tests.test_image_check_text_osint import _text_only_state


def test_data_file_is_consistent() -> None:
    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    assert "Wikidata" in data["source"]
    for key, record in data["outlets"].items():
        assert record["group"] and record["owner"]["name_ar"] and record["owner"]["name_en"]
        assert record["owner"]["kind"] in {"state", "company", "party", "person"}
        assert owner_of(f"https://www.{record['domain']}/x")["outlet_key"] == key  # type: ignore[index]


def test_unknown_outlet_has_no_owner_and_counts_by_domain() -> None:
    assert owner_of("https://www.bbc.com/arabic/x") is None
    assert independence_key("https://www.bbc.com/arabic/x") == "bbc"
    assert post_outlet_owner("https://www.bbc.com/arabic/x", ["السعودية"])["known"] is False
    assert post_outlet_owner(None)["known"] is False


def test_same_owner_outlets_share_one_key() -> None:
    assert independence_key("https://aawsat.com/a") == independence_key("https://www.asharq.com/b")
    assert independence_key("https://www.albayan.ae/a") == independence_key("https://www.emaratalyoum.com/b")
    assert independence_key("https://www.aljazeera.net/a") != independence_key("https://www.alarabiya.net/b")


@pytest.mark.parametrize(
    "text, party, expected",
    [
        ("ولي العهد السعودي يزور", "SA", True),
        ("مسؤول في الرياض", "SA", True),
        ("البيت الأبيض يعلن", "US", True),
        ("لحزب الله", "HEZBOLLAH", True),
        ("Putin said", "RU", True),
        ("حزب العمال", "HEZBOLLAH", False),
        ("سقوط الأمطار في عمّان", "SA", False),
    ],
)
def test_names_party_matches_whole_words(text: str, party: str, expected: bool) -> None:
    assert names_party(text, party) is expected


def test_conflict_note_only_for_state_or_party_owner_named_in_post() -> None:
    conflict = post_outlet_owner("https://arabic.rt.com/news/1", ["الكرملين يعلن أن روسيا سترد"])
    assert conflict["known"] and conflict["conflict"] and "تضارب مصالح" in conflict["conflict_ar"]
    unrelated = post_outlet_owner("https://arabic.rt.com/news/1", ["أمطار غزيرة في المغرب"])
    assert unrelated["known"] and not unrelated["conflict"]
    # A company owner that Wikidata does not record as state-owned never gets the note.
    company = post_outlet_owner("https://www.aljazeera.net/news/1", ["أمير قطر يستقبل"])
    assert company["known"] and not company["conflict"] and company["owner_ar"] == "شبكة الجزيرة الإعلامية"


def test_owner_is_context_only_and_reaches_the_report() -> None:
    state = _text_only_state(claim_report={"status": "completed", "claims": []})
    state["source_url"] = "https://arabic.rt.com/news/1"
    state["claim_text"] = "روسيا تعلن"
    plain = dict(state, source_url="https://www.example.org/news/1")
    with_owner = decision_agent(state)  # type: ignore[arg-type]
    without = decision_agent(plain)  # type: ignore[arg-type]
    assert with_owner["decision"]["source_owner"]["conflict"] is True
    assert with_owner["decision"]["verdict"] == without["decision"]["verdict"]
    assert with_owner["decision"]["risk_score"] == without["decision"]["risk_score"]
    ctx = build_report_context({**state, **with_owner})
    assert ctx["matrix"]["source_owner"]["owner_ar"] == "الحكومة الروسية"


def _story(monkeypatch: pytest.MonkeyPatch, sample_jpeg: Path, urls: List[str], source_url: str | None = None) -> Dict[str, Any]:
    results = [
        {"kind": "news", "title": "t", "url": u, "snippet": "s", "date": "2026-12-14", "source": "", "engine": "e"}
        for u in urls
    ]
    monkeypatch.setattr(text_osint, "_same_story", lambda claim, rs: ({i: text_osint.StoryMatch(index=i, same_story=True) for i in range(len(rs))}, None))
    monkeypatch.setattr(osint, "_page_dates", lambda url: (None, None))
    inv = dict(new_investigation_state(case_id="t", input_type="upload", claim_text="x", language="ar",
                                       image_path=str(sample_jpeg), original_image_path=str(sample_jpeg), raw_exif={}))
    if source_url:
        inv["source_url"] = source_url
    planned = {"claim": "x", "reference_date": "2026-12-15", "claimed_event_date": "2026-12-14",
               "plan": {"queries_ar": [], "queries_en": [], "claimed_event_date": None, "key_entities": []}, "errors": []}
    parts = {"search_ar": {"results": results, "successes": 1}, "link_origin": {"present": False}}
    return text_osint.story_report(inv, planned, parts)["osint_report"]  # type: ignore[arg-type]


def test_same_owner_outlets_count_once_in_coverage(monkeypatch: pytest.MonkeyPatch, sample_jpeg: Path) -> None:
    report = _story(monkeypatch, sample_jpeg, [
        "https://aawsat.com/a", "https://www.asharq.com/b", "https://www.albayan.ae/c", "https://www.emaratalyoum.com/d",
    ])
    assert report["coverage"]["count"] == 2
    assert len(report["coverage"]["merged_same_owner"]) == 2
    assert "المالك نفسه" in report["summary"]
    assert report["same_story_reports"][0]["owner"]["name_en"] == "Saudi Research and Media Group"


def test_sister_outlet_of_the_post_is_not_independent(monkeypatch: pytest.MonkeyPatch, sample_jpeg: Path) -> None:
    report = _story(monkeypatch, sample_jpeg, ["https://www.asharq.com/b", "https://www.bbc.com/c"], source_url="https://aawsat.com/post")
    assert report["coverage"]["count"] == 1
    assert report["coverage"]["outlets"][0]["outlet"] == "bbc"
