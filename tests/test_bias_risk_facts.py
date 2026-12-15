"""Outlet bias (AllSides), the fixed weighted risk formula, and the facts-only reading of the text."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from agents.decision import decision_agent
from core.evidence import extract_evidence
from core.graph import PARALLEL_NODES, build_forensic_graph
from core.media_bias import lookup_bias, post_outlet_bias
from core.risk import AXES, WEIGHTS, answer_score, compute_risk
from core.text_facts import clean_text, post_facts


# Outlet bias --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url, outlet, rating",
    [
        ("https://www.reuters.com/world/x", "Reuters", "center"),
        ("https://edition.cnn.com/2026/x", "CNN (Online News)", "left"),
        ("https://www.foxnews.com/x", "Fox News (Online News)", "right"),
        ("https://apnews.com/article/x", "Associated Press", "center"),
        ("https://www.bbc.co.uk/news/x", "BBC News", "center"),
        ("https://abcnews.go.com/x", "ABC News (Online)", "left-center"),
        ("https://www.aljazeera.net/news/x", "Al Jazeera", "left-center"),
    ],
)
def test_lookup_by_domain(url: str, outlet: str, rating: str) -> None:
    found = lookup_bias(url)
    assert found is not None and found["outlet"] == outlet and found["rating"] == rating


@pytest.mark.parametrize("url", ["https://www.alarabiya.net/x", "https://news.google.com/x", "https://x.com/a/status/1", ""])
def test_unrated_and_platform_domains_return_none(url: str) -> None:
    assert lookup_bias(url) is None


def test_lookup_by_name_prefers_the_news_desk() -> None:
    assert lookup_bias(name="CNN")["outlet"] == "CNN (Online News)"  # type: ignore[index]


def test_upload_has_no_rated_outlet() -> None:
    outlet = post_outlet_bias(None, None)
    assert outlet["rated"] is False and "مرفوعة" in str(outlet["reason_ar"])


def _claim_report(stance: str, urls: list[str], status: str = "refuted") -> Dict[str, Any]:
    return {
        "status": "completed",
        "claims": [
            {
                "status": status,
                "statement_ar": "x",
                "sources": [{"kind": "news", "stance": stance, "url": u, "publisher": ""} for u in urls],
            }
        ],
    }


def test_text_item_downgraded_only_when_every_source_is_strongly_biased() -> None:
    biased = extract_evidence({"claim_report": _claim_report("refutes", ["https://www.foxnews.com/a", "https://edition.cnn.com/b"])})
    assert biased[0].strength == "weak" and biased[0].bias_note_ar
    mixed = extract_evidence({"claim_report": _claim_report("refutes", ["https://www.foxnews.com/a", "https://www.reuters.com/b"])})
    assert mixed[0].strength == "moderate" and mixed[0].bias_note_ar is None
    unrated = extract_evidence({"claim_report": _claim_report("refutes", ["https://www.alarabiya.net/a"])})
    assert unrated[0].strength == "moderate"


# Risk formula --------------------------------------------------------------------------------


def _q(answer: str, strength: str | None = None) -> Dict[str, Any]:
    return {"answer": answer, "strength": strength, "answer_ar": answer}


def test_weights_sum_to_one_and_match_the_documented_values() -> None:
    assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9
    assert WEIGHTS == {"text": 0.40, "image_synthetic": 0.25, "image_fits_post": 0.25, "outlet_bias": 0.10}
    assert [a[0] for a in AXES] == ["text", "image_synthetic", "image_fits_post", "outlet_bias"]


def test_documented_example_with_an_unrated_outlet() -> None:
    questions = {"text": _q("refuted", "strong"), "image_synthetic": _q("no_sign"), "image_fits_post": _q("unknown")}
    risk = compute_risk(questions, {"rated": False, "reason_ar": "-"})
    # 100 × (0.40·1.0 + 0.25·0.2 + 0.25·0.5) / 0.90 = 63.9
    assert risk["risk_score"] == 64
    assert [r["included"] for r in risk["axes"]] == [True, True, True, False]
    assert abs(sum(r["contribution"] for r in risk["axes"]) - 63.9) < 0.2


def test_rated_outlet_enters_with_its_weight() -> None:
    questions = {"text": _q("supported", "strong"), "image_synthetic": _q("no_sign"), "image_fits_post": _q("consistent", "moderate")}
    outlet = {"rated": True, "bias_score": 1.0, "outlet": "Fox", "rating_ar": "يمين"}
    # 100 × (0.40·0 + 0.25·0.2 + 0.25·0.15 + 0.10·1.0) / 1.0 = 18.75
    assert compute_risk(questions, outlet)["risk_score"] == 19


def test_same_inputs_same_score_and_not_checked_axes_are_left_out() -> None:
    questions = {"text": _q("not_checked"), "image_synthetic": _q("ai", "moderate"), "image_fits_post": _q("not_checked")}
    first = compute_risk(questions, None)
    assert first == compute_risk(questions, None)
    assert first["risk_score"] == 80  # only the image axis counts
    assert answer_score(_q("not_checked")) is None


def test_nothing_checked_gives_the_midpoint() -> None:
    assert compute_risk({}, None)["risk_score"] == 50


def test_decision_node_stores_the_breakdown_and_uses_it() -> None:
    state = {
        "claim_report": _claim_report("refutes", ["https://www.reuters.com/a"]),
        "forensics_report": {"status": "completed"},
        "osint_report": {"status": "completed"},
        "source_url": "https://www.foxnews.com/post",
        "case_context": {},
    }
    out = decision_agent(state, use_red_team=False)  # type: ignore[arg-type]
    decision = out["decision"]
    assert decision["source_bias"]["rated"] is True
    assert out["final_verdict"]["risk_score"] == decision["risk_breakdown"]["risk_score"]
    assert "### كيف حُسبت نسبة الخطورة" in out["final_verdict"]["detailed_arabic_report"]


# Facts-only text -----------------------------------------------------------------------------


def test_clean_text_strips_filler_and_keeps_facts() -> None:
    text = "🔴 عاجل!!! شاهد قبل الحذف: انفجار في مرفأ بيروت يوم 4 أغسطس 2020 ومقتل 150 شخصاً 😱 #بيروت #عاجل انشر تؤجر https://t.co/x @user"
    cleaned = clean_text(text)
    for gone in ("عاجل", "شاهد", "الحذف", "انشر", "تؤجر", "https", "@user", "🔴", "😱", "!!"):
        assert gone not in cleaned, gone
    for kept in ("انفجار في مرفأ بيروت", "4 أغسطس 2020", "150", "بيروت"):
        assert kept in cleaned, kept


def test_clean_text_keeps_meaningful_words() -> None:
    assert clean_text("شارك الوزير في المؤتمر. شاهد عيان قال إن المبنى انهار") == "شارك الوزير في المؤتمر. شاهد عيان قال إن المبنى انهار"
    assert clean_text("BREAKING: Shocking video of the fire in Paris") == "video of the fire in Paris"


def test_post_facts_prefers_the_situation_analysis() -> None:
    assert post_facts({"case_context": {"facts_ar": ["حقيقة أولى", " "]}, "claim_text": "عاجل نص"}) == ["حقيقة أولى"]
    assert post_facts({"claim_text": "عاجل: حريق في دبي"}) == ["حريق في دبي"]


# Geo/weather removed -------------------------------------------------------------------------


def test_graph_has_three_evidence_agents_and_compiles_in_every_variant() -> None:
    assert PARALLEL_NODES == ["forensics_node", "osint_node", "claim_node"]
    for da in (True, False):
        for ctx in (True, False):
            nodes = build_forensic_graph(use_devils_advocate=da, use_cache=False, use_context_analysis=ctx).get_graph().nodes
            assert not any("geochrono" in n for n in nodes)


# Updated pages (galleries, "over the years" roundups) do not date an image -----------------


def test_updated_page_detection() -> None:
    from agents.osint_agent import is_updated_page

    assert is_updated_page("2017-12-18", "2025-12-08") is True
    assert is_updated_page("2026-12-01", "2026-12-10") is False
    assert is_updated_page("2017-12-18", None) is False


def test_updated_page_match_is_undated(monkeypatch: pytest.MonkeyPatch) -> None:
    import agents.osint_agent as osint

    monkeypatch.setattr(osint, "wayback_earliest", lambda url: {"date": "2018-01-02", "timestamp": "20180102"})
    monkeypatch.setattr(osint, "_page_dates", lambda url: ("2017-12-18", "2025-12-08"))
    match = {"page_url": "https://example.org/gallery", "image_url": "x", "phash_distance": 0, "origin": "web", "date_hint": "2017-12-18"}
    dated = osint._date_matches([match])[0]
    assert dated["updated_page"] is True and dated["earliest_date"] is None

    monkeypatch.setattr(osint, "_page_dates", lambda url: ("2017-12-18", "2017-12-19"))
    assert osint._date_matches([match])[0]["earliest_date"] == "2017-12-18"


def test_updated_page_with_another_story_is_only_weak_evidence() -> None:
    report = {
        "status": "completed",
        "claimed_event_date": "2026-12-10",
        "confirmed_matches": [
            {
                "page_url": "https://example.org/gallery",
                "story": "different_story",
                "earliest_date": None,
                "updated_page": True,
                "page_published": "2017-12-18",
                "page_updated": "2025-12-08",
                "transform": "full",
            }
        ],
    }
    items = [i for i in extract_evidence({"osint_report": report}) if i.kind == "earlier_copy_different_story"]
    assert len(items) == 1 and items[0].strength == "weak" and "تُحدَّث باستمرار" in items[0].statement_ar
