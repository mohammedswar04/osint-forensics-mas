"""Image check on request, OSINT on the text, the OSINT subgraph and the JSON-mode fix (offline)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pytest
from pydantic import BaseModel

import agents.osint_agent as osint
import agents.osint_graph as osint_graph
import agents.text_osint as text_osint
import core.graph as graph_mod
from agents import parse_model_json
from agents.context_agent import _default_context, apply_routing_rules
from agents.decision import decide, decision_agent, three_questions
from config import LLMRouter
from core.cache_manager import ForensicCacheManager
from core.evidence import extract_evidence
from core.risk import compute_risk
from core.state import Verdict, new_investigation_state
from exporter.pdf_generator import build_report_context
from tests.test_context_routing import _ctx


# Routing -----------------------------------------------------------------------------------


def test_image_check_off_skips_forensics_only() -> None:
    result = apply_routing_rules(_ctx(), image_check=False)
    assert result["checks_run"] == ["osint", "claim"]
    assert result["checks"]["forensics"]["run"] is False
    assert result["image_check"] is False


def test_image_check_missing_keeps_every_check() -> None:
    assert apply_routing_rules(_ctx())["checks_run"] == ["forensics", "osint", "claim"]
    assert _default_context("x")["checks_run"] == ["forensics", "osint", "claim"]
    assert _default_context("x", image_check=False)["checks_run"] == ["osint", "claim"]


def test_forensics_node_skips_without_image_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(graph_mod, "forensics_agent", lambda state: pytest.fail("forensics must not run"))
    update = graph_mod._forensics_on_request({"image_check": False})
    assert update["forensics_report"]["status"] == "skipped"


# Verdict, questions and risk -------------------------------------------------------------


def _text_only_state(**reports: Dict[str, Any]) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "image_check": False,
        "forensics_report": {"status": "skipped", "reason_ar": "لم يُطلب"},
        "osint_report": {"status": "completed", "mode": "text", "time_sensitive": True},
        "claim_report": {"status": "completed", "claims": [], "wikidata_checks": []},
        "case_context": {},
    }
    state.update(reports)
    return state


def test_image_questions_are_not_requested_and_drop_out_of_risk() -> None:
    state = _text_only_state(
        claim_report={
            "status": "completed",
            "claims": [{"status": "refuted", "statement_ar": "x", "sources": [{"kind": "fact_check", "stance": "refutes", "url": "https://f.example/1"}]}],
            "wikidata_checks": [],
        }
    )
    items = extract_evidence(state)
    questions = three_questions(items, state)
    assert questions["image_synthetic"]["answer"] == "not_requested"
    assert questions["image_fits_post"]["answer"] == "not_requested"
    risk = compute_risk(questions, {"rated": False})
    assert risk["risk_score"] == 100  # refuted strong over the text axis alone


def test_story_earlier_thresholds_and_old_story_answer() -> None:
    one = {"date": "2020-01-01", "outlet": "a", "url": "https://a.example/1"}
    two = {"date": "2020-01-02", "outlet": "b", "url": "https://b.example/1"}
    report = {"status": "completed", "mode": "text", "time_sensitive": True, "earlier_reports": [one], "earlier_outlets": ["a"]}
    [item] = extract_evidence(_text_only_state(osint_report=report))
    assert (item.kind, item.strength, item.stance[Verdict.OUT_OF_CONTEXT.value]) == ("story_earlier", "moderate", "+")
    report = {**report, "earlier_reports": [one, two], "earlier_outlets": ["a", "b"]}
    state = _text_only_state(osint_report=report)
    items = extract_evidence(state)
    assert items[0].strength == "strong"
    assert three_questions(items, state)["text"]["answer"] == "old_story"
    assert decide(items)["verdict"] == Verdict.OUT_OF_CONTEXT.value


def test_story_earlier_ignored_when_not_time_sensitive() -> None:
    report = {"status": "completed", "mode": "text", "time_sensitive": False,
              "earlier_reports": [{"date": "2020-01-01", "outlet": "a", "url": "https://a.example/1"}], "earlier_outlets": ["a"]}
    assert extract_evidence(_text_only_state(osint_report=report)) == []


def test_broad_coverage_supports_the_text() -> None:
    outlets = [{"outlet": n, "url": f"https://{n}.example/s", "bias": {"rated": False}} for n in ("a", "b", "c")]
    state = _text_only_state(osint_report={"status": "completed", "mode": "text", "coverage": {"count": 3, "outlets": outlets}})
    items = extract_evidence(state)
    assert [i.kind for i in items] == ["coverage_broad"]
    assert three_questions(items, state)["text"]["answer"] == "supported"
    two = _text_only_state(osint_report={"status": "completed", "mode": "text", "coverage": {"count": 2, "outlets": outlets[:2]}})
    assert extract_evidence(two) == []


def test_authentic_without_image_check_says_text_only(monkeypatch: pytest.MonkeyPatch) -> None:
    outlets = [{"outlet": n, "url": f"https://{n}.example/s"} for n in ("a", "b", "c")]
    state = _text_only_state(osint_report={"status": "completed", "mode": "text", "coverage": {"count": 3, "outlets": outlets}})
    state.update(claim_text="x", source_url=None, source_metadata={})
    state["evidence_items"] = [i.model_dump() for i in extract_evidence(state)]
    update = decision_agent(state)  # type: ignore[arg-type]
    decision = update["decision"]
    assert decision["verdict"] == Verdict.AUTHENTIC.value
    assert "لم تُفحص الصورة" in decision["reason_ar"]
    context = build_report_context({**state, **update})
    assert context["verdict"]["label_ar"].endswith("(النص فقط)")
    assert context["verdict"]["image_checked"] is False


# Cache -----------------------------------------------------------------------------------


class _FakeCollection:
    def __init__(self, metas: List[Dict[str, Any]]) -> None:
        self.metas = metas

    def count(self) -> int:
        return len(self.metas)

    def get(self, include: Any = None) -> Dict[str, Any]:
        return {"ids": [f"r{i}" for i in range(len(self.metas))], "metadatas": self.metas, "embeddings": [[1.0, 0.0]] * len(self.metas)}


def test_cache_serves_only_the_same_image_check_mode() -> None:
    from core.state import PIPELINE_VERSION

    manager = ForensicCacheManager.__new__(ForensicCacheManager)
    manager.phash_max_distance, manager.cosine_min, manager.match_mode = 8, 0.9, "and"
    phash = "f" * 16
    meta = {"pipeline_version": PIPELINE_VERSION, "image_phash": phash}
    manager._collection = _FakeCollection([{**meta, "image_check": False}])
    assert manager._find_match(phash, [1.0, 0.0], image_check=True) is None
    assert manager._find_match(phash, [1.0, 0.0], image_check=False) is not None
    manager._collection = _FakeCollection([meta])  # record from before the option: image checked
    assert manager._find_match(phash, [1.0, 0.0], image_check=True) is not None


# OSINT subgraph --------------------------------------------------------------------------


@pytest.fixture
def stub_steps(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    ran: List[str] = []
    plan = {"queries_ar": ["ق"], "queries_en": ["q"], "claimed_event_date": None, "key_entities": []}

    def record(name: str, value: Dict[str, Any]) -> Any:
        def step(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            ran.append(name)
            return value
        return step

    monkeypatch.setattr(osint, "plan_step", lambda inv, purpose="image": ran.append(f"plan:{purpose}") or {
        "claim": "x", "reference_date": "2026-12-15", "claimed_event_date": None, "plan": plan, "errors": []})
    monkeypatch.setattr(osint, "search_step", lambda p, lang, include_images=True: ran.append(f"search_{lang}:{include_images}") or {
        "results": [], "errors": [], "successes": 1})
    monkeypatch.setattr(osint, "gdelt_step", record("gdelt", {"results": [], "errors": [], "successes": 0}))
    monkeypatch.setattr(osint, "image_text_step", record("image_text", {"image_text": {}, "results": [], "errors": [], "successes": 0}))
    monkeypatch.setattr(osint, "factcheck_step", lambda inv, claim: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(text_osint, "link_origin_step", record("link_origin", {"present": False}))
    monkeypatch.setattr(osint, "image_report", lambda inv, planned, parts: {"osint_report": {"status": "completed", "mode": "image", "parts": sorted(parts)}})
    monkeypatch.setattr(text_osint, "story_report", lambda inv, planned, parts: {"osint_report": {"status": "completed", "mode": "text", "parts": sorted(parts)}})
    osint_graph.build_osint_graph.cache_clear()
    yield ran
    osint_graph.build_osint_graph.cache_clear()


def test_subgraph_image_mode_runs_image_steps_and_survives_a_failed_step(stub_steps: List[str]) -> None:
    report = osint_graph.run_osint({"image_check": True})["osint_report"]  # type: ignore[arg-type]
    assert report["mode"] == "image"
    assert report["parts"] == sorted(osint_graph.IMAGE_STEPS)  # the failed fact-check step still reported
    assert "plan:image" in stub_steps and "search_ar:True" in stub_steps and "link_origin" not in stub_steps


def test_subgraph_text_mode_runs_story_steps(stub_steps: List[str]) -> None:
    report = osint_graph.run_osint({"image_check": False})["osint_report"]  # type: ignore[arg-type]
    assert report["mode"] == "text"
    assert report["parts"] == sorted(osint_graph.TEXT_STEPS)
    assert "plan:story" in stub_steps and "search_en:False" in stub_steps and "image_text" not in stub_steps


def test_story_report_counts_outlets_and_old_reports(monkeypatch: pytest.MonkeyPatch, sample_jpeg: Path) -> None:
    results = [
        {"kind": "news", "title": "t", "url": f"https://www.{n}.com/story", "snippet": "s", "date": d, "source": n, "engine": "e"}
        for n, d in (("bbc", "2026-12-14"), ("cnn", "2026-12-13"), ("reuters", "2026-12-15"), ("old", "2019-05-01"))
    ]
    monkeypatch.setattr(text_osint, "_same_story", lambda claim, rs: ({i: text_osint.StoryMatch(index=i, same_story=True) for i in range(len(rs))}, None))
    monkeypatch.setattr(osint, "_page_dates", lambda url: (None, None))
    inv = dict(new_investigation_state(case_id="t", input_type="upload", claim_text="x", language="ar",
                                       image_path=str(sample_jpeg), original_image_path=str(sample_jpeg), raw_exif={}))
    planned = {"claim": "x", "reference_date": "2026-12-15", "claimed_event_date": "2026-12-14",
               "plan": {"queries_ar": [], "queries_en": [], "claimed_event_date": None, "key_entities": []}, "errors": []}
    parts = {"search_ar": {"results": results, "successes": 1}, "link_origin": {"present": False}}
    report = text_osint.story_report(inv, planned, parts)["osint_report"]  # type: ignore[arg-type]
    assert report["coverage"]["count"] == 3
    assert [r["outlet"] for r in report["earlier_reports"]] == ["old"]
    assert report["earliest_report"]["date"] == "2019-05-01"


def test_every_graph_variant_still_compiles() -> None:
    osint_graph.build_osint_graph.cache_clear()
    osint_graph.build_osint_graph()
    for use_context in (True, False):
        graph_mod.build_forensic_graph(use_devils_advocate=True, use_cache=False, use_context_analysis=use_context)


# JSON fix --------------------------------------------------------------------------------


class _Out(BaseModel):
    text: str


def test_parse_model_json_repairs_mixed_and_truncated_unicode_escapes() -> None:
    assert parse_model_json(_Out, '{"text": "\\u0646\\\\u064a"}').text.startswith("ن")
    assert parse_model_json(_Out, '{"text": "a\\u06 b"}').text == "a b"


def test_json_mode_kwargs_per_provider() -> None:
    assert LLMRouter.json_mode_kwargs("gemini:gemini-3.5-flash") == {"response_mime_type": "application/json"}
    assert LLMRouter.json_mode_kwargs("openrouter:x") == {}


def test_relative_search_links_are_dropped() -> None:
    assert not osint._usable_result({"href": "/go/v1/AbC"})
    assert osint._usable_result({"href": "https://www.bbc.com/news/x"})
    assert osint._usable_result({"image": "https://img.example/a.jpg"})


def test_link_post_is_compared_with_its_own_date_not_today(monkeypatch: pytest.MonkeyPatch, sample_jpeg: Path) -> None:
    results = [{"kind": "news", "title": "t", "url": "https://www.yahoo.com/a", "snippet": "s", "date": "2026-12-06", "source": "Yahoo"}]
    monkeypatch.setattr(text_osint, "_same_story", lambda claim, rs: ({0: text_osint.StoryMatch(index=0, same_story=True)}, None))
    monkeypatch.setattr(osint, "_page_dates", lambda url: (None, None))
    inv = dict(new_investigation_state(case_id="t", input_type="url", claim_text="x", language="en",
                                       image_path=str(sample_jpeg), original_image_path=str(sample_jpeg), raw_exif={}))
    inv["source_url"] = "https://www.bbc.com/news/articles/x"
    planned = {"claim": "x", "reference_date": "2026-12-15", "claimed_event_date": None,
               "plan": {"queries_ar": [], "queries_en": [], "claimed_event_date": None, "key_entities": []}, "errors": []}
    link = {"present": True, "page_published": "2026-12-05", "page_updated": "2026-12-05", "updated_page": False,
            "wayback_first_capture": {"date": "2026-12-05"}}
    report = text_osint.story_report(inv, planned, {"search_en": {"results": results, "successes": 1}, "link_origin": link})["osint_report"]  # type: ignore[arg-type]
    assert report["compared_to"] == "2026-12-05"
    assert report["earlier_reports"] == []
    assert report["coverage"]["count"] == 1


def test_now_in_a_link_post_means_the_post_date(monkeypatch: pytest.MonkeyPatch, sample_jpeg: Path) -> None:
    results = [{"kind": "news", "title": "t", "url": f"https://www.{n}.com/a", "snippet": "s", "date": "2026-12-06", "source": n}
               for n in ("yahoo", "mirror", "abcnews")]
    monkeypatch.setattr(text_osint, "_same_story", lambda claim, rs: ({i: text_osint.StoryMatch(index=i, same_story=True) for i in range(len(rs))}, None))
    monkeypatch.setattr(osint, "_page_dates", lambda url: (None, None))
    inv = dict(new_investigation_state(case_id="t", input_type="url", claim_text="x", language="en",
                                       image_path=str(sample_jpeg), original_image_path=str(sample_jpeg), raw_exif={}))
    inv["source_url"] = "https://www.bbc.com/news/articles/x"
    planned = {"claim": "x", "reference_date": "2026-12-15", "claimed_event_date": "2026-12-15",
               "plan": {"queries_ar": [], "queries_en": [], "claimed_event_date": None, "key_entities": []}, "errors": []}
    link = {"present": True, "page_published": "2026-12-05", "updated_page": False, "wayback_first_capture": None}
    report = text_osint.story_report(inv, planned, {"search_en": {"results": results, "successes": 1}, "link_origin": link})["osint_report"]  # type: ignore[arg-type]
    assert report["compared_to"] == "2026-12-05" and report["earlier_reports"] == []
    assert report["coverage"]["count"] == 3


def test_shared_name_contradicts_only_when_every_person_does(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import date as d

    import agents.claim_agent as claim_mod

    check = claim_mod.EntityCheck(name_en="Charles III", assertion="alive_at_event", event_date="2026-12-05")
    monkeypatch.setattr(claim_mod, "_wikidata_people", lambda name: [("Q1", d(1788, 12, 14)), ("Q43274", None)])
    assert claim_mod.check_entities([check], [])[0]["contradiction"] is False
    monkeypatch.setattr(claim_mod, "_wikidata_people", lambda name: [("Q1", d(1788, 12, 14)), ("Q2", d(1825, 1, 4))])
    assert claim_mod.check_entities([check], [])[0]["contradiction"] is True


def test_lone_older_report_does_not_outweigh_broad_coverage() -> None:
    outlets = [{"outlet": n, "url": f"https://{n}.example/s"} for n in ("a", "b", "c")]
    old = {"date": "2023-12-10", "outlet": "old", "url": "https://old.example/2023"}
    base = {"status": "completed", "mode": "text", "time_sensitive": True, "coverage": {"count": 3, "outlets": outlets}}
    items = extract_evidence(_text_only_state(osint_report={**base, "earlier_reports": [old], "earlier_outlets": ["old"]}))
    assert [i.kind for i in items] == ["coverage_broad"]
    two = [old, {**old, "outlet": "old2", "url": "https://old2.example/2023"}]
    items = extract_evidence(_text_only_state(osint_report={**base, "earlier_reports": two, "earlier_outlets": ["old", "old2"]}))
    assert sorted(i.kind for i in items) == ["coverage_broad", "story_earlier"]


def test_json_ld_date_is_read_when_meta_tags_have_none() -> None:
    from core.ingestion import MediaIngestor

    html = '<html><head><script type="application/ld+json">{"@type":"NewsArticle","datePublished":"2026-12-05T22:03:43.061Z"}</script></head></html>'
    assert MediaIngestor._parse_html_metadata(html, "https://www.bbc.com/x")["published_time"].startswith("2026-12-05")


def test_resolve_claimed_uses_the_post_date_for_now() -> None:
    from datetime import date as d

    assert osint.resolve_claimed(d(2026, 12, 15), d(2026, 12, 15), d(2026, 12, 5)) == d(2026, 12, 5)
    assert osint.resolve_claimed(d(2026, 3, 1), d(2026, 12, 15), d(2026, 12, 5)) == d(2026, 3, 1)
    assert osint.resolve_claimed(d(2026, 12, 15), d(2026, 12, 15), None) == d(2026, 12, 15)


def test_mangled_arabic_is_rejected_but_normal_punctuation_is_not() -> None:
    from agents import garbled_arabic

    assert garbled_arabic("يزعم ا„مشور أن ا„مʙ„ تشار„ز")
    assert not garbled_arabic("قال «الملك» — في بيان… اليوم")
    with pytest.raises(ValueError):
        parse_model_json(_Out, '{"text": "ا„مʙ„"}')


def test_arabic_without_spaces_is_rejected_but_normal_text_is_not() -> None:
    from agents import spaceless_arabic

    assert spaceless_arabic("يتناولالخبرانتقاداتوجهتهالنائبةنانسيميس")
    assert not spaceless_arabic("يتناول الخبر انتقادات وجهتها النائبة نانسي ميس، فأسقيناكموه")
    with pytest.raises(ValueError):
        parse_model_json(_Out, '{"text": "انتقدتالنائبةنانسيميسفيمجلسالنوابفيوترمب."}')
    assert parse_model_json(_Out, '{"text": "انتقدت النائبة نانسي ميس فيتو ترمب."}').text


# Red team: grounded downgrades by rule (amendment 8) -------------------------------------


def _forensics_state() -> Dict[str, Any]:
    return {
        "forensics_report": {
            "status": "completed",
            "exif": {"present": False},
            "platform": {"recompressed": True, "likely_platform_ar": "غير محددة"},
        },
        "osint_report": {
            "status": "completed",
            "confirmed_matches": [],
            "copy_comparison": {"status": "text_only", "copy_dated_before_post": True, "copy_date": "2020-01-01",
                                "copy_page_url": "https://example.org/old", "regions": [{"kind": "text"}]},
            "image_text": {"texts": ["قناة الأخبار"]},
        },
        "claim_report": {"status": "completed", "claims": [], "wikidata_checks": []},
    }


def test_red_team_downgrades_grounded_text_difference_even_when_the_model_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    import agents.decision as decision_mod
    from agents.decision import apply_challenges, red_team_agent

    def failing(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(decision_mod, "invoke_structured", failing)
    state = _forensics_state()
    update = red_team_agent(state)  # type: ignore[arg-type]
    [challenge] = update["red_team_challenges"]
    assert challenge["rule_grounded"] is True and challenge["alternative_ar"]
    items = extract_evidence(state)
    outcome = apply_challenges(items, update["red_team_challenges"])
    text_diff = next(i for i in items if i.kind == "copy_text_altered")
    assert text_diff.strength == "weak" and outcome[0]["accepted"] is True


def test_red_team_without_grounding_item_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    import agents.decision as decision_mod
    from agents.decision import RedTeamOutput, red_team_agent

    monkeypatch.setattr(decision_mod, "invoke_structured", lambda *a, **k: RedTeamOutput(challenges=[]))
    state = _forensics_state()
    state["osint_report"]["image_text"] = {"texts": []}  # no text_in_image item to ground the downgrade
    assert red_team_agent(state)["red_team_challenges"] == []  # type: ignore[arg-type]


def test_cache_prefers_the_newest_of_equal_matches():
    from core.cache_manager import CacheMatch, ForensicCacheManager

    old = CacheMatch("old", {"created_at": "2026-12-15T12:17:54+00:00"}, 0, 1.0)
    new = CacheMatch("new", {"created_at": "2026-12-15T12:44:14+00:00"}, 0, 1.0)
    closer_but_older = CacheMatch("close", {"created_at": "2026-12-01T00:00:00+00:00"}, 0, 1.0)
    farther = CacheMatch("far", {"created_at": "2026-12-20T00:00:00+00:00"}, 3, 1.0)
    rank = ForensicCacheManager._rank
    assert min([old, new], key=rank).record_id == "new"
    assert min([new, old], key=rank).record_id == "new"
    assert min([farther, closer_but_older], key=rank).record_id == "close"
    assert rank(CacheMatch("x", {}, 0, 1.0)) > rank(old)  # a record without a date loses ties
