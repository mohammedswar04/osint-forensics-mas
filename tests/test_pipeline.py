"""End-to-end graph runs with every agent and LLM call mocked (offline)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

import agents.context_agent as context_mod
import agents.decision as decision_mod
import core.graph as graph_mod
from agents.decision import FAILED_AGENT_CONFIDENCE_CAP, RedTeamOutput, ReportText
from core.state import VERDICT_DISPLAY_AR, VERDICT_VALUES, Verdict, new_investigation_state

# Reports shaped like the real agents' output, so the evidence extractors see real fields.
REPORTS: Dict[str, Dict[str, Any]] = {
    "forensics_report": {
        "status": "completed",
        "ela": {"reliable": True, "tampering_score": 0.1},
        "ai_detection": {"calibration": {"available": True, "above_threshold": False, "threshold": 0.98}},
        "provenance": {"ai_generator_signatures": [], "digital_source_type": None},
        "exif": {"present": False},
        "platform": {"recompressed": True, "likely_platform_ar": "واتساب"},
    },
    "osint_report": {
        "status": "completed",
        "is_recycled": True,
        "earliest_date": "2018-07-14",
        "claimed_event_date": "2026-03-14",
        "original_urls": ["https://news.example.org/2018/refinery"],
        "confirmed_matches": [
            {
                "page_url": "https://news.example.org/2018/refinery",
                "transform": "full",
                "story": "unknown",
                "wayback_first_capture": {"date": "2018-07-14"},
            }
        ],
    },
    "claim_report": {"status": "completed", "claims": [], "wikidata_checks": []},
}


@pytest.fixture
def state(tmp_path: Path, sample_jpeg: Path) -> Dict[str, Any]:
    return dict(
        new_investigation_state(
            case_id="pipeline-test",
            input_type="upload",
            claim_text="حريق في المصفاة الآن",
            language="ar",
            image_path=str(sample_jpeg),
            original_image_path=str(sample_jpeg),
            raw_exif={},
        )
    )


@pytest.fixture
def mocked(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """Replace the three evidence agents and every LLM call; returns a dict to tweak behaviour."""
    control: Dict[str, Any] = {"fail": set(), "report_verdict": None, "red_team_calls": 0}

    def agent(name: str, key: str) -> Any:
        def node(state: Dict[str, Any]) -> Dict[str, Any]:
            if name in control["fail"]:
                raise RuntimeError(f"{name} exploded")
            return {key: dict(REPORTS[key]), "evidence_log": [f"{name}: ok"]}

        return node

    for name, key in (("forensics", "forensics_report"), ("osint", "osint_report"), ("claim", "claim_report")):
        monkeypatch.setattr(graph_mod, f"{name}_agent", agent(name, key))

    def fake_llm(prompt: str, model: Any, image_path: Any = None, router: Any = None, **kwargs: Any) -> Any:
        if model is RedTeamOutput:
            control["red_team_calls"] += 1
            return RedTeamOutput(challenges=[])
        if model is ReportText:
            label = VERDICT_DISPLAY_AR[Verdict(control["report_verdict"] or Verdict.OUT_OF_CONTEXT.value)]
            return ReportText(detailed_arabic_report=f"### الحكم\n{label}.\n\n" + "تفاصيل التحليل. " * 30)
        raise RuntimeError("situation analysis unavailable")  # context agent falls back to all checks

    monkeypatch.setattr(decision_mod, "invoke_structured", fake_llm)
    monkeypatch.setattr(context_mod, "invoke_structured", fake_llm)
    graph_mod._compiled_graph.cache_clear()
    return control


@pytest.mark.parametrize("use_da", [True, False])
@pytest.mark.parametrize("use_context", [True, False])
def test_all_graph_variants_compile(use_da: bool, use_context: bool) -> None:
    graph_mod.build_forensic_graph(use_devils_advocate=use_da, use_cache=False, use_context_analysis=use_context)


def test_parallel_fan_out_merges_all_reports(mocked: Dict[str, Any], state: Dict[str, Any]) -> None:
    result = graph_mod.run_investigation(state, use_cache=False)  # type: ignore[arg-type]
    for key in REPORTS:
        assert result[key]["status"] == "completed", key
    assert result["final_verdict"]["category"] == "Out-of-Context"
    assert result["evidence_items"], "the matrix must be stored in state"
    assert result["decision"]["verdict"] == "Out-of-Context"
    assert mocked["red_team_calls"] == 1
    assert sum(1 for line in result["evidence_log"] if line.endswith(": ok")) == 3


def test_report_that_names_another_verdict_is_replaced(mocked: Dict[str, Any], state: Dict[str, Any]) -> None:
    mocked["report_verdict"] = Verdict.AUTHENTIC.value
    result = graph_mod.run_investigation(state, use_cache=False)  # type: ignore[arg-type]
    report = result["final_verdict"]["detailed_arabic_report"]
    assert result["final_verdict"]["category"] == "Out-of-Context"
    assert VERDICT_DISPLAY_AR[Verdict.OUT_OF_CONTEXT] in report[:300]
    assert "مصفوفة" in report  # the fixed template, not the model's text


def test_failed_agent_still_yields_a_verdict_with_capped_confidence(mocked: Dict[str, Any], state: Dict[str, Any]) -> None:
    mocked["fail"] = {"forensics"}
    result = graph_mod.run_investigation(state, use_cache=False)  # type: ignore[arg-type]
    assert result["forensics_report"]["status"] == "failed"
    assert result["final_verdict"]["category"] in VERDICT_VALUES
    assert result["final_verdict"]["confidence"] <= FAILED_AGENT_CONFIDENCE_CAP


def test_no_evidence_forces_inconclusive(mocked: Dict[str, Any], state: Dict[str, Any]) -> None:
    mocked["fail"] = {"forensics", "osint", "claim"}
    result = graph_mod.run_investigation(state, use_cache=False)  # type: ignore[arg-type]
    assert result["final_verdict"]["category"] == "Inconclusive"


def test_without_red_team_no_challenge_is_made(mocked: Dict[str, Any], state: Dict[str, Any]) -> None:
    result = graph_mod.run_investigation(state, use_devils_advocate=False, use_cache=False)  # type: ignore[arg-type]
    assert mocked["red_team_calls"] == 0
    assert result["red_team_challenges"] == []
    assert result["final_verdict"]["category"] in VERDICT_VALUES
