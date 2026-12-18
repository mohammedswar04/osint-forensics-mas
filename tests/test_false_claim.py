"""The sixth verdict, False Claim, and the three questions a news post is judged on.

EVIDENCE_RULES.md, change of 2026-12-14: a refuted textual statement supports False Claim
(FC), not Out-of-Context; the report answers (1) is the text true, (2) is the image
AI-generated or edited, (3) does the image belong to this post.
"""

from __future__ import annotations

from typing import Any, Dict, List

from agents.decision import (
    ANSWER_AR,
    QUESTION_TITLES_AR,
    decide,
    decision_agent,
    questions_ar_lines,
    report_consistent,
    three_questions,
)
from core.evidence import EvidenceItem, make_item
from core.state import VERDICT_DISPLAY_AR, VERDICT_VALUES, Verdict
from evaluation.benchmark_runner import POSITIVE_VERDICTS


def _ids(items: List[EvidenceItem]) -> List[EvidenceItem]:
    for i, item in enumerate(items, start=1):
        item.item_id = f"E{i}"
    return items


def _state(**reports: Dict[str, Any]) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "claim_report": {"status": "completed"},
        "forensics_report": {"status": "completed"},
        "osint_report": {"status": "completed"},
        "case_context": {},
    }
    state.update(reports)
    return state


def test_six_verdicts_and_false_claim_is_a_positive_class() -> None:
    assert len(VERDICT_VALUES) == 6
    assert Verdict.FALSE_CLAIM.value == "False Claim"
    assert VERDICT_DISPLAY_AR[Verdict.FALSE_CLAIM] == "خبر كاذب"
    assert Verdict.FALSE_CLAIM.value in POSITIVE_VERDICTS


def test_refuted_text_with_a_clean_image_is_a_false_claim() -> None:
    items = _ids([make_item("statement_refuted_factcheck", "claim", "a"), make_item("missing_exif", "forensics", "b")])
    assert decide(items)["verdict"] == "False Claim"


def test_refuted_text_no_longer_counts_as_out_of_context() -> None:
    item = make_item("statement_refuted_news", "claim", "a")
    assert item.stance["Out-of-Context"] == "0" and item.stance["False Claim"] == "+"


def test_supported_text_with_a_generator_signature_is_ai_generated() -> None:
    items = _ids([make_item("statement_supported", "claim", "a"), make_item("generator_signature", "forensics", "b")])
    assert decide(items)["verdict"] == "AI-Generated"


def test_false_text_and_ai_image_with_equal_backing_is_a_named_tie() -> None:
    items = _ids([make_item("statement_refuted_factcheck", "claim", "a"), make_item("generator_signature", "forensics", "b")])
    decision = decide(items)
    assert decision["verdict"] == "Inconclusive"
    assert "خبر كاذب" in decision["reason_ar"] and "مفبركة بالذكاء الاصطناعي" in decision["reason_ar"]


def test_high_harm_post_needs_a_strong_text_refutation() -> None:
    moderate = _ids([make_item("statement_refuted_news", "claim", "a")])
    assert decide(moderate, high_harm=True)["verdict"] == "Inconclusive"
    strong = _ids([make_item("statement_refuted_factcheck", "claim", "a")])
    assert decide(strong, high_harm=True)["verdict"] == "False Claim"


def test_same_story_fact_check_rated_false_supports_false_claim() -> None:
    assert make_item("factcheck_match_false", "osint", "a", same_story=True).stance["False Claim"] == "+"
    assert make_item("factcheck_match_false", "osint", "a").stance["False Claim"] == "0"


def test_three_questions_from_the_matrix() -> None:
    items = _ids(
        [
            make_item("statement_refuted_news", "claim", "a"),
            make_item("earlier_copy_consistent", "osint", "b"),
            make_item("missing_exif", "forensics", "c"),
        ]
    )
    q = three_questions(items, _state())
    assert q["text"]["answer"] == "refuted" and q["text"]["item_ids"] == ["E1"]
    assert q["image_synthetic"]["answer"] == "no_sign"
    assert q["image_fits_post"]["answer"] == "consistent"


def test_three_questions_image_answers() -> None:
    both = _ids([make_item("generator_signature", "forensics", "a"), make_item("copy_region_altered", "osint", "b")])
    assert three_questions(both, _state())["image_synthetic"]["answer"] == "ai_and_edited"
    edited = _ids([make_item("copy_region_altered", "osint", "a")])
    assert three_questions(edited, _state())["image_synthetic"]["answer"] == "edited"
    old = _ids([make_item("earlier_copy_predates_event", "osint", "a")])
    assert three_questions(old, _state())["image_fits_post"]["answer"] == "contradicted"


def test_three_questions_without_a_completed_agent_say_not_checked() -> None:
    state = _state(claim_report={"status": "failed"}, osint_report={"status": "failed"})
    q = three_questions([], state)
    assert q["text"]["answer"] == "not_checked"
    assert q["image_fits_post"]["answer"] == "not_checked"
    assert q["image_synthetic"]["answer"] == "no_sign"
    assert three_questions([], _state())["text"]["answer"] == "unverified"


def test_question_wording_never_names_a_verdict() -> None:
    labels = list(VERDICT_DISPLAY_AR.values())
    for text in [*ANSWER_AR.values(), *QUESTION_TITLES_AR.values()]:
        assert not any(label in text for label in labels), text


def test_decision_node_returns_false_claim_and_the_questions() -> None:
    claim_report = {
        "status": "completed",
        "claims": [
            {
                "status": "refuted",
                "statement_ar": "وقع الحدث اليوم",
                "sources": [{"kind": "fact_check", "stance": "refutes", "url": "https://example.org/check"}],
            }
        ],
    }
    out = decision_agent(_state(claim_report=claim_report), use_red_team=False)  # type: ignore[arg-type]
    assert out["final_verdict"]["category"] == "False Claim"
    questions = out["decision"]["questions"]
    assert [questions[k]["answer"] for k in ("text", "image_synthetic", "image_fits_post")] == ["refuted", "no_sign", "unknown"]
    report = out["final_verdict"]["detailed_arabic_report"]
    assert "### الأسئلة الثلاثة" in report
    assert report_consistent(report, "False Claim")
    assert all(line in report for line in questions_ar_lines(questions))
