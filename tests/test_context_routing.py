"""Situation-analysis routing rules (no LLM: the model's proposal is built by hand)."""

from __future__ import annotations

from typing import Any

from agents.context_agent import CaseContext, CheckDecision, apply_routing_rules


def _ctx(**overrides: Any) -> CaseContext:
    base = dict(
        claim_type="breaking_news",
        image_role="documentary",
        image_subject_ar="مشهد",
        time_sensitive=True,
        asserted_date="2026-12-01",
        asserted_place="الرياض",
        key_questions_ar=["هل الصورة حديثة؟"],
        false_positive_harm="low",
        classification_confidence=0.9,
        forensics=CheckDecision(),
        osint=CheckDecision(),
        summary_ar="ملخص",
    )
    base.update(overrides)
    return CaseContext(**base)


def test_identification_is_not_time_sensitive_and_high_harm_for_appeals() -> None:
    result = apply_routing_rules(_ctx(claim_type="missing_person_appeal", image_role="identification"))
    assert result["time_sensitive"] is False
    assert result["false_positive_harm"] == "high"


def test_every_check_runs_and_geochrono_is_gone() -> None:
    result = apply_routing_rules(_ctx(image_role="identification", classification_confidence=0.4))
    assert result["checks_run"] == ["forensics", "osint", "claim"]
    assert result["classification_uncertain"] is True
    assert result["time_sensitive"] is True


def test_facts_are_kept_from_the_model() -> None:
    result = apply_routing_rules(_ctx(facts_ar=["وقع انفجار في مرفأ بيروت في 4 أغسطس 2020."]))
    assert result["facts_ar"] == ["وقع انفجار في مرفأ بيروت في 4 أغسطس 2020."]


def test_user_override_replaces_model_role() -> None:
    result = apply_routing_rules(_ctx(image_role="illustrative", time_sensitive=False), "documentary")
    assert result["image_role"] == "documentary"
    assert result["user_override"] is True


def test_forensics_and_osint_always_run() -> None:
    result = apply_routing_rules(_ctx(forensics=CheckDecision(run=False), osint=CheckDecision(run=False)))
    assert {"forensics", "osint"} <= set(result["checks_run"])
