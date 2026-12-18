"""The AI-image score is read against its calibrated threshold, never shown as a probability."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pytest

from core.evidence import ai_score_reading, ai_score_text_ar
from exporter.pdf_generator import _forensics_context


def _report(score: Optional[float], above: Optional[bool], available: bool = True) -> Dict[str, Any]:
    calibration = {"available": available, "threshold": 0.979, "above_threshold": above}
    return {"status": "ok", "ai_probability": score, "ai_detection": {"calibration": calibration}}


@pytest.mark.parametrize(
    ("report", "reading"),
    [
        (_report(0.62, False), "below"),
        (_report(0.99, True), "above"),
        (_report(0.62, None), "raw"),
        (_report(0.62, None, available=False), "raw"),
        (_report(None, None), None),
        ({"ai_probability": 0.93}, "raw"),
    ],
)
def test_reading(report: Dict[str, Any], reading: Optional[str]) -> None:
    assert ai_score_reading(report) == reading
    assert _forensics_context(report)["ai_reading"] == reading


def test_below_the_threshold_is_said_to_be_no_sign_and_no_proof() -> None:
    text = ai_score_text_ar(_report(0.62, False))
    assert "62%" in text and "98%" in text
    assert "فلا تُعدّ علامة توليد" in text and "لا يثبت أن الصورة حقيقية" in text


def test_the_old_probability_sentence_of_a_stored_run_is_replaced() -> None:
    old = "احتمال التوليد بالذكاء الاصطناعي المقدّر: 62% (تقدير احتمالي). نوع المصدر الرقمي المصرّح به: x."
    summary = _forensics_context({**_report(0.62, False), "summary": old})["summary"]
    assert "تقدير احتمالي" not in summary and "فلا تُعدّ علامة توليد" in summary
    assert summary.endswith("نوع المصدر الرقمي المصرّح به: x.")


def test_a_generator_signature_is_a_sign_even_with_a_low_score() -> None:
    signed = {**_report(0.62, False), "provenance": {"ai_generator_signatures": ["Midjourney"]}}
    assert _forensics_context(signed)["ai_sign"] is True
    assert _forensics_context(_report(0.62, False))["ai_sign"] is False
