"""Risk score: one fixed weighted formula over four axes, the same for every post.

    risk = round(100 × Σ wᵢ·sᵢ / Σ wᵢ)      summed over the axes that were checked

The verdict still comes from the evidence rules (``agents.decision.decide``); the risk score is a
separate, transparent number: how strongly the checks point to a misleading post. Every axis
and weight is listed in the UI and the report (``risk_breakdown``), and documented in
``evaluation/EVIDENCE_RULES.md`` (change of 2026-12-14). The weights were chosen with the owner
and are not tuned on benchmark cases.

An axis that was not checked (its agent failed, or there is no rated outlet) is left out and
the remaining weights are renormalised, so a missing check neither raises nor lowers the score.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

# (axis, weight, Arabic title). The weights sum to 1.
AXES: tuple[tuple[str, float, str], ...] = (
    ("text", 0.40, "صحة نص الخبر"),
    ("image_synthetic", 0.25, "الصورة مولّدة أو معدّلة"),
    ("image_fits_post", 0.25, "الصورة تخص الخبر"),
    ("outlet_bias", 0.10, "تحيّز الجهة الناشرة (AllSides)"),
)
WEIGHTS: Dict[str, float] = {name: weight for name, weight, _ in AXES}

# Score of an answer that points to a misleading post, by the strength of its strongest item,
# and of an answer that points to a genuine one.
AGAINST_POST: Dict[str, float] = {"strong": 1.0, "moderate": 0.8, "weak": 0.6}
FOR_POST: Dict[str, float] = {"strong": 0.0, "moderate": 0.15, "weak": 0.3}
UNKNOWN = 0.5
# No sign of generation or editing is weak reassurance: the detectors miss things.
NO_SIGN = 0.2

_AGAINST_ANSWERS = {"refuted", "old_story", "ai", "edited", "ai_and_edited", "contradicted"}
_FOR_ANSWERS = {"supported", "consistent"}
_UNKNOWN_ANSWERS = {"unverified", "unknown", "disputed"}


def answer_score(answer: Mapping[str, Any]) -> Optional[float]:
    """sᵢ for one of the three questions; None when the question was not checked."""
    code = str(answer.get("answer") or "not_checked")
    strength = str(answer.get("strength") or "weak")
    if code in _AGAINST_ANSWERS:
        return AGAINST_POST.get(strength, AGAINST_POST["weak"])
    if code in _FOR_ANSWERS:
        return FOR_POST.get(strength, FOR_POST["weak"])
    if code == "no_sign":
        return NO_SIGN
    if code in _UNKNOWN_ANSWERS:
        return UNKNOWN
    return None


def compute_risk(questions: Mapping[str, Mapping[str, Any]], outlet: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Risk score and its full breakdown from the three answers and the outlet's bias."""
    rows: List[Dict[str, Any]] = []
    for name, weight, title_ar in AXES:
        if name == "outlet_bias":
            rated = bool(outlet and outlet.get("rated"))
            score = float(outlet["bias_score"]) if rated else None  # type: ignore[index]
            basis = (
                f"{outlet.get('outlet')}: {outlet.get('rating_ar')}" if rated else str((outlet or {}).get("reason_ar") or "غير مصنّفة")
            )
        else:
            answer = questions.get(name) or {}
            score = answer_score(answer)
            basis = str(answer.get("answer_ar") or "لم يُفحص")
        rows.append({"axis": name, "title_ar": title_ar, "weight": weight, "score": score, "included": score is not None, "basis_ar": basis})

    total_weight = sum(r["weight"] for r in rows if r["included"])
    for r in rows:
        r["effective_weight"] = round(r["weight"] / total_weight, 4) if r["included"] and total_weight else 0.0
        r["contribution"] = round(100 * r["effective_weight"] * r["score"], 1) if r["included"] else 0.0
    if total_weight:
        risk = round(100 * sum(r["weight"] * r["score"] for r in rows if r["included"]) / total_weight)
    else:
        risk = round(100 * UNKNOWN)
    return {
        "risk_score": int(risk),
        "formula": "risk = round(100 × Σ wᵢ·sᵢ / Σ wᵢ) over the checked axes",
        "axes": rows,
        "included_weight": round(total_weight, 4),
    }


def risk_ar_lines(breakdown: Mapping[str, Any]) -> List[str]:
    """Arabic lines explaining the risk score, for the report."""
    lines = ["النسبة = 100 × مجموع (الوزن × الدرجة) ÷ مجموع أوزان المحاور المفحوصة."]
    for row in breakdown.get("axes") or []:
        if row.get("included"):
            lines.append(
                f"- {row['title_ar']}: الوزن {row['weight']:.0%}، الدرجة {row['score']:.2f} ({row['basis_ar']})، "
                f"المساهمة {row['contribution']:.1f} نقطة."
            )
        else:
            lines.append(f"- {row['title_ar']}: الوزن {row['weight']:.0%}، مستبعد من الحساب ({row['basis_ar']}).")
    lines.append(f"المجموع: {breakdown.get('risk_score')} من 100.")
    return lines
