"""Competing-hypotheses decision: fixed rules over evidence items, a red team, a report writer.

1. ``red_team_agent`` reads the evidence items that support the leading verdict and proposes
   an alternative explanation for each. An item is downgraded only when the alternative is
   grounded in another item of an allowed kind (``core.evidence.GROUNDING``).
2. ``decision_agent`` applies those downgrades and computes the verdict, risk score and
   confidence from the matrix with the rules in ``evaluation/EVIDENCE_RULES.md``.
3. ``report_agent`` asks the language model to write the Arabic report. It cannot change the
   verdict: a report naming another verdict is replaced by a fixed template.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from agents import UNTRUSTED_NOTICE, compact_json, get_shared_cache_manager, invoke_structured, wrap_untrusted
from core.evidence import (
    AI,
    AUTH,
    DM,
    DOWNGRADE,
    FC,
    GROUNDING,
    GUILTY,
    HYPOTHESES,
    OOC,
    EvidenceItem,
    extract_evidence,
)
from core.media_bias import post_outlet_bias
from core.media_ownership import post_outlet_owner
from core.risk import compute_risk, risk_ar_lines
from core.state import VERDICT_DISPLAY_AR, InvestigationState, Verdict, make_final_verdict

logger = logging.getLogger(__name__)

REPORT_KEYS = ("forensics_report", "osint_report", "claim_report")
MIN_GUILTY_MARGIN = 2
FAILED_AGENT_CONFIDENCE_CAP = 0.7
STRENGTH_AR = {"strong": "قوي", "moderate": "متوسط", "weak": "ضعيف"}
STANCE_AR = {"+": "يتسق", "-": "يناقض", "0": "محايد"}


# Matrix and rules ------------------------------------------------------------------------


def inconsistency(items: List[EvidenceItem]) -> Dict[str, int]:
    """I(h): total weight of the items inconsistent with each hypothesis."""
    return {h: sum(i.weight for i in items if i.stance[h] == "-") for h in HYPOTHESES}


def support(items: List[EvidenceItem], hypothesis: str) -> List[EvidenceItem]:
    """Items that favour a false-claim hypothesis over Authentic."""
    return [i for i in items if i.stance[hypothesis] == "+" and i.stance[AUTH] == "-"]


def authentic_support(items: List[EvidenceItem]) -> List[EvidenceItem]:
    return [i for i in items if i.stance[AUTH] == "+"]


def _qualifies(items: List[EvidenceItem], high_harm: bool) -> bool:
    strong = [i for i in items if i.strength == "strong"]
    moderate_sources = {i.source for i in items if i.strength == "moderate"}
    if high_harm:
        return bool(strong)
    return bool(strong) or len(moderate_sources) >= 2


def leading_hypothesis(items: List[EvidenceItem]) -> Optional[str]:
    """The false-claim hypothesis the red team should test, or Authentic, or None."""
    scores = inconsistency(items)
    supported = [h for h in GUILTY if support(items, h)]
    if supported:
        return min(supported, key=lambda h: (scores[h], -sum(i.weight for i in support(items, h))))
    return AUTH if authentic_support(items) else None


def decide(items: List[EvidenceItem], *, high_harm: bool = False, failed_agents: Optional[List[str]] = None) -> Dict[str, Any]:
    """Verdict and confidence from the matrix (EVIDENCE_RULES.md, Decision); risk comes from ``core.risk``."""
    scores = inconsistency(items)
    for_auth = sum(i.weight for i in authentic_support(items))

    qualified: List[Tuple[str, int, int]] = []
    for h in GUILTY:
        backing = support(items, h)
        if _qualifies(backing, high_harm) and scores[AUTH] - scores[h] >= MIN_GUILTY_MARGIN:
            qualified.append((h, scores[h], sum(i.weight for i in backing)))
    verdict = Verdict.INCONCLUSIVE.value
    reason = "لا تستوفي الأدلة شروط أي حكم، فالقضية غير حاسمة."
    if qualified:
        qualified.sort(key=lambda q: (q[1], -q[2]))
        best = qualified[0]
        if len(qualified) > 1 and (qualified[1][1], qualified[1][2]) == (best[1], best[2]):
            reason = f"تعادلت فرضيتان ({VERDICT_DISPLAY_AR[Verdict(best[0])]} و{VERDICT_DISPLAY_AR[Verdict(qualified[1][0])]})، فالقضية غير حاسمة."
        else:
            verdict = best[0]
            margin = scores[AUTH] - best[1]
            reason = (
                f"فرضية «{VERDICT_DISPLAY_AR[Verdict(verdict)]}» هي الأقل تناقضاً مع الأدلة (درجة تناقض {best[1]}) "
                f"وتسندها أدلة كافية، وتتفوق على فرضية الصحة بفارق {margin}."
            )
    elif not any(i.stance[AUTH] == "-" and i.strength in {"strong", "moderate"} for i in items) and any(
        i.strength in {"strong", "moderate"} for i in authentic_support(items)
    ):
        verdict = AUTH
        reason = "لا يناقض فرضيةَ الصحة أيُّ دليل متوسط أو قوي، ويؤيدها دليل متوسط أو قوي واحد على الأقل."

    if verdict in GUILTY:
        confidence = min(0.95, 0.5 + 0.1 * (scores[AUTH] - scores[verdict]))
    elif verdict == AUTH:
        confidence = min(0.9, 0.5 + 0.1 * for_auth)
    else:
        confidence = 0.3
    if failed_agents and confidence > FAILED_AGENT_CONFIDENCE_CAP:
        confidence = FAILED_AGENT_CONFIDENCE_CAP
    return {
        "verdict": verdict,
        "confidence": round(confidence, 2),
        "inconsistency": scores,
        "support_weight": {h: sum(i.weight for i in support(items, h)) for h in GUILTY},
        "authentic_support_weight": for_auth,
        "reason_ar": reason,
        "failed_agents": list(failed_agents or []),
    }


# The three questions a news post is judged on ---------------------------------------------
#
# Each answer is read from the evidence items' stances, never from a language model:
#   text             <- the False Claim column (FC)
#   image_synthetic  <- the AI-Generated and Digitally Manipulated columns
#   image_fits_post  <- the Out-of-Context column
# The Arabic wording avoids the verdict labels, so a report that quotes it still names only
# the computed verdict (see ``report_consistent``).

QUESTION_TITLES_AR: Dict[str, str] = {
    "text": "هل نص الخبر صحيح؟",
    "image_synthetic": "هل الصورة مولّدة بالذكاء الاصطناعي أو معدّلة؟",
    "image_fits_post": "هل الصورة تخص هذا الخبر فعلاً؟",
}
QUESTION_AGENTS: Dict[str, Tuple[str, ...]] = {
    "text": ("claim_report",),
    "image_synthetic": ("forensics_report",),
    "image_fits_post": ("osint_report",),
}
ANSWER_AR: Dict[str, str] = {
    # text
    "refuted": "تنفيه المصادر",
    "old_story": "قصة قديمة أُعيد نشرها على أنها جديدة",
    "supported": "تؤيده المصادر",
    "unverified": "لم يُعثر على مصادر تؤكده أو تنفيه",
    # image_synthetic
    "ai": "توجد علامات توليد بالذكاء الاصطناعي",
    "edited": "توجد مؤشرات تعديل في البكسلات",
    "ai_and_edited": "توجد علامات توليد ومؤشرات تعديل معاً",
    "no_sign": "لم يُعثر على علامة توليد أو تعديل",
    # image_fits_post
    "contradicted": "توجد أدلة على أنها من حدث أو زمن آخر",
    "consistent": "الأدلة المتوفرة تتسق مع الخبر",
    "unknown": "لا توجد أدلة كافية لمعرفة ذلك",
    # shared
    "disputed": "الأدلة متعارضة",
    "not_checked": "لم يُفحص (الفحص لم يكتمل أو غير ذي صلة)",
    "not_requested": "لم يُطلب فحص الصورة",
}
_STRENGTH_ORDER = {"weak": 1, "moderate": 2, "strong": 3}


def _strongest(items: List[EvidenceItem]) -> Optional[str]:
    return max((i.strength for i in items), key=_STRENGTH_ORDER.__getitem__) if items else None


def _agents_ran(state: InvestigationState, keys: Tuple[str, ...]) -> bool:
    return any(str((state.get(k) or {}).get("status")) == "completed" for k in keys)


def three_questions(items: List[EvidenceItem], state: InvestigationState) -> Dict[str, Dict[str, Any]]:
    """Answer the three questions about the post from the evidence matrix.

    Text OSINT items (source ``osint_text``) answer question 1 only: an old story re-shared as new
    is about the text, not the image. Without the image check both image questions are
    ``not_requested`` and drop out of the risk score.
    """
    image_check = bool(state.get("image_check", True))

    def answer(question: str, negative: List[EvidenceItem], positive: List[EvidenceItem], neg: str, pos: str, empty: str) -> Dict[str, Any]:
        if negative and positive:
            code, driving = "disputed", negative + positive
        elif negative:
            code, driving = neg, negative
        elif positive:
            code, driving = pos, positive
        elif question != "text" and not image_check:
            code, driving = "not_requested", []
        else:
            code = empty if _agents_ran(state, QUESTION_AGENTS[question]) else "not_checked"
            driving = []
        return {
            "title_ar": QUESTION_TITLES_AR[question],
            "answer": code,
            "answer_ar": ANSWER_AR[code],
            "strength": _strongest(driving),
            "item_ids": [i.item_id for i in driving],
        }

    image_items = [i for i in items if i.source != "osint_text"]
    story_items = [i for i in items if i.source == "osint_text"]
    old_story = [i for i in story_items if i.stance[OOC] == "+"]
    refuted = [i for i in items if i.stance[FC] == "+"]
    ai_items = [i for i in image_items if i.stance[AI] == "+"]
    dm_items = [i for i in image_items if i.stance[DM] == "+"]
    found = "ai_and_edited" if ai_items and dm_items else "ai" if ai_items else "edited"
    synthetic = answer("image_synthetic", ai_items + dm_items, [], found, "", "no_sign")
    return {
        "text": answer(
            "text",
            refuted + old_story,
            [i for i in items if i.stance[FC] == "-"],
            "refuted" if refuted else "old_story",
            "supported",
            "unverified",
        ),
        "image_synthetic": synthetic,
        "image_fits_post": answer(
            "image_fits_post",
            [i for i in image_items if i.stance[OOC] == "+"],
            [i for i in image_items if i.stance[OOC] == "-" or (i.stance[AUTH] == "+" and i.source == "osint")],
            "contradicted",
            "consistent",
            "unknown",
        ),
    }


def questions_ar_lines(questions: Dict[str, Dict[str, Any]]) -> List[str]:
    """One Arabic line per question, for the report."""
    lines = []
    for q in questions.values():
        basis = ""
        if q.get("item_ids"):
            basis = f" (أقوى دليل: {STRENGTH_AR.get(q.get('strength') or '', '')}؛ الأدلة: {', '.join(q['item_ids'])})"
        lines.append(f"- {q['title_ar']} {q['answer_ar']}{basis}.")
    return lines


def _failed_agents(state: InvestigationState) -> List[str]:
    """Agents whose evidence is missing; a deliberately skipped agent is not missing."""
    return [
        key.replace("_report", "")
        for key in REPORT_KEYS
        if str((state.get(key) or {}).get("status") or "missing") not in {"completed", "skipped"}
    ]


def _high_harm(state: InvestigationState) -> bool:
    return (state.get("case_context") or {}).get("false_positive_harm") == "high"


# Red team --------------------------------------------------------------------------------


class Challenge(BaseModel):
    item_id: str
    alternative_ar: str = Field(description="The most plausible innocent or alternative explanation, in Arabic")
    grounded_in: Optional[str] = Field(
        default=None, description="Id of ANOTHER listed item that directly supports the alternative, or null"
    )


class RedTeamOutput(BaseModel):
    challenges: List[Challenge] = Field(default_factory=list)


def red_team_targets(items: List[EvidenceItem]) -> List[EvidenceItem]:
    """Moderate or strong items behind the leading verdict."""
    leading = leading_hypothesis(items)
    if leading is None:
        return []
    backing = authentic_support(items) if leading == AUTH else support(items, leading)
    return [i for i in backing if i.strength in {"strong", "moderate"}]


def _item_line(item: EvidenceItem) -> str:
    return f"[{item.item_id}] kind={item.kind} strength={item.strength} source={item.source}: {item.statement_ar}"


# Fixed alternative explanations for grounded pairs (item kind, grounding kind). Used when the
# model gives no grounded challenge, so a grounded downgrade never depends on the model's answer.
RULE_ALTERNATIVES_AR: Dict[Tuple[str, str], str] = {
    ("ela_outliers", "platform_recompression"): (
        "إعادة ضغط الصورة على المنصات تُحدث تفاوتاً في مستوى الخطأ بين مناطقها يشبه آثار التعديل، "
        "فلا تكفي مناطق تحليل مستوى الخطأ الشاذة وحدها دليلاً على التلاعب."
    ),
    ("ela_outliers", "text_in_image"): (
        "النصوص والحواف الحادة في الصورة تُظهر مستوى خطأ مرتفعاً بطبيعتها، فقد تفسّر المناطق الشاذة."
    ),
    ("ai_score_above_threshold", "platform_recompression"): (
        "إعادة الضغط تغيّر الأنماط الدقيقة التي يعتمد عليها مصنّف التوليد، فترتفع درجته في صور حقيقية."
    ),
    ("earlier_copy_predates_event", "partial_match"): (
        "التطابق جزئي (قص)، فقد تكون النسخة الأقدم صورة أخرى من المشهد نفسه لا الصورة ذاتها."
    ),
    ("earlier_copy_different_story", "partial_match"): (
        "التطابق جزئي (قص)، فقد تكون النسخة الأقدم صورة أخرى من المشهد نفسه لا الصورة ذاتها."
    ),
}


def rule_grounded_challenges(items: List[EvidenceItem], llm_challenges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Add a grounded challenge for every moderate/strong item whose allowed grounding item exists.

    The grounding pairs in ``GROUNDING`` are fixed rules, so the downgrade they allow is applied
    whether or not the model named the grounding item, and to every such item, not only those
    behind the leading hypothesis (amendment 8). A model challenge that is already grounded is
    kept; one that is not gets the grounding id and keeps the model's wording.
    """
    by_item = {str(c.get("item_id")): dict(c) for c in llm_challenges}
    ids = {i.item_id: i for i in items}
    for item in items:
        if item.strength == "weak":
            continue
        grounding = next((g for g in items if g is not item and g.kind in GROUNDING.get(item.kind, ())), None)
        if grounding is None:
            continue
        existing = by_item.get(item.item_id)
        cited = ids.get(str((existing or {}).get("grounded_in") or ""))
        if existing and cited is not None and cited.kind in GROUNDING.get(item.kind, ()):
            continue
        by_item[item.item_id] = {
            "item_id": item.item_id,
            "alternative_ar": (existing or {}).get("alternative_ar") or RULE_ALTERNATIVES_AR.get((item.kind, grounding.kind), ""),
            "grounded_in": grounding.item_id,
            "kind": item.kind,
            "rule_grounded": True,
        }
    return list(by_item.values())


def red_team_agent(state: InvestigationState) -> Dict[str, Any]:
    """Challenge each item behind the leading verdict; record the alternatives.

    The model proposes alternatives for the items behind the leading verdict; grounded pairs are
    then applied by rule to every moderate or strong item (``rule_grounded_challenges``).
    """
    items = extract_evidence(state)
    targets = red_team_targets(items)
    errors: List[str] = []
    challenges: List[Dict[str, Any]] = []
    if targets:
        others = [i for i in items if i not in targets]
        prompt = (
            "ROLE: Red team in an image-verification investigation. Your job is to prevent false conclusions.\n"
            f"{UNTRUSTED_NOTICE}\n\n"
            "For EACH challenged item below, give the most plausible alternative explanation (alternative_ar, "
            "formal Arabic). Typical ones: messaging-platform recompression explains ELA noise; text or sharp edges "
            "explain ELA outliers; a crop of a different photo explains a partial match; a search-engine date is "
            "not a publication date. If ANOTHER listed item directly supports your alternative, put its id in "
            "grounded_in; otherwise null. Do not invent findings and do not cite items that do not support you.\n\n"
            + wrap_untrusted("challenged_items", "\n".join(_item_line(i) for i in targets), 4000)
            + "\n\n"
            + wrap_untrusted("other_items", "\n".join(_item_line(i) for i in others) or "(none)", 4000)
        )
        try:
            output = invoke_structured(prompt, RedTeamOutput, tier="court")
            target_ids = {i.item_id for i in targets}
            challenges = [
                {**c.model_dump(), "kind": next(i.kind for i in targets if i.item_id == c.item_id)}
                for c in output.challenges
                if c.item_id in target_ids
            ]
        except Exception as exc:
            logger.warning("Red team failed: %s", exc)
            errors.append(f"red_team: {type(exc).__name__}: {exc}")
    challenges = rule_grounded_challenges(items, challenges)
    update: Dict[str, Any] = {
        "red_team_challenges": challenges,
        "evidence_log": [f"red team: {len(challenges)} challenge(s) on {len(targets)} target item(s)"],
    }
    if errors:
        update["errors"] = errors
    return update


def apply_challenges(items: List[EvidenceItem], challenges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Downgrade challenged items whose alternative is grounded in an allowed item kind."""
    by_id = {i.item_id: i for i in items}
    outcomes: List[Dict[str, Any]] = []
    for challenge in challenges:
        item = by_id.get(str(challenge.get("item_id")))
        if item is None:
            continue
        item.challenge_ar = str(challenge.get("alternative_ar") or "")
        grounding = by_id.get(str(challenge.get("grounded_in") or ""))
        accepted = bool(grounding and grounding is not item and grounding.kind in GROUNDING.get(item.kind, ()))
        if accepted and item.strength != "weak":
            before = item.strength
            item.strength = DOWNGRADE[item.strength]
            item.downgraded_by = grounding.item_id  # type: ignore[union-attr]
            outcomes.append({**challenge, "accepted": True, "from": before, "to": item.strength})
        else:
            outcomes.append({**challenge, "accepted": False})
    return outcomes


# Decision node ---------------------------------------------------------------------------


def template_report(decision: Dict[str, Any], items: List[EvidenceItem], challenges: List[Dict[str, Any]]) -> str:
    """Fixed Arabic report, used when the model is unavailable or contradicts the verdict."""
    verdict_ar = VERDICT_DISPLAY_AR[Verdict(decision["verdict"])]
    lines = [
        "### الحكم",
        f"{verdict_ar} ({decision['verdict']}). درجة الخطورة {decision['risk_score']} من 100، والثقة {decision['confidence']:.0%}.",
        "",
        "### سبب الحكم",
        decision["reason_ar"],
        "",
    ]
    if decision.get("questions"):
        lines += ["### الأسئلة الثلاثة", *questions_ar_lines(decision["questions"]), ""]
    if decision.get("risk_breakdown"):
        lines += ["### كيف حُسبت نسبة الخطورة", *risk_ar_lines(decision["risk_breakdown"]), ""]
    lines.append("### الأدلة")
    if not items:
        lines.append("لم تُنتج الفحوص أي دليل.")
    for item in items:
        stance = "، ".join(f"{VERDICT_DISPLAY_AR[Verdict(h)]}: {STANCE_AR[item.stance[h]]}" for h in HYPOTHESES)
        note = f" (خُفّض بعد اعتراض الفريق الأحمر استناداً إلى {item.downgraded_by})" if item.downgraded_by else ""
        if item.bias_note_ar:
            note += f" ({item.bias_note_ar})"
        lines.append(f"- [{item.item_id}] {item.statement_ar} — قوة الدليل: {STRENGTH_AR[item.strength]}{note}. {stance}.")
    if challenges:
        lines += ["", "### اعتراضات الفريق الأحمر"]
        for c in challenges:
            status = "قُبل وخُفّض الدليل" if c.get("accepted") else "سُجّل دون أثر لعدم استناده إلى دليل آخر"
            lines.append(f"- على {c.get('item_id')}: {c.get('alternative_ar')} ({status}).")
    lines += [
        "",
        "### حدود التحليل",
        "الدرجات الجنائية احتمالية، وغياب الدليل لا يثبت الصحة. الحكم محسوب بقواعد ثابتة من مصفوفة الأدلة أعلاه.",
    ]
    if decision.get("failed_agents"):
        lines.append("تعذّر تشغيل بعض الفحوص (" + "، ".join(decision["failed_agents"]) + ")، فالأدلة ناقصة.")
    return "\n".join(lines)


def decision_agent(state: InvestigationState, *, use_red_team: bool = True) -> Dict[str, Any]:
    """Apply the red team's grounded downgrades and compute the verdict from the matrix."""
    items = extract_evidence(state)
    outcomes = apply_challenges(items, state.get("red_team_challenges") or []) if use_red_team else []
    failed = _failed_agents(state)
    if len(failed) == len(REPORT_KEYS):
        decision = {
            "verdict": Verdict.INCONCLUSIVE.value,
            "confidence": 0.0,
            "inconsistency": {h: 0 for h in HYPOTHESES},
            "support_weight": {h: 0 for h in GUILTY},
            "authentic_support_weight": 0,
            "reason_ar": "لم يكتمل أي من فحوص جمع الأدلة، فلا توجد أدلة يمكن الحكم بناءً عليها.",
            "failed_agents": failed,
        }
    else:
        before = decide(extract_evidence(state), high_harm=_high_harm(state), failed_agents=failed)["verdict"]
        decision = decide(items, high_harm=_high_harm(state), failed_agents=failed)
        decision["verdict_before_red_team"] = before
    decision["questions"] = three_questions(items, state)
    decision["image_check"] = bool(state.get("image_check", True))
    if decision["verdict"] == Verdict.AUTHENTIC.value and not decision["image_check"]:
        decision["reason_ar"] += " حُكم على النص فقط؛ لم تُفحص الصورة."
    metadata = state.get("source_metadata") or {}
    decision["source_bias"] = post_outlet_bias(state.get("source_url"), metadata.get("site_name"))
    # Context only: the owner never enters the verdict or the risk score.
    decision["source_owner"] = post_outlet_owner(
        state.get("source_url"),
        [state.get("claim_text") or "", str((state.get("case_context") or {}).get("asserted_place") or "")],
    )
    risk = compute_risk(decision["questions"], decision["source_bias"])
    decision["risk_score"] = risk["risk_score"]
    decision["risk_breakdown"] = risk
    verdict = make_final_verdict(
        decision["verdict"], decision["risk_score"], decision["confidence"], template_report(decision, items, outcomes)
    )
    return {
        "evidence_items": [i.model_dump() for i in items],
        "red_team_challenges": outcomes,
        "decision": decision,
        "final_verdict": dict(verdict),
        "evidence_log": [
            f"decision: {decision['verdict']} risk={decision['risk_score']} I={decision['inconsistency']} "
            f"items={len(items)} downgraded={sum(1 for o in outcomes if o.get('accepted'))}"
        ],
    }


# Report writer ---------------------------------------------------------------------------


class ReportText(BaseModel):
    detailed_arabic_report: str = Field(min_length=200)


def report_consistent(report: str, verdict: str) -> bool:
    """The report's opening names the computed verdict and no other."""
    head = report[:400]
    named = {v for v in Verdict if VERDICT_DISPLAY_AR[v] in head or v.value in head}
    return Verdict(verdict) in named and len(named) == 1


def report_agent(state: InvestigationState, *, persist_to_cache: bool = True) -> Dict[str, Any]:
    """Write the Arabic report around the computed verdict and store the case."""
    final = dict(state.get("final_verdict") or {})
    decision = state.get("decision") or {}
    updates: Dict[str, Any] = {}
    if final and decision:
        verdict_ar = VERDICT_DISPLAY_AR[Verdict(final["category"])]
        context = state.get("case_context") or {}
        prompt = (
            "ROLE: Report writer for an image-verification investigation. The verdict is ALREADY decided by fixed "
            "rules; you explain it, you do not change it.\n"
            f"{UNTRUSTED_NOTICE}\n\n"
            f"VERDICT: {verdict_ar} ({final['category']}), risk {final['risk_score']}/100, confidence {final['confidence']:.2f}.\n"
            f"WHY (rule outcome): {decision.get('reason_ar', '')}\n"
            "THE THREE QUESTIONS (computed from the evidence; report them as given):\n"
            + "\n".join(questions_ar_lines(decision.get("questions") or {}))
            + "\nHOW THE RISK SCORE WAS COMPUTED (fixed formula; report it as given):\n"
            + "\n".join(risk_ar_lines(decision.get("risk_breakdown") or {}))
            + "\n\n"
            + wrap_untrusted("case_context", compact_json(context, 2500), 3000)
            + "\n\n"
            + wrap_untrusted("evidence_items", compact_json(state.get("evidence_items") or [], 6000), 6500)
            + "\n\n"
            + wrap_untrusted("red_team", compact_json(state.get("red_team_challenges") or [], 2500), 3000)
            + "\n\n"
            "Write detailed_arabic_report in formal Modern Standard Arabic with these sections: الحكم (start with "
            f"exactly «{verdict_ar}» and name no other verdict), الأسئلة الثلاثة (the three answers above, in that "
            "order: is the text true, is the image AI-generated or edited, does the image belong to this post), كيف حُسبت "
            "نسبة الخطورة (the axes, weights and scores above, unchanged), تحليل الموقف (answer each key question of the case "
            "context), الأدلة (each item with its id and strength, saying what it can and cannot show), اعتراضات "
            "الفريق الأحمر, حدود التحليل, التوصية. Say that forensic scores are probabilities. Cite only facts present above."
        )
        try:
            text = invoke_structured(prompt, ReportText, tier="court").detailed_arabic_report
            if report_consistent(text, final["category"]):
                final["detailed_arabic_report"] = text.strip()
                updates["evidence_log"] = ["report: written by the language model"]
            else:
                updates["evidence_log"] = ["report: model text named another verdict; fixed template kept"]
        except Exception as exc:
            logger.warning("Report writer failed: %s", exc)
            updates["errors"] = [f"report: {type(exc).__name__}: {exc}"]
        updates["final_verdict"] = final
    if persist_to_cache and final:
        try:
            get_shared_cache_manager().save_to_cache({**state, "final_verdict": final})  # type: ignore[typeddict-item]
        except Exception as exc:
            logger.warning("Could not persist case %s to cache: %s", state.get("case_id"), exc)
            updates.setdefault("errors", []).append(f"report: cache save failed: {type(exc).__name__}: {exc}")
    return updates
