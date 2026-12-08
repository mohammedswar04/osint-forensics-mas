"""The adversarial courtroom: prosecutor, devil's advocate and judge.

The prosecutor records ``initial_verdict_guess`` before the defence speaks, so the effect
of the defence and the judge can be measured. The devil's advocate exists to challenge weak
evidence (stripped EXIF, recompression noise, mid-range classifier scores) and to separate
"fabricated image" from "real image in the wrong context". A failed evidence agent counts
as missing evidence, which pushes toward ``Inconclusive``, never toward a guilty verdict.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field

from agents import (
    UNTRUSTED_NOTICE,
    compact_json,
    get_shared_cache_manager,
    invoke_structured,
    wrap_untrusted,
)
from core.state import InvestigationState, Verdict, make_final_verdict

logger = logging.getLogger(__name__)

VerdictLiteral = Literal["Authentic", "Out-of-Context", "Digitally Manipulated", "AI-Generated", "Inconclusive"]
REPORT_KEYS = ("forensics_report", "osint_report", "geochrono_report")
FAILED_AGENT_CONFIDENCE_CAP = 0.7

VERDICT_GUIDE = (
    "Verdict categories (use exactly one of these strings):\n"
    "- Authentic: the image is genuine AND the claim matches its real time, place and event.\n"
    "- Out-of-Context: a real image reused with a false claim (wrong time, place or event).\n"
    "- Digitally Manipulated: pixels were edited (splicing, cloning, removal) to change meaning.\n"
    "- AI-Generated: the image was synthesised by a generative model.\n"
    "- Inconclusive: evidence is missing, weak or contradictory.\n"
)
EVIDENCE_WEIGHTS = (
    "Evidence weighting rules:\n"
    "- STRONG: a pHash-confirmed earlier publication that predates the claimed event "
    "(osint is_recycled=true, which is only set for time-sensitive posts); the same image published "
    "before for a different person, event or story (osint context_consistency.different_story > 0); "
    "embedded AI-generator signatures or IPTC trainedAlgorithmicMedia; a 'strong' geochrono contradiction.\n"
    "- MODERATE: AI probability >= 0.85 together with concrete visual artifacts; ELA outliers in a "
    "JPEG original; 'moderate' geochrono contradictions.\n"
    "- WEAK (never sufficient alone): missing EXIF; uniform ELA; ELA on non-JPEG files; AI "
    "probability between 0.3 and 0.85; uncalibrated spectral scores; editing software in EXIF.\n"
    "- osint is_recycled=null means UNKNOWN, not 'not recycled'.\n"
    "- A report with status 'failed' is MISSING evidence. Missing evidence lowers confidence and "
    "pushes toward Inconclusive; it is never evidence of guilt.\n"
    "- A report with status 'skipped' means the situation analysis judged that check irrelevant to "
    "this kind of post. It is neither missing evidence nor evidence of anything.\n"
)
CONTEXT_RULES = (
    "Situation rules (the CASE CONTEXT block comes from a situation analysis done before any test):\n"
    "- Judge the post by the case context's key_questions_ar, not by generic image tests.\n"
    "- If time_sensitive is false (e.g. a missing-person appeal or obituary with an old portrait), the "
    "age of the photo and earlier publications of it are NOT evidence of deception. Out-of-Context "
    "is allowed only if osint shows the same image used before for a DIFFERENT person, event or story "
    "(context_consistency 'different_story').\n"
    "- Anything listed in expectations_ar (old photo, low quality, screenshot, missing EXIF) is normal "
    "for this kind of post and must not be counted against it.\n"
    "- If false_positive_harm is 'high', do not choose a guilty verdict (Out-of-Context, Digitally "
    "Manipulated, AI-Generated) without at least one STRONG piece of evidence; otherwise choose "
    "Inconclusive or Authentic and explain why.\n"
    "- Read each check's result through its interpretation_ar in the case context.\n"
)


def _case_context_block(state: InvestigationState) -> str:
    context = state.get("case_context") or {}
    if not context:
        return "CASE CONTEXT: none recorded (situation analysis did not run); apply the generic rules."
    return "CASE CONTEXT:\n" + wrap_untrusted("case_context", compact_json(context, 4000), max_chars=4500)


class ProsecutionCase(BaseModel):
    indictment_ar: str = Field(min_length=40, description="Formal Arabic indictment")
    key_points_ar: List[str] = Field(default_factory=list, max_length=8)
    initial_verdict_guess: VerdictLiteral
    confidence: float = Field(ge=0.0, le=1.0)


class DefenseCase(BaseModel):
    defense_ar: str = Field(min_length=40, description="Formal Arabic defence")
    challenged_points_ar: List[str] = Field(default_factory=list, max_length=8)
    alternative_explanation_ar: str = ""
    recommended_verdict: VerdictLiteral


class JudgeRuling(BaseModel):
    category: VerdictLiteral
    risk_score: int = Field(ge=0, le=100)
    confidence: float = Field(ge=0.0, le=1.0)
    detailed_arabic_report: str = Field(min_length=200)


# Evidence packaging ----------------------------------------------------------------------


def _status(state: InvestigationState, key: str) -> str:
    return str((state.get(key) or {}).get("status") or "missing")


def _failed_agents(state: InvestigationState) -> List[str]:
    """Agents whose evidence is missing; a deliberately skipped agent is not missing."""
    return [key.replace("_report", "") for key in REPORT_KEYS if _status(state, key) not in {"completed", "skipped"}]


def _completed_agents(state: InvestigationState) -> List[str]:
    return [key.replace("_report", "") for key in REPORT_KEYS if _status(state, key) == "completed"]


def _evidence_block(state: InvestigationState) -> str:
    parts = [_case_context_block(state), wrap_untrusted("claim", state.get("claim_text", ""), max_chars=1500)]
    for key in REPORT_KEYS:
        report = state.get(key) or {"status": "failed", "reason": "no report produced"}
        parts.append(wrap_untrusted(key, compact_json(report), max_chars=6500))
    failed = _failed_agents(state)
    if failed:
        parts.append(f"FAILED / MISSING evidence agents: {', '.join(failed)}")
    skipped = [k.replace("_report", "") for k in REPORT_KEYS if _status(state, k) == "skipped"]
    if skipped:
        parts.append(f"SKIPPED as irrelevant to this kind of post (not missing): {', '.join(skipped)}")
    return "\n\n".join(parts)


# Nodes -----------------------------------------------------------------------------------


def prosecutor_agent(state: InvestigationState) -> Dict[str, Any]:
    """Build the strongest honest case that the claim is false; record the initial guess."""
    prompt = (
        "ROLE: Public prosecutor in a digital-forensics tribunal about a news image and its claim.\n"
        f"{UNTRUSTED_NOTICE}\n\n{VERDICT_GUIDE}\n{EVIDENCE_WEIGHTS}\n{CONTEXT_RULES}\n"
        "Build the strongest case that the claim is false or misleading, using ONLY the evidence "
        "below. Cite which report each point comes from. Do not invent facts. If the evidence is "
        "thin, say so and choose Inconclusive.\n"
        "Write indictment_ar and key_points_ar in formal Modern Standard Arabic. Then give "
        "initial_verdict_guess and your confidence.\n\n"
        f"{_evidence_block(state)}"
    )
    try:
        case = invoke_structured(prompt, ProsecutionCase)
    except Exception as exc:
        logger.warning("Prosecutor failed: %s", exc)
        return {
            "prosecutor_argument": "تعذّر على الادعاء العام صياغة مرافعته بسبب خطأ تقني؛ لا توجد مرافعة إدانة.",
            "initial_verdict_guess": Verdict.INCONCLUSIVE.value,
            "errors": [f"prosecutor: {type(exc).__name__}: {exc}"],
        }
    points = "\n".join(f"- {p}" for p in case.key_points_ar)
    argument = case.indictment_ar.strip() + (f"\n\nأبرز نقاط الاتهام:\n{points}" if points else "")
    return {
        "prosecutor_argument": argument,
        "initial_verdict_guess": case.initial_verdict_guess,
        "evidence_log": [f"court: prosecutor initial_verdict_guess={case.initial_verdict_guess} (confidence {case.confidence:.2f})"],
    }


def devils_advocate_agent(state: InvestigationState) -> Dict[str, Any]:
    """Attack weak points in the prosecution to prevent false positives."""
    prompt = (
        "ROLE: Devil's advocate (defence counsel). Your job is to prevent false positives.\n"
        f"{UNTRUSTED_NOTICE}\n\n{VERDICT_GUIDE}\n{EVIDENCE_WEIGHTS}\n{CONTEXT_RULES}\n"
        "Challenge the prosecution point by point. You must explicitly address:\n"
        "1. Could missing EXIF or ELA noise be explained by WhatsApp / Telegram / Facebook / X "
        "recompression rather than tampering?\n"
        "2. Is the image possibly 100% authentic pixel-wise but framed in a misleading context? "
        "If so the correct verdict is Out-of-Context, not Digitally Manipulated or AI-Generated.\n"
        "3. Are AI-probability or spectral scores mid-range or uncalibrated, and therefore weak?\n"
        "4. Does any failed agent mean evidence is missing rather than incriminating?\n"
        "5. Does the kind of post (case context) explain what looks like evidence? For example, an "
        "old portrait in a missing-person appeal is expected, not deceptive.\n"
        "Concede points that are genuinely strong. Do not invent facts. Write in formal Modern "
        "Standard Arabic and give the verdict you think the evidence actually supports.\n\n"
        f"{wrap_untrusted('prosecutor_argument', state.get('prosecutor_argument', ''), max_chars=4000)}\n"
        f"Prosecutor's initial verdict guess: {state.get('initial_verdict_guess', '')}\n\n"
        f"{_evidence_block(state)}"
    )
    try:
        case = invoke_structured(prompt, DefenseCase)
    except Exception as exc:
        logger.warning("Devil's advocate failed: %s", exc)
        return {
            "defender_argument": "تعذّر على الدفاع تقديم مرافعته بسبب خطأ تقني.",
            "errors": [f"devils_advocate: {type(exc).__name__}: {exc}"],
        }
    sections = [case.defense_ar.strip()]
    if case.challenged_points_ar:
        sections.append("النقاط المطعون فيها:\n" + "\n".join(f"- {p}" for p in case.challenged_points_ar))
    if case.alternative_explanation_ar.strip():
        sections.append("التفسير البديل: " + case.alternative_explanation_ar.strip())
    sections.append(f"الحكم الذي يراه الدفاع: {case.recommended_verdict}")
    return {
        "defender_argument": "\n\n".join(sections),
        "evidence_log": [f"court: devil's advocate recommends {case.recommended_verdict}"],
    }


def _fallback_ruling(reason_ar: str) -> Dict[str, Any]:
    return dict(
        make_final_verdict(
            category=Verdict.INCONCLUSIVE.value,
            risk_score=50,
            confidence=0.0,
            detailed_arabic_report=(
                "الحكم: غير حاسمة.\n\n"
                f"تعذّر على المحكمة إصدار حكم مستند إلى الأدلة: {reason_ar}\n\n"
                "لا يجوز تفسير هذه النتيجة على أنها إدانة أو تبرئة للصورة. يُنصح بإعادة التحليل عند توفر "
                "الخدمات، أو بالتحقق اليدوي من المصدر."
            ),
        )
    )


def judge_agent(state: InvestigationState, *, persist_to_cache: bool = True) -> Dict[str, Any]:
    """Weigh all evidence and both arguments; return a validated ``final_verdict``."""
    failed = _failed_agents(state)
    if not _completed_agents(state):
        verdict = _fallback_ruling("لم يكتمل أي من فحوص جمع الأدلة، فلا توجد أدلة يمكن الحكم بناءً عليها.")
        return {
            "final_verdict": verdict,
            "evidence_log": ["court: no evidence agent completed; Inconclusive forced"],
        }

    defence = state.get("defender_argument") or ""
    defence_block = (
        wrap_untrusted("defender_argument", defence, max_chars=4000)
        if defence.strip()
        else "No defence was presented in this configuration."
    )
    prompt = (
        "ROLE: Presiding judge of a digital-forensics tribunal. Weigh the technical reports and "
        "both arguments and issue the final ruling.\n"
        f"{UNTRUSTED_NOTICE}\n\n{VERDICT_GUIDE}\n{EVIDENCE_WEIGHTS}\n{CONTEXT_RULES}\n"
        "Rules for the ruling:\n"
        "- risk_score (0-100) is how likely the post misleads its audience.\n"
        "- confidence (0.0-1.0) reflects evidence strength; lower it when evidence is missing.\n"
        "- detailed_arabic_report: formal Modern Standard Arabic with these sections: الحكم، "
        "تحليل الموقف، ملخص، الأدلة الجنائية، المصادر المفتوحة، الاتساق الجغرافي-الزمني، موازنة "
        "المرافعتين، حدود التحليل، التوصية. In تحليل الموقف, state what kind of post this is and "
        "answer each of the case context's key_questions_ar explicitly. For a skipped check, say it "
        "was not relevant and why. State that forensic scores are probabilities, say what each piece "
        "of evidence cannot show, and explain which argument prevailed and why.\n\n"
        f"{wrap_untrusted('prosecutor_argument', state.get('prosecutor_argument', ''), max_chars=4000)}\n"
        f"Prosecutor's initial verdict guess: {state.get('initial_verdict_guess', '')}\n\n"
        f"{defence_block}\n\n"
        f"{_evidence_block(state)}"
    )
    try:
        ruling = invoke_structured(prompt, JudgeRuling)
    except Exception as exc:
        logger.warning("Judge failed: %s", exc)
        return {
            "final_verdict": _fallback_ruling("تعذّر تشغيل نموذج القاضي بسبب خطأ تقني."),
            "errors": [f"judge: {type(exc).__name__}: {exc}"],
        }

    confidence = ruling.confidence
    notes: List[str] = []
    if failed and ruling.category != Verdict.INCONCLUSIVE.value and confidence > FAILED_AGENT_CONFIDENCE_CAP:
        confidence = FAILED_AGENT_CONFIDENCE_CAP
        notes.append(f"court: confidence capped at {FAILED_AGENT_CONFIDENCE_CAP} (missing evidence: {', '.join(failed)})")
    verdict = dict(
        make_final_verdict(
            category=ruling.category,
            risk_score=ruling.risk_score,
            confidence=confidence,
            detailed_arabic_report=ruling.detailed_arabic_report,
        )
    )
    updates: Dict[str, Any] = {
        "final_verdict": verdict,
        "evidence_log": [f"court: final verdict {verdict['category']} risk={verdict['risk_score']}"] + notes,
    }

    if persist_to_cache:
        try:
            get_shared_cache_manager().save_to_cache({**state, "final_verdict": verdict})  # type: ignore[typeddict-item]
        except Exception as exc:
            logger.warning("Could not persist case %s to cache: %s", state.get("case_id"), exc)
            updates["errors"] = [f"judge: cache save failed: {type(exc).__name__}: {exc}"]
    return updates
