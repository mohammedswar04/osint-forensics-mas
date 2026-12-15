"""Situation analysis: understand the post before running any technical check.

The same evidence means different things in different posts. An old photo is expected in a
missing-person appeal or an obituary, but it is a red flag when the post says "breaking
news, happening now". This agent reads the claim and the image once, decides what kind of
post it is, what the image is claimed to show, which checks are relevant and how each
check's result should be read, and records the real questions the case must answer.

The model proposes; fixed rules in Python decide which checks run, so routing never rests
on the model alone. If the model is unavailable, a conservative default runs every check,
which is the pipeline's previous behaviour.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from agents import UNTRUSTED_NOTICE, compact_json, invoke_structured, wrap_untrusted
from core.state import InvestigationState
from core.text_facts import clean_text

logger = logging.getLogger(__name__)

AGENTS: tuple[str, ...] = ("forensics", "osint", "claim")

ClaimType = Literal[
    "breaking_news",
    "past_event_report",
    "missing_person_appeal",
    "wanted_or_crime_report",
    "memorial_or_obituary",
    "fundraising_appeal",
    "historical_or_archival",
    "illustrative_or_symbolic",
    "satire_or_opinion",
    "advertisement",
    "other",
]
ImageRole = Literal["documentary", "identification", "illustrative", "unclear"]

CLAIM_TYPE_AR: Dict[str, str] = {
    "breaking_news": "خبر عاجل عن حدث جارٍ",
    "past_event_report": "تقرير عن حدث سابق",
    "missing_person_appeal": "نداء عن شخص مفقود",
    "wanted_or_crime_report": "بلاغ جنائي أو إعلان عن مطلوب",
    "memorial_or_obituary": "نعي أو تأبين",
    "fundraising_appeal": "نداء تبرع أو إغاثة",
    "historical_or_archival": "صورة تاريخية أو أرشيفية",
    "illustrative_or_symbolic": "صورة توضيحية أو رمزية",
    "satire_or_opinion": "سخرية أو رأي",
    "advertisement": "إعلان",
    "other": "غير مصنّف",
}
IMAGE_ROLE_AR: Dict[str, str] = {
    "documentary": "توثيقية: تُقدَّم دليلاً على ما حدث في زمان ومكان محددين",
    "identification": "تعريفية: تعرّف بشخص أو شيء، وعمر الصورة لا يهم",
    "illustrative": "توضيحية: لا تُقدَّم كتوثيق للحدث نفسه",
    "unclear": "غير واضح",
}
AGENT_NAME_AR: Dict[str, str] = {
    "forensics": "التحليل الجنائي للصورة",
    "osint": "التتبع في المصادر المفتوحة",
    "claim": "التحقق من صحة النص",
}
# Below this classification confidence, no check is skipped.
MIN_ROUTING_CONFIDENCE = 0.6
# Post types where wrongly calling a genuine post fake does real harm.
HIGH_HARM_TYPES = frozenset({"missing_person_appeal", "memorial_or_obituary", "fundraising_appeal", "wanted_or_crime_report"})


class CheckDecision(BaseModel):
    run: bool = True
    reason_ar: str = Field(default="", description="Why this check is or is not relevant here, in Arabic")
    interpretation_ar: str = Field(default="", description="How this check's result should be read for this post, in Arabic")


class CaseContext(BaseModel):
    claim_type: ClaimType
    image_role: ImageRole
    image_subject_ar: str = Field(description="What the image shows, one neutral Arabic sentence")
    time_sensitive: bool = Field(description="True only if the claim is true only when the photo is recent")
    asserted_date: Optional[str] = Field(default=None, description="YYYY-MM-DD the claim says the pictured scene happened, or null")
    asserted_place: Optional[str] = Field(default=None, description="Place the claim says the pictured scene happened, or null")
    key_questions_ar: List[str] = Field(min_length=1, max_length=5)
    expectations_ar: List[str] = Field(default_factory=list, max_length=6)
    false_positive_harm: Literal["low", "high"]
    classification_confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="How sure you are of claim_type and image_role (0.0-1.0); below 0.6 every check runs",
    )
    forensics: CheckDecision
    osint: CheckDecision
    claim: CheckDecision = Field(default_factory=CheckDecision)
    facts_ar: List[str] = Field(
        default_factory=list,
        max_length=6,
        description="The post's facts only, as 1-5 short neutral Arabic sentences (who, what, where, when, numbers)",
    )
    summary_ar: str = Field(description="Two or three Arabic sentences: what the post is and what must be verified")


def _reference_date(state: InvestigationState) -> date:
    published = str((state.get("source_metadata") or {}).get("published_time") or "")
    try:
        return datetime.fromisoformat(published.replace("Z", "+00:00")).date()
    except ValueError:
        return datetime.now(timezone.utc).date()


def _prompt(state: InvestigationState, reference: date) -> str:
    metadata = state.get("source_metadata") or {}
    page = {k: metadata.get(k) for k in ("title", "description", "site_name", "published_time") if metadata.get(k)}
    page_block = wrap_untrusted("page_metadata", compact_json(page, 1500)) if page else "No page metadata (uploaded file)."
    return (
        "ROLE: Senior verification editor. Before any technical test is run, analyse the SITUATION: "
        "what kind of post this is, what the attached image is claimed to show, and therefore which "
        "checks are relevant and how their results must be read.\n"
        f"{UNTRUSTED_NOTICE}\n\n"
        f"{wrap_untrusted('claim', clean_text(state.get('claim_text', '')), 2000)}\n{page_block}\n\n"
        "Look at the attached image and decide:\n"
        "- claim_type: the kind of post.\n"
        "- image_role: 'documentary' if the image is presented as showing the event itself at the claimed "
        "time and place (news footage, disaster scene); 'identification' if it only shows who or what the "
        "post is about (portrait of a missing, wanted or deceased person, product photo), where an old "
        "photo is normal; 'illustrative' if symbolic or stock; otherwise 'unclear'.\n"
        "- time_sensitive: true ONLY if the claim is false when the photo is older than the claimed event "
        "(e.g. 'this is the fire happening now'). A missing-person appeal with an old portrait is NOT "
        "time-sensitive.\n"
        f"- asserted_date (YYYY-MM-DD; reference date for 'today/now' is {reference.isoformat()}, "
        "'yesterday/last night' is the day before) and asserted_place, only if the claim states them.\n"
        "- key_questions_ar: the 1-5 questions that actually decide whether this post misleads. For a "
        "missing-person appeal, e.g. whether the same photo was published before for a different person "
        "or story, not whether the photo is old.\n"
        "- expectations_ar: what is normal for this kind of post and must not count as suspicious "
        "(old photo, low resolution, screenshot, missing EXIF).\n"
        "- false_positive_harm: 'high' if wrongly calling a genuine post fake would hurt people "
        "(appeals, obituaries, crime reports).\n"
        "- classification_confidence: how sure you are of claim_type and image_role. Be honest: a "
        "post whose image could be read as documentary or as illustrative is below 0.6.\n"
        "- For each check (forensics = pixel tampering and AI-generation tests; osint = finding earlier "
        "publications of the same image; claim = checking the post's factual statements against "
        "fact-checks and news): whether to run it, why, and how its result must be read "
        "for THIS post.\n"
        "- facts_ar: restate the post's FACTS ONLY as 1-5 short neutral sentences: who, what, where, when, "
        "numbers. Drop adjectives, emotion, exaggeration, opinions, calls to share or watch, clickbait and "
        "hashtags. Do not add, infer or correct anything that the post does not say; never include today's reference date, the image description or your own notes.\n"
        "- image_subject_ar and summary_ar in Modern Standard Arabic; all *_ar fields in Arabic."
    )


IMAGE_NOT_REQUESTED_AR = "لم يطلب المستخدم فحص الصورة، فيُتحقق من النص وحده."


def _without_image_check(checks: Dict[str, Dict[str, Any]]) -> None:
    """The user did not ask for the image check: pixel forensics does not run (OSINT runs on the text)."""
    checks["forensics"] = {"run": False, "reason_ar": IMAGE_NOT_REQUESTED_AR, "interpretation_ar": ""}


def _default_context(reason: str, image_check: bool = True) -> Dict[str, Any]:
    note = "تعذّر تحليل الموقف آلياً، فشُغّلت كل الفحوص وتُقرأ نتائجها بالطريقة المعتادة."
    checks = {name: {"run": True, "reason_ar": note, "interpretation_ar": ""} for name in AGENTS}
    if not image_check:
        _without_image_check(checks)
    return {
        "status": "default",
        "reason": reason,
        "claim_type": "other",
        "claim_type_ar": CLAIM_TYPE_AR["other"],
        "image_role": "unclear",
        "image_role_ar": IMAGE_ROLE_AR["unclear"],
        "image_subject_ar": "",
        "time_sensitive": True,
        "asserted_date": None,
        "asserted_place": None,
        "key_questions_ar": ["هل الصورة أصلية وغير معدلة؟", "هل تعود الصورة فعلاً إلى الحدث والزمان المذكورين في الادعاء؟"],
        "expectations_ar": [],
        "false_positive_harm": "low",
        "checks": checks,
        "checks_run": [name for name in AGENTS if checks[name]["run"]],
        "image_check": image_check,
        "facts_ar": [],
        "summary_ar": note,
    }


def apply_routing_rules(ctx: CaseContext, user_image_role: Optional[str] = None, image_check: bool = True) -> Dict[str, Any]:
    """Turn the model's proposal into the routing decision, with fixed rules on top.

    ``user_image_role`` is the role the user chose in the form; it replaces the model's.
    Skipping a check is only allowed when the classification is confident: a wrong "illustrative"
    label must not silently remove a check from a news photo.
    """
    if user_image_role in IMAGE_ROLE_AR and user_image_role != ctx.image_role:
        ctx = ctx.model_copy(update={"image_role": user_image_role, "classification_confidence": 1.0})
        override_note = f"user: image_role set to {user_image_role}"
    else:
        override_note = ""
    result = ctx.model_dump()
    checks = {name: dict(result.pop(name)) for name in AGENTS}
    notes: List[str] = [override_note] if override_note else []
    uncertain = ctx.image_role == "unclear" or ctx.classification_confidence < MIN_ROUTING_CONFIDENCE

    if ctx.image_role in {"identification", "illustrative"} and ctx.time_sensitive and not uncertain:
        result["time_sensitive"] = False
        notes.append("rule: identification/illustrative image -> not time-sensitive")
    if ctx.claim_type == "missing_person_appeal":
        result["false_positive_harm"] = "high"
    elif ctx.claim_type in HIGH_HARM_TYPES and ctx.false_positive_harm == "low":
        result["false_positive_harm"] = "high"

    # Pixel forensics, the search for earlier copies and the check of the text apply to every kind
    # of post: any image can be AI-generated or published before, and any text can be false.
    for name in ("forensics", "osint", "claim"):
        if not checks[name]["run"]:
            notes.append(f"rule: {name} always runs")
        checks[name]["run"] = True
    if not image_check:
        _without_image_check(checks)
        notes.append("user: image check not requested -> no forensics, OSINT on the text")

    result.update(
        {
            "status": "completed",
            "claim_type_ar": CLAIM_TYPE_AR.get(ctx.claim_type, ctx.claim_type),
            "image_role_ar": IMAGE_ROLE_AR.get(ctx.image_role, ctx.image_role),
            "checks": checks,
            "checks_run": [name for name in AGENTS if checks[name]["run"]],
            "image_check": image_check,
            "classification_uncertain": uncertain,
            "user_override": bool(override_note),
            "rule_notes": notes,
        }
    )
    return result


def skipped_report(agent: str, reason_ar: str) -> Dict[str, Any]:
    """Report for a check the situation analysis judged irrelevant (not missing evidence)."""
    return {
        "status": "skipped",
        "agent": agent,
        "reason_ar": reason_ar,
        "summary": f"لم يُشغَّل فحص {AGENT_NAME_AR[agent]} لأنه غير ذي صلة بهذا المنشور: {reason_ar}",
        "confidence": None,
    }


def context_agent(state: InvestigationState) -> Dict[str, Any]:
    """LangGraph node: situation analysis that routes and frames every later step."""
    reference = _reference_date(state)
    prompt = _prompt(state, reference)
    image_check = bool(state.get("image_check", True))
    image_path = Path(state["image_path"])
    errors: List[str] = []
    case_context: Dict[str, Any]
    try:
        try:
            proposal = invoke_structured(prompt, CaseContext, image_path=image_path)
        except Exception as vision_error:
            # The text model can still classify the post from its wording alone.
            errors.append(f"context: vision call failed, retried text-only: {type(vision_error).__name__}: {str(vision_error)[:200]}")
            proposal = invoke_structured(prompt + "\n(The image could not be shown; judge from the text.)", CaseContext)
        case_context = apply_routing_rules(proposal, state.get("user_image_role"), image_check)
    except Exception as exc:
        logger.warning("Situation analysis failed, running every check: %s", exc)
        errors.append(f"context: {type(exc).__name__}: {str(exc)[:200]}")
        case_context = _default_context(f"{type(exc).__name__}: {str(exc)[:200]}", image_check)

    updates: Dict[str, Any] = {"case_context": case_context}
    for name in AGENTS:
        if name not in case_context["checks_run"]:
            updates[f"{name}_report"] = skipped_report(name, case_context["checks"][name]["reason_ar"])
    updates["evidence_log"] = [
        f"context: type={case_context['claim_type']} role={case_context['image_role']} "
        f"time_sensitive={case_context['time_sensitive']} harm={case_context['false_positive_harm']} "
        f"checks={','.join(case_context['checks_run'])} ({case_context['status']})"
    ]
    if errors:
        updates["errors"] = errors
    return updates
