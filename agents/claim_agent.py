"""Textual claim verification: is what the post SAYS true, independently of the image?

The image agents can show that a photo is genuine and unedited while the post's statement
("Sony patented X", "the minister resigned today") is false. This agent:

1. asks the text model for up to three checkable factual statements in the post;
2. looks each one up in the Google Fact Check Tools API (ClaimReview records published by
   fact-checking organisations; free, needs an API key with that API enabled);
3. searches the web and news for each statement (the same engines as the OSINT agent);
4. asks the text model to compare each statement with the sources found, citing only URLs that
   were actually retrieved; a source about another event or another claim never refutes it;
5. checks fixed facts about people the post names against Wikidata: a person said to act at
   the event who had died before it, or a death date that differs from the one claimed.

No source found means "unverified", never "false". A Wikidata entry without a death date is
not evidence either way (Wikidata may lag behind recent news).
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date
from typing import Any, Dict, List, Literal, Optional, Tuple
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from agents import (
    UNTRUSTED_NOTICE,
    compact_json,
    failed_report,
    http_get,
    injection_evidence,
    invoke_structured,
    wrap_untrusted,
)
from config import get_settings
from core.state import InvestigationState
from core.text_facts import post_facts

logger = logging.getLogger(__name__)

FACTCHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
MAX_ENTITY_CHECKS = 3
DEATH_DATE_TOLERANCE_DAYS = 30
MAX_CLAIMS = 3
FACTCHECK_RESULTS = 5
TEXT_RESULTS = 6
NEWS_RESULTS = 5
MAX_SOURCES_PER_CLAIM = 10

Stance = Literal["supports", "refutes", "unrelated", "unclear"]
# What a source is about: the statement itself (same event, same time), a different event or
# claim that shares its names (a hoax that a ship got stuck "again"), or background only.
SourceScope = Literal["same_claim", "other_claim", "background"]
# The form's date and place fields are appended to the claim text under these labels. They say
# when and where; they are not statements of their own.
FORM_FIELD_RE = re.compile(r"(?:التاريخ|المكان)\s+المزعوم|\b(?:claimed|alleged)\s+(?:date|place|location)\b", re.IGNORECASE)
ClaimStatus = Literal["supported", "refuted", "mixed", "unverified"]

STATUS_AR: Dict[str, str] = {
    "supported": "مدعوم بمصادر",
    "refuted": "تنفيه مصادر",
    "mixed": "مصادر متعارضة",
    "unverified": "لم يُعثر على مصادر كافية",
    "not_checkable": "لا يتضمن ادعاءً واقعياً قابلاً للتحقق",
}

OFF_TOPIC_AR = "بعض المصادر التي عُثر عليها تتناول حدثاً أو ادعاءً آخر يشبه هذه العبارة، فلم تُحتسب نفياً لها ولا تأييداً."
NO_DIRECT_SOURCE_AR = "لا يتناول أي مصدر مما عُثر عليه هذه العبارة نفسها بنفي مباشر أو تأييد مباشر يكفي للحكم عليها."


class CheckableClaim(BaseModel):
    statement_ar: str = Field(description="One factual statement from the post, in Arabic")
    statement_en: str = Field(description="The same statement in English")
    query_ar: str = Field(description="Short Arabic web search query (3-8 words)")
    query_en: str = Field(description="Short English web search query (3-8 words)")


class EntityCheck(BaseModel):
    name_en: str = Field(description="The person's name in English, as on Wikipedia")
    assertion: Literal["alive_at_event", "died"] = Field(
        description="alive_at_event: the post shows or quotes the person acting at the event; died: the post says the person died"
    )
    event_date: Optional[str] = Field(default=None, description="YYYY-MM-DD of the event or death the post states, or null")


class ClaimExtraction(BaseModel):
    claims: List[CheckableClaim] = Field(default_factory=list, max_length=MAX_CLAIMS)
    entity_checks: List[EntityCheck] = Field(default_factory=list, max_length=MAX_ENTITY_CHECKS)
    not_checkable_reason_ar: str = Field(
        default="", description="If there is no checkable factual statement (opinion, joke, question), why"
    )


class SourceJudgement(BaseModel):
    url: str
    source_claim: str = Field(description="The exact claim this source reports or reviews, in a few English words, with its date")
    scope: SourceScope = Field(
        description="same_claim only if source_claim is the statement itself: same event, same time, same assertion"
    )
    stance: Stance
    note_ar: str = Field(description="What this source says about the statement, one Arabic sentence")


class ClaimAssessment(BaseModel):
    status: ClaimStatus
    confidence: float = Field(ge=0.0, le=1.0)
    explanation_ar: str
    sources: List[SourceJudgement] = Field(default_factory=list, max_length=MAX_SOURCES_PER_CLAIM)


# Retrieval -------------------------------------------------------------------------------


def search_fact_checks(query: str, language: str) -> List[Dict[str, Any]]:
    """ClaimReview records for ``query``. Raises when no key is set or the API refuses."""
    key = get_settings().factcheck_api_key
    if not key:
        raise RuntimeError("no FACTCHECK_API_KEY / GEMINI_API_KEY configured")
    params = {"query": query, "languageCode": language, "pageSize": FACTCHECK_RESULTS}
    # The key travels in a header so it never reaches the on-disk response cache metadata.
    body = http_get(FACTCHECK_URL, params, headers={"X-Goog-Api-Key": key}, cache_ttl_hours=24.0)
    data = json.loads(body.decode("utf-8"))
    records: List[Dict[str, Any]] = []
    for claim in data.get("claims", []) or []:
        for review in claim.get("claimReview", []) or []:
            records.append(
                {
                    "kind": "fact_check",
                    "title": str(review.get("title") or claim.get("text") or "")[:300],
                    "url": str(review.get("url") or ""),
                    "snippet": f"Claim: {claim.get('text', '')} | Rating: {review.get('textualRating', '')}"[:500],
                    "publisher": str((review.get("publisher") or {}).get("name") or ""),
                    "rating": str(review.get("textualRating") or ""),
                    "date": str(review.get("reviewDate") or claim.get("claimDate") or ""),
                }
            )
    return [r for r in records if r["url"]]


def search_web(query: str) -> List[Dict[str, Any]]:
    """Text and news results for ``query`` (same engine fallbacks as the OSINT agent)."""
    from agents.osint_agent import _ddgs_call

    results: List[Dict[str, Any]] = []
    for kind, limit in (("news", NEWS_RESULTS), ("text", TEXT_RESULTS)):
        for item in _ddgs_call(kind, query, limit):
            url = str(item.get("url") or item.get("href") or "").strip()
            # Some engines return relative redirect links ("/go/v1/..."); they cannot be cited.
            if urlparse(url).scheme in {"http", "https"} and urlparse(url).netloc:
                results.append(
                    {
                        "kind": kind,
                        "title": str(item.get("title") or "")[:300],
                        "url": url,
                        "snippet": str(item.get("body") or "")[:500],
                        "publisher": str(item.get("source") or ""),
                        "date": str(item.get("date") or ""),
                    }
                )
    return results


def _gather_sources(claim: CheckableClaim, errors: List[str]) -> Tuple[List[Dict[str, Any]], bool]:
    """All sources for one statement, fact-checks first; also whether any search succeeded."""
    sources: List[Dict[str, Any]] = []
    any_success = False
    for query, language in ((claim.query_en, "en"), (claim.query_ar, "ar")):
        try:
            sources += search_fact_checks(query, language)
            any_success = True
        except Exception as exc:
            errors.append(f"fact-check API '{query[:40]}': {type(exc).__name__}: {str(exc)[:120]}")
    for query in (claim.query_en, claim.query_ar):
        try:
            sources += search_web(query)
            any_success = True
        except Exception as exc:
            errors.append(f"web search '{query[:40]}': {type(exc).__name__}: {str(exc)[:120]}")
    unique: Dict[str, Dict[str, Any]] = {}
    for source in sources:
        unique.setdefault(source["url"], source)
    ordered = sorted(unique.values(), key=lambda s: 0 if s["kind"] == "fact_check" else 1)
    return ordered[:MAX_SOURCES_PER_CLAIM], any_success


def _wikidata_people(name_en: str) -> List[Tuple[str, Optional[date]]]:
    """Every human (P31 = Q5) among the top search matches for ``name_en``, with their death date (P570)."""
    found = json.loads(
        http_get(
            WIKIDATA_API,
            {"action": "wbsearchentities", "search": name_en, "language": "en", "type": "item", "limit": 5, "format": "json"},
            cache_ttl_hours=168.0,
        ).decode("utf-8")
    ).get("search") or []
    if not found:
        return []
    ids = [item["id"] for item in found]
    entities = json.loads(
        http_get(
            WIKIDATA_API,
            {"action": "wbgetentities", "ids": "|".join(ids), "props": "claims", "format": "json"},
            cache_ttl_hours=168.0,
        ).decode("utf-8")
    ).get("entities") or {}

    def values(entity: Dict[str, Any], prop: str) -> List[Any]:
        return [
            ((st.get("mainsnak") or {}).get("datavalue") or {}).get("value")
            for st in (entity.get("claims") or {}).get(prop, [])
        ]

    people: List[Tuple[str, Optional[date]]] = []
    for entity_id in ids:
        entity = entities.get(entity_id) or {}
        if not any(isinstance(v, dict) and v.get("id") == "Q5" for v in values(entity, "P31")):
            continue
        died: Optional[date] = None
        for value in values(entity, "P570"):
            stamp = str((value or {}).get("time") or "").lstrip("+")
            try:
                died = date.fromisoformat(stamp[:10])
                break
            except ValueError:
                continue
        people.append((entity_id, died))
    return people


def _contradicts(check: EntityCheck, died: Optional[date], event: Optional[date]) -> bool:
    if died is None or event is None:
        return False
    if check.assertion == "alive_at_event":
        return (event - died).days > 1
    return abs((event - died).days) > DEATH_DATE_TOLERANCE_DAYS


def check_entities(checks: List[EntityCheck], errors: List[str]) -> List[Dict[str, Any]]:
    """Contradictions between the post and Wikidata about people it names.

    A name several people share ("Charles III": kings of the UK, Spain, Naples...) contradicts the
    post only when every one of them does; otherwise the post may mean one that it fits (found
    2026-12-15: the UK king was matched to Charles III of Spain, who died in 1788).
    """
    results: List[Dict[str, Any]] = []
    for check in checks[:MAX_ENTITY_CHECKS]:
        try:
            people = _wikidata_people(check.name_en)
        except Exception as exc:
            errors.append(f"wikidata '{check.name_en[:30]}': {type(exc).__name__}")
            continue
        if not people:
            continue
        event = None
        try:
            event = date.fromisoformat(check.event_date[:10]) if check.event_date else None
        except ValueError:
            event = None
        contradiction = all(_contradicts(check, died, event) for _, died in people)
        entity_id, died = people[0]
        explanation = ""
        if contradiction and check.assertion == "alive_at_event":
            explanation = f"المنشور يُظهر {check.name_en} في حدث بتاريخ {event}، بينما تسجّل ويكي بيانات تاريخ الوفاة {died}."
        elif contradiction:
            explanation = f"المنشور يذكر وفاة {check.name_en} في {event}، بينما تسجّل ويكي بيانات تاريخ الوفاة {died}."
        results.append(
            {
                "name": check.name_en,
                "assertion": check.assertion,
                "event_date": event.isoformat() if event else None,
                "wikidata_death_date": died.isoformat() if died else None,
                "same_name_people": len(people),
                "contradiction": contradiction,
                "explanation_ar": explanation,
                "url": f"https://www.wikidata.org/wiki/{entity_id}",
            }
        )
    return results


# LLM steps -------------------------------------------------------------------------------


def _extract_claims(text: str) -> ClaimExtraction:
    prompt = (
        "ROLE: Fact-checking editor.\n"
        f"{UNTRUSTED_NOTICE}\n\n"
        f"{wrap_untrusted('post_text', text, 3000)}\n\n"
        f"List up to {MAX_CLAIMS} factual statements in this post that can be checked against "
        "published sources: who did what, when, where, what was announced, patented, measured or "
        "said. The text is already reduced to the post's facts; skip anything that is still an opinion, "
        "question, prediction, slogan or hashtag. Keep each statement as close to that wording as possible "
        "and do not add facts. The date and place alone are not a statement: keep them inside the statement "
        "of what happened. For each, give a short Arabic "
        "and a short English search query. If there is nothing checkable, return an empty list and "
        "say why in not_checkable_reason_ar.\n"
        "Also list in entity_checks each named, real person the post shows or quotes at the event "
        "(assertion 'alive_at_event') or says has died (assertion 'died'), with the event date if the post "
        "gives one. Leave it empty when the post names no person."
    )
    return invoke_structured(prompt, ClaimExtraction)


def _when_and_where(state: InvestigationState) -> str:
    """The event's date and place for the assessment; the post's own date when it states none."""
    context = state.get("case_context") or {}
    place = str(context.get("asserted_place") or "not stated")
    if context.get("asserted_date"):
        return f"event date {context['asserted_date']} (as the post states); place: {place}"
    published = str((state.get("source_metadata") or {}).get("published_time") or "")[:10]
    posted = f"post published {published}" if published else f"post submitted {date.today().isoformat()}"
    return f"event date not stated, {posted}; place: {place}"


def _settle(status: ClaimStatus, sources: List[SourceJudgement]) -> Tuple[ClaimStatus, List[SourceJudgement]]:
    """Drop stances of sources about something else, then keep only a status the rest can carry."""
    kept: List[SourceJudgement] = []
    for source in sources:
        off_topic = source.scope == "other_claim" or (source.scope == "background" and source.stance == "refutes")
        kept.append(source.model_copy(update={"stance": "unrelated"}) if off_topic else source)
    stances = {s.stance for s in kept}
    if status in {"refuted", "mixed"} and "refutes" not in stances:
        status = "supported" if "supports" in stances else "unverified"
    elif status == "supported" and "supports" not in stances:
        status = "unverified"
    return status, kept


def _assess(claim: CheckableClaim, sources: List[Dict[str, Any]], when_where: str = "not stated") -> ClaimAssessment:
    prompt = (
        "ROLE: Fact-checker comparing one statement with retrieved sources.\n"
        f"{UNTRUSTED_NOTICE}\n\n"
        f"STATEMENT (ar): {claim.statement_ar}\nSTATEMENT (en): {claim.statement_en}\n"
        f"WHEN AND WHERE: {when_where}\n\n"
        f"{wrap_untrusted('retrieved_sources', compact_json(sources, 7000), 7500)}\n\n"
        "Rules:\n"
        "- Use ONLY the retrieved sources above. Cite a source only by its exact url from that list.\n"
        "- Judge the statement as of the event date above, not as of today. 'It is no longer so' does not refute it.\n"
        "- For each source first write source_claim: what exactly it reports or reviews (a fact-check record "
        "gives it after 'Claim:'). Then set scope. Same names are not enough: a fact-check about the event "
        "happening AGAIN, about another date, or about a photo, video, cause or conspiracy linked to the event "
        "is 'other_claim', and its 'False' rating says nothing about the statement.\n"
        "- A date that differs by a day or two, or falls within an event lasting several days, is not a contradiction.\n"
        "- 'supported': at least one relevant source confirms the statement and none refutes it.\n"
        "- 'refuted': a fact-check rating or a reliable source whose scope is same_claim says the statement is false or misleading.\n"
        "- 'mixed': relevant sources disagree.\n"
        "- 'unverified': no source addresses the statement. This is NOT evidence that it is false.\n"
        "- A source that only repeats the same post or another social-media post is weak; say so.\n"
        "- confidence (0.0-1.0) reflects how directly and reliably the sources address the statement.\n"
        "- Write explanation_ar and each note_ar in Modern Standard Arabic."
    )
    return invoke_structured(prompt, ClaimAssessment)


def _overall(results: List[Dict[str, Any]]) -> str:
    """Worst status wins: one refuted statement makes the post's text false or misleading."""
    statuses = {r["status"] for r in results}
    for status in ("refuted", "mixed", "supported"):
        if status in statuses:
            return status
    return "unverified"


# Node ------------------------------------------------------------------------------------


def claim_agent(state: InvestigationState) -> Dict[str, Any]:
    """LangGraph node: verify the post's factual statements against fact-checks and the web."""
    try:
        # The facts only (situation analysis), or the cleaned text and page description.
        facts = post_facts(state)
        text = "\n".join([f for f in facts if not FORM_FIELD_RE.match(f)] or facts) or state.get("claim_text", "")

        extraction = _extract_claims(text)
        # A "statement" that only repeats the form's date or place field is not one the post makes.
        extraction.claims = [c for c in extraction.claims if not FORM_FIELD_RE.match(c.statement_ar.strip())]
        when_where = _when_and_where(state)
        entity_errors: List[str] = []
        wikidata_checks = check_entities(extraction.entity_checks, entity_errors)
        if not extraction.claims:
            reason = extraction.not_checkable_reason_ar or "لا يتضمن المنشور عبارة واقعية يمكن مطابقتها بمصادر منشورة."
            report = {
                "status": "completed",
                "overall": "not_checkable",
                "overall_ar": STATUS_AR["not_checkable"],
                "claims": [],
                "wikidata_checks": wikidata_checks,
                "confidence": 0.0,
                "summary": reason,
                "limitations_ar": "غياب ادعاء واقعي قابل للتحقق لا يعني أن المنشور صحيح أو كاذب.",
                "errors": [],
            }
            return {"claim_report": report, "evidence_log": ["claim: no checkable statement"]}

        errors: List[str] = list(entity_errors)
        results: List[Dict[str, Any]] = []
        all_sources: List[Dict[str, Any]] = []
        any_search = False
        for claim in extraction.claims:
            sources, searched = _gather_sources(claim, errors)
            any_search = any_search or searched
            all_sources += sources
            known_urls = {s["url"]: s for s in sources}
            if not sources:
                results.append(
                    {
                        "statement_ar": claim.statement_ar,
                        "statement_en": claim.statement_en,
                        "status": "unverified",
                        "status_ar": STATUS_AR["unverified"],
                        "confidence": 0.0,
                        "explanation_ar": "لم تُعِد محركات البحث ولا قاعدة التدقيق أي مصدر عن هذه العبارة.",
                        "sources": [],
                        "fact_checks_found": 0,
                    }
                )
                continue
            try:
                assessment = _assess(claim, sources, when_where)
            except Exception as exc:
                errors.append(f"assessment: {type(exc).__name__}: {str(exc)[:120]}")
                assessment = ClaimAssessment(
                    status="unverified",
                    confidence=0.0,
                    explanation_ar="تعذّر تقييم المصادر آلياً، فتبقى العبارة غير محققة.",
                )
            settled_status, judged = _settle(assessment.status, [s for s in assessment.sources if s.url in known_urls])
            # Only URLs that were really retrieved are kept; anything else was invented.
            cited = [
                {
                    **s.model_dump(),
                    "title": known_urls[s.url]["title"],
                    "publisher": known_urls[s.url].get("publisher", ""),
                    "kind": known_urls[s.url]["kind"],
                    "rating": known_urls[s.url].get("rating", ""),
                }
                for s in judged
            ]
            dropped = len(assessment.sources) - len(cited)
            if dropped:
                errors.append(f"assessment cited {dropped} URL(s) that were not retrieved; dropped")
            status = settled_status
            explanation = assessment.explanation_ar
            if status != assessment.status:
                # The model's explanation argues for the status that was just rejected.
                explanation = OFF_TOPIC_AR if any(s.scope == "other_claim" for s in judged) else NO_DIRECT_SOURCE_AR
            results.append(
                {
                    "statement_ar": claim.statement_ar,
                    "statement_en": claim.statement_en,
                    "status": status,
                    "status_ar": STATUS_AR[status],
                    "confidence": assessment.confidence if status != "unverified" else min(assessment.confidence, 0.3),
                    "explanation_ar": explanation,
                    "sources": cited,
                    "fact_checks_found": sum(1 for s in sources if s["kind"] == "fact_check"),
                }
            )

        if not any_search:
            report = failed_report("claim", RuntimeError("every fact-check and web search failed"))
            report["errors"] = errors[:10]
            return {"claim_report": report, "errors": [f"claim: {e}" for e in errors[:5]]}

        overall = _overall(results)
        refuted_by_fact_check = any(
            r["status"] == "refuted" and any(s["kind"] == "fact_check" and s["stance"] == "refutes" for s in r["sources"])
            for r in results
        )
        report = {
            "status": "completed",
            "overall": overall,
            "overall_ar": STATUS_AR[overall],
            "refuted_by_fact_check": refuted_by_fact_check,
            "claims": results,
            "wikidata_checks": wikidata_checks,
            "confidence": max((r["confidence"] for r in results), default=0.0),
            "summary": " ".join(f"«{r['statement_ar']}»: {r['status_ar']}." for r in results),
            "limitations_ar": (
                "يعتمد هذا الفحص على ما تعيده محركات البحث وقاعدة بيانات مدققي الحقائق. عدم العثور على مصدر لا "
                "يعني أن العبارة كاذبة، والمصادر الإخبارية قد تخطئ أو تنقل عن المنشور نفسه."
            ),
            "errors": errors[:10],
        }
        evidence = [f"claim: overall={overall} statements={len(results)} fact_check_refutation={refuted_by_fact_check}"]
        evidence += injection_evidence("claim sources", [f"{s['title']} {s['snippet']}" for s in all_sources])
        return {"claim_report": report, "evidence_log": evidence}
    except Exception as exc:
        logger.exception("Claim agent failed")
        return {"claim_report": failed_report("claim", exc), "errors": [f"claim: {type(exc).__name__}: {exc}"]}
