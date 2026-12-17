"""Open-source tracing of the post's story, used when the user did not ask for the image check.

The claim agent asks whether each statement is true. This module asks three other questions
about the story as published:

1. **Earliest appearance.** When was this same story first reported? An old story re-shared as
   breaking news is misleading even if it was true when it happened.
2. **Breadth of coverage.** How many independent outlets carry the same story around the
   claimed date, and how are they rated by AllSides?
3. **Origin of the post's own link.** Wayback's first capture and the page's own dates.

Search results are only candidates: one model call decides which of them report the *same*
story (same people, place, numbers), and only those are dated and counted. A page updated long
after its first publication does not date anything (the same rule as image OSINT). The steps
run in parallel inside the OSINT subgraph (``agents/osint_graph.py``).
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from agents import UNTRUSTED_NOTICE, failed_report, injection_evidence, invoke_structured, wrap_untrusted
from agents import osint_agent as osint
from core import factcheck_archive
from core.media_bias import lookup_bias, outlet_key
from core.media_ownership import independence_key, owner_summary
from core.state import InvestigationState

logger = logging.getLogger(__name__)

# Results the model compares with the post, and pages fetched for a date.
MAX_STORY_CANDIDATES = 20
MAX_PAGES_TO_DATE = 10
# A report at least this many days before the post's date makes the story older than the post.
OLD_STORY_TOLERANCE_DAYS = osint.RECYCLE_TOLERANCE_DAYS
# Reports within this many days of the claimed date count as coverage of the same news cycle.
COVERAGE_WINDOW_DAYS = 7
BROAD_COVERAGE_OUTLETS = 3

TEXT_SEARCH_PARTS = ("search_ar", "search_en", "gdelt", "link_origin")


class StoryMatch(BaseModel):
    index: int = Field(ge=0)
    same_story: bool
    reason_ar: str = ""


class StoryMatches(BaseModel):
    results: List[StoryMatch]


def link_origin_step(inv: InvestigationState) -> Dict[str, Any]:
    """Wayback's first capture and the page's own dates for the post's link."""
    url = inv.get("source_url")
    if not url:
        return {"present": False}
    published, updated = osint._page_dates(url)
    return {
        "present": True,
        "url": url,
        "wayback_first_capture": osint.wayback_earliest(url),
        "page_published": published,
        "page_updated": updated,
        "updated_page": osint.is_updated_page(published, updated),
    }


def _same_story(claim: str, results: List[Dict[str, Any]]) -> Tuple[Dict[int, StoryMatch], Optional[str]]:
    listing = "\n".join(
        f"[{i}] {r.get('source') or '-'} | {r.get('date') or '-'} | {r.get('title') or '-'} | {(r.get('snippet') or '-')[:300]}"
        for i, r in enumerate(results)
    )
    prompt = (
        "You decide which search results report the SAME news story as a post.\n"
        f"{UNTRUSTED_NOTICE}\n\n{wrap_untrusted('post_facts', claim, 1500)}\n\n"
        f"{wrap_untrusted('search_results', listing, 6000)}\n\n"
        "For every numbered result set same_story=true only if it reports the same specific event: the same "
        "people or organisations, the same place and the same figures. A similar event of the same kind "
        "(another fire, another strike, another storm) or a general background article is same_story=false. "
        "A recurring event in another year (last year's card, speech, festival or budget) is a different story: "
        "if the result names a year or date that differs from the post's, same_story=false. A page that collects "
        "many items over time (a gallery, a list, an 'over the years' roundup, an archive) is same_story=false. "
        "Give a one-sentence reason in Arabic (reason_ar)."
    )
    try:
        result = invoke_structured(prompt, StoryMatches)
    except Exception as exc:
        return {}, f"story check: {type(exc).__name__}: {str(exc)[:160]}"
    return {m.index: m for m in result.results if 0 <= m.index < len(results)}, None


def _date_reports(reports: List[Dict[str, Any]]) -> None:
    """Fill ``date`` for each report: the search date, else the page's first publication date.

    An updated page (gallery, live page) stays undated.
    """
    need = [r for r in reports if not osint.parse_date(r.get("search_date"))][:MAX_PAGES_TO_DATE]
    with ThreadPoolExecutor(max_workers=osint.PARALLEL_FETCHES) as pool:
        found = list(pool.map(lambda r: osint._page_dates(r["url"]), need))
    for report, (published, updated) in zip(need, found):
        report["page_published"], report["page_updated"] = published, updated
        report["updated_page"] = osint.is_updated_page(published, updated)
    for report in reports:
        if report.get("updated_page"):
            report["date"] = None
        else:
            day = osint.parse_date(report.get("search_date")) or osint.parse_date(report.get("page_published"))
            report["date"] = day.isoformat() if day else None


def _bias(url: str) -> Dict[str, Any]:
    found = lookup_bias(url)
    if not found:
        return {"rated": False}
    return {"rated": True, "rating": found["rating"], "rating_ar": found["rating_ar"], "bias_score": found["bias_score"]}


def story_report(inv: InvestigationState, planned: Dict[str, Any], parts: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Merge the text-mode steps into ``osint_report`` (mode "text")."""
    claim = planned["claim"]
    reference = osint.parse_date(planned["reference_date"]) or datetime.now(timezone.utc).date()
    claimed = osint.parse_date(planned["claimed_event_date"])
    plan = osint.plan_from(planned)
    errors: List[str] = list(planned.get("errors") or [])
    link = parts.get("link_origin") or {"present": False}
    posted = osint.post_date(inv, link)
    claimed = osint.resolve_claimed(claimed, reference, posted)
    compare_to = claimed or posted or reference
    time_sensitive = bool((inv.get("case_context") or {}).get("time_sensitive", True))

    excluded = osint._excluded_urls(inv)
    # Outlets with the same owner (Wikidata) are one source; the post's own outlet and its
    # sister outlets are not independent confirmation.
    post_group = independence_key(inv.get("source_url")) if outlet_key(inv.get("source_url")) else ""
    results: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for name in ("search_ar", "search_en", "gdelt"):
        part = parts.get(name) or {}
        errors.extend(part.get("errors") or [])
        for r in part.get("results") or []:
            url = r.get("url") or ""
            key = factcheck_archive.normalize_url(url) if url else ""
            if not key or key in seen or key in excluded:
                continue
            if inv.get("source_url") and key == factcheck_archive.normalize_url(inv["source_url"]):
                continue  # the post itself
            seen.add(key)
            results.append(r)
    successes = sum(int((parts.get(n) or {}).get("successes") or 0) for n in ("search_ar", "search_en", "gdelt"))
    if successes == 0:
        report = failed_report("osint", RuntimeError("all web searches failed"))
        report.update({"mode": "text", "link_origin": link, "errors": errors[:10]})
        return {"osint_report": report, "errors": [f"osint: {e}" for e in errors[:5]]}

    candidates = results[:MAX_STORY_CANDIDATES]
    verdicts, story_error = _same_story(claim, candidates) if candidates else ({}, None)
    if story_error:
        errors.append(story_error)
    reports: List[Dict[str, Any]] = []
    for i, r in enumerate(candidates):
        match = verdicts.get(i)
        if not match or not match.same_story:
            continue
        reports.append(
            {
                "url": r["url"],
                "title": r.get("title", ""),
                "outlet": outlet_key(r["url"]) or (r.get("source") or ""),
                "group": independence_key(r["url"]) or (r.get("source") or ""),
                "search_date": r.get("date") or "",
                "reason_ar": match.reason_ar,
                "engine": r.get("engine", ""),
            }
        )
    _date_reports(reports)
    for report in reports:
        report["bias"] = _bias(report["url"])
        report["owner"] = owner_summary(report["url"])

    earlier = [
        r for r in reports
        if r["date"] and (compare_to - date.fromisoformat(r["date"])).days > OLD_STORY_TOLERANCE_DAYS
    ]
    earlier.sort(key=lambda r: r["date"])
    dated = sorted((r for r in reports if r["date"]), key=lambda r: r["date"])
    earliest = dated[0] if dated else None

    window = timedelta(days=COVERAGE_WINDOW_DAYS)
    in_window = [
        r for r in reports
        if r not in earlier and (not r["date"] or abs(date.fromisoformat(r["date"]) - compare_to) <= window)
    ]
    outlets: Dict[str, Dict[str, Any]] = {}
    for r in in_window:
        if not r["outlet"] or r["group"] == post_group:
            continue
        entry = outlets.get(r["group"])
        if entry is None:
            outlets[r["group"]] = {"outlet": r["outlet"], "url": r["url"], "bias": r["bias"], "owner": r["owner"], "same_owner": []}
        elif r["outlet"] != entry["outlet"] and r["outlet"] not in entry["same_owner"]:
            entry["same_owner"].append(r["outlet"])
    merged = [
        f"{o['outlet']} + {'، '.join(o['same_owner'])} ({o['owner']['name_ar']})"
        for o in outlets.values() if o["same_owner"] and o.get("owner")
    ]

    link_dates = [
        d for d in (
            osint.parse_date((link.get("wayback_first_capture") or {}).get("date")),
            None if link.get("updated_page") else osint.parse_date(link.get("page_published")),
        )
        if d
    ]
    link_first = min(link_dates) if link_dates else None
    link["first_seen"] = link_first.isoformat() if link_first else None
    link["earlier"] = bool(
        claimed and link_first and time_sensitive and (claimed - link_first).days > OLD_STORY_TOLERANCE_DAYS
    )

    earlier_groups: Dict[str, str] = {}
    for r in earlier:
        if r["outlet"]:
            earlier_groups.setdefault(r["group"], r["outlet"])
    earlier_outlets = sorted(earlier_groups.values())
    summary_parts: List[str] = []
    if earlier and time_sensitive:
        summary_parts.append(
            f"وُجدت القصة نفسها منشورة قبل تاريخ المنشور ({compare_to.isoformat()}): أقدمها في {earlier[0]['date']} "
            f"لدى {earlier[0]['outlet'] or 'مصدر'} ({len(earlier_outlets)} جهة مستقلة). هذا يدل على قصة قديمة أُعيد نشرها."
        )
    elif earlier:
        summary_parts.append(
            f"للقصة تقارير أقدم ({earlier[0]['date']})، لكن المنشور ليس خبراً عاجلاً عن حدث جارٍ، فقدم القصة غير ذي دلالة."
        )
    if outlets:
        summary_parts.append(f"نشرت القصة نفسها {len(outlets)} جهة مستقلة قرب التاريخ المزعوم.")
        if merged:
            summary_parts.append("عُدّت الجهات التي لها المالك نفسه جهة واحدة: " + "؛ ".join(merged) + ".")
    else:
        summary_parts.append("لم يُعثر على جهة مستقلة أخرى نشرت القصة نفسها قرب التاريخ المزعوم.")
    if link["earlier"]:
        summary_parts.append(f"رابط المنشور نفسه ظهر أول مرة في {link['first_seen']}، قبل التاريخ المزعوم.")

    report: Dict[str, Any] = {
        "status": "completed",
        "mode": "text",
        "time_sensitive": time_sensitive,
        "claimed_event_date": claimed.isoformat() if claimed else None,
        "reference_date": reference.isoformat(),
        "compared_to": compare_to.isoformat(),
        "queries": {"ar": plan.queries_ar, "en": plan.queries_en},
        "results_checked": len(candidates),
        "same_story_reports": reports,
        "earliest_report": earliest,
        "earlier_reports": earlier,
        "earlier_outlets": earlier_outlets,
        "coverage": {
            "count": len(outlets), "outlets": list(outlets.values()), "window_days": COVERAGE_WINDOW_DAYS,
            "merged_same_owner": merged,
        },
        "link_origin": link,
        "search_matches": [
            {"kind": r["kind"], "title": r["title"], "url": r["url"], "snippet": r["snippet"], "date": r["date"], "source": r["source"]}
            for r in results
        ][:25],
        "steps": {name: osint._step_status(parts.get(name)) for name in TEXT_SEARCH_PARTS},
        "confidence": 0.7 if earlier and time_sensitive else 0.5 if outlets else 0.3,
        "summary": " ".join(summary_parts),
        "limitations_ar": (
            "تتبع القصة يعتمد على محركات بحث مجانية وGDELT، وقد تفوته تقارير أقدم غير مفهرسة. "
            "الحكم بأن تقريراً يروي القصة نفسها صادر عن نموذج لغوي من العنوان والمقتطف، "
            "والصفحات المحدّثة باستمرار لا تُستخدم للتأريخ."
        ),
        "errors": errors[:10],
    }
    evidence = [
        f"osint(text): {len(results)} results, {len(reports)} same-story reports, {len(earlier)} earlier, "
        f"{len(outlets)} outlets in window, link_earlier={link['earlier']}"
    ]
    evidence += injection_evidence("search results", [f"{r['title']} {r['snippet']}" for r in results])
    return {"osint_report": report, "evidence_log": evidence}
