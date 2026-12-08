"""Open-source tracing: bilingual web search, pHash-confirmed image matches and Wayback dates.

DuckDuckGo text search finds pages *about* a claim; it is not a reverse image search, and
the Wayback CDX API indexes URLs, not image content. So candidate images from the results
are downloaded and compared with the input by pHash, and only pages whose image matches
are dated through Wayback. ``is_recycled`` is ``True`` only for a confirmed match that
predates the claimed event, ``False`` for confirmed matches that do not, and ``None``
(unknown) when no match is confirmed.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import date, datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple
from urllib.parse import urljoin, urlparse

import imagehash
from bs4 import BeautifulSoup
from PIL import Image
from pydantic import BaseModel, Field

from agents import (
    UNTRUSTED_NOTICE,
    failed_report,
    http_get,
    http_get_json,
    injection_evidence,
    invoke_structured,
    wrap_untrusted,
)
from core.state import InvestigationState

logger = logging.getLogger(__name__)

# Engines tried in order for each search type, DuckDuckGo first. On 2026-12-06 DuckDuckGo
# rejected every query from the owner's network, so the ddgs library's other engines act as
# fallbacks. DDGS_BACKEND=duckduckgo restricts every search to DuckDuckGo only.
_DEFAULT_ENGINES: Dict[str, Tuple[str, ...]] = {
    "text": ("duckduckgo", "brave", "mojeek", "yahoo", "startpage"),
    "news": ("duckduckgo", "bing", "yahoo"),
    "images": ("duckduckgo", "bing"),
}
_FORCED_BACKEND = os.getenv("DDGS_BACKEND", "").strip()
DDGS_TIMEOUT_S = 10
DDGS_DELAY_S = 1.5
DDGS_MAX_ATTEMPTS = 3
TEXT_RESULTS_PER_QUERY = 8
NEWS_RESULTS_PER_QUERY = 6
IMAGE_RESULTS_PER_QUERY = 12
MAX_QUERIES_PER_LANGUAGE = 2
MAX_PAGES_FOR_OG_IMAGE = 5
MAX_IMAGE_DOWNLOADS = 14
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MATCH_MAX_HAMMING = 8
RECYCLE_TOLERANCE_DAYS = 1

WAYBACK_CDX_URL = "https://web.archive.org/cdx/search/cdx"
WAYBACK_AVAILABLE_URL = "https://archive.org/wayback/available"


class SearchPlan(BaseModel):
    """LLM output: bilingual queries and the date the claim says the event happened."""

    queries_ar: List[str] = Field(min_length=1, max_length=3)
    queries_en: List[str] = Field(min_length=1, max_length=3)
    claimed_event_date: Optional[str] = Field(
        default=None, description="YYYY-MM-DD the claim asserts, or null if it states none"
    )
    key_entities: List[str] = Field(default_factory=list, max_length=8)


# Dates -----------------------------------------------------------------------------------


def parse_date(value: Any) -> Optional[date]:
    """Parse ISO dates, ISO datetimes and Wayback ``YYYYMMDDhhmmss`` stamps."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit() and len(text) >= 8:
        try:
            return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
        except ValueError:
            return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        pass
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _reference_date(state: InvestigationState) -> date:
    published = parse_date((state.get("source_metadata") or {}).get("published_time"))
    return published or datetime.now(timezone.utc).date()


# Search ----------------------------------------------------------------------------------


def _engines_for(method: str) -> Tuple[str, ...]:
    return (_FORCED_BACKEND,) if _FORCED_BACKEND else _DEFAULT_ENGINES[method]


def _ddgs_call(method: str, query: str, max_results: int) -> List[Dict[str, Any]]:
    """Search ``method`` with each engine in turn, DuckDuckGo first.

    A rate limit or timeout is retried on the same engine with exponential backoff; any other
    error, or an empty answer, moves on to the next engine. Raises only when every engine failed.
    """
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

    errors: List[str] = []
    empty_engines = 0
    for engine in _engines_for(method):
        delay = DDGS_DELAY_S
        for attempt in range(1, DDGS_MAX_ATTEMPTS + 1):
            time.sleep(delay)
            try:
                search: Callable[..., List[Dict[str, Any]]] = getattr(DDGS(timeout=DDGS_TIMEOUT_S), method)
                results = list(search(query, max_results=max_results, backend=engine) or [])
            except (RatelimitException, TimeoutException) as exc:
                delay *= 2
                logger.warning("Search %s/%s rate-limited or timed out (attempt %d): %s", method, engine, attempt, exc)
                errors.append(f"{engine}: {type(exc).__name__}")
                continue
            except DDGSException as exc:
                if "no results" in str(exc).lower():
                    empty_engines += 1
                else:
                    logger.warning("Search %s/%s failed: %s", method, engine, str(exc)[:160])
                    errors.append(f"{engine}: {str(exc)[:80]}")
                break
            except Exception as exc:
                logger.warning("Search %s/%s raised %s: %s", method, engine, type(exc).__name__, str(exc)[:160])
                errors.append(f"{engine}: {type(exc).__name__}")
                break
            if results:
                if engine != "duckduckgo":
                    logger.info("Search %s served by %s", method, engine)
                for item in results:
                    item.setdefault("engine", engine)
                return results
            empty_engines += 1
            break
    if empty_engines:
        return []
    raise RuntimeError(f"all search engines failed for {method}: {'; '.join(errors) or 'no results'}")


def _fallback_plan(claim: str) -> SearchPlan:
    trimmed = " ".join(claim.split())[:150]
    return SearchPlan(queries_ar=[trimmed], queries_en=[trimmed], claimed_event_date=None)


def _plan_queries(claim: str, reference: date) -> Tuple[SearchPlan, Optional[str]]:
    prompt = (
        "You plan web searches for an image-provenance investigation.\n"
        f"{UNTRUSTED_NOTICE}\n\n"
        f"{wrap_untrusted('claim', claim)}\n\n"
        "Tasks:\n"
        "1. Write up to 2 short Arabic search queries and up to 2 short English search queries "
        "(3-8 words each) that would find earlier publications of the same photo: the event "
        "type, place and distinctive visual subject. Translate between languages as needed.\n"
        "2. claimed_event_date: the date (YYYY-MM-DD) on which the claim says the pictured event "
        f"happened. If it says 'now', 'today' or 'breaking', use the reference date {reference.isoformat()}. "
        "'Yesterday' or 'last night' means the day before the reference date. If the claim gives "
        "no time at all, return null.\n"
        "3. key_entities: places, organisations or events named in the claim."
    )
    try:
        return invoke_structured(prompt, SearchPlan), None
    except Exception as exc:
        logger.warning("Search planning failed, using the raw claim as query: %s", exc)
        return _fallback_plan(claim), f"query planning: {type(exc).__name__}: {exc}"


def _run_searches(plan: SearchPlan) -> Tuple[List[Dict[str, Any]], List[str], int]:
    """Return (normalised results, errors, number of successful calls)."""
    queries = plan.queries_ar[:MAX_QUERIES_PER_LANGUAGE] + plan.queries_en[:MAX_QUERIES_PER_LANGUAGE]
    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    successes = 0
    seen: set[Tuple[str, str]] = set()

    def add(kind: str, query: str, item: Dict[str, Any]) -> None:
        page = str(item.get("href") or item.get("url") or "").strip()
        image = str(item.get("image") or "").strip()
        key = (kind, page or image)
        if not (page or image) or key in seen:
            return
        seen.add(key)
        results.append(
            {
                "kind": kind,
                "query": query,
                "title": str(item.get("title") or "")[:300],
                "url": page,
                "snippet": str(item.get("body") or "")[:500],
                "date": str(item.get("date") or ""),
                "source": str(item.get("source") or ""),
                "engine": str(item.get("engine") or ""),
                "image_url": image,
                "thumbnail_url": str(item.get("thumbnail") or ""),
            }
        )

    for query in queries:
        for kind, limit in (("text", TEXT_RESULTS_PER_QUERY), ("news", NEWS_RESULTS_PER_QUERY)):
            try:
                for item in _ddgs_call(kind, query, limit):
                    add(kind, query, item)
                successes += 1
            except Exception as exc:
                errors.append(f"osint {kind} search '{query[:40]}': {exc}")
    for query in (plan.queries_ar[:1] + plan.queries_en[:1]):
        try:
            for item in _ddgs_call("images", query, IMAGE_RESULTS_PER_QUERY):
                add("image", query, item)
            successes += 1
        except Exception as exc:
            errors.append(f"osint image search '{query[:40]}': {exc}")
    return results, errors, successes


# Image matching --------------------------------------------------------------------------


def _page_metadata(page_url: str) -> Dict[str, str]:
    """og:image and publication time of a page (cached on disk for a day)."""
    body = http_get(page_url, max_bytes=3 * 1024 * 1024, cache_ttl_hours=24.0)
    soup = BeautifulSoup(body, "html.parser")
    found: Dict[str, str] = {}
    for tag in soup.find_all("meta"):
        key = (tag.get("property") or tag.get("name") or "").strip().lower()
        content = (tag.get("content") or "").strip()
        if not content:
            continue
        if key in {"og:image", "og:image:secure_url", "twitter:image"} and "image" not in found:
            found["image"] = urljoin(page_url, content)
        elif key in {"article:published_time", "og:published_time", "datepublished"} and "published" not in found:
            found["published"] = content
    return found


def _image_phash(url: str, referer: str) -> imagehash.ImageHash:
    data = http_get(
        url,
        max_bytes=MAX_IMAGE_BYTES,
        cache_ttl_hours=None,
        min_interval=0.5,
        headers={"Referer": referer} if referer else None,
    )
    with Image.open(BytesIO(data)) as img:
        return imagehash.phash(img.convert("RGB"))


def _collect_candidates(results: List[Dict[str, Any]], errors: List[str]) -> List[Dict[str, str]]:
    candidates: List[Dict[str, str]] = []
    seen: set[str] = set()

    def add(image_url: str, fallback_url: str, page_url: str, date_hint: str, origin: str, result: Dict[str, Any]) -> None:
        if not image_url or image_url in seen:
            return
        seen.add(image_url)
        candidates.append(
            {
                "image_url": image_url,
                "fallback_url": fallback_url,
                "page_url": page_url,
                "date_hint": date_hint,
                "origin": origin,
                "title": result.get("title", ""),
                "snippet": result.get("snippet", ""),
            }
        )

    for result in results:
        if result["kind"] in {"image", "news"} and result["image_url"]:
            add(result["image_url"], result["thumbnail_url"], result["url"], result["date"], result["kind"], result)
    pages = [r for r in results if r["kind"] in {"text", "news"} and r["url"]][:MAX_PAGES_FOR_OG_IMAGE]
    for result in pages:
        try:
            meta = _page_metadata(result["url"])
        except Exception as exc:
            errors.append(f"osint page fetch {urlparse(result['url']).netloc}: {type(exc).__name__}")
            continue
        add(meta.get("image", ""), "", result["url"], meta.get("published", "") or result["date"], "og:image", result)
    return candidates


def _match_candidates(
    candidates: List[Dict[str, str]], target: imagehash.ImageHash, errors: List[str]
) -> List[Dict[str, Any]]:
    matches: List[Dict[str, Any]] = []
    for candidate in candidates[:MAX_IMAGE_DOWNLOADS]:
        distance: Optional[int] = None
        for url in (candidate["image_url"], candidate["fallback_url"]):
            if not url:
                continue
            try:
                distance = int(_image_phash(url, candidate["page_url"]) - target)
                break
            except Exception as exc:
                logger.debug("Candidate image %s unusable: %s", url, exc)
        if distance is None:
            errors.append(f"osint candidate image unusable: {urlparse(candidate['image_url']).netloc}")
            continue
        if distance <= MATCH_MAX_HAMMING:
            matches.append({**candidate, "phash_distance": distance})
    return matches


# Wayback ---------------------------------------------------------------------------------


def wayback_earliest(url: str) -> Optional[Dict[str, str]]:
    """Earliest successful Wayback capture of ``url`` (CDX first, Availability API second)."""
    try:
        rows = http_get_json(
            WAYBACK_CDX_URL,
            {"url": url, "output": "json", "limit": "1", "fl": "timestamp,original", "filter": "statuscode:200"},
            cache_ttl_hours=72.0,
            timeout=25.0,
        )
        if isinstance(rows, list) and len(rows) >= 2:
            timestamp, original = rows[1][0], rows[1][1]
            captured = parse_date(timestamp)
            if captured is None:
                return None
            return {
                "timestamp": timestamp,
                "date": captured.isoformat(),
                "snapshot_url": f"https://web.archive.org/web/{timestamp}/{original}",
                "method": "cdx",
            }
        if isinstance(rows, list):
            return None
    except Exception as exc:
        logger.info("Wayback CDX failed for %s: %s; trying the availability API", url, exc)
    try:
        payload = http_get_json(
            WAYBACK_AVAILABLE_URL, {"url": url, "timestamp": "19960101"}, cache_ttl_hours=72.0, timeout=20.0
        )
        closest = (payload.get("archived_snapshots") or {}).get("closest") or {}
        captured = parse_date(closest.get("timestamp"))
        if closest.get("available") and captured is not None:
            return {
                "timestamp": closest["timestamp"],
                "date": captured.isoformat(),
                "snapshot_url": closest.get("url", ""),
                "method": "availability",
            }
    except Exception as exc:
        logger.info("Wayback availability API failed for %s: %s", url, exc)
    return None


def _date_matches(matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    dated: List[Dict[str, Any]] = []
    for match in matches:
        wayback = wayback_earliest(match["page_url"]) if match["page_url"] else None
        candidates = [d for d in (parse_date(match["date_hint"]), parse_date((wayback or {}).get("date"))) if d]
        earliest = min(candidates) if candidates else None
        dated.append(
            {
                "page_url": match["page_url"],
                "image_url": match["image_url"],
                "phash_distance": match["phash_distance"],
                "origin": match["origin"],
                "title": match.get("title", ""),
                "snippet": match.get("snippet", ""),
                "published_hint": match["date_hint"] or None,
                "wayback_first_capture": wayback,
                "earliest_date": earliest.isoformat() if earliest else None,
            }
        )
    dated.sort(key=lambda m: m["earliest_date"] or "9999-12-31")
    return dated


# Story consistency -----------------------------------------------------------------------


class MatchStory(BaseModel):
    index: int = Field(ge=0)
    verdict: Literal["same_story", "different_story", "unknown"]
    reason_ar: str = ""


class StoryCheck(BaseModel):
    matches: List[MatchStory]


def check_story_consistency(claim: str, matches: List[Dict[str, Any]]) -> Optional[str]:
    """Label each confirmed match as telling the same story as the claim or a different one.

    An earlier copy of the same image is expected for an old portrait in an appeal; the same
    image published for a different person, place or event is the real sign of reuse.
    Updates ``matches`` in place and returns an error string when the model is unavailable.
    """
    if not matches:
        return None
    listing = "\n".join(
        f"[{i}] title: {m.get('title') or '-'} | snippet: {(m.get('snippet') or '-')[:300]} | page: {m.get('page_url') or '-'} | earliest: {m.get('earliest_date') or '-'}"
        for i, m in enumerate(matches)
    )
    prompt = (
        "You compare earlier publications of the same photo with a new claim.\n"
        f"{UNTRUSTED_NOTICE}\n\n{wrap_untrusted('claim', claim, 1500)}\n\n"
        f"{wrap_untrusted('earlier_publications', listing, 5000)}\n\n"
        "For every numbered publication decide whether it tells the SAME story as the claim (same person, "
        "same event, same place) -> 'same_story'; a clearly DIFFERENT person, event, place or date -> "
        "'different_story'; or there is too little text to tell -> 'unknown'. Give a one-sentence reason "
        "in Arabic (reason_ar)."
    )
    try:
        result = invoke_structured(prompt, StoryCheck)
    except Exception as exc:
        for match in matches:
            match["story"] = "unknown"
        return f"story consistency: {type(exc).__name__}: {str(exc)[:160]}"
    verdicts = {item.index: item for item in result.matches}
    for i, match in enumerate(matches):
        item = verdicts.get(i)
        match["story"] = item.verdict if item else "unknown"
        match["story_reason_ar"] = item.reason_ar if item else ""
    return None


# Agent -----------------------------------------------------------------------------------


def _summary(
    is_recycled: Optional[bool],
    earliest: Optional[str],
    claimed: Optional[date],
    match_count: int,
    *,
    time_sensitive: bool = True,
    different_story: Optional[List[Dict[str, Any]]] = None,
) -> str:
    if match_count == 0:
        return (
            "لم يُعثر على تطابق مؤكد للصورة في نتائج البحث المفتوحة. النتيجة \"غير معروف\" وليست "
            "\"غير معاد تدويرها\"؛ البحث النصي ليس بحثاً عكسياً عن الصور."
        )
    if different_story:
        first = different_story[0]
        return (
            f"عُثر على الصورة نفسها منشورةً بقصة مختلفة عن الادعاء ({len(different_story)} مصدر)، أقدمها "
            f"{first.get('earliest_date') or 'بتاريخ غير معروف'}: {first.get('story_reason_ar') or first.get('title') or ''}. "
            "استخدام الصورة نفسها لشخص أو حدث آخر مؤشر قوي على إعادة الاستخدام المضلل."
        )
    if not time_sensitive:
        return (
            f"عُثر على {match_count} تطابق مؤكد للصورة، وأقدم ظهور معروف لها في {earliest or 'تاريخ غير معروف'}، "
            "ولم يُعثر على استخدام لها بقصة مختلفة. عمر الصورة غير ذي صلة بهذا النوع من المنشورات، "
            "فوجود نسخ أقدم منها لا يُعد دليلاً على التضليل."
        )
    if is_recycled:
        return (
            f"عُثر على {match_count} تطابق مؤكد للصورة ببصمة pHash، وأقدم ظهور معروف لها في {earliest}، "
            f"أي قبل التاريخ المزعوم للحدث ({claimed.isoformat() if claimed else 'غير محدد'}). الصورة إذن "
            "أقدم من الحدث الذي تُنسب إليه."
        )
    if is_recycled is False:
        return (
            f"عُثر على {match_count} تطابق مؤكد للصورة، وأقدم ظهور معروف لها في {earliest}، وهو لا يسبق "
            "التاريخ المزعوم للحدث. لم يثبت أنها أُعيد تدويرها."
        )
    return (
        f"عُثر على {match_count} تطابق مؤكد للصورة، وأقدم ظهور معروف لها في {earliest}، لكن الادعاء لا "
        "يحدد تاريخاً للحدث، فلا يمكن الحكم على إعادة التدوير."
    )


def osint_agent(state: InvestigationState) -> Dict[str, Any]:
    """LangGraph node: bilingual search, pHash-confirmed matches, Wayback first captures."""
    try:
        claim = state["claim_text"]
        reference = _reference_date(state)
        plan, plan_error = _plan_queries(claim, reference)
        claimed_date = parse_date(plan.claimed_event_date)
        errors: List[str] = [plan_error] if plan_error else []

        results, search_errors, successes = _run_searches(plan)
        errors.extend(search_errors)

        source_capture: Optional[Dict[str, str]] = None
        source_url = state.get("source_url")
        if source_url:
            source_capture = wayback_earliest(source_url)

        if successes == 0:
            report = failed_report("osint", RuntimeError("all web searches failed"))
            report["source_url_first_capture"] = source_capture
            report["errors"] = errors[:10]
            return {"osint_report": report, "errors": [f"osint: {e}" for e in errors[:5]]}

        target_hex = state.get("image_phash")
        if target_hex:
            target = imagehash.hex_to_hash(target_hex)
        else:
            with Image.open(Path(state["image_path"])) as img:
                target = imagehash.phash(img.convert("RGB"))

        candidates = _collect_candidates(results, errors)
        matches = _date_matches(_match_candidates(candidates, target, errors))
        story_error = check_story_consistency(claim, matches)
        if story_error:
            errors.append(story_error)
        dated = [parse_date(m["earliest_date"]) for m in matches if m["earliest_date"]]
        earliest = min(dated) if dated else None
        different_story = [m for m in matches if m.get("story") == "different_story"]

        # Whether an earlier copy matters depends on the post: "breaking news now" is false if the
        # photo is older, but an old portrait in a missing-person appeal is normal.
        case_context = state.get("case_context") or {}
        time_sensitive = bool(case_context.get("time_sensitive", True))

        is_recycled: Optional[bool]
        if not time_sensitive or not matches or earliest is None or claimed_date is None:
            is_recycled = None
        else:
            is_recycled = (claimed_date - earliest).days > RECYCLE_TOLERANCE_DAYS

        confidence = 0.3
        if different_story:
            confidence = 0.8
        elif is_recycled is True:
            confidence = 0.85 if any(m["wayback_first_capture"] for m in matches) else 0.7
        elif is_recycled is False:
            confidence = 0.55

        search_matches = [
            {
                "kind": r["kind"],
                "title": r["title"],
                "url": r["url"],
                "snippet": r["snippet"],
                "date": r["date"],
                "source": r["source"],
            }
            for r in results
            if r["url"]
        ][:25]
        report: Dict[str, Any] = {
            "status": "completed",
            "earliest_date": earliest.isoformat() if earliest else None,
            "original_urls": [m["page_url"] for m in matches if m["page_url"]],
            "search_matches": search_matches,
            "confirmed_matches": matches,
            "is_recycled": is_recycled,
            "time_sensitive": time_sensitive,
            "context_consistency": {
                "same_story": sum(1 for m in matches if m.get("story") == "same_story"),
                "different_story": len(different_story),
                "unknown": sum(1 for m in matches if m.get("story") not in {"same_story", "different_story"}),
            },
            "claimed_event_date": claimed_date.isoformat() if claimed_date else None,
            "reference_date": reference.isoformat(),
            "queries": {"ar": plan.queries_ar, "en": plan.queries_en},
            "candidates_checked": min(len(candidates), MAX_IMAGE_DOWNLOADS),
            "match_threshold_hamming": MATCH_MAX_HAMMING,
            "source_url_first_capture": source_capture,
            "confidence": confidence,
            "summary": _summary(
                is_recycled,
                earliest.isoformat() if earliest else None,
                claimed_date,
                len(matches),
                time_sensitive=time_sensitive,
                different_story=different_story,
            ),
            "limitations_ar": (
                "أقدم ظهور معروف هو أقدم ما عُثر عليه فقط، وقد تكون الصورة نُشرت قبل ذلك في مصدر غير مؤرشف. "
                "الصور المقصوصة أو المعكوسة بشدة قد لا تتطابق بصمتها. أرشفة رابط المنشور نفسه لا تدل على عمر الصورة."
            ),
            "errors": errors[:10],
        }
        evidence = [
            f"osint: {len(results)} search results, {len(matches)} pHash-confirmed matches (<= {MATCH_MAX_HAMMING})",
            f"osint: is_recycled={is_recycled} earliest={report['earliest_date']} claimed={report['claimed_event_date']} "
            f"time_sensitive={time_sensitive} different_story={len(different_story)}",
        ]
        evidence += injection_evidence("search results", [f"{r['title']} {r['snippet']}" for r in results])
        return {"osint_report": report, "evidence_log": evidence}
    except Exception as exc:
        logger.exception("OSINT agent failed")
        return {"osint_report": failed_report("osint", exc), "errors": [f"osint: {type(exc).__name__}: {exc}"]}
