"""Open-source tracing: where has this image been published before, and when?

Free sources are tried from the most to the least decisive:

1. published fact-checks of the same image (Google Fact Check Tools image search, then the
   local archive in ``core.factcheck_archive``, which also works for uploaded files);
2. Google Lens through Serper, only when no fact-check matched (its credit is limited);
3. bilingual web, news and image search, GDELT news around the claimed date, and queries made
   from text read in the image (watermarks, channel names).

Text search finds pages *about* a claim, and the Wayback CDX API indexes URLs, not image
content. So candidate images are downloaded and confirmed against the input by pHash, or by
ORB keypoints when the copy is cropped or mirrored; only confirmed pages are dated (page date,
Wayback). ``is_recycled`` is ``True`` only for a confirmed match that predates the claimed
event, ``False`` for confirmed matches that do not, and ``None`` (unknown) when none is
confirmed. URLs listed in ``excluded_sources`` (a benchmark case's own fact-check) are dropped.
"""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple
from urllib.parse import urljoin, urlparse

import imagehash
import requests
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
from agents import temp_share
from agents.image_text import read_image_text, search_queries_from_text
from config import get_settings
from core import factcheck_archive
from core.evidence import UNCLEAR_RATING, known_rating_kind
from core.image_match import compare_with_copy, confirm_match
from core.state import InvestigationState
from core.text_facts import post_facts

logger = logging.getLogger(__name__)

# Engines tried in order for each search type, the ones that answer first. In the codespace log of
# 2026-12-18 Yahoo served every text search that succeeded and Bing nearly all news and images;
# DuckDuckGo, Brave and Mojeek gave no usable text result and cost about 6 s a query. They stay as
# fallbacks. DDGS_BACKEND=duckduckgo restricts every search to DuckDuckGo only.
_DEFAULT_ENGINES: Dict[str, Tuple[str, ...]] = {
    "text": ("yahoo", "duckduckgo", "brave", "mojeek", "startpage"),
    "news": ("bing", "yahoo", "duckduckgo"),
    "images": ("bing", "duckduckgo"),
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
# An event can last days (the Ever Given was stuck for six), so a copy telling the same story this
# many days before the claimed date is a photo of the same event, not a recycled one.
SAME_EVENT_WINDOW_DAYS = 7
# Candidate images and page dates are fetched this many at a time; http_get keeps its
# per-host delay, so one site is still not hit faster than before.
PARALLEL_FETCHES = 6

FACTCHECK_IMAGE_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:imageSearch"
GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_MIN_INTERVAL_S = 5.5  # GDELT allows one request every 5 seconds
GDELT_WINDOW_DAYS = 7
GDELT_RESULTS = 15

SERPER_LENS_URL = "https://google.serper.dev/lens"
REVERSE_RESULTS = 20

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


def post_date(inv: InvestigationState, link: Dict[str, Any]) -> Optional[date]:
    """The post's own date: its declared publication time, else its link's first page date or capture.

    Without it a link post would be compared with today, and every earlier copy of a genuine
    story would look "older than the post". Uploads have no link: they are compared with today.
    """
    published = parse_date((inv.get("source_metadata") or {}).get("published_time"))
    if published:
        return published
    dates = [
        d for d in (
            None if link.get("updated_page") else parse_date(link.get("page_published")),
            parse_date((link.get("wayback_first_capture") or {}).get("date")),
        )
        if d
    ]
    return min(dates) if dates else None


def resolve_claimed(claimed: Optional[date], reference: date, posted: Optional[date]) -> Optional[date]:
    """The planner reads "now" / "today" as the reference date, which is the day of the analysis
    when the page declared no date; for a link post "now" means the post's own date."""
    if claimed and posted and claimed == reference and claimed != posted:
        return posted
    return claimed


def _reference_date(state: InvestigationState) -> date:
    published = parse_date((state.get("source_metadata") or {}).get("published_time"))
    return published or datetime.now(timezone.utc).date()


# Search ----------------------------------------------------------------------------------


def _engines_for(method: str) -> Tuple[str, ...]:
    return (_FORCED_BACKEND,) if _FORCED_BACKEND else _DEFAULT_ENGINES[method]


def _is_absolute(url: str) -> bool:
    return urlparse(url).scheme in {"http", "https"} and bool(urlparse(url).netloc)


def _usable_result(item: Dict[str, Any]) -> bool:
    """A search result with an absolute page link, or (image search) an absolute image link."""
    page = str(item.get("href") or item.get("url") or "").strip()
    if page:
        return _is_absolute(page)
    return _is_absolute(str(item.get("image") or "").strip())


def _ddgs_call(method: str, query: str, max_results: int) -> List[Dict[str, Any]]:
    """Search ``method`` with each engine in turn, in the order of ``_DEFAULT_ENGINES``.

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
            # Some engines return relative redirect links (Brave gave "/go/v1/..." on 2026-12-15):
            # such a result has no page to date or outlet to count, so it is dropped.
            results = [item for item in results if _usable_result(item)]
            if results:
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


def _plan_queries(
    claim: str, reference: date, image_subject: str = "", purpose: Literal["image", "story"] = "image"
) -> Tuple[SearchPlan, Optional[str]]:
    subject_block = (
        f"What the image shows (from the vision model):\n{wrap_untrusted('image_subject', image_subject, 600)}\n\n"
        if image_subject
        else ""
    )
    if purpose == "story":
        task_1 = (
            "1. Write up to 2 short Arabic search queries and up to 2 short English search queries "
            "(3-8 words each) that would find news reports of this same story: who, what, where, with its "
            "distinctive names and numbers. Do not describe the image. Translate between languages as needed.\n"
        )
        role = "You plan web searches to trace a news story: who reported it and when it first appeared.\n"
    else:
        task_1 = (
            "1. Write up to 2 short Arabic search queries and up to 2 short English search queries "
            "(3-8 words each) that would find earlier publications of the same photo: the event "
            "type, place and distinctive visual subject. At least one query per language must describe "
            "what is visible in the image rather than repeat the claim. Translate between languages as needed.\n"
        )
        role = "You plan web searches for an image-provenance investigation.\n"
    prompt = (
        role +
        f"{UNTRUSTED_NOTICE}\n\n"
        f"{wrap_untrusted('claim', claim)}\n\n"
        f"{subject_block}"
        "Tasks:\n"
        + task_1
        + "2. claimed_event_date: the date (YYYY-MM-DD) on which the claim says the pictured event "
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


def gdelt_search(query: str, start: date, end: date) -> List[Dict[str, Any]]:
    """News articles (with their lead image) that GDELT saw between ``start`` and ``end``."""
    params = {
        "query": query,
        "mode": "artlist",
        "format": "json",
        "maxrecords": GDELT_RESULTS,
        "startdatetime": start.strftime("%Y%m%d000000"),
        "enddatetime": end.strftime("%Y%m%d235959"),
    }
    body = http_get(GDELT_DOC_URL, params, cache_ttl_hours=72.0, min_interval=GDELT_MIN_INTERVAL_S, timeout=40.0)
    text = body.decode("utf-8", errors="replace").strip()
    if not text.startswith("{"):
        raise RuntimeError(f"GDELT: {text[:80]}")
    articles = json.loads(text).get("articles") or []
    return [
        {
            "kind": "news",
            "query": query,
            "title": str(a.get("title") or "")[:300],
            "url": str(a.get("url") or ""),
            "snippet": "",
            "date": str(a.get("seendate") or ""),
            "source": str(a.get("domain") or ""),
            "engine": "gdelt",
            "image_url": str(a.get("socialimage") or ""),
            "thumbnail_url": "",
        }
        for a in articles
        if a.get("url")
    ]


def _run_gdelt(plan: SearchPlan, claimed: Optional[date], errors: List[str]) -> Tuple[List[Dict[str, Any]], int]:
    """GDELT around the claimed date; skipped when the claim gives no date."""
    if claimed is None:
        return [], 0
    start, end = claimed - timedelta(days=GDELT_WINDOW_DAYS), claimed + timedelta(days=GDELT_WINDOW_DAYS)
    results: List[Dict[str, Any]] = []
    successes = 0
    for query in plan.queries_en[:1] + plan.queries_ar[:1]:
        try:
            results += gdelt_search(query, start, end)
            successes += 1
        except Exception as exc:
            errors.append(f"osint gdelt '{query[:40]}': {type(exc).__name__}: {str(exc)[:80]}")
    return results, successes


def _run_searches(
    plan: SearchPlan, extra_queries: Optional[List[str]] = None, *, include_images: bool = True
) -> Tuple[List[Dict[str, Any]], List[str], int]:
    """Return (normalised results, errors, number of successful calls)."""
    queries = plan.queries_ar[:MAX_QUERIES_PER_LANGUAGE] + plan.queries_en[:MAX_QUERIES_PER_LANGUAGE] + list(extra_queries or [])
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
    for query in (plan.queries_ar[:1] + plan.queries_en[:1]) if include_images else []:
        try:
            for item in _ddgs_call("images", query, IMAGE_RESULTS_PER_QUERY):
                add("image", query, item)
            successes += 1
        except Exception as exc:
            errors.append(f"osint image search '{query[:40]}': {exc}")
    return results, errors, successes


# Reverse image search --------------------------------------------------------------------


def reverse_image_search(image_url: str) -> List[Dict[str, Any]]:
    """Visual matches for a public image URL from Google Lens through Serper.dev.

    Raises ``RuntimeError`` when no key is configured. The key travels in a header, and error
    messages carry only the HTTP status, never the request.
    """
    key = get_settings().serper_api_key
    if not key:
        raise RuntimeError("no SERPER_API_KEY configured")
    try:
        response = requests.post(
            SERPER_LENS_URL,
            headers={"X-API-KEY": key, "Content-Type": "application/json"},
            json={"url": image_url, "hl": "en"},
            timeout=60.0,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Serper unreachable: {type(exc).__name__}") from None
    if response.status_code != 200:
        raise RuntimeError(f"Serper answered HTTP {response.status_code}")
    try:
        data = response.json()
    except ValueError:
        raise RuntimeError("Serper returned invalid JSON") from None
    results: List[Dict[str, Any]] = []
    for item in (data.get("organic") or [])[:REVERSE_RESULTS]:
        image = str(item.get("imageUrl") or "")
        thumbnail = str(item.get("thumbnailUrl") or "")
        if not (image or thumbnail):
            continue
        results.append(
            {
                "kind": "reverse",
                "query": "google_lens",
                "title": str(item.get("title") or "")[:300],
                "url": str(item.get("link") or ""),
                "snippet": "",
                "date": str(item.get("date") or ""),
                "source": str(item.get("source") or ""),
                "engine": "google_lens",
                "image_url": image or thumbnail,
                "thumbnail_url": thumbnail,
            }
        )
    return results


def factcheck_image_search(image_url: str) -> List[Dict[str, Any]]:
    """Published fact-checks of the image at ``image_url`` (Google Fact Check Tools).

    Google answers 404 when it cannot fetch the image or knows no review of it; both mean
    "no match". The key travels in a header.
    """
    key = get_settings().factcheck_api_key
    if not key:
        raise RuntimeError("no FACTCHECK_API_KEY configured")
    try:
        body = http_get(FACTCHECK_IMAGE_URL, {"imageUri": image_url}, headers={"X-Goog-Api-Key": key}, cache_ttl_hours=24.0)
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status == 404:
            return []
        raise RuntimeError(f"Fact Check image search answered HTTP {status}") from None
    data = json.loads(body.decode("utf-8") or "{}")
    found: List[Dict[str, Any]] = []
    for result in data.get("results") or data.get("claims") or []:
        claim = result.get("claim") or result
        for review in claim.get("claimReview") or []:
            if review.get("url"):
                found.append(
                    {
                        "review_url": str(review["url"]),
                        "publisher": str((review.get("publisher") or {}).get("name") or ""),
                        "rating": str(review.get("textualRating") or ""),
                        "title": str(review.get("title") or "")[:300],
                        "claim_text": str(claim.get("text") or "")[:500],
                        "review_date": str(review.get("reviewDate") or claim.get("claimDate") or "")[:10],
                        "origin": "factcheck_image_search",
                    }
                )
    return found


class RatingMeaning(BaseModel):
    index: int = Field(ge=0)
    rating_ar: str = Field(default="", description="The rating translated into Arabic, a few words")
    meaning: Literal["ai_generated", "altered", "out_of_context", "false", "true", "mixed", "unknown"]
    same_claim: bool = Field(description="True only if the reviewed claim asserts what the post asserts")


class RatingReading(BaseModel):
    ratings: List[RatingMeaning]


_MEANING_KIND: Dict[str, str] = {
    "ai_generated": "factcheck_match_ai",
    "altered": "factcheck_match_altered",
    "out_of_context": "factcheck_match_context",
    "false": "factcheck_match_false",
    "true": "factcheck_match_true",
}


def read_ratings(claim: str, matches: List[Dict[str, Any]]) -> Optional[str]:
    """Set ``rating_kind`` and ``same_claim`` on each fact-check, and ``rating_ar`` where it was translated.

    Ratings in plain English or Arabic are read by fixed words. Publishers write them in any
    language, so one call translates the rest; what stays unread counts neither for nor against
    the post. The same call says whether the review is about the post's own claim: one photo can
    be reviewed for several claims, and a rating speaks only for the claim it reviewed. Updates ``matches`` in place and returns an error string when the call fails.
    """
    if not matches:
        return None
    unread = set()
    for i, match in enumerate(matches):
        kind = known_rating_kind(str(match.get("rating") or ""), str(match.get("title") or ""))
        match["rating_kind"] = kind or UNCLEAR_RATING
        if kind is None and str(match.get("rating") or "").strip():
            unread.add(i)
    listing = "\n".join(
        f"[{i}] rating: {str(m.get('rating') or '-')[:200]} | review title: {m.get('title') or '-'} | claim reviewed: {(m.get('claim_text') or '-')[:300]}"
        for i, m in enumerate(matches)
    )
    prompt = (
        "You read the ratings that fact-checkers gave to a claim about a photo. They may be in any language.\n"
        f"{UNTRUSTED_NOTICE}\n\n{wrap_untrusted('post', claim, 1500)}\n\n{wrap_untrusted('ratings', listing, 5000)}\n\n"
        "For every numbered rating give rating_ar (its translation into Arabic, a few words) and meaning, judged from "
        "the RATING's own words; the title and the claim only help to understand it:\n"
        "- 'true': the claim is true or mostly true.\n"
        "- 'false': the claim is false or mostly false, with no word on how the photo is false.\n"
        "- 'ai_generated', 'altered' (edited photo), 'out_of_context' (misleading, old or unrelated photo): the rating says so, "
        "or it says false and the title says how.\n"
        "- 'mixed': half true, unproven or disputed.\n"
        "- 'unknown': not a judgement, or you cannot tell. Never guess.\n"
        "Also give same_claim: true only if the reviewed claim asserts the same thing as the post. A different claim "
        "about the same event, person or photo (what happened before, why, another detail) is false."
    )
    try:
        result = invoke_structured(prompt, RatingReading)
    except Exception as exc:
        return f"fact-check ratings: {type(exc).__name__}: {str(exc)[:160]}"
    for item in result.ratings:
        if item.index >= len(matches):
            continue
        match = matches[item.index]
        match["same_claim"] = item.same_claim
        if item.index in unread:
            match["rating_kind"] = _MEANING_KIND.get(item.meaning, UNCLEAR_RATING)
            match["rating_ar"] = item.rating_ar.strip()[:80]
    return None


def _excluded_urls(state: InvestigationState) -> set[str]:
    return {factcheck_archive.normalize_url(u) for u in state.get("excluded_sources") or [] if u}


def _find_factchecks(state: InvestigationState, claim: str, errors: List[str]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Published fact-checks of this exact image, from Google and from the local archive."""
    found: List[Dict[str, Any]] = []
    status: Dict[str, Any] = {"image_search": "unavailable", "archive_entries": 0}
    image_url = _public_image_url(state)
    if image_url and get_settings().factcheck_api_key:
        try:
            found += factcheck_image_search(image_url)
            status["image_search"] = "completed"
        except Exception as exc:
            status["image_search"] = "failed"
            errors.append(f"fact-check image search: {exc}")
    elif image_url is None:
        status["image_search_reason_ar"] = "الصورة مرفوعة بلا رابط عام، فاعتُمد الأرشيف المحلي وحده."
    entries = factcheck_archive.load_archive()
    status["archive_entries"] = len(entries)
    phash_hex = state.get("image_phash")
    if phash_hex and entries:
        found += [{**e, "origin": "local_archive"} for e in factcheck_archive.lookup(phash_hex, entries)]
    excluded = _excluded_urls(state)
    unique: Dict[str, Dict[str, Any]] = {}
    for item in found:
        key = factcheck_archive.normalize_url(item["review_url"])
        if key not in excluded and key not in unique:
            unique[key] = item
    matches = [
        {**m, "page_url": m["review_url"], "snippet": f"{m.get('claim_text', '')} | {m.get('rating', '')}"}
        for m in unique.values()
    ]
    for error in (read_ratings(claim, matches), check_story_consistency(claim, matches)):
        if error:
            errors.append(error)
    status["matches"] = len(matches)
    return matches, status


def _public_image_url(state: InvestigationState) -> Optional[str]:
    """The image's own public URL (link submissions only; uploads have none)."""
    url = str((state.get("source_metadata") or {}).get("downloaded_image_url") or "")
    return url if urlparse(url).scheme in {"http", "https"} else None


def _search_with_temporary_link(image_path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Google Lens on an uploaded image the user agreed to publish for a minute.

    ``_temporary_url`` is for :func:`_close_temporary_link` only; it never enters the report.
    """
    try:
        url = temp_share.open_temporary_link(image_path)
        opened = time.monotonic()
    except Exception as exc:
        reason = str(exc) if isinstance(exc, temp_share.TemporaryShareError) else type(exc).__name__
        return [], {"status": "failed", "reason_ar": f"تعذّر نشر الصورة مؤقتاً للبحث العكسي: {reason}"}
    shared = {"temporary_link": True, "link_lifetime_s": temp_share.LIFETIME_S, "_temporary_url": url, "_opened": opened}
    try:
        results = reverse_image_search(url)
    except Exception as exc:
        return [], {"status": "failed", "reason_ar": f"تعذّر البحث العكسي: {exc}", **shared}
    return results, {"status": "completed", "provider": "Google Lens (Serper.dev)", "results": len(results), **shared}


def _close_temporary_link(reverse_status: Dict[str, Any]) -> Dict[str, Any]:
    """Drop the temporary address from the status and record whether the host has deleted the image.

    Waits out what is left of the link's lifetime (usually nothing: the other steps take longer).
    """
    status = dict(reverse_status)
    url, opened = status.pop("_temporary_url", None), status.pop("_opened", None)
    if url:
        if opened is not None:
            time.sleep(max(0.0, opened + temp_share.LIFETIME_S + 2.0 - time.monotonic()))
        status["link_removed"] = temp_share.is_gone(url)
    return status


def _run_reverse_search(state: InvestigationState) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    image_url = _public_image_url(state)
    if not get_settings().serper_api_key:
        return [], {"status": "unavailable", "reason_ar": "لم يُضبط مفتاح Serper، فلم يُجرَ بحث عكسي آلي بالصورة."}
    if image_url is None and not state.get("reverse_search_consent"):
        return [], {
            "status": "unavailable",
            "reason_ar": "الصورة مرفوعة من الجهاز ولم يوافق المستخدم على نشرها مؤقتاً، فلم يُجرَ بحث عكسي آلي بها.",
        }
    if image_url is None:
        return _search_with_temporary_link(Path(state["image_path"]))
    try:
        results = reverse_image_search(image_url)
    except Exception as exc:
        return [], {"status": "failed", "reason_ar": f"تعذّر البحث العكسي: {exc}"}
    return results, {"status": "completed", "provider": "Google Lens (Serper.dev)", "results": len(results)}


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


def _fetch_image(url: str, referer: str) -> Image.Image:
    data = http_get(
        url,
        max_bytes=MAX_IMAGE_BYTES,
        cache_ttl_hours=None,
        min_interval=0.5,
        headers={"Referer": referer} if referer else None,
    )
    with Image.open(BytesIO(data)) as img:
        return img.convert("RGB")


# A page modified this many days after it was first published is an "updated" page (galleries,
# "over the years" roundups, live pages): its first date says nothing about when this image
# was added, so it cannot date the image.
UPDATED_PAGE_DAYS = 30


def _page_dates(page_url: str) -> Tuple[Optional[str], Optional[str]]:
    """The page's first publication date and last update date (htmldate on the cached HTML)."""
    try:
        from htmldate import find_date

        html = http_get(page_url, max_bytes=3 * 1024 * 1024, cache_ttl_hours=24.0).decode("utf-8", errors="replace")
        original = find_date(html, original_date=True, outputformat="%Y-%m-%d", extensive_search=False)
        updated = find_date(html, original_date=False, outputformat="%Y-%m-%d", extensive_search=False)
        return original, updated
    except Exception as exc:
        logger.debug("No page date for %s: %s", page_url, exc)
        return None, None


def is_updated_page(published: Optional[str], updated: Optional[str]) -> bool:
    """True when the page was modified long after it was first published."""
    first, last = parse_date(published), parse_date(updated)
    return bool(first and last and (last - first).days > UPDATED_PAGE_DAYS)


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

    # Visual matches from a reverse image search are the most likely copies, so they come first.
    for result in sorted(results, key=lambda r: 0 if r["kind"] == "reverse" else 1):
        if result["kind"] in {"reverse", "image", "news"} and result["image_url"]:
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
    candidates: List[Dict[str, str]],
    target: imagehash.ImageHash,
    errors: List[str],
    target_image: Optional[Image.Image] = None,
) -> List[Dict[str, Any]]:
    """Candidates confirmed as the same photograph: by pHash, else by ORB (crop / mirror)."""
    def fetch(candidate: Dict[str, str]) -> Optional[Image.Image]:
        for url in (candidate["image_url"], candidate["fallback_url"]):
            if not url:
                continue
            try:
                return _fetch_image(url, candidate["page_url"])
            except Exception as exc:
                logger.debug("Candidate image %s unusable: %s", url, exc)
        return None

    chosen = candidates[:MAX_IMAGE_DOWNLOADS]
    with ThreadPoolExecutor(max_workers=PARALLEL_FETCHES) as pool:
        images = list(pool.map(fetch, chosen))
    matches: List[Dict[str, Any]] = []
    for candidate, image in zip(chosen, images):
        if image is None:
            errors.append(f"osint candidate image unusable: {urlparse(candidate['image_url']).netloc}")
            continue
        distance = int(imagehash.phash(image) - target)
        if distance <= MATCH_MAX_HAMMING:
            matches.append({**candidate, "phash_distance": distance, "transform": "full", "_image": image})
            continue
        if target_image is not None:
            try:
                orb = confirm_match(target_image, image)
            except Exception as exc:
                logger.debug("ORB failed on %s: %s", candidate["image_url"], exc)
                continue
            if orb["matched"]:
                matches.append(
                    {**candidate, "phash_distance": distance, "transform": orb["transform"], "orb_inliers": orb["inliers"], "_image": image}
                )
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
    def lookups(match: Dict[str, Any]) -> Tuple[Optional[Dict[str, str]], Tuple[Optional[str], Optional[str]]]:
        if not match["page_url"]:
            return None, (None, None)
        return wayback_earliest(match["page_url"]), _page_dates(match["page_url"])

    with ThreadPoolExecutor(max_workers=PARALLEL_FETCHES) as pool:
        found = list(pool.map(lookups, matches))
    dated: List[Dict[str, Any]] = []
    for match, (wayback, (page_published, page_updated)) in zip(matches, found):
        updated_page = is_updated_page(page_published, page_updated)
        if updated_page:
            # The image may have been added in any later update: neither the first publication
            # date, nor the URL's first Wayback capture, nor a search date hint dates it.
            candidates = []
        else:
            candidates = [
                d
                for d in (parse_date(match["date_hint"]), parse_date((wayback or {}).get("date")), parse_date(page_published))
                if d
            ]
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
                "page_published": page_published,
                "page_updated": page_updated,
                "updated_page": updated_page,
                "transform": match.get("transform", "full"),
                "wayback_first_capture": wayback,
                "earliest_date": earliest.isoformat() if earliest else None,
            }
        )
    dated.sort(key=lambda m: m["earliest_date"] or "9999-12-31")
    return dated


# Comparison with an older copy -------------------------------------------------------------

_COMPARISON_AR = {
    "altered": "تختلف صورة المنشور عن نسختها الأقدم في مناطق من محتواها (عددها {n}، مؤطّرة بالأحمر)، وهو مؤشر على تعديلها.",
    "text_only": "تختلف صورة المنشور عن نسختها الأقدم في نصوص ظاهرة فقط، وقد تكون كتابة أو شعاراً أُضيف لاحقاً لا تعديلاً للمشهد.",
    "overlay_only": "لا يختلف محتوى الصورة عن نسختها الأقدم؛ الفرق في حوافها فقط (شعار أو شريط نص أضافته جهة ناشرة).",
    "no_difference": "طابقت صورة المنشور نسختها الأقدم بعد المحاذاة، ولم تظهر منطقة مختلفة في المحتوى.",
    "too_different": "تختلف أغلب أجزاء الصورة عن النسخة الأقدم بعد المحاذاة، فلا تصلح المقارنة لتحديد منطقة معدّلة.",
    "alignment_failed": "تعذّرت محاذاة صورة المنشور مع نسختها الأقدم، فلم تُجرَ المقارنة.",
    "too_small": "النسخة الأقدم صغيرة جداً لمقارنة المناطق.",
    "no_copy": "لم يُعثر على نسخة أقدم مؤرّخة للصورة، فلم تُجرَ مقارنة المناطق (هذا غير معروف، لا دليل على السلامة).",
    "copies_disagree": "تختلف صورة المنشور عن نسخة أقدم في المنطقة المؤطّرة، لكنها تطابق نسخاً أخرى منشورة (عددها {same})، فقد يكون الناشر هو من عدّل نسخته. لا يُعدّ هذا دليلاً على تعديل الصورة ولا على سلامتها.",
    "failed": "تعذّرت مقارنة الصورة بنسختها الأقدم.",
}


def pick_older_copy(matches: List[Dict[str, Any]], reference: Optional[date]) -> Tuple[Optional[Dict[str, Any]], bool]:
    """The copy to compare with, and whether it is dated before ``reference`` (the post's date).

    The earliest copy dated before the post comes first. Without one, an undated copy may be
    compared (which came first is unknown, so the finding is weak). A copy dated after the post
    is never used: if it differs, someone else edited the photo later.
    """
    dated_before = [
        m for m in matches
        if parse_date(m.get("earliest_date")) and (reference is None or parse_date(m["earliest_date"]) < reference)
    ]
    if dated_before:
        return min(dated_before, key=lambda m: (m["earliest_date"], m.get("phash_distance", 99))), True
    undated = [m for m in matches if not m.get("earliest_date")]
    if undated:
        return min(undated, key=lambda m: m.get("phash_distance", 99)), False
    return None, False


def compare_copies(
    post_image: Image.Image, copy_images: Dict[str, Image.Image], text_boxes: List[List[float]]
) -> Dict[str, Dict[str, Any]]:
    """Region comparison of the post with every confirmed copy, keyed by the copy's image URL."""
    compared: Dict[str, Dict[str, Any]] = {}
    for url, image in copy_images.items():
        try:
            compared[url] = compare_with_copy(post_image, image, text_boxes=text_boxes)
        except Exception as exc:
            logger.warning("Copy comparison failed: %s", exc)
            compared[url] = {"status": "failed", "regions": [], "reason": f"{type(exc).__name__}: {exc}"}
    return compared


def is_another_photo(match: Dict[str, Any], comparison: Dict[str, Any]) -> bool:
    """An ORB-only match whose frame mostly differs once aligned: another shot of the same scene."""
    return "orb_inliers" in match and comparison.get("status") == "too_different"


def _same_region(a: List[float], b: List[float]) -> bool:
    """Two boxes cover each other by at least half of the smaller one."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return False
    return width * height >= 0.5 * min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def _content_boxes(comparison: Dict[str, Any]) -> List[List[float]]:
    return [r["box"] for r in comparison.get("regions") or [] if r["kind"] == "content"]


def _agreeing_sites(chosen: Dict[str, Any], altered: List[Dict[str, Any]], compared: Dict[str, Dict[str, Any]]) -> int:
    """Sites whose copy differs from the post in the same content region as the chosen copy."""
    boxes = _content_boxes(compared[chosen["image_url"]])
    return len(
        {
            (urlparse(m.get("page_url") or m["image_url"]).hostname or "").removeprefix("www.")
            for m in altered
            if any(_same_region(a, b) for a in boxes for b in _content_boxes(compared[m["image_url"]]))
        }
    )


def compare_with_older_copy(
    post_image: Image.Image,
    matches: List[Dict[str, Any]],
    copy_images: Dict[str, Image.Image],
    reference: Optional[date],
    *,
    text_boxes: List[List[float]],
    output_dir: Path,
    compared: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Region-by-region comparison of the post's image with its confirmed copies (replaces ELA).

    One differing copy proves little: its publisher may have graded or retouched it, or it may be
    the next frame of a burst. So every copy not dated after the post is compared. When one of
    them matches the post, a difference in another is a disagreement between copies, not a
    finding; otherwise ``agreeing_copies`` counts the sites that show the same difference.
    """
    compared = compared or compare_copies(post_image, copy_images, text_boxes)
    usable = [
        m for m in matches
        if m.get("image_url") in copy_images
        and (reference is None or not parse_date(m.get("earliest_date")) or parse_date(m["earliest_date"]) < reference)
    ]
    by_status: Dict[str, List[Dict[str, Any]]] = {}
    for match in usable:
        by_status.setdefault(compared[match["image_url"]]["status"], []).append(match)
    altered = by_status.get("altered", [])
    same = by_status.get("no_difference", []) + by_status.get("overlay_only", [])
    chosen, dated_before = pick_older_copy(altered or same or by_status.get("text_only", []) or usable, reference)
    if chosen is None:
        return {"status": "no_copy", "regions": [], "summary_ar": _COMPARISON_AR["no_copy"]}
    result = compared[chosen["image_url"]]
    if result["status"] != "failed":  # again, now writing the two figures
        result = compare_with_copy(post_image, copy_images[chosen["image_url"]], text_boxes=text_boxes, output_dir=output_dir)
    agreeing = _agreeing_sites(chosen, altered, compared) if altered else 0
    status = "copies_disagree" if altered and same else result["status"]
    summary = _COMPARISON_AR[status].format(n=len(_content_boxes(result)), same=len(same))
    if status == "altered":
        summary += f" عدد المواقع التي تُظهر نسختها الفرق نفسه: {agreeing}."
    when = (
        f"النسخة المقارنة منشورة في {chosen['earliest_date']} قبل المنشور."
        if dated_before
        else "النسخة المقارنة غير مؤرّخة، فلا يُعرف أيهما أسبق."
    )
    return {
        **result,
        "status": status,
        "copies_compared": len(usable),
        "matching_copies": len(same),
        "agreeing_copies": agreeing,
        "copy_page_url": chosen.get("page_url"),
        "copy_image_url": chosen.get("image_url"),
        "copy_date": chosen.get("earliest_date"),
        "copy_dated_before_post": dated_before,
        "summary_ar": f"{summary} {when}" if status != "failed" else summary,
    }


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
        "'different_story'; or there is too little text to tell -> 'unknown'. A page that collects many "
        "items over time (a gallery, a roundup such as 'over the years', a list, an archive or a live page) "
        "may include this very item, so it is 'unknown' unless its text clearly ties the photo to another "
        "person or event. Give a one-sentence reason in Arabic (reason_ar)."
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


def same_event_copy_date(matches: List[Dict[str, Any]], claimed: Optional[date]) -> Optional[date]:
    """Date of the earliest copy when it shows the photo comes from the claimed event itself.

    The earliest copy must tell the same story and be at most ``SAME_EVENT_WINDOW_DAYS`` older
    than the claimed date. A copy of unknown story does not count, and an earlier copy with a
    different story cancels it.
    """
    dated = [(d, m) for m in matches if (d := parse_date(m.get("earliest_date")))]
    if claimed is None or not dated:
        return None
    first = min(d for d, _ in dated)
    if not RECYCLE_TOLERANCE_DAYS < (claimed - first).days <= SAME_EVENT_WINDOW_DAYS:
        return None
    if any(m.get("story") == "different_story" and (claimed - d).days > RECYCLE_TOLERANCE_DAYS for d, m in dated):
        return None
    return first if any(d == first and m.get("story") == "same_story" for d, m in dated) else None


def _summary(
    is_recycled: Optional[bool],
    earliest: Optional[str],
    claimed: Optional[date],
    match_count: int,
    *,
    time_sensitive: bool = True,
    different_story: Optional[List[Dict[str, Any]]] = None,
    same_event: bool = False,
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
    if same_event:
        return (
            f"عُثر على {match_count} تطابق مؤكد للصورة، وأقدم ظهور معروف لها في {earliest} بالقصة نفسها، أي قبل "
            f"التاريخ المزعوم ({claimed.isoformat() if claimed else 'غير محدد'}) بأيام قليلة. قد يمتد الحدث أياماً، "
            "فلا يُعد ذلك إعادة تدوير، لكن الصورة قد لا تُظهر آخر تطوراته."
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


def _factcheck_summary(matches: List[Dict[str, Any]]) -> str:
    if not matches:
        return ""
    first = matches[0]
    return (
        f"الصورة نفسها سبق أن دققها {first.get('publisher') or 'مدقق حقائق'} وصنّفها «{first.get('rating_ar') or first.get('rating') or 'غير محدد'}» "
        f"({len(matches)} تحقيق منشور). "
    )


# Steps of the OSINT subgraph (agents/osint_graph.py) -------------------------------------
# Each step reads the investigation state ``inv`` and the shared search plan and returns its own
# part; ``image_report`` merges the parts. The steps run in parallel inside the subgraph.


def plan_step(inv: InvestigationState, purpose: Literal["image", "story"] = "image") -> Dict[str, Any]:
    """One search plan shared by every step (one LLM call)."""
    # Plan searches and compare stories with the post's facts, not its filler words.
    claim = " ".join(post_facts(inv)) or inv["claim_text"]
    reference = _reference_date(inv)
    image_subject = str((inv.get("case_context") or {}).get("image_subject_ar") or "") if purpose == "image" else ""
    plan, plan_error = _plan_queries(claim, reference, image_subject, purpose)
    # The facts-only reading may leave out the date typed in the form; the situation analysis,
    # which reads the whole post, still has it.
    claimed = parse_date(plan.claimed_event_date) or parse_date((inv.get("case_context") or {}).get("asserted_date"))
    return {
        "claim": claim,
        "reference_date": reference.isoformat(),
        "claimed_event_date": claimed.isoformat() if claimed else None,
        "plan": plan.model_dump(),
        "errors": [plan_error] if plan_error else [],
    }


def plan_from(part: Dict[str, Any]) -> SearchPlan:
    return SearchPlan.model_construct(**part["plan"])


def language_plan(plan: SearchPlan, language: Literal["ar", "en"]) -> SearchPlan:
    """The same plan with one language's queries only, so each language searches in parallel."""
    return plan.model_copy(update={"queries_ar": plan.queries_ar if language == "ar" else [], "queries_en": plan.queries_en if language == "en" else []})


def search_step(plan: SearchPlan, language: Literal["ar", "en"], *, include_images: bool = True) -> Dict[str, Any]:
    results, errors, successes = _run_searches(language_plan(plan, language), include_images=include_images)
    return {"results": results, "errors": errors, "successes": successes}


def gdelt_step(plan: SearchPlan, claimed: Optional[date]) -> Dict[str, Any]:
    errors: List[str] = []
    results, successes = _run_gdelt(plan, claimed, errors)
    return {"results": results, "errors": errors, "successes": successes}


def image_text_step(inv: InvestigationState, claimed: Optional[date]) -> Dict[str, Any]:
    """Text read in the image (watermarks, channel names) and searches made from it."""
    image_text = read_image_text(Path(inv["image_path"]), claimed)
    queries = search_queries_from_text(image_text.get("texts") or [])
    empty = SearchPlan.model_construct(queries_ar=[], queries_en=[], claimed_event_date=None, key_entities=[])
    results, errors, successes = _run_searches(empty, queries, include_images=False) if queries else ([], [], 0)
    return {"image_text": image_text, "results": results, "errors": errors, "successes": successes}


def _clear_ratings(matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Reviews that can settle this post: a readable rating of the post's own claim."""
    return [m for m in matches if m.get("rating_kind") != UNCLEAR_RATING and m.get("same_claim") is not False]


def factcheck_step(inv: InvestigationState, claim: str) -> Dict[str, Any]:
    """Published fact-checks of the image; Google Lens unless one gives a clear rating; the post link's first capture."""
    errors: List[str] = []
    factcheck_matches, factcheck_status = _find_factchecks(inv, claim, errors)
    if _clear_ratings(factcheck_matches):
        reverse_results, reverse_status = [], {
            "status": "skipped",
            "reason_ar": "عُثر على تحقيق منشور للصورة نفسها، فلم يُستهلك رصيد البحث العكسي.",
        }
    else:
        reverse_results, reverse_status = _run_reverse_search(inv)
    if reverse_status["status"] == "failed":
        errors.append(f"reverse image search: {reverse_status['reason_ar']}")
    source_url = inv.get("source_url")
    successes = (1 if reverse_status["status"] == "completed" else 0) + (
        1 if factcheck_status.get("image_search") == "completed" or factcheck_status["archive_entries"] else 0
    )
    return {
        "factcheck_matches": factcheck_matches,
        "factcheck_status": factcheck_status,
        "results": reverse_results,
        "reverse_status": reverse_status,
        "source_capture": wayback_earliest(source_url) if source_url else None,
        "errors": errors,
        "successes": successes,
    }


IMAGE_SEARCH_PARTS = ("search_ar", "search_en", "gdelt", "image_text", "factcheck")


def image_report(inv: InvestigationState, planned: Dict[str, Any], parts: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Merge the parallel steps: confirm candidate images, date them and build ``osint_report``."""
    claim = planned["claim"]
    reference = parse_date(planned["reference_date"]) or datetime.now(timezone.utc).date()
    claimed_date = parse_date(planned["claimed_event_date"])
    plan = plan_from(planned)
    errors: List[str] = list(planned.get("errors") or [])
    fact = parts.get("factcheck") or {}
    factcheck_matches = fact.get("factcheck_matches") or []
    factcheck_status = fact.get("factcheck_status") or {"image_search": "failed", "archive_entries": 0}
    reverse_status = fact.get("reverse_status") or {"status": "failed", "reason_ar": "تعذّر تشغيل البحث العكسي."}
    source_capture = fact.get("source_capture")
    if inv.get("source_url") and not parse_date((inv.get("source_metadata") or {}).get("published_time")):
        published, updated = _page_dates(inv["source_url"])
        link = {"page_published": published, "updated_page": is_updated_page(published, updated), "wayback_first_capture": source_capture}
        claimed_date = resolve_claimed(claimed_date, reference, post_date(inv, link))
    image_text = (parts.get("image_text") or {}).get("image_text") or {}
    gdelt_results = (parts.get("gdelt") or {}).get("results") or []

    # Reverse-search results first (most likely copies), then the searches; drop duplicates.
    results: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str]] = set()
    for name in ("factcheck", "search_ar", "search_en", "image_text", "gdelt"):
        part = parts.get(name) or {}
        errors.extend(part.get("errors") or [])
        for r in part.get("results") or []:
            key = (r["kind"], r["url"] or r.get("image_url", ""))
            if key not in seen:
                seen.add(key)
                results.append(r)
    excluded = _excluded_urls(inv)
    results = [r for r in results if not r["url"] or factcheck_archive.normalize_url(r["url"]) not in excluded]
    successes = sum(int((parts.get(n) or {}).get("successes") or 0) for n in IMAGE_SEARCH_PARTS)

    if successes == 0:
        report = failed_report("osint", RuntimeError("all web searches failed"))
        report["mode"] = "image"
        report["source_url_first_capture"] = source_capture
        report["reverse_search"] = _close_temporary_link(reverse_status)
        report["errors"] = errors[:10]
        return {"osint_report": report, "errors": [f"osint: {e}" for e in errors[:5]]}

    target_hex = inv.get("image_phash")
    if target_hex:
        target = imagehash.hex_to_hash(target_hex)
    else:
        with Image.open(Path(inv["image_path"])) as img:
            target = imagehash.phash(img.convert("RGB"))

    with Image.open(Path(inv["image_path"])) as opened:
        target_image = opened.convert("RGB")
    candidates = _collect_candidates(results, errors)
    raw_matches = _match_candidates(candidates, target, errors, target_image)
    # The downloaded copies stay in memory for the comparison; they never enter the report.
    copy_images = {m["image_url"]: m.pop("_image") for m in raw_matches if m.get("_image") is not None}
    text_boxes = image_text.get("boxes") or []
    compared = compare_copies(target_image, copy_images, text_boxes)
    raw_matches = [m for m in raw_matches if not is_another_photo(m, compared.get(m["image_url"]) or {})]
    matches = _date_matches(raw_matches)
    story_error = check_story_consistency(claim, matches)
    if story_error:
        errors.append(story_error)
    dated = [parse_date(m["earliest_date"]) for m in matches if m["earliest_date"]]
    earliest = min(dated) if dated else None
    different_story = [m for m in matches if m.get("story") == "different_story"]
    comparison = compare_with_older_copy(
        target_image,
        matches,
        copy_images,
        # The post's own date ("now" for an upload), not the claimed event date: any copy
        # published before the post can show what the post changed.
        reference,
        text_boxes=text_boxes,
        compared=compared,
        output_dir=get_settings().temp_workspace_path / str(inv.get("case_id") or "case"),
    )

    # Whether an earlier copy matters depends on the post: "breaking news now" is false if the
    # photo is older, but an old portrait in a missing-person appeal is normal.
    case_context = inv.get("case_context") or {}
    time_sensitive = bool(case_context.get("time_sensitive", True))

    same_event = same_event_copy_date(matches, claimed_date) if time_sensitive else None
    is_recycled: Optional[bool]
    if not time_sensitive or not matches or earliest is None or claimed_date is None:
        is_recycled = None
    else:
        is_recycled = same_event is None and (claimed_date - earliest).days > RECYCLE_TOLERANCE_DAYS

    confidence = 0.3
    if _clear_ratings(factcheck_matches):
        confidence = 0.9
    elif different_story:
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
    # Checked last: matching and dating the copies usually outlives the link's 60 seconds.
    reverse_status = _close_temporary_link(reverse_status)
    report: Dict[str, Any] = {
        "status": "completed",
        "mode": "image",
        "earliest_date": earliest.isoformat() if earliest else None,
        "original_urls": [m["page_url"] for m in matches if m["page_url"]],
        "search_matches": search_matches,
        "confirmed_matches": matches,
        "copy_comparison": comparison,
        "is_recycled": is_recycled,
        "same_event_earlier": same_event is not None,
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
        "reverse_search": reverse_status,
        "factcheck_image_matches": factcheck_matches,
        "factcheck_search": factcheck_status,
        "image_text": image_text,
        "gdelt_results": len(gdelt_results),
        "match_threshold_hamming": MATCH_MAX_HAMMING,
        "source_url_first_capture": source_capture,
        "steps": {name: _step_status(parts.get(name)) for name in IMAGE_SEARCH_PARTS},
        "confidence": confidence,
        "summary": _factcheck_summary(factcheck_matches) + _summary(
            is_recycled,
            earliest.isoformat() if earliest else None,
            claimed_date,
            len(matches),
            time_sensitive=time_sensitive,
            different_story=different_story,
            same_event=same_event is not None,
        )
        + " "
        + comparison["summary_ar"],
        "limitations_ar": (
            "أقدم ظهور معروف هو أقدم ما عُثر عليه فقط، وقد تكون الصورة نُشرت قبل ذلك في مصدر غير مؤرشف. "
            "الصور المقصوصة أو المعكوسة بشدة قد لا تتطابق بصمتها. أرشفة رابط المنشور نفسه لا تدل على عمر الصورة."
            + (
                ""
                if reverse_status["status"] == "completed"
                else " لم يُجرَ بحث عكسي آلي بالصورة، فاعتمد التتبع على البحث بالكلمات وحده، وقد تفوته نسخ أقدم من الصورة."
            )
        ),
        "errors": errors[:10],
    }
    evidence = [
        f"osint: {len(results)} search results, {len(matches)} pHash-confirmed matches (<= {MATCH_MAX_HAMMING})",
        f"osint: is_recycled={is_recycled} earliest={report['earliest_date']} claimed={report['claimed_event_date']} "
        f"time_sensitive={time_sensitive} different_story={len(different_story)}",
    ]
    evidence.append(
        f"osint: copy comparison status={comparison['status']} copy_date={comparison.get('copy_date')} "
        f"regions={len(comparison.get('regions') or [])}"
    )
    evidence += injection_evidence("search results", [f"{r['title']} {r['snippet']}" for r in results])
    evidence += injection_evidence("text in the image", image_text.get("texts") or [])
    update: Dict[str, Any] = {"osint_report": report, "evidence_log": evidence}
    for key in ("diff_image_path", "copy_image_path"):
        if comparison.get(key):
            update[key] = comparison[key]
    return update


def _step_status(part: Optional[Dict[str, Any]]) -> str:
    if not part:
        return "missing"
    if part.get("failed"):
        return "failed"
    return "completed"


def osint_agent(state: InvestigationState) -> Dict[str, Any]:
    """LangGraph node: run the OSINT subgraph (parallel steps) for this investigation."""
    from agents.osint_graph import run_osint

    return run_osint(state)
