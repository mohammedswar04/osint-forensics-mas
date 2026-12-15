"""Local archive of images already examined by published fact-checks.

Built from the Google Fact Check Tools API: each review's page is fetched, its ``og:image`` is
downloaded and its pHash stored with the review's URL, publisher, rating and title. Lookup is
local and free, and it works on uploaded files, which have no public URL for a reverse search.

Leak guard: a review whose URL or image matches a benchmark case in
``evaluation/dataset.json`` is never stored, so the benchmark cannot be answered by looking up
its own source.

    python -m core.factcheck_archive build            # default Arabic and English topics
    python -m core.factcheck_archive build --query "غزة" --query "flood"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import unquote, urljoin, urlparse

import imagehash
from bs4 import BeautifulSoup
from PIL import Image

from config import PROJECT_ROOT, get_settings

logger = logging.getLogger(__name__)

FACTCHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
DATASET_PATH = PROJECT_ROOT / "evaluation" / "dataset.json"
MATCH_MAX_HAMMING = 8
PAGE_SIZE = 50
DEFAULT_QUERIES = (
    "صورة", "صورة قديمة", "مولدة بالذكاء الاصطناعي", "معدلة رقميا", "غزة", "سوريا", "اليمن", "السودان",
    "لبنان", "مصر", "السعودية", "العراق", "المغرب", "زلزال", "فيضانات", "حريق",
    "photo", "old photo", "AI-generated image", "doctored image", "Gaza", "earthquake", "flood", "fire",
)


def archive_path() -> Path:
    return get_settings().chroma_path / "factcheck_archive.json"


def normalize_url(url: str) -> str:
    """Comparable form of a URL: no scheme, no 'www.', no trailing slash, percent-decoded."""
    parsed = urlparse(unquote(url.strip()))
    host = parsed.netloc.lower().removeprefix("www.")
    return f"{host}{parsed.path.rstrip('/')}"


def load_archive(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = path or archive_path()
    if not path.is_file():
        return []
    try:
        return list(json.loads(path.read_text(encoding="utf-8")).get("entries", []))
    except (OSError, ValueError) as exc:
        logger.warning("Unreadable fact-check archive %s: %s", path, exc)
        return []


def lookup(
    phash_hex: str,
    entries: Optional[List[Dict[str, Any]]] = None,
    exclusions: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Archived fact-checks whose image is within ``MATCH_MAX_HAMMING`` of ``phash_hex``.

    Benchmark URLs and images are dropped here as well as at build time, so images saved to
    the benchmark after the archive was built are still excluded.
    """
    target = imagehash.hex_to_hash(phash_hex)
    exclusions = exclusions if exclusions is not None else _current_exclusions()
    found = []
    for entry in entries if entries is not None else load_archive():
        try:
            entry_hash = imagehash.hex_to_hash(entry["phash"])
        except (KeyError, ValueError):
            continue
        if is_excluded(str(entry.get("review_url") or ""), str(entry.get("image_url") or ""), entry_hash, exclusions):
            continue
        distance = int(entry_hash - target)
        if distance <= MATCH_MAX_HAMMING:
            found.append({**entry, "phash_distance": distance})
    return sorted(found, key=lambda e: e["phash_distance"])


_exclusion_cache: Dict[Tuple[float, int], Dict[str, Any]] = {}


def _current_exclusions() -> Dict[str, Any]:
    """Benchmark exclusions, recomputed when the dataset or its image folder changes."""
    images = DATASET_PATH.parent / "images"
    stamp = (
        DATASET_PATH.stat().st_mtime if DATASET_PATH.is_file() else 0.0,
        len(list(images.glob("*"))) if images.is_dir() else 0,
    )
    if stamp not in _exclusion_cache:
        _exclusion_cache.clear()
        _exclusion_cache[stamp] = benchmark_exclusions()
    return _exclusion_cache[stamp]


# Leak guard ------------------------------------------------------------------------------


def benchmark_exclusions(dataset_path: Path = DATASET_PATH) -> Dict[str, Any]:
    """URLs and image hashes of every benchmark case, which the archive must not contain."""
    urls: Set[str] = set()
    hashes: List[imagehash.ImageHash] = []
    if not dataset_path.is_file():
        return {"urls": urls, "hashes": hashes}
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    for case in data.get("cases", []) if isinstance(data, dict) else data:
        for key in ("source", "image_source_url", "url"):
            if case.get(key):
                urls.add(normalize_url(str(case[key])))
        image = case.get("image")
        if image and (dataset_path.parent / image).is_file():
            with Image.open(dataset_path.parent / image) as img:
                hashes.append(imagehash.phash(img.convert("RGB")))
    return {"urls": urls, "hashes": hashes}


def is_excluded(review_url: str, image_url: str, phash: imagehash.ImageHash, exclusions: Dict[str, Any]) -> bool:
    if normalize_url(review_url) in exclusions["urls"] or normalize_url(image_url) in exclusions["urls"]:
        return True
    return any(int(phash - other) <= MATCH_MAX_HAMMING for other in exclusions["hashes"])


# Build -----------------------------------------------------------------------------------


def _reviews(query: str, language: str, key: str) -> Iterable[Dict[str, str]]:
    from agents import http_get

    body = http_get(
        FACTCHECK_URL,
        {"query": query, "languageCode": language, "pageSize": PAGE_SIZE},
        headers={"X-Goog-Api-Key": key},
        cache_ttl_hours=168.0,
    )
    for claim in json.loads(body.decode("utf-8")).get("claims", []) or []:
        for review in claim.get("claimReview", []) or []:
            if review.get("url"):
                yield {
                    "review_url": str(review["url"]),
                    "publisher": str((review.get("publisher") or {}).get("name") or ""),
                    "rating": str(review.get("textualRating") or ""),
                    "title": str(review.get("title") or "")[:300],
                    "claim_text": str(claim.get("text") or "")[:500],
                    "review_date": str(review.get("reviewDate") or claim.get("claimDate") or "")[:10],
                    "language": language,
                }


def _og_image(page_url: str) -> Optional[str]:
    from agents import http_get

    soup = BeautifulSoup(http_get(page_url, max_bytes=3 * 1024 * 1024, cache_ttl_hours=168.0), "html.parser")
    for tag in soup.find_all("meta"):
        key = (tag.get("property") or tag.get("name") or "").strip().lower()
        if key in {"og:image", "og:image:secure_url", "twitter:image"} and tag.get("content"):
            return urljoin(page_url, tag["content"].strip())
    return None


def build(queries: Iterable[str], *, path: Optional[Path] = None) -> Dict[str, int]:
    """Add the reviews found for ``queries`` to the archive; returns counters."""
    from agents import http_get

    key = get_settings().factcheck_api_key
    if not key:
        raise RuntimeError("FACTCHECK_API_KEY is not set")
    path = path or archive_path()
    entries = load_archive(path)
    known = {normalize_url(e["review_url"]) for e in entries}
    exclusions = benchmark_exclusions()
    counters = {"reviews": 0, "added": 0, "excluded": 0, "no_image": 0, "failed": 0}
    for query in queries:
        language = "ar" if any("؀" <= ch <= "ۿ" for ch in query) else "en"
        try:
            reviews = list(_reviews(query, language, key))
        except Exception as exc:
            logger.warning("Fact-check search %r failed: %s", query, exc)
            counters["failed"] += 1
            continue
        for review in reviews:
            counters["reviews"] += 1
            if normalize_url(review["review_url"]) in known:
                continue
            known.add(normalize_url(review["review_url"]))
            try:
                image_url = _og_image(review["review_url"])
                if not image_url:
                    counters["no_image"] += 1
                    continue
                data = http_get(image_url, max_bytes=8 * 1024 * 1024, headers={"Referer": review["review_url"]})
                with Image.open(BytesIO(data)) as img:
                    phash = imagehash.phash(img.convert("RGB"))
            except Exception as exc:
                logger.info("Skipping %s: %s", urlparse(review["review_url"]).netloc, type(exc).__name__)
                counters["failed"] += 1
                continue
            if is_excluded(review["review_url"], image_url, phash, exclusions):
                counters["excluded"] += 1
                continue
            entries.append({**review, "image_url": image_url, "phash": str(phash)})
            counters["added"] += 1
        logger.info("%r: %s", query, counters)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"built": datetime.now(timezone.utc).date().isoformat(), "entries": entries},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    return counters


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Build the local archive of fact-checked images.")
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--query", action="append", help="topic to search (repeatable); default: built-in list")
    args = parser.parse_args(argv)
    counters = build(args.query or DEFAULT_QUERIES)
    logger.info("done: %s -> %s (%d entries)", counters, archive_path(), len(load_archive()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
