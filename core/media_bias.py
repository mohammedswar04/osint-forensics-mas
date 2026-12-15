"""News-outlet bias from the AllSides Media Bias Ratings (``core/data/allsides_ratings.csv``).

An outlet's bias is not evidence that a story is false: a biased outlet can report a true event.
It is used in two bounded ways (decided with the owner, 2026-12-14):

1. the bias of the outlet that published the post is one axis of the risk score
   (``core.risk``), with a small weight;
2. a text-check item whose citing sources are *all* rated Left or Right is downgraded one step
   (``core.evidence._claim_items``).

Outlets not in the dataset are "unrated" and never get an invented rating. AllSides rates mostly
US outlets on the US left/right spectrum, so most Arabic outlets are unrated; see
``core/data/ALLSIDES_NOTICE.md`` for the source and licence (CC BY-NC 4.0).
"""

from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

DATA_FILE = Path(__file__).resolve().parent / "data" / "allsides_ratings.csv"

# AllSides rating -> (bias score 0..1, Arabic label, direction). The score measures distance from
# the centre, not the direction: Lean Left and Lean Right weigh the same.
RATINGS: Dict[str, tuple[float, str, str]] = {
    "center": (0.0, "وسط", "center"),
    "left-center": (0.5, "يميل إلى اليسار", "left"),
    "right-center": (0.5, "يميل إلى اليمين", "right"),
    "left": (1.0, "يسار", "left"),
    "right": (1.0, "يمين", "right"),
    "allsides": (0.5, "متنوع (آراء من أكثر من طرف)", "mixed"),
}
STRONG_BIAS = 1.0

# Domain labels whose brand name differs from the AllSides outlet name. These map a website to
# an outlet name only; the rating always comes from the dataset.
DOMAIN_ALIASES: Dict[str, str] = {
    "apnews": "associatedpress",
    "nytimes": "newyorktimes",
    "wsj": "wallstreetjournal",
    "ft": "financialtimes",
    "latimes": "losangelestimes",
    "time": "timemagazine",
    "huffingtonpost": "huffpost",
}
# Platforms and aggregators host or relay other outlets' content, so their own rating says nothing
# about a post found on them; they are never rated by domain.
PLATFORM_DOMAINS = frozenset(
    {
        "google", "yahoo", "msn", "bing", "apple", "facebook", "fb", "instagram", "twitter", "x", "t",
        "threads", "tiktok", "youtube", "youtu", "reddit", "telegram", "whatsapp", "linkedin",
        "wikipedia", "wikimedia", "archive", "medium", "substack", "blogspot", "wordpress",
    }
)
_SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac", "edu"}
_SKIP_LABELS = {"www", "m", "amp", "mobile", "edition", "news", "en", "ar", "arabic"}
_PARENS_RE = re.compile(r"\([^)]*\)")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_name(name: str) -> str:
    """Comparable key for an outlet name or domain label ("The Guardian" -> "guardian")."""
    value = _PARENS_RE.sub(" ", name.lower())
    words = [w for w in _NON_ALNUM_RE.split(value) if w and w not in {"the", "news", "online"}]
    return "".join(words)


def _strip_label(label: str) -> str:
    label = label.lower()
    if label.startswith("the") and len(label) > 5:
        label = label[3:]
    if label.endswith("news") and len(label) > 4:
        label = label[:-4]
    return label


@lru_cache(maxsize=1)
def _index() -> Dict[str, Dict[str, str]]:
    """normalized name -> row. An outlet's news desk wins over its opinion desk."""
    index: Dict[str, Dict[str, str]] = {}
    if not DATA_FILE.is_file():
        return index
    with DATA_FILE.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("bias") not in RATINGS:
                continue
            key = normalize_name(row["name"])
            if not key:
                continue
            existing = index.get(key)
            is_opinion = "opinion" in row["name"].lower()
            if existing is None or ("opinion" in existing["name"].lower() and not is_opinion):
                index[key] = row
    return index


def _result(row: Dict[str, str], matched_by: str) -> Dict[str, object]:
    score, label_ar, direction = RATINGS[row["bias"]]
    return {
        "outlet": row["name"],
        "rating": row["bias"],
        "rating_ar": label_ar,
        "direction": direction,
        "bias_score": score,
        "allsides_page": row.get("allsides_page", ""),
        "matched_by": matched_by,
        "source": "AllSides",
    }


def _domain_candidates(url: str) -> List[str]:
    host = (urlparse(url if "//" in url else f"//{url}").hostname or "").lower()
    labels = [l for l in host.split(".") if l]
    if len(labels) < 2:
        return []
    labels = labels[:-1]  # drop the top-level domain
    if len(labels) >= 2 and labels[-1] in _SECOND_LEVEL:
        labels = labels[:-1]  # bbc.co.uk -> bbc
    # The registered name first, then subdomains from right to left (abcnews.go.com -> abcnews).
    if labels[-1] in PLATFORM_DOMAINS:
        return []
    ordered = [labels[-1]] + list(reversed(labels[:-1]))
    return [l for l in ordered if l not in _SKIP_LABELS]


def outlet_key(url: Optional[str]) -> str:
    """The outlet's registered name (bbc.co.uk and bbc.com -> "bbc"); "" for social platforms.

    Used to count independent outlets: two pages of the same outlet are one source, and a
    post on Facebook or X is not an outlet.
    """
    candidates = _domain_candidates(url or "")
    return candidates[0] if candidates else ""


def lookup_by_url(url: Optional[str]) -> Optional[Dict[str, object]]:
    """Rating of the outlet behind ``url``, or None when it is not in the dataset."""
    if not url:
        return None
    index = _index()
    for label in _domain_candidates(url):
        for key in (DOMAIN_ALIASES.get(label), label, _strip_label(label)):
            if key and key in index:
                return _result(index[key], f"domain:{label}")
    return None


def lookup_by_name(name: Optional[str]) -> Optional[Dict[str, object]]:
    """Rating of an outlet by its name (page site_name, search publisher), or None."""
    if not name:
        return None
    key = normalize_name(name)
    row = _index().get(key) if key else None
    return _result(row, "name") if row else None


def lookup_bias(url: Optional[str] = None, name: Optional[str] = None) -> Optional[Dict[str, object]]:
    """Domain first (precise), then name."""
    return lookup_by_url(url) or lookup_by_name(name)


def post_outlet_bias(source_url: Optional[str], site_name: Optional[str]) -> Dict[str, object]:
    """Bias of the outlet that published the post; ``rated`` is False for uploads and unknown outlets."""
    found = lookup_bias(source_url, site_name)
    if found:
        return {"rated": True, **found}
    if not source_url and not site_name:
        reason = "الصورة مرفوعة مباشرة دون رابط، فلا توجد جهة ناشرة يمكن تقييم تحيزها."
    else:
        reason = "الجهة الناشرة غير موجودة في قاعدة AllSides، فلم يُقدَّر تحيزها ولم يدخل هذا المحور في الحساب."
    return {"rated": False, "outlet": site_name or (urlparse(source_url or "").hostname or ""), "reason_ar": reason}
