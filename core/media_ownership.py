"""Who owns a news outlet, from Wikidata (``core/data/media_ownership.json``, CC0).

Ownership is not a bias rating and never changes a verdict or the risk score. It is used in two
ways (decided with the owner, 2026-12-17):

1. Independence: outlets with the same owner count as one source when OSINT on the text counts
   the independent outlets that carry a story (``independence_key``).
2. Context: the report names the owner of the outlet that published the post, and adds a
   conflict-of-interest note when the owner is a state body, is owned by a state, or is a
   political party, and the post itself names that party (``post_outlet_owner``).

Only outlets whose owner Wikidata records are in the file; for any other outlet the owner is
unknown and none is invented.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from core.media_bias import outlet_key

DATA_FILE = Path(__file__).resolve().parent / "data" / "media_ownership.json"

KIND_AR = {"state": "جهة حكومية", "company": "شركة", "party": "حزب سياسي", "person": "شخص"}
KIND_EN = {"state": "government body", "company": "company", "party": "political party", "person": "person"}

# Words that name each party, in normalised form (see ``_tokens``): Arabic forms after prefix
# stripping, plus English. A post naming one of these touches that party.
PARTY_TERMS: Dict[str, frozenset[str]] = {
    "SA": frozenset({"سعوديه", "سعودي", "سعوديون", "سعوديين", "رياض", "saudi", "riyadh"}),
    "EG": frozenset({"مصر", "مصري", "مصريه", "مصريون", "مصريين", "قاهره", "egypt", "egyptian", "cairo"}),
    "AE": frozenset({"امارات", "اماراتي", "اماراتيه", "ابوظبي", "ابو ظبي", "دبي", "uae", "emirati", "emirates", "dubai"}),
    "JO": frozenset({"اردن", "اردني", "اردنيه", "عمان الاردنيه", "jordan", "jordanian"}),
    "PA": frozenset({"سلطه الفلسطينيه", "رام الله", "palestinian authority", "ramallah"}),
    "TR": frozenset({"تركيا", "تركي", "تركيه", "انقره", "اردوغان", "turkey", "turkish", "turkiye", "ankara", "erdogan"}),
    "RU": frozenset({"روسيا", "روسي", "روسيه", "كرملين", "موسكو", "بوتين", "russia", "russian", "kremlin", "moscow", "putin"}),
    "US": frozenset({"امريكا", "امريكي", "امريكيه", "الولايات المتحده", "واشنطن", "بيت الابيض", "usa", "american", "washington", "white house", "united states"}),
    "FR": frozenset({"فرنسا", "فرنسي", "فرنسيه", "باريس", "اليزيه", "france", "french", "paris", "elysee"}),
    "HEZBOLLAH": frozenset({"حزب الله", "hezbollah", "hizbullah", "hizballah"}),
}
_PREFIXES = ("وبال", "فبال", "وال", "بال", "كال", "فال", "لل", "ال", "و", "ب", "ل", "ف")
_DIACRITICS_RE = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u0640]")
_SPLIT_RE = re.compile(r"[^\w]+", re.UNICODE)


@lru_cache(maxsize=1)
def _outlets() -> Dict[str, Dict[str, Any]]:
    if not DATA_FILE.is_file():
        return {}
    return json.loads(DATA_FILE.read_text(encoding="utf-8")).get("outlets", {})


def owner_of(url: Optional[str]) -> Optional[Dict[str, Any]]:
    """The ownership record of the outlet behind ``url``, or None when Wikidata records none."""
    key = outlet_key(url)
    record = _outlets().get(key) if key else None
    return {"outlet_key": key, **record} if record else None


def independence_key(url: Optional[str]) -> str:
    """Key for counting independent outlets: the owner when known, else the outlet itself."""
    record = owner_of(url)
    if record and record.get("group"):
        return f"owner:{record['group']}"
    return outlet_key(url)


def owner_summary(url: Optional[str]) -> Optional[Dict[str, str]]:
    """Short owner fields for a source list (Arabic and English names, kind)."""
    record = owner_of(url)
    if not record:
        return None
    owner = record["owner"]
    return {
        "name_ar": owner["name_ar"],
        "name_en": owner["name_en"],
        "kind_ar": KIND_AR.get(owner["kind"], ""),
        "kind_en": KIND_EN.get(owner["kind"], ""),
        "country_ar": owner.get("country_ar", ""),
        "country_en": owner.get("country_en", ""),
    }


def _normalise(text: str) -> str:
    text = _DIACRITICS_RE.sub("", text.lower())
    return (
        text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
        .replace("ة", "ه").replace("ى", "ي")
    )


def _strip_prefix(word: str) -> str:
    for prefix in _PREFIXES:
        if word.startswith(prefix) and len(word) - len(prefix) >= 3:
            return word[len(prefix):]
    return word


def _tokens(text: str) -> set[str]:
    """Words and two-word phrases of ``text`` with Arabic prefixes (و، ب، ل، ف، ال) removed."""
    words = [_strip_prefix(w) for w in _SPLIT_RE.split(_normalise(text)) if w]
    return set(words) | {f"{a} {b}" for a, b in zip(words, words[1:])}


def names_party(text: str, party: str) -> bool:
    """Whether ``text`` names ``party`` (whole words only, so قطرة never matches قطر)."""
    terms = PARTY_TERMS.get(party)
    if not terms or not text:
        return False
    return bool(_tokens(text) & {_term(t) for t in terms})


def _term(term: str) -> str:
    return " ".join(_strip_prefix(w) for w in _normalise(term).split())


def post_outlet_owner(source_url: Optional[str], texts: Iterable[str] = ()) -> Dict[str, Any]:
    """Owner of the outlet that published the post, with a conflict-of-interest note when due.

    ``texts`` are the post's own words (its text, claimed place). The note is context for the
    reader: it never changes the verdict or the risk score.
    """
    record = owner_of(source_url)
    if not record:
        reason = (
            "لا رابط للمنشور، فلا جهة ناشرة يُعرف مالكها." if not source_url
            else "مالك الجهة الناشرة غير مسجّل في Wikidata، فلم يُذكر."
        )
        return {"known": False, "reason_ar": reason}
    owner = record["owner"]
    result: Dict[str, Any] = {
        "known": True,
        "outlet_ar": record["name_ar"],
        "outlet_en": record["name_en"],
        "owner_ar": owner["name_ar"],
        "owner_en": owner["name_en"],
        "kind_ar": KIND_AR.get(owner["kind"], ""),
        "kind_en": KIND_EN.get(owner["kind"], ""),
        "country_ar": owner.get("country_ar", ""),
        "country_en": owner.get("country_en", ""),
        "owned_by_ar": owner.get("owned_by_ar", ""),
        "owned_by_en": owner.get("owned_by_en", ""),
        "note_ar": owner.get("note_ar", ""),
        "note_en": owner.get("note_en", ""),
        "qid": record.get("qid", ""),
        "match": record.get("match", ""),
        "conflict": False,
    }
    party = record.get("state_party")
    text = " ".join(t for t in texts if t)
    if party and names_party(text, party):
        owner_text_ar = owner["name_ar"] + (f" (ويملكها {owner['owned_by_ar']})" if owner.get("owned_by_ar") else "")
        owner_text_en = owner["name_en"] + (f" (owned by {owner['owned_by_en']})" if owner.get("owned_by_en") else "")
        result["conflict"] = True
        result["conflict_ar"] = (
            f"تنبيه تضارب مصالح: الجهة الناشرة ({record['name_ar']}) تتبع {owner_text_ar}، "
            "والمنشور يتناول هذا الطرف نفسه. هذا لا يعني أن الخبر غير صحيح، لكن يُستحسن تأكيده من مصدر مستقل."
        )
        result["conflict_en"] = (
            f"Conflict of interest: the publishing outlet ({record['name_en']}) belongs to {owner_text_en}, "
            "and the post is about that same party. This does not mean the story is false, but it is worth "
            "confirming from an independent source."
        )
    return result
