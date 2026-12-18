"""Evidence items and the rule table behind the competing-hypotheses matrix.

Every agent finding becomes an :class:`EvidenceItem` whose strength and stance come from
``RULES`` below, never from a language model. The table mirrors
``evaluation/EVIDENCE_RULES.md``, which was frozen before the benchmark was run; change both
together and record the change there.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from core.media_bias import STRONG_BIAS, lookup_bias
from core.state import Verdict

Strength = Literal["strong", "moderate", "weak"]
Stance = Literal["+", "-", "0"]

AUTH = Verdict.AUTHENTIC.value
OOC = Verdict.OUT_OF_CONTEXT.value
DM = Verdict.DIGITALLY_MANIPULATED.value
AI = Verdict.AI_GENERATED.value
FC = Verdict.FALSE_CLAIM.value
HYPOTHESES: Tuple[str, ...] = (AUTH, OOC, DM, AI, FC)
GUILTY: Tuple[str, ...] = (OOC, DM, AI, FC)
WEIGHTS: Dict[str, int] = {"strong": 3, "moderate": 2, "weak": 1}
DOWNGRADE: Dict[str, Strength] = {"strong": "moderate", "moderate": "weak", "weak": "weak"}

# kind -> (default strength, stance toward AUTH, OOC, DM, AI, FC). FC (False Claim) is the
# textual statement itself being false; OOC is a real image attached to the wrong event.
RULES: Dict[str, Tuple[Strength, Tuple[Stance, Stance, Stance, Stance, Stance]]] = {
    "factcheck_match_ai": ("strong", ("-", "-", "0", "+", "0")),
    "factcheck_match_altered": ("strong", ("-", "0", "+", "-", "0")),
    "factcheck_match_context": ("strong", ("0", "0", "-", "-", "0")),
    "factcheck_match_false": ("strong", ("0", "0", "0", "0", "0")),
    "factcheck_match_true": ("strong", ("0", "0", "-", "-", "0")),
    "factcheck_match_unclear": ("weak", ("0", "0", "0", "0", "0")),
    "earlier_copy_predates_event": ("strong", ("-", "+", "0", "0", "0")),
    "earlier_copy_different_story": ("strong", ("-", "+", "0", "0", "0")),
    "earlier_copy_consistent": ("moderate", ("+", "-", "0", "0", "0")),
    "visible_date_before_event": ("moderate", ("-", "+", "0", "0", "0")),
    "generator_signature": ("strong", ("-", "-", "0", "+", "0")),
    "ai_score_above_threshold": ("moderate", ("-", "-", "0", "+", "0")),
    # Comparison with an older copy found by OSINT (amendment 10; replaces ELA). Source "osint".
    "copy_region_altered": ("strong", ("-", "-", "+", "-", "0")),
    "copy_text_altered": ("moderate", ("-", "0", "+", "0", "0")),
    "copy_unaltered": ("weak", ("0", "0", "-", "0", "0")),
    "statement_refuted_factcheck": ("strong", ("-", "0", "0", "0", "+")),
    "statement_refuted_news": ("moderate", ("-", "0", "0", "0", "+")),
    "statement_supported": ("weak", ("+", "0", "0", "0", "-")),
    "wikidata_contradiction": ("moderate", ("-", "0", "0", "0", "+")),
    "missing_exif": ("weak", ("0", "0", "0", "0", "0")),
    "editing_software": ("weak", ("0", "0", "0", "0", "0")),
    "platform_recompression": ("weak", ("0", "0", "0", "0", "0")),
    "text_in_image": ("weak", ("0", "0", "0", "0", "0")),
    "partial_match": ("weak", ("0", "0", "0", "0", "0")),
    # OSINT on the text (image check not requested; amendment 6). Source "osint_text".
    "story_earlier": ("moderate", ("-", "+", "0", "0", "0")),
    "link_earlier": ("moderate", ("0", "+", "0", "0", "0")),
    "coverage_broad": ("moderate", ("+", "0", "0", "0", "-")),
}
# Stance changes when a fact-check is about the same story as this post (footnote 1).
SAME_STORY_STANCE: Dict[str, Dict[str, Stance]] = {
    "factcheck_match_context": {AUTH: "-", OOC: "+"},
    "factcheck_match_false": {AUTH: "-", FC: "+"},
    "factcheck_match_true": {AUTH: "+", OOC: "-", FC: "-"},
}
# Red-team grounding pairs: an item of the key kind may be downgraded only by an item of
# one of these kinds.
GROUNDING: Dict[str, Tuple[str, ...]] = {
    "copy_text_altered": ("text_in_image",),
    "ai_score_above_threshold": ("platform_recompression",),
    "earlier_copy_predates_event": ("partial_match",),
    "earlier_copy_different_story": ("partial_match",),
}


# A copy published this many days or fewer before the post counts as the same news cycle.
DIFFERENT_STORY_TOLERANCE_DAYS = 1
# A report of a past event: sites that must have published the photo with the same story, and how
# many days before the event the oldest copy may be dated (as SAME_EVENT_WINDOW_DAYS in OSINT).
PAST_STORY_MIN_SITES = 2
PAST_STORY_EARLY_DAYS = 7


def _parse_iso(value: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(value)[:10]) if value else None
    except ValueError:
        return None


class EvidenceItem(BaseModel):
    item_id: str
    kind: str
    source: str = Field(description="Agent that produced the finding")
    statement_ar: str
    strength: Strength
    stance: Dict[str, Stance]
    urls: List[str] = Field(default_factory=list)
    downgraded_by: Optional[str] = None
    challenge_ar: Optional[str] = None
    bias_note_ar: Optional[str] = None

    @property
    def weight(self) -> int:
        return WEIGHTS[self.strength]


def make_item(
    kind: str,
    source: str,
    statement_ar: str,
    *,
    urls: Optional[List[str]] = None,
    strength: Optional[Strength] = None,
    same_story: bool = False,
) -> EvidenceItem:
    """Build an item whose stance and default strength come from ``RULES``."""
    default_strength, stances = RULES[kind]
    stance: Dict[str, Stance] = dict(zip(HYPOTHESES, stances))
    if same_story:
        stance.update(SAME_STORY_STANCE.get(kind, {}))
    return EvidenceItem(
        item_id="",
        kind=kind,
        source=source,
        statement_ar=statement_ar,
        strength=strength or default_strength,
        stance=stance,
        urls=[u for u in (urls or []) if u][:5],
    )


# Rating text of a published fact-check -> item kind -------------------------------------

# Arabic words match anywhere in a word (prefixes such as ال); Latin ones from a word's start.
_RATING_KEYWORDS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = tuple(
    (kind, re.compile(pattern))
    for kind, pattern in (
        ("factcheck_match_ai", r"\b(ai|ai-generated|generated|synthetic|deepfake)\b|ذكاء|مولد|مولّد"),
        ("factcheck_match_altered", r"\b(altered|manipulated|edited|doctored|photoshop)|معدل|معدّل|مفبرك|مركب|مدمج"),
        ("factcheck_match_context", r"\b(missing context|out of context|false context|context|misleading|old|miscaptioned)\b|مضلل|قديم|سياق"),
        ("factcheck_match_false", r"\b(false|fake|pants on fire)\b|زائف|كاذب|خاطئ"),
        ("factcheck_match_true", r"\b(true|correct|accurate)\b|صحيح|حقيقي"),
    )
)
_DENIED_TRUE = re.compile(
    r"\b(untrue|incorrect|inaccurate)\b|\bnot (entirely |completely |quite )?(true|correct|accurate)\b"
    r"|(غير|ليس|ليست)\s+(صحيح|دقيق|حقيقي)"
)
_PARTLY_TRUE = re.compile(
    r"\b(half|partly|partially)[ -](true|correct|accurate)\b|\b(mixture|mixed|unproven|unverified)\b|صحيح\S*\s+جزئي|نصف"
)
_DENIAL = re.compile(r"\b(not|no|never|isn't|un(altered|edited|doctored|manipulated))\b|(^|\s)(غير|ليس|ليست|لا|لم)\s")
# How a false picture is false; only these can be read from a review's title.
_HOW_FALSE = {"factcheck_match_ai", "factcheck_match_altered", "factcheck_match_context"}
UNCLEAR_RATING = "factcheck_match_unclear"


def _rating_words(text: str) -> Optional[str]:
    lowered = text.lower()
    if _DENIED_TRUE.search(lowered):
        return "factcheck_match_false"
    if _PARTLY_TRUE.search(lowered):
        return UNCLEAR_RATING
    if _DENIAL.search(lowered):
        return None  # "not altered": the word found would say the opposite
    return next((kind for kind, words in _RATING_KEYWORDS if words.search(lowered)), None)


def known_rating_kind(rating: str, title: str = "") -> Optional[str]:
    """Item kind of a fact-check's rating by fixed English and Arabic words; ``None`` if unknown."""
    kind = _rating_words(rating)
    if kind == "factcheck_match_false":
        how = _rating_words(title)  # a bare "false": the title may say how (AI, edited, old)
        return how if how in _HOW_FALSE else kind
    return kind


def rating_kind(rating: str, title: str = "") -> str:
    """As :func:`known_rating_kind`; a rating that cannot be read counts neither for nor against."""
    return known_rating_kind(rating, title) or UNCLEAR_RATING


# Extraction from agent reports ----------------------------------------------------------


# Independent outlets needed for strong "story_earlier" and for "coverage_broad".
STORY_EARLIER_STRONG_OUTLETS = 2
BROAD_COVERAGE_OUTLETS = 3


def _story_items(report: Dict[str, Any]) -> List[EvidenceItem]:
    """Evidence from OSINT on the text: an old story re-shared as new, the post link's age, coverage."""
    items: List[EvidenceItem] = []
    earlier = report.get("earlier_reports") or []
    coverage = report.get("coverage") or {}
    covered = coverage.get("outlets") or []
    earlier_outlets = report.get("earlier_outlets") or []
    # Broad coverage around the post's date with only one older outlet: the older page is more
    # likely a similar story than the first report of this one (amendment 7d).
    lone_earlier = len(covered) >= BROAD_COVERAGE_OUTLETS and len(earlier_outlets) < STORY_EARLIER_STRONG_OUTLETS
    old_story = bool(earlier) and report.get("time_sensitive", True) and not lone_earlier
    if old_story:
        outlets = earlier_outlets
        first = earlier[0]
        items.append(
            make_item(
                "story_earlier",
                "osint_text",
                f"القصة نفسها منشورة قبل تاريخ المنشور: أقدمها في {first.get('date')} لدى {first.get('outlet') or 'مصدر'} "
                f"({len(outlets)} جهة مستقلة)، فهي قصة قديمة قُدّمت على أنها جديدة.",
                urls=[r.get("url", "") for r in earlier],
                strength="strong" if len(outlets) >= STORY_EARLIER_STRONG_OUTLETS else "moderate",
            )
        )
    link = report.get("link_origin") or {}
    if link.get("earlier"):
        items.append(
            make_item(
                "link_earlier",
                "osint_text",
                f"رابط المنشور نفسه ظهر أول مرة في {link.get('first_seen')}، قبل التاريخ الذي يزعمه للحدث.",
                urls=[(link.get("wayback_first_capture") or {}).get("snapshot_url", "") or link.get("url", "")],
            )
        )
    outlets = covered
    if len(outlets) >= BROAD_COVERAGE_OUTLETS:
        item = make_item(
            "coverage_broad",
            "osint_text",
            f"نشرت القصة نفسها {len(outlets)} جهات مستقلة قرب التاريخ المزعوم.",
            urls=[o.get("url", "") for o in outlets],
        )
        items.append(_apply_source_bias(item, [{"url": o.get("url")} for o in outlets]))
    return items


def _past_story_copies(report: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Dated copies showing that the photo of a post about a past event belongs to its story.

    Empty unless at least two sites published it with the same story by the post's date, no copy
    tells another story and none is clearly older than the event.
    """
    if report.get("time_sensitive") is not False:
        return []
    matches = report.get("confirmed_matches") or []
    if any(m.get("story") == "different_story" for m in matches):
        return []
    dated = [(d, m) for m in matches if (d := _parse_iso(m.get("earliest_date")))]
    event, posted = _parse_iso(report.get("claimed_event_date")), _parse_iso(report.get("reference_date"))
    if event and any((event - d).days > PAST_STORY_EARLY_DAYS for d, _ in dated):
        return []
    copies = [m for d, m in sorted(dated, key=lambda pair: pair[0]) if m.get("story") == "same_story" and (posted is None or d <= posted)]
    sites = {(urlparse(str(m.get("page_url") or "")).hostname or "").removeprefix("www.") for m in copies} - {""}
    return copies if len(sites) >= PAST_STORY_MIN_SITES else []


def _osint_items(report: Dict[str, Any]) -> List[EvidenceItem]:
    if report.get("mode") == "text":
        return _story_items(report)
    items: List[EvidenceItem] = []
    for match in report.get("factcheck_image_matches") or []:
        kind = str(match.get("rating_kind") or "")
        if kind not in RULES:
            kind = rating_kind(str(match.get("rating") or ""), str(match.get("title") or ""))
        # "True" or "false" speaks only for the claim that was reviewed; how the photo was made
        # (AI, edited) holds whatever the claim.
        other_claim = match.get("same_claim") is False
        if other_claim and kind in {"factcheck_match_true", "factcheck_match_false"}:
            kind = UNCLEAR_RATING
        meaning = f" (أي: {match['rating_ar']})" if match.get("rating_ar") else ""
        unclear = " هذا التصنيف لا يحسم صحة الصورة، فلم يُحسب مع الخبر ولا ضده." if kind == UNCLEAR_RATING else ""
        if unclear and other_claim:
            unclear = " لكن التحقيق عن ادعاء آخر غير ادعاء المنشور، فلم يُحسب مع الخبر ولا ضده."
        items.append(
            make_item(
                kind,
                "osint",
                f"الصورة تطابق صورة دققها {match.get('publisher') or 'مدقق حقائق'} وصنّفها "
                f"«{match.get('rating') or 'غير محدد'}»{meaning}.{unclear}",
                urls=[match.get("review_url", "")],
                same_story=match.get("story") == "same_story" and not other_claim,
            )
        )
    matches = report.get("confirmed_matches") or []
    partial = [m for m in matches if m.get("transform") in {"crop", "mirror", "crop_mirror"}]
    if partial:
        transforms = "، ".join(sorted({str(m.get("transform")) for m in partial}))
        items.append(
            make_item(
                "partial_match",
                "osint",
                f"{len(partial)} من النسخ الموجودة تطابق الصورة جزئياً فقط ({transforms}).",
                urls=[m.get("page_url", "") for m in partial],
            )
        )
    items.extend(_copy_comparison_items(report.get("copy_comparison") or {}))
    image_text = report.get("image_text") or {}
    if image_text.get("texts"):
        items.append(
            make_item("text_in_image", "osint", "نصوص مقروءة في الصورة: " + " | ".join(image_text["texts"][:5]))
        )
    for found in image_text.get("dates_before_event") or []:
        items.append(
            make_item(
                "visible_date_before_event",
                "osint",
                f"يظهر في الصورة تاريخ {found} أقدم من تاريخ الحدث المدّعى.",
            )
        )
    # A copy with another story says the post is out of context only if it came first: a later
    # copy is someone else reusing the photo, and an undated one cannot say which came first.
    reference = _parse_iso(report.get("claimed_event_date")) or _parse_iso(report.get("reference_date"))
    earlier, undated = [], []
    for match in (m for m in matches if m.get("story") == "different_story"):
        copy_date = _parse_iso(match.get("earliest_date"))
        if copy_date is None or reference is None:
            undated.append(match)
        elif (reference - copy_date).days > DIFFERENT_STORY_TOLERANCE_DAYS:
            earlier.append(match)
    if earlier:
        first = earlier[0]
        items.append(
            make_item(
                "earlier_copy_different_story",
                "osint",
                f"الصورة نفسها منشورة في {first.get('earliest_date')} بقصة مختلفة: "
                f"{first.get('story_reason_ar') or first.get('title') or ''}",
                urls=[m.get("page_url", "") for m in earlier],
            )
        )
    elif undated:
        first = undated[0]
        where = (
            f"في صفحة تُحدَّث باستمرار (نُشرت أول مرة {first.get('page_published')} وعُدّلت {first.get('page_updated')})، "
            "فتاريخها لا يؤرّخ الصورة ولا يُعرف أيهما أسبق: "
            if first.get("updated_page")
            else "في صفحة لا يُعرف تاريخها، فلا يُعرف أيهما أسبق: "
        )
        items.append(
            make_item(
                "earlier_copy_different_story",
                "osint",
                "الصورة نفسها منشورة بقصة مختلفة "
                + where
                + (first.get("story_reason_ar") or first.get("title") or ""),
                urls=[m.get("page_url", "") for m in undated],
                strength="weak",
            )
        )
    if report.get("is_recycled") is True:
        reliable = any(m.get("wayback_first_capture") or m.get("page_published") for m in matches)
        items.append(
            make_item(
                "earlier_copy_predates_event",
                "osint",
                f"أقدم ظهور مؤكد للصورة {report.get('earliest_date')} يسبق تاريخ الحدث المدّعى {report.get('claimed_event_date')}.",
                urls=report.get("original_urls") or [],
                strength="strong" if reliable else "moderate",
            )
        )
    elif report.get("is_recycled") is False and any(m.get("story") == "same_story" for m in matches):
        if report.get("same_event_earlier"):
            statement = (
                f"الصورة منشورة منذ {report.get('earliest_date')} بالقصة نفسها، قبل التاريخ المزعوم "
                f"{report.get('claimed_event_date')} بأيام قليلة، فهي من الحدث نفسه، وقد لا تُظهر آخر تطوراته."
            )
        else:
            statement = f"نسخ سابقة للصورة تروي القصة نفسها، وأقدمها {report.get('earliest_date')} لا يسبق الحدث."
        items.append(
            make_item(
                "earlier_copy_consistent",
                "osint",
                statement,
                urls=report.get("original_urls") or [],
            )
        )
    elif past := _past_story_copies(report):
        items.append(
            make_item(
                "earlier_copy_consistent",
                "osint",
                f"الصورة منشورة بالقصة نفسها في {len(past)} نسخ مؤرّخة، أقدمها {past[0]['earliest_date']}، "
                "ولم يُعثر على نسخة تروي قصة مختلفة.",
                urls=[m.get("page_url", "") for m in past],
            )
        )
    return items


def _copy_comparison_items(comparison: Dict[str, Any]) -> List[EvidenceItem]:
    """Items from the region comparison with older copies (EVIDENCE_RULES.md, amendments 10 and 11).

    A difference says the post edited the photo only when the copy is dated before the post; with
    an undated copy which came first is unknown, so the item is weak. It is strong only when
    copies on two sites show the same difference; copies that disagree give no item.
    """
    status = comparison.get("status")
    dated = bool(comparison.get("copy_dated_before_post"))
    urls = [str(comparison.get("copy_page_url") or "")]
    when = f"المنشورة في {comparison.get('copy_date')}" if dated else "غير المؤرّخة"
    regions = comparison.get("regions") or []
    if status == "altered":
        count = sum(1 for r in regions if r.get("kind") == "content")
        sites = int(comparison.get("agreeing_copies") or 1)
        return [
            make_item(
                "copy_region_altered",
                "osint",
                f"بعد محاذاة الصورة مع نسختها الأقدم {when} تختلف في مناطق من المحتوى (عددها {count}، مؤطّرة في الصورة). "
                f"عدد المواقع التي تُظهر الفرق نفسه: {sites}.",
                urls=urls,
                strength="weak" if not dated else "strong" if sites >= 2 else "moderate",
            )
        ]
    if status == "text_only":
        return [
            make_item(
                "copy_text_altered",
                "osint",
                f"تختلف الصورة عن نسختها الأقدم {when} في مناطق نصوص فقط (قد تكون كتابة أُضيفت أو غُيّرت).",
                urls=urls,
                strength=None if dated else "weak",
            )
        ]
    if status in {"no_difference", "overlay_only"} and dated:
        return [make_item("copy_unaltered", "osint", f"محتوى الصورة يطابق نسختها الأقدم {when} بعد المحاذاة.", urls=urls)]
    return []


def ai_score_reading(report: Mapping[str, Any]) -> Optional[str]:
    """How the AI-image score counts: ``above`` or ``below`` the calibrated threshold, or ``raw``.

    The score is not a probability: most real calibration photos score above 0.5. Only a score
    above the threshold is a sign of generation, so the pages show the score with this reading.
    """
    if report.get("ai_probability") is None:
        return None
    calibration = (report.get("ai_detection") or {}).get("calibration") or {}
    above = calibration.get("above_threshold")
    if not calibration.get("available") or above is None:
        return "raw"
    return "above" if above else "below"


def ai_score_text_ar(report: Mapping[str, Any]) -> str:
    """One Arabic sentence giving the score and what it means."""
    reading = ai_score_reading(report)
    if reading is None:
        return "لا تتوفر درجة لمصنّف الصور المولّدة."
    text = f"درجة مصنّف الصور المولّدة {float(report['ai_probability']):.0%}"
    if reading == "raw":
        return f"{text}، وهي درجة خام غير معايَرة وليست احتمالاً."
    threshold = f"{float(report['ai_detection']['calibration']['threshold']):.0%}"
    if reading == "above":
        return f"{text}، وهي فوق العتبة المعايَرة ({threshold})، فتُعدّ علامة توليد لا دليلاً قاطعاً."
    return (
        f"{text}، وهي دون العتبة المعايَرة ({threshold})، فلا تُعدّ علامة توليد. الدرجة ليست احتمالاً، "
        "وكونها دون العتبة لا يثبت أن الصورة حقيقية."
    )


def _forensics_items(report: Dict[str, Any]) -> List[EvidenceItem]:
    items: List[EvidenceItem] = []
    provenance = report.get("provenance") or {}
    if provenance.get("ai_generator_signatures") or provenance.get("digital_source_type"):
        names = "، ".join(provenance.get("ai_generator_signatures") or [str(provenance.get("digital_source_type"))])
        items.append(make_item("generator_signature", "forensics", f"في الملف علامات أداة توليد: {names}."))
    calibration = ((report.get("ai_detection") or {}).get("calibration")) or {}
    if calibration.get("available") and calibration.get("above_threshold"):
        items.append(
            make_item(
                "ai_score_above_threshold",
                "forensics",
                f"درجة مصنّف الصور المولّدة {report.get('ai_probability')} فوق العتبة المعايَرة {calibration.get('threshold'):.2f}.",
            )
        )
    exif = report.get("exif") or {}
    if exif and not exif.get("present"):
        items.append(make_item("missing_exif", "forensics", "البيانات الوصفية غائبة، وهذا معتاد في الصور المتداولة."))
    if exif.get("software"):
        items.append(make_item("editing_software", "forensics", f"مرّ الملف ببرنامج: {exif.get('software')}."))
    platform = report.get("platform") or {}
    if platform.get("recompressed"):
        items.append(
            make_item(
                "platform_recompression",
                "forensics",
                f"الملف يتسق مع إعادة ضغط من منصة تواصل ({platform.get('likely_platform_ar') or 'غير محددة'}).",
            )
        )
    return items


_STRENGTH_AR = {"strong": "قوي", "moderate": "متوسط", "weak": "ضعيف"}


def _apply_source_bias(item: EvidenceItem, citing: List[Dict[str, Any]]) -> EvidenceItem:
    """Downgrade one step when every citing source is rated Left or Right by AllSides.

    Center, Lean, Mixed and unrated sources change nothing: an unrated source is not assumed biased.
    """
    if not citing:
        return item
    ratings = [lookup_bias(s.get("url"), s.get("publisher")) for s in citing]
    if all(r is not None and float(r["bias_score"]) >= STRONG_BIAS for r in ratings):
        outlets = "، ".join(sorted({f"{r['outlet']} ({r['rating_ar']})" for r in ratings if r}))
        before = item.strength
        item.strength = DOWNGRADE[item.strength]
        item.bias_note_ar = (
            f"كل المصادر التي استند إليها هذا الدليل مصنّفة شديدة التحيز في AllSides ({outlets})، "
            f"فخُفّضت قوته من «{_STRENGTH_AR[before]}» إلى «{_STRENGTH_AR[item.strength]}»."
        )
    return item


def _claim_items(report: Dict[str, Any]) -> List[EvidenceItem]:
    items: List[EvidenceItem] = []
    for claim in report.get("claims") or []:
        sources = claim.get("sources") or []
        urls = [s.get("url", "") for s in sources if s.get("stance") in {"supports", "refutes"}]
        statement = str(claim.get("statement_ar") or "")
        if claim.get("status") == "refuted":
            by_factcheck = any(s.get("kind") == "fact_check" and s.get("stance") == "refutes" for s in sources)
            kind = "statement_refuted_factcheck" if by_factcheck else "statement_refuted_news"
            item = make_item(kind, "claim", f"العبارة «{statement}» تنفيها مصادر.", urls=urls)
            items.append(_apply_source_bias(item, [s for s in sources if s.get("stance") == "refutes"]))
        elif claim.get("status") == "supported":
            by_factcheck = any(s.get("kind") == "fact_check" and s.get("stance") == "supports" for s in sources)
            item = make_item("statement_supported", "claim", f"العبارة «{statement}» تؤيدها مصادر.", urls=urls,
                             strength="moderate" if by_factcheck else "weak")
            items.append(_apply_source_bias(item, [s for s in sources if s.get("stance") == "supports"]))
    for check in report.get("wikidata_checks") or []:
        if check.get("contradiction"):
            items.append(make_item("wikidata_contradiction", "claim", str(check.get("explanation_ar") or ""), urls=[check.get("url", "")]))
    return items


_EXTRACTORS = {
    "osint_report": _osint_items,
    "forensics_report": _forensics_items,
    "claim_report": _claim_items,
}


def extract_evidence(state: Dict[str, Any]) -> List[EvidenceItem]:
    """All evidence items from the completed agent reports, with stable ids E1, E2, ..."""
    items: List[EvidenceItem] = []
    for key, extractor in _EXTRACTORS.items():
        report = state.get(key) or {}
        if report.get("status") == "completed":
            items.extend(extractor(report))
    for index, item in enumerate(items, start=1):
        item.item_id = f"E{index}"
    return items
