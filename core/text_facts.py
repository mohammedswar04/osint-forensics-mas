"""Facts-only reading of a post's text.

Posts mix facts (who, what, where, when, numbers) with filler meant to grab attention:
"عاجل", "شاهد قبل الحذف", emojis, hashtags, "انشر تؤجر", repeated exclamation marks. Those words
skew web searches and the language model's reading, so every agent reads the facts only.

Two layers:

1. :func:`clean_text` is deterministic: it strips links, mentions, emojis, filler phrases from a
   fixed list and decorative punctuation, and keeps names, numbers and dates.
2. The situation analysis (``agents.context_agent``) asks the model to restate the cleaned text
   as short neutral facts (``case_context["facts_ar"]``). :func:`post_facts_text` returns those
   facts, or the cleaned text when there is no situation analysis.

The original text is never changed: it stays in ``claim_text`` for the cache key and the report.
"""

from __future__ import annotations

import re
from typing import Any, List, Mapping

# Filler and clickbait phrases, matched as whole words. Longer phrases first so that
# "شاهد بالفيديو" goes before "شاهد". "شاهد" alone is removed only at the start of a sentence,
# since "شاهد عيان" (eyewitness) carries meaning.
FILLER_PHRASES_AR: tuple[str, ...] = (
    "انشر تؤجر",
    "انشرها تؤجر",
    "شاهد قبل الحذف",
    "قبل الحذف",
    "شاهد بالفيديو",
    "شاهد الفيديو",
    "بالفيديو",
    "بالصور",
    "لن تصدق",
    "لن تصدقوا",
    "لا يفوتك",
    "خبر عاجل",
    "عاجل جدا",
    "عاجل",
    "حصري",
    "صادم",
    "صادمة",
    "فضيحة",
    "انتشر كالنار في الهشيم",
    "يا جماعة",
    "شاركها",
    "انشر",
    "انشروا",
    "سبحان الله",
    "لا حول ولا قوة إلا بالله",
)
FILLER_PHRASES_EN: tuple[str, ...] = (
    "breaking news",
    "breaking",
    "just in",
    "must watch",
    "watch before it's deleted",
    "shocking",
    "you won't believe",
    "share this",
    "share before",
    "viral",
    "exclusive",
    "omg",
)
_SENTENCE_START_ONLY_AR = ("شاهد", "شاهدوا", "اسمع", "تابع")

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<!\w)@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
# Emoji and pictographs, dingbats, variation selectors, zero-width joiners.
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F900-\U0001F9FF\U00002B00-\U00002BFF"
    "\U0000FE0F\U0000200D\U000020E3\U00002190-\U000021FF\U00002300-\U000023FF]+"
)
_TATWEEL_RE = re.compile("ـ+")
_REPEATED_PUNCT_RE = re.compile(r"([!؟?.،,…])\1+")
_DECORATION_RE = re.compile(r"[\"«»“”*_~|•▪►◄★☆]+")
_SPACE_RE = re.compile(r"[ \t]+")


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    # Arabic has no \b word boundary that respects attached letters; use explicit boundaries.
    return re.compile(rf"(?<![\w]){re.escape(phrase)}(?![\w])", re.IGNORECASE)


_FILLER_PATTERNS = [_phrase_pattern(p) for p in (*FILLER_PHRASES_AR, *FILLER_PHRASES_EN)]
_START_PATTERNS = [re.compile(rf"(^|[\n.!؟?:]\s*){re.escape(w)}(?![\w])(?!\s*عيان)\s*:?") for w in _SENTENCE_START_ONLY_AR]


def clean_text(text: str) -> str:
    """Remove filler, links, emojis and decoration; keep the facts' words, numbers and dates."""
    if not text:
        return ""
    value = _URL_RE.sub(" ", text)
    value = _MENTION_RE.sub(" ", value)
    # A hashtag can carry a fact (#غزة); keep its words, then drop it if it was filler.
    value = _HASHTAG_RE.sub(lambda m: " " + m.group(1).replace("_", " ") + " ", value)
    value = _EMOJI_RE.sub(" ", value)
    value = _TATWEEL_RE.sub("", value)
    for pattern in _FILLER_PATTERNS:
        value = pattern.sub(" ", value)
    for pattern in _START_PATTERNS:
        value = pattern.sub(r"\1", value)
    value = _DECORATION_RE.sub(" ", value)
    value = _REPEATED_PUNCT_RE.sub(r"\1", value)
    lines = []
    for line in value.splitlines():
        line = _SPACE_RE.sub(" ", line).lstrip(" :-–—،,!؟?.").rstrip(" :-–—،,")
        if re.search(r"\w", line):
            lines.append(line)
    return "\n".join(lines)


def post_facts(state: Mapping[str, Any]) -> List[str]:
    """The post's facts: the situation analysis's list, else the cleaned text as one item."""
    context = state.get("case_context") or {}
    facts = [str(f).strip() for f in context.get("facts_ar") or [] if str(f).strip()]
    if facts:
        return facts
    text = str(state.get("claim_text") or "")
    description = str((state.get("source_metadata") or {}).get("description") or "")
    if description and description not in text:
        text = f"{text}\n{description}"
    cleaned = clean_text(text)
    return [cleaned] if cleaned else []


def post_facts_text(state: Mapping[str, Any]) -> str:
    """The facts as one block of text, for prompts and search planning."""
    return "\n".join(f"- {fact}" for fact in post_facts(state))
