"""Interface language for the Flask UI: Arabic (default, right-to-left) or English.

The language lives in a cookie. Templates write fixed text as ``t("عربي", "English")``. Labels
that the pipeline produces in Arabic from fixed dictionaries (verdict names, answers to the
three questions, risk axes, agent names, progress messages) are translated by ``tr``, which
builds its table from those same dictionaries keyed by their codes, so the two languages
cannot drift apart. Analysis content written by the models (the report, evidence statements,
the situation summary) stays in Arabic; the English pages say so.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, Mapping

from flask import request

LANGS = ("ar", "en")
DEFAULT_LANG = "ar"
COOKIE = "lang"


def current_lang() -> str:
    value = request.cookies.get(COOKIE, DEFAULT_LANG)
    return value if value in LANGS else DEFAULT_LANG


def t(ar: str, en: str) -> str:
    """The text in the current language."""
    return en if current_lang() == "en" else ar


# English for each Arabic dictionary, keyed by the same codes ------------------------------

VERDICT_EN = {
    "Authentic": "Authentic",
    "Out-of-Context": "Misleading (out of context)",
    "Digitally Manipulated": "Digitally manipulated",
    "AI-Generated": "AI-generated",
    "False Claim": "False claim",
    "Inconclusive": "Inconclusive",
}
QUESTION_TITLES_EN = {
    "text": "Is the text of the post true?",
    "image_synthetic": "Is the image AI-generated or edited?",
    "image_fits_post": "Does the image really belong to this post?",
}
ANSWER_EN = {
    "refuted": "Sources refute it",
    "old_story": "An old story re-shared as new",
    "supported": "Sources support it",
    "unverified": "No source confirms or refutes it",
    "ai": "Signs of AI generation",
    "edited": "Signs of pixel editing",
    "ai_and_edited": "Signs of both generation and editing",
    "no_sign": "No sign of generation or editing",
    "contradicted": "Evidence that it comes from another event or time",
    "consistent": "The available evidence fits the post",
    "unknown": "Not enough evidence to tell",
    "disputed": "The evidence conflicts",
    "not_checked": "Not checked (the check did not finish or did not apply)",
    "not_requested": "Image check not requested",
}
AXIS_EN = {
    "text": "Truth of the text",
    "image_synthetic": "Image generated or edited",
    "image_fits_post": "Image belongs to the post",
    "outlet_bias": "Publishing outlet's bias (AllSides)",
}
CLAIM_TYPE_EN = {
    "breaking_news": "Breaking news about a current event",
    "past_event_report": "Report on a past event",
    "missing_person_appeal": "Missing-person appeal",
    "wanted_or_crime_report": "Crime report or wanted notice",
    "memorial_or_obituary": "Obituary or memorial",
    "fundraising_appeal": "Fundraising or relief appeal",
    "historical_or_archival": "Historical or archival photo",
    "illustrative_or_symbolic": "Illustrative or symbolic image",
    "satire_or_opinion": "Satire or opinion",
    "advertisement": "Advertisement",
    "other": "Unclassified",
}
IMAGE_ROLE_SHORT_EN = {
    "documentary": "documentary",
    "identification": "identifying",
    "illustrative": "illustrative",
    "unclear": "of unclear role",
}
CHECK_NAMES_EN = {"forensics": "Image forensics", "osint": "Open-source tracing", "claim": "Truth of the text"}
AGENT_NAMES_EN = {"forensics": "Image forensics", "osint": "Open-source tracing", "claim": "Text verification"}
STRENGTH_EN = {"strong": "strong", "moderate": "moderate", "weak": "weak"}
SOURCE_EN = {"forensics": "forensics", "osint": "open sources", "osint_text": "story tracing", "claim": "text"}
STANCE_EN = {"supports": "Supports", "refutes": "Refutes", "unrelated": "Unrelated", "unclear": "Unclear"}
CLAIM_STATUS_EN = {
    "supported": "Supported by sources",
    "refuted": "Refuted by sources",
    "mixed": "Sources conflict",
    "unverified": "Not enough sources found",
    "not_checkable": "No checkable factual claim",
}
RATING_EN = {
    "center": "Center",
    "left-center": "Lean Left",
    "right-center": "Lean Right",
    "left": "Left",
    "right": "Right",
    "allsides": "Mixed (several sides)",
}
IMAGE_ROLES_EN = {
    "": "Decided by the situation analysis",
    "documentary": "Documentary: evidence of the event itself",
    "illustrative": "Illustrative or symbolic",
    "identification": "Identifying: a photo of a person or product",
}
DEMO_CASES_EN = {
    "demo-refinery-fire-2018": "A 2018 refinery fire shared as breaking news",
    "demo-ai-flood": "An AI-generated flood photo",
}
NODE_LABELS_EN = {
    "cache_lookup": "Cache",
    "context_node": "Situation analysis",
    "forensics_node": "Image check",
    "osint_node": "Open sources",
    "claim_node": "Truth of the text",
    "red_team_node": "Red team",
    "decision_node": "Evidence matrix",
    "report_node": "Writing the report",
}
NODE_DONE_EN = {
    "cache_lookup": "The image fingerprint was computed and looked up in the cache.",
    "context_node": "The post type and the checks it needs were decided.",
    "forensics_node": "Pixel, spectrum and AI-generation checks finished.",
    "osint_node": "The search for earlier copies of the image and their matching finished.",
    "claim_node": "The facts of the text were checked against fact-checks and news.",
    "red_team_node": "The red team challenged the evidence behind the leading verdict.",
    "decision_node": "The verdict was computed from the evidence matrix by fixed rules.",
    "report_node": "The Arabic report was written.",
}
OSINT_STEP_EN = {
    "osint_plan": "Open sources: Arabic and English search queries planned.",
    "osint_search_ar": "Open sources: Arabic web and news search finished.",
    "osint_search_en": "Open sources: English web and news search finished.",
    "osint_gdelt": "Open sources: GDELT news archive search finished.",
    "osint_image_text": "Open sources: text in the image was read and searched.",
    "osint_factcheck": "Open sources: search for published fact-checks of the image finished.",
    "osint_link_origin": "Open sources: the post link's first appearance in the archive was found.",
    "osint_image_merge": "Open sources: candidate images were matched with the post's image and dated.",
    "osint_text_merge": "Open sources: reports telling the same story were collected and dated.",
}
EXTRA_EN = {
    "القضية محفوظة مسبقاً؛ تُعرض النتيجة المخزنة دون أي استدعاء خارجي.": "This case is already saved; the stored result is shown without any external call.",
    "انتهى تتبع الخبر: أقدم ظهور له، ومن نشره، ومتى ظهر رابطه أول مرة.": "Story tracing finished: its first appearance, who published it and when its link first appeared.",
    "بُحث بالصورة نفسها في Google Lens.": "The image itself was searched with Google Lens.",
    "نُشرت نسخة من الصورة برابط مؤقت بموافقتك، وبُحث بها في Google Lens.": "With your consent a copy of the image was published on a temporary link and searched with Google Lens.",
    "حُذفت النسخة من الرابط المؤقت، وتأكّد النظام من ذلك.": "The copy was deleted from the temporary link, and the system confirmed it.",
    "يحذف موقع الاستضافة النسخة تلقائياً بعد نحو دقيقة من نشرها، ولم يتأكّد النظام من الحذف بعد.": "The host deletes the copy automatically about a minute after publication; the system has not confirmed the deletion yet.",
    "الصورة مرفوعة من الجهاز ولم يوافق المستخدم على نشرها مؤقتاً، فلم يُجرَ بحث عكسي آلي بها.": "The image was uploaded and the user did not agree to publish it temporarily, so no automatic reverse search was run.",
    "لم يُضبط مفتاح Serper، فلم يُجرَ بحث عكسي آلي بالصورة.": "No Serper key is set, so no automatic reverse image search was run.",
    "عُثر على تحقيق منشور للصورة نفسها، فلم يُستهلك رصيد البحث العكسي.": "A published fact-check of the same image was found, so no reverse-search credit was spent.",
    "لم يُطلب فحص الصورة، فتُحقق من النص وحده.": "The image check was not requested, so only the text was verified.",
    "التحليل الحي يحتاج رمز الوصول.": "Live analysis needs the access code.",
    "اختر صورة بصيغة JPG أو PNG أو WEBP.": "Choose a JPG, PNG or WEBP image.",
    "اكتب نص المنشور مع الصورة.": "Write the text of the post with the image.",
    "أدخل رابط المنشور.": "Enter the post's link.",
    "غير مصنّفة": "unrated",
    "تتبّع الخبر": "story tracing",
    "القصة نفسها": "same story",
    "قصة مختلفة ⚠️": "different story ⚠️",
    "غير واضح": "Unclear",
}


@lru_cache(maxsize=1)
def _table() -> Dict[str, str]:
    """Arabic label -> English label, built from the pipeline's own dictionaries."""
    from agents.claim_agent import STATUS_AR as CLAIM_STATUS_AR
    from agents.context_agent import AGENT_NAME_AR, CLAIM_TYPE_AR
    from agents.decision import ANSWER_AR, QUESTION_TITLES_AR
    from core.media_bias import RATINGS
    from core.risk import AXES
    from core.state import VERDICT_DISPLAY_AR
    from exporter.pdf_generator import CHECK_NAMES_AR, COMPARISON_STATUS_AR, IMAGE_ROLE_SHORT_AR, SOURCE_AR, STANCE_AR, STRENGTH_AR
    from web import jobs
    from web.app import IMAGE_ROLES

    table: Dict[str, str] = {}

    def pair(arabic: Mapping[str, str], english: Mapping[str, str]) -> None:
        for code, text in arabic.items():
            if code in english:
                table[text] = english[code]

    pair({v.value: label for v, label in VERDICT_DISPLAY_AR.items()}, VERDICT_EN)
    pair(QUESTION_TITLES_AR, QUESTION_TITLES_EN)
    pair(ANSWER_AR, ANSWER_EN)
    pair({name: title for name, _, title in AXES}, AXIS_EN)
    pair(CLAIM_TYPE_AR, CLAIM_TYPE_EN)
    pair(IMAGE_ROLE_SHORT_AR, IMAGE_ROLE_SHORT_EN)
    pair(CHECK_NAMES_AR, CHECK_NAMES_EN)
    pair(AGENT_NAME_AR, AGENT_NAMES_EN)
    pair(STRENGTH_AR, STRENGTH_EN)
    pair(SOURCE_AR, SOURCE_EN)
    pair(STANCE_AR, STANCE_EN)
    pair(CLAIM_STATUS_AR, CLAIM_STATUS_EN)
    pair({code: label for code, (_, label, _) in RATINGS.items()}, RATING_EN)
    pair(IMAGE_ROLES, IMAGE_ROLES_EN)
    pair(jobs.DEMO_CASES, DEMO_CASES_EN)
    pair(jobs.NODE_LABELS, NODE_LABELS_EN)
    pair(jobs.NODE_DONE_MESSAGES, NODE_DONE_EN)
    pair(jobs.OSINT_STEP_MESSAGES, OSINT_STEP_EN)
    pair(COMPARISON_STATUS_AR, COMPARISON_STATUS_EN)
    table.update(EXTRA_EN)
    return table


COMPARISON_STATUS_EN = {
    "altered": "Content differs in a region",
    "text_only": "Only text differs",
    "overlay_only": "Only the edges differ (logo or bar)",
    "no_difference": "No difference in content",
    "too_different": "Not comparable (most of the image differs)",
    "alignment_failed": "Could not be aligned",
    "too_small": "The older copy is too small",
    "no_copy": "No older copy found",
    "copies_disagree": "The published copies disagree",
    "failed": "The comparison failed",
}


PREFIX_EN = {
    "تعذّر قراءة المدخل: ": "Could not read the input: ",
    "توقف التحقيق بسبب خطأ تقني: ": "The investigation stopped on a technical error: ",
}
EXTRA_EN.update({
    "القضية المحفوظة غير موجودة.": "The saved case does not exist.",
    "الصورة أكبر من 25 ميغابايت.": "The image is larger than 25 MB.",
})
_LOGIN_WALL = re.compile(r"^تعذّر جلب المنشور من (?P<host>\S+): ")
_TEXT_ONLY_AR = " (النص فقط)"
_LABELLED = re.compile(r"^(?P<head>[^:]{1,80}): (?P<tail>.+)$")


def translate(text: str, lang: str) -> str:
    """English for a fixed Arabic label; other text (model output, names) is returned unchanged."""
    if lang != "en" or not text:
        return text
    table = _table()
    if text in table:
        return table[text]
    if text.endswith(_TEXT_ONLY_AR) and text[: -len(_TEXT_ONLY_AR)] in table:
        return table[text[: -len(_TEXT_ONLY_AR)]] + " (text only)"
    for prefix, english in PREFIX_EN.items():
        if text.startswith(prefix):
            return english + text[len(prefix):]
    walled = _LOGIN_WALL.match(text)
    if walled:
        return (
            f"Could not fetch the post from {walled.group('host')}: the platform asks for a login or the post "
            "is not public. Save the image from your browser, then choose “Upload an image” and paste the post's text."
        )
    labelled = _LABELLED.match(text)  # "BBC News: وسط" -> "BBC News: Center"
    if labelled and labelled.group("tail") in table:
        return f"{labelled.group('head')}: {table[labelled.group('tail')]}"
    return text


def tr(text: object) -> str:
    return translate(str(text or ""), current_lang())
