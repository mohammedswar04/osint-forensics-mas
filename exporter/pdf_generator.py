"""Arabic RTL report export: one view-model, rendered to PDF by WeasyPrint.

:func:`build_report_context` turns an ``InvestigationState`` into the template variables.
It reads both report layouts in use: the Phase 2 agents (``earliest_date``, ``ai_detection``)
and the seeded Phase 1 demo cases (``earliest_appearance``, ``ai_classifier``). The Flask
result page uses the same view-model, so the UI and the PDF never disagree.

When WeasyPrint's system libraries (Pango/GTK) are missing, :func:`generate_pdf_report`
returns a self-contained UTF-8 HTML report instead of raising, so the download button keeps
working during a live demo. Callers can tell the two apart with :func:`is_pdf`.
"""

from __future__ import annotations

import base64
import logging
import re
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import quote

from jinja2 import Environment, FileSystemLoader, select_autoescape
from PIL import Image, ImageOps

from core.evidence import ai_score_reading, ai_score_text_ar
from core.state import VERDICT_DISPLAY_AR, InvestigationState, Verdict

logger = logging.getLogger(__name__)

EXPORTER_DIR = Path(__file__).resolve().parent
TEMPLATE_NAME = "report_template.html"
FONTS_DIR = EXPORTER_DIR / "fonts"
FONT_FILES = {
    "amiri_regular": "Amiri-Regular.ttf",
    "amiri_bold": "Amiri-Bold.ttf",
    "cairo": "Cairo-Variable.ttf",
}
EMBED_MAX_SIDE = 1400
EMBED_JPEG_QUALITY = 85

VERDICT_TONES: Dict[str, str] = {
    Verdict.AUTHENTIC.value: "green",
    Verdict.OUT_OF_CONTEXT.value: "amber",
    Verdict.INCONCLUSIVE.value: "amber",
    Verdict.DIGITALLY_MANIPULATED.value: "red",
    Verdict.AI_GENERATED.value: "red",
    Verdict.FALSE_CLAIM.value: "red",
}
STRENGTH_AR = {"weak": "ضعيف", "moderate": "متوسط", "strong": "قوي"}


# Small helpers ---------------------------------------------------------------------------


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _pct(value: Any) -> Optional[int]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return int(round(min(max(number, 0.0), 1.0) * 100))


def _safe_url(value: Any) -> Optional[str]:
    """Only http(s) links reach the template; anything else (javascript:, data:) is dropped."""
    text = str(value or "").strip()
    return text if text.lower().startswith(("http://", "https://")) else None


def _date_text(value: Any) -> Optional[str]:
    text = str(value or "").strip()
    return text[:10] if text else None


def verdict_label_ar(category: str) -> str:
    try:
        return VERDICT_DISPLAY_AR[Verdict(category)]
    except ValueError:
        return category or "غير محدد"


def _image_to_base64_uri(path: Optional[str]) -> Optional[str]:
    """Downscaled JPEG data URI for a local image, or ``None`` when it is missing/unreadable."""
    if not path:
        return None
    image_path = Path(path)
    if not image_path.is_file():
        return None
    try:
        with Image.open(image_path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((EMBED_MAX_SIDE, EMBED_MAX_SIDE))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=EMBED_JPEG_QUALITY)
    except Exception as exc:
        logger.warning("Could not embed image %s: %s", image_path, exc)
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _font_sources(embed: bool) -> Dict[str, Optional[str]]:
    """file:// URIs for WeasyPrint, or data URIs for a standalone HTML file."""
    sources: Dict[str, Optional[str]] = {}
    for key, filename in FONT_FILES.items():
        path = FONTS_DIR / filename
        if not path.is_file():
            sources[key] = None
        elif embed:
            sources[key] = "data:font/ttf;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        else:
            sources[key] = path.as_uri()
    return sources


# View-model ------------------------------------------------------------------------------


# Runs stored before 2026-12-18 call the classifier score a probability in their summary.
_OLD_AI_SENTENCE = re.compile(r"^احتمال التوليد بالذكاء الاصطناعي المقدّر: \d+% \(تقدير احتمالي\)\.")


def _forensics_context(report: Mapping[str, Any]) -> Dict[str, Any]:
    spectral = _as_dict(report.get("spectral")) or _as_dict(report.get("fft"))
    detection = _as_dict(report.get("ai_detection"))
    classifier = _as_dict(report.get("ai_classifier"))
    provenance = _as_dict(report.get("provenance"))
    legacy_c2pa = _as_dict(report.get("c2pa"))
    exif = _as_dict(report.get("exif"))

    ai_probability = report.get("ai_probability", classifier.get("ai_probability"))

    scored = {**report, "ai_probability": ai_probability}
    summary = str(report.get("summary") or report.get("summary_ar") or "")

    exif_rows: List[Dict[str, str]] = []
    for anomaly in exif.get("anomalies") or []:
        anomaly = _as_dict(anomaly)
        exif_rows.append(
            {
                "field": str(anomaly.get("field", "")),
                "finding": str(anomaly.get("finding_ar", "")),
                "note": str(anomaly.get("note_ar", "")),
                "strength_ar": STRENGTH_AR.get(str(anomaly.get("strength")), str(anomaly.get("strength", ""))),
            }
        )
    if not exif_rows and exif.get("interpretation_ar"):
        exif_rows.append(
            {
                "field": "EXIF",
                "finding": "البيانات الوصفية موجودة." if exif.get("present") else "البيانات الوصفية غائبة.",
                "note": str(exif["interpretation_ar"]),
                "strength_ar": STRENGTH_AR["weak"],
            }
        )

    return {
        "status": report.get("status", "missing"),
        "reason": report.get("reason"),
        "skip_reason": report.get("reason_ar") if report.get("status") == "skipped" else None,
        "ai_score_pct": _pct(ai_probability),
        "ai_reading": ai_score_reading(scored),
        # A generator signature is a sign whatever the classifier says.
        "ai_sign": ai_score_reading(scored) == "above"
        or bool(provenance.get("ai_generator_signatures") or provenance.get("digital_source_type")),
        "ai_threshold_pct": _pct(_as_dict(detection.get("calibration")).get("threshold")),
        "method": detection.get("method") or classifier.get("model"),
        "vit_available": detection.get("vit_available"),
        "calibration_note": _as_dict(detection.get("calibration")).get("note_ar"),
        "spectral_note": spectral.get("interpretation_ar"),
        "spectral": spectral,
        "c2pa_present": bool(provenance.get("c2pa_present", legacy_c2pa.get("present", False))),
        "c2pa_note": provenance.get("c2pa_note_ar") or legacy_c2pa.get("interpretation_ar"),
        "signatures": list(provenance.get("ai_generator_signatures") or []),
        "exif_rows": exif_rows,
        "summary": _OLD_AI_SENTENCE.sub(lambda _: ai_score_text_ar(scored), summary),
        "limitations": report.get("limitations_ar"),
    }


COMPARISON_STATUS_AR = {
    "altered": "تختلف في منطقة من المحتوى",
    "text_only": "تختلف في نصوص فقط",
    "overlay_only": "الفرق في الحواف فقط (شعار أو شريط)",
    "no_difference": "لا فرق في المحتوى",
    "too_different": "لا تصلح للمقارنة (تختلف أغلب الصورة)",
    "alignment_failed": "تعذّرت المحاذاة",
    "too_small": "النسخة الأقدم صغيرة جداً",
    "no_copy": "لم يُعثر على نسخة أقدم",
    "copies_disagree": "النسخ المنشورة مختلفة فيما بينها",
    "failed": "تعذّرت المقارنة",
}


def _comparison_context(comparison: Mapping[str, Any]) -> Dict[str, Any]:
    """The region comparison with an older copy (replaces the ELA view)."""
    status = str(comparison.get("status") or "")
    regions = [_as_dict(r) for r in comparison.get("regions") or []]
    return {
        "status": status,
        "status_ar": COMPARISON_STATUS_AR.get(status, ""),
        "summary": comparison.get("summary_ar"),
        "content_regions": sum(1 for r in regions if r.get("kind") == "content"),
        "regions": len(regions),
        "copy_url": _safe_url(comparison.get("copy_page_url")),
        "copy_date": _date_text(comparison.get("copy_date")),
        "dated_before": bool(comparison.get("copy_dated_before_post")),
    }


def _osint_context(report: Mapping[str, Any]) -> Dict[str, Any]:
    sources: List[Dict[str, Any]] = []
    for match in report.get("confirmed_matches") or []:
        match = _as_dict(match)
        url = _safe_url(match.get("page_url") or match.get("url"))
        if not url:
            continue
        wayback = match.get("wayback_first_capture")
        wayback_url = _safe_url(_as_dict(wayback).get("snapshot_url") if isinstance(wayback, dict) else wayback)
        sources.append(
            {
                "title": match.get("title"),
                "url": url,
                "date": _date_text(match.get("earliest_date") or match.get("first_seen")),
                "wayback_url": wayback_url,
                "distance": match.get("phash_distance"),
                "story_ar": {"same_story": "القصة نفسها", "different_story": "قصة مختلفة ⚠️"}.get(
                    str(match.get("story")), "غير محدد"
                ),
                "story_reason": match.get("story_reason_ar") or "",
            }
        )
    search_matches = []
    for item in report.get("search_matches") or []:
        item = _as_dict(item)
        url = _safe_url(item.get("url"))
        if url:
            search_matches.append({"title": item.get("title"), "url": url, "date": _date_text(item.get("date")),
                                   "snippet": item.get("snippet"), "kind": item.get("kind")})

    recycled = report.get("is_recycled")
    if recycled is True:
        label = "نعم، صورة معاد تدويرها"
    elif recycled is False:
        label = "من الحدث نفسه، قبل أيام قليلة" if report.get("same_event_earlier") else "لا يسبق الحدث"
    else:
        label = "غير معروف"
    return {
        "status": report.get("status", "missing"),
        "reason": report.get("reason"),
        "skip_reason": report.get("reason_ar") if report.get("status") == "skipped" else None,
        "earliest_date": _date_text(report.get("earliest_date") or report.get("earliest_appearance")),
        "is_recycled": recycled,
        "recycled_label_ar": label,
        "claimed_date": _date_text(report.get("claimed_event_date")),
        "sources": sources,
        "search_matches": search_matches,
        "source_capture": _as_dict(report.get("source_url_first_capture")),
        "reverse_search": _as_dict(report.get("reverse_search")),
        "reverse_search_ar": _reverse_search_text(_as_dict(report.get("reverse_search"))),
        "summary": report.get("summary") or report.get("summary_ar"),
        "limitations": report.get("limitations_ar"),
        "mode": report.get("mode") or "image",
        "story": _story_context(report) if report.get("mode") == "text" else None,
    }


REVERSE_DONE_AR = "بُحث بالصورة نفسها في Google Lens."
REVERSE_SHARED_AR = "نُشرت نسخة من الصورة برابط مؤقت بموافقتك، وبُحث بها في Google Lens."
LINK_REMOVED_AR = "حُذفت النسخة من الرابط المؤقت، وتأكّد النظام من ذلك."
LINK_PENDING_AR = "يحذف موقع الاستضافة النسخة تلقائياً بعد نحو دقيقة من نشرها، ولم يتأكّد النظام من الحذف بعد."


def _reverse_search_text(reverse: Mapping[str, Any]) -> List[str]:
    """Fixed sentences on the reverse search and what became of a temporarily published image."""
    lines: List[str] = []
    shared = bool(reverse.get("temporary_link"))
    if reverse.get("status") == "completed":
        lines.append(REVERSE_SHARED_AR if shared else REVERSE_DONE_AR)
    elif reverse.get("reason_ar"):
        lines.append(str(reverse["reason_ar"]))
    if shared:
        lines.append(LINK_REMOVED_AR if reverse.get("link_removed") is True else LINK_PENDING_AR)
    return lines


def _story_context(report: Mapping[str, Any]) -> Dict[str, Any]:
    """OSINT on the text: same-story reports, coverage with outlet bias, the post link's origin."""
    def entry(r: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        url = _safe_url(r.get("url"))
        if not url:
            return None
        bias = _as_dict(r.get("bias"))
        return {
            "title": r.get("title") or url,
            "url": url,
            "outlet": r.get("outlet") or "",
            "date": _date_text(r.get("date")),
            "bias_ar": bias.get("rating_ar") if bias.get("rated") else "غير مصنّفة",
            "owner": _as_dict(r.get("owner")),
        }

    reports = [e for e in (entry(_as_dict(r)) for r in report.get("same_story_reports") or []) if e]
    earliest = _as_dict(report.get("earliest_report"))
    coverage = _as_dict(report.get("coverage"))
    link = _as_dict(report.get("link_origin"))
    wayback = _as_dict(link.get("wayback_first_capture"))
    return {
        "reports": reports,
        "earliest_date": _date_text(earliest.get("date")),
        "earliest_outlet": earliest.get("outlet") or "",
        "earlier_count": len(report.get("earlier_reports") or []),
        "coverage_count": int(coverage.get("count") or 0),
        "coverage_window": int(coverage.get("window_days") or 7),
        "merged_same_owner": [str(m) for m in coverage.get("merged_same_owner") or []],
        "link_present": bool(link.get("present")),
        "link_first_seen": _date_text(link.get("first_seen")),
        "link_wayback_url": _safe_url(wayback.get("snapshot_url")),
        "link_earlier": bool(link.get("earlier")),
        "compared_to": _date_text(report.get("compared_to")),
    }


REVERSE_SEARCH_ENGINES: Tuple[Tuple[str, str, str], ...] = (
    # (name, search-by-URL template, upload page)
    ("Google Lens", "https://lens.google.com/uploadbyurl?url={url}", "https://lens.google.com/"),
    ("Yandex", "https://yandex.com/images/search?rpt=imageview&url={url}", "https://yandex.com/images/"),
    ("TinEye", "https://tineye.com/search?url={url}", "https://tineye.com/"),
    ("Bing", "https://www.bing.com/images/search?view=detailv2&iss=sbi&q=imgurl:{url}", "https://www.bing.com/visualsearch"),
)


def reverse_search_links(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Manual reverse image search links: by URL when the image has a public one, else upload pages."""
    image_url = _safe_url(_as_dict(state.get("source_metadata")).get("downloaded_image_url"))
    links = [
        {"name": name, "url": by_url.format(url=quote(image_url, safe="")) if image_url else upload}
        for name, by_url, upload in REVERSE_SEARCH_ENGINES
    ]
    return {"by_url": bool(image_url), "links": links}


CHECK_NAMES_AR = {
    "forensics": "التحليل الجنائي للصورة",
    "osint": "التتبع في المصادر المفتوحة",
    "claim": "صحة النص",
}
CLAIM_TONES = {"supported": "ok", "refuted": "bad", "mixed": "warn", "unverified": "muted", "not_checkable": "muted"}
STANCE_AR = {"supports": "يؤيد", "refutes": "ينفي", "unrelated": "غير متصل", "unclear": "غير واضح"}


def _claim_context(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Textual claim verification for the UI tab and the report section."""
    status = str(report.get("status") or "missing")
    overall = str(report.get("overall") or "unverified")
    claims = []
    for item in report.get("claims") or []:
        item = _as_dict(item)
        item_status = str(item.get("status") or "unverified")
        claims.append(
            {
                "statement": str(item.get("statement_ar") or ""),
                "status": item_status,
                "status_ar": str(item.get("status_ar") or item_status),
                "tone": CLAIM_TONES.get(item_status, "muted"),
                "confidence_pct": _pct(item.get("confidence")),
                "explanation": str(item.get("explanation_ar") or ""),
                "sources": [
                    {
                        "url": _safe_url(_as_dict(s).get("url")),
                        "title": str(_as_dict(s).get("title") or _as_dict(s).get("url") or ""),
                        "publisher": str(_as_dict(s).get("publisher") or ""),
                        "is_fact_check": _as_dict(s).get("kind") == "fact_check",
                        "rating": str(_as_dict(s).get("rating") or ""),
                        "stance_ar": STANCE_AR.get(str(_as_dict(s).get("stance")), "غير واضح"),
                        "note": str(_as_dict(s).get("note_ar") or ""),
                    }
                    for s in item.get("sources") or []
                    if _safe_url(_as_dict(s).get("url"))
                ],
            }
        )
    return {
        "status": status,
        "reason": report.get("reason"),
        "skip_reason": report.get("reason_ar") if status == "skipped" else None,
        "overall": overall,
        "overall_ar": str(report.get("overall_ar") or overall),
        "tone": CLAIM_TONES.get(overall, "muted"),
        "refuted_by_fact_check": bool(report.get("refuted_by_fact_check")),
        "claims": claims,
        "summary": report.get("summary"),
        "limitations": report.get("limitations_ar"),
    }
IMAGE_ROLE_SHORT_AR = {
    "documentary": "توثيقية",
    "identification": "تعريفية",
    "illustrative": "توضيحية",
    "unclear": "دورها غير واضح",
}


def _context_view(context: Mapping[str, Any]) -> Dict[str, Any]:
    """Situation analysis for the UI card and the report section."""
    if not context:
        return {"present": False}
    checks = _as_dict(context.get("checks"))
    return {
        "present": True,
        "status": context.get("status", "completed"),
        "claim_type_ar": context.get("claim_type_ar") or context.get("claim_type") or "غير مصنّف",
        "image_role_ar": context.get("image_role_ar") or "",
        "image_role_short_ar": IMAGE_ROLE_SHORT_AR.get(str(context.get("image_role")), "دورها غير واضح"),
        "image_subject": context.get("image_subject_ar") or "",
        "time_sensitive": bool(context.get("time_sensitive", True)),
        "harm_high": context.get("false_positive_harm") == "high",
        "asserted_date": context.get("asserted_date"),
        "asserted_place": context.get("asserted_place"),
        "key_questions": [str(q) for q in context.get("key_questions_ar") or []],
        "expectations": [str(e) for e in context.get("expectations_ar") or []],
        "summary": context.get("summary_ar") or "",
        "facts": [str(f) for f in context.get("facts_ar") or [] if str(f).strip()],
        "uncertain": bool(context.get("classification_uncertain")),
        "user_override": bool(context.get("user_override")),
        "checks": [
            {
                "name_ar": CHECK_NAMES_AR[name],
                "run": bool(_as_dict(checks.get(name)).get("run", True)),
                "reason": str(_as_dict(checks.get(name)).get("reason_ar") or ""),
                "interpretation": str(_as_dict(checks.get(name)).get("interpretation_ar") or ""),
            }
            for name in CHECK_NAMES_AR
        ],
    }


STRENGTH_AR = {"strong": "قوي", "moderate": "متوسط", "weak": "ضعيف"}
STANCE_SYMBOLS = {"+": "✔", "-": "✘", "0": "·"}
SOURCE_AR = {"forensics": "جنائي", "osint": "مصادر مفتوحة", "osint_text": "تتبّع الخبر", "claim": "نص"}
MATRIX_HYPOTHESES = (
    Verdict.AUTHENTIC.value,
    Verdict.OUT_OF_CONTEXT.value,
    Verdict.DIGITALLY_MANIPULATED.value,
    Verdict.AI_GENERATED.value,
    Verdict.FALSE_CLAIM.value,
)
# Tone of each answer to the three questions (agents.decision.three_questions).
QUESTION_TONES: Dict[str, str] = {
    "refuted": "red",
    "ai": "red",
    "edited": "red",
    "ai_and_edited": "red",
    "contradicted": "red",
    "supported": "green",
    "no_sign": "green",
    "consistent": "green",
}


def _risk_context(decision: Mapping[str, Any]) -> Dict[str, Any]:
    """The fixed risk formula's breakdown (core.risk) for the UI and the PDF."""
    breakdown = _as_dict(decision.get("risk_breakdown"))
    rows = []
    for raw in breakdown.get("axes") or []:
        row = _as_dict(raw)
        included = bool(row.get("included"))
        rows.append(
            {
                "title": str(row.get("title_ar") or ""),
                "weight_pct": round(100 * float(row.get("weight") or 0)),
                "effective_pct": round(100 * float(row.get("effective_weight") or 0)),
                "score": f"{float(row['score']):.2f}" if included and row.get("score") is not None else "—",
                "contribution": f"{float(row.get('contribution') or 0):.1f}" if included else "مستبعد",
                "basis": str(row.get("basis_ar") or ""),
                "included": included,
            }
        )
    return {"present": bool(rows), "rows": rows, "total": breakdown.get("risk_score")}


def _questions_context(decision: Mapping[str, Any]) -> List[Dict[str, str]]:
    """The three questions about the post (text, image synthetic, image fits), for UI and PDF."""
    rows = []
    for raw in _as_dict(decision.get("questions")).values():
        q = _as_dict(raw)
        ids = [str(i) for i in q.get("item_ids") or []]
        strength = STRENGTH_AR.get(str(q.get("strength")), "")
        rows.append(
            {
                "title": str(q.get("title_ar") or ""),
                "answer": str(q.get("answer_ar") or ""),
                "tone": QUESTION_TONES.get(str(q.get("answer")), "amber"),
                "basis": f"أقوى دليل: {strength} — {'، '.join(ids)}" if ids else "",
            }
        )
    return rows


def _matrix_context(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Evidence matrix, red-team outcomes and rule decision for the UI and the PDF."""
    decision = _as_dict(state.get("decision"))
    challenges = [_as_dict(c) for c in state.get("red_team_challenges") or []]
    rows = []
    for raw in state.get("evidence_items") or []:
        item = _as_dict(raw)
        stance = _as_dict(item.get("stance"))
        rows.append(
            {
                "id": str(item.get("item_id") or ""),
                "statement": str(item.get("statement_ar") or ""),
                "source_ar": SOURCE_AR.get(str(item.get("source")), str(item.get("source") or "")),
                "strength": str(item.get("strength") or "weak"),
                "strength_ar": STRENGTH_AR.get(str(item.get("strength")), "ضعيف"),
                "stances": [STANCE_SYMBOLS.get(str(stance.get(h)), "·") for h in MATRIX_HYPOTHESES],
                "downgraded_by": str(item.get("downgraded_by") or ""),
                "bias_note": str(item.get("bias_note_ar") or ""),
                "challenge": str(item.get("challenge_ar") or ""),
                "urls": [u for u in (_safe_url(x) for x in item.get("urls") or []) if u],
            }
        )
    scores = _as_dict(decision.get("inconsistency"))
    before = str(decision.get("verdict_before_red_team") or "")
    return {
        "present": bool(rows) or bool(decision),
        "questions": _questions_context(decision),
        "risk": _risk_context(decision),
        "source_bias": _as_dict(decision.get("source_bias")),
        "source_owner": _as_dict(decision.get("source_owner")),
        "hypotheses_ar": [verdict_label_ar(h) for h in MATRIX_HYPOTHESES],
        "rows": rows,
        "scores": [scores.get(h, 0) for h in MATRIX_HYPOTHESES],
        "reason": str(decision.get("reason_ar") or ""),
        "before_red_team": before,
        "before_red_team_ar": verdict_label_ar(before) if before else "",
        "challenges": [
            {
                "item_id": str(c.get("item_id") or ""),
                "alternative": str(c.get("alternative_ar") or ""),
                "accepted": bool(c.get("accepted")),
                "grounded_in": str(c.get("grounded_in") or ""),
            }
            for c in challenges
        ],
    }


def build_report_context(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Template/UI view-model for one investigation. Pure apart from reading image files."""
    final = _as_dict(state.get("final_verdict"))
    category = str(final.get("category") or Verdict.INCONCLUSIVE.value)
    report_text = str(final.get("detailed_arabic_report") or "لم يصدر تقرير نهائي.")
    matrix = _matrix_context(state)
    initial = matrix["before_red_team"]
    input_type = state.get("input_type")
    image_checked = bool(state.get("image_check", True))

    return {
        "case": {
            "id": str(state.get("case_id") or "—"),
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "input_type": input_type,
            "input_type_ar": "رابط منشور" if input_type == "url" else "رفع صورة",
            "source_url": _safe_url(state.get("source_url")),
            "phash": state.get("image_phash"),
            "language_ar": "العربية" if state.get("language") == "ar" else "الإنجليزية",
            "claim": str(state.get("claim_text") or ""),
            "from_cache": bool(state.get("cache_hit")),
            "is_demo": bool(state.get("is_demo_fixture")),
        },
        "verdict": {
            "category": category,
            "label_ar": verdict_label_ar(category)
            + (" (النص فقط)" if category == Verdict.AUTHENTIC.value and not image_checked else ""),
            "image_checked": image_checked,
            "tone": VERDICT_TONES.get(category, "amber"),
            "risk_pct": int(min(max(int(final.get("risk_score") or 0), 0), 100)),
            "confidence_pct": _pct(final.get("confidence")) or 0,
            "initial_guess": initial,
            "initial_guess_ar": verdict_label_ar(initial) if initial else "",
            "changed_by_red_team": bool(initial) and initial != category,
            "report_paragraphs": [p.strip() for p in report_text.split("\n\n") if p.strip()],
            "report_text": report_text,
        },
        "images": {
            "original_uri": _image_to_base64_uri(state.get("image_path")),
            "diff_uri": _image_to_base64_uri(state.get("diff_image_path")),
            "copy_uri": _image_to_base64_uri(state.get("copy_image_path")),
        },
        "comparison": _comparison_context(_as_dict(_as_dict(state.get("osint_report")).get("copy_comparison"))),
        "context": _context_view(_as_dict(state.get("case_context"))),
        "forensics": _forensics_context(_as_dict(state.get("forensics_report"))),
        "osint": _osint_context(_as_dict(state.get("osint_report"))),
        "reverse_links": reverse_search_links(state),
        "claim": _claim_context(_as_dict(state.get("claim_report"))),
        "matrix": matrix,
        "errors": [str(e) for e in state.get("errors") or []][:15],
    }


# Rendering -------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _environment() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(EXPORTER_DIR)),
        autoescape=select_autoescape(enabled_extensions=("html",), default=True),
    )


def render_report_html(state: InvestigationState, *, standalone: bool = False) -> str:
    """Render the template. ``standalone`` embeds fonts as data URIs for a portable HTML file."""
    fonts = _font_sources(embed=standalone)
    context = build_report_context(state)
    return _environment().get_template(TEMPLATE_NAME).render(
        **context,
        fonts=fonts,
        google_fonts=standalone or not all(fonts.values()),
    )


def is_pdf(data: bytes) -> bool:
    return data.startswith(b"%PDF")


def generate_pdf_report(state: InvestigationState) -> bytes:
    """PDF bytes, or self-contained HTML bytes when WeasyPrint's system libraries are missing."""
    try:
        from weasyprint import HTML
    except (OSError, ImportError) as exc:
        logger.warning(
            "WeasyPrint unavailable (%s). On Windows install the Pango/GTK runtime as described in "
            "https://doc.courtbouillon.org/weasyprint/stable/first_steps.html ; "
            "returning a standalone HTML report instead.",
            exc,
        )
        return render_report_html(state, standalone=True).encode("utf-8")

    rendered_html = render_report_html(state, standalone=False)
    try:
        return HTML(string=rendered_html, base_url=str(Path.cwd())).write_pdf()
    except OSError as exc:
        logger.warning("WeasyPrint failed to render (%s); returning a standalone HTML report.", exc)
        return render_report_html(state, standalone=True).encode("utf-8")
