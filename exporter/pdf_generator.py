"""Arabic RTL report export: one view-model, rendered to PDF by WeasyPrint.

:func:`build_report_context` turns an ``InvestigationState`` into the template variables.
It reads both report layouts in use: the Phase 2 agents (``earliest_date``, ``ai_detection``)
and the seeded Phase 1 demo cases (``earliest_appearance``, ``ai_classifier``). The Streamlit
dashboard uses the same view-model, so the UI and the PDF never disagree.

When WeasyPrint's system libraries (Pango/GTK) are missing, :func:`generate_pdf_report`
returns a self-contained UTF-8 HTML report instead of raising, so the download button keeps
working during a live demo. Callers can tell the two apart with :func:`is_pdf`.
"""

from __future__ import annotations

import base64
import logging
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from jinja2 import Environment, FileSystemLoader, select_autoescape
from PIL import Image, ImageOps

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
}
STRENGTH_AR = {"weak": "ضعيف", "moderate": "متوسط", "strong": "قوي"}
WEATHER_CONDITION_AR = {
    "clear": "صافية",
    "partly_cloudy": "غائمة جزئياً",
    "overcast": "ملبدة بالغيوم",
    "rain": "ممطرة",
    "storm": "عاصفة",
    "snow": "ثلجية",
    "fog": "ضباب",
    "dust": "غبار",
    "indoor_or_unknown": "غير واضح أو داخلي",
}
TIME_OF_DAY_AR = {"dawn": "فجر", "day": "نهار", "dusk": "غروب", "night": "ليل", "unknown": "غير واضح"}
SHADOW_AR = {"none": "لا ظلال", "short": "قصيرة", "medium": "متوسطة", "long": "طويلة", "unknown": "غير واضحة"}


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


def _forensics_context(report: Mapping[str, Any]) -> Dict[str, Any]:
    ela = _as_dict(report.get("ela"))
    spectral = _as_dict(report.get("spectral")) or _as_dict(report.get("fft"))
    detection = _as_dict(report.get("ai_detection"))
    classifier = _as_dict(report.get("ai_classifier"))
    provenance = _as_dict(report.get("provenance"))
    legacy_c2pa = _as_dict(report.get("c2pa"))
    exif = _as_dict(report.get("exif"))

    ai_probability = report.get("ai_probability", classifier.get("ai_probability"))
    tampering = report.get("tampering_score", ela.get("tampering_score"))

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
        "ai_probability_pct": _pct(ai_probability),
        "tampering_pct": _pct(tampering),
        "method": detection.get("method") or classifier.get("model"),
        "vit_available": detection.get("vit_available"),
        "ela_note": ela.get("interpretation_ar"),
        "ela": ela,
        "spectral_note": spectral.get("interpretation_ar"),
        "spectral": spectral,
        "c2pa_present": bool(provenance.get("c2pa_present", legacy_c2pa.get("present", False))),
        "c2pa_note": provenance.get("c2pa_note_ar") or legacy_c2pa.get("interpretation_ar"),
        "signatures": list(provenance.get("ai_generator_signatures") or []),
        "exif_rows": exif_rows,
        "summary": report.get("summary") or report.get("summary_ar"),
        "limitations": report.get("limitations_ar"),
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
        label = "لا يسبق الحدث"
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
        "summary": report.get("summary") or report.get("summary_ar"),
        "limitations": report.get("limitations_ar"),
    }


def _yes_no(value: Any) -> str:
    return "نعم" if value else "لا"


def _geo_context(report: Mapping[str, Any]) -> Dict[str, Any]:
    visual = _as_dict(report.get("visual_cues"))
    legacy = _as_dict(report.get("vlm_observations"))
    archive = _as_dict(report.get("weather_archive"))
    contradictions = [_as_dict(c) for c in report.get("contradictions") or []]
    rules = " ".join(str(c.get("rule", "")) for c in contradictions)
    archive_ok = archive.get("status") == "ok"

    def archive_value(text: str) -> str:
        return text if archive_ok else "—"

    rows: List[Dict[str, Any]] = []
    if visual or legacy:
        sky = WEATHER_CONDITION_AR.get(str(visual.get("weather_condition")), "") or str(legacy.get("sky") or "")
        rows.append(
            {
                "cue_ar": "حالة الطقس العامة",
                "visual": sky or "—",
                "archive": archive_value(str(archive.get("weather_description_ar") or "—")),
                "contradiction": "claim_rain" in rules or "claim_snow" in rules,
            }
        )
        if visual:
            precip_visual = f"هطول مرئي: {_yes_no(visual.get('precipitation_visible'))}، أرض مبتلة: {_yes_no(visual.get('wet_ground'))}"
        else:
            precip_visual = str(legacy.get("ground") or "—")
        precip = archive.get("precipitation_sum_mm")
        rows.append(
            {
                "cue_ar": "الهطول",
                "visual": precip_visual,
                "archive": archive_value(f"{precip:.1f} مم خلال اليوم ({archive.get('rain_hours', 0)} ساعة ممطرة)" if isinstance(precip, (int, float)) else "—"),
                "contradiction": "precipitation" in rules or "heavy_rain" in rules,
            }
        )
        t_min, t_max = archive.get("temperature_2m_min_c"), archive.get("temperature_2m_max_c")
        rows.append(
            {
                "cue_ar": "الحرارة والثلج",
                "visual": f"ثلج مرئي: {_yes_no(visual.get('snow_visible'))}" if visual else "—",
                "archive": archive_value(f"من {t_min:.0f}° إلى {t_max:.0f}° مئوية" if isinstance(t_min, (int, float)) and isinstance(t_max, (int, float)) else "—"),
                "contradiction": "snow_vs_warm" in rules,
            }
        )
        cloud = archive.get("cloud_cover_mean_pct")
        rows.append(
            {
                "cue_ar": "الغطاء السحابي",
                "visual": WEATHER_CONDITION_AR.get(str(visual.get("weather_condition")), "—") if visual else str(legacy.get("sky") or "—"),
                "archive": archive_value(f"{cloud:.0f}%" if isinstance(cloud, (int, float)) else "—"),
                "contradiction": "overcast" in rules,
            }
        )
        if visual:
            light = f"{TIME_OF_DAY_AR.get(str(visual.get('time_of_day')), '—')}، الظلال: {SHADOW_AR.get(str(visual.get('shadow_length')), '—')}"
        else:
            light = str(legacy.get("shadows") or legacy.get("lighting") or "—")
        sun = _as_dict(report.get("sun_check"))
        rows.append(
            {
                "cue_ar": "الإضاءة والظلال",
                "visual": light,
                "archive": f"أقصى ارتفاع ممكن للشمس: {sun['max_possible_deg']:.0f}°" if sun.get("max_possible_deg") is not None else "—",
                "contradiction": "sun_too_high" in rules or "night" in rules or "_day" in rules,
            }
        )

    location = _as_dict(report.get("claimed_location"))
    location_text = "، ".join(str(v) for v in (location.get("name"), location.get("country")) if v) or None

    contradiction_items = [
        {"explanation_ar": c.get("explanation_ar", ""), "strength_ar": STRENGTH_AR.get(str(c.get("strength")), "")}
        for c in contradictions
    ]
    if not contradiction_items and str(report.get("consistency", "")).startswith(("inconsistent", "physically")):
        contradiction_items.append({"explanation_ar": report.get("summary_ar", ""), "strength_ar": ""})

    archive_note = None
    if not archive_ok and archive:
        archive_note = archive.get("reason_ar")
    elif archive_ok:
        archive_note = f"المصدر: {archive.get('source')} بتاريخ {archive.get('date')}."

    return {
        "status": report.get("status", "missing"),
        "reason": report.get("reason"),
        "skip_reason": report.get("reason_ar") if report.get("status") == "skipped" else None,
        "location": location_text,
        "date": _date_text(report.get("claimed_date")),
        "weather_rows": rows,
        "archive_note": archive_note,
        "visual_anomalies": [str(a) for a in legacy.get("anomalies") or []],
        "contradictions": contradiction_items,
        "weather_contradiction": bool(report.get("weather_contradiction")),
        "chrono_contradiction": bool(report.get("chrono_contradiction")),
        "visual": visual or legacy,
        "summary": report.get("summary") or report.get("summary_ar"),
        "limitations": report.get("limitations_ar"),
    }


CHECK_NAMES_AR = {
    "forensics": "التحليل الجنائي للصورة",
    "osint": "التتبع في المصادر المفتوحة",
    "geochrono": "المكان والطقس",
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


def build_report_context(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Template/UI view-model for one investigation. Pure apart from reading image files."""
    final = _as_dict(state.get("final_verdict"))
    category = str(final.get("category") or Verdict.INCONCLUSIVE.value)
    initial = str(state.get("initial_verdict_guess") or "")
    report_text = str(final.get("detailed_arabic_report") or "لم يصدر تقرير نهائي.")
    defender = str(state.get("defender_argument") or "").strip()
    input_type = state.get("input_type")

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
            "label_ar": verdict_label_ar(category),
            "tone": VERDICT_TONES.get(category, "amber"),
            "risk_pct": int(min(max(int(final.get("risk_score") or 0), 0), 100)),
            "confidence_pct": _pct(final.get("confidence")) or 0,
            "initial_guess": initial,
            "initial_guess_ar": verdict_label_ar(initial) if initial else "",
            "changed_by_court": bool(initial) and initial != category,
            "report_paragraphs": [p.strip() for p in report_text.split("\n\n") if p.strip()],
            "report_text": report_text,
        },
        "images": {
            "original_uri": _image_to_base64_uri(state.get("image_path")),
            "ela_uri": _image_to_base64_uri(state.get("ela_image_path")),
        },
        "context": _context_view(_as_dict(state.get("case_context"))),
        "forensics": _forensics_context(_as_dict(state.get("forensics_report"))),
        "osint": _osint_context(_as_dict(state.get("osint_report"))),
        "geo": _geo_context(_as_dict(state.get("geochrono_report"))),
        "court": {
            "prosecutor": str(state.get("prosecutor_argument") or ""),
            "initial_guess_ar": verdict_label_ar(initial) if initial else "",
            "defender": defender,
            "defender_present": bool(defender),
            "judge_report": report_text,
        },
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
