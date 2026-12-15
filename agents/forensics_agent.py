"""Pixel forensics: provenance metadata, Error Level Analysis, 2D-FFT spectrum and a ViT
AI-image classifier.

Every score here is a probability or a heuristic, never proof. Missing EXIF and a uniform
ELA map are common after social-media recompression, so they are reported as weak evidence.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from agents import failed_report, invoke_structured
from config import PROJECT_ROOT, get_settings
from core.state import InvestigationState

logger = logging.getLogger(__name__)

AI_DETECTOR_MODEL = os.getenv("AI_DETECTOR_MODEL", "").strip() or "dima806/ai_vs_real_image_detection"
AI_DETECTOR_ENABLED = os.getenv("AI_DETECTOR_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}
# Written by evaluation/calibrate_forensics.py from a labelled image set kept apart from the benchmark.
CALIBRATION_PATH = PROJECT_ROOT / "evaluation" / "calibration.json"

ELA_QUALITY = 90
ELA_BLOCK = 16
ELA_ROBUST_Z = 3.5
ELA_OUTLIER_RATIO_FOR_MAX = 0.20
FFT_MAX_SIDE = 1024
NATURAL_SPECTRAL_SLOPE = -2.0
BYTES_SCANNED_FOR_MARKERS = 512 * 1024

_AI_LABELS = {"fake", "ai", "artificial", "generated", "ai_generated", "ai-generated", "synthetic"}
_REAL_LABELS = {"real", "human", "authentic", "natural", "photo"}
_AI_SIGNATURES: Tuple[Tuple[str, str], ...] = (
    ("midjourney", "Midjourney"),
    ("dall-e", "DALL·E"),
    ("dall·e", "DALL·E"),
    ("dalle", "DALL·E"),
    ("openai", "OpenAI image generator"),
    ("stable diffusion", "Stable Diffusion"),
    ("stable-diffusion", "Stable Diffusion"),
    ("stability.ai", "Stability AI"),
    ("sdxl", "Stable Diffusion XL"),
    ("adobe firefly", "Adobe Firefly"),
    ("firefly", "Adobe Firefly"),
    ("novelai", "NovelAI"),
    ("comfyui", "ComfyUI"),
    ("automatic1111", "Stable Diffusion WebUI"),
    ("invokeai", "InvokeAI"),
    ("leonardo.ai", "Leonardo.ai"),
    ("ideogram", "Ideogram"),
    ("google imagen", "Google Imagen"),
    ("synthid", "Google SynthID"),
)
_DIGITAL_SOURCE_TYPES = ("trainedalgorithmicmedia", "compositewithtrainedalgorithmicmedia", "algorithmicmedia")
_EDITING_SOFTWARE = ("photoshop", "gimp", "lightroom", "affinity", "pixelmator", "snapseed", "picsart", "canva", "facetune")
# 4-stop colour ramp (black -> blue -> red -> yellow) for the ELA heatmap.
_HEAT_STOPS = np.array([0.0, 0.33, 0.66, 1.0])
_HEAT_COLOURS = np.array([[0, 0, 0], [30, 64, 175], [220, 38, 38], [250, 204, 21]], dtype=np.float32)


class VLMAIAssessment(BaseModel):
    """Fallback visual assessment used only when the ViT classifier is unavailable."""

    ai_probability: float = Field(ge=0.0, le=1.0)
    artifacts: List[str] = Field(default_factory=list, max_length=10)


# ViT classifier --------------------------------------------------------------------------

_vit_lock = threading.Lock()
_vit_pipeline: Any = None
_vit_error: Optional[str] = None


def _get_vit_pipeline() -> Tuple[Any, Optional[str]]:
    """Load the image-classification pipeline once; remember a failure instead of retrying."""
    global _vit_pipeline, _vit_error
    with _vit_lock:
        if _vit_pipeline is not None or _vit_error is not None:
            return _vit_pipeline, _vit_error
        if not AI_DETECTOR_ENABLED:
            _vit_error = "disabled by AI_DETECTOR_ENABLED=false"
            return None, _vit_error
        try:
            from transformers import pipeline

            _vit_pipeline = pipeline("image-classification", model=AI_DETECTOR_MODEL, device=-1)
            logger.info("Loaded AI-image classifier %s", AI_DETECTOR_MODEL)
        except Exception as exc:
            _vit_error = f"{type(exc).__name__}: {exc}"
            logger.warning("AI-image classifier unavailable (%s); using spectral fallback", _vit_error)
        return _vit_pipeline, _vit_error


def _vit_score(image: Image.Image) -> Tuple[Optional[float], Optional[str], List[Dict[str, Any]]]:
    pipe, error = _get_vit_pipeline()
    if pipe is None:
        return None, error, []
    try:
        predictions = pipe(image.convert("RGB"), top_k=None)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}", []
    labels = [{"label": str(p["label"]), "score": float(p["score"])} for p in predictions]
    ai_mass = sum(p["score"] for p in labels if p["label"].strip().lower() in _AI_LABELS)
    real_mass = sum(p["score"] for p in labels if p["label"].strip().lower() in _REAL_LABELS)
    if ai_mass == 0.0 and real_mass == 0.0:
        return None, f"unrecognised labels: {[p['label'] for p in labels]}", labels
    score = ai_mass if ai_mass > 0.0 else 1.0 - real_mass
    return float(min(max(score, 0.0), 1.0)), None, labels


# Error Level Analysis --------------------------------------------------------------------


def _ela_heatmap(error: np.ndarray) -> Image.Image:
    peak = float(error.max())
    normalised = error / peak if peak > 0 else error
    channels = [
        np.interp(normalised, _HEAT_STOPS, _HEAT_COLOURS[:, c]).astype(np.uint8) for c in range(3)
    ]
    return Image.fromarray(np.stack(channels, axis=-1), mode="RGB")


def error_level_analysis(source: Path, output_path: Path, quality: int = ELA_QUALITY) -> Dict[str, Any]:
    """Re-save at ``quality``, measure the per-pixel difference and score blocky outliers."""
    with Image.open(source) as opened:
        source_format = opened.format or "unknown"
        rgb = ImageOps.exif_transpose(opened).convert("RGB")
    buffer = BytesIO()
    rgb.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as resaved_file:
        resaved = resaved_file.convert("RGB")

    original = np.asarray(rgb, dtype=np.int16)
    recompressed = np.asarray(resaved, dtype=np.int16)
    error = np.abs(original - recompressed).max(axis=2).astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _ela_heatmap(error).save(output_path, format="JPEG", quality=92)

    height = (error.shape[0] // ELA_BLOCK) * ELA_BLOCK
    width = (error.shape[1] // ELA_BLOCK) * ELA_BLOCK
    if height == 0 or width == 0:
        raise ValueError("image is smaller than one ELA block")
    blocks = (
        error[:height, :width]
        .reshape(height // ELA_BLOCK, ELA_BLOCK, width // ELA_BLOCK, ELA_BLOCK)
        .mean(axis=(1, 3))
    )
    median = float(np.median(blocks))
    mad = float(np.median(np.abs(blocks - median)))
    robust_z = 0.6745 * (blocks - median) / mad if mad > 1e-6 else np.zeros_like(blocks)
    outlier_ratio = float((robust_z > ELA_ROBUST_Z).mean())
    score = min(outlier_ratio / ELA_OUTLIER_RATIO_FOR_MAX, 1.0)
    mean_error = float(error.mean())
    is_jpeg = source_format in {"JPEG", "MPO"}

    if not is_jpeg:
        interpretation = (
            f"الصورة الأصلية بصيغة {source_format} وليست JPEG، لذا فتحليل مستوى الخطأ ضعيف الدلالة "
            "هنا ولا يُبنى عليه."
        )
    elif score >= 0.5:
        interpretation = (
            f"نحو {outlier_ratio:.0%} من كتل الصورة يختلف مستوى خطئها بوضوح عن بقية الصورة، وهو نمط "
            "قد يشير إلى مناطق مُعدّلة أو ملصقة. قد ينتج أيضاً عن نصوص أو حواف حادة، فهو مؤشر لا دليل قاطع."
        )
    else:
        interpretation = (
            "مستوى الخطأ متجانس نسبياً عبر الصورة. هذا النمط يتسق مع صورة غير معدّلة أو مع إعادة ضغط "
            "متكررة على منصات التواصل، ولا يثبت الأصالة وحده."
        )
    return {
        "source_format": source_format,
        "quality": quality,
        "mean_error": round(mean_error, 3),
        "max_error": round(float(error.max()), 3),
        "block_size": ELA_BLOCK,
        "outlier_block_ratio": round(outlier_ratio, 4),
        "tampering_score": round(score, 3),
        "reliable": is_jpeg,
        "interpretation_ar": interpretation,
    }


# Spectral analysis -----------------------------------------------------------------------


def spectral_analysis(image: Image.Image, source_is_jpeg: bool) -> Dict[str, Any]:
    """2D-FFT power spectrum: high-frequency roll-off slope and periodic grid peaks."""
    gray = np.asarray(image.convert("L"), dtype=np.float64)
    side = min(gray.shape[0], gray.shape[1], FFT_MAX_SIDE)
    side -= side % 2
    if side < 64:
        raise ValueError("image too small for spectral analysis")
    top = (gray.shape[0] - side) // 2
    left = (gray.shape[1] - side) // 2
    crop = gray[top : top + side, left : left + side]
    crop = crop - crop.mean()
    window = np.outer(np.hanning(side), np.hanning(side))
    power = np.abs(np.fft.fftshift(np.fft.fft2(crop * window))) ** 2
    log_power = np.log1p(power)

    centre = side // 2
    yy, xx = np.indices(power.shape)
    radius = np.hypot(xx - centre, yy - centre).astype(np.int64)
    radial_sum = np.bincount(radius.ravel(), weights=power.ravel())
    radial_count = np.bincount(radius.ravel())
    radial = radial_sum / np.maximum(radial_count, 1)
    band = np.arange(max(side // 16, 2), side // 2 - 1)
    slope = float(np.polyfit(np.log(band), np.log(radial[band] + 1e-12), 1)[0])
    slope_deviation = min(max(abs(slope - NATURAL_SPECTRAL_SLOPE) - 0.5, 0.0) / 1.5, 1.0)

    offsets = (side // 4, side // 2 - 2)
    candidates: List[Tuple[int, int]] = []
    for offset in offsets:
        for dy, dx in ((0, offset), (offset, 0), (offset, offset), (0, -offset), (-offset, 0), (-offset, -offset)):
            candidates.append((centre + dy, centre + dx))
    peak_ratios: List[float] = []
    for y, x in candidates:
        y0, y1 = max(y - 3, 0), min(y + 4, side)
        x0, x1 = max(x - 3, 0), min(x + 4, side)
        neighbourhood = log_power[y0:y1, x0:x1].copy()
        neighbourhood[y - y0, x - x0] = np.nan
        peak_ratios.append(float(log_power[y, x] - np.nanmedian(neighbourhood)))
    max_peak = max(peak_ratios) if peak_ratios else 0.0
    peak_score = min(max((max_peak - 0.5) / 2.0, 0.0), 1.0)
    # JPEG's 8x8 block grid also puts energy at these positions, so discount peaks for JPEGs.
    peak_weight = 0.5 if source_is_jpeg else 1.0
    score = min(0.5 * slope_deviation + 0.5 * peak_score * peak_weight, 1.0)

    if score >= 0.5:
        interpretation = (
            "يُظهر الطيف الترددي انحرافاً عن نمط الصور الطبيعية أو قمماً دورية منتظمة، وهي أنماط قد "
            "ترتبط بنماذج التوليد أو برفع الدقة. هذا مقياس تجريبي غير معاير."
        )
    else:
        interpretation = (
            "الطيف الترددي قريب من نمط الصور الطبيعية ولا تظهر قمم دورية لافتة. هذا مقياس تجريبي غير "
            "معاير ولا ينفي التوليد."
        )
    return {
        "analysed_side_px": side,
        "radial_slope": round(slope, 3),
        "expected_natural_slope": NATURAL_SPECTRAL_SLOPE,
        "slope_deviation": round(slope_deviation, 3),
        "max_periodic_peak": round(max_peak, 3),
        "periodic_peak_score": round(peak_score, 3),
        "jpeg_grid_discount_applied": source_is_jpeg,
        "spectral_score": round(score, 3),
        "calibrated": False,
        "interpretation_ar": interpretation,
    }


# Provenance and EXIF ---------------------------------------------------------------------


def _marker_text(raw_exif: Dict[str, Any], source: Optional[Path]) -> str:
    parts = [json.dumps(raw_exif, ensure_ascii=False, default=str).lower()]
    if source is not None and source.is_file():
        data = source.read_bytes()
        head = data[:BYTES_SCANNED_FOR_MARKERS]
        tail = data[-BYTES_SCANNED_FOR_MARKERS:] if len(data) > BYTES_SCANNED_FOR_MARKERS else b""
        parts.append((head + tail).decode("latin-1").lower())
    return "\n".join(parts)


def inspect_provenance(raw_exif: Dict[str, Any], source: Optional[Path]) -> Dict[str, Any]:
    """C2PA / Content Credentials markers, IPTC digital source type and generator signatures."""
    text = _marker_text(raw_exif, source)
    c2pa_present = "c2pa" in text or ("jumb" in text and "contentauth" in text)
    signatures = sorted({name for needle, name in _AI_SIGNATURES if needle in text})
    source_type = next((t for t in _DIGITAL_SOURCE_TYPES if t in text), None)

    container = {str(k).lower(): str(v) for k, v in (raw_exif.get("container_text") or {}).items()}
    params = container.get("parameters", "").lower()
    if "steps:" in params and "sampler" in params:
        signatures = sorted(set(signatures) | {"Stable Diffusion WebUI (generation parameters)"})
    if "class_type" in container.get("prompt", "") or "class_type" in container.get("workflow", ""):
        signatures = sorted(set(signatures) | {"ComfyUI (embedded workflow)"})

    return {
        "c2pa_present": c2pa_present,
        "c2pa_note_ar": (
            "وُجدت علامات بيان اعتماد محتوى C2PA في الملف، لكن التوقيع الرقمي لم يُتحقق منه في هذا الإصدار."
            if c2pa_present
            else "لا توجد بيانات اعتماد محتوى C2PA، وهذا شائع في الصور المتداولة ولا يدل على شيء."
        ),
        "digital_source_type": source_type,
        "ai_generator_signatures": signatures,
    }


def inspect_exif(raw_exif: Dict[str, Any]) -> Dict[str, Any]:
    """Summarise EXIF and list anomalies, each labelled with how strong it is."""
    tags: Dict[str, Any] = raw_exif.get("tags") or {}
    anomalies: List[Dict[str, str]] = []
    software = str(tags.get("Software") or "").strip()
    if not raw_exif.get("has_exif"):
        anomalies.append(
            {
                "field": "EXIF",
                "finding_ar": "البيانات الوصفية غائبة تماماً.",
                "strength": "weak",
                "note_ar": "واتساب وفيسبوك وتيليغرام وX تحذفها تلقائياً؛ غيابها ليس دليلاً على التلاعب.",
            }
        )
    if software and any(name in software.lower() for name in _EDITING_SOFTWARE):
        anomalies.append(
            {
                "field": "Software",
                "finding_ar": f"الملف مرّ ببرنامج تحرير: {software}.",
                "strength": "weak",
                "note_ar": "التحرير قد يكون قصاً أو ضبط ألوان مشروعاً، ولا يعني تزييف المحتوى.",
            }
        )
    original_time = str(tags.get("DateTimeOriginal") or "")
    modified_time = str(tags.get("DateTime") or "")
    if original_time and modified_time and original_time != modified_time:
        anomalies.append(
            {
                "field": "DateTime",
                "finding_ar": f"وقت الالتقاط {original_time} يختلف عن وقت آخر تعديل {modified_time}.",
                "strength": "weak",
                "note_ar": "يحدث عند أي حفظ لاحق للملف، وقد يفيد في تحديد تاريخ الالتقاط الفعلي.",
            }
        )
    return {
        "present": bool(raw_exif.get("has_exif")),
        "camera": " ".join(str(tags.get(k) or "") for k in ("Make", "Model")).strip() or None,
        "software": software or None,
        "capture_time": original_time or modified_time or None,
        "gps": raw_exif.get("gps_decimal"),
        "anomalies": anomalies,
    }


# Agent -----------------------------------------------------------------------------------


def _vlm_ai_assessment(image_path: Path) -> Tuple[Optional[float], List[str], Optional[str]]:
    prompt = (
        "You are assisting a digital forensics analyst. Look at the image and estimate the "
        "probability (0.0-1.0) that it was produced by a generative AI model. List concrete "
        "visual artifacts you can point to (malformed hands, garbled text, impossible "
        "reflections, inconsistent lighting). If you see none, return an empty list and a low "
        "probability. Be conservative: real photos are often noisy or blurry."
    )
    try:
        result = invoke_structured(prompt, VLMAIAssessment, image_path=image_path)
    except Exception as exc:
        return None, [], f"{type(exc).__name__}: {exc}"
    return result.ai_probability, result.artifacts, None


def _ai_estimate(vit: Optional[float], vlm: Optional[float]) -> Tuple[Optional[float], str, float]:
    """Return (ai_probability, method, confidence).

    Only one source is reported, never a weighted blend: hand-picked weights between an
    uncalibrated spectral heuristic and a classifier produce a number nobody can interpret.
    The spectral score stays in the report as a separate, uncalibrated indicator.
    """
    if vit is not None:
        return vit, f"ViT classifier ({AI_DETECTOR_MODEL})", 0.6 if load_calibration() else 0.45
    if vlm is not None:
        return vlm, "vision-model estimate (ViT unavailable)", 0.3
    return None, "no AI-generation estimate (ViT and vision model unavailable)", 0.0


def load_calibration(path: Path = CALIBRATION_PATH) -> Optional[Dict[str, Any]]:
    """Threshold from ``evaluation/calibrate_forensics.py`` for the current detector, if any."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("model") != AI_DETECTOR_MODEL or not isinstance(data.get("threshold"), (int, float)):
        return None
    return data


# IJG standard luminance quantisation table (quality 50).
_IJG_LUMA = (
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
)
# Longest side each platform resizes to (standard and HD sends).
_PLATFORM_SIDES: Dict[int, str] = {
    1600: "واتساب",
    2560: "واتساب أو تيليغرام (جودة عالية)",
    1280: "تيليغرام",
    2048: "فيسبوك",
    960: "فيسبوك (نسخة مصغّرة)",
    1080: "إنستغرام",
    1200: "إكس",
}
PLATFORM_MAX_QUALITY = 88


def estimate_jpeg_quality(table: List[int]) -> Optional[int]:
    """IJG-equivalent quality (1-100) of a luminance quantisation table."""
    if len(table) != 64:
        return None
    scale = 100.0 * sum(t / s for t, s in zip(sorted(table), sorted(_IJG_LUMA))) / 64.0
    quality = (200.0 - scale) / 2.0 if scale <= 100.0 else 5000.0 / scale
    return int(max(1, min(100, round(quality))))


def platform_fingerprint(source: Path, raw_exif: Dict[str, Any]) -> Dict[str, Any]:
    """Whether the file looks recompressed by a messaging platform (quality, size, no EXIF).

    This only explains away weak signals (ELA noise, missing EXIF); it never accuses.
    """
    with Image.open(source) as opened:
        fmt = opened.format or "unknown"
        size = opened.size
        tables = getattr(opened, "quantization", None) or {}
    max_side = max(size)
    quality = estimate_jpeg_quality(list(tables.get(0, []))) if fmt in {"JPEG", "MPO"} and tables else None
    platform = _PLATFORM_SIDES.get(max_side)
    recompressed = bool(
        fmt in {"JPEG", "MPO"} and quality is not None and quality <= PLATFORM_MAX_QUALITY and not raw_exif.get("has_exif")
    )
    if recompressed:
        note = f"ملف JPEG بجودة تقديرية {quality} وبلا بيانات وصفية" + (
            f"، وأبعاده تطابق ما ترسله {platform}" if platform else ""
        ) + "؛ هذا نمط إعادة الضغط في منصات التواصل، ويفسّر ضوضاء تحليل مستوى الخطأ."
    else:
        note = "لا يظهر نمط واضح لإعادة ضغط من منصة تواصل."
    return {
        "format": fmt,
        "max_side": max_side,
        "estimated_quality": quality,
        "recompressed": recompressed,
        "likely_platform_ar": platform if recompressed else None,
        "note_ar": note,
    }


def _calibration_view(vit: Optional[float]) -> Dict[str, Any]:
    calibration = load_calibration()
    if calibration is None:
        return {"available": False, "note_ar": "لم يُعاير المصنّف على صور مرجعية، فدرجته مؤشر خام."}
    threshold = float(calibration["threshold"])
    return {
        "available": True,
        "threshold": threshold,
        "target_fpr": calibration.get("target_fpr"),
        "fpr_on_real": calibration.get("fpr_on_real"),
        "tpr_on_ai": calibration.get("tpr_on_ai"),
        "n_real": calibration.get("n_real"),
        "n_ai": calibration.get("n_ai"),
        "above_threshold": None if vit is None else vit >= threshold,
        "note_ar": (
            f"عتبة معايرة {threshold:.2f} على {calibration.get('n_real')} صورة حقيقية و{calibration.get('n_ai')} "
            f"صورة مولّدة: نسبة الإنذار الكاذب على الحقيقية {calibration.get('fpr_on_real', 0):.0%}، "
            f"ونسبة كشف المولّدة {calibration.get('tpr_on_ai', 0):.0%}. عينة المعايرة صغيرة."
        ),
    }


def _summary_ar(ela: Dict[str, Any], ai_probability: Optional[float], provenance: Dict[str, Any]) -> str:
    estimate = (
        f"احتمال التوليد بالذكاء الاصطناعي المقدّر: {ai_probability:.0%} (تقدير احتمالي)."
        if ai_probability is not None
        else "لا يتوفر تقدير لاحتمال التوليد بالذكاء الاصطناعي."
    )
    parts = [
        estimate,
        f"مؤشر التلاعب من تحليل مستوى الخطأ: {ela['tampering_score']:.0%}"
        + ("" if ela["reliable"] else " (ضعيف الدلالة لأن الصورة ليست JPEG)")
        + ".",
    ]
    if provenance["ai_generator_signatures"]:
        parts.append("وُجدت في الملف تواقيع أدوات توليد: " + "، ".join(provenance["ai_generator_signatures"]) + ".")
    if provenance["digital_source_type"]:
        parts.append(f"نوع المصدر الرقمي المصرّح به: {provenance['digital_source_type']}.")
    return " ".join(parts)


def forensics_agent(state: InvestigationState) -> Dict[str, Any]:
    """LangGraph node: pixel forensics on the original bytes (re-encoding destroys ELA/FFT)."""
    try:
        clean_path = Path(state["image_path"])
        original_value = state.get("original_image_path") or ""
        original_path = Path(original_value) if original_value and Path(original_value).is_file() else clean_path
        case_dir = get_settings().temp_workspace_path / state["case_id"]
        ela_path = case_dir / "ela_heatmap.jpg"
        raw_exif: Dict[str, Any] = state.get("raw_exif") or {}

        ela = error_level_analysis(original_path, ela_path)
        with Image.open(original_path) as opened:
            working = ImageOps.exif_transpose(opened).convert("RGB")
        spectral = spectral_analysis(working, source_is_jpeg=ela["source_format"] in {"JPEG", "MPO"})
        vit_score, vit_error, vit_labels = _vit_score(working)

        vlm_score: Optional[float] = None
        vlm_artifacts: List[str] = []
        vlm_error: Optional[str] = None
        if vit_score is None:
            vlm_score, vlm_artifacts, vlm_error = _vlm_ai_assessment(clean_path)

        ai_probability, method, confidence = _ai_estimate(vit_score, vlm_score)
        calibration = _calibration_view(vit_score)
        provenance = inspect_provenance(raw_exif, original_path)
        exif = inspect_exif(raw_exif)
        platform = platform_fingerprint(original_path, raw_exif)
        if provenance["ai_generator_signatures"] or provenance["digital_source_type"]:
            confidence = max(confidence, 0.8)

        report: Dict[str, Any] = {
            "status": "completed",
            "ela": ela,
            "spectral": spectral,
            "ai_detection": {
                "vit_model": AI_DETECTOR_MODEL,
                "vit_available": vit_score is not None,
                "vit_score": None if vit_score is None else round(vit_score, 4),
                "vit_labels": vit_labels,
                "vit_error": vit_error,
                "spectral_score": spectral["spectral_score"],
                "vlm_score": vlm_score,
                "vlm_artifacts": vlm_artifacts,
                "vlm_error": vlm_error,
                "method": method,
                "calibration": calibration,
            },
            "ai_probability": None if ai_probability is None else round(float(ai_probability), 4),
            "tampering_score": ela["tampering_score"],
            "provenance": provenance,
            "exif": exif,
            "platform": platform,
            "confidence": confidence,
            "summary": _summary_ar(ela, ai_probability, provenance),
            "limitations_ar": (
                "كل الدرجات احتمالية وغير حاسمة منفردة. التحليل الجنائي للبكسل لا يكشف إعادة استخدام صورة "
                "حقيقية في سياق مختلف، ومصنّف الصور قد يخطئ مع الصور شديدة الضغط أو المعالجة."
            ),
        }
        evidence = [
            f"forensics: ai_probability={report['ai_probability']} via {method} "
            f"(calibrated threshold: {calibration.get('threshold', 'none')})",
            f"forensics: ELA tampering_score={ela['tampering_score']:.2f} (reliable={ela['reliable']})",
        ]
        if provenance["ai_generator_signatures"]:
            evidence.append("forensics: generator signatures " + ", ".join(provenance["ai_generator_signatures"]))
        if provenance["c2pa_present"]:
            evidence.append("forensics: C2PA markers present (signature not verified)")
        return {"ela_image_path": str(ela_path), "forensics_report": report, "evidence_log": evidence}
    except Exception as exc:
        logger.exception("Forensics agent failed")
        return {
            "forensics_report": failed_report("forensics", exc),
            "errors": [f"forensics: {type(exc).__name__}: {exc}"],
        }
