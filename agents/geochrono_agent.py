"""Geo/chrono consistency: what the image shows (VLM) against what the weather and the sun
were at the claimed place and date (Open-Meteo).

The contradiction rules run in Python, not in the model, so every flag can be traced to a
number. When the place or date cannot be resolved the weather check is reported as
"not applicable" instead of guessed.
"""

from __future__ import annotations

import logging
import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from agents import (
    UNTRUSTED_NOTICE,
    failed_report,
    http_get_json,
    injection_evidence,
    invoke_structured,
    wrap_untrusted,
)
from core.state import InvestigationState

logger = logging.getLogger(__name__)

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_DELAY_DAYS = 5
DAILY_VARIABLES = "weather_code,precipitation_sum,temperature_2m_max,temperature_2m_min,cloud_cover_mean"
HOURLY_VARIABLES = "precipitation,cloud_cover"

WeatherCondition = Literal[
    "clear", "partly_cloudy", "overcast", "rain", "storm", "snow", "fog", "dust", "indoor_or_unknown"
]
TimeOfDay = Literal["dawn", "day", "dusk", "night", "unknown"]

WMO_CODES_AR: Dict[int, str] = {
    0: "سماء صافية",
    1: "صافية غالباً",
    2: "غائمة جزئياً",
    3: "ملبدة بالغيوم",
    45: "ضباب",
    48: "ضباب متجمد",
    51: "رذاذ خفيف",
    53: "رذاذ معتدل",
    55: "رذاذ كثيف",
    61: "مطر خفيف",
    63: "مطر معتدل",
    65: "مطر غزير",
    71: "ثلج خفيف",
    73: "ثلج معتدل",
    75: "ثلج كثيف",
    80: "زخات مطر خفيفة",
    81: "زخات مطر معتدلة",
    82: "زخات مطر عنيفة",
    95: "عاصفة رعدية",
    96: "عاصفة رعدية مع برد",
    99: "عاصفة رعدية مع برد كثيف",
}


class GeoVisualAnalysis(BaseModel):
    """VLM output: visual cues from the image plus place/date read from the claim text."""

    scene_description: str = Field(description="One or two neutral sentences describing the scene")
    weather_condition: WeatherCondition
    precipitation_visible: bool
    wet_ground: bool
    snow_visible: bool
    time_of_day: TimeOfDay
    shadows_present: bool
    shadow_length: Literal["none", "short", "medium", "long", "unknown"]
    shadow_direction: Optional[str] = None
    sun_elevation_estimate_deg: Optional[float] = Field(default=None, ge=0.0, le=90.0)
    landmarks: List[str] = Field(default_factory=list, max_length=10)
    architecture: Optional[str] = None
    vegetation: Optional[str] = None
    signage_text: List[str] = Field(default_factory=list, max_length=10)
    signage_language: Optional[str] = None
    claimed_location_name: Optional[str] = Field(default=None, description="City or place named in the claim")
    claimed_country: Optional[str] = None
    latitude: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    claimed_date: Optional[str] = Field(default=None, description="YYYY-MM-DD of the event per the claim")
    claimed_time_of_day: Literal["dawn", "day", "dusk", "night", "unspecified"] = "unspecified"
    claim_weather: Optional[Literal["clear", "cloudy", "rain", "storm", "snow", "fog", "dust"]] = None


# Helpers ---------------------------------------------------------------------------------


def _parse_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None


def _reference_date(state: InvestigationState) -> date:
    published = str((state.get("source_metadata") or {}).get("published_time") or "")
    try:
        return datetime.fromisoformat(published.replace("Z", "+00:00")).date()
    except ValueError:
        return datetime.now(timezone.utc).date()


def max_solar_elevation(latitude: float, day: date) -> float:
    """Solar elevation at local noon (degrees), from the solar declination."""
    day_of_year = day.timetuple().tm_yday
    declination = 23.44 * math.sin(math.radians(360.0 / 365.0 * (284 + day_of_year)))
    return 90.0 - abs(latitude - declination)


def geocode(name: str, language: str) -> Optional[Dict[str, Any]]:
    payload = http_get_json(
        GEOCODING_URL, {"name": name, "count": 1, "language": language, "format": "json"}, cache_ttl_hours=720.0
    )
    results = payload.get("results") or []
    if not results:
        return None
    top = results[0]
    return {
        "name": top.get("name"),
        "country": top.get("country"),
        "latitude": float(top["latitude"]),
        "longitude": float(top["longitude"]),
        "timezone": top.get("timezone"),
        "source": "open-meteo-geocoding",
    }


def fetch_weather(latitude: float, longitude: float, day: date) -> Dict[str, Any]:
    """Daily and hourly weather for one day; archive for older dates, forecast API for recent."""
    today = datetime.now(timezone.utc).date()
    use_archive = (today - day).days > ARCHIVE_DELAY_DAYS
    url = ARCHIVE_URL if use_archive else FORECAST_URL
    payload = http_get_json(
        url,
        {
            "latitude": round(latitude, 4),
            "longitude": round(longitude, 4),
            "start_date": day.isoformat(),
            "end_date": day.isoformat(),
            "daily": DAILY_VARIABLES,
            "hourly": HOURLY_VARIABLES,
            "timezone": "auto",
        },
        cache_ttl_hours=720.0 if use_archive else 3.0,
        timeout=20.0,
    )
    daily = payload.get("daily") or {}
    hourly = payload.get("hourly") or {}

    def first(key: str) -> Optional[float]:
        values = daily.get(key) or []
        return None if not values or values[0] is None else float(values[0])

    hourly_precip = [float(v) for v in hourly.get("precipitation") or [] if v is not None]
    hourly_cloud = [float(v) for v in hourly.get("cloud_cover") or [] if v is not None]
    cloud_mean = first("cloud_cover_mean")
    if cloud_mean is None and hourly_cloud:
        cloud_mean = sum(hourly_cloud) / len(hourly_cloud)
    code = first("weather_code")
    return {
        "status": "ok",
        "source": "open-meteo-archive" if use_archive else "open-meteo-forecast",
        "date": day.isoformat(),
        "weather_code": None if code is None else int(code),
        "weather_description_ar": None if code is None else WMO_CODES_AR.get(int(code), f"رمز طقس {int(code)}"),
        "precipitation_sum_mm": first("precipitation_sum"),
        "max_hourly_precipitation_mm": max(hourly_precip) if hourly_precip else None,
        "rain_hours": sum(1 for v in hourly_precip if v >= 0.2),
        "temperature_2m_max_c": first("temperature_2m_max"),
        "temperature_2m_min_c": first("temperature_2m_min"),
        "cloud_cover_mean_pct": None if cloud_mean is None else round(cloud_mean, 1),
        "timezone": payload.get("timezone"),
    }


# Contradiction rules ---------------------------------------------------------------------


def _flag(rule: str, strength: str, explanation_ar: str) -> Dict[str, str]:
    return {"rule": rule, "strength": strength, "explanation_ar": explanation_ar}


def weather_flags(visual: GeoVisualAnalysis, weather: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    flags: List[Dict[str, str]] = []
    visible_rain = visual.precipitation_visible or visual.weather_condition in {"rain", "storm"}
    dry_and_clear = (
        not visual.precipitation_visible
        and not visual.wet_ground
        and visual.weather_condition in {"clear", "partly_cloudy"}
    )

    if visual.claim_weather in {"rain", "storm"} and dry_and_clear:
        flags.append(
            _flag(
                "claim_rain_vs_dry_scene",
                "moderate",
                "الادعاء يصف مطراً أو عاصفة، بينما يُظهر المشهد أرضاً جافة وسماءً صافية أو شبه صافية.",
            )
        )
    if visual.claim_weather == "snow" and not visual.snow_visible and visual.weather_condition != "indoor_or_unknown":
        flags.append(_flag("claim_snow_vs_scene", "moderate", "الادعاء يذكر ثلجاً ولا يظهر أي ثلج في المشهد."))

    if weather is None or weather.get("status") != "ok":
        return flags
    precipitation = weather.get("precipitation_sum_mm")
    max_hourly = weather.get("max_hourly_precipitation_mm")
    temp_min = weather.get("temperature_2m_min_c")
    cloud = weather.get("cloud_cover_mean_pct")

    if visible_rain and precipitation is not None and precipitation == 0.0 and (max_hourly or 0.0) == 0.0:
        flags.append(
            _flag(
                "visible_rain_vs_zero_precipitation",
                "moderate",
                "يظهر مطر في الصورة، بينما يسجل الأرشيف المناخي هطولاً قدره 0 مم طوال اليوم في الموقع المزعوم.",
            )
        )
    if dry_and_clear and precipitation is not None and precipitation >= 10.0:
        strength = "strong" if weather.get("rain_hours", 0) >= 8 else "moderate"
        flags.append(
            _flag(
                "dry_scene_vs_heavy_rain",
                strength,
                f"المشهد جاف وصافٍ، بينما سجّل الأرشيف هطولاً قدره {precipitation:.1f} مم على مدى "
                f"{weather.get('rain_hours', 0)} ساعة في ذلك اليوم.",
            )
        )
    if visual.snow_visible and temp_min is not None and temp_min > 5.0:
        flags.append(
            _flag(
                "snow_vs_warm_day",
                "strong",
                f"يظهر ثلج في الصورة، بينما لم تنخفض الحرارة في ذلك اليوم عن {temp_min:.1f}° مئوية.",
            )
        )
    if visual.weather_condition == "overcast" and cloud is not None and cloud < 20.0:
        flags.append(
            _flag(
                "overcast_vs_clear_sky",
                "weak",
                f"السماء ملبدة في الصورة، بينما كان متوسط الغطاء السحابي {cloud:.0f}% فقط.",
            )
        )
    return flags


def chrono_flags(
    visual: GeoVisualAnalysis, claimed: Optional[date], latitude: Optional[float]
) -> Tuple[List[Dict[str, str]], Optional[Dict[str, float]]]:
    flags: List[Dict[str, str]] = []
    sun_check: Optional[Dict[str, float]] = None
    today = datetime.now(timezone.utc).date()
    if claimed is not None and claimed > today:
        flags.append(_flag("future_date", "strong", f"التاريخ المزعوم {claimed.isoformat()} يقع في المستقبل."))

    day_scene = visual.time_of_day in {"day"}
    night_scene = visual.time_of_day == "night"
    if visual.claimed_time_of_day == "night" and day_scene:
        flags.append(_flag("claimed_night_vs_daylight", "moderate", "الادعاء يتحدث عن الليل بينما الصورة ملتقطة في وضح النهار."))
    if visual.claimed_time_of_day == "day" and night_scene:
        flags.append(_flag("claimed_day_vs_night", "moderate", "الادعاء يتحدث عن النهار بينما الصورة ملتقطة ليلاً."))

    if claimed is not None and latitude is not None and visual.sun_elevation_estimate_deg is not None:
        maximum = max_solar_elevation(latitude, claimed)
        sun_check = {"estimated_deg": visual.sun_elevation_estimate_deg, "max_possible_deg": round(maximum, 1)}
        if visual.sun_elevation_estimate_deg > maximum + 15.0:
            flags.append(
                _flag(
                    "sun_too_high",
                    "moderate",
                    f"الظلال تشير إلى ارتفاع شمس نحو {visual.sun_elevation_estimate_deg:.0f}°، بينما لا يتجاوز "
                    f"أقصى ارتفاع ممكن للشمس في ذلك الموقع والتاريخ {maximum:.0f}°. التقدير البصري تقريبي.",
                )
            )
    return flags, sun_check


# Agent -----------------------------------------------------------------------------------


def _vision_prompt(claim: str, reference: date) -> str:
    return (
        "You are a geolocation and chronolocation analyst. Examine the image carefully.\n"
        f"{UNTRUSTED_NOTICE}\n\n"
        f"{wrap_untrusted('claim', claim)}\n\n"
        "From the IMAGE report: neutral scene description, weather condition, whether "
        "precipitation is visible, wet ground, snow, time of day, shadows (presence, length, "
        "direction relative to the frame), an estimate of sun elevation in degrees only if "
        "shadows allow it, landmarks, architecture, vegetation, and any legible signage text "
        "with its language.\n"
        "From the CLAIM text only (not from the image) report: the place it names "
        "(claimed_location_name, claimed_country), latitude/longitude only if the place is a "
        "well-known city or landmark you are sure of, the event date as YYYY-MM-DD "
        f"(reference date for 'today'/'now' is {reference.isoformat()}; 'yesterday'/'last night' is the day before; "
        "null if the claim gives no time), claimed_time_of_day, and claim_weather if the claim "
        "describes the weather. Use null when something is not stated. Do not guess."
    )


def geochrono_agent(state: InvestigationState) -> Dict[str, Any]:
    """LangGraph node: VLM scene reading vs Open-Meteo history and solar geometry."""
    try:
        claim = state["claim_text"]
        reference = _reference_date(state)
        visual = invoke_structured(
            _vision_prompt(claim, reference), GeoVisualAnalysis, image_path=Path(state["image_path"])
        )
        claimed = _parse_date(visual.claimed_date)
        errors: List[str] = []

        location: Optional[Dict[str, Any]] = None
        if visual.latitude is not None and visual.longitude is not None:
            location = {
                "name": visual.claimed_location_name,
                "country": visual.claimed_country,
                "latitude": visual.latitude,
                "longitude": visual.longitude,
                "source": "claim (model-resolved)",
            }
        elif visual.claimed_location_name or visual.claimed_country:
            language = state.get("language", "en")
            for name in (visual.claimed_location_name, visual.claimed_country):
                if not name:
                    continue
                try:
                    location = geocode(name, language)
                except Exception as exc:
                    errors.append(f"geocoding '{name}': {type(exc).__name__}: {exc}")
                if location:
                    break

        weather: Dict[str, Any]
        if location is None or claimed is None:
            missing = "الموقع" if location is None else "التاريخ"
            if location is None and claimed is None:
                missing = "الموقع والتاريخ"
            weather = {
                "status": "not_applicable",
                "reason_ar": f"تعذّر تحديد {missing} من الادعاء، فلم يُستعلم أرشيف Open-Meteo بدلاً من التخمين.",
            }
        elif claimed > datetime.now(timezone.utc).date():
            weather = {"status": "not_applicable", "reason_ar": "التاريخ المزعوم في المستقبل."}
        else:
            try:
                weather = fetch_weather(location["latitude"], location["longitude"], claimed)
            except Exception as exc:
                errors.append(f"open-meteo: {type(exc).__name__}: {exc}")
                weather = {"status": "unavailable", "reason_ar": "تعذّر الوصول إلى أرشيف Open-Meteo؛ بقيت الإشارات البصرية فقط."}

        w_flags = weather_flags(visual, weather)
        c_flags, sun_check = chrono_flags(visual, claimed, location["latitude"] if location else None)
        weather_contradiction = any(f["strength"] in {"moderate", "strong"} for f in w_flags)
        chrono_contradiction = any(f["strength"] in {"moderate", "strong"} for f in c_flags)
        confidence = 0.55 if weather.get("status") == "ok" else 0.3
        if any(f["strength"] == "strong" for f in w_flags + c_flags):
            confidence = max(confidence, 0.7)

        if weather_contradiction or chrono_contradiction:
            summary = "رُصدت تناقضات بين المشهد والادعاء: " + " ".join(f["explanation_ar"] for f in w_flags + c_flags)
        elif weather.get("status") == "ok":
            summary = (
                f"المشهد البصري لا يتعارض مع سجل الطقس في {location['name'] if location else 'الموقع'} "
                f"بتاريخ {claimed.isoformat() if claimed else ''} ({weather.get('weather_description_ar') or 'غير معروف'}). "
                "الاتساق لا يثبت صحة الادعاء."
            )
        else:
            summary = "لم تُرصد تناقضات، لكن المقارنة بسجل الطقس لم تُجرَ: " + str(weather.get("reason_ar", ""))

        report: Dict[str, Any] = {
            "status": "completed",
            "visual_cues": visual.model_dump(
                exclude={"claimed_location_name", "claimed_country", "latitude", "longitude", "claimed_date",
                         "claimed_time_of_day", "claim_weather"}
            ),
            "claimed_location": location
            or ({"name": visual.claimed_location_name, "country": visual.claimed_country} if visual.claimed_location_name else None),
            "claimed_date": claimed.isoformat() if claimed else None,
            "claimed_time_of_day": visual.claimed_time_of_day,
            "claim_weather": visual.claim_weather,
            "weather_archive": weather,
            "sun_check": sun_check,
            "contradictions": w_flags + c_flags,
            "weather_contradiction": weather_contradiction,
            "chrono_contradiction": chrono_contradiction,
            "confidence": confidence,
            "summary": summary,
            "limitations_ar": (
                "قراءة نموذج الرؤية للمشهد تقريبية وقد تخطئ في التفاصيل، وبيانات الطقس يومية لموقع واحد وقد "
                "تختلف عن نقطة التصوير. غياب التناقض لا يثبت صحة الادعاء."
            ),
            "errors": errors,
        }
        evidence = [
            f"geochrono: weather={weather.get('status')} weather_contradiction={weather_contradiction} "
            f"chrono_contradiction={chrono_contradiction}"
        ]
        evidence += injection_evidence("image signage", visual.signage_text)
        return {"geochrono_report": report, "evidence_log": evidence, "errors": [f"geochrono: {e}" for e in errors]}
    except Exception as exc:
        logger.exception("GeoChrono agent failed")
        return {
            "geochrono_report": failed_report("geochrono", exc),
            "errors": [f"geochrono: {type(exc).__name__}: {exc}"],
        }
