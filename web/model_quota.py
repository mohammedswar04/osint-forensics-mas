"""View-model of the admin dashboard's model panel: which model does what, and what is left today."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from config import TASK_TIERS, LLMRouter, Settings, get_settings
from core import llm_usage

Label = Tuple[str, str]  # (Arabic, English)

# Tasks by the name of their answer model.
TASK_LABELS: Dict[str, Label] = {
    "CaseContext": ("تحليل الموقف", "situation analysis"),
    "ClaimExtraction": ("استخراج الادعاءات", "claim extraction"),
    "SearchPlan": ("خطة البحث", "search plan"),
    "StoryMatches": ("مطابقة الأخبار", "same-story reports"),
    "StoryCheck": ("فحص تطابق القصة", "story check of image copies"),
    "RatingReading": ("قراءة تصنيفات مدققي الحقائق", "reading fact-checkers' ratings"),
    "ClaimAssessment": ("تقييم الادعاءات", "claim judgement"),
    "RedTeamOutput": ("الفريق الأحمر", "red team"),
    "ReportText": ("كتابة التقرير", "report writing"),
}
VISION_LABEL: Label = ("تحليل الصور", "image analysis")
STATE_LABELS: Dict[str, Label] = {
    "ok": ("يعمل", "working"),
    "": ("لم يُستخدم اليوم", "not used today"),
    "daily_limit": ("نفدت حصته اليوم", "daily quota spent"),
    "rate_limit": ("تجاوز حد السرعة", "rate limited"),
    "busy": ("مزدحم", "busy"),
    "timeout": ("لم يُجب في الوقت", "timed out"),
    "refused": ("رُفض المفتاح", "key refused"),
    "error": ("خطأ في آخر طلب", "last call failed"),
}


@lru_cache(maxsize=2)
def _roles(settings: Settings) -> Tuple[Dict[str, List[Label]], Dict[str, List[Label]]]:
    """Tasks each model is asked first for, and tasks it is a fallback for, read from the router."""
    router = LLMRouter(settings)
    chains = [(VISION_LABEL, router.chain_labels(vision=True))]
    chains += [(label, router.chain_labels(tier=TASK_TIERS.get(task, "default"))) for task, label in TASK_LABELS.items()]
    first: Dict[str, List[Label]] = {}
    backup: Dict[str, List[Label]] = {}
    for task_label, chain in chains:
        for position, backend in enumerate(chain):
            provider, _, models = backend.partition(":")
            for model in models.split("|"):
                (first if position == 0 else backup).setdefault(f"{provider}:{model}", []).append(task_label)
    return first, backup


def _models(settings: Settings, provider: str, ids: List[str], usage: Dict[str, llm_usage.ModelUsage]) -> List[Dict[str, Any]]:
    first, backup = _roles(settings)
    rows = []
    for model in dict.fromkeys(i for i in ids if i):
        used = usage.get(model, llm_usage.ModelUsage())
        key = f"{provider}:{model}"
        rows.append({
            "id": model, "first": first.get(key, []), "backup": backup.get(key, []),
            "answered": used.answered, "failed": used.failed,
            "state": used.last_state, "state_label": STATE_LABELS.get(used.last_state, STATE_LABELS["error"]),
        })
    return rows


def _pool(
    provider: str, name: str, unit: str, models: List[Dict[str, Any]], remaining: Optional[float], limit: Optional[int], exact: bool
) -> Dict[str, Any]:
    percent = None
    if remaining is not None and limit:
        remaining = max(0.0, min(float(remaining), float(limit)))
        percent = int(100 * remaining / limit)
    hours, minutes = divmod(llm_usage.seconds_to_reset(provider) // 60, 60)
    return {
        "provider": provider, "name": name, "unit": unit, "models": models, "limit": limit, "percent": percent,
        "exact": exact, "open": False, "remaining": int(remaining) if remaining is not None else None, "reset": (hours, minutes),
        "level": "none" if percent is None else "good" if percent >= 50 else "warn" if percent >= 20 else "bad",
    }


def model_quotas(settings: Optional[Settings] = None) -> Dict[str, Any]:
    """Quota pools of the configured providers, the providers without a key, and the local models."""
    s = settings or get_settings()
    pools: List[Dict[str, Any]] = []
    missing: List[str] = []

    if s.use_gemini:
        usage = llm_usage.usage_today("gemini")
        rows = _models(s, "gemini", [s.reasoning_model, s.vision_model, s.court_model], usage)
        # Another server with this key may have spent a quota, so Google is asked about the rest.
        unsure = [row["id"] for row in rows if not llm_usage.learned_quota("gemini", row["id"]).spent_today]
        with ThreadPoolExecutor(max_workers=3) as executor:
            is_open = dict(zip(unsure, executor.map(lambda model: llm_usage.gemini_quota_open(model, s.gemini_api_key), unsure)))
        for row in rows:
            learned = llm_usage.learned_quota("gemini", row["id"])
            limit = s.gemini_daily_limits.get(row["id"]) or learned.day_limit
            remaining = 0 if learned.spent_today else limit - row["answered"] if limit else None
            pools.append(_pool("gemini", row["id"].replace("-", " ").title(), "requests", [row], remaining, limit, learned.spent_today))
            pools[-1]["open"] = bool(is_open.get(row["id"]))
    else:
        missing.append("Google Gemini")

    if s.use_cloudflare:
        usage = llm_usage.usage_today("cloudflare")
        spent = llm_usage.learned_quota("cloudflare").spent_today
        neurons = llm_usage.CLOUDFLARE_DAILY_NEURONS
        left_neurons = 0 if spent else neurons - sum(u.neurons for u in usage.values())
        rows = _models(s, "cloudflare", [s.cloudflare_reasoning_model, s.cloudflare_light_model], usage)
        pools.append(_pool("cloudflare", "Cloudflare Workers AI", "neurons", rows, left_neurons, neurons, spent))
    else:
        missing.append("Cloudflare Workers AI")

    if s.use_openrouter:
        rows = _models(s, "openrouter", [*s.openrouter_text_models, *s.openrouter_vision_models], llm_usage.usage_today("openrouter"))
        reported = llm_usage.openrouter_free_requests(s.openrouter_base_url, s.openrouter_api_key)
        left, total = reported if reported else (None, None)
        pools.append(_pool("openrouter", "OpenRouter", "requests", rows, left, total, reported is not None))
    else:
        missing.append("OpenRouter")

    return {"pools": pools, "missing": missing, "local": _local_models(s)}


def _local_models(s: Settings) -> List[Dict[str, Any]]:
    from agents.forensics_agent import AI_DETECTOR_MODEL

    return [
        {"id": AI_DETECTOR_MODEL, "role": ("كشف الصور المولّدة", "AI-image detection")},
        {"id": s.embedding_model, "role": ("مطابقة النصوص في الذاكرة", "matching texts in the cache")},
        {"id": "EasyOCR", "role": ("قراءة النص داخل الصورة", "reading text in the image")},
    ]
