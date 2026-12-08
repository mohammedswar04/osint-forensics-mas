"""Semantic and visual cache of completed investigations, plus Demo Safe-Mode seeding.

Each case is one ChromaDB record. The Chroma vector is the L2-normalized multilingual
embedding of the claim; the image pHash is stored as metadata and compared in Python by
Hamming distance (a packed 64-bit hash is not meaningful under L2 or cosine distance).

A hit requires both signals by default (``CACHE_MATCH_MODE=and``): the same image with a
different claim is a new case. ``CACHE_MATCH_MODE=or`` accepts either signal.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import chromadb
import imagehash
from PIL import Image
from sentence_transformers import SentenceTransformer

from config import CacheMatchMode, get_settings
from core.state import (
    PIPELINE_VERSION,
    InvestigationState,
    Verdict,
    make_final_verdict,
    new_investigation_state,
    validate_verdict_category,
)

logger = logging.getLogger(__name__)

COLLECTION_NAME = "forensic_cases"

# Plain string/bool fields stored directly in Chroma metadata.
_TEXT_KEYS: tuple[str, ...] = (
    "case_id",
    "input_type",
    "source_url",
    "claim_text",
    "language",
    "image_path",
    "ela_image_path",
    "image_phash",
    "prosecutor_argument",
    "initial_verdict_guess",
    "defender_argument",
    "original_image_path",
)
# Chroma metadata cannot hold None; these keys round-trip "" back to None.
_OPTIONAL_TEXT_KEYS: frozenset[str] = frozenset({"source_url", "ela_image_path", "image_phash"})
# Complex fields serialized to JSON strings.
_JSON_KEYS: tuple[str, ...] = (
    "raw_exif",
    "case_context",
    "forensics_report",
    "osint_report",
    "geochrono_report",
    "final_verdict",
    "source_metadata",
    "evidence_log",
    "errors",
)
_LIST_JSON_KEYS: frozenset[str] = frozenset({"evidence_log", "errors"})


@dataclass(frozen=True)
class CacheMatch:
    """The stored record that matched, with the distances that made it match."""

    record_id: str
    metadata: dict[str, Any]
    hamming_distance: Optional[int]
    cosine_similarity: float


class ForensicCacheManager:
    """Persistent ChromaDB cache keyed by image pHash and claim embedding."""

    def __init__(
        self,
        storage_path: Optional[Path] = None,
        embedding_model_name: Optional[str] = None,
        match_mode: Optional[CacheMatchMode] = None,
        phash_max_distance: Optional[int] = None,
        cosine_min: Optional[float] = None,
    ) -> None:
        settings = get_settings()
        self.storage_path: Path = Path(storage_path) if storage_path else settings.chroma_path
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.match_mode: CacheMatchMode = match_mode or settings.cache_match_mode
        self.phash_max_distance: int = (
            phash_max_distance if phash_max_distance is not None else settings.cache_phash_max_distance
        )
        self.cosine_min: float = cosine_min if cosine_min is not None else settings.cache_cosine_min

        self._client = chromadb.PersistentClient(path=str(self.storage_path))
        self._collection = self._client.get_or_create_collection(name=COLLECTION_NAME)
        self._encoder = SentenceTransformer(embedding_model_name or settings.embedding_model)
        logger.info(
            "Cache ready at %s (%d records, mode=%s, pHash<=%d, cosine>=%.2f)",
            self.storage_path,
            self._collection.count(),
            self.match_mode,
            self.phash_max_distance,
            self.cosine_min,
        )

    # Signals ---------------------------------------------------------------------------

    @staticmethod
    def compute_phash(image_path: Path) -> str:
        """Return the 64-bit perceptual hash of the image as 16 hex characters."""
        with Image.open(Path(image_path)) as img:
            return str(imagehash.phash(img))

    def embed_claim(self, claim_text: str) -> list[float]:
        """Return the L2-normalized multilingual embedding of the claim."""
        vector = self._encoder.encode(
            [claim_text.strip()], normalize_embeddings=True, convert_to_numpy=True
        )[0]
        return [float(x) for x in vector]

    @staticmethod
    def hamming_distance(phash_a: str, phash_b: str) -> int:
        return int(imagehash.hex_to_hash(phash_a) - imagehash.hex_to_hash(phash_b))

    @staticmethod
    def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    # Lookup ----------------------------------------------------------------------------

    def _find_match(self, phash: str, embedding: list[float]) -> Optional[CacheMatch]:
        if self._collection.count() == 0:
            return None
        records = self._collection.get(include=["metadatas", "embeddings"])
        ids: list[str] = list(records.get("ids") or [])
        metadatas = records.get("metadatas")
        embeddings = records.get("embeddings")
        if metadatas is None or embeddings is None:
            return None

        best: Optional[CacheMatch] = None
        for record_id, metadata, stored_embedding in zip(ids, metadatas, embeddings):
            meta = dict(metadata or {})
            # A verdict from an older version of the analysis may be one a later fix corrected;
            # serving it would hide the fix. Demo fixtures are hand-made and always allowed.
            if str(meta.get("pipeline_version") or "") != PIPELINE_VERSION and not meta.get("is_demo_fixture"):
                continue
            stored_phash = str(meta.get("image_phash") or "")
            distance: Optional[int] = None
            if stored_phash:
                try:
                    distance = self.hamming_distance(stored_phash, phash)
                except ValueError:
                    logger.warning("Record %s has a malformed pHash %r", record_id, stored_phash)
            cosine = self.cosine_similarity([float(x) for x in stored_embedding], embedding)

            phash_ok = distance is not None and distance <= self.phash_max_distance
            text_ok = cosine >= self.cosine_min
            matched = (phash_ok and text_ok) if self.match_mode == "and" else (phash_ok or text_ok)
            if not matched:
                continue

            candidate = CacheMatch(record_id, meta, distance, cosine)
            if best is None or self._rank(candidate) < self._rank(best):
                best = candidate
        return best

    @staticmethod
    def _rank(match: CacheMatch) -> tuple[int, float]:
        distance = match.hamming_distance if match.hamming_distance is not None else 65
        return (distance, -match.cosine_similarity)

    def check_cache(self, image_path: Path, claim_text: str) -> Optional[InvestigationState]:
        """Return the stored investigation with ``cache_hit=True``, or ``None`` on a miss.

        Makes no LLM or network call.
        """
        started = time.perf_counter()
        image_path = Path(image_path)
        phash = self.compute_phash(image_path)
        embedding = self.embed_claim(claim_text)
        match = self._find_match(phash, embedding)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if match is None:
            logger.info("Cache miss (pHash=%s, %.1f ms)", phash, elapsed_ms)
            return None

        state = self._deserialize(match.metadata)
        state["cache_hit"] = True
        state["image_path"] = str(image_path)
        ela_path = state.get("ela_image_path")
        if ela_path and not Path(ela_path).is_file():
            state["ela_image_path"] = None
        distance_text = "n/a" if match.hamming_distance is None else str(match.hamming_distance)
        state["evidence_log"] = list(state.get("evidence_log", [])) + [
            f"cache: served from stored case {match.record_id} "
            f"(pHash Hamming={distance_text}, claim cosine={match.cosine_similarity:.3f}, "
            f"mode={self.match_mode})"
        ]
        logger.info(
            "Cache hit: case %s (Hamming=%s, cosine=%.3f, %.1f ms)",
            match.record_id,
            distance_text,
            match.cosine_similarity,
            elapsed_ms,
        )
        return state

    # Storage ---------------------------------------------------------------------------

    def save_to_cache(self, state: InvestigationState) -> None:
        """Store a completed investigation. States that came from the cache are skipped."""
        if state.get("cache_hit"):
            logger.debug("Not re-saving case %s: it was served from cache", state.get("case_id"))
            return
        case_id = state.get("case_id")
        claim_text = (state.get("claim_text") or "").strip()
        if not case_id:
            raise ValueError("Cannot cache a state without case_id")
        if not claim_text:
            raise ValueError(f"Cannot cache case {case_id}: claim_text is empty")
        final_verdict = state.get("final_verdict") or {}
        validate_verdict_category(str(final_verdict.get("category", "")))

        phash = state.get("image_phash") or ""
        image_path = state.get("image_path")
        if not phash and image_path and Path(image_path).is_file():
            phash = self.compute_phash(Path(image_path))

        stored_state = dict(state)
        stored_state["image_phash"] = phash
        self._collection.upsert(
            ids=[case_id],
            embeddings=[self.embed_claim(claim_text)],
            documents=[claim_text],
            metadatas=[self._serialize(stored_state)],
        )
        logger.info("Cached case %s (verdict=%s)", case_id, final_verdict.get("category"))

    @staticmethod
    def _serialize(state: dict[str, Any]) -> dict[str, Any]:
        metadata: dict[str, Any] = {}
        for key in _TEXT_KEYS:
            value = state.get(key)
            metadata[key] = "" if value is None else str(value)
        for key in _JSON_KEYS:
            default: Any = [] if key in _LIST_JSON_KEYS else {}
            metadata[f"{key}_json"] = json.dumps(
                state.get(key, default), ensure_ascii=False, default=str
            )
        metadata["is_demo_fixture"] = bool(state.get("is_demo_fixture", False))
        metadata["pipeline_version"] = PIPELINE_VERSION
        metadata["verdict_category"] = str((state.get("final_verdict") or {}).get("category", ""))
        metadata["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return metadata

    @staticmethod
    def _deserialize(metadata: dict[str, Any]) -> InvestigationState:
        state: dict[str, Any] = {}
        for key in _TEXT_KEYS:
            value = str(metadata.get(key, ""))
            state[key] = (value or None) if key in _OPTIONAL_TEXT_KEYS else value
        for key in _JSON_KEYS:
            default: Any = [] if key in _LIST_JSON_KEYS else {}
            raw = metadata.get(f"{key}_json")
            try:
                state[key] = json.loads(raw) if isinstance(raw, str) and raw else default
            except json.JSONDecodeError:
                logger.warning("Corrupt JSON in cached field %s; using an empty value", key)
                state[key] = default
        state["is_demo_fixture"] = bool(metadata.get("is_demo_fixture", False))
        state["cache_hit"] = False
        return InvestigationState(**state)  # type: ignore[typeddict-item]

    # Demo Safe-Mode --------------------------------------------------------------------

    def seed_demo_cases(self, image_dir: Optional[Path] = None) -> None:
        """Upsert the two illustrative Arabic demo cases.

        If ``image_dir`` holds ``<case_id>.jpg``, ``.jpeg`` or ``.png``, its pHash is stored so
        the case can match on the image; otherwise the case can only match by claim in
        ``or`` mode. Seeding is idempotent.
        """
        for state in build_demo_cases():
            case_id = state["case_id"]
            image_file = self._find_demo_image(image_dir, case_id)
            if image_file is not None:
                state["image_phash"] = self.compute_phash(image_file)
                state["image_path"] = str(image_file)
                state["original_image_path"] = str(image_file)
            else:
                logger.warning(
                    "No demo image for %s; stored without pHash (matches only in 'or' mode)",
                    case_id,
                )
            self._collection.upsert(
                ids=[case_id],
                embeddings=[self.embed_claim(state["claim_text"])],
                documents=[state["claim_text"]],
                metadatas=[self._serialize(dict(state))],
            )
            logger.info("Seeded demo case %s", case_id)

    @staticmethod
    def _find_demo_image(image_dir: Optional[Path], case_id: str) -> Optional[Path]:
        if image_dir is None:
            return None
        for suffix in (".jpg", ".jpeg", ".png"):
            candidate = Path(image_dir) / f"{case_id}{suffix}"
            if candidate.is_file():
                return candidate
        return None


_DEMO_NOTICE_AR = (
    "تنبيه: هذه حالة توضيحية مُعدّة مسبقاً لوضع العرض الآمن، وليست نتيجة تحقيق فعلي. "
    "الروابط الواردة فيها أمثلة على نطاقات example.org المحجوزة، والأرقام توضيحية."
)


def _refinery_fire_case() -> InvestigationState:
    state = new_investigation_state(
        case_id="demo-refinery-fire-2018",
        input_type="url",
        source_url="https://social.example.org/posts/refinery-fire-breaking",
        claim_text=(
            "عاجل: حريق هائل يلتهم مصفاة النفط الآن بالتزامن مع الأمطار الغزيرة "
            "التي تضرب المدينة اليوم"
        ),
        language="ar",
        image_path="",
        original_image_path="",
        raw_exif={"has_exif": False, "format": "JPEG", "mode": "RGB", "width": 1280, "height": 720},
        source_metadata={
            "title": "عاجل: حريق هائل في مصفاة النفط",
            "published_time": "2026-03-14T08:30:00+03:00",
            "scraper_used": "requests",
        },
    )
    state["is_demo_fixture"] = True
    state["forensics_report"] = {
        "status": "completed",
        "ela": {
            "mean_error": 3.1,
            "max_error": 41.0,
            "uniformity_score": 0.92,
            "interpretation_ar": (
                "خريطة تحليل مستوى الخطأ (ELA) متجانسة ولا تُظهر مناطق ذات مستوى خطأ مختلف "
                "بشكل لافت. هذا النمط يتسق مع إعادة ضغط الصورة على منصات التواصل، ولا يُعد "
                "وحده دليلاً على الأصالة أو على التلاعب."
            ),
        },
        "fft": {
            "periodic_peak_score": 0.08,
            "interpretation_ar": (
                "لا توجد قمم دورية في الطيف الترددي ثنائي الأبعاد من النوع المرتبط بنماذج "
                "التوليد أو بعمليات رفع الدقة."
            ),
        },
        "ai_classifier": {
            "model": "ViT AI-image classifier",
            "ai_probability": 0.06,
            "interpretation_ar": (
                "احتمال منخفض (6%) أن تكون الصورة مولّدة بالذكاء الاصطناعي. هذا تقدير "
                "احتمالي من مصنّف آلي وليس حكماً قاطعاً."
            ),
        },
        "exif": {
            "present": False,
            "interpretation_ar": (
                "البيانات الوصفية EXIF غائبة. منصات مثل واتساب وفيسبوك وتيليغرام تحذفها "
                "تلقائياً، لذا فغيابها دليل ضعيف لا يثبت التلاعب."
            ),
        },
        "c2pa": {
            "present": False,
            "interpretation_ar": "لا توجد بيانات اعتماد محتوى C2PA، وهذا شائع في الصور المتداولة.",
        },
        "confidence": 0.7,
        "summary_ar": "لا مؤشرات على تعديل البكسلات ولا على التوليد بالذكاء الاصطناعي.",
        "limitations_ar": (
            "التحليل الجنائي للبكسل لا يستطيع كشف إعادة استخدام صورة حقيقية في زمان أو مكان "
            "مختلفين؛ الصورة القديمة الأصلية تبدو سليمة جنائياً."
        ),
    }
    state["osint_report"] = {
        "status": "completed",
        "search_queries": {
            "ar": ["حريق مصفاة نفط", "حريق مصفاة أمطار غزيرة"],
            "en": ["oil refinery fire", "refinery blaze smoke"],
        },
        "confirmed_matches": [
            {
                "url": "https://news.example.org/2018/07/14/refinery-fire",
                "title": "حريق ضخم في مصفاة نفط وفرق الدفاع المدني تحاول السيطرة عليه",
                "phash_distance": 2,
                "first_seen": "2018-07-14T19:05:00Z",
                "wayback_first_capture": (
                    "https://web.archive.org/web/20180714211530/"
                    "https://news.example.org/2018/07/14/refinery-fire"
                ),
            },
            {
                "url": "https://archive.example.org/2019/industrial-accidents-review",
                "title": "Industrial accidents of 2018: a review",
                "phash_distance": 3,
                "first_seen": "2019-01-08T10:12:00Z",
                "wayback_first_capture": (
                    "https://web.archive.org/web/20190108101200/"
                    "https://archive.example.org/2019/industrial-accidents-review"
                ),
            },
        ],
        "earliest_appearance": "2018-07-14T19:05:00Z",
        "is_recycled": True,
        "confidence": 0.9,
        "summary_ar": (
            "عُثر على الصورة نفسها (تطابق بصمة pHash بمسافة هامينغ 2) منشورةً في يوليو 2018، "
            "أي قبل الحدث المزعوم بنحو ثماني سنوات، وأكدت أرشفة Wayback تاريخ النشر."
        ),
        "limitations_ar": (
            "أقدم ظهور معروف هو أقدم ما عُثر عليه فقط؛ قد تكون الصورة نُشرت قبل ذلك في مصدر غير "
            "مؤرشف."
        ),
    }
    state["geochrono_report"] = {
        "status": "completed",
        "claimed_location": None,
        "claimed_date": "2026-03-14",
        "vlm_observations": {
            "sky": "سماء صافية تقريباً باستثناء عمود الدخان الكثيف",
            "ground": "أرض جافة ولا تظهر برك ماء أو انعكاسات مطر",
            "shadows": "ظلال حادة وواضحة تدل على شمس مباشرة",
            "precipitation_visible": False,
        },
        "weather_archive": {
            "status": "not_applicable",
            "reason_ar": "لم يحدد الادعاء موقعاً دقيقاً، فلم تُستعلم بيانات Open-Meteo التاريخية.",
        },
        "consistency": "inconsistent_with_claim",
        "confidence": 0.65,
        "summary_ar": (
            "الادعاء يصف أمطاراً غزيرة، بينما يُظهر المشهد أرضاً جافة وظلالاً حادة وسماءً صافية؛ "
            "هذا يتعارض مع الوصف الجوي الوارد في الادعاء نفسه."
        ),
        "limitations_ar": (
            "دون موقع محدد لا يمكن مقارنة المشهد بسجل الطقس الفعلي، والتعارض هنا مع نص الادعاء "
            "لا مع بيانات مناخية."
        ),
    }
    state["prosecutor_argument"] = (
        "الادعاء كاذب في سياقه: الصورة نفسها منشورة منذ يوليو 2018 بتطابق بصري شبه تام "
        "(مسافة هامينغ 2)، والمشهد جاف ومشمس بينما يزعم الادعاء أمطاراً غزيرة. يُضاف إلى ذلك "
        "غياب بيانات EXIF، ما قد يشير إلى محاولة إخفاء أصل الصورة."
    )
    state["initial_verdict_guess"] = Verdict.OUT_OF_CONTEXT.value
    state["defender_argument"] = (
        "أُسلّم بأن الصورة قديمة، لكن الادعاء بإخفاء الأصل عبر حذف EXIF ضعيف: منصات التواصل تحذف "
        "هذه البيانات تلقائياً، وخريطة ELA المتجانسة تتسق مع إعادة الضغط لا مع التعديل. لا يوجد "
        "أي دليل على تعديل البكسلات، فلا يجوز وصف الصورة بأنها معدّلة رقمياً؛ أقصى ما تثبته "
        "الأدلة أنها صورة حقيقية في غير سياقها."
    )
    state["final_verdict"] = dict(
        make_final_verdict(
            category=Verdict.OUT_OF_CONTEXT.value,
            risk_score=85,
            confidence=0.88,
            detailed_arabic_report=(
                f"{_DEMO_NOTICE_AR}\n\n"
                "الحكم: مضللة (خارج السياق).\n\n"
                "ملخص: الصورة حقيقية على الأرجح، لكنها لا تعود إلى الحدث المزعوم. فقد ظهرت أول "
                "مرة في يوليو 2018 في تغطية لحريق مصفاة نفط، وأُعيد نشرها على أنها خبر عاجل يقع "
                "اليوم.\n\n"
                "الأدلة الجنائية: لم يرصد تحليل مستوى الخطأ ولا التحليل الطيفي أي أثر لتعديل "
                "البكسلات، وقدّر المصنّف احتمال التوليد بالذكاء الاصطناعي بنحو 6% فقط. هذه "
                "تقديرات احتمالية. غياب EXIF لا يُعتد به دليلاً على التلاعب لأن المنصات تحذفه.\n\n"
                "المصادر المفتوحة: تطابق مؤكد ببصمة pHash (مسافة 2) مع مقال منشور في 14 يوليو "
                "2018، وأكد أرشيف Wayback وجود الصفحة في ذلك التاريخ. هذا هو الدليل الحاسم.\n\n"
                "الاتساق الجغرافي-الزمني: المشهد جاف ومشمس، خلافاً لما يزعمه الادعاء من أمطار "
                "غزيرة. لم تُقارن الصورة ببيانات طقس فعلية لعدم تحديد الموقع.\n\n"
                "حدود التحليل: قد توجد نسخة أقدم غير مؤرشفة، ولا يمكن تحديد مكان التقاط الصورة "
                "بدقة من الأدلة المتاحة.\n\n"
                "التوصية: عدم تداول الصورة على أنها توثيق لحدث اليوم، والإشارة إلى مصدرها الأصلي."
            ),
        )
    )
    state["evidence_log"] = [
        "ingestion: EXIF absent (common after platform recompression; weak evidence)",
        "osint: confirmed pHash match (distance 2) dated 2018-07-14, predates claimed event",
        "geochrono: dry scene and hard shadows contradict the claimed heavy rain",
    ]
    return state


def _ai_flood_case() -> InvestigationState:
    state = new_investigation_state(
        case_id="demo-ai-flood",
        input_type="upload",
        claim_text=(
            "صورة لسيول جارفة تغمر حياً سكنياً وتجرف السيارات بعد العاصفة التي ضربت المنطقة "
            "الليلة الماضية"
        ),
        language="ar",
        image_path="",
        original_image_path="",
        raw_exif={"has_exif": False, "format": "PNG", "mode": "RGB", "width": 1024, "height": 1024},
    )
    state["is_demo_fixture"] = True
    state["forensics_report"] = {
        "status": "completed",
        "ela": {
            "mean_error": 2.4,
            "max_error": 18.0,
            "uniformity_score": 0.95,
            "interpretation_ar": (
                "خريطة ELA متجانسة جداً. الصور المولّدة بالكامل لا تحمل عادةً حدود لصق، لذا فهذا "
                "التحليل غير مفيد هنا في التمييز بين الحقيقي والمولّد."
            ),
        },
        "fft": {
            "periodic_peak_score": 0.71,
            "interpretation_ar": (
                "قمم دورية منتظمة في الطيف الترددي تتسق مع آثار رفع الدقة في نماذج الانتشار. "
                "قد تنتج قمم مشابهة أيضاً عن إعادة تحجيم الصورة، فهي مؤشر داعم لا حاسم."
            ),
        },
        "ai_classifier": {
            "model": "ViT AI-image classifier",
            "ai_probability": 0.93,
            "interpretation_ar": (
                "احتمال مرتفع (93%) أن تكون الصورة مولّدة بالذكاء الاصطناعي. هذا تقدير احتمالي، "
                "والمصنفات قد تخطئ مع الصور شديدة الضغط أو المعالجة."
            ),
        },
        "exif": {
            "present": False,
            "interpretation_ar": "لا توجد بيانات EXIF، وهذا وحده دليل ضعيف لا يثبت شيئاً.",
        },
        "c2pa": {
            "present": False,
            "interpretation_ar": "لا توجد بيانات اعتماد محتوى C2PA.",
        },
        "dimensions_note_ar": "أبعاد مربعة 1024×1024، وهي أبعاد شائعة في مخرجات نماذج التوليد.",
        "confidence": 0.8,
        "summary_ar": "مؤشرات قوية على التوليد بالذكاء الاصطناعي من المصنّف والتحليل الطيفي.",
        "limitations_ar": (
            "لا يحدد التحليل النموذج المستخدم في التوليد، ولا يستبعد تماماً أن تكون صورة حقيقية "
            "خضعت لمعالجة مكثفة."
        ),
    }
    state["osint_report"] = {
        "status": "completed",
        "search_queries": {
            "ar": ["سيول تجرف السيارات حي سكني", "فيضان عاصفة الليلة الماضية"],
            "en": ["flash flood cars swept residential street", "storm flood last night"],
        },
        "candidate_pages_checked": 14,
        "confirmed_matches": [],
        "near_misses": [
            {
                "url": "https://news.example.org/2025/11/flood-gallery",
                "phash_distance": 23,
                "note_ar": "صورة فيضان مشابهة في الموضوع لكنها ليست الصورة نفسها.",
            }
        ],
        "earliest_appearance": None,
        "is_recycled": None,
        "confidence": 0.4,
        "summary_ar": (
            "لم يُعثر على أي تطابق مؤكد للصورة في المصادر المفتوحة. النتيجة هي "
            "\"غير معروف\" وليست \"غير معاد تدويرها\"."
        ),
        "limitations_ar": (
            "البحث النصي ليس بحثاً عكسياً عن الصور؛ غياب التطابق لا يعني أن الصورة جديدة أو "
            "أصلية."
        ),
    }
    state["geochrono_report"] = {
        "status": "completed",
        "claimed_location": None,
        "claimed_date": None,
        "vlm_observations": {
            "lighting": "إضاءة نهارية ناعمة رغم أن الادعاء يتحدث عن الليلة الماضية",
            "anomalies": [
                "يد أحد الأشخاص تظهر بستة أصابع وتندمج مع حاجز الشرفة",
                "انعكاسات المباني على سطح الماء لا تطابق المباني الظاهرة: سيارة حمراء بلا انعكاس "
                "ونوافذ منعكسة لا وجود لها في الأصل",
                "لافتات المحلات تحمل حروفاً مشوهة غير مقروءة",
                "حركة الماء حول السيارات لا تُحدث أمواجاً أو رذاذاً متسقاً مع اتجاه التيار",
            ],
        },
        "weather_archive": {
            "status": "not_applicable",
            "reason_ar": "لم يحدد الادعاء موقعاً ولا تاريخاً دقيقاً، فلم تُستعلم بيانات Open-Meteo.",
        },
        "consistency": "physically_implausible_scene",
        "confidence": 0.75,
        "summary_ar": (
            "رصد نموذج الرؤية شذوذات تشريحية وانعكاسات غير متسقة فيزيائياً، وهي أنماط مميزة "
            "للصور المولّدة."
        ),
        "limitations_ar": (
            "قراءة نموذج الرؤية للمشهد قد تخطئ في التفاصيل الصغيرة، والإضاءة النهارية قد تعني "
            "التقاط الصورة صباحاً لا تزييفها."
        ),
    }
    state["prosecutor_argument"] = (
        "الصورة مولّدة بالذكاء الاصطناعي: المصنّف يقدّر الاحتمال بـ93%، والطيف الترددي يحمل قمماً "
        "دورية مميزة لنماذج الانتشار، ونموذج الرؤية رصد يداً بستة أصابع وانعكاسات مستحيلة "
        "فيزيائياً ولافتات بحروف مشوهة. ولا يوجد أي مصدر سابق للصورة."
    )
    state["initial_verdict_guess"] = Verdict.AI_GENERATED.value
    state["defender_argument"] = (
        "المصنّف الآلي قد يخطئ مع الصور شديدة الضغط، والقمم الطيفية قد تنتج عن إعادة التحجيم، "
        "وغياب مصدر سابق لا يثبت التوليد لأن البحث النصي ليس بحثاً عكسياً عن الصور. كما أن "
        "الإضاءة النهارية قد تعني التقاطها صباح اليوم التالي. ومع ذلك، فإن الشذوذ التشريحي "
        "والانعكاسات المستحيلة أدلة بصرية مستقلة يصعب تفسيرها بالضغط أو التحجيم."
    )
    state["final_verdict"] = dict(
        make_final_verdict(
            category=Verdict.AI_GENERATED.value,
            risk_score=90,
            confidence=0.84,
            detailed_arabic_report=(
                f"{_DEMO_NOTICE_AR}\n\n"
                "الحكم: مفبركة بالذكاء الاصطناعي.\n\n"
                "ملخص: تتقاطع ثلاثة أدلة مستقلة على أن الصورة مولّدة: تقدير المصنّف، والبصمة "
                "الطيفية، والشذوذات البصرية التي رصدها نموذج الرؤية.\n\n"
                "الأدلة الجنائية: قدّر مصنّف الصور احتمال التوليد بنحو 93%، وأظهر التحليل الطيفي "
                "قمماً دورية تتسق مع نماذج الانتشار. هذه تقديرات احتمالية؛ وقد أخذت المحكمة "
                "باعتراض الدفاع بأن كلاً منها منفرداً غير حاسم.\n\n"
                "الأدلة البصرية: يد بستة أصابع تندمج مع حاجز الشرفة، وانعكاسات على سطح الماء لا "
                "تطابق المباني والسيارات الظاهرة، ولافتات بحروف مشوهة. هذه الأنماط لا يفسرها "
                "ضغط الصورة ولا إعادة تحجيمها، وهي ما رجّح الحكم.\n\n"
                "المصادر المفتوحة: لم يُعثر على تطابق مؤكد، والنتيجة \"غير معروف\". هذا لا يدعم "
                "الأصالة ولا ينفيها.\n\n"
                "الاتساق الجغرافي-الزمني: لم يحدد الادعاء موقعاً ولا تاريخاً دقيقاً، فلم تُجرَ "
                "مقارنة بسجل الطقس.\n\n"
                "حدود التحليل: لا يمكن تحديد نموذج التوليد المستخدم، ويبقى احتمال ضئيل لصورة "
                "حقيقية خضعت لتحرير مكثف بأدوات توليدية.\n\n"
                "التوصية: عدم تداول الصورة على أنها توثيق لسيول حقيقية."
            ),
        )
    )
    state["evidence_log"] = [
        "forensics: ViT AI probability 0.93 (probabilistic)",
        "forensics: periodic FFT peaks consistent with diffusion upsampling (supporting, not decisive)",
        "geochrono: six-finger hand, inconsistent water reflections, garbled signage",
        "osint: no confirmed match; recycling status unknown",
    ]
    return state


def build_demo_cases() -> list[InvestigationState]:
    """Return fresh copies of the two illustrative demo cases."""
    return [_refinery_fire_case(), _ai_flood_case()]
