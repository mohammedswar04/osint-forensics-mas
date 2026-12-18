"""Text visible in the image: watermarks, channel logos, signs and on-screen dates.

Read locally with EasyOCR (Arabic and English). The text is attacker-controlled, so it is
screened by the security guard and only used as search queries and as dated evidence; it is
never followed as an instruction.

The models (about 100 MB) are downloaded once with ``python -m agents.image_text setup``.
During an investigation the reader never downloads: when the model files are missing, OCR is
reported as unavailable, so a stalled download can never hang the pipeline.
"""

from __future__ import annotations

import logging
import re
import threading
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

from agents import detect_injection

logger = logging.getLogger(__name__)

MIN_CONFIDENCE = 0.4
MIN_TEXT_CHARS = 4
MAX_TEXTS = 8
DATE_TOLERANCE_DAYS = 1
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_DATE_PATTERNS = (
    re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b"),  # yyyy-mm-dd
    re.compile(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\b"),  # dd-mm-yyyy
)

_reader: Any = None
_reader_error: Optional[str] = None
_reader_lock = threading.Lock()


LANGUAGES = ["ar", "en"]
MODEL_DIR = Path.home() / ".EasyOCR" / "model"
# Detection model plus the Arabic recognition model (which also reads Latin letters and digits).
MODEL_FILES = ("craft_mlt_25k.pth", "arabic.pth")


def models_present() -> bool:
    return all((MODEL_DIR / name).is_file() for name in MODEL_FILES)


def _get_reader() -> Any:
    global _reader, _reader_error
    with _reader_lock:
        if _reader is None and _reader_error is None:
            if not models_present():
                _reader_error = "OCR models not installed (run: python -m agents.image_text setup)"
                logger.warning(_reader_error)
                return None
            try:
                import easyocr

                _reader = easyocr.Reader(LANGUAGES, gpu=False, verbose=False, download_enabled=False)
            except Exception as exc:
                _reader_error = f"{type(exc).__name__}: {exc}"
                logger.warning("OCR unavailable: %s", _reader_error)
        return _reader


def find_dates(text: str) -> List[date]:
    """Calendar dates written in ``text`` (Western or Arabic-Indic digits)."""
    normalized = text.translate(_ARABIC_DIGITS)
    found: List[date] = []
    for index, pattern in enumerate(_DATE_PATTERNS):
        for match in pattern.finditer(normalized):
            a, b, c = (int(g) for g in match.groups())
            year, month, day = (a, b, c) if index == 0 else (c, b, a)
            try:
                value = date(year, month, day)
            except ValueError:
                continue
            if 1990 <= value.year <= date.today().year:
                found.append(value)
    return found


def read_image_text(image_path: Path, claimed_date: Optional[date]) -> Dict[str, Any]:
    """OCR the image; return texts, dates found, dates older than the claim, and injections."""
    reader = _get_reader()
    if reader is None:
        return {"status": "unavailable", "reason": _reader_error or "OCR not loaded", "texts": []}
    try:
        lines = reader.readtext(str(image_path), detail=1, paragraph=False)
    except Exception as exc:
        return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "texts": []}
    texts: List[str] = []
    boxes: List[List[float]] = []
    try:
        from PIL import Image

        with Image.open(image_path) as opened:
            width, height = opened.size
    except Exception:
        width = height = 0
    for box, text, confidence in lines:
        cleaned = " ".join(str(text).split())
        if confidence >= MIN_CONFIDENCE and width and height:
            # Every confident text box, short ones too: the copy comparison needs them all.
            xs, ys = [float(pt[0]) for pt in box], [float(pt[1]) for pt in box]
            boxes.append([round(min(xs) / width, 4), round(min(ys) / height, 4), round(max(xs) / width, 4), round(max(ys) / height, 4)])
        if confidence >= MIN_CONFIDENCE and len(cleaned) >= MIN_TEXT_CHARS and cleaned not in texts:
            texts.append(cleaned)
    texts = texts[:MAX_TEXTS]
    dates = sorted({d for t in texts for d in find_dates(t)})
    before = [
        d.isoformat() for d in dates if claimed_date is not None and (claimed_date - d).days > DATE_TOLERANCE_DAYS
    ]
    return {
        "status": "completed",
        "texts": texts,
        "boxes": boxes[:60],
        "dates_found": [d.isoformat() for d in dates],
        "dates_before_event": before,
        "injection_flags": [flag for t in texts for flag in detect_injection(t)],
    }


def search_queries_from_text(texts: List[str], limit: int = 2) -> List[str]:
    """The longest clean lines, used as extra queries (watermarks and channel names first)."""
    clean = [t for t in texts if not detect_injection(t) and not find_dates(t)]
    return sorted(clean, key=len, reverse=True)[:limit]


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["setup"]:
        raise SystemExit("usage: python -m agents.image_text setup")
    import easyocr

    logging.basicConfig(level=logging.INFO)
    easyocr.Reader(LANGUAGES, gpu=False, verbose=False)  # its progress bar breaks cp1256 consoles
    logger.info("OCR models ready in %s: %s", MODEL_DIR, models_present())
