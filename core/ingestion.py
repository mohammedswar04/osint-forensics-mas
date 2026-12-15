"""Media ingestion: URL scraping, image verification, EXIF extraction and sanitization.

Order matters. Raw EXIF is read *before* the image is re-encoded into a clean pixel-only
copy, and the untouched original bytes are kept next to it because re-encoding destroys the
ELA and FFT signals the forensics agent needs.
"""

from __future__ import annotations

import logging
import re
import shutil
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import get_settings
from core.state import Language, new_case_id, new_investigation_state

logger = logging.getLogger(__name__)

ARABIC_RANGE_START = "؀"
ARABIC_RANGE_END = "ۿ"
ARABIC_SHARE_THRESHOLD = 0.30

MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_HTML_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 60_000_000
MAX_CANDIDATES = 6
MIN_RENDERED_IMAGE_SIDE = 200
MAX_EXIF_STRING = 2000
MAX_CLAIM_CHARS = 2000

SUPPORTED_FORMATS: frozenset[str] = frozenset({"JPEG", "MPO", "PNG", "WEBP", "GIF", "BMP", "TIFF"})
FORMAT_SUFFIX: Dict[str, str] = {
    "JPEG": ".jpg",
    "MPO": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "GIF": ".gif",
    "BMP": ".bmp",
    "TIFF": ".tif",
}
TIMESTAMP_TAGS: frozenset[str] = frozenset(
    {
        "DateTime",
        "DateTimeOriginal",
        "DateTimeDigitized",
        "OffsetTime",
        "OffsetTimeOriginal",
        "OffsetTimeDigitized",
        "SubsecTime",
        "SubsecTimeOriginal",
        "SubsecTimeDigitized",
        "GPSDateStamp",
        "GPSTimeStamp",
    }
)
# Binary or structural entries in Image.info that are not human-readable text.
_BINARY_INFO_KEYS: frozenset[str] = frozenset(
    {"exif", "icc_profile", "xmp", "dpi", "jfif", "jfif_version", "jfif_unit", "jfif_density",
     "adobe", "adobe_transform", "progressive", "progression", "transparency", "gamma",
     "duration", "loop", "background", "version", "extension", "mp", "mpoffset"}
)
_USER_COMMENT_PREFIXES: Tuple[Tuple[bytes, str], ...] = (
    (b"ASCII\x00\x00\x00", "ascii"),
    (b"UNICODE\x00", "utf-16"),
    (b"JIS\x00\x00\x00\x00\x00", "shift_jis"),
    (b"\x00\x00\x00\x00\x00\x00\x00\x00", "utf-8"),
)
_LARGEST_IMAGES_JS = f"""
() => Array.from(document.images)
  .filter(i => i.naturalWidth >= {MIN_RENDERED_IMAGE_SIDE} && i.naturalHeight >= {MIN_RENDERED_IMAGE_SIDE})
  .sort((a, b) => b.naturalWidth * b.naturalHeight - a.naturalWidth * a.naturalHeight)
  .slice(0, {MAX_CANDIDATES})
  .map(i => i.currentSrc || i.src)
"""
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_WHITESPACE_RE = re.compile(r"\s+")

# Social platforms answer anonymous requests with a login page that has valid OpenGraph
# tags (title, description, promo image). Without these checks that page is analysed as
# if it were the post. Path markers are matched against the final URL after redirects.
_LOGIN_PATH_MARKERS: Tuple[str, ...] = (
    "/login",
    "login.php",
    "/checkpoint",
    "/accounts/login",
    "/i/flow/login",
    "/authwall",
    "/signin",
    "/sign_in",
    "/uas/login",
)
_LOGIN_TEXT_RE = re.compile(
    "|".join(
        (
            r"\blog\s*in(?:to)?\s+(?:to\s+)?(?:facebook|instagram|x|twitter|linkedin|threads|tiktok)\b",
            r"\bfacebook\s*[-–—|]\s*log\s*in\b",
            r"\blog\s*in\s+or\s+sign\s+up\b",
            r"\bsign\s*in\s+to\s+continue\b",
            r"\blogin\s*[•·]\s*instagram\b",
            r"\bsee\s+posts,\s+photos\s+and\s+more\s+on\s+facebook\b",
            r"تسجيل\s+الدخول\s+(?:إلى|الى)\s+(?:فيسبوك|فيس\s*بوك|إنستغرام|انستغرام|إكس|تويتر)",
            r"(?:سجّل|سجل)\s+(?:الدخول|دخولك)\s+(?:إلى|الى)\s+(?:فيسبوك|فيس\s*بوك)",
        )
    ),
    re.IGNORECASE,
)


class IngestionError(Exception):
    """Raised when an input cannot be turned into a usable, sanitized image."""


class LoginWallError(IngestionError):
    """Raised when every scraper reached a login page instead of the post itself."""


def detect_login_wall(found: Dict[str, Any]) -> Optional[str]:
    """Return why ``found`` (one scraper's metadata) looks like a login page, or ``None``.

    Checks the final URL after redirects and the canonical URL for login paths, then the
    title and description for the wording platforms use on their login pages.
    """
    for key in ("final_url", "canonical_url"):
        path = urlparse(str(found.get(key) or "")).path.lower()
        for marker in _LOGIN_PATH_MARKERS:
            if marker in path:
                return f"{key} path contains {marker!r}"
    for key in ("title", "description"):
        text = str(found.get(key) or "")
        match = _LOGIN_TEXT_RE.search(text)
        if match:
            return f"{key} reads like a login page ({match.group(0)!r})"
    return None


def detect_language(text: str) -> Language:
    """Return ``"ar"`` when Arabic letters exceed 30% of alphabetic characters."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return "en"
    arabic = sum(1 for ch in letters if ARABIC_RANGE_START <= ch <= ARABIC_RANGE_END)
    return "ar" if arabic / len(letters) > ARABIC_SHARE_THRESHOLD else "en"


# EXIF decoding helpers -------------------------------------------------------------------


def _clean_text(value: str) -> str:
    text = value.replace("\x00", "").strip()
    if len(text) > MAX_EXIF_STRING:
        return text[:MAX_EXIF_STRING] + "…"
    return text


def _decode_bytes(value: bytes, tag_name: str = "") -> str:
    if tag_name == "UserComment":
        for prefix, encoding in _USER_COMMENT_PREFIXES:
            if value.startswith(prefix):
                return _clean_text(value[len(prefix):].decode(encoding, errors="replace"))
    for encoding in ("utf-8", "ascii"):
        try:
            decoded = value.decode(encoding)
        except UnicodeDecodeError:
            continue
        if decoded.replace("\x00", "").isprintable() or not decoded.strip("\x00"):
            return _clean_text(decoded)
    return f"<binary {len(value)} bytes>"


def _json_safe(value: Any, tag_name: str = "") -> Any:
    """Convert a Pillow EXIF value into something ``json.dumps`` accepts."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else None
    if isinstance(value, str):
        return _clean_text(value)
    if isinstance(value, (bytes, bytearray)):
        # Single-byte BYTE tags (e.g. GPSAltitudeRef) are flags, not text.
        if len(value) == 1 and not chr(value[0]).isprintable():
            return value[0]
        return _decode_bytes(bytes(value), tag_name)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(v, tag_name) for v in value]
    numerator = getattr(value, "numerator", None)
    denominator = getattr(value, "denominator", None)
    if numerator is not None and denominator is not None:
        return None if denominator == 0 else float(numerator) / float(denominator)
    return _clean_text(str(value))


def _dms_to_decimal(dms: Any, ref: Any) -> Optional[float]:
    if not isinstance(dms, list) or len(dms) != 3:
        return None
    if any(not isinstance(part, (int, float)) for part in dms):
        return None
    degrees, minutes, seconds = (float(part) for part in dms)
    decimal = degrees + minutes / 60.0 + seconds / 3600.0
    if isinstance(ref, str) and ref.strip().upper() in {"S", "W"}:
        decimal = -decimal
    return round(decimal, 6)


def extract_exif(img: Image.Image) -> Dict[str, Any]:
    """Decode all EXIF tags (base, Exif, GPS and Interop IFDs) into a JSON-safe dict."""
    exif = img.getexif()
    tags: Dict[str, Any] = {}
    gps: Dict[str, Any] = {}

    pointer_tags = {int(ExifTags.IFD.Exif), int(ExifTags.IFD.GPSInfo), int(ExifTags.IFD.Interop)}
    for tag_id, value in exif.items():
        if tag_id in pointer_tags:
            continue
        name = ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")
        tags[name] = _json_safe(value, name)

    for ifd in (ExifTags.IFD.Exif, ExifTags.IFD.Interop):
        try:
            sub_ifd = exif.get_ifd(ifd)
        except (KeyError, ValueError, OSError):
            continue
        for tag_id, value in sub_ifd.items():
            name = ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")
            if name == "MakerNote":
                tags[name] = f"<binary {len(value)} bytes>" if isinstance(value, bytes) else "<present>"
                continue
            tags[name] = _json_safe(value, name)

    try:
        gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
    except (KeyError, ValueError, OSError):
        gps_ifd = {}
    for tag_id, value in gps_ifd.items():
        name = ExifTags.GPSTAGS.get(tag_id, f"GPSTag_{tag_id}")
        gps[name] = _json_safe(value, name)

    result: Dict[str, Any] = {
        "has_exif": bool(tags or gps),
        "format": img.format,
        "mode": img.mode,
        "width": img.width,
        "height": img.height,
        "tags": tags,
        "gps": gps,
        "timestamps": {k: v for k, v in {**tags, **gps}.items() if k in TIMESTAMP_TAGS},
    }

    latitude = _dms_to_decimal(gps.get("GPSLatitude"), gps.get("GPSLatitudeRef"))
    longitude = _dms_to_decimal(gps.get("GPSLongitude"), gps.get("GPSLongitudeRef"))
    if latitude is not None and longitude is not None:
        gps_decimal: Dict[str, Any] = {"latitude": latitude, "longitude": longitude}
        altitude = gps.get("GPSAltitude")
        if isinstance(altitude, (int, float)):
            below_sea = gps.get("GPSAltitudeRef") in (1, "1")
            gps_decimal["altitude_m"] = -float(altitude) if below_sea else float(altitude)
        result["gps_decimal"] = gps_decimal

    container_text = {
        str(key): _json_safe(value, str(key))
        for key, value in img.info.items()
        if str(key).lower() not in _BINARY_INFO_KEYS and isinstance(value, (str, bytes))
    }
    if container_text:
        result["container_text"] = container_text
    return result


# Ingestor --------------------------------------------------------------------------------


_JSON_LD_PUBLISHED_RE = re.compile(r'"datePublished"\s*:\s*"([^"]{10,40})"')


def _json_ld_published(soup: BeautifulSoup) -> List[str]:
    """``datePublished`` from the page's JSON-LD (BBC declares its date only there)."""
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        found = _JSON_LD_PUBLISHED_RE.search(script.string or script.get_text() or "")
        if found:
            return [found.group(1)]
    return []


class MediaIngestor:
    """Turns an upload or a post URL into a sanitized case workspace and initial state."""

    def __init__(self, workspace_root: Optional[Path] = None, request_timeout: float = 20.0) -> None:
        self.workspace_root: Path = (
            Path(workspace_root) if workspace_root else get_settings().temp_workspace_path
        )
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.request_timeout = request_timeout
        self._session = self._build_session()

    @staticmethod
    def _build_session() -> requests.Session:
        retry = Retry(
            total=2,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET", "HEAD"}),
            raise_on_status=False,
        )
        session = requests.Session()
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        session.headers.update(
            {
                "User-Agent": _USER_AGENT,
                "Accept-Language": "ar,en;q=0.8",
            }
        )
        return session

    def create_case_workspace(self, case_id: Optional[str] = None) -> Tuple[str, Path]:
        """Create ``temp_workspace/{case_id}/`` and return the id and the folder."""
        case_id = case_id or new_case_id()
        case_dir = self.workspace_root / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        return case_id, case_dir

    # Public entry points -----------------------------------------------------------------

    def ingest_from_upload(self, file_path: Path, claim_text: str) -> Dict[str, Any]:
        """Ingest a local image file with the user's claim."""
        file_path = Path(file_path)
        if not file_path.is_file():
            raise IngestionError(f"Uploaded file not found: {file_path}")
        if file_path.stat().st_size > MAX_IMAGE_BYTES:
            raise IngestionError(f"Uploaded file exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB")
        claim = self._normalize_claim(claim_text)
        if not claim:
            raise IngestionError("A claim text is required for uploads")

        case_id, case_dir = self.create_case_workspace()
        suffix = file_path.suffix.lower() or ".img"
        original_path = case_dir / f"original{suffix}"
        shutil.copyfile(file_path, original_path)
        return self._finalize(case_id, case_dir, original_path, claim, "upload", None, {})

    def ingest_from_url(self, url: str, custom_claim: Optional[str] = None) -> Dict[str, Any]:
        """Ingest the main image of a post or article URL.

        Metadata comes from OpenGraph via requests + BeautifulSoup, then yt-dlp, then a
        headless Playwright browser, each step filling only what the earlier ones missed.
        """
        url = url.strip()
        if urlparse(url).scheme not in {"http", "https"} or not urlparse(url).netloc:
            raise IngestionError(f"Only http(s) URLs are supported: {url!r}")

        metadata: Dict[str, Any] = {"image_candidates": [], "scrapers_tried": [], "login_walls": []}
        for name, scraper in (
            ("requests", self._scrape_with_requests),
            ("yt-dlp", self._scrape_with_ytdlp),
            ("playwright", self._scrape_with_playwright),
        ):
            if metadata["image_candidates"]:
                break
            metadata["scrapers_tried"].append(name)
            try:
                found = scraper(url)
            except Exception as exc:
                logger.warning("Scraper %s failed for %s: %s: %s", name, url, type(exc).__name__, exc)
                continue
            wall = detect_login_wall(found)
            if wall:
                # Its title, description and image belong to the login page, not the post.
                logger.warning("Scraper %s reached a login page for %s: %s", name, url, wall)
                metadata["login_walls"].append(f"{name}: {wall}")
                continue
            self._merge_metadata(metadata, found)
            if found.get("image_candidates") and "scraper_used" not in metadata:
                metadata["scraper_used"] = name

        if not metadata["image_candidates"]:
            if metadata["login_walls"]:
                raise LoginWallError(
                    f"{url} requires login; the post is not publicly reachable "
                    f"({'; '.join(metadata['login_walls'])})"
                )
            raise IngestionError(f"No image could be found at {url}")

        claim = self._normalize_claim(custom_claim or "") or self._claim_from_metadata(metadata)
        if not claim:
            raise IngestionError(
                "The page has no title or description to use as a claim; supply custom_claim"
            )

        case_id, case_dir = self.create_case_workspace()
        original_path, chosen_url = self._download_best_image(
            metadata["image_candidates"], url, case_dir, rendered=metadata.get("rendered_images") or ()
        )
        metadata["downloaded_image_url"] = chosen_url
        return self._finalize(case_id, case_dir, original_path, claim, "url", url, metadata)

    # Sanitization ------------------------------------------------------------------------

    def sanitize_image(self, source_path: Path, case_dir: Path) -> Tuple[Path, Dict[str, Any]]:
        """Verify the image, extract raw EXIF, and write a clean pixel-only RGB PNG copy.

        Returns the clean copy's path and the decoded EXIF dictionary.
        """
        source_path = Path(source_path)
        try:
            with Image.open(source_path) as probe:
                image_format = probe.format
                probe.verify()
        except Image.DecompressionBombError as exc:
            raise IngestionError(f"Image rejected as a decompression bomb: {exc}") from exc
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise IngestionError(f"File is not a valid image: {exc}") from exc
        if image_format not in SUPPORTED_FORMATS:
            raise IngestionError(f"Unsupported image format: {image_format}")

        clean_path = Path(case_dir) / "clean.png"
        try:
            with Image.open(source_path) as img:
                if img.width * img.height > MAX_IMAGE_PIXELS:
                    raise IngestionError(
                        f"Image has {img.width * img.height} pixels; limit is {MAX_IMAGE_PIXELS}"
                    )
                raw_exif = extract_exif(img)
                img.seek(0)
                oriented = ImageOps.exif_transpose(img)
                rgb = oriented.convert("RGB")
                # A brand-new image built from raw pixel bytes carries no info dictionary,
                # so EXIF, XMP, ICC, comments and any appended payload are left behind.
                clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())
                clean.save(clean_path, format="PNG")
        except IngestionError:
            raise
        except Image.DecompressionBombError as exc:
            raise IngestionError(f"Image rejected as a decompression bomb: {exc}") from exc
        except (OSError, ValueError, SyntaxError) as exc:
            raise IngestionError(f"Image could not be decoded: {exc}") from exc
        return clean_path, raw_exif

    def _finalize(
        self,
        case_id: str,
        case_dir: Path,
        original_path: Path,
        claim: str,
        input_type: str,
        source_url: Optional[str],
        source_metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        clean_path, raw_exif = self.sanitize_image(original_path, case_dir)
        evidence: List[str] = [
            f"ingestion: {raw_exif.get('format')} {raw_exif.get('width')}x{raw_exif.get('height')} "
            "verified and re-encoded to a clean pixel-only copy"
        ]
        if raw_exif.get("has_exif"):
            evidence.append(f"ingestion: EXIF present ({len(raw_exif.get('tags', {}))} tags)")
        else:
            evidence.append(
                "ingestion: EXIF absent (common after social-media recompression; weak evidence)"
            )
        if "gps_decimal" in raw_exif:
            evidence.append("ingestion: GPS coordinates present in EXIF")
        if source_metadata.get("published_time"):
            evidence.append(f"ingestion: page published_time {source_metadata['published_time']}")

        state = new_investigation_state(
            case_id=case_id,
            input_type="url" if input_type == "url" else "upload",
            source_url=source_url,
            claim_text=claim,
            language=detect_language(claim),
            image_path=str(clean_path),
            original_image_path=str(original_path),
            raw_exif=raw_exif,
            source_metadata=source_metadata,
            evidence_log=evidence,
        )
        logger.info("Ingested case %s (%s, language=%s)", case_id, input_type, state["language"])
        return dict(state)

    # Scrapers ----------------------------------------------------------------------------

    def _scrape_with_requests(self, url: str) -> Dict[str, Any]:
        with self._session.get(url, timeout=self.request_timeout, stream=True) as response:
            if response.status_code >= 400:
                raise IngestionError(f"HTTP {response.status_code}")
            content_type = response.headers.get("Content-Type", "").lower()
            final_url = response.url or url
            if content_type.startswith("image/"):
                return {"image_candidates": [url], "final_url": final_url}
            body = self._read_capped(response.iter_content(65536), MAX_HTML_BYTES)
            # requests assumes ISO-8859-1 when no charset is declared, which garbles Arabic;
            # only trust a declared charset and let BeautifulSoup detect the rest.
            declared_charset = response.encoding if "charset=" in content_type else None
        metadata = self._parse_html_metadata(body, final_url, declared_charset)
        metadata["final_url"] = final_url
        return metadata

    @staticmethod
    def _parse_html_metadata(
        html: str | bytes, base_url: str, encoding: Optional[str] = None
    ) -> Dict[str, Any]:
        if isinstance(html, bytes):
            soup = BeautifulSoup(html, "html.parser", from_encoding=encoding)
        else:
            soup = BeautifulSoup(html, "html.parser")

        def meta(*names: str) -> List[str]:
            values: List[str] = []
            for tag in soup.find_all("meta"):
                key = (tag.get("property") or tag.get("name") or "").strip().lower()
                content = (tag.get("content") or "").strip()
                if key in names and content:
                    values.append(content)
            return values

        sized: List[Tuple[int, str]] = []
        current: Optional[str] = None
        for tag in soup.find_all("meta"):
            key = (tag.get("property") or tag.get("name") or "").strip().lower()
            content = (tag.get("content") or "").strip()
            if not content:
                continue
            if key in {"og:image", "og:image:url", "og:image:secure_url"}:
                current = urljoin(base_url, content)
                sized.append((0, current))
            elif key in {"og:image:width", "og:image:height"} and sized and current == sized[-1][1]:
                try:
                    dimension = int(float(content))
                except ValueError:
                    continue
                area, src = sized[-1]
                sized[-1] = ((area or 1) * dimension, src)

        candidates = [src for _, src in sorted(sized, key=lambda item: item[0], reverse=True)]
        candidates += [urljoin(base_url, v) for v in meta("twitter:image", "twitter:image:src")]
        for link in soup.find_all("link"):
            rel = link.get("rel") or []
            rel_values = rel if isinstance(rel, list) else [rel]
            if "image_src" in rel_values and link.get("href"):
                candidates.append(urljoin(base_url, link["href"]))

        title = meta("og:title", "twitter:title")
        description = meta("og:description", "twitter:description", "description")
        published = meta("article:published_time", "og:published_time", "datepublished") or _json_ld_published(soup)
        site_name = meta("og:site_name")
        canonical = meta("og:url")
        page_title = soup.title.string.strip() if soup.title and soup.title.string else ""

        return {
            "image_candidates": candidates,
            "title": title[0] if title else page_title,
            "description": description[0] if description else "",
            "published_time": published[0] if published else "",
            "site_name": site_name[0] if site_name else "",
            "canonical_url": canonical[0] if canonical else "",
        }

    @staticmethod
    def _scrape_with_ytdlp(url: str) -> Dict[str, Any]:
        import yt_dlp

        options = {"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True}
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False) or {}
        if info.get("_type") == "playlist" and info.get("entries"):
            first = next((entry for entry in info["entries"] if entry), None)
            info = first or info

        thumbnails = [t for t in info.get("thumbnails") or [] if t.get("url")]
        thumbnails.sort(
            key=lambda t: ((t.get("width") or 0) * (t.get("height") or 0), t.get("preference") or 0),
            reverse=True,
        )
        candidates = [t["url"] for t in thumbnails]
        if info.get("thumbnail") and info["thumbnail"] not in candidates:
            candidates.append(info["thumbnail"])
        if str(info.get("ext", "")).lower() in {"jpg", "jpeg", "png", "webp"} and info.get("url"):
            candidates.insert(0, info["url"])

        published = ""
        if info.get("timestamp"):
            published = datetime.fromtimestamp(int(info["timestamp"]), tz=timezone.utc).isoformat()
        elif info.get("upload_date"):
            raw = str(info["upload_date"])
            published = f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}" if len(raw) == 8 else raw

        return {
            "image_candidates": candidates,
            "title": info.get("title") or "",
            "description": info.get("description") or "",
            "published_time": published,
            "site_name": info.get("extractor_key") or "",
            "canonical_url": info.get("webpage_url") or "",
        }

    def _scrape_with_playwright(self, url: str) -> Dict[str, Any]:
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
        from playwright.sync_api import sync_playwright

        timeout_ms = int(self.request_timeout * 1000) * 2
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            try:
                page = browser.new_page(user_agent=_USER_AGENT)
                # Social sites keep long-lived connections open and never reach "networkidle",
                # so wait for the DOM and then give dynamic content a bounded grace period.
                page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                try:
                    page.wait_for_load_state("networkidle", timeout=8000)
                except PlaywrightTimeoutError:
                    logger.info("Page %s still loading after grace period; reading what rendered", url)
                html = page.content()
                final_url = page.url or url
                rendered_images: List[str] = page.evaluate(_LARGEST_IMAGES_JS) or []
            finally:
                browser.close()
        metadata = self._parse_html_metadata(html, final_url)
        # Rendered images include other posts, ads and suggestions shown on the same page, so
        # they are only a fallback for pages that declare no image of their own.
        rendered = [urljoin(final_url, src) for src in rendered_images if src]
        metadata["image_candidates"] = list(metadata["image_candidates"]) + rendered
        metadata["rendered_images"] = rendered
        metadata["final_url"] = final_url
        return metadata

    @staticmethod
    def _merge_metadata(target: Dict[str, Any], found: Dict[str, Any]) -> None:
        for key, value in found.items():
            if key == "image_candidates":
                for candidate in value:
                    if candidate not in target["image_candidates"]:
                        target["image_candidates"].append(candidate)
            elif value and not target.get(key):
                target[key] = value

    # Download ----------------------------------------------------------------------------

    @staticmethod
    def _read_capped(chunks: Iterable[bytes], limit: int) -> bytes:
        buffer = bytearray()
        for chunk in chunks:
            if not chunk:
                continue
            buffer.extend(chunk)
            if len(buffer) > limit:
                raise IngestionError(f"Response exceeds {limit // (1024 * 1024)} MB")
        return bytes(buffer)

    def _fetch_image_bytes(self, image_url: str, referer: str) -> bytes:
        headers = {"Referer": referer, "Accept": "image/avif,image/webp,image/*,*/*;q=0.8"}
        with self._session.get(
            image_url, headers=headers, timeout=self.request_timeout, stream=True
        ) as response:
            if response.status_code >= 400:
                raise IngestionError(f"HTTP {response.status_code}")
            declared = response.headers.get("Content-Length")
            if declared and declared.isdigit() and int(declared) > MAX_IMAGE_BYTES:
                raise IngestionError("Image exceeds size limit")
            return self._read_capped(response.iter_content(65536), MAX_IMAGE_BYTES)

    def _download_best_image(
        self, candidates: List[str], referer: str, case_dir: Path, rendered: Iterable[str] = ()
    ) -> Tuple[Path, str]:
        """Download up to ``MAX_CANDIDATES`` images and keep the post's own image.

        An image the page declares for itself (``og:image``, ``twitter:image``, yt-dlp
        thumbnails) at least ``MIN_RENDERED_IMAGE_SIDE`` on each side wins over any image that
        was only rendered on the page; within each group the one with the most pixels wins.
        Returns the saved original's path and the URL it came from.
        """
        rendered_set = set(rendered)
        best: Optional[Tuple[Tuple[bool, int], bytes, str, str]] = None
        tried = 0
        for candidate in candidates:
            if tried >= MAX_CANDIDATES:
                break
            if urlparse(candidate).scheme not in {"http", "https"}:
                continue
            tried += 1
            try:
                data = self._fetch_image_bytes(candidate, referer)
                with Image.open(BytesIO(data)) as probe:
                    declared = (
                        candidate not in rendered_set
                        and min(probe.width, probe.height) >= MIN_RENDERED_IMAGE_SIDE
                    )
                    rank = (declared, probe.width * probe.height)
                    image_format = probe.format or ""
            except Exception as exc:
                logger.info("Skipping image candidate %s: %s: %s", candidate, type(exc).__name__, exc)
                continue
            if best is None or rank > best[0]:
                best = (rank, data, image_format, candidate)

        if best is None:
            raise IngestionError("None of the image candidates could be downloaded")
        _, data, image_format, chosen_url = best
        original_path = case_dir / f"original{FORMAT_SUFFIX.get(image_format, '.img')}"
        original_path.write_bytes(data)
        logger.info("Downloaded %s (%s) as %s", chosen_url, image_format, original_path.name)
        return original_path, chosen_url

    # Claims ------------------------------------------------------------------------------

    @staticmethod
    def _normalize_claim(text: str) -> str:
        claim = _WHITESPACE_RE.sub(" ", text or "").strip()
        return claim[:MAX_CLAIM_CHARS]

    def _claim_from_metadata(self, metadata: Dict[str, Any]) -> str:
        title = self._normalize_claim(str(metadata.get("title") or ""))
        description = self._normalize_claim(str(metadata.get("description") or ""))
        if title and description and description.lower() not in title.lower():
            return self._normalize_claim(f"{title} — {description}")
        return title or description
