"""Short-lived public link for an uploaded image, opened only with the user's consent.

Google Lens needs a public URL and an uploaded file has none. A clean copy (no metadata, random
file name) is uploaded to tmpfiles.org with the shortest lifetime it accepts, 60 seconds; the
host then deletes it. There is no delete call, so ``is_gone`` checks afterwards that the link
stopped working. The search engine that fetched the image may keep what it fetched; the consent
text in the form says so.

Hosts tried on 2026-12-18 and not used: 0x0.st, x0.at and envs.sh (uploads closed), litterbox
(refuses the upload), and a localhost.run tunnel (Google Lens never fetched the image).
"""

from __future__ import annotations

import logging
import re
import secrets
from io import BytesIO
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import requests
from PIL import Image

logger = logging.getLogger(__name__)

SHARE_HOST = "tmpfiles.org"
UPLOAD_URL = f"https://{SHARE_HOST}/api/v1/upload"
LIFETIME_S = 60
SHARE_MAX_SIDE = 1600
TIMEOUT_S = 40.0
HEADERS = {"User-Agent": "osint-image-check/1.0"}
# The API returns the viewing page; the image itself is behind the page's signed /dl/ link.
DIRECT_LINK_RE = re.compile(r'"(https://tmpfiles\.org/dl/[^"\s]+)"')


class TemporaryShareError(RuntimeError):
    """The temporary link could not be opened. Messages never contain the link."""


def _public_copy(image_path: Path) -> bytes:
    """A fresh JPEG with no metadata, no larger than the search needs."""
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    image.thumbnail((SHARE_MAX_SIDE, SHARE_MAX_SIDE))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def _serves_image(response: requests.Response) -> bool:
    return response.status_code == 200 and response.headers.get("Content-Type", "").startswith("image/")


def open_temporary_link(image_path: Path) -> str:
    """Upload a clean copy and return its direct URL, valid for ``LIFETIME_S`` seconds."""
    data = _public_copy(image_path)
    name = f"{secrets.token_hex(12)}.jpg"
    try:
        answer = requests.post(
            UPLOAD_URL,
            files={"file": (name, data, "image/jpeg")},
            data={"expire": str(LIFETIME_S)},
            headers=HEADERS,
            timeout=TIMEOUT_S,
        )
        if answer.status_code != 200:
            raise TemporaryShareError(f"{SHARE_HOST} answered HTTP {answer.status_code}")
        page = str((answer.json().get("data") or {}).get("url") or "")
        if urlparse(page).scheme != "https" or urlparse(page).hostname != SHARE_HOST:
            raise TemporaryShareError(f"{SHARE_HOST} returned no link")
        found = DIRECT_LINK_RE.search(requests.get(page, headers=HEADERS, timeout=TIMEOUT_S).text)
        if found is None:
            raise TemporaryShareError(f"{SHARE_HOST} returned no direct image link")
        # Checked before the search, so a broken link does not spend search credit.
        if not _serves_image(requests.get(found.group(1), headers=HEADERS, timeout=TIMEOUT_S)):
            raise TemporaryShareError("the temporary link does not serve the image")
    except requests.RequestException as exc:
        raise TemporaryShareError(f"{SHARE_HOST} unreachable: {type(exc).__name__}") from None
    except (ValueError, AttributeError):
        raise TemporaryShareError(f"{SHARE_HOST} returned an invalid answer") from None
    logger.info("Temporary image link opened for %d s", LIFETIME_S)
    return found.group(1)


def is_gone(url: str) -> Optional[bool]:
    """Whether the temporary link stopped serving the image; ``None`` when it cannot be checked."""
    try:
        return not _serves_image(requests.get(url, headers=HEADERS, timeout=TIMEOUT_S))
    except requests.RequestException:
        return None
