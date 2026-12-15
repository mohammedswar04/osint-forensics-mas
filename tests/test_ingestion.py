"""Ingestion: sanitization and login-wall rejection (offline)."""

from __future__ import annotations

import shutil
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List

import pytest
from PIL import Image

from core.ingestion import LoginWallError, MediaIngestor, detect_login_wall

FIXTURES = Path(__file__).parent / "fixtures"
POST_URL = "https://www.facebook.com/share/p/1Abc/"

ARTICLE: Dict[str, Any] = {
    "image_candidates": ["https://news.example.org/img/flood.jpg"],
    "title": "Floods hit the coastal city after three days of rain",
    "description": "Rescue teams evacuated residents on Tuesday.",
    "canonical_url": "https://news.example.org/2026/12/floods",
    "final_url": "https://news.example.org/2026/12/floods",
}


def _login_page_metadata() -> Dict[str, Any]:
    html = (FIXTURES / "facebook_login_wall.html").read_bytes()
    found = MediaIngestor._parse_html_metadata(html, POST_URL)
    found["final_url"] = POST_URL
    return found


def test_facebook_login_page_is_detected() -> None:
    found = _login_page_metadata()
    assert found["title"] == "Log into Facebook"
    assert detect_login_wall(found)


@pytest.mark.parametrize(
    "found",
    [
        {"final_url": "https://www.facebook.com/login/?next=https%3A%2F%2Fwww.facebook.com%2Fposts%2F1"},
        {"final_url": "https://www.instagram.com/accounts/login/?next=/p/xyz/"},
        {"final_url": "https://x.com/i/flow/login"},
        {"title": "تسجيل الدخول إلى فيسبوك"},
        {"title": "Login • Instagram"},
    ],
)
def test_login_wall_variants(found: Dict[str, Any]) -> None:
    assert detect_login_wall(found)


def test_normal_article_is_not_a_login_wall() -> None:
    assert detect_login_wall(ARTICLE) is None
    # An article that merely talks about logging in is not a login page.
    assert detect_login_wall({"title": "How to secure your account when you log in from abroad"}) is None


def _ingestor(tmp_path: Path, results: List[Any]) -> MediaIngestor:
    ingestor = MediaIngestor(workspace_root=tmp_path / "ws")
    scrapers = iter(results)

    def next_result(url: str) -> Dict[str, Any]:
        value = next(scrapers)
        if isinstance(value, Exception):
            raise value
        return dict(value)

    ingestor._scrape_with_requests = next_result  # type: ignore[method-assign]
    ingestor._scrape_with_ytdlp = next_result  # type: ignore[method-assign]
    ingestor._scrape_with_playwright = next_result  # type: ignore[method-assign]
    return ingestor


def test_all_scrapers_on_login_wall_raise_and_download_nothing(tmp_path: Path) -> None:
    wall = _login_page_metadata()
    ingestor = _ingestor(tmp_path, [wall, RuntimeError("yt-dlp unsupported"), wall])

    def no_download(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a login page image must never be downloaded")

    ingestor._download_best_image = no_download  # type: ignore[method-assign]
    with pytest.raises(LoginWallError):
        ingestor.ingest_from_url(POST_URL)


def test_custom_claim_does_not_bypass_login_wall(tmp_path: Path) -> None:
    wall = _login_page_metadata()
    ingestor = _ingestor(tmp_path, [wall, wall, wall])
    with pytest.raises(LoginWallError):
        ingestor.ingest_from_url(POST_URL, custom_claim="Sony patent for PS6 upscaling")


def test_login_wall_then_real_page_uses_only_real_metadata(tmp_path: Path, sample_jpeg: Path) -> None:
    wall = _login_page_metadata()
    ingestor = _ingestor(tmp_path, [wall, RuntimeError("yt-dlp unsupported"), ARTICLE])
    seen: Dict[str, Any] = {}

    def fake_download(candidates: List[str], referer: str, case_dir: Path, **_: Any) -> Any:
        seen["candidates"] = list(candidates)
        target = case_dir / "original.jpg"
        shutil.copyfile(sample_jpeg, target)
        return target, candidates[0]

    ingestor._download_best_image = fake_download  # type: ignore[method-assign]
    state = ingestor.ingest_from_url(POST_URL)

    assert seen["candidates"] == ARTICLE["image_candidates"]
    assert "Log into Facebook" not in state["claim_text"]
    assert state["claim_text"].startswith("Floods hit the coastal city")
    assert state["source_metadata"]["login_walls"]


def test_sanitized_copy_has_no_exif_but_raw_exif_is_kept(tmp_path: Path) -> None:
    image = Image.new("RGB", (64, 64), (120, 30, 200))
    exif = Image.Exif()
    exif[0x010F] = "TestCam"  # Make
    exif[0x0110] = "Model-1"  # Model
    source = tmp_path / "with_exif.jpg"
    image.save(source, format="JPEG", exif=exif.tobytes())

    ingestor = MediaIngestor(workspace_root=tmp_path / "ws")
    state = ingestor.ingest_from_upload(source, "A test claim")

    assert state["raw_exif"]["tags"]["Make"] == "TestCam"
    with Image.open(state["image_path"]) as clean:
        assert len(clean.getexif()) == 0


def test_declared_post_image_wins_over_larger_rendered_image(tmp_path: Path) -> None:
    """Facebook renders other posts' photos on the page; the post's og:image must be kept."""
    ingestor = MediaIngestor(workspace_root=tmp_path)
    sizes = {"https://cdn/og.jpg": (600, 785), "https://cdn/other_post.jpg": (1080, 1350)}

    def fake_fetch(image_url: str, referer: str) -> bytes:
        buffer = BytesIO()
        Image.new("RGB", sizes[image_url], (90, 90, 90)).save(buffer, "JPEG")
        return buffer.getvalue()

    ingestor._fetch_image_bytes = fake_fetch  # type: ignore[method-assign]
    _, chosen = ingestor._download_best_image(
        list(sizes), POST_URL, tmp_path, rendered=["https://cdn/other_post.jpg"]
    )
    assert chosen == "https://cdn/og.jpg"
    _, chosen = ingestor._download_best_image(["https://cdn/other_post.jpg"], POST_URL, tmp_path, rendered=["https://cdn/other_post.jpg"])
    assert chosen == "https://cdn/other_post.jpg"
