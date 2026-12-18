"""Reverse search of an uploaded image: consent, the temporary link, its deletion, the cache."""

from __future__ import annotations

import dataclasses
import json
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List

import pytest
import requests
from PIL import Image

import agents.osint_agent as osint
from agents import temp_share
from config import get_settings
from core.cache_manager import ForensicCacheManager
from exporter.pdf_generator import LINK_PENDING_AR, LINK_REMOVED_AR, _reverse_search_text
from web import app as web_app
from web import jobs

PAGE = "https://tmpfiles.org/abc/x.jpg"
DIRECT = "https://tmpfiles.org/dl/1.sig/abc/x.jpg"


def _response(status: int, body: bytes, content_type: str) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = body
    response.headers["Content-Type"] = content_type
    return response


@pytest.fixture
def image(tmp_path: Path) -> Path:
    path = tmp_path / "private_name.jpg"
    exif = Image.Exif()
    exif[0x010F] = "SecretCamera"
    Image.new("RGB", (2400, 1200), "navy").save(path, exif=exif)
    return path


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    seen: Dict[str, Any] = {"alive": True}

    def post(url: str, **kwargs: Any) -> requests.Response:
        seen.update(kwargs, url=url)
        return _response(200, json.dumps({"status": "success", "data": {"url": PAGE}}).encode(), "application/json")

    def get(url: str, **_: Any) -> requests.Response:
        if url == PAGE:
            return _response(200, f'<img src="{DIRECT}">'.encode(), "text/html")
        return _response(200, b"jpg", "image/jpeg") if seen["alive"] else _response(404, b"", "text/html")

    monkeypatch.setattr(temp_share.requests, "post", post)
    monkeypatch.setattr(temp_share.requests, "get", get)
    return seen


@pytest.fixture
def with_key(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = dataclasses.replace(get_settings(), serper_api_key="k")
    monkeypatch.setattr(osint, "get_settings", lambda: settings)


def test_the_published_copy_is_anonymous_and_short_lived(image: Path, host: Dict[str, Any]) -> None:
    assert temp_share.open_temporary_link(image) == DIRECT
    name, data, _ = host["files"]["file"]
    assert "private_name" not in name and host["data"] == {"expire": "60"}
    with Image.open(BytesIO(data)) as sent:
        assert max(sent.size) == temp_share.SHARE_MAX_SIDE and not dict(sent.getexif())
    assert b"SecretCamera" not in data


def test_a_dead_link_is_an_error_without_the_address(image: Path, host: Dict[str, Any]) -> None:
    host["alive"] = False
    with pytest.raises(temp_share.TemporaryShareError) as caught:
        temp_share.open_temporary_link(image)
    assert "/dl/" not in str(caught.value)


def test_nothing_is_published_without_consent(image: Path, with_key: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(temp_share, "open_temporary_link", lambda _: pytest.fail("published without consent"))
    for state in ({"image_path": str(image)}, {"image_path": str(image), "reverse_search_consent": False}):
        results, status = osint._run_reverse_search(state)  # type: ignore[arg-type]
        assert results == [] and status["status"] == "unavailable"


def test_consent_searches_and_the_address_never_reaches_the_report(
    image: Path, host: Dict[str, Any], with_key: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    searched: List[str] = []
    waited: List[float] = []
    monkeypatch.setattr(osint.time, "sleep", waited.append)
    monkeypatch.setattr(osint, "reverse_image_search", lambda url: searched.append(url) or [{"url": "https://old.example/1"}])
    results, status = osint._run_reverse_search({"image_path": str(image), "reverse_search_consent": True})  # type: ignore[typeddict-item]
    assert searched == [DIRECT] and len(results) == 1 and status["status"] == "completed"
    assert osint._close_temporary_link(status)["link_removed"] is False
    assert 0 < waited[0] <= temp_share.LIFETIME_S + 2  # the rest of the lifetime is waited out
    host["alive"] = False
    closed = osint._close_temporary_link(status)
    assert closed["link_removed"] is True and "tmpfiles" not in json.dumps(closed)
    assert _reverse_search_text(closed)[-1] == LINK_REMOVED_AR
    assert _reverse_search_text({**closed, "link_removed": None})[-1] == LINK_PENDING_AR


def test_a_failed_upload_fails_only_the_reverse_search(image: Path, with_key: None, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: Any, **__: Any) -> requests.Response:
        raise requests.ConnectionError(f"secret {DIRECT}")

    monkeypatch.setattr(temp_share.requests, "post", refuse)
    results, status = osint._run_reverse_search({"image_path": str(image), "reverse_search_consent": True})  # type: ignore[typeddict-item]
    assert results == [] and status["status"] == "failed" and "/dl/" not in status["reason_ar"]


@pytest.mark.parametrize("status,expected", [("unavailable", False), ("failed", False), ("completed", True), ("skipped", True)])
def test_a_run_without_reverse_search_does_not_answer_a_consented_one(status: str, expected: bool) -> None:
    meta = {"osint_report_json": json.dumps({"reverse_search": {"status": status}})}
    assert ForensicCacheManager._reverse_searched(meta) is expected


def test_consent_box_is_off_by_default_and_for_uploads_only(monkeypatch: pytest.MonkeyPatch) -> None:
    web_app.app.config["TESTING"] = True
    client = web_app.app.test_client()
    seen: List[bool] = []

    def fake_start_job(**kwargs: Any) -> jobs.Job:
        seen.append(kwargs["reverse_search_consent"])
        return jobs.Job(job_id="d" * 32, use_red_team=True)

    monkeypatch.setattr(jobs, "start_job", fake_start_job)
    html = client.get("/investigate?mode=upload").get_data(as_text=True)
    assert 'name="reverse_search_consent"' in html and 'name="reverse_search_consent" checked' not in html
    buffer = BytesIO()
    Image.new("RGB", (32, 32)).save(buffer, "PNG")
    for extra in ({}, {"reverse_search_consent": "on"}):
        data = {"mode": "upload", "claim": "x", "image": (BytesIO(buffer.getvalue()), "a.png"), **extra}
        client.post("/investigate", data=data, content_type="multipart/form-data")
    client.post("/investigate", data={"mode": "url", "url": "https://example.org/p", "reverse_search_consent": "on"})
    assert seen == [False, True, False]
