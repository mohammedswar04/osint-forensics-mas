"""Reverse image search: availability rules, key safety, candidate priority, manual links."""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Dict

import pytest
import requests

import agents.osint_agent as osint
from config import get_settings
from exporter.pdf_generator import reverse_search_links

SECRET = "sk-test-secret-123"


@pytest.fixture
def with_key(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = dataclasses.replace(get_settings(), serper_api_key=SECRET)
    monkeypatch.setattr(osint, "get_settings", lambda: settings)


@pytest.fixture
def without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = dataclasses.replace(get_settings(), serper_api_key="")
    monkeypatch.setattr(osint, "get_settings", lambda: settings)


def _state(image_url: str = "") -> Dict[str, Any]:
    metadata = {"downloaded_image_url": image_url} if image_url else {}
    return {"source_metadata": metadata}


def test_no_key_is_unavailable(without_key: None) -> None:
    results, status = osint._run_reverse_search(_state("https://cdn.example.org/a.jpg"))
    assert results == [] and status["status"] == "unavailable"


def test_upload_without_public_url_is_unavailable(with_key: None) -> None:
    results, status = osint._run_reverse_search(_state())
    assert results == [] and status["status"] == "unavailable"


def test_visual_matches_are_normalised(with_key: None, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "organic": [
            {"title": "Old photo", "link": "https://old.example.org/2019", "source": "Old", "imageUrl": "https://old.example.org/1.jpg"},
            {"title": "No image", "link": "https://x.example.org"},
        ]
    }
    sent: Dict[str, Any] = {}

    def post(url: str, **kwargs: Any) -> requests.Response:
        sent.update(kwargs, url=url)
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(payload).encode()
        return response

    monkeypatch.setattr(osint.requests, "post", post)
    results, status = osint._run_reverse_search(_state("https://cdn.example.org/a.jpg"))
    assert status["status"] == "completed"
    assert [r["image_url"] for r in results] == ["https://old.example.org/1.jpg"]
    assert results[0]["kind"] == "reverse"
    assert sent["headers"]["X-API-KEY"] == SECRET and SECRET not in sent["url"]


def test_http_error_never_leaks_the_key(with_key: None, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(url: str, **kwargs: Any) -> requests.Response:
        response = requests.Response()
        response.status_code = 403
        response._content = f'{{"message": "bad key {SECRET}"}}'.encode()
        return response

    monkeypatch.setattr(osint.requests, "post", fail)
    _, status = osint._run_reverse_search(_state("https://cdn.example.org/a.jpg"))
    assert status["status"] == "failed"
    assert SECRET not in json.dumps(status, ensure_ascii=False)


def test_reverse_candidates_are_checked_first() -> None:
    def result(kind: str, image: str) -> Dict[str, Any]:
        return {"kind": kind, "image_url": image, "thumbnail_url": "", "url": "https://p/" + image, "date": "", "title": "", "snippet": ""}

    candidates = osint._collect_candidates([result("image", "a.jpg"), result("reverse", "b.jpg")], [])
    assert [c["image_url"] for c in candidates] == ["b.jpg", "a.jpg"]


def test_manual_links_use_image_url_when_public() -> None:
    by_url = reverse_search_links({"source_metadata": {"downloaded_image_url": "https://cdn.example.org/a b.jpg"}})
    assert by_url["by_url"] is True
    assert "https%3A%2F%2Fcdn.example.org%2Fa%20b.jpg" in by_url["links"][0]["url"]
    upload = reverse_search_links({"source_metadata": {}})
    assert upload["by_url"] is False
    assert upload["links"][0]["url"] == "https://lens.google.com/"
