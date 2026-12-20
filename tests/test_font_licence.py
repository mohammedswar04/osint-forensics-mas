"""Thmanyah's fonts may be shown on the site, but not shipped in the repository or downloaded."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("flask")

from web import app as web_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FONT_URL = "/static/fonts/test/sample.woff2"
FROM_PAGE = {"Sec-Fetch-Dest": "font", "Sec-Fetch-Site": "same-origin"}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    font = tmp_path / "fonts" / "test" / "sample.woff2"
    font.parent.mkdir(parents=True)
    font.write_bytes(b"wOF2 test")
    (tmp_path / "site.css").write_text("body{}", encoding="utf-8")
    monkeypatch.setattr(web_app.app, "static_folder", str(tmp_path))
    web_app.app.config["TESTING"] = True
    return web_app.app.test_client()


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        (FROM_PAGE, 200),
        ({"Referer": "http://localhost/static/css/site.css"}, 200),  # a browser without Sec-Fetch
        ({"Referer": "https://demo.example/static/css/site.css", "X-Forwarded-Host": "demo.example"}, 200),
        ({}, 403),
        ({"Sec-Fetch-Dest": "document", "Sec-Fetch-Site": "none"}, 403),  # address typed in the browser
        ({"Sec-Fetch-Dest": "document", "Sec-Fetch-Site": "same-origin"}, 403),
        ({"Sec-Fetch-Dest": "font", "Sec-Fetch-Site": "cross-site"}, 403),
        ({"Referer": "https://other.example/"}, 403),
    ],
)
def test_fonts_are_served_to_our_own_pages_only(client, headers, status):
    assert client.get(FONT_URL, headers=headers).status_code == status


def test_fonts_stay_out_of_shared_caches_and_other_files_are_untouched(client):
    assert "private" in client.get(FONT_URL, headers=FROM_PAGE).headers["Cache-Control"]
    assert client.get("/static/site.css").status_code == 200


def test_repository_holds_no_thmanyah_font_files():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    tracked = subprocess.run(
        ["git", "-c", "core.quotepath=off", "ls-files"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout.splitlines()
    suffixes = (*web_app.FONT_SUFFIXES, ".eot", ".zip")
    assert [f for f in tracked if "thmanyah" in f.lower() and f.lower().endswith(suffixes)] == []
    # Every font in the repository must be one whose licence allows redistribution.
    fonts = {Path(f).name for f in tracked if f.lower().endswith(web_app.FONT_SUFFIXES)}
    assert fonts <= {"Amiri-Bold.ttf", "Amiri-Regular.ttf", "Cairo-Variable.ttf"}
