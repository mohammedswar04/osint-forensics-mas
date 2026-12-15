"""Offline tests for the Flask front end: pages render, inputs are checked, jobs are reachable."""

from __future__ import annotations

import pytest

pytest.importorskip("flask")

from web import app as web_app  # noqa: E402
from web import jobs  # noqa: E402


@pytest.fixture()
def client():
    web_app.app.config["TESTING"] = True
    return web_app.app.test_client()


@pytest.mark.parametrize("path", ["/", "/investigate", "/investigate?mode=demo", "/method"])
def test_pages_render_in_arabic_rtl(client, path):
    response = client.get(path)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'dir="rtl"' in html and 'lang="ar"' in html


def test_unknown_page_and_bad_job_id_are_404(client):
    assert client.get("/nope").status_code == 404
    assert client.get("/case/not-a-job").status_code == 404
    assert client.get("/api/jobs/" + "0" * 32).status_code == 404


def test_empty_url_goes_back_to_the_form_with_an_error(client):
    response = client.post("/investigate", data={"mode": "url", "url": ""})
    assert response.status_code == 302
    assert "/investigate" in response.headers["Location"]
    assert "error=" in response.headers["Location"]


def test_red_team_box_unchecked_turns_the_red_team_off(client, monkeypatch):
    seen = {}

    def fake_start_job(**kwargs):
        seen.update(kwargs)
        return jobs.Job(job_id="a" * 32, use_red_team=kwargs["use_red_team"])

    monkeypatch.setattr(jobs, "start_job", fake_start_job)
    client.post("/investigate", data={"mode": "url", "url": "https://example.org/post", "claim": "x"})
    assert seen["use_red_team"] is False
    client.post("/investigate", data={"mode": "url", "url": "https://example.org/post", "claim": "x", "red_team": "on"})
    assert seen["use_red_team"] is True


def test_finished_job_renders_its_verdict(client):
    state = {
        "case_id": "t1",
        "claim_text": "نص تجريبي",
        "final_verdict": {"category": "Inconclusive", "confidence_score": 0.3, "detailed_arabic_report": "تقرير"},
        "forensics_report": {}, "osint_report": {}, "claim_report": {}, "errors": [],
    }
    job = jobs.Job(job_id="b" * 32, use_red_team=True, state="done", result=state)
    jobs._JOBS[job.job_id] = job
    try:
        status = client.get("/api/jobs/" + job.job_id).get_json()
        assert status["state"] == "done" and status["result_url"].endswith("/result")
        assert client.get("/case/" + job.job_id).status_code == 302
        html = client.get("/case/" + job.job_id + "/result").get_data(as_text=True)
        assert 'data-tone="unsure"' in html
    finally:
        jobs._JOBS.pop(job.job_id, None)


def test_words_filter_escapes_html():
    out = str(web_app.words("<b>هل</b> يصدق"))
    assert "<b>" not in out and "&lt;b&gt;" in out
    assert out.count('class="w"') == 2


def test_safe_url_only_allows_http():
    assert web_app.safe_url("javascript:alert(1)") == ""
    assert web_app.safe_url("https://example.org/a") == "https://example.org/a"


def test_image_check_box_is_off_by_default(client, monkeypatch):
    seen = {}

    def fake_start_job(**kwargs):
        seen.update(kwargs)
        return jobs.Job(job_id="c" * 32, use_red_team=True)

    monkeypatch.setattr(jobs, "start_job", fake_start_job)
    html = client.get("/investigate").get_data(as_text=True)
    assert 'name="image_check"' in html and 'name="image_check" checked' not in html
    client.post("/investigate", data={"mode": "url", "url": "https://example.org/post", "claim": "x"})
    assert seen["image_check"] is False
    client.post("/investigate", data={"mode": "url", "url": "https://example.org/post", "claim": "x", "image_check": "on"})
    assert seen["image_check"] is True
