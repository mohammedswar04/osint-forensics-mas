"""Offline tests for the Arabic/English switch of the Flask UI (web/i18n.py)."""

from __future__ import annotations

import re

import pytest

pytest.importorskip("flask")

from agents.claim_agent import STATUS_AR as CLAIM_STATUS_AR  # noqa: E402
from agents.context_agent import AGENT_NAME_AR, CLAIM_TYPE_AR  # noqa: E402
from agents.decision import ANSWER_AR, QUESTION_TITLES_AR  # noqa: E402
from core.media_bias import RATINGS  # noqa: E402
from core.risk import AXES  # noqa: E402
from core.state import VERDICT_DISPLAY_AR  # noqa: E402
from exporter.pdf_generator import IMAGE_ROLE_SHORT_AR, SOURCE_AR, STANCE_AR, STRENGTH_AR  # noqa: E402
from web import app as web_app  # noqa: E402
from web import i18n, jobs  # noqa: E402

ARABIC = re.compile(r"[؀-ۿ]")


@pytest.fixture()
def client():
    web_app.app.config["TESTING"] = True
    return web_app.app.test_client()


def _fixed_labels():
    yield from VERDICT_DISPLAY_AR.values()
    yield from QUESTION_TITLES_AR.values()
    yield from ANSWER_AR.values()
    yield from (title for _, _, title in AXES)
    yield from CLAIM_TYPE_AR.values()
    yield from AGENT_NAME_AR.values()
    yield from CLAIM_STATUS_AR.values()
    yield from IMAGE_ROLE_SHORT_AR.values()
    yield from SOURCE_AR.values()
    yield from STANCE_AR.values()
    yield from STRENGTH_AR.values()
    yield from (label for _, label, _ in RATINGS.values())
    yield from web_app.IMAGE_ROLES.values()
    yield from jobs.DEMO_CASES.values()
    yield from jobs.NODE_LABELS.values()
    yield from jobs.NODE_DONE_MESSAGES.values()
    yield from jobs.OSINT_STEP_MESSAGES.values()


@pytest.mark.parametrize("label", sorted(set(_fixed_labels())))
def test_every_fixed_label_has_an_english_translation(label):
    english = i18n.translate(label, "en")
    assert english != label and not ARABIC.search(english)


def test_arabic_is_unchanged_and_model_text_passes_through():
    assert i18n.translate("غير حاسمة", "ar") == "غير حاسمة"
    assert i18n.translate("نص كتبه النموذج", "en") == "نص كتبه النموذج"
    assert i18n.translate("صحيحة (النص فقط)", "en") == "Authentic (text only)"
    assert i18n.translate("BBC News: وسط", "en") == "BBC News: Center"


def test_arabic_is_the_default_language(client):
    html = client.get("/").get_data(as_text=True)
    assert '<html lang="ar" dir="rtl"' in html
    assert 'href="/lang/en"' in html


@pytest.mark.parametrize("path", ["/", "/investigate", "/investigate?mode=demo", "/method", "/nope"])
def test_switch_to_english_sets_ltr_and_english_text(client, path):
    response = client.get("/lang/en", headers={"Referer": "http://localhost" + path})
    assert response.status_code == 302 and response.headers["Location"].endswith(path)
    html = client.get(path).get_data(as_text=True)
    assert '<html lang="en" dir="ltr"' in html
    assert 'href="/lang/ar"' in html and "Check a post" in html


def test_switch_back_to_arabic_and_reject_unknown_language(client):
    client.get("/lang/en")
    client.get("/lang/ar")
    assert '<html lang="ar" dir="rtl"' in client.get("/").get_data(as_text=True)
    client.get("/lang/xx")
    assert '<html lang="ar" dir="rtl"' in client.get("/").get_data(as_text=True)


def test_switch_never_redirects_off_site(client):
    response = client.get("/lang/en", headers={"Referer": "https://evil.example/phish"})
    assert response.headers["Location"].endswith("/") and "evil" not in response.headers["Location"]


def test_result_and_status_in_english(client):
    state = {
        "case_id": "t-en",
        "claim_text": "نص تجريبي",
        "final_verdict": {"category": "Inconclusive", "confidence_score": 0.3, "detailed_arabic_report": "تقرير"},
        "forensics_report": {}, "osint_report": {}, "claim_report": {}, "errors": [],
    }
    job = jobs.Job(job_id="e" * 32, use_red_team=True, state="done", result=state)
    jobs._JOBS[job.job_id] = job
    try:
        client.get("/lang/en")
        html = client.get("/case/" + job.job_id + "/result").get_data(as_text=True)
        assert "Inconclusive" in html and "Risk score" in html
        assert 'class="report-body" dir="rtl" lang="ar"' in html  # the report stays Arabic
        status = client.get("/api/jobs/" + job.job_id).get_json()
        assert all(not ARABIC.search(node["label"]) for node in status["nodes"])
    finally:
        jobs._JOBS.pop(job.job_id, None)
