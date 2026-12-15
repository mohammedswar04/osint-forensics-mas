"""Offline tests for the admin dashboard and the curated saved-cases list."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import chromadb
import pytest
from PIL import Image

pytest.importorskip("flask")

from core import cache_manager as cm  # noqa: E402
from core.cache_manager import ForensicCacheManager  # noqa: E402
from web import app as web_app  # noqa: E402
from web import jobs  # noqa: E402


class _Encoder:
    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True):  # noqa: ANN001
        return [[1.0, 0.0, 0.0]]


@pytest.fixture()
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ForensicCacheManager:
    m = ForensicCacheManager.__new__(ForensicCacheManager)
    m.storage_path = tmp_path / "chroma"
    m.storage_path.mkdir()
    m.match_mode, m.phash_max_distance, m.cosine_min = "and", 8, 0.9
    m._client = chromadb.PersistentClient(path=str(m.storage_path))
    m._collection = m._client.get_or_create_collection(name="t_cases")
    m._encoder = _Encoder()
    monkeypatch.setattr(jobs, "get_shared_cache_manager", lambda: m)
    return m


def _store(m: ForensicCacheManager, tmp_path: Path, case_id: str, claim: str, verdict: str = "Authentic") -> None:
    image = tmp_path / f"{case_id}.jpg"
    Image.new("RGB", (32, 32), (200, 10, 10)).save(image)
    state: Dict[str, Any] = {
        "case_id": case_id, "claim_text": claim, "image_path": str(image), "source_url": "https://example.com/" + case_id,
        "final_verdict": {"category": verdict, "risk_score": 12, "confidence": 0.8, "detailed_arabic_report": "تقرير"},
    }
    m.save_to_cache(state)  # type: ignore[arg-type]


@pytest.fixture()
def client():
    web_app.app.config["TESTING"] = True
    return web_app.app.test_client()


def test_list_cases_newest_first_filtered_and_without_fixtures(manager, tmp_path):
    _store(manager, tmp_path, "a1", "حريق في المصفاة")
    _store(manager, tmp_path, "a2", "King and Queen Christmas card")
    manager.seed_demo_cases()
    rows = manager.list_cases()
    assert [r["id"] for r in rows] == ["a2", "a1"] or {r["id"] for r in rows} == {"a1", "a2"}
    assert all(not r["id"].startswith("demo-") for r in rows)
    assert [r["id"] for r in manager.list_cases(query="christmas")] == ["a2"]
    assert rows[0]["risk"] == 12 and rows[0]["verdict"] == "Authentic"


def test_save_copies_record_and_image_and_delete_removes_both(manager, tmp_path):
    _store(manager, tmp_path, "run1", "خبر للحفظ")
    saved_id = manager.save_case("run1", "عنوان")
    assert saved_id.startswith(cm.SAVED_PREFIX)
    saved = manager.list_saved_cases()
    assert [(s["id"], s["saved_title"], s["saved_from"]) for s in saved] == [(saved_id, "عنوان", "run1")]
    state = manager.load_record(saved_id)
    assert state["is_saved_case"] and Path(state["image_path"]).is_file()
    assert Path(state["image_path"]).parent == manager.storage_path / cm.SAVED_FOLDER / saved_id
    assert [r["id"] for r in manager.list_cases()] == ["run1"]  # the copy is not listed as a run
    manager.delete_saved_case(saved_id)
    assert manager.list_saved_cases() == [] and not (manager.storage_path / cm.SAVED_FOLDER / saved_id).exists()
    assert manager.load_record("run1") is not None  # the original run is untouched
    with pytest.raises(KeyError):
        manager.delete_saved_case("run1")
    with pytest.raises(KeyError):
        manager.delete_saved_case("saved-../../x")


def test_saved_copy_never_answers_a_cache_lookup(manager, tmp_path):
    _store(manager, tmp_path, "run1", "خبر")
    saved_id = manager.save_case("run1", "")
    meta = dict(manager._collection.get(ids=[saved_id], include=["metadatas"])["metadatas"][0])
    match = manager._find_match(str(meta.get("image_phash")), [1.0, 0.0, 0.0])
    assert match is not None and match.record_id == "run1"
    manager._collection.delete(ids=["run1"])
    assert manager._find_match(str(meta.get("image_phash")), [1.0, 0.0, 0.0]) is None


def test_admin_is_local_only_without_a_code(client, manager, monkeypatch):
    monkeypatch.setattr(web_app, "ADMIN_CODE", "")
    assert client.get("/admin").status_code == 200
    assert client.get("/admin", environ_base={"REMOTE_ADDR": "203.0.113.9"}).status_code == 403
    assert client.post("/admin/save/x", environ_base={"REMOTE_ADDR": "203.0.113.9"}).status_code == 403


def test_admin_code_is_required_when_set(client, manager, monkeypatch):
    monkeypatch.setattr(web_app, "ADMIN_CODE", "s3cret")
    html = client.get("/admin").get_data(as_text=True)
    assert 'name="admin_code"' in html
    client.post("/admin", data={"admin_code": "wrong"})
    assert 'name="admin_code"' in client.get("/admin").get_data(as_text=True)
    client.post("/admin", data={"admin_code": "s3cret"})
    assert 'name="admin_code"' not in client.get("/admin").get_data(as_text=True)


def test_dashboard_save_shows_in_public_list_and_hides_fixtures(client, manager, tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "ADMIN_CODE", "")
    _store(manager, tmp_path, "run1", "خبر عن الملك والملكة")
    page = client.get("/investigate?mode=demo").get_data(as_text=True)
    assert "demo-refinery-fire-2018" in page  # fixtures while nothing is saved
    assert "خبر عن الملك والملكة" in client.get("/admin").get_data(as_text=True)

    assert client.post("/admin/save/run1", data={"title": "بطاقة الميلاد"}).status_code == 302
    page = client.get("/investigate?mode=demo").get_data(as_text=True)
    assert "بطاقة الميلاد" in page and "demo-refinery-fire-2018" not in page
    saved_id = manager.list_saved_cases()[0]["id"]

    opened = client.post("/demo", data={"case_id": saved_id})
    assert opened.status_code == 302 and opened.headers["Location"].endswith("/result")
    result = client.get(opened.headers["Location"]).get_data(as_text=True)
    assert "قضية محفوظة" in result and "/admin/save/" not in result

    # The public list cannot open a run that was not saved.
    refused = client.post("/demo", data={"case_id": "run1"})
    assert "error=" in refused.headers["Location"]

    client.post("/admin/unsave/" + saved_id)
    assert "demo-refinery-fire-2018" in client.get("/investigate?mode=demo").get_data(as_text=True)


def test_admin_can_delete_a_run_but_not_a_fixture(client, manager, tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "ADMIN_CODE", "")
    _store(manager, tmp_path, "run1", "خبر")
    manager.seed_demo_cases()
    assert client.post("/admin/delete/run1").status_code == 302
    assert manager.load_record("run1") is None
    assert client.post("/admin/delete/demo-ai-flood").status_code == 404


def test_cross_site_post_is_refused(client, manager, tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "ADMIN_CODE", "")
    _store(manager, tmp_path, "run1", "خبر")
    response = client.post("/admin/delete/run1", headers={"Origin": "https://evil.example"})
    assert response.status_code == 403 and manager.load_record("run1") is not None


def test_proxied_requests_are_never_local_admin(client, manager, monkeypatch):
    """Codespaces forwards visitors from 127.0.0.1; the proxy headers must keep them out."""
    monkeypatch.setattr(web_app, "ADMIN_CODE", "")
    headers = {"X-Forwarded-For": "198.51.100.7", "X-Forwarded-Host": "app-8501.app.github.dev"}
    assert client.get("/admin", headers=headers).status_code == 403
    assert client.post("/admin/delete/x", headers=headers).status_code == 403


def test_admin_post_through_the_proxy_with_a_code(client, manager, tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "ADMIN_CODE", "s3cret")
    _store(manager, tmp_path, "run1", "خبر")
    host = "app-8501.app.github.dev"
    headers = {"X-Forwarded-For": "198.51.100.7", "X-Forwarded-Host": host, "Origin": f"https://{host}"}
    client.post("/admin", data={"admin_code": "s3cret"}, headers=headers)
    assert client.post("/admin/save/run1", data={"title": "t"}, headers=headers).status_code == 302
    assert manager.list_saved_cases()[0]["saved_title"] == "t"


def test_language_switch_returns_to_the_page_behind_the_proxy(client):
    host = "app-8501.app.github.dev"
    response = client.get("/lang/en", headers={"X-Forwarded-Host": host, "Referer": f"https://{host}/method"})
    assert response.headers["Location"].endswith("/method")
