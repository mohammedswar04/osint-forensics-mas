"""Evidence matrix rules (evaluation/EVIDENCE_RULES.md), red-team grounding and helpers."""

from __future__ import annotations

from datetime import date, datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, List

import random

import pytest
from PIL import Image, ImageDraw

from agents.decision import apply_challenges, decide, report_consistent
from agents.forensics_agent import estimate_jpeg_quality, platform_fingerprint
from agents.image_text import find_dates
from core.evidence import EvidenceItem, extract_evidence, make_item, rating_kind
from core.image_match import confirm_match


def _ids(items: List[EvidenceItem]) -> List[EvidenceItem]:
    for i, item in enumerate(items, start=1):
        item.item_id = f"E{i}"
    return items


def test_one_strong_item_gives_a_guilty_verdict() -> None:
    items = _ids([make_item("earlier_copy_predates_event", "osint", "x")])
    assert decide(items)["verdict"] == "Out-of-Context"


def test_two_moderate_items_must_come_from_different_agents() -> None:
    same = _ids([make_item("statement_refuted_news", "claim", "a"), make_item("wikidata_contradiction", "claim", "b")])
    assert decide(same)["verdict"] == "Inconclusive"
    mixed = _ids([make_item("visible_date_before_event", "forensics", "a"), make_item("visible_date_before_event", "osint", "b")])
    assert decide(mixed)["verdict"] == "Out-of-Context"


def test_high_harm_needs_a_strong_item() -> None:
    mixed = _ids([make_item("visible_date_before_event", "forensics", "a"), make_item("visible_date_before_event", "osint", "b")])
    assert decide(mixed, high_harm=True)["verdict"] == "Inconclusive"


def test_tie_between_hypotheses_is_inconclusive() -> None:
    items = _ids([make_item("ela_outliers", "forensics", "a"), make_item("ai_score_above_threshold", "osint", "b")])
    # Each item supports one guilty hypothesis and contradicts the other: neither leads.
    assert decide(items)["verdict"] == "Inconclusive"


def test_authentic_needs_support_and_no_contradiction() -> None:
    assert decide(_ids([make_item("earlier_copy_consistent", "osint", "a")]))["verdict"] == "Authentic"
    assert decide(_ids([make_item("statement_supported", "claim", "a")]))["verdict"] == "Inconclusive"
    mixed = _ids([make_item("earlier_copy_consistent", "osint", "a"), make_item("visible_date_before_event", "osint", "b")])
    assert decide(mixed)["verdict"] == "Inconclusive"


def test_neutral_signals_alone_are_inconclusive() -> None:
    items = _ids([make_item("missing_exif", "forensics", "a"), make_item("platform_recompression", "forensics", "b")])
    decision = decide(items)
    assert decision["verdict"] == "Inconclusive"
    assert "risk_score" not in decision  # risk comes from core.risk in the decision node


def test_failed_agent_caps_confidence() -> None:
    items = _ids([make_item("factcheck_match_ai", "osint", "a"), make_item("generator_signature", "forensics", "b")])
    assert decide(items)["confidence"] > 0.7
    assert decide(items, failed_agents=["claim"])["confidence"] <= 0.7


def test_red_team_downgrades_only_with_an_allowed_grounding_item() -> None:
    items = _ids([make_item("ela_outliers", "forensics", "a"), make_item("platform_recompression", "forensics", "b"),
                  make_item("missing_exif", "forensics", "c")])
    outcomes = apply_challenges(items, [{"item_id": "E1", "alternative_ar": "ضغط المنصة", "grounded_in": "E3"}])
    assert outcomes[0]["accepted"] is False and items[0].strength == "moderate"
    outcomes = apply_challenges(items, [{"item_id": "E1", "alternative_ar": "ضغط المنصة", "grounded_in": "E2"}])
    assert outcomes[0]["accepted"] is True and items[0].strength == "weak" and items[0].downgraded_by == "E2"


def test_ungrounded_challenge_cannot_flip_a_verdict() -> None:
    items = _ids([make_item("earlier_copy_predates_event", "osint", "a")])
    apply_challenges(items, [{"item_id": "E1", "alternative_ar": "ربما التاريخ خاطئ", "grounded_in": None}])
    assert decide(items)["verdict"] == "Out-of-Context"


def test_report_must_name_the_computed_verdict_only() -> None:
    assert report_consistent("### الحكم\nمضللة (خارج السياق).", "Out-of-Context")
    assert not report_consistent("### الحكم\nصحيحة.", "Out-of-Context")
    assert not report_consistent("مضللة (خارج السياق) وربما صحيحة", "Out-of-Context")


@pytest.mark.parametrize(
    ("rating", "title", "kind"),
    [
        ("زائف", "صورة مولدة بالذكاء الاصطناعي", "factcheck_match_ai"),
        ("مضلل", "", "factcheck_match_context"),
        ("غير صحيح", "", "factcheck_match_false"),
        ("صحيح", "", "factcheck_match_true"),
        ("Altered", "", "factcheck_match_altered"),
        ("Missing context", "", "factcheck_match_context"),
    ],
)
def test_rating_kind(rating: str, title: str, kind: str) -> None:
    assert rating_kind(rating, title) == kind


def test_extract_reads_only_completed_reports() -> None:
    state = {
        "osint_report": {"status": "completed", "is_recycled": True, "confirmed_matches": [{"wayback_first_capture": {"date": "2018-01-01"}}]},
        "forensics_report": {"status": "failed", "platform": {"recompressed": True}},
    }
    items = extract_evidence(state)
    assert [i.kind for i in items] == ["earlier_copy_predates_event"]
    assert items[0].strength == "strong" and items[0].item_id == "E1"


def test_osint_date_from_search_hint_only_is_moderate() -> None:
    state = {"osint_report": {"status": "completed", "is_recycled": True, "confirmed_matches": [{"published_hint": "2018"}]}}
    assert extract_evidence(state)[0].strength == "moderate"


@pytest.mark.parametrize(
    ("copy_date", "expected"),
    [
        ("2024-03-18", ["strong"]),  # well before the post: the post reuses an older photo
        (None, ["weak"]),  # undated: which came first is unknown
        ("2026-12-13", []),  # published after the post: someone else reused it
    ],
)
def test_different_story_copy_needs_an_earlier_date(copy_date: Any, expected: List[str]) -> None:
    match = {"story": "different_story", "earliest_date": copy_date, "page_url": "https://x.org/a", "title": "t"}
    report = {"status": "completed", "reference_date": "2026-12-12", "claimed_event_date": None, "confirmed_matches": [match]}
    items = [i for i in extract_evidence({"osint_report": report}) if i.kind == "earlier_copy_different_story"]
    assert [i.strength for i in items] == expected


# Helpers behind the evidence ----------------------------------------------------------------


@pytest.mark.parametrize("quality", [95, 85, 70, 50])
def test_jpeg_quality_estimate(sample_jpeg: Path, quality: int) -> None:
    buffer = BytesIO()
    Image.open(sample_jpeg).convert("RGB").save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    table = list(Image.open(buffer).quantization[0])
    assert abs(estimate_jpeg_quality(table) - quality) <= 2


def test_platform_fingerprint_on_a_whatsapp_like_file(tmp_path: Path) -> None:
    path = tmp_path / "wa.jpg"
    Image.new("RGB", (1600, 900), (120, 90, 60)).save(path, "JPEG", quality=70)
    result = platform_fingerprint(path, {"has_exif": False})
    assert result["recompressed"] and result["likely_platform_ar"] == "واتساب"
    assert not platform_fingerprint(path, {"has_exif": True})["recompressed"]


def _textured(seed: int) -> Image.Image:
    """A deterministic image with many corners (shapes and text), so ORB finds keypoints."""
    rng = random.Random(seed)
    image = Image.new("RGB", (800, 600), (235, 235, 230))
    draw = ImageDraw.Draw(image)
    for _ in range(160):
        x, y = rng.randrange(780), rng.randrange(580)
        size = rng.randrange(8, 60)
        colour = tuple(rng.randrange(256) for _ in range(3))
        if rng.random() < 0.5:
            draw.rectangle((x, y, x + size, y + size // 2), fill=colour)
        else:
            draw.polygon([(x, y), (x + size, y + size // 3), (x + size // 3, y + size)], fill=colour)
    return image


def test_orb_confirms_crops_and_mirrors() -> None:
    image = _textured(7)
    w, h = image.size
    assert confirm_match(image, image)["transform"] == "full"
    assert confirm_match(image, image.crop((0, 0, w // 2, h // 2)).resize((w, h)))["transform"] in {"crop", "full"}
    assert confirm_match(image, image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))["transform"] == "mirror"
    assert not confirm_match(image, _textured(8))["matched"]


def test_find_dates_reads_arabic_digits() -> None:
    assert date(2019, 3, 14) in find_dates("بث مباشر ١٤/٠٣/٢٠١٩ قناة")
    assert date(2019, 3, 14) in find_dates("2019-03-14")


def test_ocr_without_models_is_unavailable_and_never_downloads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import agents.image_text as image_text

    monkeypatch.setattr(image_text, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(image_text, "_reader", None)
    monkeypatch.setattr(image_text, "_reader_error", None)
    result = image_text.read_image_text(tmp_path / "x.jpg", None)
    assert result["status"] == "unavailable" and result["texts"] == []


def test_archive_lookup_drops_benchmark_images_and_urls() -> None:
    import imagehash

    from core import factcheck_archive as archive

    bench = imagehash.hex_to_hash("ffff0000ffff0000")
    entries = [
        {"phash": "ffff0000ffff0000", "review_url": "https://other.org/a", "image_url": ""},
        {"phash": "ffff0000ffff0001", "review_url": "https://misbar.com/x", "image_url": ""},
    ]
    none = {"urls": set(), "hashes": []}
    assert len(archive.lookup("ffff0000ffff0000", entries, none)) == 2
    by_hash = {"urls": set(), "hashes": [bench]}
    assert archive.lookup("ffff0000ffff0000", entries, by_hash) == []
    by_url = {"urls": {archive.normalize_url("https://www.misbar.com/x/")}, "hashes": []}
    assert [e["review_url"] for e in archive.lookup("ffff0000ffff0000", entries, by_url)] == ["https://other.org/a"]
