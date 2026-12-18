"""Comparison of the post's image with an older copy (replaces ELA, EVIDENCE_RULES amendment 10)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from agents.osint_agent import compare_with_older_copy, is_another_photo, pick_older_copy
from core.evidence import extract_evidence
from core.image_match import compare_with_copy


def _photo(seed: int = 3, size: tuple[int, int] = (900, 600)) -> Image.Image:
    """A textured, photo-like image with enough keypoints for ORB."""
    rng = np.random.default_rng(seed)
    noise = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).filter(ImageFilter.GaussianBlur(2))
    draw = ImageDraw.Draw(noise)
    for _ in range(60):
        x, y = int(rng.integers(0, size[0])), int(rng.integers(0, size[1]))
        r = int(rng.integers(8, 50))
        draw.rectangle((x, y, x + r, y + r), outline=tuple(int(v) for v in rng.integers(0, 255, 3)), width=3)
    return noise


def _recompressed(image: Image.Image, quality: int = 55, scale: float = 0.6) -> Image.Image:
    small = image.resize((int(image.width * scale), int(image.height * scale)))
    buffer = BytesIO()
    small.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def test_recompressed_cropped_brightened_copy_shows_no_difference() -> None:
    original = _photo()
    w, h = original.size
    post = _recompressed(original.crop((int(w * 0.04), int(h * 0.04), w, h))).point(lambda v: min(255, int(v * 1.08)))
    result = compare_with_copy(post, original)
    assert result["status"] == "no_difference", result


def test_object_added_in_the_middle_is_framed(tmp_path: Path) -> None:
    original = _photo()
    w, h = original.size
    post = original.copy()
    ImageDraw.Draw(post).ellipse((w * 0.42, h * 0.4, w * 0.56, h * 0.62), fill=(20, 120, 40))
    result = compare_with_copy(_recompressed(post, 80, 0.9), original, output_dir=tmp_path)
    assert result["status"] == "altered"
    x0, y0, x1, y1 = result["regions"][0]["box"]
    assert x0 < 0.5 < x1 and y0 < 0.5 < y1
    assert Path(result["diff_image_path"]).is_file() and Path(result["copy_image_path"]).is_file()


def test_mirrored_copy_is_aligned() -> None:
    original = _photo()
    post = original.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    result = compare_with_copy(post, original)
    assert result["mirrored"] is True and result["status"] == "no_difference"


def test_logo_in_a_corner_is_an_overlay_not_an_edit() -> None:
    original = _photo()
    w, h = original.size
    post = original.copy()
    ImageDraw.Draw(post).rectangle((w * 0.85, h * 0.02, w * 0.99, h * 0.12), fill=(250, 250, 250))
    assert compare_with_copy(post, original)["status"] == "overlay_only"


def test_change_under_ocr_text_is_a_text_region() -> None:
    original = _photo()
    w, h = original.size
    post = original.copy()
    ImageDraw.Draw(post).rectangle((w * 0.4, h * 0.45, w * 0.6, h * 0.55), fill=(255, 255, 255))
    result = compare_with_copy(post, original, text_boxes=[[0.39, 0.44, 0.61, 0.56]])
    assert result["status"] == "text_only"


def test_a_different_photo_is_not_aligned() -> None:
    result = compare_with_copy(_photo(3), _photo(9))
    assert result["status"] in {"alignment_failed", "too_different"}


def test_pick_older_copy_prefers_dated_before_post_and_never_a_later_copy() -> None:
    from datetime import date

    matches = [
        {"image_url": "a", "earliest_date": "2024-05-01", "phash_distance": 2},
        {"image_url": "b", "earliest_date": "2019-03-01", "phash_distance": 5},
        {"image_url": "c", "earliest_date": None, "phash_distance": 0},
    ]
    chosen, dated = pick_older_copy(matches, date(2023, 1, 1))
    assert chosen["image_url"] == "b" and dated is True
    chosen, dated = pick_older_copy(matches[:1] + matches[2:], date(2023, 1, 1))
    assert chosen["image_url"] == "c" and dated is False
    assert pick_older_copy(matches[:1], date(2023, 1, 1)) == (None, False)


def _state(comparison: dict) -> dict:
    return {"osint_report": {"status": "completed", "confirmed_matches": [], "copy_comparison": comparison}}


def test_evidence_from_the_comparison() -> None:
    altered = {"status": "altered", "copy_dated_before_post": True, "copy_date": "2019-03-01", "regions": [{"kind": "content"}], "agreeing_copies": 2}
    [single] = extract_evidence(_state({**altered, "agreeing_copies": 1}))
    assert single.strength == "moderate"
    assert extract_evidence(_state({**altered, "status": "copies_disagree"})) == []
    [item] = extract_evidence(_state(altered))
    assert item.kind == "copy_region_altered" and item.strength == "strong"
    assert item.stance["Digitally Manipulated"] == "+" and item.stance["Out-of-Context"] == "-"
    [weak] = extract_evidence(_state({**altered, "copy_dated_before_post": False}))
    assert weak.strength == "weak"
    [same] = extract_evidence(_state({"status": "no_difference", "copy_dated_before_post": True, "regions": []}))
    assert same.kind == "copy_unaltered" and same.stance["Digitally Manipulated"] == "-"
    assert extract_evidence(_state({"status": "no_copy", "regions": []})) == []


def test_old_photo_edited_is_manipulated_not_a_tie() -> None:
    from agents.decision import decide
    from core.evidence import make_item

    items = [make_item("earlier_copy_predates_event", "osint", "a"), make_item("copy_region_altered", "osint", "b")]
    for n, item in enumerate(items, 1):
        item.item_id = f"E{n}"
    assert decide(items)["verdict"] == "Digitally Manipulated"


def _compare(post: Image.Image, copies: dict, tmp_path, dates: dict) -> dict:
    from datetime import date

    matches = [
        {"image_url": k, "page_url": f"https://{k}.example/p", "earliest_date": dates.get(k), "phash_distance": 0} for k in copies
    ]
    return compare_with_older_copy(post, matches, copies, date(2026, 1, 1), text_boxes=[], output_dir=tmp_path)


def _with_patch(image: Image.Image) -> Image.Image:
    w, h = image.size
    out = image.copy()
    ImageDraw.Draw(out).rectangle((w * 0.4, h * 0.4, w * 0.6, h * 0.6), fill=(250, 20, 20))
    return out


def test_a_retouched_copy_does_not_accuse_a_post_that_other_copies_match(tmp_path) -> None:
    post = _photo()
    result = _compare(post, {"a": _with_patch(post), "b": post.copy()}, tmp_path, {"a": "2019-01-01", "b": "2020-01-01"})
    assert result["status"] == "copies_disagree" and result["matching_copies"] == 1
    assert extract_evidence(_state(result)) == []


def test_two_sites_showing_the_same_difference_are_strong_evidence(tmp_path) -> None:
    original = _photo()
    post = _with_patch(original)
    both = _compare(post, {"a": original, "b": original.copy()}, tmp_path, {"a": "2019-01-01"})
    assert both["status"] == "altered" and both["agreeing_copies"] == 2
    assert extract_evidence(_state(both))[0].strength == "strong"
    one = _compare(post, {"a": original}, tmp_path, {"a": "2019-01-01"})
    assert extract_evidence(_state(one))[0].strength == "moderate"


def test_a_copy_dated_after_the_post_is_not_compared(tmp_path) -> None:
    original = _photo()
    assert _compare(_with_patch(original), {"a": original}, tmp_path, {"a": "2026-05-01"})["status"] == "no_copy"


def test_another_shot_of_the_scene_is_not_a_copy() -> None:
    assert is_another_photo({"orb_inliers": 35}, {"status": "too_different"})
    assert not is_another_photo({"orb_inliers": 500}, {"status": "alignment_failed"})
    assert not is_another_photo({"phash_distance": 3}, {"status": "too_different"})
