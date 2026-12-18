"""Confirm that two images show the same photograph, even after a crop or a mirror.

pHash breaks when a copy is cropped, mirrored or overlaid with a logo. ORB keypoints with a
RANSAC homography survive those changes, so a candidate is confirmed here and the kind of
transformation is reported: ``full``, ``crop``, ``mirror`` or ``crop_mirror``.

:func:`compare_with_copy` replaces Error Level Analysis (2026-12-17): once OSINT has found an
older, dated copy of the post's image, the copy is aligned onto the post with the same ORB
keypoints and the two are compared region by region. A region whose content differs (an added
person, a changed sign, a removed object) is evidence of editing; global changes (resize,
recompression, colour grading, crop) are absorbed by the alignment, the colour normalisation
and the blur, so they do not count.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

MAX_SIDE = 1024
ORB_FEATURES = 2000
RATIO_TEST = 0.75
MIN_INLIERS = 25
MIN_INLIER_RATIO = 0.3
FULL_COVERAGE = 0.85


def _gray(image: Image.Image) -> np.ndarray:
    rgb = image.convert("RGB")
    scale = MAX_SIDE / max(rgb.size)
    if scale < 1.0:
        rgb = rgb.resize((max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale))))
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)


def _coverage(homography: np.ndarray, src_shape: tuple, dst_shape: tuple) -> float:
    """Share of the destination image covered by the projected source image."""
    h, w = src_shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
    dst_h, dst_w = dst_shape[:2]
    projected[:, 0] = np.clip(projected[:, 0], 0, dst_w)
    projected[:, 1] = np.clip(projected[:, 1], 0, dst_h)
    area = cv2.contourArea(projected.astype(np.float32))
    return float(area / float(dst_w * dst_h)) if dst_w and dst_h else 0.0


def _match(a: np.ndarray, b: np.ndarray) -> Optional[Dict[str, Any]]:
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    kp_a, des_a = orb.detectAndCompute(a, None)
    kp_b, des_b = orb.detectAndCompute(b, None)
    if des_a is None or des_b is None or len(kp_a) < MIN_INLIERS or len(kp_b) < MIN_INLIERS:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des_a, des_b, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO_TEST * p[1].distance]
    if len(good) < MIN_INLIERS:
        return None
    src = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if homography is None or mask is None:
        return None
    inliers = int(mask.sum())
    if inliers < MIN_INLIERS or inliers / len(good) < MIN_INLIER_RATIO:
        return None
    # Both directions: a crop of A inside B, or B being a crop of A.
    coverage = min(_coverage(homography, a.shape, b.shape), _coverage(np.linalg.inv(homography), b.shape, a.shape))
    return {"inliers": inliers, "coverage": round(coverage, 3)}


def confirm_match(image_a: Image.Image, image_b: Image.Image) -> Dict[str, Any]:
    """Whether ``image_b`` shows the same photograph as ``image_a``, and how it was transformed."""
    a, b = _gray(image_a), _gray(image_b)
    for mirrored, candidate in ((False, b), (True, cv2.flip(b, 1))):
        found = _match(a, candidate)
        if found is None:
            continue
        cropped = found["coverage"] < FULL_COVERAGE
        transform = {(False, False): "full", (True, False): "crop", (False, True): "mirror", (True, True): "crop_mirror"}[
            (cropped, mirrored)
        ]
        return {"matched": True, "transform": transform, **found}
    return {"matched": False, "transform": None, "inliers": 0, "coverage": 0.0}


# Comparison with an older copy -------------------------------------------------------------

DIFF_MAX_SIDE = 768          # working size: small enough to absorb resize and JPEG noise
DIFF_MIN_SIDE = 160          # a thumbnail below this cannot show a local edit
SHIFT_RADIUS = 2             # residual misalignment tolerated, in working pixels
DIFF_ABS_THRESHOLD = 28.0    # Lab distance a pixel must exceed to count as changed
DIFF_MAD_FACTOR = 6.0        # ... and this many robust deviations above the image's median
MIN_REGION_SHARE = 0.004     # smallest changed region kept, as a share of the compared area
MAX_CHANGED_SHARE = 0.35     # above this the two are not one photo with a local edit
MAX_MEDIAN_DISTANCE = 12.0   # a typical pixel this far apart means a different photo or a failed alignment
MIN_RESIZE_CORRELATION = 0.9  # coarse agreement needed before a plain resize stands in for ORB
MIN_VALID_SHARE = 0.4        # the copy must cover this much of the post after alignment
BORDER_BAND = 0.03           # a region touching this band of an edge ...
BORDER_DEPTH = 0.22          # ... and not reaching deeper than this is an overlay (logo, caption bar)
TEXT_OVERLAP = 0.3           # share of a region covered by OCR text boxes to call it a text region


def _resize_max(image: Image.Image, side: int) -> Image.Image:
    rgb = image.convert("RGB")
    scale = side / max(rgb.size)
    if abs(scale - 1.0) > 1e-3:
        rgb = rgb.resize((max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))), Image.LANCZOS)
    return rgb


def _similarity(src_gray: np.ndarray, dst_gray: np.ndarray) -> Optional[Tuple[np.ndarray, int]]:
    """Similarity transform (scale, rotation, shift) mapping ``src`` onto ``dst``, with inliers."""
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    kp_s, des_s = orb.detectAndCompute(src_gray, None)
    kp_d, des_d = orb.detectAndCompute(dst_gray, None)
    if des_s is None or des_d is None or len(kp_s) < MIN_INLIERS or len(kp_d) < MIN_INLIERS:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des_s, des_d, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO_TEST * p[1].distance]
    if len(good) < MIN_INLIERS:
        return None
    src = np.float32([kp_s[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_d[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if matrix is None or mask is None:
        return None
    inliers = int(mask.sum())
    if inliers < MIN_INLIERS or inliers / len(good) < MIN_INLIER_RATIO:
        return None
    return matrix, inliers


def _coarse_correlation(post_gray: np.ndarray, copy_rgb: np.ndarray) -> float:
    a = cv2.resize(post_gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    b = cv2.resize(cv2.cvtColor(copy_rgb, cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    if a.std() < 1e-3 or b.std() < 1e-3:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _align(post: Image.Image, copy: Image.Image) -> Optional[Dict[str, Any]]:
    """Warp ``copy`` onto ``post``'s frame (plain, then mirrored); ``None`` when it cannot be aligned."""
    post_arr = np.asarray(post)
    post_gray = cv2.cvtColor(post_arr, cv2.COLOR_RGB2GRAY)
    h, w = post_gray.shape
    plain = np.asarray(copy)
    attempts = []
    for mirrored in (False, True):
        copy_arr = np.ascontiguousarray(plain[:, ::-1]) if mirrored else plain
        found = _similarity(cv2.cvtColor(copy_arr, cv2.COLOR_RGB2GRAY), post_gray)
        if found is not None:
            attempts.append((copy_arr, found[0], found[1], mirrored, "orb"))
    # Last resort, a plain resize of the whole frame: same aspect ratio only, never mirrored, and
    # only when the two frames already agree at a coarse scale (correlation of 64-px thumbnails).
    if abs(w / h - plain.shape[1] / plain.shape[0]) / (w / h) <= 0.02 and _coarse_correlation(post_gray, plain) >= MIN_RESIZE_CORRELATION:
        attempts.append((plain, np.float32([[w / plain.shape[1], 0, 0], [0, h / plain.shape[0], 0]]), 0, False, "resize"))
    for copy_arr, matrix, inliers, mirrored, method in attempts:
        warped = cv2.warpAffine(copy_arr, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(128, 128, 128))
        valid = cv2.warpAffine(np.full(copy_arr.shape[:2], 255, np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST)
        valid = cv2.erode(valid, np.ones((7, 7), np.uint8)) > 0
        if valid.mean() < MIN_VALID_SHARE:
            continue
        scale = float(np.sqrt(abs(np.linalg.det(matrix[:, :2]))))
        return {"warped": warped, "valid": valid, "mirrored": mirrored, "method": method, "inliers": inliers, "scale": scale}
    return None


def _lab(arr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)


def _match_colours(copy_lab: np.ndarray, post_lab: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Give the copy the post's per-channel mean and spread (absorbs brightness and colour grading)."""
    out = copy_lab.copy()
    for c in range(3):
        cm, cs = float(copy_lab[..., c][valid].mean()), float(copy_lab[..., c][valid].std())
        pm, ps = float(post_lab[..., c][valid].mean()), float(post_lab[..., c][valid].std())
        out[..., c] = (copy_lab[..., c] - cm) * (ps / cs if cs > 1e-3 else 1.0) + pm
    return out


def _min_shift_distance(a: np.ndarray, b: np.ndarray, radius: int) -> np.ndarray:
    """Per-pixel Lab distance, minimised over small shifts of ``b`` (tolerates 1-2 px misalignment)."""
    best = np.full(a.shape[:2], np.inf, np.float32)
    padded = cv2.copyMakeBorder(b, radius, radius, radius, radius, cv2.BORDER_REPLICATE)
    h, w = a.shape[:2]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = padded[radius + dy: radius + dy + h, radius + dx: radius + dx + w]
            best = np.minimum(best, np.sqrt(((a - shifted) ** 2).sum(axis=2)))
    return best


def _region_kind(box: Tuple[int, int, int, int], shape: Tuple[int, int], text_boxes: Sequence[Sequence[float]]) -> str:
    x, y, bw, bh = box
    h, w = shape
    if text_boxes:
        covered = np.zeros((bh, bw), bool)
        for tx0, ty0, tx1, ty1 in text_boxes:
            ax0, ay0 = max(int(tx0 * w) - x, 0), max(int(ty0 * h) - y, 0)
            ax1, ay1 = min(int(np.ceil(tx1 * w)) - x, bw), min(int(np.ceil(ty1 * h)) - y, bh)
            if ax1 > ax0 and ay1 > ay0:
                covered[ay0:ay1, ax0:ax1] = True
        if covered.mean() >= TEXT_OVERLAP:
            return "text"
    near = [
        (x <= BORDER_BAND * w, (x + bw) <= BORDER_DEPTH * w),
        (x + bw >= (1 - BORDER_BAND) * w, x >= (1 - BORDER_DEPTH) * w),
        (y <= BORDER_BAND * h, (y + bh) <= BORDER_DEPTH * h),
        (y + bh >= (1 - BORDER_BAND) * h, y >= (1 - BORDER_DEPTH) * h),
    ]
    if any(touches and shallow for touches, shallow in near):
        return "overlay"
    return "content"


def _draw_boxes(image: Image.Image, regions: List[Dict[str, Any]]) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    width = max(2, round(max(canvas.size) / 250))
    colours = {"content": (230, 30, 30), "text": (255, 140, 0), "overlay": (250, 210, 0)}
    for region in regions:
        x0, y0, x1, y1 = region["box"]
        box = (x0 * canvas.width, y0 * canvas.height, x1 * canvas.width, y1 * canvas.height)
        pad = width * 2
        draw.rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), outline=colours[region["kind"]], width=width)
    return canvas


def compare_with_copy(
    post_image: Image.Image,
    copy_image: Image.Image,
    *,
    text_boxes: Sequence[Sequence[float]] = (),
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Align ``copy_image`` (an older copy) onto ``post_image`` and report regions whose content differs.

    ``status`` is ``altered`` (a content region differs), ``text_only`` (only regions covered by
    text read in the image), ``overlay_only`` (only logo/caption bands at the edges),
    ``no_difference``, ``too_different`` (most of the frame differs: not one photo with a local
    edit), ``alignment_failed`` or ``too_small``. Boxes are fractions of the post's width/height.
    With ``output_dir`` it writes ``copy_diff.jpg`` (the post with the regions framed) and
    ``copy_aligned.jpg`` (the copy warped onto the post's frame).
    """
    copy_rgb = copy_image.convert("RGB")
    side = min(DIFF_MAX_SIDE, max(post_image.size), max(copy_rgb.size))
    result: Dict[str, Any] = {"status": "alignment_failed", "regions": [], "changed_share": None, "work_side": side}
    if min(copy_rgb.size) < DIFF_MIN_SIDE or min(post_image.size) < DIFF_MIN_SIDE:
        result["status"] = "too_small"
        return result
    post = _resize_max(post_image, side)
    copy = _resize_max(copy_rgb, side)
    aligned = _align(post, copy)
    if aligned is None:
        return result
    valid: np.ndarray = aligned["valid"]
    post_arr = np.asarray(post)
    sigma = max(1.2, side / 450.0)
    post_lab = cv2.GaussianBlur(_lab(post_arr), (0, 0), sigma)
    copy_lab = cv2.GaussianBlur(_lab(aligned["warped"]), (0, 0), sigma)
    copy_lab = _match_colours(copy_lab, post_lab, valid)
    distance = _min_shift_distance(post_lab, copy_lab, SHIFT_RADIUS)
    distance[~valid] = 0.0

    values = distance[valid]
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    threshold = max(DIFF_ABS_THRESHOLD, median + DIFF_MAD_FACTOR * 1.4826 * mad)
    changed = ((distance > threshold) & valid).astype(np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    valid_area = float(valid.sum())
    changed_share = float(changed.sum()) / valid_area
    # Share above the absolute threshold: the adaptive one rises with a global difference and
    # would hide a wholly different photo.
    raw_share = float((values > DIFF_ABS_THRESHOLD).mean())
    result.update(
        {
            "alignment": aligned["method"],
            "mirrored": aligned["mirrored"],
            "inliers": aligned["inliers"],
            "scale": round(aligned["scale"], 3),
            "valid_share": round(float(valid.mean()), 3),
            "median_distance": round(median, 2),
            "threshold": round(threshold, 2),
            "changed_share": round(changed_share, 4),
            "raw_changed_share": round(raw_share, 4),
        }
    )
    if changed_share > MAX_CHANGED_SHARE or raw_share > MAX_CHANGED_SHARE or median > MAX_MEDIAN_DISTANCE:
        result["status"] = "too_different"
        return result

    count, labels, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
    h, w = changed.shape
    regions: List[Dict[str, Any]] = []
    for index in range(1, count):
        x, y, bw, bh, area = (int(v) for v in stats[index])
        if area < MIN_REGION_SHARE * valid_area:
            continue
        mask = labels == index
        regions.append(
            {
                "box": [round(x / w, 4), round(y / h, 4), round((x + bw) / w, 4), round((y + bh) / h, 4)],
                "area_share": round(area / valid_area, 4),
                "mean_distance": round(float(distance[mask].mean()), 1),
                "kind": _region_kind((x, y, bw, bh), (h, w), text_boxes),
            }
        )
    regions.sort(key=lambda r: -r["area_share"])
    kinds = {r["kind"] for r in regions}
    result["regions"] = regions
    result["status"] = (
        "altered" if "content" in kinds
        else "text_only" if "text" in kinds
        else "overlay_only" if "overlay" in kinds
        else "no_difference"
    )
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        diff_path, copy_path = output_dir / "copy_diff.jpg", output_dir / "copy_aligned.jpg"
        _draw_boxes(post, regions).save(diff_path, format="JPEG", quality=90)
        shown = aligned["warped"].copy()
        shown[~valid] = 128
        Image.fromarray(shown).save(copy_path, format="JPEG", quality=90)
        result["diff_image_path"], result["copy_image_path"] = str(diff_path), str(copy_path)
    return result
