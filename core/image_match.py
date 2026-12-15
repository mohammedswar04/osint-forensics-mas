"""Confirm that two images show the same photograph, even after a crop or a mirror.

pHash breaks when a copy is cropped, mirrored or overlaid with a logo. ORB keypoints with a
RANSAC homography survive those changes, so a candidate is confirmed here and the kind of
transformation is reported: ``full``, ``crop``, ``mirror`` or ``crop_mirror``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
import numpy as np
from PIL import Image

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
