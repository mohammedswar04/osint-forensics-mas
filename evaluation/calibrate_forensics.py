"""Calibrate the AI-image classifier on a labelled image set kept apart from the benchmark.

Put images in:
    evaluation/calibration/real/   genuine photos, ideally as they circulate (WhatsApp/Facebook copies)
    evaluation/calibration/ai/     AI-generated images, also as they circulate

The script scores every image with the same classifier the forensics agent uses, picks the
lowest threshold whose false-alarm rate on the real photos stays at or below ``--max-fpr``,
and writes ``evaluation/calibration.json``. The forensics agent then reports whether a score is
above that threshold, and the evidence rules treat only such scores as more than weak evidence.

The calibration set must not overlap the benchmark (checked by pHash), otherwise the benchmark
numbers would be tuned on themselves. Results are reported as produced.

Usage:
    python evaluation/calibrate_forensics.py --max-fpr 0.05
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

EVALUATION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALUATION_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger("calibration")

CALIBRATION_DIR = EVALUATION_DIR / "calibration"
OUTPUT_PATH = EVALUATION_DIR / "calibration.json"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
LEAK_HAMMING = 4
MIN_PER_CLASS = 10


def roc_auc(real: Sequence[float], ai: Sequence[float]) -> Optional[float]:
    """Probability that a random AI image scores above a random real one (ties count half)."""
    if not real or not ai:
        return None
    wins = 0.0
    for a in ai:
        for r in real:
            wins += 1.0 if a > r else 0.5 if a == r else 0.0
    return wins / (len(ai) * len(real))


def choose_threshold(real: Sequence[float], ai: Sequence[float], max_fpr: float) -> Dict[str, float]:
    """Lowest threshold (score >= threshold means "AI") with FPR on real images <= ``max_fpr``.

    Candidate thresholds are the observed scores plus a value above the maximum, so the result
    is always achievable on this sample.
    """
    if not real or not ai:
        raise ValueError("need at least one real and one AI score")
    candidates = sorted(set(real) | set(ai) | {max(max(real), max(ai)) + 1e-6})
    for threshold in candidates:
        fpr = sum(1 for r in real if r >= threshold) / len(real)
        if fpr <= max_fpr:
            tpr = sum(1 for a in ai if a >= threshold) / len(ai)
            return {"threshold": float(threshold), "fpr_on_real": fpr, "tpr_on_ai": tpr}
    raise AssertionError("unreachable: the top candidate has FPR 0")


def _images(folder: Path) -> List[Path]:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def benchmark_overlap(calibration_images: Sequence[Path]) -> List[str]:
    """Calibration images whose pHash is within ``LEAK_HAMMING`` of a benchmark image."""
    import imagehash
    from PIL import Image

    from evaluation.benchmark_runner import DEFAULT_DATASET, load_dataset

    benchmark_hashes = []
    for case in load_dataset(DEFAULT_DATASET):
        path = case.image_path(EVALUATION_DIR)
        if path and path.is_file():
            with Image.open(path) as img:
                benchmark_hashes.append((case.case_id, imagehash.phash(img.convert("RGB"))))
    leaks: List[str] = []
    for image_path in calibration_images:
        with Image.open(image_path) as img:
            h = imagehash.phash(img.convert("RGB"))
        for case_id, other in benchmark_hashes:
            if h - other <= LEAK_HAMMING:
                leaks.append(f"{image_path.name} ~ benchmark case {case_id}")
    return leaks


def default_scorer() -> Callable[[Path], Optional[float]]:
    from PIL import Image, ImageOps

    from agents.forensics_agent import _vit_score

    def score(path: Path) -> Optional[float]:
        with Image.open(path) as img:
            value, error, _ = _vit_score(ImageOps.exif_transpose(img).convert("RGB"))
        if error:
            logger.warning("No score for %s: %s", path.name, error)
        return value

    return score


def calibrate(
    real_paths: Sequence[Path],
    ai_paths: Sequence[Path],
    max_fpr: float,
    model: str,
    scorer: Callable[[Path], Optional[float]],
) -> Dict[str, object]:
    real = [s for s in (scorer(p) for p in real_paths) if s is not None]
    ai = [s for s in (scorer(p) for p in ai_paths) if s is not None]
    chosen = choose_threshold(real, ai, max_fpr)
    return {
        "model": model,
        "created": date.today().isoformat(),
        "target_fpr": max_fpr,
        "n_real": len(real),
        "n_ai": len(ai),
        "auc": roc_auc(real, ai),
        **chosen,
        "scores": {"real": real, "ai": ai},
        "note": "Small calibration sample; no statistical significance is claimed.",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-fpr", type=float, default=0.05, help="allowed false-alarm rate on real photos")
    parser.add_argument("--dir", type=Path, default=CALIBRATION_DIR)
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    real_paths, ai_paths = _images(args.dir / "real"), _images(args.dir / "ai")
    if len(real_paths) < MIN_PER_CLASS or len(ai_paths) < MIN_PER_CLASS:
        logger.error(
            "Need at least %d images in each of %s and %s (found %d real, %d ai).",
            MIN_PER_CLASS, args.dir / "real", args.dir / "ai", len(real_paths), len(ai_paths),
        )
        return 1
    leaks = benchmark_overlap([*real_paths, *ai_paths])
    if leaks:
        logger.error("Calibration images overlap the benchmark; remove them first:\n  %s", "\n  ".join(leaks))
        return 1

    from agents.forensics_agent import AI_DETECTOR_MODEL

    result = calibrate(real_paths, ai_paths, args.max_fpr, AI_DETECTOR_MODEL, default_scorer())
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "threshold=%.3f  FPR on real=%.2f  TPR on AI=%.2f  AUC=%s  (n_real=%d, n_ai=%d) -> %s",
        result["threshold"], result["fpr_on_real"], result["tpr_on_ai"],
        f"{result['auc']:.3f}" if result["auc"] is not None else "n/a",
        result["n_real"], result["n_ai"], args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
