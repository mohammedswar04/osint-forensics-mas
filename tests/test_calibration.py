"""Forensics calibration: threshold choice, AUC, and how the agent uses the result."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agents.forensics_agent as forensics
from evaluation.calibrate_forensics import calibrate, choose_threshold, roc_auc


def test_threshold_respects_max_fpr() -> None:
    real = [0.1, 0.2, 0.3, 0.9]  # one real photo the classifier gets very wrong
    ai = [0.5, 0.8, 0.95, 0.99]
    chosen = choose_threshold(real, ai, max_fpr=0.25)
    assert chosen["fpr_on_real"] <= 0.25
    assert chosen["threshold"] == pytest.approx(0.5)
    assert chosen["tpr_on_ai"] == pytest.approx(1.0)

    strict = choose_threshold(real, ai, max_fpr=0.0)
    assert strict["fpr_on_real"] == 0.0
    assert strict["threshold"] > 0.9
    assert strict["tpr_on_ai"] == pytest.approx(0.5)


def test_auc() -> None:
    assert roc_auc([0.1, 0.2], [0.8, 0.9]) == 1.0
    assert roc_auc([0.5], [0.5]) == 0.5
    assert roc_auc([], [0.5]) is None


def test_calibrate_skips_unscorable_images(tmp_path: Path) -> None:
    scores = {"r1": 0.1, "r2": None, "a1": 0.9}
    result = calibrate(
        [tmp_path / "r1", tmp_path / "r2"], [tmp_path / "a1"], 0.0, "m", lambda p: scores[p.name]
    )
    assert result["n_real"] == 1 and result["n_ai"] == 1


def test_estimate_uses_one_source_never_a_blend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(forensics, "load_calibration", lambda: None)
    assert forensics._ai_estimate(0.42, 0.9)[0] == 0.42
    assert forensics._ai_estimate(None, 0.3)[0] == 0.3
    assert forensics._ai_estimate(None, None)[0] is None


def test_calibration_only_applies_to_the_same_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"model": "other/model", "threshold": 0.7}))
    assert forensics.load_calibration(path) is None
    path.write_text(json.dumps({"model": forensics.AI_DETECTOR_MODEL, "threshold": 0.7, "n_real": 20, "n_ai": 20,
                                "fpr_on_real": 0.05, "tpr_on_ai": 0.6}))
    data = forensics.load_calibration(path)
    assert data is not None
    monkeypatch.setattr(forensics, "load_calibration", lambda: data)
    view = forensics._calibration_view(0.8)
    assert view["available"] and view["above_threshold"] is True
    assert forensics._calibration_view(0.5)["above_threshold"] is False
