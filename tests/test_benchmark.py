"""Benchmark runner: dataset validation, metric definitions (SPEC.md section 4) and a mocked run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from evaluation.benchmark_runner import (
    MODES,
    BenchmarkCase,
    compute_metrics,
    load_dataset,
    run_benchmark,
    write_report,
)


def _rec(label: str, predicted: Any, initial: Any = None) -> Dict[str, Any]:
    return {"label": label, "predicted": predicted, "initial": initial}


def test_false_positive_rate_counts_only_guilty_verdicts_on_authentic() -> None:
    records = [
        _rec("Authentic", "Authentic"),
        _rec("Authentic", "Out-of-Context"),
        _rec("Authentic", "Inconclusive"),
        _rec("Authentic", "AI-Generated"),
        _rec("Out-of-Context", "Out-of-Context"),
    ]
    m = compute_metrics(records)
    assert m.authentic_cases == 4
    assert m.false_positives == 2
    assert m.true_negatives == 2  # Inconclusive is non-positive
    assert m.false_positive_rate == pytest.approx(0.5)
    assert m.inconclusive_on_authentic == 1


def test_per_class_scores_and_crashed_run() -> None:
    records = [
        _rec("AI-Generated", "AI-Generated"),
        _rec("AI-Generated", None),  # crashed run -> counted as Inconclusive
        _rec("Digitally Manipulated", "AI-Generated"),
    ]
    m = compute_metrics(records)
    ai = m.per_class["AI-Generated"]
    assert ai["precision"] == pytest.approx(0.5)
    assert ai["recall"] == pytest.approx(0.5)
    assert ai["f1"] == pytest.approx(0.5)
    assert m.failed_runs == 1
    assert m.abstentions == {"AI-Generated": 1}
    assert sum(sum(row) for row in m.confusion) == 3


def test_within_run_corrections_and_regressions() -> None:
    records = [
        _rec("Authentic", "Authentic", initial="Out-of-Context"),  # correction
        _rec("Out-of-Context", "Inconclusive", initial="Out-of-Context"),  # regression
        _rec("AI-Generated", "AI-Generated", initial="AI-Generated"),
    ]
    w = compute_metrics(records).within_run
    assert w["corrections"] == 1
    assert w["regressions"] == 1
    assert w["flip_rate"] == pytest.approx(2 / 3)


def test_dataset_validation_rejects_missing_source(tmp_path: Path) -> None:
    path = tmp_path / "d.json"
    path.write_text(json.dumps({"cases": [{"case_id": "a", "label": "Authentic", "claim": "x", "image": "i.jpg"}]}))
    with pytest.raises(ValueError, match="source"):
        load_dataset(path)


def test_dataset_validation_rejects_unknown_label(tmp_path: Path) -> None:
    path = tmp_path / "d.json"
    path.write_text(
        json.dumps({"cases": [{"case_id": "a", "label": "Fake", "claim": "x", "image": "i.jpg", "source": "s"}]})
    )
    with pytest.raises(ValueError, match="label"):
        load_dataset(path)


def test_shipped_dataset_loads() -> None:
    load_dataset(Path(__file__).resolve().parents[1] / "evaluation" / "dataset.json")


def test_mocked_run_writes_raw_outputs_summary_and_figures(tmp_path: Path) -> None:
    cases = [
        BenchmarkCase("c1", "Authentic", "claim one", "https://example.org/1", image="images/c1.jpg"),
        BenchmarkCase("c2", "Out-of-Context", "claim two", "https://example.org/2", image="images/c2.jpg"),
    ]
    calls = []

    def fake_ingest(case: BenchmarkCase) -> Dict[str, Any]:
        return {"case_id": case.case_id, "claim_text": case.claim}

    def fake_pipeline(state: Dict[str, Any], mode: Any) -> Dict[str, Any]:
        calls.append((state["case_id"], mode.name))
        guilty = mode.name == "no_da" or state["case_id"] == "c2"
        category = "Out-of-Context" if guilty else "Authentic"
        return {**state, "initial_verdict_guess": "Out-of-Context", "final_verdict": {"category": category}}

    modes = [MODES["full"], MODES["no_da"]]
    run_benchmark(cases, modes, tmp_path, ingest=fake_ingest, pipeline=fake_pipeline)
    run_benchmark(cases, modes, tmp_path, ingest=fake_ingest, pipeline=fake_pipeline)  # resume: no rerun
    assert len(calls) == 4

    summary = write_report(tmp_path, modes, tmp_path / "dataset.json")
    assert summary["modes"]["full"]["false_positives"] == 0
    assert summary["modes"]["no_da"]["false_positives"] == 1
    assert (tmp_path / "raw" / "full" / "c1.json").exists()
    assert (tmp_path / "summary.md").read_text(encoding="utf-8").count("n = 2") >= 2
    assert (tmp_path / "figures" / "confusion_full.png").exists()
    assert (tmp_path / "figures" / "false_positives.png").exists()


def test_missing_images_are_reported_before_a_run(tmp_path: Path) -> None:
    from evaluation.benchmark_runner import BenchmarkCase, missing_images

    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a.jpg").write_bytes(b"x")
    cases = [
        BenchmarkCase(case_id="a", label="Authentic", claim="c", source="s", image="images/a.jpg"),
        BenchmarkCase(case_id="b", label="Authentic", claim="c", source="s", image="images/b.jpg"),
        BenchmarkCase(case_id="c", label="Authentic", claim="c", source="s", url="https://example.org/p"),
    ]
    assert missing_images(cases, tmp_path) == ["b"]
