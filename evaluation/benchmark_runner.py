"""Benchmark runner: ablation study over the labelled cases in ``evaluation/dataset.json``.

Each case is ingested once and the identical initial state is then run through every requested
graph variant with the cache bypassed. Per-case raw outputs are written next to the figures so
every number can be traced. Numbers are reported exactly as produced (see CLAUDE.md,
"Evaluation integrity"): nothing here adjusts, filters or re-labels predictions.

Usage:
    python evaluation/benchmark_runner.py                       # with and without the red team
    python evaluation/benchmark_runner.py --modes full,no_da,no_context
    python evaluation/benchmark_runner.py --resume evaluation/results/20261212-101500
    python evaluation/benchmark_runner.py --report-only evaluation/results/20261212-101500
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

EVALUATION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALUATION_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.state import VERDICT_VALUES, Verdict  # noqa: E402

logger = logging.getLogger("benchmark")

DEFAULT_DATASET = EVALUATION_DIR / "dataset.json"
DEFAULT_RESULTS_DIR = EVALUATION_DIR / "results"
FIGURE_DPI = 300

POSITIVE_VERDICTS = frozenset(
    {
        Verdict.OUT_OF_CONTEXT.value,
        Verdict.DIGITALLY_MANIPULATED.value,
        Verdict.AI_GENERATED.value,
        Verdict.FALSE_CLAIM.value,
    }
)


@dataclass(frozen=True)
class Mode:
    """One graph variant of the ablation study."""

    name: str
    label: str
    use_devils_advocate: bool
    use_context_analysis: bool


MODES: Dict[str, Mode] = {
    "full": Mode("full", "With red team", True, True),
    "no_da": Mode("no_da", "Without red team", False, True),
    "no_context": Mode("no_context", "Without situation analysis", True, False),
}
DEFAULT_MODES = ("full", "no_da")


# Dataset ---------------------------------------------------------------------------------


@dataclass
class BenchmarkCase:
    case_id: str
    label: str
    claim: str
    source: str
    image: Optional[str] = None
    url: Optional[str] = None
    notes: str = ""
    image_source_url: Optional[str] = None

    def image_path(self, base: Path) -> Optional[Path]:
        return (base / self.image).resolve() if self.image else None


def load_dataset(path: Path) -> List[BenchmarkCase]:
    """Load and validate the dataset; every case needs a label, a claim, a source and an input."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_cases = data.get("cases", []) if isinstance(data, dict) else data
    cases: List[BenchmarkCase] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_cases):
        where = f"case #{index + 1} ({raw.get('case_id', '?')})"
        case = BenchmarkCase(
            case_id=str(raw.get("case_id") or "").strip(),
            label=str(raw.get("label") or "").strip(),
            claim=str(raw.get("claim") or "").strip(),
            source=str(raw.get("source") or "").strip(),
            image=raw.get("image") or None,
            url=raw.get("url") or None,
            notes=str(raw.get("notes") or ""),
            image_source_url=raw.get("image_source_url") or None,
        )
        if not case.case_id or case.case_id in seen:
            raise ValueError(f"{where}: missing or duplicate case_id")
        if case.label not in VERDICT_VALUES:
            raise ValueError(f"{where}: label {case.label!r} is not one of {VERDICT_VALUES}")
        if not case.claim:
            raise ValueError(f"{where}: claim is required")
        if not case.source:
            raise ValueError(f"{where}: source (where the ground truth comes from) is required")
        if not case.image and not case.url:
            raise ValueError(f"{where}: give an image path or a url")
        seen.add(case.case_id)
        cases.append(case)
    return cases


def missing_images(cases: List[BenchmarkCase], base: Path) -> List[str]:
    """Cases whose image file is not on disk (checked before a run, so it never stops halfway)."""
    return [c.case_id for c in cases if c.image and not (base / c.image).is_file()]


# Metrics ---------------------------------------------------------------------------------


@dataclass
class ModeMetrics:
    n: int
    labels: List[str]
    confusion: List[List[int]]
    per_class: Dict[str, Dict[str, Optional[float]]]
    macro_f1: Optional[float]
    accuracy: Optional[float]
    authentic_cases: int
    false_positives: int
    true_negatives: int
    false_positive_rate: Optional[float]
    inconclusive_on_authentic: int
    abstentions: Dict[str, int]
    failed_runs: int
    inconclusive_rate: Optional[float] = None
    within_run: Dict[str, Any] = field(default_factory=dict)


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    return None if denominator == 0 else numerator / denominator


def confusion_matrix(truth: Sequence[str], predicted: Sequence[str], labels: Sequence[str]) -> List[List[int]]:
    """Rows are ground truth, columns are predictions, both in ``labels`` order."""
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for t, p in zip(truth, predicted):
        matrix[index[t]][index[p]] += 1
    return matrix


def compute_metrics(records: Sequence[Mapping[str, Any]]) -> ModeMetrics:
    """Metrics of SPEC.md section 4 over one mode's records.

    Each record has ``label`` (ground truth), ``predicted`` (final category, or ``None`` when the
    run crashed) and optionally ``initial`` (the rule verdict before the red team's downgrades). A crashed run is counted as
    ``Inconclusive`` and also reported in ``failed_runs``.
    """
    labels = list(VERDICT_VALUES)
    truth = [r["label"] for r in records]
    predicted = [r.get("predicted") or Verdict.INCONCLUSIVE.value for r in records]
    failed = sum(1 for r in records if not r.get("predicted"))
    matrix = confusion_matrix(truth, predicted, labels)

    per_class: Dict[str, Dict[str, Optional[float]]] = {}
    f1_values: List[float] = []
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        predicted_count = sum(row[i] for row in matrix)
        support = sum(matrix[i])
        precision = _ratio(tp, predicted_count)
        recall = _ratio(tp, support)
        f1: Optional[float] = None
        if precision is not None and recall is not None:
            f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": float(support)}
        if support > 0 and f1 is not None:
            f1_values.append(f1)
        elif support > 0:
            f1_values.append(0.0)

    authentic = [(t, p) for t, p in zip(truth, predicted) if t == Verdict.AUTHENTIC.value]
    fp = sum(1 for _, p in authentic if p in POSITIVE_VERDICTS)
    tn = len(authentic) - fp
    correct = sum(1 for t, p in zip(truth, predicted) if t == p)

    abstentions: Dict[str, int] = {}
    for t, p in zip(truth, predicted):
        if p == Verdict.INCONCLUSIVE.value:
            abstentions[t] = abstentions.get(t, 0) + 1

    within: Dict[str, Any] = {}
    initial_pairs = [(r["label"], r.get("initial"), p) for r, p in zip(records, predicted) if r.get("initial")]
    if initial_pairs:
        within = {
            "n": len(initial_pairs),
            "accuracy_initial": _ratio(sum(1 for t, i, _ in initial_pairs if i == t), len(initial_pairs)),
            "accuracy_final": _ratio(sum(1 for t, _, f in initial_pairs if f == t), len(initial_pairs)),
            "flip_rate": _ratio(sum(1 for _, i, f in initial_pairs if i != f), len(initial_pairs)),
            "corrections": sum(1 for t, i, f in initial_pairs if i != t and f == t),
            "regressions": sum(1 for t, i, f in initial_pairs if i == t and f != t),
        }

    return ModeMetrics(
        n=len(records),
        labels=labels,
        confusion=matrix,
        per_class=per_class,
        macro_f1=(sum(f1_values) / len(f1_values)) if f1_values else None,
        accuracy=_ratio(correct, len(records)),
        authentic_cases=len(authentic),
        false_positives=fp,
        true_negatives=tn,
        false_positive_rate=_ratio(fp, fp + tn),
        inconclusive_on_authentic=sum(1 for _, p in authentic if p == Verdict.INCONCLUSIVE.value),
        inconclusive_rate=_ratio(sum(1 for p in predicted if p == Verdict.INCONCLUSIVE.value), len(predicted)),
        abstentions=abstentions,
        failed_runs=failed,
        within_run=within,
    )


# Running ---------------------------------------------------------------------------------

Pipeline = Callable[[Dict[str, Any], Mode], Dict[str, Any]]
Ingest = Callable[[BenchmarkCase], Dict[str, Any]]


def default_ingest(case: BenchmarkCase) -> Dict[str, Any]:
    from core.ingestion import MediaIngestor

    ingestor = MediaIngestor()
    image = case.image_path(EVALUATION_DIR)
    if image is not None:
        state = ingestor.ingest_from_upload(image, case.claim)
    else:
        state = ingestor.ingest_from_url(str(case.url), case.claim)
    # The case's own published fact-check is the answer key: OSINT must not find and cite it.
    state["excluded_sources"] = [u for u in (case.source, case.image_source_url) if u]
    return state


def default_pipeline(state: Dict[str, Any], mode: Mode) -> Dict[str, Any]:
    from core.graph import run_investigation

    return dict(
        run_investigation(
            state,  # type: ignore[arg-type]
            use_devils_advocate=mode.use_devils_advocate,
            use_cache=False,
            use_context_analysis=mode.use_context_analysis,
        )
    )


_RAW_KEYS = (
    "case_id",
    "claim_text",
    "case_context",
    "forensics_report",
    "osint_report",
    "claim_report",
    "evidence_items",
    "red_team_challenges",
    "decision",
    "final_verdict",
    "errors",
    "evidence_log",
)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def run_benchmark(
    cases: Sequence[BenchmarkCase],
    modes: Sequence[Mode],
    run_dir: Path,
    *,
    ingest: Ingest = default_ingest,
    pipeline: Pipeline = default_pipeline,
) -> None:
    """Run every case through every mode, writing ``raw/<mode>/<case_id>.json`` as it goes.

    Cases whose raw file already exists are skipped, so an interrupted run (rate limits) can be
    resumed with ``--resume``.
    """
    for number, case in enumerate(cases, start=1):
        pending = [m for m in modes if not (run_dir / "raw" / m.name / f"{case.case_id}.json").exists()]
        if not pending:
            logger.info("[%d/%d] %s already done", number, len(cases), case.case_id)
            continue
        logger.info("[%d/%d] %s (truth=%s)", number, len(cases), case.case_id, case.label)
        try:
            base_state = ingest(case)
            ingest_error = None
        except Exception as exc:
            logger.warning("Ingestion failed for %s: %s", case.case_id, exc)
            base_state, ingest_error = {}, f"{type(exc).__name__}: {exc}"

        for mode in pending:
            record: Dict[str, Any] = {
                "benchmark_case_id": case.case_id,
                "label": case.label,
                "source": case.source,
                "mode": mode.name,
            }
            started = time.perf_counter()
            if ingest_error:
                record.update({"predicted": None, "initial": None, "run_error": f"ingestion: {ingest_error}"})
            else:
                try:
                    result = pipeline(copy.deepcopy(base_state), mode)
                    verdict = result.get("final_verdict") or {}
                    record.update(
                        {
                            "predicted": verdict.get("category"),
                            "initial": (result.get("decision") or {}).get("verdict_before_red_team"),
                            "risk_score": verdict.get("risk_score"),
                            "confidence": verdict.get("confidence"),
                            "output": {k: result.get(k) for k in _RAW_KEYS if k in result},
                        }
                    )
                except Exception as exc:
                    logger.exception("Pipeline crashed for %s (%s)", case.case_id, mode.name)
                    record.update({"predicted": None, "initial": None, "run_error": f"{type(exc).__name__}: {exc}"})
            record["seconds"] = round(time.perf_counter() - started, 2)
            _write_json(run_dir / "raw" / mode.name / f"{case.case_id}.json", record)
            logger.info("    %-10s -> %s", mode.name, record.get("predicted"))


def load_records(run_dir: Path, mode: Mode) -> List[Dict[str, Any]]:
    folder = run_dir / "raw" / mode.name
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]


# Reporting -------------------------------------------------------------------------------


def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def write_report(run_dir: Path, modes: Sequence[Mode], dataset_path: Path) -> Dict[str, Any]:
    """Compute metrics from the raw files, write summary.json, summary.md and the figures."""
    summary: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "dataset": str(dataset_path),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "note": "Small sample; counts are shown and no statistical significance is claimed.",
        "modes": {},
    }
    metrics_by_mode: Dict[str, ModeMetrics] = {}
    for mode in modes:
        records = load_records(run_dir, mode)
        if not records:
            continue
        metrics = compute_metrics(records)
        metrics_by_mode[mode.name] = metrics
        summary["modes"][mode.name] = {"label": mode.label, **metrics.__dict__}
    _write_json(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(_markdown(metrics_by_mode), encoding="utf-8")
    try:
        make_figures(run_dir, metrics_by_mode)
    except ImportError:
        logger.warning("matplotlib is not installed; figures skipped (pip install matplotlib)")
    return summary


def _markdown(metrics_by_mode: Mapping[str, ModeMetrics]) -> str:
    lines = ["# Benchmark summary", ""]
    for name, m in metrics_by_mode.items():
        lines += [
            f"## {MODES[name].label} (n = {m.n})",
            "",
            f"- Accuracy: {_fmt(m.accuracy)}   Macro-F1: {_fmt(m.macro_f1)}",
            f"- False-positive rate: {_fmt(m.false_positive_rate)} "
            f"({m.false_positives} FP / {m.authentic_cases} Authentic cases; "
            f"{m.inconclusive_on_authentic} Inconclusive on Authentic)",
            f"- Inconclusive rate (all cases): {_fmt(m.inconclusive_rate)}",
            f"- Crashed or un-ingested runs (counted as Inconclusive): {m.failed_runs}",
            f"- Inconclusive by ground truth: {m.abstentions or 'none'}",
        ]
        if m.within_run:
            w = m.within_run
            lines.append(
                f"- Before/after the red team (n = {w['n']}): before acc {_fmt(w['accuracy_initial'])}, final acc "
                f"{_fmt(w['accuracy_final'])}, flip rate {_fmt(w['flip_rate'])}, "
                f"corrections {w['corrections']}, regressions {w['regressions']}"
            )
        lines += ["", "| Class | Support | Precision | Recall | F1 |", "|---|---|---|---|---|"]
        for label in m.labels:
            pc = m.per_class[label]
            lines.append(
                f"| {label} | {int(pc['support'] or 0)} | {_fmt(pc['precision'])} | {_fmt(pc['recall'])} | {_fmt(pc['f1'])} |"
            )
        lines.append("")
    lines.append("Small sample: counts are shown and no statistical significance is claimed.")
    return "\n".join(lines) + "\n"


def make_figures(run_dir: Path, metrics_by_mode: Mapping[str, ModeMetrics]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = run_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    short = {v: v.replace("Digitally ", "").replace("-Generated", "-Gen") for v in VERDICT_VALUES}

    for name, m in metrics_by_mode.items():
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        ax.imshow(m.confusion, cmap="Blues")
        ticks = range(len(m.labels))
        ax.set_xticks(list(ticks), [short[label] for label in m.labels], rotation=30, ha="right")
        ax.set_yticks(list(ticks), [short[label] for label in m.labels])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground truth")
        peak = max((max(row) for row in m.confusion), default=0)
        for i, row in enumerate(m.confusion):
            for j, count in enumerate(row):
                ax.text(j, i, str(count), ha="center", va="center", color="white" if count > peak / 2 else "black")
        ax.set_title(f"{MODES[name].label} (n = {m.n})")
        fig.tight_layout()
        fig.savefig(figures / f"confusion_{name}.png", dpi=FIGURE_DPI)
        plt.close(fig)

    if not metrics_by_mode:
        return
    names = list(metrics_by_mode)
    width = 0.8 / len(names)
    labels = list(VERDICT_VALUES)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, name in enumerate(names):
        m = metrics_by_mode[name]
        values = [m.per_class[label]["f1"] or 0.0 for label in labels]
        ax.bar([i + k * width for i in range(len(labels))], values, width, label=f"{MODES[name].label} (n = {m.n})")
    ax.set_xticks([i + width * (len(names) - 1) / 2 for i in range(len(labels))], [short[x] for x in labels])
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title("Per-class F1")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "f1_per_class.png", dpi=FIGURE_DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    fp_counts = [metrics_by_mode[n].false_positives for n in names]
    authentic = [metrics_by_mode[n].authentic_cases for n in names]
    bars = ax.bar([MODES[n].label for n in names], fp_counts, color="#dc2626")
    for bar, fp, total in zip(bars, fp_counts, authentic):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{fp}/{total}", ha="center", va="bottom")
    ax.set_ylabel("False positives (count)")
    ax.set_title("False positives on Authentic cases")
    fig.tight_layout()
    fig.savefig(figures / "false_positives.png", dpi=FIGURE_DPI)
    plt.close(fig)


# CLI -------------------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--modes", default=",".join(DEFAULT_MODES), help=f"comma list of {', '.join(MODES)}")
    parser.add_argument("--limit", type=int, default=None, help="only the first N cases (smoke test)")
    parser.add_argument("--resume", type=Path, default=None, help="continue an existing run folder")
    parser.add_argument("--report-only", type=Path, default=None, help="recompute metrics for a run folder")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        modes = [MODES[name.strip()] for name in args.modes.split(",") if name.strip()]
    except KeyError as exc:
        parser.error(f"unknown mode {exc}")

    if args.report_only:
        summary = write_report(args.report_only, modes, args.dataset)
        logger.info("Report written to %s", args.report_only)
        return 0 if summary["modes"] else 1

    cases = load_dataset(args.dataset)
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        logger.error("No cases in %s. Add labelled cases first (see evaluation/README.md).", args.dataset)
        return 1
    missing = missing_images(cases, Path(args.dataset).resolve().parent)
    if missing:
        logger.error(
            "Image file missing for %d case(s): %s. Save each image from the case's image_source_url "
            "as evaluation/images/<case_id>.jpg (see evaluation/README.md).", len(missing), ", ".join(missing),
        )
        return 1

    run_dir = args.resume or DEFAULT_RESULTS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        run_dir / "run_config.json",
        {"dataset": str(args.dataset), "modes": [m.__dict__ for m in modes], "cases": [c.case_id for c in cases]},
    )
    run_benchmark(cases, modes, run_dir)
    write_report(run_dir, modes, args.dataset)
    logger.info("Done. Results in %s", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
