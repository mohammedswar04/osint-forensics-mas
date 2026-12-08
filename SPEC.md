# SPEC — OSINT Disinformation & Media Provenance Multi-Agent System

Status: Phase 1 (architecture specs and core infrastructure).
Companion documents: [requirements.md](requirements.md) (what the system must do) and
[design.md](design.md) (how it is built).

## 1. System overview

The system verifies the provenance of a news image together with the textual claim that
accompanies it. A user submits an image (file upload or the URL of a post or article) and a
claim. The system answers one question: **is this image, with this claim, what it says it is?**

It answers with exactly one of five verdict categories:

| Category (code value)   | Arabic display name           | Meaning                                                        |
|-------------------------|-------------------------------|----------------------------------------------------------------|
| `Authentic`             | صحيحة                         | The image is genuine and the claim matches its real context.   |
| `Out-of-Context`        | مضللة (خارج السياق)           | A real image reused with a false claim (time, place or event). |
| `Digitally Manipulated` | معدّلة رقمياً                  | Pixels were edited: splicing, cloning, removal, retouching.    |
| `AI-Generated`          | مفبركة بالذكاء الاصطناعي       | The image was synthesized by a generative model.               |
| `Inconclusive`          | غير حاسمة                     | Evidence is missing, weak or contradictory.                    |

Each verdict carries a risk score (0–100), a confidence (0.0–1.0) and a detailed report in
Modern Standard Arabic. Forensic scores are probabilities; the report says so and states what
each piece of evidence cannot show.

Three problems shape the design:

1. **Cheapfakes.** Most fake news reuses a real, old photo with a new caption. Pixel forensics
   reports such an image as clean, so open-source tracing (OSINT) and geo/weather consistency
   checks are first-class evidence, not extras.
2. **False positives.** Messaging and social platforms recompress images and strip EXIF.
   Missing metadata and recompression artifacts are not evidence of tampering. A dedicated
   devil's advocate agent attacks exactly this kind of weak evidence before the judge rules.
3. **Cost and availability.** Only free cloud tiers are used, and every cloud call has a local
   Ollama fallback so a live demo survives quota exhaustion or a network outage.

## 2. Actors

| Actor                 | Role                                                                        |
|-----------------------|-----------------------------------------------------------------------------|
| Analyst (end user)    | Submits an image or URL plus a claim; reads the Arabic verdict and PDF.      |
| Forensics agent       | ELA, 2D-FFT spectrum, ViT AI-image classifier, EXIF/C2PA inspection.         |
| OSINT agent           | Bilingual (ar/en) web search, pHash-confirmed matches, Wayback first capture.|
| GeoChrono agent       | VLM scene reading compared with Open-Meteo historical weather.               |
| Prosecutor agent      | Argues the claim is false; records `initial_verdict_guess`.                  |
| Devil's advocate      | Defends the image; challenges weak or over-interpreted evidence.             |
| Judge agent           | Weighs all evidence and both arguments; issues `final_verdict`.              |

## 3. End-to-end workflow

```
 Image / URL + claim
        │
        ▼
 ┌─────────────────────────────── Stage 0 ───────────────────────────────┐
 │ Ingestion: fetch URL (OpenGraph → yt-dlp → Playwright), verify image, │
 │ extract raw EXIF, write a clean pixel-only copy, detect language      │
 │ Security guard: screen claim, EXIF strings, scraped text              │
 │ Cache check: pHash (Hamming ≤ 4) AND claim embedding (cosine ≥ 0.90)  │
 └───────────────┬───────────────────────────────────┬───────────────────┘
          cache miss                            cache hit
                 │                                   │
                 ▼                                   │
 ┌────── Stage 0.5 (situation analysis) ──────┐      │
 │ kind of post, role of the image, key        │      │
 │ questions, which checks apply and how       │      │
 └──────────────────────┬──────────────────────┘      │
                        ▼                             ▼
 ┌──────────── Stage 1 (parallel) ────────────┐   stored report returned
 │ forensics_agent │ osint_agent │ geochrono   │   (no API call, < 0.2 s,
 └──────────────────────┬──────────────────────┘    "served from cache" badge)
                        ▼
 ┌──────────── Stage 2 (sequential courtroom) ──────────────┐
 │ prosecutor → devil's advocate (switchable) → judge        │
 └──────────────────────┬────────────────────────────────────┘
                        ▼
 Final verdict (category, risk score, confidence, Arabic report)
 → stored in cache → UI tabs + Arabic RTL PDF export
```

### 3.1 Inputs

- An image, either uploaded or referenced by a post/article URL.
- A claim. For URLs the claim is optional: it is taken from the page's `og:title` and
  `og:description` when not supplied.
- Optional claimed date and location. When absent, later phases extract them from the claim
  with the text LLM; when they still cannot be determined, the GeoChrono agent reports
  "not applicable" rather than guessing.

### 3.2 Stage 0 — ingestion, security, cache

1. A case workspace `temp_workspace/{case_id}/` is created.
2. The original bytes are stored untouched (forensics needs them: re-encoding destroys ELA and
   FFT signals).
3. The image header is validated with Pillow `Image.verify()`; the file is reopened and all
   EXIF tags, including GPS and timestamps, are decoded into `raw_exif`.
4. A clean, pixel-only RGB copy is written. All later stages except forensics use it.
5. The claim language is detected (`ar` when Arabic letters exceed 30% of alphabetic
   characters, otherwise `en`).
6. The security guard screens untrusted text (claim, EXIF strings, scraped text). Detected
   injection attempts are recorded as evidence.
7. The cache is consulted. A hit returns the stored investigation immediately.

### 3.2.1 Stage 0.5 — situation analysis

Before any technical test, a situation analyst decides what kind of post this is and what the
image is claimed to show. The same evidence means different things in different posts: an old
photo is expected in a missing-person appeal or an obituary, but it is a red flag in "breaking
news, happening now". The analyst records:

- the post type and the image's role (documentary, identification, illustrative);
- whether the claim depends on the photo being recent (`time_sensitive`);
- the questions that actually decide the case, and what is normal for this kind of post;
- how costly a wrong "fake" label would be;
- which checks to run, and how to read each one's result.

Fixed rules decide the routing (for example, no weather check for a portrait). Skipped checks
are reported as "not relevant", not as missing evidence. If the analysis fails, every check
runs as before. See design.md §2.2.1.

### 3.3 Stage 1 — parallel evidence gathering

The evidence agents selected by the situation analysis run in the same LangGraph superstep.
Each writes only its own report key. An agent that fails returns `status="failed"` with a
reason instead of raising.

### 3.4 Stage 2 — courtroom

1. **Prosecutor** builds the strongest case that the claim is false and records
   `initial_verdict_guess` (one of the five categories).
2. **Devil's advocate** attacks the prosecution: is the ELA noise or missing EXIF just platform
   recompression? Is this a real image in the wrong context rather than a fabricated one?
   This node can be removed for the ablation study.
3. **Judge** weighs the three evidence reports and both arguments and returns `final_verdict`.
   Missing evidence pushes toward `Inconclusive`, never toward a guilty verdict.

### 3.5 Output

- `final_verdict.category` — one of the five category strings.
- `final_verdict.risk_score` — integer 0–100.
- `final_verdict.confidence` — float 0.0–1.0.
- `final_verdict.detailed_arabic_report` — Modern Standard Arabic, right-to-left.

The UI (Phase 7) shows the live agent graph, original vs ELA, the AI-probability gauge,
historical source links and the courtroom debate, and exports an Arabic PDF. English output is
available for English claims (`language="en"`), but the judge's detailed report is always
Arabic.

## 4. Evaluation

The evaluation answers whether the courtroom, and in particular the devil's advocate, lowers
false positives without losing recall. Numbers are reported exactly as the pipeline produces
them; see "Evaluation integrity" in `CLAUDE.md`.

### 4.1 Dataset

Each benchmark case has a ground-truth category and a documented source in a dataset file under
`evaluation/`. Benchmark runs bypass the cache. The initial benchmark has about 20 cases, so
figures show counts, the sample size is printed with every result, and no claim of statistical
significance is made.

### 4.2 Within-run comparison: `initial_verdict_guess` vs `final_verdict`

Every run stores both the prosecutor's `initial_verdict_guess` and the judge's
`final_verdict.category`. Over the benchmark:

| Metric                | Definition                                                                     |
|-----------------------|--------------------------------------------------------------------------------|
| Accuracy (initial)    | Share of cases where `initial_verdict_guess` equals ground truth.              |
| Accuracy (final)      | Share of cases where `final_verdict.category` equals ground truth.             |
| Flip rate             | Share of cases where the final category differs from the initial guess.        |
| Corrections           | Count of cases where initial was wrong and final is right.                     |
| Regressions           | Count of cases where initial was right and final is wrong.                     |
| Abstentions           | Count of `Inconclusive` finals, reported separately with their ground truth.   |

Corrections minus regressions is the net effect of the defence and judgement steps.

### 4.3 Ablation: with vs without the devil's advocate

The identical graph is built twice through `build_graph(use_devils_advocate=True|False)` and run
on every case with fixed seeds and the lowest temperature each provider allows. For each mode:

- Confusion matrix over the five categories (counts).
- Per-class precision, recall and F1, plus macro-F1.
- **False-positive rate.** A case is *positive* when the predicted category is any of
  `Out-of-Context`, `Digitally Manipulated` or `AI-Generated`. A false positive is a case whose
  ground truth is `Authentic` but whose prediction is positive. FPR = FP / (FP + TN) over
  ground-truth `Authentic` cases; `Inconclusive` predictions on `Authentic` cases count as
  non-positive and are also listed separately.
- Cohort-level figures exported at 300 DPI, with per-case raw outputs saved next to them so
  every number in the thesis can be traced to a run.

If the devil's advocate does not improve F1 or FPR, that is reported as the finding.

### 4.4 Operational metrics

- Cache-hit latency (target < 0.2 s, no API calls).
- Share of LLM calls served by each backend (cloud vs Ollama fallback).
- Per-agent failure counts and reasons.

## 5. Phase plan

| Phase | Deliverable                                                                  |
|-------|------------------------------------------------------------------------------|
| 1     | Specs, `requirements.txt`, `.env.example`, `config.py`, `core/state.py`, `core/cache_manager.py`, `core/ingestion.py` |
| 2     | `core/security_guard.py`                                                     |
| 3     | `agents/forensics_agent.py`                                                  |
| 4     | `agents/osint_agent.py`, `agents/geochrono_agent.py`                         |
| 5     | `agents/court_agents.py`, `core/graph.py`                                    |
| 6     | `tests/test_pipeline.py` end to end with mocks                               |
| 7     | `app.py`, `exporter/`                                                        |
| 8     | `evaluation/benchmark_runner.py`, `run_project.py`                           |
| 9     | Specs updated to match what was built                                        |
