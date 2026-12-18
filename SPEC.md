# SPEC — OSINT Disinformation & Media Provenance Multi-Agent System

Status: built through Phase 9; this document describes the system as implemented (2026-12-12).
Companion documents: [requirements.md](requirements.md) (what the system must do) and
[design.md](design.md) (how it is built).

## 1. System overview

The system verifies the provenance of a news image together with the textual claim that
accompanies it. A user submits an image (file upload or the URL of a post or article) and a
claim. The system verifies the post as a whole and answers three questions:

1. **Is the text true?** Do fact-checks and news sources confirm or refute its statements?
2. **Is the image AI-generated or digitally edited?**
3. **Does the image belong to this post?** Is it from the claimed event, time and place?

A situation analysis runs first and decides which checks apply; the text check runs in
parallel with the image checks. The report states the answer to each question.

It answers with exactly one of six verdict categories:

| Category (code value)   | Arabic display name           | Meaning                                                        |
|-------------------------|-------------------------------|----------------------------------------------------------------|
| `Authentic`             | صحيحة                         | The image is genuine and the claim matches its real context.   |
| `Out-of-Context`        | مضللة (خارج السياق)           | A real image reused with a false claim (time, place or event). |
| `Digitally Manipulated` | معدّلة رقمياً                  | Pixels were edited: splicing, cloning, removal, retouching.    |
| `AI-Generated`          | مفبركة بالذكاء الاصطناعي       | The image was synthesized by a generative model.               |
| `False Claim`           | خبر كاذب                      | The post's textual statement is itself false (refuted by sources). |
| `Inconclusive`          | غير حاسمة                     | Evidence is missing, weak or contradictory.                    |

Each verdict carries a risk score (0–100), a confidence (0.0–1.0) and a detailed report in
Modern Standard Arabic. Forensic scores are probabilities; the report says so and states what
each piece of evidence cannot show.

Three problems shape the design:

1. **Cheapfakes.** Most fake news reuses a real, old photo with a new caption. Pixel forensics
   reports such an image as clean, so open-source tracing (OSINT) and text verification are
   first-class evidence, not extras. (A geo/weather check existed until 2026-12-14; the owner
   removed it.)
2. **False positives.** Messaging and social platforms recompress images and strip EXIF.
   Missing metadata and recompression artifacts are not evidence of tampering. Fixed rules
   give such signals a weak or neutral weight, and a red team challenges the evidence behind
   the leading verdict before the decision is computed.
3. **Cost and availability.** Only free cloud tiers are used: Gemini and Cloudflare Workers AI
   share the tasks and OpenRouter's free models are the last resort, so a live demo survives one provider's quota exhaustion. (A local Ollama
   fallback existed until 2026-12-17.)

## 2. Actors

| Actor                 | Role                                                                        |
|-----------------------|-----------------------------------------------------------------------------|
| Analyst (end user)    | Submits an image or URL plus a claim; reads the Arabic verdict and PDF.      |
| Forensics agent       | 2D-FFT spectrum, ViT AI-image classifier, EXIF/C2PA inspection (ELA removed 2026-12-18; edits are found by comparing with an older copy, see OSINT). |
| Situation analyst     | Reads the post first: post type, role of the image, which checks apply.      |
| OSINT agent           | Reverse image search (optional), bilingual web search, pHash-confirmed matches, Wayback first capture.|
| Claim agent           | Checks the post's factual statements against fact-checks and news sources.   |
| Prosecutor agent      | Argues the claim is false; records `initial_verdict_guess`.                  |
| Devil's advocate      | Defends the image; challenges weak or over-interpreted evidence.             |
| Judge agent           | Weighs all evidence and both arguments; issues `final_verdict`.              |

## 3. End-to-end workflow

```
 Image / URL + claim
        │
        ▼
 ┌─────────────────────────────── Stage 0 ───────────────────────────────┐
 │ Ingestion: fetch URL (OpenGraph → yt-dlp → Playwright), reject login  │
 │ walls, verify image,                                                   │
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
 │ forensics │ osint │ claim                    │   (no API call, < 0.2 s,
 └──────────────────────┬──────────────────────┘    "served from cache" badge)
                        ▼
 ┌──────────── Stage 2 (sequential evidence matrix) ─────────┐
 │ red team (switchable) → rule decision → report writer      │
 └──────────────────────┬─────────────────────────────────────┘
                        ▼
 Final verdict (category, risk score, confidence, Arabic report)
 → stored in cache → UI tabs + Arabic RTL PDF export
```

### 3.1 Inputs

- An image, either uploaded or referenced by a post/article URL.
- A claim. For URLs the claim is optional: it is taken from the page's `og:title` and
  `og:description` when not supplied.
- Optional claimed date and location. When absent, the situation analysis extracts them from
  the claim; when they still cannot be determined, they stay unknown rather than guessed.
- Optional role of the image (documentary, identification, illustrative). When the user sets
  it, it overrides the situation analysis.

A URL that leads to a login page (Facebook, Instagram, X, LinkedIn and others serve one to
anonymous visitors) is rejected with an Arabic message asking the user to upload the image and
paste the text. The login page's own title and photo are never analysed as if they were the post.

### 3.2 Stage 0 — ingestion, security, cache

1. A case workspace `temp_workspace/{case_id}/` is created.
2. The original bytes are stored untouched (forensics needs them: re-encoding destroys FFT and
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

Fixed rules decide the routing; forensics, OSINT and the claim check always run. When the analyst is unsure (image role `unclear` or classification confidence below
0.6), every applicable check runs. Skipped checks are reported as "not relevant", not as
missing evidence. If the analysis fails, every check runs. See design.md §2.2.1.

### 3.3 Stage 1 — parallel evidence gathering

The evidence agents selected by the situation analysis run in the same LangGraph superstep:
forensics, OSINT and the claim agent. Each writes only its own report key. An agent
that fails returns `status="failed"` with a reason instead of raising.

The image check runs only when the user asks for it (`image_check`, off by default in both UIs,
on for the benchmark). Without it forensics is skipped, the two image questions are
`not_requested` and leave the risk score, and OSINT traces the story rather than the image:
the earliest report of the same story, how many independent outlets carry it near the claimed
date (with their AllSides rating), and when the post's own link first appeared. Rules:
`evaluation/EVIDENCE_RULES.md`, amendment 6. OSINT itself is a subgraph of parallel steps.

- **Forensics** reports the ViT classifier score as the AI-generation estimate (or the vision
  model's estimate when ViT is unavailable). The spectral score is shown separately and is
  never blended in. When `evaluation/calibration.json` exists for the same classifier, the
  report says whether the score is above the calibrated threshold.
- **Forensics** also fingerprints platform recompression (JPEG quality estimated from the
  quantisation tables, the platform's resize size, missing EXIF). This only explains weak
  signals away; it never accuses.
- **OSINT** looks for published fact-checks of the same image first (Google Fact Check Tools
  image search when the image has a public URL, then a local archive of fact-checked images,
  which also covers uploads). Only when none matched does it spend Serper.dev Google Lens
  credit. Then it searches the web and news in Arabic and English, GDELT news within ±7 days of
  the claimed date, and queries built from text read in the image (EasyOCR). Every candidate is
  confirmed by pHash, or by ORB keypoints when the copy is cropped or mirrored, before it
  counts; confirmed pages are dated by their own publication date and by Wayback. The UI also
  offers manual reverse-search links (Google Lens, Yandex, TinEye, Bing); their results are not
  part of the verdict. An uploaded image is published only with
  the user's consent (box «أوافق على نشر الصورة مؤقتاً للبحث عنها», off by default, shown for
  uploads with the image check on): a copy without metadata goes to tmpfiles.org under a random
  link for 60 seconds so Google Lens can search for it, and the run then checks that the link is
  dead. Without consent it is never re-hosted. No face recognition.
- **Claim agent** extracts up to three checkable statements, searches the Google Fact Check
  Tools API and news, and labels each statement supported, refuted, mixed or unverified. It
  checks named people against Wikidata (a person shown acting after their recorded death). It
  may cite only URLs it actually retrieved. No sources means "unverified", never "false". A
  source about another event or claim (the ship stuck "again", another date, a photo of the
  event) never refutes a statement.
- **Facts-only reading.** The text and OSINT agents read the post's facts, not its wording:
  `core/text_facts.clean_text` removes links, mentions, emojis and a fixed list of filler and
  clickbait phrases, and the situation analysis restates the rest as 1–5 neutral facts
  (`facts_ar`). The original text is kept for the cache and the report.
- **Outlet bias.** AllSides Media Bias Ratings (442 outlets, CC BY-NC 4.0, in
  `core/data/`). A text item whose citing sources are all rated Left or Right is downgraded
  one step; the publishing outlet's bias is one axis of the risk score. Bias never decides a
  verdict. AllSides covers mostly US outlets on a US left/right axis, so most Arabic outlets
  are unrated and no rating is invented.
- **Outlet ownership.** Wikidata owners (P127/P749, CC0) of 22 well-known Arabic and
  international news sites, reviewed by the owner (`core/data/media_ownership.json`,
  `core/media_ownership.py`). Outlets with the same owner count as one independent source in
  OSINT on the text. The report names the publishing outlet's owner and adds a
  conflict-of-interest note when a state or party owner is named in the post. Ownership is not
  a bias rating and never changes the verdict or the risk score (`EVIDENCE_RULES.md`, amendment 9).

### 3.4 Stage 2 — evidence matrix (Analysis of Competing Hypotheses)

The rules are frozen in `evaluation/EVIDENCE_RULES.md`; any later change is logged there.

1. **Evidence items.** Each completed report becomes items with a kind, a strength (strong = 3,
   moderate = 2, weak = 1) and a stance toward each hypothesis (`Authentic`, `Out-of-Context`,
   `Digitally Manipulated`, `AI-Generated`): consistent, inconsistent or neutral. Strength and
   stance come from a fixed table, never from a model.
2. **Red team.** For every moderate or strong item behind the leading hypothesis, the model
   proposes an alternative explanation. The item is downgraded one step only when the
   alternative is grounded in another item of an allowed kind (for example platform
   publisher text explains a text-only difference from an older copy). Ungrounded challenges are recorded without effect.
   This node can be removed for the ablation study.
3. **Decision.** For each hypothesis, the inconsistency score is the total weight of the items
   that contradict it. A guilty verdict needs a strong supporting item (or two moderate ones
   from different agents; a strong one when a false label would be costly) and a margin of at
   least 2 over `Authentic`. `Authentic` needs moderate or strong support and no moderate or
   strong contradiction. Ties and unmet conditions give `Inconclusive`. Confidence comes from
   a fixed formula; a failed agent caps confidence at 0.7.
   **Risk score** (`core/risk.py`, same formula for every post):
   `risk = round(100 × Σ wᵢ·sᵢ / Σ wᵢ)` over the checked axes: text truth (0.40), image
   AI-generated or edited (0.25), image belongs to the post (0.25), publishing outlet's
   AllSides bias (0.10). An axis that was not checked is left out and the weights
   renormalised. The UI and the report show every axis, its weight, score and contribution.
4. **Report.** The model writes the Arabic report around the computed verdict. A report that
   names another verdict is replaced by a fixed template.

The report writer, search planning and same-story checks use `gemini-3.5-flash-lite`; the red team
and the claim judgement use Cloudflare's `gpt-oss-120b`; `COURT_MODEL` (`gemini-3.5-flash`) is a reserve.
Every task falls back to the other providers (see design.md, section 6). Temperature is 0
by default.

### 3.5 Output

- `final_verdict.category` — one of the six category strings.
- `final_verdict.risk_score` — integer 0–100.
- `final_verdict.confidence` — float 0.0–1.0.
- `final_verdict.detailed_arabic_report` — Modern Standard Arabic, right-to-left.

The UI shows the live agent graph, the post image with differing regions framed vs its aligned older copy, the AI-image classifier score with its reading against the threshold, historical
source links with reverse-search links, the claim check and the evidence matrix, and exports
an Arabic report (PDF with WeasyPrint, standalone HTML when its system libraries are missing). English output is
available for English claims (`language="en"`), but the detailed report is always
Arabic.

## 4. Evaluation

The evaluation answers whether the evidence matrix, and in particular the red team, lowers
false positives without losing recall. Numbers are reported exactly as the pipeline produces
them; see "Evaluation integrity" in `CLAUDE.md`.

### 4.1 Dataset

Each benchmark case has a ground-truth category and a documented source in
`evaluation/dataset.json`; images go in `evaluation/images/`. Benchmark runs bypass the cache.
It holds 20 cases (5 per class) taken from published Misbar fact-checks; labels follow the
fact-check's finding and are never generated. Benchmark runs pass each case's own fact-check
URLs as `excluded_sources`, and the local fact-check archive skips every benchmark URL and image,
so OSINT cannot answer a case by finding its source. The initial benchmark has about 20 cases, so
figures show counts, the sample size is printed with every result, and no claim of statistical
significance is made.

### 4.2 Within-run comparison: before vs after the red team

Every run stores the rule verdict computed before the red team's downgrades
(`decision.verdict_before_red_team`) and the final `final_verdict.category`. Over the benchmark:

| Metric                | Definition                                                                     |
|-----------------------|--------------------------------------------------------------------------------|
| Accuracy (before)     | Share of cases where the verdict before the red team equals ground truth.      |
| Accuracy (final)      | Share of cases where `final_verdict.category` equals ground truth.             |
| Flip rate             | Share of cases where the final category differs from the verdict before.       |
| Corrections           | Count of cases where initial was wrong and final is right.                     |
| Regressions           | Count of cases where initial was right and final is wrong.                     |
| Abstentions           | Count of `Inconclusive` finals, reported separately with their ground truth.   |

Corrections minus regressions is the net effect of the red team.

### 4.3 Ablation: with vs without the red team

`evaluation/benchmark_runner.py` builds the identical graph in three modes, `full`, `no_da`
(without the red team) and `no_context` (without the situation analysis), and runs every
case at temperature 0. For each mode:

- Confusion matrix over the six categories (counts).
- Per-class precision, recall and F1, plus macro-F1.
- **False-positive rate.** A case is *positive* when the predicted category is any of
  `Out-of-Context`, `Digitally Manipulated` or `AI-Generated`. A false positive is a case whose
  ground truth is `Authentic` but whose prediction is positive. FPR = FP / (FP + TN) over
  ground-truth `Authentic` cases; `Inconclusive` predictions on `Authentic` cases count as
  non-positive and are also listed separately.
- **Inconclusive rate** over all cases, shown next to the FPR: a lower FPR bought by
  abstaining on everything is not an improvement.
- Cohort-level figures exported at 300 DPI, with per-case raw outputs saved next to them so
  every number in the thesis can be traced to a run.

If the red team does not improve F1 or FPR, that is reported as the finding.

### 4.3.1 Classifier calibration

`evaluation/calibrate_forensics.py` scores real and AI-generated images from
`evaluation/calibration/real/` and `evaluation/calibration/ai/` (at least 10 each) with the
forensics classifier and picks the lowest threshold whose false-alarm rate on the real images
stays at or below `--max-fpr` (default 0.05). It refuses to run if any calibration image matches
a benchmark image by pHash, so the benchmark is never tuned on itself.

### 4.4 Operational metrics

- Cache-hit latency (target < 0.2 s, no API calls).
- Share of LLM calls served by each backend (Gemini vs OpenRouter).
- Per-agent failure counts and reasons.

## 5. Phase plan

| Phase | Deliverable                                                                  |
|-------|------------------------------------------------------------------------------|
| 1     | Specs, `requirements.txt`, `.env.example`, `config.py`, `core/state.py`, `core/cache_manager.py`, `core/ingestion.py` |
| 2     | `core/security_guard.py`                                                     |
| 3     | `agents/forensics_agent.py`                                                  |
| 4     | `agents/osint_agent.py`, `agents/geochrono_agent.py` (removed 2026-12-14)    |
| 5     | `agents/court_agents.py`, `core/graph.py` (replaced in phase 11)             |
| 6     | `tests/test_pipeline.py` end to end with mocks                               |
| 7     | `app.py` (Streamlit UI, removed 2026-12-17; `web/` replaces it), `exporter/` |
| 8     | `evaluation/benchmark_runner.py`                                             |
| 9     | Specs updated to match what was built                                        |
| 10    | Login-wall rejection, routing under uncertainty, claim agent, reverse image search, court model and temperature 0, classifier calibration |
| 11    | Evidence matrix with frozen rules, red team, report writer (`core/evidence.py`, `agents/decision.py`); wider free OSINT: fact-checked image search and archive, GDELT, OCR, ORB, page dates, platform fingerprint, NOAA sun, OSM landmarks, USGS, Wikidata; dead code removed |
