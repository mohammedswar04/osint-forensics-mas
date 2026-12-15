# CLAUDE.md — osint_forensics_mas

Multi-agent digital forensics and OSINT system (graduation thesis project) that verifies
the provenance of a news image plus its textual claim. Pure Python, orchestrated with
LangGraph. It first analyses the situation (what kind of post this is and which checks
apply), then combines pixel forensics, open-source tracing, geo/weather consistency
checks, and an adversarial "courtroom" debate between LLM agents to reach a verdict with
a low false-positive rate.

The owner is an Arabic speaker. Talk to the owner in Arabic. Write code, identifiers,
comments, docstrings and commit messages in English. Everything the end user sees (UI
labels, the judge's report, the PDF) is Modern Standard Arabic, right-to-left.

## Current status (2026-12-09)

Built and working: config/router, state, ingestion, cache, all agents (including the
situation analyst), graph, Streamlit UI, Arabic report exporter, docs, and deployment.

- **Public repo:** https://github.com/mohammedswar04/osint-forensics-mas (branch `main`).
  Commits are authored as `mohammedswar04 <258499585+mohammedswar04@users.noreply.github.com>`
  (repo-local git config, so the owner's real email stays private).
- **Live app:** GitHub Codespace `osint-app-7vqpqxgx976jhwqwx`, public URL
  https://osint-app-7vqpqxgx976jhwqwx-8501.app.github.dev (works only while the
  codespace runs; visitors click "Continue" on GitHub's port notice once).
- **Not built yet:** `core/security_guard.py` (a pattern-based `detect_injection` in
  `agents/__init__.py` stands in), `tests/test_pipeline.py` and `tests/fixtures/`,
  `evaluation/benchmark_runner.py` plus its dataset, `run_project.py`.
- **Ad-hoc offline checks** used so far live outside the repo (scratchpad scripts that
  mock `LLMRouter.invoke_with_fallback`, DDGS and HTTP). Turn them into real pytest tests
  when building `tests/`.

## Why the design looks like this

Four problems drive every design decision. Keep them in mind when making trade-offs.

1. **Out-of-context images (cheapfakes).** Most fake news reuses a real, old image with a
   new claim. Pixel forensics alone says "clean", so the OSINT and geo/weather agents
   exist to catch what forensics cannot.
2. **Context decides what evidence means.** The same finding means different things in
   different posts: an old photo is expected in a missing-person appeal or an obituary,
   but it is a red flag in "breaking news, happening now". The situation analyst runs
   before any check so evidence is read in context (the owner asked for this explicitly
   after the system treated an old portrait in a missing-person appeal as suspicious).
3. **False positives.** WhatsApp, Facebook and Telegram recompress images and strip EXIF.
   Missing EXIF and compression artifacts are therefore *not* evidence of tampering. The
   devil's advocate agent exists to challenge exactly this kind of weak evidence.
4. **Cost and availability.** Only free tiers are used, and every cloud call has a
   fallback so a live demo survives rate limits or an outage.

## Layout

```
Claude-OSINT/
├── SPEC.md, requirements.md, design.md   # engineering docs; keep in sync with the code
├── README.md                # bilingual; also carries Hugging Face Space front matter
├── config.py                # Settings + LLMRouter: Gemini -> OpenRouter -> Ollama
├── app.py                   # Streamlit UI (RTL, live Graphviz, access-code gate)
├── Dockerfile               # Hugging Face Spaces image (unused: Docker Spaces now need PRO)
├── .devcontainer/           # GitHub Codespaces: Dockerfile, devcontainer.json, setup.sh, start.sh
├── core/
│   ├── state.py             # InvestigationState, Verdict enum, PIPELINE_VERSION
│   ├── ingestion.py         # MediaIngestor: requests -> yt-dlp -> Playwright, EXIF, clean copy
│   ├── cache_manager.py     # ForensicCacheManager: ChromaDB + pHash + demo cases
│   └── graph.py             # cache -> context -> selected agents -> court
├── agents/
│   ├── __init__.py          # invoke_structured, JSON repair, wrap_untrusted, http_get, cache singleton
│   ├── context_agent.py     # situation analysis + fixed routing rules
│   ├── forensics_agent.py   # ELA + 2D-FFT + ViT classifier + EXIF/C2PA
│   ├── osint_agent.py       # bilingual search (DuckDuckGo first, then other engines), pHash, Wayback
│   ├── geochrono_agent.py   # VLM scene reading + Open-Meteo weather + solar geometry
│   └── court_agents.py      # prosecutor, devil's advocate, judge
└── exporter/
    ├── report_template.html # Arabic RTL template (Jinja2)
    ├── pdf_generator.py     # build_report_context (shared with the UI) + WeasyPrint
    └── fonts/               # Amiri + Cairo (SIL OFL, licences included)
```

Runtime folders, all git-ignored: `.venv/`, `chroma_storage/`, `temp_workspace/`
(per-case files and `_http_cache/`), `temp/`.

## Commands

```bash
.venv\Scripts\python.exe -m pip install -r requirements.txt   # Python 3.12+ (local venv is 3.14)
.venv\Scripts\python.exe -m playwright install chromium
.venv\Scripts\python.exe -m streamlit run app.py              # UI on localhost:8501
```

`.claude/launch.json` defines `streamlit-app` for `preview_start`. Setting
`HF_HUB_OFFLINE=1` makes local start-up much faster (models are already cached).

Codespace control (GitHub CLI is at `C:\Program Files\GitHub CLI\gh.exe`, logged in as
`mohammedswar04` with the `codespace` scope; use PowerShell or `MSYS_NO_PATHCONV=1` in
Git Bash, which otherwise rewrites `/paths`):

```bash
gh codespace stop  -c osint-app-7vqpqxgx976jhwqwx
gh codespace ssh   -c osint-app-7vqpqxgx976jhwqwx -- true          # wake it; postStart relaunches the app
gh codespace ports visibility 8501:public -c osint-app-7vqpqxgx976jhwqwx
gh codespace ssh   -c osint-app-7vqpqxgx976jhwqwx -- tail -50 /tmp/streamlit.log
```

To deploy a code change to the codespace: push to `main`, then in the codespace
`git pull --ff-only && setsid bash .devcontainer/start.sh`.

Dependencies go in `requirements.txt` (`requirements.md` is a spec document). Secrets live
in `.env` locally (git-ignored; `.env.example` is the template) and in GitHub Codespaces
secrets for the live app.

## Secrets and access

- `GEMINI_API_KEY`, `OPENROUTER_API_KEY`: model keys. Never print, log or commit them;
  check only presence or prefixes. Before every push, scan staged files for key patterns
  (`AQ.`, `AIza`, `sk-or-v1-`, `gsk_`) and confirm `git check-ignore .env`.
- `APP_ACCESS_CODE`: when set, live analysis (upload / URL) needs this code in the
  sidebar; Demo Safe-Mode stays open. It protects the owner's free quota on the public
  link. Locally it is not set, so nothing is locked.
- The three Codespaces secrets are user-level and scoped to this repo only. Codespaces does
  not put secrets in the environment of lifecycle commands or `gh codespace ssh`, so
  `start.sh` reads exactly these three keys from `/workspaces/.codespaces/shared/.env`.
- Keys were once pasted into a chat; the owner was advised to rotate them.
- Never enter credentials or tokens yourself: GitHub, Hugging Face and secrets are set up
  by the owner, and Claude only uses the resulting logins.

## Pipeline

Input: an image (upload or post URL), a textual claim, and optionally the claimed date
and location (appended to the claim text by the UI). If date or location is missing, the
agents extract them from the claim; if they still cannot be determined, the geochrono
agent reports "not applicable" instead of guessing.

**Stage 0 — ingestion and cache**
- `MediaIngestor` reads raw EXIF *first*, then writes a clean pixel-only PNG copy. All
  later stages use the clean copy; forensics reads the original bytes, because
  re-encoding destroys ELA and FFT signals. URL scraping tries `requests` + OpenGraph,
  then yt-dlp, then Playwright (`domcontentloaded` plus an 8 s grace period, never
  `networkidle`, which social sites never reach). It keeps the highest-resolution image.
- `ForensicCacheManager`: a hit needs *both* pHash Hamming ≤ 4 and claim cosine ≥ 0.90
  (`CACHE_MATCH_MODE=and`, switchable to `or`). pHash is metadata compared in Python, not
  a Chroma vector. Records carry `pipeline_version`; only records from the current
  `PIPELINE_VERSION` (in `core/state.py`) are served, plus the hand-made demo fixtures.
  **Bump `PIPELINE_VERSION` whenever agents, routing or court rules change**, or the UI
  will keep serving verdicts from the old logic (this happened once and confused the owner).

**Stage 0.5 — situation analysis** (`agents/context_agent.py`)
- One structured call (vision, with a text-only retry) returns `CaseContext`: claim type,
  image role (`documentary` / `identification` / `illustrative` / `unclear`),
  `time_sensitive`, asserted date and place, `key_questions_ar`, `expectations_ar`,
  `false_positive_harm`, and per-check run/interpretation.
- Fixed Python rules decide routing, never the model alone: identification or
  illustrative image → not time-sensitive and no geochrono; no asserted date and no place
  → no geochrono; forensics and OSINT always run; appeals, obituaries and crime reports get
  high harm. On failure a default context runs every check.
- Skipped agents get `{"status": "skipped", "reason_ar": ...}`. That means "not relevant",
  not missing evidence, and does not lower confidence.

**Stage 1 — parallel fan-out** (the agents the context selected, one superstep)
- `forensics_agent`: ELA, 2D-FFT, ViT `dima806/ai_vs_real_image_detection` (labels
  FAKE/REAL), EXIF/C2PA and generator signatures.
- `osint_agent`: bilingual queries, search with DuckDuckGo first and then other `ddgs`
  engines (DuckDuckGo is blocked from the owner's network), pHash-confirmed matches,
  Wayback first capture, and an LLM check of each match: `same_story` / `different_story`.
  `is_recycled` is set only for time-sensitive posts; the same image used before for a
  *different* person or story is the strong signal.
- `geochrono_agent`: VLM scene reading vs Open-Meteo (archive, or forecast API for the
  last 5 days), plus a maximum-sun-elevation check.

**Stage 2 — courtroom** (sequential)
- `prosecutor_agent` records `initial_verdict_guess`; `devils_advocate_agent` challenges
  weak evidence; `judge_agent` returns `final_verdict` and stores the case in ChromaDB.
- All three prompts get the CASE CONTEXT block and `CONTEXT_RULES`: answer the key
  questions, do not count `expectations_ar` against the post, and with high harm require
  strong evidence for a guilty verdict.

`final_verdict.category` is exactly one of: `Authentic`, `Out-of-Context`,
`Digitally Manipulated`, `AI-Generated`, `Inconclusive` (enum `Verdict` in `core/state.py`).

**Graph factory:** `build_forensic_graph(use_devils_advocate=True, use_cache=True,
use_context_analysis=True, refresh_cache=False)`. Agents connect to the prosecutor with one
edge each, never a single join over all three, because a join waits forever for an agent
that was not selected. `refresh_cache=True` (UI toggle "إعادة التحليل دون الذاكرة المؤقتة")
skips the lookup but still stores the new verdict.

**LLMRouter** (`config.py`): text and vision both go Gemini `gemini-3.5-flash-lite` →
OpenRouter free models (`google/gemma-4-31b-it:free`, `nvidia/nemotron-3-ultra-550b-a55b:free`,
`nvidia/nemotron-3.5-super-vl:free` for vision, passed as OpenRouter's `models` fallback
list via `langchain-openai`) → Ollama `qwen2.5:14b` / `llama3.1:8b` / `llama3.2-vision`.
- Every LLM call goes through `invoke_with_fallback`; structured calls go through
  `agents.invoke_structured`, which validates with Pydantic, repairs bad JSON escapes in
  Arabic output, and retries once with the validation error.
- Images are downscaled to 1600 px JPEG before vision calls (`VLM_MAX_SIDE`); the full
  PNG made calls very slow.
- Temperature is not sent to Gemini 3.x unless `GEMINI_TEMPERATURE` is set.
- Model IDs are constants, overridable from `.env`. Providers retire models; check before
  relying on one and tell the owner rather than silently swapping it.

**UI and report:** live Graphviz (pending / running / done / skipped / cached), a
"🧭 situation analysis" card above the verdict, four tabs, a "served from cache" badge, and a
download that is a real PDF on Linux and a standalone HTML report when WeasyPrint's
Pango/GTK libraries are missing (as on the owner's Windows machine).
`exporter.pdf_generator.build_report_context` is the single view-model for both the UI
and the report, and reads both the agents' keys and the older demo-fixture keys.

## Decisions taken with the owner (do not silently reverse)

- **Groq removed** (2026-12-06): it returns HTTP 403 for any key from the owner's network.
- **Cache rule** is AND (pHash and claim), with OR available as a switch.
- **`is_recycled`** is `Optional[bool]`: `None` means unknown, never "not recycled".
- **Arabic fonts** are shipped in the repo.
- **Hosting:** Hugging Face Docker Spaces now need a PRO subscription and Streamlit Cloud's
  memory is too small, so the live app runs on GitHub Codespaces (free personal quota of
  about 60 h a month on the 2-core machine; spending limit $0, idle timeout 240 min).
- **Demo cases:** the two seeded cases are hand-written illustrative fixtures (flagged
  `is_demo_fixture`, with placeholder `example.org` sources). CLAUDE.md's evaluation
  rules want real stored runs instead; replace them once the benchmark exists.

## Known issues and environment quirks

- The ViT classifier over-scores real photos (0.71–0.87 seen on genuine images); the court
  treats it as weak evidence. Replace or calibrate it before the benchmark.
- A live analysis takes about 4–6 minutes, mostly OSINT searching and downloading
  candidate images. It is slower when Gemini returns 503 and the router falls back.
- The owner's connection exits through a datacenter/VPN IP (Datacamp Limited, US):
  Groq and DuckDuckGo block it, and Wikimedia sometimes returns 429.
- In URL mode the reference date for "now" is the page's own publication date, so a
  Wikimedia file page makes "now" mean its upload date. Test old-photo-as-news cases with
  an upload instead.
- `streamlit_image_comparison` warns that `st.components.v1.html` is deprecated; it still
  works and is used with `in_memory=True`.
- Codespaces quirks already handled in `.devcontainer/`: the devcontainers Python image's
  Yarn apt source has an expired key (removed in its Dockerfile); `numpy==2.5.5` needs
  Python 3.12+ (the image is 3.13); Playwright must be installed as the normal user;
  `pkill` must be anchored (`^python -m streamlit`) so it does not kill the calling shell;
  the app is started with `setsid` so postStart's cleanup does not kill it.

## Rules that are easy to get wrong

**LangGraph state.** Parallel agents write to state in the same superstep. Give each its
own key and give any shared list (`errors`, `evidence_log`) a reducer via
`Annotated[list, operator.add]`. Nodes return partial dict updates and never mutate state.

**Agents never crash the graph.** Each agent catches its own failures and returns
`status="failed"` with a reason. The judge treats a failed agent as missing evidence,
which pushes toward `Inconclusive`, never toward a guilty verdict. `run_investigation`
also catches graph-level failures.

**Untrusted text stays data.** EXIF fields, scraped pages, search snippets, signage text
and even the case context are passed to LLMs inside `wrap_untrusted` blocks with
`UNTRUSTED_NOTICE`. Detected injection attempts are recorded as evidence.

**Weak evidence is labeled weak.** Missing EXIF, a uniform ELA map, a mid-range or
uncalibrated score are not proof. Reports state confidence and limitations, and the Arabic
report says forensic scores are probabilities.

**OSINT honesty.** Text search is not reverse image search, and Wayback indexes URLs, not
images. Confirm matches by pHash before dating them; no confirmed match means "unknown".

**Streamlit hot reload.** Do not cache objects whose classes are used in `except` clauses
with `st.cache_resource` (an old cached `MediaIngestor` once raised an `IngestionError`
class that the reloaded script no longer caught). Restart the server after changing
modules other than `app.py`.

**Rate limits.** Polite delays, retry with backoff, and on-disk caching of raw responses
for search, Wayback and Open-Meteo calls (`agents.http_get`, `HTTP_DISK_CACHE`).

## Evaluation integrity

This is thesis evidence, so the numbers must be real.

- `benchmark_runner.py` reports whatever the pipeline produces. Never hardcode, adjust or
  cherry-pick results, and never tune prompts against the benchmark cases. If the devil's
  advocate or the situation analysis does not improve F1 or the false-positive rate,
  report that as the finding.
- Ablations: `use_devils_advocate` and `use_context_analysis` each remove one stage.
- Each benchmark case has a ground-truth label and a documented source in a dataset file
  under `evaluation/`. Benchmark runs use `use_cache=False`.
- Fix seeds and use the lowest temperature each provider allows. Save per-case raw
  outputs next to the figures.
- About twenty cases is a small sample: show counts, state the sample size, no claims of
  statistical significance.

## Testing

- `pytest` must pass with no network and no API keys: mock `invoke_with_fallback`, HTTP,
  DDGS and the ViT model (`AI_DETECTOR_ENABLED=false`). Mark live tests `@pytest.mark.live`.
- Cover at least: sanitization strips EXIF while raw EXIF is kept; injection detection; a
  cache hit skips the agents and an old `pipeline_version` is not served; situation
  routing (missing-person appeal skips geochrono and is not time-sensitive; breaking news
  runs all three; a failed analysis runs all three); skipped is not counted as missing
  evidence; one failed agent still yields a verdict; the router falls back when a cloud
  call raises; the judge returns only the five verdict strings; all graph variants compile.
- When mocking by prompt text, match the most specific phrase first: court prompts embed
  the evidence reports and the search-planning prompt mentions "earlier publications",
  which once misrouted mocks.

## Code style

- Python 3.12+ to install (code stays syntax-compatible with 3.10), type hints everywhere,
  Pydantic for agent outputs, `pathlib` for paths, `logging` instead of `print`.
- One responsibility per module. Ask before adding top-level files or heavy dependencies.
- No paid APIs and no API keys in code.
- When a requirement conflicts with what is technically possible, say so and propose an
  alternative instead of faking the behavior.
- Commit messages in English; keep `SPEC.md`, `requirements.md` and `design.md` in sync
  with the code.
