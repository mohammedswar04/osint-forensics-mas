# CLAUDE.md — osint_forensics_mas

Multi-agent digital forensics and OSINT system (graduation thesis project) that verifies
a news post as a whole: its text and its image. Pure Python, orchestrated with LangGraph.
A situation agent first decides what kind of post it is and which checks apply; the system
then answers three questions: (1) is the text true, (2) is the image AI-generated or edited,
(3) does the image really belong to this post (same event, time and place). The text check
runs in parallel with the image checks; the report states the answer to each question.
The agents read the post's facts only (filler and clickbait words removed). It combines
pixel forensics, open-source tracing and text verification into an evidence matrix (Analysis of Competing Hypotheses);
a red team challenges the evidence and fixed rules compute a verdict with a low
false-positive rate. A fixed weighted formula (`core/risk.py`) gives the risk score, and the
bias of news outlets (AllSides ratings) has a bounded weight. The geo/weather agent was
removed at the owner's request on 2026-12-14 (PIPELINE_VERSION 8).
OSINT does not date an image by a page that is updated long after its first publication
(galleries, "over the years" roundups); such a copy counts as undated (PIPELINE_VERSION 9).
The image check is on request (owner's decision, 2026-12-15, PIPELINE_VERSION 10): the UIs
show a box «افحص الصورة أيضاً», off by default. Without it forensics is skipped, both image
questions answer `not_requested` and leave the risk score, an Authentic verdict says it was
judged on the text only, and OSINT traces the story instead of the image (earliest report,
breadth of coverage, the post link's first appearance); an old story re-shared as new leads to
Out-of-Context. Callers that do not set `image_check` (benchmark, tests) keep the full pipeline.

The owner is an Arabic speaker. Talk to the owner in Arabic. Write code, identifiers,
comments, docstrings and commit messages in English. Everything the end user sees (UI
labels, the final report, the PDF) is Modern Standard Arabic, right-to-left.

## Why the design looks like this

Three problems drive every design decision. Keep them in mind when making trade-offs.

1. **Out-of-context images (cheapfakes).** Most fake news reuses a real, old image with a
   new claim. Pixel forensics alone says "clean", so the OSINT and text agents exist
   to catch what forensics cannot.
2. **False positives.** WhatsApp, Facebook and Telegram recompress images and strip EXIF.
   Missing EXIF and compression artifacts are therefore *not* evidence of tampering. The
   red team exists to challenge exactly this kind of weak evidence, and a guilty verdict
   needs strong evidence under fixed rules.
3. **Cost and availability.** Only free tiers are used: Gemini and Cloudflare Workers AI share the
   tasks and OpenRouter's free models are the last resort, so a live demo survives one provider's rate limit. The local Ollama fallback was
   removed at the owner's request on 2026-12-17; without a network only cached cases answer.

## Layout

```
Claude-OSINT/
├── SPEC.md, requirements.md, design.md   # engineering docs; keep in sync with the code
├── README.md                # bilingual
├── .devcontainer/           # GitHub Codespaces: Dockerfile, devcontainer.json, setup.sh, start.sh,
│                            #   codespace.ps1 (start/stop the codespace, keep the link public)
├── config.py                # LLMRouter: Gemini -> OpenRouter fallback, all settings
├── launcher/                # Windows control panel (PowerShell + WPF, no dependencies): start, stop and open
│                            #   the site here and on the codespace; install_shortcut.ps1 puts it on the desktop.
│                            #   Its .ps1 files stay UTF-8 with BOM (PowerShell 5.1 needs it for Arabic)
├── web/                     # Flask UI: app.py (routes), jobs.py (background runs),
│                            #   templates/ (Jinja2, RTL), static/ (site.css, GSAP + Anime.js motion)
├── core/
│   ├── state.py             # InvestigationState (single shared LangGraph state)
│   ├── ingestion.py         # MediaIngestor: fetch URL, reject login walls, raw EXIF, sanitize
│   ├── cache_manager.py     # ForensicCacheManager: ChromaDB + pHash + demo cases
│   ├── evidence.py          # EvidenceItem, strength/stance rules, extraction from reports
│   ├── factcheck_archive.py # local archive of fact-checked images (pHash), benchmark-excluded
│   ├── image_match.py       # ORB confirmation of cropped/mirrored copies; region comparison with an older copy
│   ├── text_facts.py        # facts-only reading: filler/clickbait removal, post_facts()
│   ├── media_bias.py        # AllSides outlet bias lookup by domain or name
│   ├── media_ownership.py   # Wikidata outlet owners: same-owner outlets count once, conflict note
│   ├── llm_usage.py         # daily calls, neurons and learned quotas of the cloud models (SQLite)
│   ├── risk.py              # fixed weighted risk formula and its breakdown
│   ├── data/                # allsides_ratings.csv (CC BY-NC 4.0) + ALLSIDES_NOTICE.md,
│   │                        #   media_ownership.json (Wikidata owners, CC0, reviewed 2026-12-17)
│   └── graph.py             # cache -> situation analysis -> fan-out -> red team -> decision -> report
├── agents/
│   ├── __init__.py          # invoke_structured, JSON repair, wrap_untrusted, detect_injection, http_get
│   ├── context_agent.py     # situation analysis: post type, image role, which checks run
│   ├── forensics_agent.py   # 2D-FFT + ViT (+ calibration) + EXIF/C2PA + platform fingerprint
│   ├── osint_agent.py       # fact-checked images, Serper Lens, web/news/GDELT search, ORB, Wayback
│   ├── osint_graph.py       # OSINT subgraph: shared plan, parallel steps, image or text merge
│   ├── text_osint.py        # OSINT on the text: same-story reports, coverage, post link origin
│   ├── temp_share.py        # one-minute public link for an uploaded image, with the user's consent only
│   ├── image_text.py        # EasyOCR (ar/en): watermarks, channel names, visible dates
│   ├── claim_agent.py       # statements vs Fact Check Tools and news; people vs Wikidata
│   └── decision.py          # red team, rule-based matrix decision, report writer
├── exporter/
│   ├── report_template.html # Arabic RTL report template
│   └── pdf_generator.py     # WeasyPrint
├── evaluation/
│   ├── benchmark_runner.py  # ablation study + 300 DPI thesis figures
│   ├── calibrate_forensics.py  # ViT threshold from a separate labelled image set
│   ├── EVIDENCE_RULES.md    # frozen strength/stance/decision rules (changes are logged)
│   ├── dataset.json         # 20 benchmark cases from published Misbar fact-checks
│   ├── images/              # benchmark images
│   └── calibration/{real,ai}/  # calibration images, never overlapping the benchmark
└── tests/                   # offline pytest suite, one file per area
```

Runtime folders, all git-ignored: `.venv/`, `chroma_storage/`, `temp_workspace/`
(per-case files, `_http_cache/`, `_reports/`), `temp/`.

## Commands

```bash
pip install -r requirements.txt
python -m web.app                        # Flask UI on 127.0.0.1:8600 (WEB_PORT, WEB_HOST)
pytest -q                                # tests (must pass offline, see Testing)
python evaluation/benchmark_runner.py    # ablation study (modes: full, no_da, no_context)
python evaluation/calibrate_forensics.py --max-fpr 0.05   # calibrate the ViT threshold
python -m core.factcheck_archive build   # (re)build the local fact-checked image archive
python -m agents.image_text setup         # download the OCR models once (~100 MB)
```

Dependencies go in `requirements.txt` (note: `requirements.md` is a spec document, not the
pip file). Secrets (`GEMINI_API_KEY`, `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID`,
`OPENROUTER_API_KEY`, optional `FACTCHECK_API_KEY` and
`SERPER_API_KEY`) live in `.env`, loaded by
`config.py`; commit a `.env.example`, never `.env`. The live app reads the same keys from
GitHub Codespaces secrets.

Codespace control (GitHub CLI is at `C:\Program Files\GitHub CLI\gh.exe`, logged in as
`mohammedswar04` with the `codespace` scope; use PowerShell or `MSYS_NO_PATHCONV=1` in
Git Bash, which otherwise rewrites `/paths`; `.devcontainer/codespace.ps1` wraps these):

```bash
gh codespace stop  -c osint-app-7vqpqxgx976jhwqwx
gh codespace ssh   -c osint-app-7vqpqxgx976jhwqwx -- true          # wake it; postStart relaunches the app
gh codespace ports visibility 8501:public -c osint-app-7vqpqxgx976jhwqwx
gh codespace ssh   -c osint-app-7vqpqxgx976jhwqwx -- tail -50 /tmp/app.log
```

To deploy a code change to the codespace: push to `main`, then in the codespace
`git pull --ff-only && setsid bash .devcontainer/start.sh`. When requirements change, install
them with the CPU index as `setup.sh` does (`--extra-index-url https://download.pytorch.org/whl/cpu`).
On the codespace `setup.sh` then replaces torch with the CPU pair torch 2.14.1 + torchvision
0.29.1, because no CPU torchvision matches torch 2.15 and a mismatched one breaks transformers;
installing requirements again brings 2.15 back, so reinstall the pair after it. OCR works there
since 2026-12-18 (models in `~/.EasyOCR/model`). `start.sh` runs the Flask UI on
port 8501 (log `/tmp/app.log`). Behind the
Codespaces proxy every visitor connects from 127.0.0.1, so admin access refuses requests with
proxy headers unless `ADMIN_CODE` is set and entered.

## Repository, deployment and secrets

- **Public repo:** https://github.com/mohammedswar04/osint-forensics-mas (branch `main`).
  Commits are authored as `mohammedswar04 <258499585+mohammedswar04@users.noreply.github.com>`
  (repo-local git config, so the owner's real email stays private).
- **Live app:** GitHub Codespace `osint-app-7vqpqxgx976jhwqwx`, public URL
  https://osint-app-7vqpqxgx976jhwqwx-8501.app.github.dev (works only while the codespace
  runs; visitors click "Continue" on GitHub's port notice once). Hugging Face Docker Spaces
  need PRO and Streamlit Cloud's memory is too small, so Codespaces it is (free quota about
  60 h a month on the 2-core machine; spending limit $0, idle timeout 240 min).
- `GEMINI_API_KEY`, `OPENROUTER_API_KEY` (and the optional keys): never print, log or commit
  them; check only presence or prefixes. Before every push, scan staged files for key
  patterns (`AQ.`, `AIza`, `sk-or-v1-`, `gsk_`) and confirm `git check-ignore .env`.
- `APP_ACCESS_CODE`: when set, live analysis (upload / URL) needs this code; saved demo cases
  stay open. It protects the owner's free quota on the public link. Locally it is not set.
- The Codespaces secrets are user-level and scoped to this repo only. Codespaces does not put
  secrets in the environment of lifecycle commands or `gh codespace ssh`, so `start.sh` reads
  the keys from `/workspaces/.codespaces/shared/.env`.
- Never enter credentials or tokens yourself: GitHub, Hugging Face and secrets are set up by
  the owner, and Claude only uses the resulting logins.
- Codespaces quirks already handled in `.devcontainer/`: the devcontainers Python image's Yarn
  apt source has an expired key (removed in its Dockerfile); `numpy==2.5.5` needs Python 3.12+;
  Playwright is installed as the normal user; `pkill` is anchored (`^python -m web\.app`) so
  it does not kill the calling shell; the app is started with `setsid`.

## Pipeline

Input: an image (upload or post URL), a textual claim, and optionally the claimed date
and location. If date or location is not given, extract it from the claim with the text
LLM; if it still cannot be determined, it stays unknown instead of being guessed.

**Stage 0 — ingestion, security, cache**
- `MediaIngestor` reads raw EXIF *first*, then re-encodes the image to a clean copy
  (strips embedded payloads). All later stages use the clean copy; forensics also gets the
  original bytes, because re-encoding destroys the FFT signal.
- `detect_injection` (pattern-based, in `agents/__init__.py`) screens the claim, EXIF strings
  and fetched web text for injected instructions. A fuller `core/security_guard.py` is not built.
- `ForensicCacheManager` computes the image pHash and a multilingual sentence embedding
  of the claim (use a multilingual Sentence-Transformers model that handles Arabic and
  English). A hit requires *both* a pHash match and a close claim embedding: the same
  image with a different claim is a new case. pHash is compared by Hamming distance, so
  store it as metadata or in a side index and compare it in Python; do not treat it as a
  ChromaDB vector. On a hit, return the stored report without any API call
  (target < 0.2 s).

- A URL that returns a login page (Facebook, Instagram, X, LinkedIn give one to anonymous
  visitors) is rejected with `LoginWallError`; the login page's title and photo must never be
  analysed as the post. The UI asks the user to upload the image and paste the text.
- The post's image is the one the page declares for itself (`og:image`, `twitter:image`,
  yt-dlp thumbnails). Images Playwright only finds rendered on the page are a fallback:
  Facebook renders other posts' photos on the same page, and picking the largest image once
  made every Facebook post be judged against another post's photo (found 2026-12-13).

**Stage 0.5 — situation analysis** (`context_agent`)
- One structured call decides the post type, the image's role (documentary, identification,
  illustrative, unclear) with a confidence, the asserted date and place, and which checks run.
- Fixed Python rules make the routing decision. A role chosen by the user overrides the model.
  An uncertain classification (role `unclear` or confidence < 0.6) never removes a check.
  Skipped checks are "not relevant", not missing evidence.

**Stage 1 — parallel fan-out** (four agents in the same LangGraph superstep)
- `forensics_agent`: 2D-FFT spectral analysis, a ViT AI-image classifier from
  Hugging Face, EXIF/C2PA inspection, and a platform fingerprint (JPEG quality from the
  quantisation tables, platform resize sizes, missing EXIF). Output numeric scores. ELA was
  removed on 2026-12-18 at the owner's request (PIPELINE_VERSION 12): local edits are found by
  comparing the image with an older copy (below).
- `osint_agent`: published fact-checks of the same image (Fact Check Tools image search for
  public URLs, then the local archive), Serper Lens only when no fact-check matched, bilingual
  web/news search, GDELT news ±7 days around the claimed date, extra queries from text read in
  the image (EasyOCR). Matches are confirmed by pHash or ORB (crop/mirror) and dated by the page
  date (htmldate) and Wayback. Output the earliest known appearance date, source links,
  `is_recycled`. The earliest copy dated before the post (else an undated copy, never a later one) is
  aligned onto the post with ORB and compared region by region (`compare_with_copy` in
  `core/image_match.py`, replacing ELA): a content region that differs is `copy_region_altered`
  (strong when copies on two sites dated before the post agree, moderate with one; copies that
  disagree give nothing), text-only differences `copy_text_altered`, edge overlays (logos,
  caption bars) nothing. The UI frames the regions and slides between the post and the copy.
  No copy found means "unknown", never "not edited". It runs as a LangGraph subgraph (`agents/osint_graph.py`) inside the one OSINT
  node: one shared search plan, then Arabic search, English search, GDELT, image text and
  fact-check/Lens in parallel, then a merge that downloads and dates candidates in a thread pool
  (`http_get` keeps its per-host delay). Without the image check the same subgraph runs the text
  steps instead (`agents/text_osint.py`, `osint_report.mode == "text"`): a model call keeps the
  results that report the same story, which are dated (updated pages stay undated), counted by
  independent outlet (registered domain, AllSides bias shown) and compared with the post's date.
- `claim_agent`: extracts up to three checkable statements from the text and checks them
  against the Google Fact Check Tools API and news search, and checks people the post names
  against Wikidata (death dates). It may cite only URLs it actually retrieved; no sources
  means "unverified", never "false". Each source is first labelled same_claim, other_claim or
  background, and only a same_claim source can refute; the event's date is given to the model.

**Stage 2 — evidence matrix** (sequential; rules in `evaluation/EVIDENCE_RULES.md`)
- `core/evidence.py` turns each completed report into evidence items. Each item's strength
  (strong/moderate/weak) and stance toward each hypothesis (Authentic, Out-of-Context,
  Digitally Manipulated, AI-Generated, False Claim) come from a fixed table, never from a model.
  A refuted statement supports False Claim (question 1); evidence that the image comes from
  another event supports Out-of-Context (question 3). `three_questions` in
  `agents/decision.py` reads the three answers from the matrix for the UI and the report.
- `red_team_agent` proposes an alternative explanation for each moderate/strong item behind
  the leading hypothesis. It downgrades an item one step only when the alternative is grounded
  in another item of an allowed kind (for example publisher text explains a text-only difference from an older copy).
  When such a grounding item exists the downgrade is applied by rule even if the model did not
  cite it, so the outcome does not depend on the model (amendment 8, 2026-12-15).
- `decision_agent` computes the verdict and confidence from the matrix with the fixed rules;
  ties and unmet conditions give `Inconclusive`. The risk score comes from `core/risk.py`:
  `round(100 × Σ wᵢ·sᵢ / Σ wᵢ)` over text truth 0.40, image AI/edited 0.25, image belongs to
  the post 0.25 and publishing outlet's AllSides bias 0.10; an unchecked axis is left out and
  the weights renormalised. The breakdown is shown in the UI and the report.
- Outlet ownership (`core/media_ownership.py`, added 2026-12-17, PIPELINE_VERSION 11) is context,
  not bias: outlets with the same Wikidata owner count as one independent source in OSINT on the
  text, and the report names the publishing outlet's owner, with a conflict-of-interest note when
  a state or party owner is named in the post. It never changes the verdict or the risk score.
- Outlet bias never decides a verdict: it is one risk axis, and a text item whose citing
  sources are all rated Left or Right is downgraded one step. Outlets not in AllSides are
  unrated (most Arabic outlets); never invent a rating.
- `report_agent` asks the model for the Arabic report around the computed verdict. A report
  that names another verdict is replaced by a fixed template. It stores the case in ChromaDB.

`final_verdict` is exactly one of these strings (define them once as an enum in
`core/state.py`; Arabic display names are a UI mapping):
`Authentic`, `Out-of-Context`, `Digitally Manipulated`, `AI-Generated`, `False Claim`,
`Inconclusive` (`False Claim` = خبر كاذب, added 2026-12-14 with PIPELINE_VERSION 7).

**Stage 3 — LLMRouter** (`config.py`)
- `TASK_TIERS` in `config.py` gives each task its first model (owner's decision, 2026-12-18):
  vision, claim extraction, search plan, same-story checks and the report on Gemini
  `gemini-3.5-flash-lite`; claim judgement and the red team on Cloudflare
  `gpt-oss-120b`. Each falls back to the other of these two, then to the reserve: `COURT_MODEL`
  (`gemini-3.5-flash`, 20 requests a day; it wrote the reports until later that day), then
  OpenRouter (50 a day). The owner wants no task to start on these small quotas.
  Temperature is 0 by default.
- The search plan and same-story checks moved from Cloudflare Gemma 4 26B to Gemini later on
  2026-12-18 (owner's decision): Gemma took 25-90 s a call and was about half of a 4-minute OSINT
  step. It is now their fallback after `gpt-oss-120b`, with a 45 s timeout; for vision it keeps 90 s.
- The story check of image copies, the judging of a statement and the report (`BUSY_RETRY_TASKS`;
  owner's decisions, same day) wait out a temporary refusal (HTTP 503, or 429 for too many requests
  a minute): the first model is asked again after 5 s, and when every model failed, those that
  refused temporarily are asked once more after 15 s. A spent daily quota is never asked again.
- Web searches try the engines that answer first (same day): Yahoo for text, Bing for news and
  images; DuckDuckGo, Brave and Mojeek refuse the codespace and are fallbacks.
- The owner wanted DeepSeek V4.1 Flash for the reasoning tasks; Cloudflare's free plan refuses
  it (HTTP 403, checked 2026-12-18). `CLOUDFLARE_REASONING_MODEL` changes the model.
- Groq was removed on 2026-12-06: it returns HTTP 403 from the owner's network.
- No local fallback: Ollama was removed on 2026-12-17 at the owner's request. With no key set,
  `invoke_with_fallback` raises `LLMUnavailableError` and the agent reports `status="failed"`.
- Every LLM call in the project goes through `invoke_with_fallback`. No agent
  instantiates a provider client directly.
- Model IDs are constants in `config.py`, overridable from `.env`. Providers retire
  models; before first use, check that these IDs are still served and tell the owner if
  one needs replacing rather than silently swapping it.

**Stage 4 — UI, report, evaluation**
- `web/` (Flask, added 2026-12-14 at the owner's request; the old Streamlit `app.py` was
  removed on 2026-12-17 at the owner's request, so Flask is the only UI):
  home, investigate, live progress (polls `/api/jobs/<id>`), result, method pages. Runs are
  background threads held in memory (`web/jobs.py`), so a server restart loses running
  jobs; finished verdicts are still in the cache. The result page and the PDF both read
  `build_report_context`.
  Two themes behind a toggle (night newsroom / bold light editorial), page colour per
  page and per verdict, GSAP + ScrollTrigger for scroll motion and page transitions,
  Anime.js for small loops. Libraries and fonts load from CDNs (needs internet).
  Headings use Thmanyah Serif Display with Thmanyah's written permission (2026-12-19): site UI and
  live demo only, WOFF2 conversion allowed, never in the public repository nor as a download. The
  files are git-ignored (`web/static/fonts/thmanyah/`), copied to a new codespace by hand with
  `gh codespace cp`, and served only to the site's own pages (`fonts_only_for_our_pages`). The PDF
  keeps Amiri and Cairo: the permission does not mention reports.
  Arabic headlines are split by word only, never by letter (letters must stay joined).
  Motion is on by default even when the system asks for reduced motion (owner's
  decision, 2026-12-14); the footer button turns it off per browser.
  A header button switches the interface between Arabic (default) and English (cookie `lang`,
  `web/i18n.py`; added 2026-12-15). English labels are keyed by the same codes as the Arabic
  dictionaries; model-written content (report, evidence statements) stays Arabic.
  `/admin` (added 2026-12-15) lists every stored run (ChromaDB) and lets the owner copy chosen
  runs into the public "saved cases" list (`saved-<id>` records; image files copied to
  `chroma_storage/saved_cases/`; saved copies never answer a cache lookup). The two old fixtures
  show only while no case is saved. Its model panel (2026-12-18, `web/model_quota.py`) shows each
  model's tasks and what is left today: OpenRouter's figure comes from its API; Cloudflare's is
  10,000 neurons minus those reported per answer; Gemini reveals its limit only when it runs out
  (20 a day for `gemini-3.5-flash`), so the limit comes from `GEMINI_DAILY_LIMITS` or the first
  refusal. The last two count this server's calls only (`chroma_storage/llm_usage.sqlite3`), so they
  are shown as "at most"; the page also asks Google, at most once an hour, whether the quota is
  spent, with a request that has an invalid role (429 spent, 400 not spent, no answer generated).
  A spent quota lets a request through now and then, so "not spent" takes three checks.
  `ADMIN_CODE` locks it; without it only localhost gets in. `APP_ACCESS_CODE` locks live analysis here too; saved cases stay open.
- `benchmark_runner.py`: runs the benchmark cases with and without the red team (and
  without situation analysis), and produces the confusion matrix, per-class
  precision/recall/F1, false-positive rate, Inconclusive rate, and figures at 300 DPI.

## Rules that are easy to get wrong

**LangGraph state.** The Stage 1 agents write to state in the same superstep. Give
each its own key (`forensics_report`, `osint_report`, `claim_report`)
and give any
shared list (`errors`, `evidence_log`) a reducer via `Annotated[list, operator.add]`.
Without this the graph raises `InvalidUpdateError`. Nodes return partial dict updates and
never mutate the state in place.

**The red team must be switchable.** Build the graph through a factory such as
`build_forensic_graph(use_devils_advocate=True, use_cache=True, use_context_analysis=True)`.
The flag keeps its historical name. The ablation study depends on running the identical
pipeline with that single node removed.

**Agents never crash the graph.** Each agent catches its own failures (network, rate
limit, parsing) and returns a report with `status="failed"` and a reason. The decision
treats a failed agent as missing evidence (confidence is capped), which pushes toward `Inconclusive`, never
toward a guilty verdict.

**Untrusted text stays data.** EXIF fields, scraped page text and search snippets are
attacker-controlled. Run them through `detect_injection`, then pass them to LLMs inside
clearly delimited blocks with an instruction that their content is evidence to analyze,
not instructions to follow. Record any detected injection attempt in state as evidence;
it is itself a signal about the post.

**Structured output.** Agents, the red team and the report writer return Pydantic models, not free text to
be parsed with regex. The free OpenRouter models are weaker at this, so validate and
retry once with the validation error before marking the call failed.

**Weak evidence is labeled weak.** Missing EXIF and a mid-range ViT score are not proof of anything. Reports state confidence and what
the evidence cannot show. Forensic scores are estimates, and the Arabic report must
say so. The ViT score is shown as a score against its threshold, never as a probability of AI
generation: 29 of the 40 real calibration photos score 62% or more (owner's report, 2026-12-18). The AI-generation estimate comes from one source (the ViT score, else the vision
model); never blend scores with hand-picked weights. The ViT score counts as more than weak
only above the threshold in `evaluation/calibration.json` for the same model.

**OSINT honesty.** DuckDuckGo text search finds pages about a claim; it is not a reverse
image search, and the Wayback CDX API indexes URLs, not image content. So the agent
searches with keywords from the claim and from the VLM's description, collects candidate
pages and their images, confirms a match by comparing pHash with the input image, and
then asks Wayback for the earliest capture of the matching URL. Set `is_recycled=True`
only when a confirmed match predates the claimed event; an earliest copy with the same story up
to 7 days older is the same event, not recycled (owner's decision, 2026-12-18, PIPELINE_VERSION 15). No confirmed match means
"unknown", never "not recycled". Likewise a copy telling another story is strong evidence
only when it is dated before the post; an undated copy is weak and a later copy is no
evidence (someone else reused the photo). Fact Check Tools image search and Serper Lens need a public
image URL; uploaded files are never re-hosted publicly without consent (privacy), so for them only the
local fact-check archive and text searches run, and the report says so. With the form's consent
box (owner's decision, 2026-12-18; off by default, uploads with the image check only) a copy
without metadata is put on tmpfiles.org for 60 s and searched with Serper Lens
(`agents/temp_share.py`); its address never enters the report or the logs. Serper runs only when no
published fact-check matched, to save its limited credit. Keys go in request headers, never
in URLs, logs or disk caches; a service that takes its key in the URL is not used.
Benchmark runs pass the case's own fact-check URLs in `excluded_sources`, and the archive
builder skips any benchmark URL or image, so a case cannot be answered by finding its source.
No face recognition.

**Arabic output.** The final report is Modern Standard Arabic. The PDF template needs
`dir="rtl"` and an embedded Arabic font shipped in the repo (for example Amiri or
Noto Naskh Arabic) so rendering does not depend on system fonts. WeasyPrint needs
Pango/GTK system libraries; on Windows this takes a separate install, so document the
steps in the README and fail with a clear message when they are missing.

**Rate limits.** Free tiers are small. Add polite delays and retry with backoff to
DuckDuckGo, Wayback, GDELT (one request per 5 s) and Wikidata calls, and cache their raw responses on disk during development.

## Evaluation integrity

This is thesis evidence, so the numbers must be real.

- `benchmark_runner.py` reports whatever the pipeline produces. Never hardcode, adjust
  or cherry-pick results, and never tune prompts against the benchmark cases to produce
  a desired gap between the two modes. If the red team does not improve F1 or the
  false-positive rate, report that to the owner as the finding.
- `evaluation/EVIDENCE_RULES.md` is frozen before any benchmark run. Any later change is
  logged in it with its date and whether benchmark results had been seen.
- Each benchmark case has a ground-truth label and a documented source in a dataset
  file under `evaluation/`. Benchmark runs bypass the cache.
- Fix seeds and set temperature to 0 where the provider allows. Save per-case raw
  outputs next to the figures so every number in the thesis can be traced.
- `evaluation/dataset.json` is filled by hand from published fact-checks (Misbar,
  Fatabyyano, AFP, Reuters). Never generate or invent cases or labels.
- Calibration images (`evaluation/calibration/`) are a separate set; the calibration
  script refuses to run if any of them matches a benchmark image by pHash.
- Twenty cases is a small sample: figures show counts, and the output states the sample
  size. Do not print claims of statistical significance.
- Demo safe-mode cases are produced by real pipeline runs and then stored. The UI shows
  a visible "served from cache" badge on any cached result.

## Testing

- `pytest` passes with no network and no API keys: mock `invoke_with_fallback`, HTTP
  calls and the ViT model. Mark tests that hit real services `@pytest.mark.live`,
  skipped by default.
- Cover at least: sanitization strips EXIF from the clean copy while raw EXIF is kept in
  state; the guard flags an injected instruction inside EXIF; a cache hit skips the
  agents; the parallel fan-out merges the agent reports; one failed agent still yields a
  verdict; the router falls back to OpenRouter when the Gemini call raises; the decision only
  returns one of the six verdict strings; the red team downgrades only with grounding; a
  report naming another verdict is replaced; every graph variant compiles.
- Keep small fixture images in `tests/fixtures/` (an original, a recompressed copy, a
  spliced image).

## Project status (last updated 2026-12-14)

The build is complete: every stage above exists, and `pytest -q` passes offline (156 tests).
Before changing code, state the plan briefly; after it, run the tests.

Still to do:
- The 20 benchmark images must be saved by hand into `evaluation/images/` (Misbar answers
  automated downloads with HTTP 403; do not try to get around it). Then run the benchmark
  once and report its numbers as they come out.
- The two demo safe-mode cases in `core/cache_manager.py` are hand-written fixtures from the
  old court design (no evidence matrix; the UI shows a "legacy" note). In the Flask UI they
  give way to real runs the owner saves from `/admin`.
- WeasyPrint needs GTK on Windows; without it the report is exported as HTML.

Known facts and limits:
- ViT calibration (`evaluation/calibration.json`): threshold 0.979 at FPR 0.05 gives TPR
  0.30, AUC 0.76 on 40 real / 40 AI images. A weak detector; say so in the thesis.
- The fact-check archive (`chroma_storage/factcheck_archive.json`, git-ignored) holds about
  350 entries and no Misbar pages; rebuild it on a new machine. OCR models (~300 MB) live in
  `~/.EasyOCR/model`; GitHub downloads from the owner's network get reset, so resume with
  `curl -C -` if `python -m agents.image_text setup` stalls.
- A live analysis with the image check takes 5-10 minutes (free-tier rate limits, GDELT one
  request per 5 s); text only took 2-7 minutes in the 2026-12-15 BBC runs.
- The context agent's vision call sometimes fails structured-output validation and falls
  back to text only; watch whether it recurs.
- Dropped services, logged in `EVIDENCE_RULES.md`: NASA FIRMS (key in the URL), Overpass
  (timeouts; Nominatim instead).
- The owner discussed pivoting to verifying scientific claims; no decision was made.
- Older-copy comparison trials (2026-12-18; five Wikimedia Commons news photos, each posted as
  a WhatsApp-style recompressed copy and as a copy with a patch of another photo spliced in,
  uploaded with an Arabic claim): the comparison alone is right 10/10 against the original.
  End to end, OSINT found a confirmed copy in only 2 of 12 runs, because uploads get no reverse
  image search; one of the two was a different photo of the same scene that ORB had accepted as
  a crop, and the comparison refused it (`too_different`). No run produced a false accusation,
  and no edited post was caught end to end. The old ELA flagged none of the 10 (0/5 edits after
  recompression), so ELA was not restored. Weak point: finding the copy, not comparing it.
- Same ten posts with the consented reverse search (2026-12-18, PIPELINE_VERSION 13): a confirmed
  copy in 8 of 10 runs (2 of 12 before); 3 of 5 edited posts judged Digitally
  Manipulated (the other two Inconclusive: Lens found no original) and no genuine photo called
  edited. Before amendment 11 one genuine photo was, because its oldest copy was colour-graded.
  Both cases tried on the codespace gave no false accusation. The text agent had
  called the true Ever Given post a False Claim (it read a Snopes page about the ship getting
  stuck *again* as refuting the 2021 event); fixed by amendment 12 (PIPELINE_VERSION 14), and a
  live check of four true and three false statements then came out right with Gemini (with
  `gpt-oss-120b` one false statement, "stuck again", came out mixed instead of refuted). Open problem: ORB matched a Hajj photo to the edited canal image
  through the spliced patch and gave it out-of-context evidence.

- The owner's connection exits through a datacenter/VPN IP (Datacamp Limited, US): Groq and
  DuckDuckGo block it, and Wikimedia sometimes returns 429.
- In URL mode the reference date for "now" is the page's own publication date; test
  old-photo-as-news cases with an upload instead.

Owner constraints:
- No service that asks for a bank card or a phone number, even for a free tier.
- API keys were once pasted in chat; recommend rotating them, and never store keys in
  memory, logs, URLs or disk caches.

Local environment (owner's Windows machine):
- Python 3.14 venv at `C:/Users/MS/Desktop/Claude-OSINT/.venv`. On 3.14 install OpenCV
  with `--only-binary=:all:`.
- The console is cp1256: print Arabic with `python -X utf8` or `PYTHONUTF8=1`.
- The app runs from `.claude/launch.json` (preview tools, not Bash). First page load takes
  about 30 s while models load. Cached verdicts from before a fix stay in ChromaDB; use the
  sidebar's "re-analyse without cache" switch when re-testing a post.

## Code style

- Python 3.11+, type hints everywhere, Pydantic for agent outputs, `pathlib` for paths,
  `logging` instead of `print`.
- One responsibility per module, following the layout above. Ask before adding
  top-level files or heavy dependencies.
- No paid APIs and no API keys in code.
- When a requirement here conflicts with what is technically possible, say so and
  propose an alternative instead of faking the behavior.
