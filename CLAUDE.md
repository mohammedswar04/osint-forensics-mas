# CLAUDE.md — osint_forensics_mas

Multi-agent digital forensics and OSINT system (graduation thesis project) that verifies
the provenance of a news image plus its textual claim. Pure Python, orchestrated with
LangGraph. It combines pixel forensics, open-source tracing, geo/weather consistency
checks, and an adversarial "courtroom" debate between LLM agents to reach a verdict with
a low false-positive rate.

The owner is an Arabic speaker. Talk to the owner in Arabic. Write code, identifiers,
comments, docstrings and commit messages in English. Everything the end user sees (UI
labels, the judge's report, the PDF) is Modern Standard Arabic, right-to-left.

## Why the design looks like this

Three problems drive every design decision. Keep them in mind when making trade-offs.

1. **Out-of-context images (cheapfakes).** Most fake news reuses a real, old image with a
   new claim. Pixel forensics alone says "clean", so the OSINT and geo/weather agents
   exist to catch what forensics cannot.
2. **False positives.** WhatsApp, Facebook and Telegram recompress images and strip EXIF.
   Missing EXIF and compression artifacts are therefore *not* evidence of tampering. The
   devil's advocate agent exists to challenge exactly this kind of weak evidence.
3. **Cost and availability.** Only free tiers are used, and every cloud call has a local
   Ollama fallback so a live demo survives rate limits or a network outage.

## Layout

```
osint_forensics_mas/
├── SPEC.md, requirements.md, design.md   # engineering docs; keep in sync with the code
├── config.py                # LLMRouter: Groq / Gemini -> Ollama fallback, all settings
├── run_project.py           # one-command launcher + demo safe-mode seeding
├── app.py                   # Streamlit UI (RTL, live Graphviz)
├── core/
│   ├── state.py             # InvestigationState (single shared LangGraph state)
│   ├── ingestion.py         # MediaIngestor: fetch URL, extract raw EXIF, sanitize image
│   ├── security_guard.py    # ForensicSecurityGuard: prompt-injection screening
│   ├── cache_manager.py     # ForensicCacheManager: ChromaDB + pHash + demo cases
│   └── graph.py             # graph: cache check -> parallel fan-out -> sequential court
├── agents/
│   ├── forensics_agent.py   # ELA + 2D-FFT + ViT classifier + EXIF/C2PA
│   ├── osint_agent.py       # bilingual DuckDuckGo search + Wayback CDX
│   ├── geochrono_agent.py   # VLM scene reading + Open-Meteo historical weather
│   └── court_agents.py      # prosecutor, devil's advocate, judge
├── exporter/
│   ├── report_template.html # Arabic RTL report template
│   └── pdf_generator.py     # WeasyPrint
├── evaluation/
│   └── benchmark_runner.py  # ablation study + 300 DPI thesis figures
└── tests/
    └── test_pipeline.py
```

## Commands

```bash
pip install -r requirements.txt
python run_project.py                    # launch everything
streamlit run app.py                     # UI only
pytest -q                                # tests (must pass offline, see Testing)
python evaluation/benchmark_runner.py    # ablation study
ollama pull qwen2.5 && ollama pull llama3.2-vision   # local fallback models
```

Dependencies go in `requirements.txt` (note: `requirements.md` is a spec document, not the
pip file). Secrets (`GROQ_API_KEY`, `GOOGLE_API_KEY`) live in `.env`, loaded by
`config.py`; commit a `.env.example`, never `.env`.

## Pipeline

Input: an image (upload or post URL), a textual claim, and optionally the claimed date
and location. If date or location is not given, extract it from the claim with the text
LLM; if it still cannot be determined, the geochrono agent reports "not applicable"
instead of guessing.

**Stage 0 — ingestion, security, cache**
- `MediaIngestor` reads raw EXIF *first*, then re-encodes the image to a clean copy
  (strips embedded payloads). All later stages use the clean copy; forensics also gets the
  original bytes, because re-encoding destroys ELA and FFT signals.
- `ForensicSecurityGuard` screens the claim, EXIF strings and fetched web text for
  injected instructions.
- `ForensicCacheManager` computes the image pHash and a multilingual sentence embedding
  of the claim (use a multilingual Sentence-Transformers model that handles Arabic and
  English). A hit requires *both* a pHash match and a close claim embedding: the same
  image with a different claim is a new case. pHash is compared by Hamming distance, so
  store it as metadata or in a side index and compare it in Python; do not treat it as a
  ChromaDB vector. On a hit, return the stored report without any API call
  (target < 0.2 s).

**Stage 1 — parallel fan-out** (three agents in the same LangGraph superstep)
- `forensics_agent`: ELA, 2D-FFT spectral analysis, a ViT AI-image classifier from
  Hugging Face, EXIF/C2PA inspection. Output numeric scores plus the ELA image for the UI.
- `osint_agent`: bilingual (ar/en) DuckDuckGo search and Wayback Machine CDX lookups.
  Output the earliest known appearance date, source links, and `is_recycled`.
- `geochrono_agent`: the VLM describes visible weather, shadows and landmarks; compare
  against Open-Meteo Archive data for the claimed place and date.

**Stage 2 — courtroom** (sequential)
- `prosecutor_agent` builds the case that the claim is false and records
  `initial_verdict_guess`.
- `devils_advocate_agent` attacks the prosecution's weak points: is the ELA noise or the
  missing EXIF just platform recompression? Is this a real image in the wrong context
  rather than a fabricated one?
- `judge_agent` weighs the three evidence reports and both arguments and returns
  `final_verdict`, a risk score 0–100, and a detailed Arabic report, then stores the case
  in ChromaDB.

`final_verdict` is exactly one of these strings (define them once as an enum in
`core/state.py`; Arabic display names are a UI mapping):
`Authentic`, `Out-of-Context`, `Digitally Manipulated`, `AI-Generated`, `Inconclusive`.

**Stage 3 — LLMRouter** (`config.py`)
- Text reasoning and court: Groq, Llama 3.3 70B. Vision: Google Gemini 2.5 Flash.
- Fallback: Ollama, Qwen2.5 for text and Llama3.2-Vision for images.
- Every LLM call in the project goes through `invoke_with_fallback`. No agent
  instantiates a provider client directly.
- Model IDs are constants in `config.py`, overridable from `.env`. Providers retire
  models; before first use, check that these IDs are still served and tell the owner if
  one needs replacing rather than silently swapping it.

**Stage 4 — UI, report, evaluation**
- `app.py`: a Graphviz diagram whose nodes turn blue while running and green when done
  (drive it from `graph.stream()` events), and four tabs: original vs ELA, AI-probability
  gauge, historical source links, courtroom debate as a chat view. A button exports the
  Arabic PDF report.
- `benchmark_runner.py`: runs the benchmark cases in two modes, with and without the
  devil's advocate, and produces the confusion matrix, per-class precision/recall/F1,
  false-positive rate, and figures at 300 DPI.

## Rules that are easy to get wrong

**LangGraph state.** The three Stage 1 agents write to state in the same superstep. Give
each its own key (`forensics_report`, `osint_report`, `geochrono_report`) and give any
shared list (`errors`, `evidence_log`) a reducer via `Annotated[list, operator.add]`.
Without this the graph raises `InvalidUpdateError`. Nodes return partial dict updates and
never mutate the state in place.

**The devil's advocate must be switchable.** Build the graph through a factory such as
`build_graph(use_devils_advocate: bool = True)`. The ablation study depends on running
the identical pipeline with that single node removed.

**Agents never crash the graph.** Each agent catches its own failures (network, rate
limit, parsing) and returns a report with `status="failed"` and a reason. The judge
treats a failed agent as missing evidence, which pushes toward `Inconclusive`, never
toward a guilty verdict.

**Untrusted text stays data.** EXIF fields, scraped page text and search snippets are
attacker-controlled. Run them through the security guard, then pass them to LLMs inside
clearly delimited blocks with an instruction that their content is evidence to analyze,
not instructions to follow. Record any detected injection attempt in state as evidence;
it is itself a signal about the post.

**Structured output.** Agents and court roles return Pydantic models, not free text to
be parsed with regex. The Ollama fallback models are weaker at this, so validate and
retry once with the validation error before marking the call failed.

**Weak evidence is labeled weak.** Missing EXIF, a uniform ELA map from recompression
and a mid-range ViT score are not proof of anything. Reports state confidence and what
the evidence cannot show. Forensic scores are probabilities, and the Arabic report must
say so.

**OSINT honesty.** DuckDuckGo text search finds pages about a claim; it is not a reverse
image search, and the Wayback CDX API indexes URLs, not image content. So the agent
searches with keywords from the claim and from the VLM's description, collects candidate
pages and their images, confirms a match by comparing pHash with the input image, and
then asks Wayback for the earliest capture of the matching URL. Set `is_recycled=True`
only when a confirmed match predates the claimed event. No confirmed match means
"unknown", never "not recycled". If the owner later supplies a reverse-image API key,
add it behind the same interface.

**Arabic output.** The judge's report is Modern Standard Arabic. The PDF template needs
`dir="rtl"` and an embedded Arabic font shipped in the repo (for example Amiri or
Noto Naskh Arabic) so rendering does not depend on system fonts. WeasyPrint needs
Pango/GTK system libraries; on Windows this takes a separate install, so document the
steps in the README and fail with a clear message when they are missing.

**Rate limits.** Free tiers are small. Add polite delays and retry with backoff to
DuckDuckGo, Wayback and Open-Meteo calls, and cache their raw responses on disk during
development.

## Evaluation integrity

This is thesis evidence, so the numbers must be real.

- `benchmark_runner.py` reports whatever the pipeline produces. Never hardcode, adjust
  or cherry-pick results, and never tune prompts against the benchmark cases to produce
  a desired gap between the two modes. If the devil's advocate does not improve F1 or
  the false-positive rate, report that to the owner as the finding.
- Each benchmark case has a ground-truth label and a documented source in a dataset
  file under `evaluation/`. Benchmark runs bypass the cache.
- Fix seeds and set temperature to 0 where the provider allows. Save per-case raw
  outputs next to the figures so every number in the thesis can be traced.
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
  agents; the parallel fan-out merges three reports; one failed agent still yields a
  verdict; the router falls back to Ollama when the cloud call raises; the judge only
  returns one of the five verdict strings; both graph variants compile.
- Keep small fixture images in `tests/fixtures/` (an original, a recompressed copy, a
  spliced image).

## Build order

Work in this order and keep the tests green at each step. Before writing code for a
step, state the plan briefly; after it, run the tests.

1. `config.py`, `core/state.py`, `requirements.txt`, `.env.example`
2. `core/ingestion.py`, `core/security_guard.py`, `core/cache_manager.py`
3. `agents/forensics_agent.py` (no LLM needed, easiest to verify)
4. `agents/osint_agent.py`, `agents/geochrono_agent.py`
5. `agents/court_agents.py`, then `core/graph.py`
6. `tests/test_pipeline.py` end to end with mocks
7. `app.py`, `exporter/`
8. `evaluation/benchmark_runner.py`, `run_project.py`
9. `SPEC.md`, `requirements.md`, `design.md` updated to match what was built

## Code style

- Python 3.11+, type hints everywhere, Pydantic for agent outputs, `pathlib` for paths,
  `logging` instead of `print`.
- One responsibility per module, following the layout above. Ask before adding
  top-level files or heavy dependencies.
- No paid APIs and no API keys in code.
- When a requirement here conflicts with what is technically possible, say so and
  propose an alternative instead of faking the behavior.
