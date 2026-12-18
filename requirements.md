# Requirements — OSINT Disinformation & Media Provenance Multi-Agent System

This is the requirements specification. The pip dependency file is `requirements.txt`.
Requirement IDs are stable; tests and design notes refer to them.

Keywords: **MUST** is mandatory, **SHOULD** is expected unless there is a documented reason.

## 1. Functional requirements

### 1.1 Input and ingestion

| ID     | Requirement |
|--------|-------------|
| FR-1.1 | The system MUST accept an image as a local file upload together with a claim text. |
| FR-1.2 | The system MUST accept the URL of a post or article and an optional claim. |
| FR-1.3 | For URLs, the system MUST read OpenGraph metadata (`og:image`, `og:title`, `og:description`, `article:published_time`) with `requests` + BeautifulSoup. |
| FR-1.4 | When the plain HTTP fetch is blocked or the page is dynamic, the system MUST fall back to `yt-dlp` metadata extraction and then to a headless Playwright browser. |
| FR-1.5 | When several image candidates exist, the system MUST download them (bounded count and size) and keep the one with the highest pixel resolution. |
| FR-1.6 | When no claim is supplied for a URL, the system MUST derive it from the page title and description, and fail with a clear message if neither exists. |
| FR-1.7 | Each investigation MUST have its own workspace `temp_workspace/{case_id}/`. |
| FR-1.8 | The original image bytes MUST be preserved untouched for forensic analysis. |

### 1.2 Input sanitization (security)

| ID     | Requirement |
|--------|-------------|
| FR-2.1 | The image header MUST be validated with Pillow `Image.verify()` before any other processing; files that fail are rejected. |
| FR-2.2 | EXIF MUST be extracted *before* stripping: the image is reopened after verification and all EXIF tags, including the GPS IFD and timestamps, are decoded into a JSON-safe `raw_exif` dictionary. |
| FR-2.3 | A clean working copy MUST be written that contains only RGB pixel data: no EXIF, no ICC/XMP, no text chunks, no trailing bytes or embedded payloads. |
| FR-2.4 | All stages except forensics MUST use the clean copy. |
| FR-2.5 | Oversized inputs (bytes or pixel count) MUST be rejected to prevent decompression bombs. |
| FR-2.6 | Untrusted text (claim, EXIF strings, image text chunks, scraped page text, search snippets) MUST be screened by the security guard and passed to LLMs only inside delimited evidence blocks. Detected injection attempts MUST be recorded as evidence. |

### 1.3 Multilingual support

| ID     | Requirement |
|--------|-------------|
| FR-3.1 | The system MUST support claims in Arabic (`ar`) and English (`en`). |
| FR-3.2 | Language MUST be detected automatically: `ar` when Arabic Unicode characters (U+0600–U+06FF) exceed 30% of alphabetic characters, otherwise `en`. |
| FR-3.3 | OSINT search MUST run in both languages regardless of the claim language. |
| FR-3.4 | The claim embedding MUST use a multilingual model (`paraphrase-multilingual-MiniLM-L12-v2`) so Arabic and English paraphrases of one claim are close. |
| FR-3.5 | The detailed report and all end-user UI text MUST be Modern Standard Arabic, right-to-left. |

### 1.4 Analysis and verdict

| ID     | Requirement |
|--------|-------------|
| FR-4.0 | A situation analysis MUST run before any technical check. It MUST classify the post and the image's role, state whether the claim depends on the photo being recent, list the questions that decide the case, and select the relevant checks. Routing MUST rest on fixed rules applied to that analysis, and a failed analysis MUST fall back to running every check. |
| FR-4.1 | The evidence agents selected by the situation analysis MUST run in parallel in one LangGraph superstep. A deliberately skipped agent MUST be reported as "skipped" (not relevant), never as missing evidence. |
| FR-4.1a | The image check MUST run only when the user asks for it (off by default in the UIs). Without it, the image questions MUST be reported as not requested and excluded from the risk score, an Authentic verdict MUST state that only the text was judged, and OSINT MUST trace the story (earliest report, coverage, the post link's origin) instead of the image. OSINT MUST run its independent searches in parallel. |
| FR-4.2 | The verdict MUST be computed by fixed rules from an evidence matrix (`evaluation/EVIDENCE_RULES.md`): item strength and stance come from a table, never from a model. Sequence: red team, rule decision, report writer. |
| FR-4.2a | The red team MAY downgrade an item one step only when its alternative explanation is grounded in another item of an allowed kind; ungrounded challenges are recorded without effect. |
| FR-4.2b | The report writer MUST NOT change the verdict: a report naming another verdict is replaced by a fixed template. |
| FR-4.2c | `EVIDENCE_RULES.md` MUST be frozen before any benchmark run; later changes are logged in it with their date. |
| FR-4.3 | The red team and the situation analysis MUST each be removable through a graph factory flag for the ablation study. |
| FR-4.4 | `final_verdict.category` MUST be exactly one of `Authentic`, `Out-of-Context`, `Digitally Manipulated`, `AI-Generated`, `False Claim`, `Inconclusive`. |
| FR-4.5 | A failed agent MUST be treated as missing evidence, pushing toward `Inconclusive`. |
| FR-4.6 | Weak evidence (missing EXIF, mid-range classifier score) MUST be labeled weak, with stated confidence and limitations. |
| FR-4.7 | `is_recycled=True` MUST only be set for a pHash-confirmed match that predates the claimed event, and only when the claim is time-sensitive; no confirmed match means "unknown". It MUST NOT be set when the earliest copy tells the same story at most 7 days before the claimed date. An earlier copy published for a different person or story MUST be reported separately as strong evidence. A match may also be confirmed by ORB keypoints (cropped or mirrored copies), and the transform is recorded. |
| FR-4.8 | OSINT MUST look for published fact-checks of the same image (image search for public URLs, local archive for all) before spending Serper credit, and MUST drop URLs in `excluded_sources`. The local archive MUST skip benchmark URLs and images. Uploaded images MUST NOT be re-hosted publicly unless the user ticks the consent box (off by default); then only a metadata-free copy MAY be published, on a random link that expires within about a minute, and the link MUST NOT appear in reports or logs. No face recognition. |
| FR-4.10 | The text and OSINT agents MUST read the post's facts only: filler and clickbait phrases, links, mentions and emojis removed (`core/text_facts.py`) and the rest restated as neutral facts by the situation analysis. The original text MUST be kept for the cache and the report. |
| FR-4.11 | The risk score MUST come from one fixed weighted formula for every post (`core/risk.py`): text truth 0.40, image AI-generated or edited 0.25, image belongs to the post 0.25, publishing outlet's bias 0.10; an unchecked axis is left out and the weights renormalised. The UI and the report MUST show every axis with its weight, score and contribution. |
| FR-4.12 | Outlet bias MUST come from the AllSides ratings file (CC BY-NC 4.0, with attribution) and MUST NOT decide a verdict on its own. Outlets not in the file are unrated; a rating MUST NOT be invented. |
| FR-4.13 | Outlet ownership MUST come from the reviewed Wikidata snapshot (`core/data/media_ownership.json`). Outlets with the same owner MUST count as one independent source. Ownership MUST NOT change the verdict, an item's strength or the risk score; an owner MUST NOT be invented for an outlet missing from the file. |
| FR-4.9 | Only services that need no bank card and no phone number MAY be used, and only those that take their key in a header. |

### 1.5 Caching and Demo Safe-Mode

| ID     | Requirement |
|--------|-------------|
| FR-5.1 | Completed investigations MUST be stored in a persistent ChromaDB collection under `chroma_storage/`. |
| FR-5.2 | A cache hit MUST return the stored investigation with `cache_hit=True` and without any LLM or network call (target < 0.2 s). |
| FR-5.3 | Matching MUST use two signals: image pHash Hamming distance ≤ 4 and claim-embedding cosine similarity ≥ 0.90. The default rule requires **both** (`CACHE_MATCH_MODE=and`); `or` is available as a configuration switch. |
| FR-5.4 | `seed_demo_cases()` MUST pre-populate two complete Arabic cases: an out-of-context refinery fire (2018 image presented as breaking news during heavy rain) and an AI-generated flood image with anatomical and reflection anomalies. |
| FR-5.5 | Seeded demo cases MUST be flagged `is_demo_fixture=True`, and their Arabic report MUST state that they are illustrative. They SHOULD be replaced by stored real pipeline runs once Phase 5 is complete. |
| FR-5.6 | The UI MUST show a visible "served from cache" badge on any cached result. |
| FR-5.7 | Benchmark runs MUST bypass the cache. |

### 1.6 Reporting

| ID     | Requirement |
|--------|-------------|
| FR-6.1 | The UI MUST export an Arabic RTL PDF report with an embedded Arabic font shipped in the repository. |
| FR-6.2 | Forensic scores MUST be presented as probabilities. |

## 2. Non-functional requirements

### 2.1 Zero-cost hybrid LLM routing

| ID      | Requirement |
|---------|-------------|
| NFR-1.1 | Only free tiers MAY be used: Google Gemini and Cloudflare Workers AI (free plan) share the tasks, OpenRouter free models are the last resort. No paid API. (A local Ollama fallback was removed on 2026-12-17 at the owner's request.) |
| NFR-1.2 | Every LLM call in the project MUST go through `LLMRouter.invoke_with_fallback`. No agent instantiates a provider client directly. |
| NFR-1.3 | Any cloud error (API error, quota or rate limit, timeout, empty response) MUST be logged as a warning and the request MUST be re-sent to the next backend automatically (order per task: design.md, section 6), with the image base64-encoded when present. |
| NFR-1.4 | A backend whose key is missing MUST be skipped; with no key at all the call MUST fail at once with `LLMUnavailableError`, and the agent reports `status="failed"`. |
| NFR-1.5 | Removed 2026-12-17 (local Ollama fallback order). |
| NFR-1.6 | Model IDs MUST be constants in `config.py`, overridable from `.env`. Retired models are reported to the owner, not swapped silently. |
| NFR-1.7 | Default temperature is 0 (accepted by Gemini 3.x, checked 2026-12-12) so benchmark runs are reproducible; the report writer uses gemini-3.5-flash-lite and the red team `CLOUDFLARE_REASONING_MODEL` (default gpt-oss-120b), with the other providers as fallback. |

Model status checked on 2026-12-06:

| Role             | Configured ID            | Note |
|------------------|--------------------------|------|
| Cloud text       | `gemini-3.5-flash-lite`  | Chosen by the owner on 2026-12-06 after Groq returned HTTP 403 for every key from the owner's network. About 2 s per call; `gemini-3.5-flash` is stronger but took ~17 s for a one-word answer. |
| Cloud vision     | `gemini-3.5-flash-lite`  | Google's replacement for `gemini-2.5-flash`. Gemini 3.x removed some sampling parameters, so temperature is not sent to Gemini unless `GEMINI_TEMPERATURE` is set. |
| Reasoning tasks; fallback for light tasks and vision | Cloudflare `@cf/openai/gpt-oss-120b`, `@cf/google/gemma-4-26b-a4b-it` | Added 2026-12-18. Free plan: 10,000 neurons a day for both; DeepSeek models are refused or retired there. |
| Last cloud tier | OpenRouter free models: `google/gemma-4-31b-it:free`, `nvidia/nemotron-3-ultra-550b-a55b:free` (text), `nvidia/nemotron-3.5-super-vl:free` (vision) | Free tier: 50 requests per day on this key. Free models are often rate-limited upstream (HTTP 429), so several are listed. |

### 2.2 Offline resilience

| ID      | Requirement |
|---------|-------------|
| NFR-2.1 | With no network, the system MUST still answer saved and demo cases from the cache; live analysis needs the cloud models. |
| NFR-2.2 | No agent may crash the graph; failures become `status="failed"` reports. |
| NFR-2.3 | Web search, Wayback and GDELT calls MUST use polite delays and retry with backoff; raw responses SHOULD be cached on disk during development. |
| NFR-2.4 | `pytest` MUST pass with no network and no API keys (LLM, HTTP and ViT are mocked). |

### 2.3 Security and privacy

| ID      | Requirement |
|---------|-------------|
| NFR-3.1 | Secrets live only in `.env` (never committed). `.env.example` contains placeholders only. |
| NFR-3.2 | No API key appears in code, logs or the cache. |
| NFR-3.3 | Downloaded content is bounded in size and only fetched over `http`/`https`. |

### 2.4 Performance

| ID      | Requirement |
|---------|-------------|
| NFR-4.1 | Cache hit < 0.2 s after models are loaded. |
| NFR-4.2 | Stage 1 agents run concurrently. |

### 2.5 Portability and code quality

| ID      | Requirement |
|---------|-------------|
| NFR-5.1 | Pure Python. Code is written to be syntax-compatible with Python 3.10, but the pinned dependency versions require **Python 3.12+** for installation (numpy 2.5 needs 3.12). |
| NFR-5.2 | `pathlib.Path` for all paths; works on Windows, macOS and Linux. |
| NFR-5.3 | Type hints everywhere; Pydantic models for agent outputs; `logging` instead of `print`. |
| NFR-5.4 | Playwright requires a one-time `playwright install chromium`. WeasyPrint (Phase 7) requires Pango/GTK system libraries, documented in the README. |

### 2.6 Evaluation integrity

| ID      | Requirement |
|---------|-------------|
| NFR-6.1 | Benchmark numbers are reported as produced; no hardcoding, adjusting or cherry-picking, and no prompt tuning against benchmark cases. |
| NFR-6.2 | Seeds fixed; per-case raw outputs saved next to figures. |
| NFR-6.3 | Sample size printed with every result; no significance claims. |
