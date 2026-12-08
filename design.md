# Design — OSINT Disinformation & Media Provenance Multi-Agent System

Companion to [SPEC.md](SPEC.md) and [requirements.md](requirements.md). This document
describes the technical architecture. Sections marked *(Phase N)* describe components that
are specified now and built in that phase.

## 1. Module map

```
config.py               Settings (from .env) + LLMRouter (cloud → Ollama fallback)
core/state.py           InvestigationState, Verdict enum, FinalVerdict, helpers
core/ingestion.py       MediaIngestor: URL scraping, image verification, EXIF, clean copy
core/cache_manager.py   ForensicCacheManager: ChromaDB + pHash + demo cases
core/security_guard.py  ForensicSecurityGuard (Phase 2)
core/graph.py           build_graph(use_devils_advocate) (Phase 5)
agents/*.py             forensics, osint, geochrono, court agents (Phases 3–5)
```

Dependencies point one way: `agents` and `core/graph.py` depend on `core/state.py` and
`config.py`; `core/state.py` depends on nothing in the project.

## 2. LangGraph state machine *(graph built in Phase 5)*

### 2.1 Topology

Ingestion and sanitization run before the graph (in the UI or the benchmark runner); the graph
starts from an ingested `InvestigationState`.

```
START → cache_lookup ──(cache_hit)──────────────────────────────────────► END
            │ (miss)
            ▼
        context_node        situation analysis → case_context, skipped reports
            │ (conditional fan-out: only the agents case_context selected)
   ┌────────┼─────────┐     one superstep
   ▼        ▼         ▼
forensics  osint   geochrono
   └────────┼─────────┘     one edge per agent → prosecutor runs once, next superstep
            ▼
        prosecutor  →  devils_advocate (optional)  →  judge  →  END
```

### 2.2 Node transitions

| From            | To                                  | Edge type   | Condition |
|-----------------|-------------------------------------|-------------|-----------|
| START           | `cache_lookup`                      | normal      | always |
| `cache_lookup`  | END                                 | conditional | `cache_hit is True` |
| `cache_lookup`  | `context_node`                      | conditional | `cache_hit is False` |
| `context_node`  | subset of `forensics_node`, `osint_node`, `geochrono_node` | conditional | `case_context.checks_run` (all three if empty) |
| each agent      | `prosecutor_node`                   | normal      | one edge per agent; the selected agents finish in the same superstep, so the prosecutor runs once |
| `prosecutor_node` | `devils_advocate_node`            | normal      | `use_devils_advocate=True` |
| `prosecutor_node` | `judge_node`                      | normal      | `use_devils_advocate=False` |
| `devils_advocate_node` | `judge_node`                 | normal      | always (when present) |
| `judge_node`    | END                                 | normal      | always |

`build_forensic_graph(use_devils_advocate=True, use_cache=True, use_context_analysis=True)`
builds every variant from the same node functions. `use_context_analysis=False` removes
`context_node` and fans out to all three agents (the earlier behaviour), so its effect can be
measured in the ablation study like the devil's advocate. A single join edge over all three
agents is deliberately not used: with a subset selected it would wait forever.

### 2.2.1 Situation analysis (`agents/context_agent.py`)

One structured LLM call reads the claim, page metadata and the image, and returns a
`CaseContext`: `claim_type` (breaking news, missing-person appeal, obituary, wanted notice,
fundraising appeal, historical, illustrative, satire, advertisement, ...), `image_role`
(`documentary`, `identification`, `illustrative`, `unclear`), `time_sensitive`, asserted
date and place, `key_questions_ar`, `expectations_ar` (what is normal for this kind of post),
`false_positive_harm`, and for each agent whether to run it and how to read its result.

Fixed rules in Python then decide the routing:

- `identification` or `illustrative` image → `time_sensitive=False` and geochrono is skipped
  (an old portrait's weather says nothing about the claimed day).
- No asserted date and no asserted place → geochrono is skipped.
- Forensics and OSINT always run: any image can be AI-generated or reused for another story.
- Missing-person appeals (and other appeal/obituary/crime types) get `false_positive_harm=high`.
- If the call fails, a default context runs every check and keeps the earlier behaviour.

Skipped agents get a report `{"status": "skipped", "reason_ar": ...}`. The court treats it as
"not relevant", not as missing evidence, so it does not lower confidence. With the context:

- OSINT sets `is_recycled` only for time-sensitive posts, and labels each pHash-confirmed earlier
  copy `same_story` / `different_story` / `unknown` with one LLM call. The same image used for a
  different person or event is strong evidence; an older copy of the same story is not.
- The court applies situation rules: answer `key_questions_ar`, do not count `expectations_ar`
  against the post, and with high harm require strong evidence for a guilty verdict.

### 2.3 Concurrency rules

- The selected Stage 1 nodes write in the same superstep. Each writes only its own key
  (`forensics_report`, `osint_report`, `geochrono_report`).
- Shared lists (`errors`, `evidence_log`) use `Annotated[list[str], operator.add]`, so
  concurrent appends merge instead of raising `InvalidUpdateError`.
- Nodes return partial dict updates and never mutate the incoming state.
- Every node catches its own failures and returns `{"<key>": {"status": "failed",
  "reason": ...}, "errors": [...]}`.

## 3. `InvestigationState` schema

Defined in `core/state.py` as `TypedDict` with `total=False` (nodes return partial updates;
`new_investigation_state()` builds a complete initial state).

### 3.1 Identification and input

| Key                   | Type                         | Written by        | Notes |
|-----------------------|------------------------------|-------------------|-------|
| `case_id`             | `str`                        | ingestion         | `uuid4().hex`; also the workspace folder name. |
| `input_type`          | `Literal['upload', 'url']`   | ingestion         | |
| `source_url`          | `Optional[str]`              | ingestion         | `None` for uploads. |
| `claim_text`          | `str`                        | ingestion         | User claim, or derived from OpenGraph. |
| `language`            | `Literal['ar', 'en']`        | ingestion         | 30% Arabic-letter threshold. |
| `image_path`          | `str`                        | ingestion         | Clean pixel-only PNG copy. |
| `ela_image_path`      | `Optional[str]`              | forensics         | ELA visualization for the UI. |
| `image_phash`         | `Optional[str]`              | cache             | 64-bit pHash as 16 hex characters. |
| `cache_hit`           | `bool`                       | cache             | |
| `raw_exif`            | `Dict[str, Any]`             | ingestion         | See 3.5. |
| `case_context`        | `Dict[str, Any]`             | context_node      | Situation analysis, see 2.2.1. |

### 3.2 Parallel agent outputs

| Key                | Type             | Written by       |
|--------------------|------------------|------------------|
| `forensics_report` | `Dict[str, Any]` | forensics agent  |
| `osint_report`     | `Dict[str, Any]` | OSINT agent      |
| `geochrono_report` | `Dict[str, Any]` | GeoChrono agent  |

Every report has at least `status` (`"completed"` or `"failed"`), `reason` when failed, a
`confidence` in 0–1 and `limitations_ar` stating what the evidence cannot show. The full
per-agent Pydantic models are defined with each agent.

### 3.3 Courtroom outputs

| Key                     | Type             | Written by   | Notes |
|-------------------------|------------------|--------------|-------|
| `prosecutor_argument`   | `str`            | prosecutor   | |
| `initial_verdict_guess` | `str`            | prosecutor   | One of the five `Verdict` values. |
| `defender_argument`     | `str`            | defender     | Empty string in the ablation variant. |
| `final_verdict`         | `Dict[str, Any]` | judge        | Shape `FinalVerdict`, see 3.4. |

### 3.4 `final_verdict`

| Field                    | Type    | Constraint |
|--------------------------|---------|------------|
| `category`               | `str`   | Exactly one `Verdict` value. |
| `risk_score`             | `int`   | 0–100. |
| `confidence`             | `float` | 0.0–1.0. |
| `detailed_arabic_report` | `str`   | Modern Standard Arabic, non-empty. |

`make_final_verdict()` validates these constraints.

### 3.5 Additional keys (beyond the Phase 1 brief)

These are required by the rules in `CLAUDE.md` and were added deliberately:

| Key                   | Type                                  | Why |
|-----------------------|---------------------------------------|-----|
| `original_image_path` | `str`                                 | Forensics needs the original bytes; re-encoding destroys ELA/FFT signals. |
| `source_metadata`     | `Dict[str, Any]`                      | OpenGraph title, description, `article:published_time`, scraper used, candidate image URLs. The publication time is OSINT evidence. |
| `is_demo_fixture`     | `bool`                                | Marks seeded illustrative cases so the UI and evaluation can exclude them. |
| `errors`              | `Annotated[List[str], operator.add]`  | Merged across parallel nodes. |
| `evidence_log`        | `Annotated[List[str], operator.add]`  | Merged across parallel nodes; includes detected injection attempts. |

### 3.6 `raw_exif` layout

```json
{
  "has_exif": true,
  "format": "JPEG", "mode": "RGB", "width": 4032, "height": 3024,
  "tags":       {"Make": "...", "Model": "...", "DateTimeOriginal": "2018:07:14 18:22:05", "...": "..."},
  "gps":        {"GPSLatitudeRef": "N", "GPSLatitude": [24.0, 42.0, 30.5], "...": "..."},
  "gps_decimal": {"latitude": 24.70847, "longitude": 46.67528, "altitude_m": 612.0},
  "timestamps": {"DateTimeOriginal": "2018:07:14 18:22:05", "OffsetTimeOriginal": "+03:00"},
  "container_text": {"comment": "...", "Description": "..."}
}
```

All values are JSON-safe: rationals become floats, byte strings are decoded (including the
`UserComment` charset prefix) or summarized as `<binary N bytes>`, and strings are truncated
to 2,000 characters. `container_text` holds text chunks such as PNG `tEXt` or JPEG comments;
they are attacker-controlled and go to the security guard.

## 4. Ingestion and sanitization

### 4.1 URL scraping chain

1. **requests + BeautifulSoup.** GET with a browser User-Agent and retry with backoff on
   429/5xx. If the response itself is an image, that URL is the candidate. Otherwise parse
   `og:image`, `og:image:secure_url`, `og:image:url`, `twitter:image`, `link[rel=image_src]`,
   `og:title`, `og:description`, `article:published_time`, `og:site_name`, `og:url`.
2. **yt-dlp** (when step 1 is blocked or found no image): `extract_info(download=False)`;
   thumbnails sorted by resolution, title, description, upload timestamp.
3. **Playwright** (when steps 1–2 found no image): headless Chromium, wait for network idle,
   re-parse the rendered HTML, and add the largest rendered `<img>` elements (≥ 200×200).

Metadata from later steps only fills fields earlier steps left empty. Up to six unique image
candidates are downloaded (25 MB cap each) and the one with the most pixels is kept.

### 4.2 Sanitization steps

1. `Image.open(...).verify()` validates structure; failure, unsupported format or a
   decompression bomb rejects the input.
2. The file is reopened (`verify()` leaves the image unusable) and EXIF is decoded,
   including the Exif, GPS and Interop IFDs.
3. `ImageOps.exif_transpose` applies the orientation tag so the VLM sees the image upright.
4. Pixels are copied into a brand-new `Image` via `Image.frombytes("RGB", size, data)`, which
   carries no `info` dictionary, and saved as PNG with no metadata. Anything outside the
   decoded pixel grid (EXIF, XMP, ICC, comments, appended payloads) is gone.
5. The untouched original stays in the workspace as `original.<ext>` for forensics.

## 5. Dual-layer cache

### 5.1 Storage

- `chromadb.PersistentClient(path="chroma_storage")`, collection `forensic_cases`.
- Record id: `case_id`.
- Vector: the claim embedding from `paraphrase-multilingual-MiniLM-L12-v2`, L2-normalized.
- Document: `claim_text`.
- Metadata: scalars (`case_id`, `input_type`, `language`, `image_phash`, `cache_hit`,
  `is_demo_fixture`, `verdict_category`, `created_at`) and JSON strings for complex fields
  (`raw_exif_json`, `forensics_report_json`, `osint_report_json`, `geochrono_report_json`,
  `final_verdict_json`, `source_metadata_json`, `evidence_log_json`, plus the text fields).
  Chroma metadata cannot hold `None`, so a missing pHash is stored as `""`.

### 5.2 Why pHash is not a Chroma vector

pHash similarity is Hamming distance over 64 bits. Chroma indexes float vectors under L2,
cosine or inner product, none of which equals Hamming distance on a packed hash. The pHash is
therefore stored as metadata and compared in Python with `imagehash.hex_to_hash(a) - hex_to_hash(b)`.

### 5.3 Matching rule

For the incoming image and claim:

```
phash_ok = stored_phash != "" and hamming(stored_phash, phash) <= 4
text_ok  = cosine(stored_embedding, claim_embedding) >= 0.90

hit = phash_ok and text_ok      # CACHE_MATCH_MODE=and  (default)
hit = phash_ok or  text_ok      # CACHE_MATCH_MODE=or
```

Default is **and**: the same image with a different claim is a different case (the image may be
authentic for one claim and out-of-context for another), and a different image with a similar
claim must not inherit someone else's verdict. The Phase 1 brief described **or**; the owner
chose **and** as default with **or** kept as a switch. Thresholds are `CACHE_PHASH_MAX_DISTANCE`
and `CACHE_COSINE_MIN` in `.env`.

Among hits, the best record is the one with the smallest Hamming distance, then the highest
cosine. Cosine is computed in Python from the stored (normalized) embeddings, so the result does
not depend on the collection's distance space. The comparison scans all records, which is fast at
thesis scale (hundreds of cases); a side index can replace the scan if the store grows.

### 5.4 Cache hit

The stored state is deserialized, `cache_hit` is set to `True`, `image_path` is set to the
current input's clean copy, and `ela_image_path` is kept only if that file still exists. No LLM or
network call is made.

### 5.5 Demo Safe-Mode

`seed_demo_cases(image_dir=None)` upserts two Arabic cases with fixed ids
(`demo-refinery-fire-2018`, `demo-ai-flood`). If `image_dir` contains `<case_id>.jpg|.jpeg|.png`,
its pHash is stored; otherwise the pHash is empty, and the case can only match in `or` mode.
Both cases are flagged `is_demo_fixture=True`, cite placeholder sources on reserved
`example.org` domains, and say in their Arabic report that they are illustrative. They should be
replaced by stored real pipeline runs after Phase 5.

## 6. LLM routing (`config.py`)

```
invoke_with_fallback(prompt, image_path=None)
   │
   ├─ image_path is None ─► Gemini gemini-3.5-flash-lite ─► OpenRouter free text models
   │                         ─► Ollama qwen2.5:14b ─► Ollama llama3.1:8b
   │
   └─ image_path given   ─► Gemini gemini-3.5-flash-lite ─► OpenRouter free vision models
                             ─► Ollama llama3.2-vision
```

Each arrow is taken on any exception (API error, quota, rate limit, timeout, empty answer).
Groq was removed on 2026-12-06 at the owner's request: Groq returns HTTP 403 for every key
from the owner's network.

- A cloud step is skipped when its key is missing or `FORCE_LOCAL_MODE=true`.
- OpenRouter is reached through `langchain-openai` (`ChatOpenAI` with the OpenRouter base URL).
  The first configured model is the request's `model`; the others go in OpenRouter's `models`
  fallback list, so OpenRouter itself switches when a free model is rate-limited.
- The image is sent as a base64 `data:` URL content block, which Gemini, OpenRouter and Ollama accept.
- Empty responses count as failures. `<think>…</think>` blocks from reasoning models are removed.
- If every backend fails, `LLMUnavailableError` is raised; the calling agent catches it and
  returns `status="failed"`.
- `get_reasoning_llm()` and `get_vision_llm()` return the first available model with every later
  backend attached through `.with_fallbacks(...)`.
- Structured (Pydantic) output with one validation retry sits on top of the router in
  `agents/__init__.py` (`invoke_structured`).

## 7. Configuration (`.env`)

| Variable                   | Default                   |
|----------------------------|---------------------------|
| `GEMINI_API_KEY`           | empty → Gemini skipped    |
| `OPENROUTER_API_KEY`       | empty → OpenRouter skipped |
| `OPENROUTER_TEXT_MODELS`   | `google/gemma-4-31b-it:free,nvidia/nemotron-3-ultra-550b-a55b:free,google/gemma-4-26b-a4b-it:free` |
| `OPENROUTER_VISION_MODELS` | `google/gemma-4-31b-it:free,nvidia/nemotron-3.5-super-vl:free,google/gemma-4-26b-a4b-it:free` |
| `OLLAMA_BASE_URL`          | `http://localhost:11434`  |
| `FORCE_LOCAL_MODE`         | `false`                   |
| `REASONING_MODEL`          | `gemini-3.5-flash-lite`   |
| `VISION_MODEL`             | `gemini-3.5-flash-lite`   |
| `LOCAL_REASONING_MODEL`    | `qwen2.5:14b`             |
| `LOCAL_REASONING_BACKUP_MODEL` | `llama3.1:8b`         |
| `LOCAL_VISION_MODEL`       | `llama3.2-vision`         |
| `LLM_TEMPERATURE`          | `0.1`                     |
| `GEMINI_TEMPERATURE`       | unset (not sent)          |
| `LLM_TIMEOUT_SECONDS`      | `90`                      |
| `CACHE_MATCH_MODE`         | `and`                     |
| `CACHE_PHASH_MAX_DISTANCE` | `4`                       |
| `CACHE_COSINE_MIN`         | `0.90`                    |
