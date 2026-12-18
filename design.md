# Design — OSINT Disinformation & Media Provenance Multi-Agent System

Companion to [SPEC.md](SPEC.md) and [requirements.md](requirements.md). This document
describes the technical architecture as built (updated 2026-12-12).

## 1. Module map

```
config.py                 Settings (from .env) + LLMRouter (Gemini, Cloudflare, OpenRouter; task tiers)
core/state.py             InvestigationState, Verdict enum, FinalVerdict, PIPELINE_VERSION
core/ingestion.py         MediaIngestor: URL scraping, login-wall rejection, EXIF, clean copy
core/cache_manager.py     ForensicCacheManager: ChromaDB + pHash + demo cases
core/security_guard.py    ForensicSecurityGuard
core/graph.py             build_forensic_graph(use_devils_advocate, use_cache, use_context_analysis)
core/evidence.py          EvidenceItem, RULES (strength + stance), GROUNDING, extract_evidence()
core/factcheck_archive.py local archive of fact-checked images (pHash), benchmark exclusions
core/image_match.py       confirm_match(): ORB + RANSAC, full / crop / mirror
agents/context_agent.py   situation analysis and routing rules
agents/forensics_agent.py FFT, ViT classifier (+ calibration), EXIF/C2PA, platform fingerprint
agents/osint_agent.py     fact-checked images, Serper Lens, web/news/GDELT search, pHash/ORB, page date, Wayback
agents/image_text.py      EasyOCR (ar/en) text and dates visible in the image
core/text_facts.py        clean_text() filler/clickbait removal; post_facts() for the agents
core/media_bias.py        AllSides outlet bias by domain or name (core/data/allsides_ratings.csv)
core/media_ownership.py   outlet owners from Wikidata (core/data/media_ownership.json): independence key, conflict note
core/risk.py              fixed weighted risk formula; compute_risk() returns the breakdown
agents/claim_agent.py     statements vs Fact Check Tools API and news; Wikidata death dates
agents/decision.py        red team, rule decision (matrix), report writer
web/                      Flask UI: routes (app.py), background jobs (jobs.py), templates, static motion,
                          i18n.py (Arabic/English), admin dashboard (/admin: all stored runs, curated saved cases,
                          model quotas: model_quota.py + core/llm_usage.py)
exporter/                 Arabic RTL report (WeasyPrint PDF, HTML fallback), reverse-search links
evaluation/               benchmark_runner.py, calibrate_forensics.py, dataset.json, EVIDENCE_RULES.md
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
   ┌────────┬─────┴───┐     one superstep
   ▼        ▼         ▼
forensics  osint     claim
   └────────┴────┬────┘     one edge per agent → next node runs once, next superstep
            ▼
        red_team (optional)  →  decision  →  report  →  END
```

### 2.2 Node transitions

| From            | To                                  | Edge type   | Condition |
|-----------------|-------------------------------------|-------------|-----------|
| START           | `cache_lookup`                      | normal      | always |
| `cache_lookup`  | END                                 | conditional | `cache_hit is True` |
| `cache_lookup`  | `context_node`                      | conditional | `cache_hit is False` |
| `context_node`  | subset of `forensics_node`, `osint_node`, `claim_node` | conditional | `case_context.checks_run` (all three if empty) |
| each agent      | `red_team_node`                     | normal      | `use_devils_advocate=True`; one edge per agent, the selected agents finish in the same superstep |
| each agent      | `decision_node`                     | normal      | `use_devils_advocate=False` |
| `red_team_node` | `decision_node`                     | normal      | always (when present) |
| `decision_node` | `report_node`                       | normal      | always |
| `report_node`   | END                                 | normal      | always |

`build_forensic_graph(use_devils_advocate=True, use_cache=True, use_context_analysis=True)`
builds every variant from the same node functions. `use_context_analysis=False` removes
`context_node` and fans out to all four agents, so its effect can be measured in the ablation
study like the red team (the flag keeps its historical name). A single join edge over all agents is deliberately not used:
with a subset selected it would wait forever.

### 2.2.1 Situation analysis (`agents/context_agent.py`)

One structured LLM call reads the claim, page metadata and the image, and returns a
`CaseContext`: `claim_type` (breaking news, missing-person appeal, obituary, wanted notice,
fundraising appeal, historical, illustrative, satire, advertisement, ...), `image_role`
(`documentary`, `identification`, `illustrative`, `unclear`), `classification_confidence`
(0–1), `time_sensitive`, asserted
date and place, `key_questions_ar`, `expectations_ar` (what is normal for this kind of post),
`false_positive_harm`, and for each agent whether to run it and how to read its result.

Fixed rules in Python (`apply_routing_rules`) then decide the routing:

- A role chosen by the user in the UI (`user_image_role`) overrides the model's role and sets
  confidence to 1.0.
- The classification is *uncertain* when the role is `unclear` or confidence is below
  `MIN_ROUTING_CONFIDENCE` (0.6). An uncertain classification never removes a check.
- `identification` or `illustrative` image (when certain) → `time_sensitive=False`.
- Forensics, OSINT and the claim check always run (the geo/weather check was removed on
  2026-12-14).
- The analysis also returns `facts_ar`: the post's facts as 1–5 neutral sentences, read by the
  claim and OSINT agents through `core.text_facts.post_facts`.
- Missing-person appeals (and other appeal/obituary/crime types) get `false_positive_harm=high`.
- If the call fails, a default context runs every check.

The result records `classification_uncertain` and `user_override`, shown as badges in the UI.

Skipped agents get a report `{"status": "skipped", "reason_ar": ...}`. The decision treats it as
"not relevant", not as missing evidence, so it does not lower confidence. With the context:

- OSINT sets `is_recycled` only for time-sensitive posts, and labels each pHash-confirmed earlier
  copy `same_story` / `different_story` / `unknown` with one LLM call. The same image used for a
  different person or event is strong evidence; a copy of the same story up to 7 days older is the
  same event (`same_event_copy_date`), and an even older one counts as recycled.
  For a post about a past event, same-story copies on two sites support it (`_past_story_copies`).
- The decision applies `false_positive_harm`: with high harm a guilty verdict needs a strong
  item. The report writer answers `key_questions_ar`.

### 2.2.2 Claim check (`agents/claim_agent.py`)

1. One structured call extracts up to three checkable factual statements (`ClaimExtraction`).
   Opinions and predictions are not checkable; with none, the report is `not_checkable`.
2. For each statement: the Google Fact Check Tools API (`FACTCHECK_API_KEY`, key in the
   `X-Goog-Api-Key` header, responses cached 24 h) and web news and text search (Bing and Yahoo first)
   (absolute http(s) URLs only).
3. One structured call per statement judges each retrieved source (`supports`, `refutes`,
   `unrelated`) and gives a status.
4. Python rules then correct the model: URLs it did not receive are dropped and logged; a
   supported/refuted/mixed status without a matching source becomes `unverified`; no
   sources means `unverified`. The overall status is the worst one (refuted > mixed >
   supported > unverified). `refuted_by_fact_check` is set when a fact-checker refutes it.
5. If every search failed, the agent returns a failed report (missing evidence).

### 2.2.2a OSINT subgraph (`agents/osint_graph.py`, `agents/text_osint.py`)

The main graph keeps one OSINT node; inside it a compiled subgraph runs
`osint_plan` (one structured call, purpose "image" or "story") and then, by `image_check`:

- image: `osint_search_ar`, `osint_search_en`, `osint_gdelt`, `osint_image_text`,
  `osint_factcheck` in parallel, joined at `osint_image_merge` (candidate downloads, pHash/ORB,
  Wayback and page dates in a thread pool of 6, story check), which writes `osint_report`
  with `mode="image"` and the same fields as before;
- text: `osint_search_ar`, `osint_search_en` (no image search), `osint_gdelt`,
  `osint_link_origin`, joined at `osint_text_merge`, which writes `osint_report` with
  `mode="text"`: `same_story_reports`, `earlier_reports`, `coverage`, `link_origin`.

Each step catches its own failure (`{"failed": True}`); a merge fails only when every search
failed. Steps share state through the subgraph-private keys `inv`, `planned`, `parts`
(dict-merge reducer). The Flask runner streams with `subgraphs=True` and logs each step.

### 2.2.3 Reverse image search (`agents/osint_agent.py`)

When `SERPER_API_KEY` is set and the image came from a URL (`source_metadata.downloaded_image_url`),
`reverse_image_search` POSTs to `https://google.serper.dev/lens` (key in the `X-API-KEY`
header, 3 credits per search) and keeps up to 20 `organic` matches with an image. These go
first in the candidate list and are confirmed by pHash like every other candidate. Uploads have
no public URL, so without consent the search is reported `unavailable`. With
`reverse_search_consent` (form box, uploads with the image check only) `agents/temp_share.py`
uploads a metadata-free copy (longest side 1600 px, random name) to tmpfiles.org with a 60 s
lifetime, checks that the link serves the image before spending credit, and returns it to the
search; the host deletes the file and `image_report` records `link_removed`. The address never
enters the report. A cached run without a reverse search does not answer a consented request; errors carry only the HTTP status. The
report's `reverse_search` field records `completed`, `failed` or `unavailable` with an Arabic
reason. Manual links (Google Lens, Yandex, TinEye, Bing) are built in
`exporter/pdf_generator.reverse_search_links` and are not evidence.

### 2.2.4 AI-generation estimate and calibration (`agents/forensics_agent.py`)

`ai_probability` is the ViT score, shown as a score against its calibrated threshold and never as a
probability (most real calibration photos score above 0.5; `ai_score_reading` in `core/evidence.py`); without ViT it is the vision model's estimate; without both
it is `null` (no estimate, which is not "real"). The earlier fixed blend (0.75·ViT +
0.25·spectral) was removed because its weights were never fitted. `load_calibration()` reads
`evaluation/calibration.json` only when its `model` equals `AI_DETECTOR_MODEL`; the report then
includes the threshold, its false-alarm and detection rates on the calibration set, and
`above_threshold`. Only a score above the calibrated threshold becomes an evidence item
(`ai_score_above_threshold`, moderate); without calibration the score is shown but is not evidence.

### 2.2.5 Wider free OSINT (Phase 11)

Every service below is free and needs no bank card or phone number. Keys travel in headers;
a service that takes its key in the URL (NASA FIRMS) is not used.

| Source | Module | Use | Limits |
|---|---|---|---|
| Fact Check Tools `claims:imageSearch` | `osint_agent.factcheck_image_search` | published reviews of the same image (public URLs only); HTTP 404 means no result | `FACTCHECK_API_KEY` |
| Local fact-check archive | `core/factcheck_archive.py` | pHash lookup (Hamming ≤ 8) of images from fact-check pages; works for uploads | built offline; skips benchmark URLs and images |
| GDELT DOC 2.0 | `osint_agent.gdelt_search` | news articles ±7 days around the claimed date; their lead images become candidates | 1 request / 5 s |
| EasyOCR | `agents/image_text.py` | watermarks, channel names, visible dates → extra queries and `visible_date_before_event` | local |
| ORB (OpenCV) | `core/image_match.py` | confirms cropped or mirrored copies (≥ 25 RANSAC inliers, inlier ratio ≥ 0.3) | local |
| htmldate | `osint_agent._page_date` | publication date of a confirmed page | local |
| JPEG quantisation tables | `forensics_agent.platform_fingerprint` | IJG quality estimate, platform resize sizes | local |
| AllSides ratings | `core/media_bias.py` | bias of the publishing outlet and of cited sources (442 outlets, CC BY-NC 4.0) | local file |
| Wikidata ownership (reviewed snapshot, CC0) | `core/media_ownership.py` | owner of an outlet: same-owner outlets count once; conflict-of-interest note | local file |
| Wikidata | `claim_agent.check_entities` | death date (P570) of named humans (P31 = Q5) | none |

The OSINT order is: fact-check image search → archive → Serper Lens (only without a fact-check
match) → web/news/GDELT/OCR queries → pHash, then ORB, confirmation → page date and Wayback.
`excluded_sources` (set by the benchmark runner) drops the case's own fact-check from every result.

### 2.2.6 Evidence matrix and decision (`core/evidence.py`, `agents/decision.py`)

`extract_evidence(state)` reads the completed reports and returns items `E1, E2, …` whose
strength and stance come from `RULES` (the table in `evaluation/EVIDENCE_RULES.md`). The red team
receives the moderate/strong items behind the leading hypothesis and returns `Challenge`
objects; `apply_challenges` accepts one only when `grounded_in` names another item whose kind is
listed in `GROUNDING` for the challenged kind, and then downgrades it one step. `decide()`
computes the inconsistency score per hypothesis and applies the verdict rules; the decision dict
also records `verdict_before_red_team` for the within-run comparison. `report_agent` keeps the
model's report only if its opening names the computed verdict and no other
(`report_consistent`), otherwise the fixed `template_report` stays.

### 2.3 Concurrency rules

- The selected Stage 1 nodes write in the same superstep. Each writes only its own key
  (`forensics_report`, `osint_report`, `claim_report`).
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
| `diff_image_path`     | `Optional[str]`              | osint             | Post image with the regions that differ from an older copy framed. |
| `copy_image_path`     | `Optional[str]`              | osint             | That older copy aligned onto the post's frame (comparison slider). |
| `image_phash`         | `Optional[str]`              | cache             | 64-bit pHash as 16 hex characters. |
| `cache_hit`           | `bool`                       | cache             | |
| `raw_exif`            | `Dict[str, Any]`             | ingestion         | See 3.5. |
| `user_image_role`     | `Optional[str]`              | UI                | Image role chosen by the user; overrides the analysis. |
| `case_context`        | `Dict[str, Any]`             | context_node      | Situation analysis, see 2.2.1. |

### 3.2 Parallel agent outputs

| Key                | Type             | Written by       |
|--------------------|------------------|------------------|
| `forensics_report` | `Dict[str, Any]` | forensics agent  |
| `osint_report`     | `Dict[str, Any]` | OSINT agent      |
| `claim_report`     | `Dict[str, Any]` | claim agent      |

Every report has at least `status` (`"completed"` or `"failed"`), `reason` when failed, a
`confidence` in 0–1 and `limitations_ar` stating what the evidence cannot show. The full
per-agent Pydantic models are defined with each agent.

### 3.3 Decision outputs

| Key                    | Type                   | Written by | Notes |
|------------------------|------------------------|------------|-------|
| `evidence_items`       | `List[Dict[str, Any]]` | decision   | The matrix rows, after downgrades. |
| `red_team_challenges`  | `List[Dict[str, Any]]` | red team, then decision | Each with `accepted` after grounding. Empty in the ablation variant. |
| `decision`             | `Dict[str, Any]`       | decision   | Verdict, risk, confidence, inconsistency scores, `reason_ar`, `verdict_before_red_team`, `questions` (the three answers: text, image_synthetic, image_fits_post). |
| `final_verdict`        | `Dict[str, Any]`       | decision, report | Shape `FinalVerdict`, see 3.4; the report node only replaces the report text. |
| `excluded_sources`     | `List[str]`            | benchmark runner | URLs OSINT must ignore (the case's own fact-check). |

### 3.4 `final_verdict`

| Field                    | Type    | Constraint |
|--------------------------|---------|------------|
| `category`               | `str`   | Exactly one `Verdict` value. |
| `risk_score`             | `int`   | 0–100, from `core/risk.py` (weighted axes; breakdown in `decision.risk_breakdown`). |
| `confidence`             | `float` | 0.0–1.0. |
| `detailed_arabic_report` | `str`   | Modern Standard Arabic, non-empty. |

`make_final_verdict()` validates these constraints.

### 3.5 Additional keys (beyond the Phase 1 brief)

These are required by the rules in `CLAUDE.md` and were added deliberately:

| Key                   | Type                                  | Why |
|-----------------------|---------------------------------------|-----|
| `original_image_path` | `str`                                 | Forensics needs the original bytes; re-encoding destroys the FFT signal. |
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

**Login walls.** Social networks answer anonymous requests with a login page that has valid
OpenGraph tags (title "Log into Facebook", a promotional photo). `detect_login_wall` flags a
result when the final URL after redirects (`final_url`) or `og:url` has a login path
(`/login`, `login.php`, `/checkpoint`, `/accounts/login`, `/i/flow/login`, `/authwall`,
`/signin`, ...) or the title/description matches an English or Arabic login phrase. A flagged
result is discarded and the next scraper runs. If every scraper fails and at least one hit a
login wall, `LoginWallError` is raised and the UI asks the user to upload the image and paste
the text.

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
  (`raw_exif_json`, `case_context_json`, `forensics_report_json`, `osint_report_json`,
  `claim_report_json`,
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
invoke_with_fallback(prompt, image_path=None, tier="default")
   ├─ default    ─► Gemini flash-lite ─► Cloudflare gpt-oss-120b ─► reserve
   ├─ reasoning  ─► Cloudflare gpt-oss-120b ─► Gemini flash-lite ─► reserve
   ├─ light      ─► Gemini flash-lite ─► Cloudflare gpt-oss-120b ─► Cloudflare Gemma 4 26B (45 s timeout) ─► reserve
   └─ image_path ─► Gemini flash-lite ─► Cloudflare Gemma 4 26B ─► reserve
```

The reserve is Gemini flash (`COURT_MODEL`, 20 requests a day), then OpenRouter (50 a day). Both
quotas are too small for regular work, so no task starts there (owner's decision, 2026-12-18; until
then Gemini flash wrote the reports).

The story check of image copies, the judging of a statement and the report (`BUSY_RETRY_TASKS`)
wait out a temporary refusal (HTTP 503, or 429 for too many requests a minute): the first model is
asked again after 5 s, and when every model failed, those that refused temporarily get one last
round after 15 s. A spent daily quota is not asked again.

`TASK_TIERS` in `config.py` maps each task (its Pydantic answer model) to a tier; added
2026-12-18 at the owner's request, so that the tasks use separate free quotas:

| Task | Answer model | Tier |
|---|---|---|
| Situation analysis, AI-image estimate | `CaseContext`, `VLMAIAssessment` | vision |
| Claim extraction, Arabic report | `ClaimExtraction`, `ReportText` | default |
| Search plan, same-story checks, foreign fact-check ratings | `SearchPlan`, `StoryMatches`, `StoryCheck`, `RatingReading` | light |
| Judging a claim from its sources, red team | `ClaimAssessment`, `RedTeamOutput` | reasoning |

The owner asked for DeepSeek V4.1 Flash as the reasoning model; Cloudflare's free plan refuses it
(HTTP 403, checked 2026-12-18), so `gpt-oss-120b` takes its place (`CLOUDFLARE_REASONING_MODEL`).

Each arrow is taken on any exception (API error, quota, rate limit, timeout, empty answer).

- A step is skipped when its key is missing. With no key at all the call raises
  `LLMUnavailableError` at once (there is no local fallback since 2026-12-17).
- OpenRouter is reached through `langchain-openai` (`ChatOpenAI` with the OpenRouter base URL).
  The first configured model is the request's `model`; the others go in OpenRouter's `models`
  fallback list, so OpenRouter itself switches when a free model is rate-limited.
- The image is sent as a base64 `data:` URL content block, which Gemini and OpenRouter accept.
- Empty responses count as failures. `<think>…</think>` blocks from reasoning models are removed.
- If every backend fails, `LLMUnavailableError` is raised; the calling agent catches it and
  returns `status="failed"`.
- Structured (Pydantic) output with one validation retry sits on top of the router in
  `agents/__init__.py` (`invoke_structured`), which reads the tier from `TASK_TIERS`; its `tier`
  argument applies only to tasks not listed there.
- Temperature is 0 by default for all backends (Gemini 3.x accepts it; checked 2026-12-12).
  `GEMINI_TEMPERATURE` overrides it for Gemini only.

## 7. Configuration (`.env`)

| Variable                   | Default                   |
|----------------------------|---------------------------|
| `GEMINI_API_KEY`           | empty → Gemini skipped    |
| `OPENROUTER_API_KEY`       | empty → OpenRouter skipped |
| `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` | either empty → Cloudflare skipped |
| `CLOUDFLARE_REASONING_MODEL` | `@cf/openai/gpt-oss-120b` |
| `CLOUDFLARE_LIGHT_MODEL`   | `@cf/google/gemma-4-26b-a4b-it` |
| `OPENROUTER_TEXT_MODELS`   | `google/gemma-4-31b-it:free,nvidia/nemotron-3-ultra-550b-a55b:free,google/gemma-4-26b-a4b-it:free` |
| `OPENROUTER_VISION_MODELS` | `google/gemma-4-31b-it:free,nvidia/nemotron-3.5-super-vl:free,google/gemma-4-26b-a4b-it:free` |
| `REASONING_MODEL`          | `gemini-3.5-flash-lite`   |
| `COURT_MODEL`              | `gemini-3.5-flash`        |
| `VISION_MODEL`             | `gemini-3.5-flash-lite`   |
| `LLM_TEMPERATURE`          | `0.0`                     |
| `GEMINI_TEMPERATURE`       | unset (uses `LLM_TEMPERATURE`) |
| `LLM_TIMEOUT_SECONDS`      | `90`                      |
| `CACHE_MATCH_MODE`         | `and`                     |
| `CACHE_PHASH_MAX_DISTANCE` | `4`                       |
| `CACHE_COSINE_MIN`         | `0.90`                    |
| `FACTCHECK_API_KEY`        | empty → falls back to `GEMINI_API_KEY` (needs the Fact Check Tools API enabled) |
| `SERPER_API_KEY`           | empty → automatic reverse search skipped |
| `AI_DETECTOR_MODEL`        | `dima806/ai_vs_real_image_detection` |
