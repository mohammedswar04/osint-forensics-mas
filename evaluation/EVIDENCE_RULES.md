# Evidence rules (frozen 2026-12-12, before any benchmark run)

The verdict is computed from these rules by `core/evidence.py` and `agents/decision.py`. They
were written before the 20 benchmark cases were run and must not be tuned against them. Any
later change is a separate, dated entry at the end of this file, with its reason.

## Hypotheses

Four hypotheses compete (five since the 2026-12-14 change below, which adds `False Claim`): `Authentic` (AUTH), `Out-of-Context` (OOC), `Digitally Manipulated`
(DM), `AI-Generated` (AI). `Inconclusive` is not a hypothesis; it is the decision when the
rules below do not single one out.

## Evidence items

Every finding becomes one item: a kind, a strength, a stance toward each hypothesis
(`+` consistent, `-` inconsistent, `0` neutral), the source agent and the URLs it rests on.
Strength and stance come from this table, never from a language model. Weights: strong = 3,
moderate = 2, weak = 1.

| Kind | When | Strength | AUTH | OOC | DM | AI |
|---|---|---|---|---|---|---|
| `factcheck_match_ai` | The image matches a published fact-check rating it AI-generated | strong | - | - | 0 | + |
| `factcheck_match_altered` | ... rating it edited / manipulated | strong | - | 0 | + | - |
| `factcheck_match_context` | ... rating it misleading / old / out of context | strong | -¹ | +¹ | - | - |
| `factcheck_match_false` | ... rating it false without saying how | strong | -¹ | 0 | 0 | 0 |
| `factcheck_match_true` | ... rating it true / correct | strong | +¹ | -¹ | - | - |
| `factcheck_match_unclear` | ... with a rating that is mixed, unproven or cannot be read (amendment 14) | weak | 0 | 0 | 0 | 0 |
| `earlier_copy_predates_event` | Confirmed copy older than the claimed event (time-sensitive post), unless amendment 13 applies | strong²/moderate | - | + | 0 | 0 |
| `earlier_copy_different_story` | Confirmed copy published for a different person, place or event, dated more than a day before the claimed event (else the post date); an undated copy gives the weak form, a later copy gives no item | strong/weak³ | - | + | 0 | 0 |
| `earlier_copy_consistent` | Confirmed copy telling the same story, not older than the event, or up to 7 days older (amendment 13); for a post about a past event, see amendment 15 | moderate | + | - | 0 | 0 |
| `visible_date_before_event` | A date read in the image is more than a day before the claimed event | moderate | - | + | 0 | 0 |
| `generator_signature` | C2PA / IPTC `trainedAlgorithmicMedia` / generator parameters in the file | strong | - | - | 0 | + |
| `ai_score_above_threshold` | ViT score at or above the calibrated threshold (`evaluation/calibration.json`) | moderate | - | - | 0 | + |
| `ela_outliers` | ELA tampering score ≥ 0.5 on a JPEG original | moderate | - | - | + | 0 |
| `geo_contradiction` | A geochrono flag (weather, time of day, sun height) | flag's own strength | - | + | 0 | 0 |
| `sun_below_horizon` | Daylight scene while the sun is below the horizon at the claimed place and hour | moderate | - | + | 0 | 0 |
| `landmark_not_found` | A landmark named by the vision model is not in OpenStreetMap near the claimed place | weak | - | + | 0 | 0 |
| `landmark_found` | ... and it is there | weak | + | 0 | 0 | 0 |
| `event_not_detected` | A claimed earthquake has no USGS record near that place and date | moderate | - | + | 0 | 0 |
| `event_detected` | ... and there is a record | weak | + | 0 | 0 | 0 |
| `weather_consistent` | Weather archive available and no contradiction | weak | + | 0 | 0 | 0 |
| `statement_refuted_factcheck` | A statement in the post refuted by a fact-checker | strong | - | + | 0 | 0 |
| `statement_refuted_news` | ... refuted only by news sources | moderate | - | + | 0 | 0 |
| `statement_supported` | ... supported by sources (moderate if one is a fact-check, else weak) | moderate/weak | + | - | 0 | 0 |
| `wikidata_contradiction` | A fact about a named entity contradicts Wikidata | moderate | - | + | 0 | 0 |
| `missing_exif` | No EXIF | weak | 0 | 0 | 0 | 0 |
| `editing_software` | Editing software in EXIF | weak | 0 | 0 | 0 | 0 |
| `platform_recompression` | Quantisation tables / size consistent with a messaging platform | weak | 0 | 0 | 0 | 0 |
| `text_in_image` | Text read in the image (watermark, logo, sign) | weak | 0 | 0 | 0 | 0 |
| `partial_match` | A confirmed copy matched only as a crop or a mirror of this image | weak | 0 | 0 | 0 | 0 |

¹ Only when the fact-check is about the same story as this post; otherwise `0`.
² Strong when the earliest date comes from Wayback or the page's own publication date;
moderate when it rests only on a search engine's date hint.
³ Strong when a copy with the other story is dated before the claimed event (else the post
date); weak when no such copy has a date. A copy dated after it gives no item.

All-neutral kinds are recorded so the report can say what was seen and why it proves nothing.
Missing evidence (a failed agent) is not an item: it lowers confidence only.

## Matrix

- `I(h)` = sum of weights of items with stance `-` toward hypothesis `h`.
- An item **supports** a false-claim hypothesis `h` (OOC, DM, AI) when its stance is `+` for `h`
  and `-` for AUTH.

## Decision

1. **Guilty verdict** `h` ∈ {OOC, DM, AI} when all of these hold:
   - its support includes one strong item, or two moderate items from different agents;
   - `I(AUTH) − I(h) ≥ 2`;
   - if the situation analysis marked `false_positive_harm = high`, at least one strong item.
   If several qualify, the lowest `I(h)` wins, then the highest support weight; a remaining tie
   gives `Inconclusive`.
2. **Authentic** when no moderate or strong item has stance `-` toward AUTH and at least one
   moderate or strong item has stance `+` toward AUTH.
3. Otherwise **Inconclusive**.

Risk score: `A` = weights against AUTH, `F` = weights for AUTH,
`risk = round(100 · (A + 1) / (A + F + 2))`, then at least 60 for a guilty verdict, at most 40 for
Authentic, and within 30–70 for Inconclusive.

Confidence: guilty `min(0.95, 0.5 + 0.1 · (I(AUTH) − I(h)))`; Authentic
`min(0.9, 0.5 + 0.1 · F)`; Inconclusive 0.3. Capped at 0.7 when any selected agent failed.

## Red team

Runs on the items that support the leading verdict (or, for Authentic, the items with stance `+`
toward AUTH) whose strength is moderate or strong. For each it proposes an alternative
explanation and may name another item that grounds it. The item is downgraded one level only
when the grounding item exists and the pair is allowed here:

| Challenged kind | Allowed grounding kinds |
|---|---|
| `ela_outliers` | `platform_recompression`, `text_in_image` (removed with ELA, amendment 10) |
| `copy_text_altered` | `text_in_image` (amendment 10) |
| `ai_score_above_threshold` | `platform_recompression` |
| `earlier_copy_predates_event`, `earlier_copy_different_story` | `partial_match` (the copy matched only as a crop) |
| `landmark_found`, `statement_supported` | none |

Every other alternative is recorded in the report and changes nothing. The matrix is then
recomputed. Without the red team (ablation mode `no_da`) nothing is downgraded.

## Report

The language model writes the Arabic report from the matrix and the computed verdict. It cannot
change the verdict: a report that names another verdict is replaced by a fixed template.

## Changes after freezing

Every change is listed with its date and whether any benchmark result had been seen.

- 2026-12-12, before any benchmark run: `event_not_detected` covers earthquakes (USGS) only.
  NASA FIRMS was dropped because its API carries the key inside the URL, which the project's
  key rules forbid. Strengths and stances are unchanged.
- 2026-12-12, before any benchmark run: landmarks are looked up with OpenStreetMap Nominatim
  (bounded to about 25 km around the claimed place) instead of Overpass, whose name search
  timed out. The rule for `landmark_found` / `landmark_not_found` is unchanged.
- 2026-12-13, before any benchmark run: `earlier_copy_different_story` is strong only when the
  copy is dated more than a day before the claimed event date, or before the post date when
  there is no claimed date. An undated copy gives a weak item (it cannot say which came first),
  and a later copy gives no item (it is a reuse of the post's photo). Found while reviewing two
  live Facebook posts that were both judged Out-of-Context because of a copy without a date.
- 2026-12-14, before any benchmark run (`evaluation/results/` was empty): a fifth hypothesis,
  `False Claim` (FC, Arabic «خبر كاذب»), for a post whose textual statement is itself false. The
  owner defines the task as three questions: is the text true, is the image AI-generated or
  edited, does the image belong to this post. Until now a refuted statement counted for OOC,
  which mixed question 1 with question 3. Every kind gets an FC column, `0` unless listed:

  | Kind | Strength | AUTH | OOC | DM | AI | FC |
  |---|---|---|---|---|---|---|
  | `statement_refuted_factcheck` | strong | - | 0 | 0 | 0 | + |
  | `statement_refuted_news` | moderate | - | 0 | 0 | 0 | + |
  | `statement_supported` | moderate/weak | + | 0 | 0 | 0 | - |
  | `wikidata_contradiction` | moderate | - | 0 | 0 | 0 | + |
  | `factcheck_match_false` | strong | -¹ | 0 | 0 | 0 | +¹ |
  | `factcheck_match_true` | strong | +¹ | -¹ | - | - | -¹ |

  FC joins the guilty set in the Decision rules (same conditions, same tie rule) and the
  benchmark's positive class. The report states the answer to each of the three questions,
  read from the FC, AI/DM and OOC columns (`agents.decision.three_questions`). The dataset has
  no FC case yet, so the benchmark cannot measure this hypothesis until real cases are added.
- 2026-12-14, before any benchmark run, at the owner's request (PIPELINE_VERSION 8):
  1. **Geo/weather agent removed.** The kinds `geo_contradiction`, `sun_below_horizon`,
     `landmark_found`, `landmark_not_found`, `event_detected`, `event_not_detected` and
     `weather_consistent` no longer exist. "Does the image belong to this post" now rests on the
     OSINT agent only.
  2. **Facts-only text.** The text and OSINT agents read the post's facts
     (`case_context.facts_ar`, or `core.text_facts.clean_text` without a situation analysis),
     not the raw post with its filler and clickbait words.
  3. **Source bias (AllSides, `core/data/allsides_ratings.csv`, CC BY-NC 4.0).** A
     `statement_refuted_*` or `statement_supported` item is downgraded one step when every
     source citing it is rated Left or Right. Center, Lean, Mixed and unrated sources change
     nothing; no outlet is ever given an invented rating.
  4. **Risk score.** The old formula (`round(100·(A+1)/(A+F+2))` clamped by verdict) is replaced
     by one fixed weighted formula (`core/risk.py`), not clamped by the verdict:

     `risk = round(100 × Σ wᵢ·sᵢ / Σ wᵢ)` over the checked axes.

     | Axis | Weight | Score sᵢ |
     |---|---|---|
     | Text truth | 0.40 | refuted: strong 1.0, moderate 0.8, weak 0.6; unverified or disputed 0.5; supported: weak 0.3, moderate 0.15, strong 0.0 |
     | Image AI-generated or edited | 0.25 | ai / edited: 1.0, 0.8, 0.6 by strength; no sign 0.2 |
     | Image belongs to the post | 0.25 | contradicted 1.0, 0.8, 0.6; unknown or disputed 0.5; consistent 0.3, 0.15, 0.0 |
     | Publishing outlet's bias (AllSides) | 0.10 | Center 0.0; Lean Left / Lean Right / Mixed 0.5; Left / Right 1.0 |

     An axis that was not checked (failed agent, upload without a URL, outlet not in AllSides) is
     left out and the other weights are renormalised. The weights were chosen with the owner and
     are not tuned on the benchmark. The verdict rules above are unchanged.
  5. **Updated pages do not date an image.** Found in the first live run after the changes above
     (a BBC article judged Out-of-Context because a 2017 "royal Christmas cards over the years"
     gallery, last modified in 2025, held the 2026 card). When a page's last-modified date is more
     than 30 days after its first publication date (htmldate), its first date, its URL's first
     Wayback capture and the search date hint no longer date the image: the copy is undated, so a
     different-story label gives only the weak, undated item. The story check also labels a page
     that collects items over time (gallery, roundup, list, archive, live page) `unknown` unless
     its text ties the photo to another person or event. This fixes a dating error; it was not
     tuned on benchmark cases. (PIPELINE_VERSION 9.)
  6. **Image check on request, OSINT on the text (2026-12-15, benchmark results not seen).**
     At the owner's request the image check is now optional in the user interface (off by
     default). With it off, pixel forensics does not run, both image questions answer
     `not_requested` and drop out of the risk score (the weights renormalise over text and
     outlet bias), and an Authentic verdict says it was judged on the text only. OSINT then
     traces the story instead of the image, and three new kinds come from its report
     (source `osint_text`):

     | Kind | Strength | Authentic | Out-of-Context | Manipulated | AI | False Claim |
     |---|---|---|---|---|---|---|
     | `story_earlier`: the same story (model check on title and snippet) dated more than 1 day before the post, post time-sensitive, updated pages undated | strong with ≥ 2 independent outlets, else moderate | − | + | 0 | 0 | 0 |
     | `link_earlier`: the post's own link first captured or dated more than 1 day before the claimed event | moderate | 0 | + | 0 | 0 | 0 |
     | `coverage_broad`: ≥ 3 independent outlets (registered domain, not the post's own, not social platforms) carry the same story within ±7 days (see 7d) | moderate; one step down when all are rated Left or Right | + | 0 | 0 | 0 | − |

     No outlet found is a limitation, not evidence. Question 1 (text) also reads these items: an
     old story gives the answer `old_story`, scored like `refuted` in the risk formula; broad
     coverage counts as support. An old story presented as current leads to Out-of-Context
     through the existing decision rules. Benchmark runs do not set the flag, so they keep the
     full image pipeline. Structured model calls now ask Gemini for JSON output
     (`response_mime_type`) and Ollama for `format=json`; this fixes invalid-escape failures and
     changes no rule. (PIPELINE_VERSION 10.)
  7. **Fixes found in the first live runs of amendment 6 (2026-12-15, benchmark results not seen).**
     (a) `wikidata_contradiction` needs every human Wikidata returns for the name to contradict the
     post: a name several people share is ambiguous (the UK's Charles III had been matched to
     Charles III of Spain, d. 1788, making a genuine BBC story "disputed"). (b) Search results
     without an absolute link are dropped (Brave returned relative redirect links). (c) A link
     post's date, when the page declares none, is its own first page date or Wayback capture,
     and "now" in such a post means that date, not the day of the analysis.
     (d) When ≥ 3 independent outlets carry the story around the post's date, `story_earlier`
     needs ≥ 2 independent older outlets (one older page is more likely a similar story: a 2023
     page about the 2023 royal Christmas card had made the 2026 card "old"), and `coverage_broad`
     is kept even when older reports exist. The same-story prompt now says that a recurring event
     in another year, or a page collecting items over time, is a different story.
     (e) Ingestion reads `datePublished` from JSON-LD when the page has no date meta tag (BBC
     declares its date only there), and image OSINT applies the rule of (c): with the date
     missing, "now" had become the day of the analysis and the BBC photo's own first appearance
     on the publication day was judged "older than the event" (a false Out-of-Context).
  8. **Grounded red-team downgrades are applied by rule (2026-12-15, benchmark results not seen).**
     A live BBC run showed the same ELA item (77 %, with platform recompression in the matrix)
     downgraded in one run and not in the next, because the downgrade waited on the model naming
     the grounding item, and only items behind the leading hypothesis were challenged. Now the red
     team node applies every pair in the grounding table by rule, to every moderate or strong item
     whose allowed grounding item is present; the model still proposes alternatives for the
     leading items and writes the explanation, and a fixed Arabic text is used when it does not.
     Items without a grounding item are never downgraded. Without the red team (ablation) no
     item is downgraded, as before.
  9. **Outlet ownership from Wikidata (2026-12-17, benchmark results not seen).** The owner
     reviewed Wikidata ownership data (P127 owned by, P749 parent organization; CC0) for 51
     well-known Arabic news sites before it was added; 22 outlets with a recorded owner are in
     `core/data/media_ownership.json`, the rest have no known owner and none is invented.
     (a) "Independent outlets" in OSINT on the text (`story_earlier`, `coverage_broad`, amendment
     6) are now counted by owner: outlets with the same owner count once (for example Asharq
     Al-Awsat and Asharq News, both Saudi Research and Media Group; Al Bayan and Emarat Al Youm,
     both Dubai Media), and a sister outlet of the post's own outlet is not independent
     coverage. Outlets without a known owner are counted by registered domain, as before.
     (b) The report names the owner of the outlet that published the post, and adds a
     conflict-of-interest note when Wikidata records the owner (or the outlet) as a government
     body, state-owned or owned by a state fund, or a political party, and the post names that
     same party. Ownership is context only: it is not a bias rating, never changes an item's
     strength or stance, the verdict or the risk score. (PIPELINE_VERSION 11.)
  10. **Comparison with an older copy replaces ELA (2026-12-18, benchmark results not seen).**
      At the owner's request Error Level Analysis is removed from the forensics agent and the
      `ela_outliers` kind (and its red-team pairs) is dropped. In its place OSINT compares the
      post's image with a copy it confirmed (pHash or ORB): the earliest copy dated before the
      post's own date (not the claimed event date: a copy from the event day is still older than
      a post shared later) is chosen; without one, an undated copy;
      a copy dated after the post is never used. The copy is aligned onto the post with ORB
      keypoints (similarity transform, mirrored if needed), both are blurred, the copy's colours
      are matched to the post's, and the per-pixel Lab distance (tolerating a 2-pixel shift) is
      thresholded at max(28, median + 6 robust deviations). Changed regions of at least 0.4 % of
      the compared area are kept; a region touching an edge and no deeper than 22 % of the frame
      is an overlay (logo, caption bar); one at least 30 % covered by text read in the image
      (OCR) is a text region; the rest are content regions. More than 35 % changed means the two
      are not one photo with a local edit, and no item is made. Source `osint`:

      | Kind | When | Strength | AUTH | OOC | DM | AI | FC |
      |---|---|---|---|---|---|---|---|
      | `copy_region_altered` | at least one content region differs | strong with a copy dated before the post, weak with an undated copy | − | − | + | − | 0 |
      | `copy_text_altered` | only text regions differ | moderate (dated copy) / weak (undated) | − | 0 | + | 0 | 0 |
      | `copy_unaltered` | no content or text region differs, copy dated before the post | weak | 0 | 0 | − | 0 | 0 |

      `copy_region_altered` is inconsistent with Out-of-Context and AI-Generated because the
      hypotheses are exclusive: an older photo whose content was changed is classified as
      Digitally Manipulated even though it is also older than the event (otherwise
      `earlier_copy_predates_event` and this item would tie). Red team: `copy_text_altered` may be
      downgraded when `text_in_image` exists (publisher text or logo); `copy_region_altered` has
      no grounding pair. No copy found is "unknown", never evidence of an unedited image.
      (PIPELINE_VERSION 12.)
  11. **An edit needs two copies that agree (2026-12-18, benchmark results not seen).** Uploaded
      images can now be searched with Google Lens (with the user's consent), so many copies are
      found instead of none, and a live trial wrongly called a genuine Notre-Dame photo Digitally
      Manipulated: the oldest copy had been colour-graded by the site that published it, while
      four other copies matched the post. The trial photos are not benchmark cases.
      (a) Every confirmed copy not dated after the post is compared. If at least one matches the
      post's content, a difference in another is a disagreement between copies: status
      `copies_disagree`, no item, neither for nor against an edit.
      (b) `copy_region_altered` is strong only when copies on at least two sites differ from the
      post in the same region (boxes overlapping by half of the smaller one) and the compared
      copy is dated before the post; with one site it is moderate; undated it stays weak.
      (c) An ORB-only match (pHash distance above 8) whose frame mostly differs after alignment
      (`too_different`) is another shot of the same scene, not a copy. It is dropped before
      dating, so it no longer supports "an earlier copy exists" either.
      Cost: a widely re-shared edited photo, whose edited copies also match the post, gives
      `copies_disagree` instead of an accusation. (PIPELINE_VERSION 13.)
  12. **Only a source about the same claim can refute it (2026-12-18, benchmark results not seen).**
      A live trial called a true post about the Ever Given (24 March 2021) a False Claim: the model
      read a Snopes page rating "the ship got stuck *again*" as False as a refutation of the 2021
      event, and the form's date field, taken as a statement of its own, was "refuted" by sources
      dating the grounding one day earlier. Strengths and stances are unchanged; what counts is:
      (a) For each source the model states the claim it reports and labels it `same_claim`,
      `other_claim` or `background`. Fixed code ignores any stance of an `other_claim` source and
      any refutation from a `background` one; a statement left without a refuting source is
      supported or unverified, never refuted.
      (b) Statements are judged as of the event's date (the post's own date when it states none);
      a difference of a day or two, or a date within an event lasting days, is no contradiction.
      (c) The form's date and place are context, not statements. (PIPELINE_VERSION 14.)
  13. **An event can last days (2026-12-18, owner's request, benchmark results not seen).** The
      Ever Given was stuck for six days, yet a true post of its last day with a photo published on
      its first gave `earlier_copy_predates_event`, strong. Now, when the earliest dated copy is
      labelled `same_story` and is 2 to 7 days older than the claimed date, the photo comes from
      the same event: `earlier_copy_consistent` (moderate) instead, with a note that it may not
      show the latest developments. Seven days matches the news-coverage window. Unchanged: an
      earliest copy of unknown story, one older than 7 days, and any copy with a different story
      dated more than a day before (which cancels this rule).
      Cost: a photo of a similar event within the same week is excused if the model labels it
      `same_story`; photos of events longer than a week still count against the post.
      The text check (`story_earlier`) is not changed.
      Fixed with it: when the search plan has no event date (the facts-only text may omit the one
      typed in the form), the date from the situation analysis is used; before, no date rule ran.
      Live check, Ever Given post dated 29 March 2021 (not a benchmark case): in two runs the rule
      was not reached (date lost; a fact-check match stopped the reverse search) and the verdict was
      Inconclusive; in the third the earliest copy was of 24 March and the verdict Authentic, where
      the old rule gives Out-of-Context on the same reports. (PIPELINE_VERSION 15.)
  14. **An unread rating is not "false" (2026-12-18, owner's request, benchmark results not seen).**
      A Russian fact-check rating the Ever Given photo "mostly true" gave `factcheck_match_false`,
      strong, because every rating outside the English and Arabic word list counted as false.
      The list also read denials backwards ("untrue", "inaccurate", "غير حقيقي" as true,
      "unaltered" as altered), and a "False" whose title held the word "true" as true. Now:
      (a) Fixed words still decide plain English and Arabic ratings, with denials handled; a title
      may only say how a false rating is false (AI, edited, context), never turn it true.
      (b) Any other rating is translated by one model call that labels its meaning; the item's
      strength and stance still come from the table.
      (c) Mixed, unproven or unreadable ratings give `factcheck_match_unclear`: weak, neutral.
      (d) The same call says whether the review is about the post's own claim. The Russian review
      above was of another claim about the ship, so read correctly it would have supported the post
      unfairly. A true/false rating of another claim gives `factcheck_match_unclear`; an AI, edited
      or context rating keeps its item, without the same-story stance.
      With no readable rating of the post's claim the reverse image search still runs.
      (PIPELINE_VERSION 16.)
  15. **Copies also count for a post about a past event (2026-12-18, owner's request, benchmark
      results not seen).** The copies' dates were used only for time-sensitive posts, a label the
      model gives. The same Ever Given post was labelled time-sensitive in one run (Authentic) and
      not in two others (Inconclusive, with 10 and 8 copies of which none told another story). Now a
      post that is not time-sensitive gets `earlier_copy_consistent` (moderate) when the photo was
      published with the same story, by the post's date, on at least two sites; no copy, dated or
      not, tells a different story; and no dated copy is more than 7 days older than the event.
      Otherwise nothing changes: still no item against the post for its photo's age.
      Cost: a false story repeated by two sites with the same photo supports it on question 3;
      the text check is what refutes such a story.
      Check: recomputed from their saved reports, the two Inconclusive runs become Authentic, and no
      stored case of an edited photo changes because of this rule. Two fresh live runs were labelled
      time-sensitive, so amendment 13 applied, not this one: dated 29 March Inconclusive (Reuters
      reports traffic resumed that evening, which refuted "closed for days"), dated 28 March
      Authentic, with the text left unjudged because no model answered (busy, rate-limited or out of quota). (PIPELINE_VERSION 17.)
