# Grading the `norm` / `normx` / `normcase` families

`norm` asks whether a TTS system reads non-standard words (NSWs) correctly:
numbers, dates, times, money, measures, abbreviations, symbols. Until 2026-10-30
it was scored like every other family, by WER_CLIP of the ASR transcript against
the **written** text. This document records why that measured the wrong thing,
what replaced it, and how far to trust the replacement.

## The problem with WER against the written text

A perfect reading of `under $100` is "under one hundred dollars". Scored against
the written text, that reading costs one substitution and two insertions, unless
the recognizer happens to write it back as `$100`. On `norm_clean`, Qwen3-ASR
wrote digits for 77 of 120 Qwen3-TTS transcripts and for 33–42 of the other
systems'. The old number therefore ranked ASR output formats, not readings:

| system | WER_CLIP vs written text (old headline) | WER_CLIP vs accepted readings | span accuracy (new headline) |
|---|---:|---:|---:|
| Kokoro | 35.18 | 12.35 | 79.2 [72.7, 84.5] |
| Qwen3-TTS 1.7B | 25.51 | 10.92 | 84.9 [78.9, 89.4] |
| VoxCPM2 | 37.08 | 18.25 | 68.9 [61.8, 75.3] |
| ZONOS2 | 37.10 | 14.72 | 83.2 [77.0, 87.9] |

(`norm_clean`, scorer `norm-eval-v2`, 115 graded items, 177–179 graded spans;
brackets are Wilson 95%.) Under the old metric, Qwen3 led by about 10 points.
Item-paired bootstrap differences in span accuracy (4,000 resamples over items)
show Kokoro, Qwen3 and ZONOS2 are indistinguishable (every pairwise 95% interval
contains 0, widths about ±7). VoxCPM2 is 10–16 points below each of them, with
every interval excluding 0.

## Literature the design follows

- **Task and taxonomy.** Sproat et al. 2001 (non-standard words), van Esch & Sproat
  2017 ([semiotic classes](https://www.isca-archive.org/interspeech_2017/esch17_interspeech.pdf)),
  Sproat & Jaitly 2016/17 ([written-to-spoken TN](https://arxiv.org/pdf/1611.00068)).
- **Recoverable vs. unrecoverable errors.** Zhang et al. 2019,
  [Computational Linguistics 45(2)](https://aclanthology.org/J19-2004.pdf).
  "forty five kilometer" is wrong in form but keeps the message. "thirty five
  kilometers" for 45 km changes it, and that is the error that matters to a
  listener. The `wording` / `value` split below is that distinction.
- **Exact match over-counts.** Zhang et al. 2023,
  [arXiv:2309.13426](https://arxiv.org/html/2309.13426v1). Of 692 automatic
  GPT-3.5 TN errors, manual review kept 264. Most of the rest were felicitous
  alternatives ("August fourth" / "fourth of August") or errors in the Kestrel
  gold itself. That motivates two parts of this design: every accepted reading
  is a reference, and the leftovers go to adjudication with their taxonomy.
  Their "format" category is our `format` label.
- **Normalize both sides.** Kacprzak & Fraś 2026,
  [arXiv:2609.21084](https://arxiv.org/pdf/2609.21084). Across their system ×
  dataset grid, WER is lowest when reference and hypothesis are both number
  normalized. Missing number normalization moves WER by 1–2 points, more than
  the gaps between systems. Whisper's `EnglishTextNormalizer` fails on "a.m.",
  "12:25" and decimals (their Table 1), so this repo uses its own canonicalizer
  rather than that one.
- **Expert-verified gold and per-category scoring.** PolyNorm,
  [arXiv:2511.03080](https://arxiv.org/html/2511.03080v1): 27 categories × 20
  items, with fixed conventions. `normx` follows the per-class balance.
- **Reporting.** Yang et al. 2025, [arXiv:2510.06927](https://arxiv.org/html/2510.06927v1):
  text-normalization differences break cross-study comparability, and ASR error
  and WER nonlinearity limit what WER says. Hence the scorer digest, gold-audit
  hash and ASR id in every result. The industry practice of all-or-nothing
  hard-case pass rates is surveyed
  [here](https://gradium.ai/content/tts-wer-benchmark-2026) (vendor source).

## The sets

- **`norm`** (frozen; texts, prompts and audio are byte-identical to the
  published sets). These are 120 EngConf sentences
  (`vendor/nemo_tn/EngConf.txt`). Each item now carries every `~~1` reading
  (`accepted_spoken`) and every `~~0` reading (`rejected_spoken`). 44 of the
  120 have more than one accepted reading.
  - **Gold audit.** All 120 sentences were read against their readings
    (`assets/norm/engconf_audit.json`, applied by the builder; nothing in it is
    derived from system output).
  - **5 items are `gold_excluded`.** In these, the gold cannot grade the
    sentence: route numbers read as fractions, `six:six` kept as written,
    NO₂ read as "nitrogen monoxide two", Kestrel's `sil`, and page `.98` read
    as a decimal.
  - **One accepted reading was dropped** because it says 1999 for 1990.
  - **One accepted reading was added:** "sixteen inch alloy wheels".
  - **Class mix.** EngConf's is unbalanced, so `norm`'s per-class rates are
    indicative only (the report flags classes under 20 spans).
- **`normx`** (new) is one NeMo test-case token
  (`vendor/nemo_tn/data_text_normalization/`) per item, set in a hand-written
  carrier sentence, up to 20 per class. That gives 153 items:

  | class | money | date | electronic | ordinal | cardinal | measure | time | decimal | fraction | telephone | address | roman |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | items | 20 | 20 | 18 | 17 | 16 | 13 | 10 | 10 | 9 | 9 | 6 | 5 |

  Classes under 20 hold every distinct usable token NeMo has. The builder records
  what was dropped and why (`text_source.dropped_forms`, `classes_below_target`).
  Generated for ZONOS3 Mini and ZONOS2 (normalizer on and off), Qwen3-TTS 1.7B,
  VoxCPM2 and Kokoro (results below).
- **`normcase`** (new, 2026-11-01) holds reported reading failures as regression
  cases: hand-written sentences, several graded tokens each, with hand-written
  gold and the failure that was heard listed as a known-wrong reading
  (`NORMCASE_ITEMS` in `scripts/prep/build_eval_sets.py`). It has 4 items:

  | uttid | text | correct | reported (ZONOS) |
  |---|---|---|---|
  | `normcase_en_0001` | Read pages 5–10. The temperature is -5°C. | "five to ten", "minus five degrees Celsius" | "five ten" |
  | `normcase_en_0002` | Dr. Smith lives on Oak Dr. St. Paul is near Main St. | Doctor, Drive, Saint, Street | Doctor/Drive and Saint/Street swapped |
  | `normcase_en_0003` | Please install version 1.2.3. | "one point two point three" | "one two point three" |
  | `normcase_en_0004` | Order No. 5 is ready. No, order No. 6 is not ready. | "number five", "No,", "number six" | "no five", "no six" |

  - **Cause.** All four come from the NeMo normalizer that ZONOS3 and ZONOS2
    share: it outputs "five– ten" (the en dash unread), "Oak doctor … Main St.",
    "version one. two point three." and "Order No. five".
  - **What grading catches.** Graded as transcripts, your expected readings
    score 10/10 units and your observed failures 2/10. Every reported failure is
    flagged known-wrong; the 2 correct units are `-5°C` and the "No," trap.
  - **Front-end text alone** scores 7/10. It leaves `Main St.` and `No. 5`
    written, and graded as text a written abbreviation is tolerated; those two
    failures show only in the audio.
  - **Adding a case.** Append it to `NORMCASE_ITEMS`, then rebuild with
    `build_eval_sets.py --text normcase --all --overwrite`; existing uttids keep
    their text.

## The metric (`utils/norm_eval.py`)

1. **Canonical form, applied identically to reference and hypothesis.**
   - Spoken numbers become digits; grouping does not matter ("one twenty three",
     "one hundred twenty three", "1 2 3" and "123" are one token).
   - Money becomes `usd4.50`.
   - Times drop the colon and `:00`.
   - Ordinals, decimals, fractions and mixed numbers ("nineteen and a half") are
     normalized; scale words merge ("2.5 million").
   - Dates are ordered month-then-day. A spoken cardinal day becomes `18d`, the
     same value as `18th` but a different form. Phone numbers are normalized,
     and URLs and e-mails are spelled out (`dot`, `at`).
   - **Ranges keep "to"** (v2). Spoken "to" / "through" between two numbers and
     a written dash between two numbers of up to four digits both become one
     `to` token. "five ten" (510) is therefore not `5–10`. The dash keeps its
     old meaning, separating digit groups, in three cases: 3+4 digits (a local
     phone number), leading-zero groups (an ISSN) and dash chains (`123-45-6789`).
   - **Signs and dotted numbers** (v2). The minus of `-5°C` is kept, and
     "negative" folds to "minus". "one point two point three" and "one dot two
     dot three" are `1.2.3`, as are spoken IP addresses.
   - Spelled letters are merged, and British unit spellings are folded.
   - Abbreviations (`Dr.`, `St.`, `kg`) and roman numerals that the ASR leaves
     written are **tolerated** against what they can stand for. They are not
     guessed at.
   - **`No.` versus the word "no"** (v2). The ASR writes the abbreviation as
     "No." ("No. One", "No. 81") or as a capitalized "No" before a number. Either
     form is tolerated as "number" or "no". A lower-case "no" without a full
     stop is the word, so "order no five" is a wording error.
2. **Regions.** These are where the accepted readings differ from the written
   text, widened so that coupled alternatives ("the 19th of June" / "June
   19th") stay in one region. Each reading is canonicalized whole, and a
   canonical token belongs to the region its source words came from.
3. **Verdicts per region.** The hypothesis is aligned to the closest accepted
   reading. Each region then gets one verdict:
   - `correct`: the region equals an accepted reading.
   - `wording`: the same numbers in the wrong form (Zhang's recoverable error).
   - `value`: the numbers changed (Zhang's unrecoverable error).
   - `missing`: nothing was read.

   A transcript that equals a `~~0` reading is `known_wrong` and cannot be
   adjudicated away. `strict` records whether a correct region was literally a
   listed reading (True), another correct form (False), or unknowable because
   the ASR wrote digits or symbols (None).

   An annotated token (`normx`'s `nsw`) can hold several regions: `1428 Elm St.`
   differs from its reading at `1428` and at `St.`, and the street name between
   them is carrier. Regions are matched and judged one by one, but the token is
   the counted unit. It takes its annotated class, and it is correct only when
   all its regions are; otherwise it takes its worst error. A misheard street
   name therefore counts in carrier WER, not against the reading. Two annotated
   tokens side by side ("Oak Dr. St. Paul") are two regions when their readings
   map word for word, not one changed block (v2).
4. **Reported per leaf** (`norm_eval.json`, `norm_eval.txt`):
   - span accuracy with a Wilson CI, overall and per class;
   - unrecoverable rate (value + missing), per counted unit and per item;
   - WER_CLIP against the best accepted reading;
   - carrier WER (tokens outside every region; the ASR/TTS noise control);
   - sentence exact match;
   - the old written-text WER, kept for comparison;
   - provenance: scorer version and code digest, data/audit/adjudication/transcript
     hashes, and the ASR id. `scripts/score/run_wer.py` now records the ASR backend and
     model in its `.meta` sidecar.

### Self-checks (tests/test_norm_eval.py, 29 tests)

- **Accepted readings.** On the built sets, every accepted reading of every
  graded item grades fully correct with zero edits.
- **Written forms.** On `normx`, the written text itself (as if the ASR wrote
  every digit) grades correct.
- **Reported failures.** On `normcase`, every listed failure grades as a
  known-wrong error.
- **Behavior.** The behavior tests cover the following:
  - written and spoken forms agree, and different values stay different
    ("five ten" ≠ "five to ten" ≠ "five hundred ten");
  - a year after a month is not a day;
  - value, wording and missing verdicts; a range read without "to" is a value
    error;
  - listed-wrong readings;
  - strict, unverifiable and abbreviation tolerance, including "No." against the
    word "no";
  - adjacent annotated tokens as separate units;
  - judge override, `asr_artifact` leaving the denominator, and the review queue;
  - a leaf whose WER pass skipped an item: an item with no wav (the system
    produced no audio) grades as all `missing`, while audio with no transcript
    stops the leaf.

### Scorer v2 (2026-11-01): what changed in published numbers

The v2 rules were added for `normcase`, so every `norm` / `normx` leaf (105,
including cross-channel ones) was regraded and diffed span by span against v1:

- **No region structure changed.**
- **Newly errors: 223 spans that v1 accepted.**
  - **Ranges read without "to": 158.** For example "ten twelve" for `10 - 12`
    and "six hundred twelve six hundred thirteen" for `612 - 613`.
  - **Phone numbers with the dashes read as "to": 6.** Qwen3 said "one
    twenty-three to one twenty-three to five six seven eight".
  - **The word "no" for `NO 1` and similar: 56.** Transcripts read "no one
    military project" or "no, ten".
  - **Other: 3.** All are the transcript "nine to one two thirty" for `CA 91230`.
- **Newly correct or better forms.** Four spans became correct ("minus two"
  for `-2:00`). 22 correct spans became strictly literal, because "ten to
  twelve" now matches its listed reading word for word.
- **New judge labels.** Some labelled spans changed canonical form (`1012` is
  now `10 to 12`), so their labels no longer applied. Together with the new
  errors, 98 spans were queued and judged with the same brief: 51 value, 41
  format, 4 unclear, 2 asr_artifact. Judges call a range with the "to" dropped
  `format`. `normcase`'s listed "five ten" takes the automatic verdict, `value`,
  because "five ten" canonicalizes to 510.
- **Headline span accuracy** (5-condition means):

  | system / set | v1 | v2 |
  |---|---:|---:|
  | Kokoro / `norm` (clean only) | 83.7 | 79.2 |
  | Qwen3-TTS / `norm` | 85.5 | 85.3 |
  | VoxCPM2 / `norm` | 69.7 | 68.0 |
  | ZONOS2 / `norm` | 87.8 | 85.8 |
  | Qwen3-TTS / `normx` | 69.4 | 68.5 |
  | ZONOS3 Mini, normalizer off / `normx` | 58.2 | 58.1 |

  ZONOS3 and ZONOS2 with their normalizer, and ZONOS2 without it, are unchanged
  on `normx`.

## Adjudication (`scripts/score/adjudicate_norm.py`)

- **What gets labelled.** A region the grader does not accept, and that is not
  a listed-wrong reading, is queued (`norm_review.jsonl`; the deduplicated
  queue is in `assets/norm/review_queue.jsonl`).
- **Label key.** A label is keyed by (item, region, canonical transcript span),
  so one judgment covers every system and condition that produced the same span.
  Labels are `acceptable`, `format`, `value`, `asr_artifact` and `unclear`;
  `unclear` keeps the automatic verdict and stays pending.
- **Judge prompt.** The judge sees the sentence, the written span, the readings,
  the ASR's words for the span and the full transcript, but never the system
  name. The rubric is `RUBRIC` in the script (`norm-judge-v1`).
- **This run.** The 544 distinct queued spans across the 80 `norm` leaves were
  labelled by an LLM judge.
  - **Who judged.** The judges were Claude subagents, in 4 blind batches, using
    the rubric verbatim. No API key or endpoint was available on this host; the
    `judge` subcommand runs the same rubric on any OpenAI-compatible endpoint.
  - **Label counts.** 324 value, 174 format, 20 asr_artifact, 19 unclear, 7
    acceptable.
- **Few false errors.** Only 7 of 544 (1.3%) were judged acceptable. After
  multi-reference canonical matching, the grader's non-accepted spans are
  nearly all real errors, unlike exact match against one gold (Zhang et al.
  2023: 62% false).
- **Error type.** The automatic `wording`/`value` split agrees with the judge's
  `format`/`value` on 382 of 498 spans (77%). The judge most often moves a
  `wording` to `value`: 74 of the 206 spans the automatic grader called
  `wording` and the judge called format or value.
- **Judge reliability (test-retest, not validity).** Two fresh judges relabelled
  a stratified sample of 120 spans (28 strata of automatic verdict × class)
  without seeing the first labels.
  - **Exact agreement.** 90.8%, Cohen's κ = 0.83 over the 5 labels.
  - **Coarse agreement.** κ = 0.75 when labels are collapsed to accept /
    error / drop.
  - **Main disagreement.** Whether a range dash read as "minus" is `format` or
    `value`.
  - **Grader gaps found and fixed.** The judges' rationales flagged these, and
    none of them reaches the queue any more:
    - "a hundred dollars" and British "kilometres";
    - on `normx`, digits with scale words written by the ASR ("123 million,
      123,000"; "124 quintillion, 444 quadrillion, …"), which are now summed,
      not concatenated;
    - `http: //` with a space after the colon;
    - "one hundred **and** eleventh";
    - "one pound twenty" for `£1.20` (a bare amount after the currency word is
      the minor unit).
- **`normx`.** 432 queued spans across the 15 `normx` leaves were judged with
  the same rubric. The brief added clarifications for URLs (separator words
  versus name parts), phone numbers (any extra or missing digit is `value`) and
  fractions read digit by digit (`value`). Labels: 267 value, 146 format,
  15 asr_artifact, 2 acceptable, 2 unclear.
- **v2 regrade.** 98 further spans, judged with the same brief (see "Scorer
  v2" above).
- **Not done: calibration against people.** The κ above says the LLM judge is
  consistent, not that it agrees with humans. To calibrate:
  1. `adjudicate_norm.py sample --n 60` writes a stratified sheet.
  2. A person fills the `label` field.
  3. `adjudicate_norm.py calibrate --human sheet.jsonl` reports agreement and κ
     against the stored LLM labels.

  Until that is run, adjudicated verdicts are LLM judgments. On `norm_clean`
  they turn one span per system or none from not-correct to correct
  (Kokoro 1, VoxCPM2 1). Otherwise they only move spans between `wording` and
  `value`.

## Results

`RESULTS_CONDITIONS.md` (`norm` section) now leads with span accuracy. The
explorer's listening room and `/effects` page grade `norm` / `normx` /
`normcase` items by reading match (every region correct). The reliability plates
leave them out, as they already did `entity`.

### `norm` (headline): every system, ZONOS with its normalizer off

Span accuracy, % (Wilson 95% on `clean`). Kokoro ignores the voice prompt, so
it runs on `clean` only.

| system | clean | tel | opus | gsm | short | mean |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-TTS 1.7B | 84.9 [78.9, 89.4] | 83.0 | 87.2 | 84.2 | 87.2 | 85.3 |
| ZONOS3 Mini, normalizer off | 79.2 [72.7, 84.5] | 75.1 | 79.1 | 77.0 | 72.6 | 76.6 |
| Kokoro | 79.2 [72.7, 84.5] | – | – | – | – | 79.2 |
| ZONOS2, normalizer off | 68.0 [60.8, 74.4] | 69.8 | 70.3 | 68.0 | 68.7 | 69.0 |
| VoxCPM2 | 68.9 [61.8, 75.3] | 68.0 | 68.0 | 68.5 | 66.5 | 68.0 |
| *ZONOS2, normalizer on* | *83.2 [77.0, 87.9]* | *84.4* | *88.3* | *85.5* | *87.7* | *85.8* |

Item-paired differences on `norm_clean` (4,000 bootstrap resamples):

- **Reading raw text, ZONOS3 is not distinguishable from Qwen3** (−5.7
  [−12.2, +1.2]) or Kokoro (0.0 [−5.5, +5.8]). It is ahead of VoxCPM2 (+10.3
  [+2.1, +18.6]).
- **ZONOS3 reads raw EngConf text better than ZONOS2:** +11.2 [+4.7, +18.2].
  On `normx` the two tie, so the gap is in context-dependent sentences, not in
  isolated tokens.
- **ZONOS2 without its normalizer is 16.9 points behind Qwen3**
  [−25.0, −9.6] and level with VoxCPM2 (−0.9 [−7.6, +5.4]).
- **The normalizer is worth +15.2 points to ZONOS2 on `norm`** [+7.6, +22.9],
  against +39.1 on `normx`, whose gold is the normalizer's own.
- **Unrecoverable rate on `clean`** (value + missing): Kokoro 5.1%, Qwen3 7.3%,
  ZONOS2 with the normalizer 9.6%, ZONOS3 without 12.4%, VoxCPM2 18.1%, ZONOS2
  without 19.7%.

### `normx` (per-class profile): every system, ZONOS with and without its normalizer

ZONOS3 Mini's release runtime normalizes its input before synthesis: it runs
with `text_normalization: true` (`gen_meta.json`). The normalizer is NeMo's
English WFST normalizer, vendored as r1.2.0 grammars
(`zonos2/tokenizer/textnorm.py`). `normx`'s gold readings are that same
normalizer's unit-test expectations:

- **The front end alone is nearly perfect on `normx`.** Graded as if it were a
  transcript, its output scores 99.3% on `normx_clean` (152/153). The one miss
  keeps the `dgx-basepod` dash written.
- **On `norm` it scores 92.7% (166/179 under scorer v2; 95.0% under v1).** It
  reads the date `3/20` as "three twentieths" and spaced ranges without "to".
- **Qwen3-TTS has no front end; it reads the raw text.** Checked in the code
  that produced the Qwen3 runs:
  - **Client.** `scripts/gen/generate_omni.py` sends the item text unchanged as
    `input`.
  - **Server** (vLLM-Omni 0.25.0rc2): it only checks for empty input, passes
    `text=[request.input]` on, and wraps it in the chat template
    `<|im_start|>assistant\n{text}<|im_end|>…`
    (`qwen3_tts/prompt_embeds_builder.py`).
  - **Tokenizer.** The model repo ships no custom code. Its tokenizer is a
    plain `Qwen2Tokenizer` whose only normalizer is Unicode NFC. Digits reach
    the model one token each (`$17.31` → `$` `1` `7` `.` `3` `1`).
  - **Processor.** The repo's `Qwen3TTSProcessor` is not used on this path.
- **ZONOS2 normalizes too, in every run here.** Its server runs the same NeMo
  normalizer by default (`TTSGenerateRequest.text_normalization = True`).
  Until 2026-10-30, `scripts/gen/generate_zonos2.py` sent the field as
  `text_normalization_enabled`, which the server silently drops, so its
  `gen_meta.json` `text_normalization: false` was wrong.
  - **The audio confirms it.** Where NeMo's reading is idiosyncratic, ZONOS2's
    `norm_clean` transcripts say the same words: "on one quarter at five p.m."
    for the date `1/4`, "beginning three twentieths" for `3/20`, and "hash" for
    `#` (`# 40`, `# 1`, `# 123`).
  - **Fixed client.** `text_normalization` is now sent under the right name,
    defaults to on (unchanged behaviour), and `--text-norm false` now actually
    disables it. Non-English sets with no normalizer code are always sent raw;
    they would otherwise run under `en_us`'s English normalizer. That affected
    ZONOS2's `sent_*/zh`, which was regenerated
    (`results/_superseded_2026-10-31/README.md`).
  - **Reading the results.** ZONOS2 rows are front end + model, like ZONOS3 as
    released, not raw-text readings.
  - **Same front end as ZONOS3.** Run on its own over all 273 `norm` and
    `normx` clean sentences, ZONOS2's normalizer gives byte-identical output
    to ZONOS3's, so its front-end-alone scores are the same (99.3% / 92.7%).

ZONOS3 and ZONOS2 were therefore each run twice: as released (`zonos3`,
`zonos2`), and with the normalizer off (`zonos3_notn`, `zonos2_notn`;
`--text-norm false`), where the model reads the raw written text like Qwen3.
(Folder names since 2026-12-07: `zonos2` is `zonos2_accurate`; `zonos3` here is
the 60k-step LM, off the roster, its normalizer-off run filed as
`zonos3-mini-step60k-notn_reference`; the roster's ZONOS3 rows are
`zonos3-mini_<mode>` and `zonos3-mini-notn_<mode>`.)

Span accuracy, % (Wilson 95% on `clean`):

| system | clean | tel | opus | gsm | short | mean |
|---|---:|---:|---:|---:|---:|---:|
| ZONOS3 Mini, normalizer on | 92.8 [87.5, 95.9] | 94.7 | 94.7 | 90.7 | 90.1 | 92.6 |
| ZONOS2, normalizer on | 94.1 [89.1, 96.9] | 97.3 | 94.0 | 94.7 | 94.1 | 94.9 |
| ZONOS3 Mini, normalizer off | 57.0 [49.0, 64.6] | 57.9 | 59.6 | 61.2 | 54.9 | 58.1 |
| ZONOS2, normalizer off | 55.0 [47.0, 62.7] | 56.9 | 54.9 | 57.0 | 58.5 | 56.4 |
| Qwen3-TTS 1.7B | 72.4 [64.8, 78.9] | 60.5 | 69.7 | 68.0 | 71.7 | 68.5 |
| VoxCPM2 | 62.0 [54.0, 69.4] | 68.9 | 61.6 | 62.2 | 64.5 | 63.8 |
| Kokoro | 67.5 [59.7, 74.5] | – | – | – | – | 67.5 |

Item-paired differences on `normx_clean` (4,000 bootstrap resamples):

- **The front end is worth +35.8 points** [+27.5, +44.3] to ZONOS3 and +39.1
  [+30.5, +47.8] to ZONOS2.
- **Reading raw text, ZONOS3 is 15.4 points behind Qwen3** [−24.2, −6.3] and
  ZONOS2 17.4 [−26.2, −9.0]. ZONOS2 and ZONOS3 tie (ZONOS2 − ZONOS3 = −2.0
  [−9.3, +5.3]).
- **With the same normalizer, ZONOS2 and ZONOS3 tie:** ZONOS2 − ZONOS3 = +1.3
  [−2.0, +4.6]. Their input text is identical, so this compares the models
  reading already-spoken-form text.
- **ZONOS2 (normalizer on) is 21.7 points ahead of Qwen3** [+14.9, +28.9]; that
  is front end + model against a model reading raw text.
- **VoxCPM2 is 10.4 points behind Qwen3** [−17.8, −3.1]. Kokoro is not
  distinguishable from Qwen3 (−4.8 [−13.8, +4.4]) and is ahead of ZONOS3
  without its normalizer (+10.6 [+1.9, +19.4]).
- **Unrecoverable rate** (value + missing): 2.6% for ZONOS2 and 4.0% for ZONOS3
  with the front end, 27.8% and 28.5% without it, 15.1% for Qwen3, 22.7% for
  VoxCPM2 and 9.9% for Kokoro.

Per class on `normx_clean` (span accuracy %; classes under 20 tokens are
indicative):

| class | n | ZONOS3, on | ZONOS2, on | ZONOS3, off | ZONOS2, off | Qwen3-TTS 1.7B | VoxCPM2 | Kokoro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| money | 20 | 100 | 100 | 63 | 74 | 75 | 75 | 95 |
| date | 20 | 100 | 100 | 50 | 37 | 75 | 47 | 53 |
| electronic | 18 | 61 | 72 | 47 | 28 | 44 | 41 | 28 |
| ordinal | 17 | 100 | 100 | 88 | 94 | 94 | 94 | 100 |
| cardinal | 16 | 100 | 100 | 75 | 62 | 81 | 75 | 100 |
| measure | 13 | 100 | 100 | 38 | 31 | 69 | 54 | 62 |
| time | 10 | 100 | 100 | 100 | 80 | 90 | 90 | 44 |
| decimal | 10 | 100 | 100 | 70 | 80 | 100 | 100 | 70 |
| fraction | 9 | 100 | 100 | 0 | 11 | 88 | 11 | 11 |
| telephone | 9 | 78 | 78 | 22 | 33 | 22 | 38 | 67 |
| address | 6 | 100 | 100 | 33 | 67 | 33 | 17 | 83 |
| roman | 5 | 60 | 60 | 60 | 60 | 80 | 60 | 80 |

- **Without their normalizer, both ZONOS models read written forms literally**
  (ZONOS2: 1 of 45 fractions over the five conditions). ZONOS3 says
  fractions digit by digit ("one two" for 1/2; 0 of 9 correct). It regroups
  phone digits, reads numeric dates as numbers ("2016 … 0703"), gets scale words
  wrong ("fifteen hundred dollars" for `$15000`), and garbles units ("twelve
  cage" for 12kg).
- **With the normalizer**, ZONOS3's remaining errors are URLs and e-mails,
  digit counts in repeated-digit phone numbers, and roman numerals. ZONOS2's
  are the same kinds: eight fives for `555.555.5555`, "dgx dash bacod" for
  `dgx-basepod`, "x l" for `XL`.
- **Qwen3's errors span every class**, including currency words it does not
  pronounce intelligibly ("one zollers" for $1.21).
- **VoxCPM2 and Kokoro both read fractions digit by digit** (1 of 9 each).
  Kokoro's number expansion helps where it applies: money and cardinals reach
  95–100. It fails on times (44) and dates (53).
- **The old metric ranks the three wrongly.** WER against the written text
  gives Qwen3 16.0, ZONOS3 with the normalizer off 19.8 and ZONOS3 as released
  22.7. That puts the best reader last, because Qwen3-ASR writes digits back
  for some systems' audio and not others'.

For a product comparison, the released ZONOS3 and ZONOS2 (normalizer on) are
still the right systems to score, but their 92.8 / 94.1 are front end plus
model scores. On `normx` that front end has a head start, because the gold
readings came from its own tests. It is not evidence that the models read
written forms. `norm` (EngConf's context-dependent sentences) does not share
that origin; ZONOS2 scores 83.2 there.

### `normcase` (reported failures): each case, conditions in which every token was right

| case | ZONOS3, off | ZONOS2, off | Qwen3-TTS 1.7B | VoxCPM2 | Kokoro |
|---|:-:|:-:|:-:|:-:|:-:|
| 1. pages 5–10, -5°C | 0/5 | 0/5 | 5/5 | 5/5 | 0/1 |
| 2. Dr. / Oak Dr. / St. Paul / Main St. | 1/5 | 5/5 | 0/5 | 2/5 | 0/1 |
| 3. version 1.2.3 | 2/5 | 4/5 | 5/5 | 5/5 | 0/1 |
| 4. Order No. 5 … No, … No. 6 | 5/5 | 4/5 | 5/5 | 5/5 | 1/1 |

- **With the normalizer off, the reported failures mostly go away, but not
  all.** All four were observed with the normalizer on.
  - **Case 4.** ZONOS3 reads "number five" in all 5 conditions, ZONOS2 in 4.
  - **Case 2.** ZONOS2 gets all four abbreviations right in every condition.
    ZONOS3 still says "Main Saint" (4 conditions) and "Oak Doctor" (2).
  - **Case 1.** ZONOS3 says "five to ten" every time. ZONOS2 does in 3 of 5,
    with "five ten ten" and "five to seven" once each. Both fail the case on
    `-5°C`, dropping the minus ("five degrees Celsius"). That is a new
    failure, which the normalizer handles.
  - **Case 3.** It still slips: "1.2" or "1.2.0" from ZONOS3 (3 conditions),
    "one point three" from ZONOS2 (1).
- **Qwen3 and VoxCPM2 trip on case 2.** They say "Main Saint" for `Main St.`
  (Qwen3 in 5 conditions, VoxCPM2 in 3) and "Oak Doctor" for `Oak Dr.` (Qwen3 2,
  VoxCPM2 3).
- **Kokoro's phonemizer fails cases 1–3:** "five ten", a garbled `-5°C`,
  "doctor" for both `Dr.`, and "one two three".
- These are 10 tokens; the counts are case records, not rates.

## With the normalizer on (ZONOS as released): documented, not rerun

From 2026-11-02 the coverage runs use ZONOS with its normalizer **off**
(`zonos3_notn`, `zonos2_notn`). Off, ZONOS reads the raw text that Qwen3-TTS
and VoxCPM2 read. The normalizer-on rows already measured stay in the tables
(`zonos3` / `zonos2` on `normx`, `zonos2` on `norm`). Everything below about
normalizer-on behaviour comes from those rows and from the front end graded on
its own.

- **What changes.** ZONOS3 and ZONOS2 run the same NeMo WFST normalizer (its
  output is byte-identical for both), and the model reads its spoken-form text.
  A score is front end plus model.
- **The front end alone is the ceiling.** Its output is graded as a
  transcript, with scorer v2:

  | set | front end alone |
  |---|---:|
  | `norm_clean` | 92.7% (166/179) |
  | `normx_clean` | 99.3% (152/153) |
  | `normcase_clean` | 7 of 10 tokens |

- **What it gets wrong, whatever the model does:**
  - `#` read as "hash" (5 `norm` items);
  - slash dates read as fractions: `1/4` "one quarter", `3/20` and `9/20`
    "…twentieths", and `Tu 2/22` "two twenty seconds";
  - spaced ranges read without "to": "eighteen nineteen" for `18 - 19`, also
    `612 - 613`, `10 - 12` and `NO 732-733`;
  - all four `normcase` failures. The en dash is left ("five– ten"), the second
    `Dr.` becomes "doctor", and `1.2.3` becomes "one. two point three".
    `Main St.` and `No. 5` stay written, and the model reads them as "Saint"
    and "no". Graded as text, those two are tolerated abbreviations, so the
    front-end ceiling counts them correct.
- **Measured, front end plus model.** On `normx_clean`, ZONOS3 scores 92.8 and
  ZONOS2 94.1, against a front end at 99.3. Reading spoken-form text costs the
  model 5–7 points. On `norm_clean`, ZONOS2 scores 83.2 against 92.7: about 10
  points on EngConf's longer, messier sentences.
- **Expected, not measured.** On `norm`, ZONOS3 with the normalizer should
  land near ZONOS2's 83 on `clean`. The front end is the same, and the two
  models tie when they read normalized text (`normx`: +1.3 [−2.0, +4.6]). The
  normalizer should add less to ZONOS3 than the +15.2 it adds to ZONOS2, since
  ZONOS3 already reads raw EngConf text at 79.2. On `normcase`, the
  normalizer-on result is the four reported failures, since that is how they
  were observed. Off, ZONOS3 and ZONOS2 fail mainly the minus of `-5°C`
  instead (see `normcase` above). The rl-stage1 checkpoint, which uses the same
  front end, was measured: 90.5 on `norm_clean`, against ZONOS2's 83.2 (section
  below). It ties the release ZONOS3 on `normx`, so the release checkpoint's
  `norm` score remains an expectation.
- **Other systems' front ends.** Qwen3-TTS and VoxCPM2 have none: the raw text
  goes to their tokenizer (vLLM-Omni; checked in the code). Kokoro expands
  numbers inside its phonemizer (misaki with num2words), and that cannot be
  turned off. It says "five ❓ ten" for `5–10`, "one two three" for `1.2.3`,
  "doctor" for both `Dr.`, and "number five" for `No. 5`.

## Spoken-form ASR (2026-11-03): a second transcript, not yet the headline

Qwen3-ASR writes most correct readings back in written form: "$100", "No. 1",
"Main St.". The grader can check the value of such a span but not how it was
read (`strict` = None, the "hidden" spans in Limits). A second ASR that writes
only words shows the reading instead.

- **Scorer.** NVIDIA Parakeet-CTC 1.1B (`nvidia/parakeet-ctc-1.1b`,
  `scripts/score/serve_parakeet.py`) was trained on normalized lowercase English. It
  writes "one hundred dollars", "main saint", "no thirty one" and never digits.
  - **Padding.** The server adds 0.5 s of silence at both ends of every clip.
    Without it Parakeet drops TTS clips' final words ("two thousand and" for
    2002). The settings compared were no padding, 0.5 s or 1 s after the clip,
    and 0.5 s or 1 s at both ends, on four `*_clean` leaves (ZONOS3 `normx`,
    ZONOS2, Qwen3-TTS and Kokoro `norm`):
    - 0.5 s at both ends gave the lowest carrier WER, or within 0.15 of it, on
      all four;
    - on the known-answer leaf below, every setting disagreed on 6–9 of 66
      hidden units;
    - the padding setting alone moves span accuracy by up to 4 points.
  - **Rejected: omniASR CTC 7B** (`omniASR_CTC_7B`, the v1 tokenizer, also
    words only). Without an LM it misspells short tokens ("texax", "eiht",
    "dotor") often enough to swamp the reading errors. omniASR's v2 cards and
    its LLM decoder write digits again ("under 100", "no1").
- **Running it.** `scripts/score/run_wer.py <list> <out> en spoken` routes to the
  server at `SPOKEN_ASR_BASE_URL`. `scripts/score/score_norm.py --asr spoken` writes
  `wav_res_ref_text.spoken.raw` (with `.meta`), `norm_eval.spoken.json`/`.txt`
  and `norm_review.spoken.jsonl` next to the default files, which stay
  byte-identical. `scripts/analysis/compare_norm_asr.py` puts the two channels side by
  side.
- **Measures.** `compare_norm_asr.py` reports, per graded unit:
  - `written`: the published span accuracy, from the Qwen3-ASR transcript;
  - `spoken`: span accuracy from the Parakeet transcript alone;
  - `verified`: correct only when Qwen3-ASR grades the unit correct and either
    wrote it in words or Parakeet also grades it correct. Parakeet is consulted
    only where Qwen3-ASR hid the reading.

### Is Parakeet reliable enough?

All 142 `norm` / `normx` / `normcase` leaves were transcribed, including the
cross-channel ones.

- **Noise is comparable.** Carrier WER (words outside every region) on the
  `norm_clean` leaves is 10.6–15.8 with Parakeet against 8.7–15.2 with Qwen3-ASR.
  On `normx_clean` it is 0.5–7.2 against 0.5–4.3.
- **Hidden spans shrink.** On `norm_clean` the correct-but-hidden spans drop
  from 65–114 per system to 9–15 (Qwen3-TTS: 114 → 15).
- **Its error rate where the reading is known is low.** Where Qwen3-ASR wrote a
  correct unit in words, Parakeet disagrees on 2–7% of units, depending on the
  system and family. That is an upper bound on Parakeet's own false-error rate,
  because some of those disagreements are Qwen3-ASR's language model tidying the
  audio. Example: Qwen3-ASR wrote "1938 to 1981", but omniASR and Parakeet both
  heard "nineteen thirty eight minus nineteen eighty one".
- **On hidden units it disagrees much more often: 19–51%** on `norm` / `normx`
  for every system reading raw text, and for ZONOS2 with its normalizer. That
  excess is the reading errors Qwen3-ASR's written form had been hiding. The
  most frequent ones, over all leaves:
  - "no one" / "no six" / "n o thirty one" for `NO 1`, `NO 6`, `NO 31` (1,220
    regions);
  - "saint" for `Main St.` / `Queen st` and "doctor" for `Circle Dr.` /
    `Seahawk Dr.`;
  - "hashtag fourteen" for `# 14`;
  - "deck two thousand four" for `Dec 2004`;
  - "seventeen may" for `17 May`;
  - a dash read as "minus", or not at all, between years.
- **Known-answer check.** ZONOS3 with its normalizer on (`zonos3/normx_*`) reads
  spoken-form input whose readings are almost all correct (99.3% front-end
  ceiling). There Parakeet disagrees on 50 of 405 hidden units (12%), against
  19–51% for the other systems.
  - **Parakeet's own errors.** These leftovers include a systematic one: it
    usually drops "dot" from e-mail addresses and URLs ("abs at nvidia com")
    even when the input said it. That makes `electronic` the least reliable
    class under this channel.
  - **The rest is unresolved.** Each remaining disagreement is either a Parakeet
    error or ZONOS3 misreading its spoken-form input. Only listening separates
    the two.
- **Rescues are rare.** Parakeet grades as correct 115 of the 4,748 units that
  Qwen3-ASR graded wrong (2.4%). The channel is stricter, not looser.
- **Unscoreable clips.** Over all 142 leaves, 19 items have no usable Parakeet
  transcript and are scored as maximum error; under Qwen3-ASR the count is 35.
  - **Empty transcripts.** All but one are degenerate generations. Parakeet
    returns nothing for them, while Qwen3-ASR writes plausible filler ("The
    sound of the wind.").
  - **One clip too long.** `zonos3/normx_short` `normx_en_0064` is a runaway
    clip about 10 minutes long, past Parakeet's 5,000-frame limit.

### Results

Span accuracy %, pooled over the five reference conditions. Kokoro is `clean`
only. "hidden → wrong" counts the hidden spans that Parakeet grades wrong.

| system | `norm` written | `norm` verified | hidden → wrong | `normx` written | `normx` verified |
|---|---:|---:|---:|---:|---:|
| Qwen3-TTS 1.7B | 85.3 | 67.7 | 157/531 | 68.5 | 56.2 |
| ZONOS2, normalizer on | 85.8 | 73.9 | 106/400 | 94.9 | 88.8 |
| ZONOS3 Mini, normalizer off | 76.7 | 56.5 | 179/531 | 58.1 | 39.5 |
| Kokoro (`clean`) | 79.2 | 61.2 | 32/83 | 67.5 | 54.3 |
| VoxCPM2 | 68.0 | 57.1 | 97/333 | 63.9 | 54.4 |
| ZONOS2, normalizer off | 69.0 | 56.0 | 115/370 | 56.4 | 45.9 |
| ZONOS3 Mini, normalizer on | – | – | – | 92.6 | 86.0 |

Item-paired differences on `*_clean` (4,000 bootstrap resamples, computed
outside the repo scripts), written → verified:

| comparison | set | written | verified |
|---|---|---|---|
| ZONOS3 off − Qwen3 | `norm` | −5.7 [−12.4, +1.0] | **−12.5 [−18.8, −6.6]** |
| ZONOS3 off − ZONOS2 off | `norm` | **+11.2 [+4.2, +18.5]** | +1.1 [−4.1, +6.4] |
| Kokoro − Qwen3 | `norm` | −5.7 [−12.8, +1.1] | **−7.5 [−13.6, −1.5]** |
| ZONOS2 on − Qwen3 | `norm` | −1.7 [−8.4, +4.8] | +2.8 [−4.6, +10.1] |
| VoxCPM2 − Qwen3 | `norm` | −16.0 [−23.1, −8.8] | −12.8 [−19.2, −6.3] |
| VoxCPM2 − Qwen3 | `normx` | −10.1 [−17.4, −2.7] | −2.7 [−9.4, +4.0] |
| ZONOS3 on − ZONOS3 off | `normx` | +35.3 [+27.3, +44.0] | +46.7 [+38.7, +54.7] |

- **Every system loses 10–20 points.** About a third of the readings that
  Qwen3-ASR's written form had graded correct were not read correctly.
- **Three published conclusions change:**
  - ZONOS3 reading raw text is clearly behind Qwen3, not level with it.
  - ZONOS3's lead over ZONOS2 on raw EngConf text disappears.
  - Kokoro is behind Qwen3.

  The common cause is that ZONOS3 and Kokoro read `NO`, `St`, `#` and `Dec`
  literally more often, which Qwen3-ASR's "No.", "St." and "#" had hidden.
- **ZONOS2 with its normalizer moves up** relative to Qwen3, but not
  significantly.
- **Not promoted.** `RESULTS_CONDITIONS.md` and the explorer still read
  `norm_eval.json` (written channel). Before `verified` becomes the headline:
  - **Listen.** Someone should listen to a sample of hidden → wrong spans. The
    stratified `adjudicate_norm.py sample` sheet can be pointed at
    `norm_review.spoken.jsonl`.
  - **Handle `electronic`.** Treat the class as unverified under Parakeet, or
    accept a dropped "dot".
  - **Wire it into Slurm.** `slurm/set_score_job.sh` does not run the spoken
    channel yet.

## ZONOS3 rate30-20k-rl-stage1 (2026-11-04): the release-eval setup on the norm sets

George's round-2 GRPO checkpoint
(`$ZONOS3_MODEL (ZONOS3 Mini release checkpoint)`),
run the way `ZTTS2-Eval-release` ran it (`RESULTS_CURRENT.md` there):

- **Two systems.** `zonos3-mini_reference` and `_embedding` (this checkpoint is
  ZONOS3 Mini; the systems were named `ZONOS3 Mini release checkpoint_<mode>` until
  2026-12-07, and the tables below keep the shorthand `rl-stage1`) come
  from the minisgl server (then a dedicated SLURM set job, since folded into the
  `zonos3-mini_*` arms of `scripts/gen/run_system.sh`): 16 running
  requests, EOA policy `none`, seed 0, T 0.75, top-k 80, top-p 0.69, rep
  96×2.4, 1350 max tokens.
- **Shared settings.** Runtime 2c78070 (`third_party/zonos3-minisgl-2c78070`,
  `$ZONOS3_ENV`). Both run with NeMo text normalization on, as
  released, so these rows are front end plus model, like `zonos2` and `zonos3`.
- **Reftext dropped.** A `-reftext_embedding` run (prompt transcript plus
  prompt frames, in-process) was generated and then deleted: its inference
  method was incorrect.

Span accuracy, written channel (Qwen3-ASR), % (Wilson 95% on `clean`):

| system | set | clean | tel | opus | gsm | short | mean |
|---|---|---:|---:|---:|---:|---:|---:|
| rl-stage1, reference | `norm` | 90.5 [85.3, 94.0] | 87.2 | 87.7 | 89.4 | 91.6 | 89.3 |
| rl-stage1, embedding | `norm` | 88.8 [83.4, 92.7] | 88.3 | 89.9 | 90.5 | 83.8 | 88.3 |
| rl-stage1, reference | `normx` | 92.8 [87.5, 95.9] | 94.7 | 94.0 | 95.4 | 95.4 | 94.5 |
| rl-stage1, embedding | `normx` | 94.1 [89.1, 96.8] | 92.2 | 94.1 | 89.5 | 93.4 | 92.7 |

With Parakeet consulted on hidden spans (`verified`, pooled over the five
conditions):

| system | `norm` written → verified | `normx` written → verified | `normcase` written → verified |
|---|---|---|---|
| rl-stage1, reference | 89.3 → 74.7 | 94.7 → 89.2 | 74.0 → 40.0 |
| rl-stage1, embedding | 88.3 → 74.9 | 92.7 → 86.7 | 64.0 → 42.0 |
| ZONOS2, normalizer on | 85.8 → 73.9 | 94.9 → 88.8 | – |
| Qwen3-TTS 1.7B | 85.3 → 67.7 | 68.5 → 56.2 | 86.0 → 68.0 |

Item-paired differences on `*_clean` (4,000 bootstrap resamples), written |
verified:

- **`norm`, reference − Qwen3-TTS:** +5.6 [−0.6, +11.8] | +5.6 [−1.2, +12.3].
- **`norm`, reference − ZONOS2 with its normalizer:** +7.3 [+1.8, +13.2] | +2.8
  [−1.8, +7.4]. The written-channel lead over ZONOS2 shrinks to a tie once the
  hidden readings are checked.
- **`norm`, reference − ZONOS3 Mini without its normalizer:** +11.3 [+5.9, +16.9]
  | +18.1 [+11.2, +25.1].
- **`normx`, reference − release ZONOS3 (`zonos3`, same front end):** +0.0
  [−2.0, +2.0] | −0.7 [−3.3, +1.3]. Given normalized text, GRPO leaves reading
  unchanged.
- **Modes.** Embedding and reference tie on both sets.

The verified loss comes from the front end. On `norm` pooled, the non-abbreviation
spans go 92.9 → 87.1 (reference). The abbreviation spans (`NO`, `St`, `Dr`,
`Dec`, `#`) go 79.1 → 40.0, ZONOS2 with the same normalizer 70.6 → 37.0. The
normalizer leaves `NO 1`, `Main St.` and `No. 10` written and outputs "hash" for
`#`. The model reads these as "no one", "saint" and "hash fourteen".

**Spectrogram check.** All 52 hidden → wrong spans on `norm_clean` were
checked against the same voices' own "number" and "no" (the method above):

| spans | Parakeet right | Parakeet wrong | unclear |
|---|---:|---:|---:|
| `NO` / `No` + number | 28 | 0 | 1 |
| `#`, `Dr`, `St`, `ave` | 10 | 1 | 1 |
| everything else | 0 | 11 | 0 |

- **What Parakeet gets wrong.** As with the other systems:
  - spelled letters and numbers glued or dropped: `A.B.C.`, `ST 10`, `ST (0)`,
    `N.O.`, `F.A.`, `Atari 8` ("atariate");
  - truncations ("kilomet", "gener");
  - a dropped "nineteen ninety".
- **Corrected `verified` on `norm_clean`.** Counting those 12 as correct:
  reference 74.3 → 78.2, embedding 76.0 → 78.8.
- **A NeMo side effect.** "No." becomes a sentence end. Both modes pause
  0.3–1.5 s after "no" in `NO. 1`, `NO. 81` and `no. 10`.
- **`NO 2366` (`norm_en_0071`).** Both say "no …". That is the Nuremberg
  document series prefix, so the gold's "number" is itself questionable.

### Normalizer off (2026-11-05)

The same checkpoint was run in the same two modes with the text sent raw:
`zonos3-mini-notn_reference` / `_embedding` (the `-notn` arm of
`scripts/gen/run_system.sh` → `scripts/gen/generate_zonos3.py --no-text-norm`). `gen_meta.json` records
`text_normalization: false` for both.

- **Scoring.** The first Parakeet pass timed out on most of three leaves:
  52/120, 34/120 and 13/120 items, all from a cold server. `run_wer.py` imputes
  timeouts as maximum error. The three leaves were re-transcribed, ending with
  0 imputed rows. Check `n_imputed` in `wav_res_ref_text.spoken.raw.meta` before
  trusting a `verified` number.

Span accuracy, written channel, % (Wilson 95% on `clean`), and pooled written →
verified:

| system | set | clean | tel | opus | gsm | short | mean | written → verified |
|---|---|---:|---:|---:|---:|---:|---:|---|
| rl-stage1 notn, reference | `norm` | 80.9 [74.5, 86.0] | 78.8 | 79.9 | 78.2 | 79.3 | 79.4 | 79.4 → 59.5 |
| rl-stage1 notn, embedding | `norm` | 79.8 [73.3, 85.0] | 81.0 | 80.5 | 79.3 | 72.1 | 78.5 | 78.5 → 60.1 |
| ZONOS3 Mini, normalizer off | `norm` | 79.2 [72.7, 84.5] | 75.1 | 79.1 | 77.0 | 72.6 | 76.6 | 76.7 → 56.5 |
| rl-stage1 notn, reference | `normx` | 56.2 [48.3, 63.8] | 60.8 | 54.3 | 56.6 | 57.2 | 57.0 | 57.1 → 45.4 |
| rl-stage1 notn, embedding | `normx` | 50.3 [42.5, 58.1] | 54.2 | 56.9 | 55.9 | 50.7 | 53.6 | 53.7 → 44.6 |
| ZONOS3 Mini, normalizer off | `normx` | 57.0 [49.0, 64.6] | 57.9 | 59.6 | 61.2 | 54.9 | 58.1 | 58.1 → 39.5 |

Item-paired differences on `*_clean` (4,000 bootstrap resamples), written |
verified:

- **GRPO barely changes how the model reads raw text.**
  - `norm`, reference − release ZONOS3 (normalizer off): +1.7 [−3.4, +6.8] |
    +3.9 [−0.9, +9.1].
  - `norm`, embedding − release: +0.6 [−5.7, +6.9] | +6.2 [+1.2, +11.4].
  - `normx`, reference − release: −1.3 [−9.3, +6.6] | +6.0 [+0.0, +11.9].
  - Written, the two tie. Verified, GRPO is a few points ahead: on `norm`, 31.0
    against 26.9 on abbreviation spans and 69.5 against 67.1 on the rest
    (pooled).
- **Against Qwen3-TTS.** `norm` −4.0 [−10.1, +2.1] | −8.6 [−15.3, −2.6];
  `normx` −15.8 [−25.0, −7.2] | −11.2 [−19.1, −3.9].
- **The normalizer is worth +9.6 [+4.5, +14.8] on `norm`** (+14.2 verified)
  and +37.1 [+29.1, +45.0] on `normx` (reference, on − off).
- **Modes tie.** Embedding − reference: `norm` −1.1 [−6.1, +3.5] | +2.2
  [−3.3, +7.9]; `normx` −5.9 [−11.8, +0.0] | −1.3 [−6.5, +4.6].
- **`normcase` (conditions with every unit right, written · verified, reference
  mode).** Case 1: 0/5 · 0/5. The minus of `-5°C` is dropped every time, while
  "five to ten" is right. Case 2: 2/5 · 0/5. Case 3 (`1.2.3`): 5/5 · 5/5,
  against the release model's 2/5. Case 4: 4/5 · 0/5. "No. 5" is read "number
  five", but the second "No. 6" is read "no six" in every condition.

## Limits

- **The ASR decides what can be verified.** When Qwen3-ASR writes digits, a
  correct span's *form* is unknowable (`strict` = None). That covers 114 of
  Qwen3-TTS's 152 correct spans on `norm_clean`, against 66–83 for the others.
  The value is still graded. The spoken-form channel (above) reduces this to
  9–15 spans per system.
- **Abbreviations the ASR writes stay unverifiable.** An ASR "Dr.", "St." or
  "No." can stand for either reading, so `normcase`'s Doctor/Drive and
  Saint/Street swaps are caught only when the ASR spells the words out, and
  "no five" only when it writes a lower-case "no". Parakeet spells them out.
- **The ASR revision is not pinned.** It is recorded only by model id
  (`Qwen/Qwen3-ASR-1.7B`). See the README's reproducibility note.
- **Region alignment is approximate.** A garbled transcript can shift a word
  between a region and the carrier. The judge sees the full transcript for that
  reason.
- **Two-part numeric dates are ambiguous.** A written `1/4` or `9/20` in a
  transcript is read as a fraction; a judge settles these.
- **`norm` span classes are inferred.** They come from the written span and its
  readings, because EngConf carries no class labels. `normx` classes come from
  NeMo's file names.
- **The cross-channel leaves are not in the published table.** Leaves such as
  `norm_clean__gsm` are graded, but `RESULTS_CONDITIONS.md` does not include
  them, as before.

## Running it

```bash
.venv/bin/python scripts/score/score_norm.py --decode 'results/*/norm*_*/en' \
    --queue-out assets/norm/review_queue.jsonl --table
.venv/bin/python scripts/score/adjudicate_norm.py judge --queue assets/norm/review_queue.jsonl
.venv/bin/python scripts/score/score_norm.py --decode 'results/*/norm*_*/en'   # with labels
.venv/bin/python scripts/results_doc/build_conditions.py
```

An item with no wav (the system produced no audio, so the WER pass dropped it)
grades as all `missing`; audio that has no transcript stops the leaf.

The spoken-form channel, with a Parakeet server on a free GPU:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/score/serve_parakeet.py --port 8013 &
SPOKEN_ASR_BASE_URL=http://127.0.0.1:8013/v1 .venv/bin/python scripts/score/score_norm.py \
    --asr spoken --transcribe --decode 'results/*/norm*_*/en'
.venv/bin/python scripts/analysis/compare_norm_asr.py 'results/*/norm*_*/en' --by-system --examples 40
```

`slurm/set_score_job.sh` runs `score_norm.py` for every `norm_*` / `normx_*` /
`normcase_*` unit after the WER pass (`slurm/submit_condition_cross.sh` routes
`norm_*` / `normcase_*` as `wer+norm`: the ASR pass alone, no similarity or MOS).
