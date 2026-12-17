# Evaluating the `entity` family

The `entity` set (`data/entity_<ref>/en`, 120 items: digits, telephone, characters,
money, date, address in carrier sentences) asks one question: *did the entity survive
synthesis?* The score is a match rate, graded by `utils/entity_match.py` on an ASR
transcript. This note says why that is the right shape, what makes the number
trustworthy, and what it still cannot see. The results are in
[`RESULTS_ENTITY.md`](../RESULTS_ENTITY.md) (built by
`scripts/results_doc/build_entity.py`); the condition cross keeps its own one-number
table in `RESULTS_CONDITIONS.md`.

## Why not WER

One wrong digit in a 20-word sentence is 5 % WER and a failed call. Every source that
evaluates TTS for entities reaches for a per-entity grade instead:
[AssemblyAI's round-trip entity accuracy](https://www.assemblyai.com/blog/how-to-evaluate-tts-voice-agents)
(TTS → STT → normalise both sides → entity present, pass rate **per entity type**),
[Async's unit-level and sentence-level accuracy](https://huggingface.co/blog/async-vocie-ai/tts-normalization-benchmark)
(31 categories, 2 200 units, a unit judged on its own), and the EVA-Bench
[speech-fidelity metric](https://arxiv.org/html/2605.13841v3) ("a confirmation code off
by one character scores near-perfect on WER but is functionally unusable").
[handset-bench](https://github.com/mahimailabs/handset-bench) shows the other side: a
WER pipeline with a stock normaliser scored a *perfect* phone-number transcription at 300 %
because it collapses digit runs, drops leading zeros and deletes brackets.

## The protocol

| # | Step | Where |
|---|---|---|
| 1 | Headline = per-category match rate with a Wilson 95 % interval (n = 120 per cell, 20 per category) | `#CI95`, `#CATEGORY_CI95` footers; `RESULTS_ENTITY.md` §1–2 |
| 2 | Second recogniser: Cohere Transcribe against Qwen3-ASR, agreement and κ per leaf | `score_entity_match.py --asr cohere` (vLLM via `scripts/score/run_wer.py`); §3 |
| 3 | Instrument ceilings: the items spelled out and read by a preset voice; SNuC's human-read codes | `scripts/prep/build_entity_ceiling.py` (`--source spelled` / `snuc`); §4 |
| 3b | Letter-level errors: which characters of a code are lost, on human speech vs each system | `utils/entity_match.char_errors`; §5 |
| 4 | Partial credit: edit rate of the best-aligned canonical reading (0 = recovered, 1 = absent) | `utils/entity_match.edit_rate`, `#EDIT_RATE`; §2 |
| 5 | Reliability: pass@1 / pass@k / pass^k over k generations, item bootstrap | `utils/entity_stats.py`; §6 |
| 6 | Keep the reference-condition cross (clean, tel, opus, gsm, short) | unchanged |

`slurm/entity_protocol_job.sh` is the GPU side of steps 2, 3 and 5. Cohere Transcribe is
served by the main `.venv`'s vLLM (0.25.1 registers it natively) and transcribed by
`scripts/score/run_wer.py` exactly as Qwen3-ASR is, batched by the server like Qwen3-ASR; its
download is gated and must be in the HF cache.

The Qwen3-ASR grade reads the WER scorer's transcripts of the same leaf
(`wav_res_ref_text.wer.raw`) when they cover every item, name the same model and failed
only on runaway generations; otherwise it runs its own pass (`score_entity_match.py`
`wer_transcripts`). Two passes of one recogniser over the same audio differ in 3.6 %
of transcripts (vLLM batching is not bit-reproducible) and in 0.25 % of entity grades,
195 up and 202 down over 161,594 `entityx` items, so a second pass adds a draw, not
accuracy.

**Not done: an audio-judge audit.** A second grader that listens (an audio LLM against
a per-category rulebook, as Async and EVA-Bench do) is what would see grouping, pacing
and naturalness, which no ASR transcript carries. It was left out on purpose; the
numbers here say nothing about how a phone number is *phrased*.

## What the instrument can and cannot see

- **Recogniser limits are bounded, not removed.** §4 has two ceilings. The *spelled*
  one is the rate the recogniser scores when the TTS has no reading decision left (digits
  as words, letters as NATO words, money/date/address as words), read by one preset voice
  (Kokoro `af_heart`). The *human* one is SNuC: 51 British-English speakers reading
  alphanumeric codes as letter names and digits (11 362 recordings, kept only where every
  human transcription says the speaker read the prompt). A category whose ceiling is
  below 95 % is recogniser-limited and a system's rate there is not headroom.
- **Letter names are bounded by human speech, not by the spelled ceiling.** NATO words
  are acoustically distinct, so the spelled ceiling says nothing about B/D/P/T/V. §5
  aligns every `characters` transcript to its gold and charges each lost character; the
  same recogniser and matcher grade SNuC's human speech, so a system's letter error rate
  above the human one is what its articulation or reading adds. The human side is
  British and reads bare codes; the systems read codes in a carrier sentence.
- **Two recognisers disagreeing marks an item measurement-limited.** §3 lists the
  items one recogniser passed and the other failed. Where κ is low the number depends on
  who graded it; read it against that recogniser's ceiling.
- **Repeated draws.** zonos2 re-draws by seed (draw k uses seed k−1); the vLLM-Omni
  systems are unseeded server sampling (as published), so re-calling them *is* an
  independent draw. Kokoro is deterministic. pass^k uses the published leaf as
  draw 1 plus `results/_draws/run<N>` (N ≥ 2).

## The second recogniser: Cohere Transcribe (2026-10-30)

A second recogniser is only useful if it can recover entities a TTS read correctly; where
it cannot, every disagreement with Qwen3-ASR is its own error. Candidates were screened
against both ceilings (§4):

| Recogniser | spelled ceiling | SNuC human codes (random letter pairs) | Main loss |
|---|--:|--:|---|
| Qwen3-ASR (headline) | 100 % | 96.9 % | — |
| **Cohere Transcribe 03-2026** (2 B) | 96.7 % | 96.1 % | run-together NATO words; one inverse-normalisation slip ("4930 5") |
| Whisper-large-v3 | 89.2 % | not run | drops or mishears area codes ("…" → "404-5262") |
| Granite Speech 5.0 TurboCTC NC (470 M) | 91.7 % | 58.1 % | drops spoken zeros ("ac 1694" for AC01694) |
| Granite Speech 5.0 2B | 76.7 % | 75.5 % | drops digits, often one of a doubled pair ("1186" for 11886) |

Cohere Transcribe is the only one that clears both ceilings, and it loses letters and
digits of human-read codes at Qwen3-ASR's rate (§5: confusable letters 1.1 % for both,
digits 0.4 % vs 0.3 %). On system audio its disagreements with Qwen3-ASR run both ways
(§3: per leaf, 0–7 items only Qwen passed and 0–8 only Cohere passed, raw agreement
88–99 %), which is what a second instrument should show; the rejected candidates'
disagreements ran almost one way, their own failures. Cohere is Apache-2.0 (gated
download). Whisper and the Granite models were removed from the harness.

## Matcher v2 (2026-10-29)

Building the ceiling exposed the matcher rejecting correct readings. The recogniser
writes numbers as words ("March fifth, two thousand four", "four thousand nine hundred
thirty-five Main Avenue"); v1 reduced a transcript to canonical digit/letter strings, and
the canonical digits of "four thousand nine hundred thirty-five" are not positional. A
correct date or address failed. v2 adds a spoken-number value compare for `date` and
`address` (`number_runs`, `date_value_match`, `address_value_match`): the number runs of
the transcript are read as values and the gold's day, year or street number must be among
them, next to the month or street name. It turns misses into hits and nothing else — a
reading wrong in any one component (month, day, year, street number, street name) still
fails (`tests/test_entity_protocol.py`).

Every published leaf was regraded from its kept transcripts (no ASR); the v1 grade is kept
as `entity_match.matcher_v1.txt`. Published rates rose between 3 and 15 points
(`RESULTS_ENTITY.md` §7), unevenly by system: zonos2 reads addresses and dates as full
cardinals and was penalised most. **Compare entity rates only within a matcher version.**

## Matcher v3 (2026-10-30)

Grading SNuC's human codes and the candidate recognisers' transcripts exposed two more ways the matcher
rejected correct readings:

- **Spoken separators.** The written gold drops separators ("CAT2563774458-A" →
  `CAT2563774458A`) but the canonicalizer keeps a *spoken* one ("… dash A" → `…-A`), so a
  code read with its separator could never match: 1 041 correctly read SNuC part numbers
  were rejected. v3 drops "-" and "/" from the transcript side too.
- **Dotted tokens.** The canonicalizer drops a token with a period whole: "K.G. two four"
  → `24`, "415.555.1212" → nothing. v3 turns the period into a space after a single
  letter, and between digits everywhere but `money` (where it is the decimal point the
  value compare reads).

On the published leaves v3 moved one Qwen3-ASR grade (qwen3-1.7b `gsm`, a code written
"T.N.X.B.3P").

## Matcher v4 (2026-11-01)

v2 and v3 fixed correct readings the grader rejected. Building the `entityx` validator
exposed the opposite fault: wrong readings it accepted.

- **A gold inside a longer number.** The string compare was a bare substring test, so a
  transcript that extends the gold passed: "6048762" for 604876, "nine thousand four
  hundred ninety dollars and twenty three cents" for $9490.20. v4 only places a gold that
  begins or ends with a digit at the edge of a digit run (`_cuts`, `_contains`); edit rate
  and letter errors use the same cut, so an extra digit costs one edit.
- **Digits strung across readings.** The bare-digit form was the digits of every canonical
  reading joined together, which made runs no reading has. v4 takes each reading's digits.
- **"twenty eighth" read as 20.** `utils.spans` offers a split reading of a tens-ordinal
  ("thirty one" is 31 or 30-1) and dropped the ordinal from it, so "December twenty
  eighth" also passed December 20. The split reading is now 20-8.

| | v3 | v4 |
|---|---|---|
| a one-symbol-wrong value spelled out passes: money / date / address (20,000 draws each) | 0.41 / 0.81 / 0.03 % | 0 / 0 / 0 |
| a correct value, written or spelled out, fails (20,000 draws per category) | 0 | 0 |
| graded items that changed, of 26,389 passes | — | 46 passes → misses, 0 misses → passes |

The 46 are 31 published grades (16 Qwen3-ASR, 15 Cohere), 12 in the repeated draws and
3 SNuC human transcripts that hold an extra digit ("… one double seven O zero" for
…1770). All but one are wrong readings: extra digits ("five nine three two two" for
5932), amounts read across the decimal point ("four hundred twenty-three one dollars and
sixteen six one" for $4231.16), hallucinated tails. The one arguable case, "October twenty
first, nineteen ninety five. First, nineteen ninety five.", is a correct date followed by a
repeated fragment. Qwen3-ASR headlines fall by up to 3.3 points (qwen3-0.6b `tel`);
kokoro and zonos2 do not move (`RESULTS_ENTITY.md` §7, which keeps the v1 and v3 grades
of every leaf as `entity_match.matcher_v<N>.txt`). The carrier validator probes the wrong
value spelled out again; all 11,987 frozen carriers still pass.

## `entityx`: 1,500 items per category (2026-10-30)

`entity` has 20 items per category, so a category rate is known to about ±17 points.
`entityx` (`data/entityx_<ref>/en`, uttids `entityx_en_NNNN`) is the same task and the
same grader at 1,500 per category, 9,000 per set:

| n | 95 % half-width at 80 % |
|---|---|
| 20 (`entity`, one category) | ±17 |
| 120 (`entity`, one cell) | ±7 |
| 1,500 (`entityx`, one category) | ±2.0 |
| 9,000 (`entityx`, one cell) | ±0.8 |

It is a separate family, not `entity --n 9000`: `entity`'s items are published, and
`utils.entity_items.make_items` draws every category from one random stream, so a larger
`--n` would change every published item.

**Carriers are authored, not templated.** Each item has its own carrier sentence.
Thirty independent author subagents (five per category) each wrote 350–455 sentences
with one `{}` slot for their category, over six of thirty service domains (banking,
pharmacy, parcel delivery, …; dealt per category by a seeded shuffle). No author ever
saw or chose a value. A sentence is admitted only by
`utils.entity_carriers.check_carrier`, which the authors ran on their own drafts:

- shape: one isolated slot, ASCII letters and `,.;:!?'-`, 4–30 words, a sentence end, no
  abbreviation with a period;
- nothing the grader could hear as part of the entity: no number word, ordinal ("first",
  "second"), "oh"/"zero" or multiplier ("double"), checked by running the grader's own
  canonicalizer over the carrier; no currency word in `money`, no month name in `date`
  (including "may", "march"), no unit or zip in `address`;
- four probes: the sentence holding a drawn entity, written and spelled out, passes
  `matches`; holding a one-symbol-wrong entity, written or spelled out, it fails.

`python -m utils.entity_carriers freeze` deduplicates within each category (case and
punctuation aside) into `assets/entity/entityx_carriers.jsonl`, each record keeping its
author batch (`author`, e.g. `money_3`) and domain:

| category | admitted | slot not sentence-final | median words (carrier) |
|---|---|---|---|
| digits | 2,007 | 78 % | 11 |
| telephone | 1,930 | 69 % | 12 |
| characters | 1,989 | 79 % | 11 |
| money | 2,021 | 80 % | 12 |
| date | 2,086 | 67 % | 12 |
| address | 1,954 | 69 % | 10 |

The most repeated opening over all 11,987 is "just to confirm" (117).

**Values are drawn by the builder** (`utils.entity_carriers.draw_entity`) from a seeded
stream per category, separate from the stream that picks the carriers, so a carrier
never chose its value: digits 5/6/8 digits; telephone `(NXX) NXX-XXXX`; characters 6/8/10
symbols, 60 % from the confusable letters; money `$1.00`–`$9999.99`; date any month, a
valid day, 1990–2030; address 1–9999 on 39 street names × 6 street types. Per category
a seeded shuffle takes 1,500 carriers; items alternate over the categories as in
`entity`, so any prefix is balanced. The set is larger than the 1,279 FLEURS-R prompts,
so `pick_prompts_cycled` deals them in seeded cycles: every prompt is used 7 or 8 times.
A prompt's degraded realizations are identical bytes, so the builder realizes it once
per set and hard-links the other items to it (`shared_with` in the realization record).

Scoring is the `entity` path (`set_score_job.sh` `wer+entity`: the ASR pass alone, no similarity or MOS). It is not in
the cross's default set list: name `entityx_<ref>` in `CROSS_SETS`. One `entityx` cell
is 75 times the generation of an `entity` cell.

## Known limits of the grade

- **Policy: a telephone number read as cardinals is wrong.** "eight hundred thirty-five,
  three hundred three fifty-two fifty-eight" for (835) 303-5258 is graded a miss
  (edit rate ≈ 0.1, so §2 shows it as a near-miss, not an absent entity). Async's linguists
  accepted "two hundred twelve" for area code 212; this benchmark expects digit-by-digit,
  matching the AssemblyAI guide. Change it in `entity_match.py`, bump `MATCHER_VERSION`.
- **Abbreviations are not accepted** ("Rd", "Ave"): the street words must match, so a
  recogniser that writes the name and type as one word ("6,900 Birchway" for 6900 Birch
  Way) is graded a miss: 2 of zonos2's 1,500 `entityx` addresses.
- **Edit rate is conservative for date and address** read as number words: the canonical
  digits are not positional, so a near-miss reads further from the gold than it is. For
  those categories use the match bit.
- **A correct reading followed by a repeated fragment can fail.** "October twenty first,
  nineteen ninety five. First, nineteen ninety five." is a miss: the repeat runs into the
  date's digits, and v4 no longer lets a gold sit inside a longer number. One published
  item.
- **Per category n = 20** in `entity`. The interval at 80 % is about ±17 points. Read the
  pattern across systems, not one cell; `entityx` (1,500) is the set for category rates.
- English only.

## References

- AssemblyAI, [How to evaluate TTS for voice agents](https://www.assemblyai.com/blog/how-to-evaluate-tts-voice-agents) (2026-10-21).
- Async, [TTS Pronunciation Benchmark](https://huggingface.co/blog/async-vocie-ai/tts-normalization-benchmark) (2026-04-23).
- Gradium, [TTS WER Benchmark 2026](https://gradium.ai/content/tts-wer-benchmark-2026) and its [500-sentence hard-case set](https://huggingface.co/datasets/gradium/tts-eval-customer-support-202608).
- Bogavelli et al., [EVA-Bench](https://arxiv.org/abs/2605.13841): Speech Fidelity, pass@k / pass^k.
- [handset-bench](https://github.com/mahimailabs/handset-bench): scoring rules for digit runs under a telephone line.
- Sproat & Jaitly, [RNN Approaches to Text Normalization: A Challenge](https://arxiv.org/abs/1611.00068); Zhang et al., [Neural Models of Text Normalization for Speech Applications](https://aclanthology.org/J19-2004/) — the text-normalisation side (not audio), source of the "unrecoverable error" framing.
- Barker et al., [SNuC: The Sheffield Numbers Spoken Language Corpus](https://aclanthology.org/2022.lrec-1.212/) (LREC 2022); data [v3, CC-BY-NC-4.0](https://doi.org/10.15131/shef.data.19673772.v3) — the human ceiling.
- Cohere Labs, [Cohere Transcribe 03-2026](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) (Apache-2.0, gated) — the second recogniser.
