# ZTTS3-Eval

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](pyproject.toml)

ZTTS3-Eval is a multilingual, in-the-wild benchmark for zero-shot (voice-cloning)
speech synthesis. It is the successor of [ZTTS2-Eval](https://github.com/Zyphra/ZTTS2-Eval),
whose layout, scoring contract and prosody layer it keeps, with new data, new
scorers and a stress test of reading and prompt robustness.

It pairs a controlled **Clean set** (FLEURS-R read speech, 48 languages, 67,693
items) with an **In-The-Wild set** (YODAS3 YouTube speech, 48 languages, 58,082
items, each with a held-out real recording of the target sentence by the prompt
speaker), then scores generated speech for content accuracy (omniASR-7B, Qwen3-ASR,
fluid-speech-pro or Whisper-large-v3, routed per language), speaker similarity (MECT-B2; on the
In-The-Wild set against the held-out recording), audio quality (SOTA-MOS), and
distributional prosody (characters/s, rhythm, pitch range, paired prosody, MPM
span). Every score is stamped with the benchmark version (`BENCHMARK_VERSION`,
currently `1`) and with the pinned scorer revisions it was computed with
([`utils/benchmark.py`](utils/benchmark.py)).

On top of the two sets, the **condition cross** asks one question per table.
**Reading**: does the system say the text right — numbers and written forms in
nine languages (`nsw`), alphanumeric entities (`entityx`), ambiguous semiotic
tokens (`norm`, `normcase`), heteronym minimal pairs (`homograph`), names, long
passages, whole speeches and Japanese kanji readings — from clean prompts, three
draws per item where the system samples, so pass@1, pass@k and pass^k are
reported. **Prompt robustness**: does the voice and the emotion survive what the
model hears — In-The-Wild (YODAS3) sentences (`vbsent`) and ESD acted emotion
(`emotionx`) through G.711, GSM, a 3-s cut, a measured room or a prompt in another
language — each condition a per-item paired contrast against clean. A fixed
roster (`assets/roster.json`) runs the whole grid; failures count as wrong and are
shown as a `fail %` column. The tables are in
[RESULTS_CONDITIONS.md](RESULTS_CONDITIONS.md); how the sets are built, how to run
the cross and what it found are under
[Condition cross](#condition-cross-reference-condition), and
[`explorer/README.md`](explorer/README.md) covers the listening room and the
condition-effects page.

What sets it apart:

* **Breadth and depth** — 48 Clean + 48 In-The-Wild languages (56 distinct); 253–2,089
  items per Clean language and up to 1,500 per In-The-Wild language; a
  quality-stratified in-the-wild set with a real held-out recording for every item.
* **Scoring that holds at that breadth** — per-language ASR routing across four
  recognisers, untranscribable outputs counted as errors, ground-truth floors and
  confidence intervals, measured scorer-bias controls, pinned scorer revisions and
  version-stamped scores.
* **Reading and prompt robustness as their own questions** — twelve text families
  crossed with six reference conditions, graded by family-specific metrics
  (value, entity, span, pronunciation, emotion accuracy) rather than WER alone.
* **Cheap to iterate** — coreset panels estimate full-set scores with an order of
  magnitude fewer generations.

Per-language metrics, Clean- and In-The-Wild-set numbers and the
distributional-prosody readouts are in [RESULTS_CURRENT.md](RESULTS_CURRENT.md) —
per-system conditioning class and sampling config are in its "§1b. Conditioning"
table; the per-language heatmaps live in [`assets/plots/`](assets/plots/) and the
interactive explorer (below).

How ZTTS3 relates to other benchmarks: [Why ZTTS3](#why-ztts3); what changed since
ZTTS2-Eval: [What's new](#whats-new-since-ztts2-eval).

## Why ZTTS3

Zero-shot TTS results are mostly reported on English and Chinese read speech: the
LibriSpeech test-clean protocol ([VALL-E](https://arxiv.org/abs/2301.02111),
[F5-TTS](https://arxiv.org/abs/2410.06885)) and
[Seed-TTS-Eval](https://github.com/BytedanceSpeech/seed-tts-eval)
([Seed-TTS](https://arxiv.org/abs/2406.02430)). The multilingual sets are small
and read-speech-heavy: CV3-Eval ([CosyVoice 3](https://arxiv.org/abs/2505.17589);
9 languages × 500 prompts) and the
[MiniMax-Speech](https://arxiv.org/abs/2505.07916) multilingual set
([24 languages](https://huggingface.co/datasets/MiniMaxAI/TTS-Multilingual-Test-Set),
100 sentences and two Common Voice speakers each).
[TTSDS2](https://arxiv.org/abs/2506.19441) is the distributional,
listener-validated exception. ZTTS3-Eval targets five gaps:

1. **Clean read speech no longer separates systems.** Cloning models bunch
   together on it. ZTTS3 pairs it with a quality-stratified In-The-Wild set in 48
   languages whose every item carries a real recording of the target sentence by
   the prompt speaker.
2. **Error metrics are tail-driven.** A handful of catastrophic generations
   dominate WER. ZTTS3 uses up to 1,500 prompts per language and scores
   untranscribable outputs as maximum error.
3. **One ASR cannot score 48 languages.** Auto-detect misidentifies languages
   across scripts, some languages have no strong recogniser in a single model
   family, and a scorer can favor its own model family. ZTTS3 routes ASR per
   language across Whisper-large-v3, Qwen3-ASR, fluid-speech-pro and omniASR-7B; on the ZTTS2-Eval
   35-language Clean set, routing more than halved the ground-truth WER
   ([asr_whisper_vs_qwen.md](docs/asr_whisper_vs_qwen.md)), and a scorer-swap
   control checks scorer bias ([controls_2026-08.md](docs/controls_2026-08.md)).
4. **MOS predictors and LLM judges are not ground truth.** They are unreliable on
   clean pairs and on linguistically structured errors
   ([RefFreeLimits](https://arxiv.org/abs/2609.13150),
   [BeyondNaturalness](https://arxiv.org/abs/2608.09930)). ZTTS3 keeps SOTA-MOS as
   a quality readout and measures prosody as distances to real speech with
   split-half floors.
5. **WER cannot see a misread number, entity or heteronym.** A correct "one hundred
   dollars" counts as an error against `$100`, and both readings of a heteronym are
   spelled the same. The condition cross grades reading with family-specific
   metrics and measures prompt robustness as paired contrasts.

|Benchmark|Languages|Prompt audio|Size|Scorers (ASR · speaker · quality)|Distribution / prosody|Reliability reporting|
|---|---|---|---|---|---|---|
|LibriSpeech test-clean (VALL-E, F5-TTS)|en|read audiobooks|LibriSpeech-PC subset: 1,127|HuBERT-L CTC (VALL-E) · WavLM-TDNN · —|—|—|
|Seed-TTS-Eval|en, zh|Common Voice, DiDiSpeech-2|1,000 en + 2,000 zh (+ zh hard)|Whisper-large-v3 / Paraformer-zh · WavLM-large SV · —|—|—|
|CV3-Eval|9|Common Voice, FLEURS, EmoBox, web-crawled|500 per language (+ hard, cross-lingual, emotion)|Whisper-large-v3 / Paraformer · ERes2Net · DNSMOS|emotion accuracy|—|
|MiniMax multilingual|24|Common Voice, 2 speakers per language|100 sentences per language|WER · SIM|—|—|
|TTSDS2|14|clean, noisy, in-the-wild, children's|20 systems, 11,000+ listener ratings|distribution factors|factor-wise distances to real speech|correlation with listeners|
|ZTTS2-Eval|35 clean / 20 wild|FLEURS-R / VoxBlink2 in 5 quality bins|57,366 + 17,155|Qwen3-ASR or Whisper-large-v3 · ReDimNet2 · MSR-UTMOS|char/s distance, mHuBERT rhythm, pitch range, MPM span (Clean only); paired prosody (ITW)|GT and split-half floors, failed outputs = max error, bootstrap CIs, scorer controls, version-stamped|
|**ZTTS3-Eval**|**48 clean / 48 wild**|**FLEURS-R / YODAS3 in 5 quality bins**|**67,693 + 58,082, plus the condition cross**|**omniASR-7B, Qwen3-ASR, fluid-speech-pro or Whisper-large-v3, routed per language · MECT-B2 · SOTA-MOS**|**char/s distance, mHuBERT rhythm, register-normalized pitch range, MPM span (Clean only); per-utterance paired prosody vs the real recording (ITW)**|**GT and split-half floors, failed outputs = max error, bootstrap CIs, scorer controls, pass@k / pass^k, version-stamped, pinned scorers**|

## What's new since ZTTS2-Eval

ZTTS3-Eval builds on [ZTTS2-Eval](https://github.com/Zyphra/ZTTS2-Eval), the benchmark introduced
alongside ZONOS3 Mini.

|Area|ZTTS2-Eval|ZTTS3-Eval|Details|
|---|---|---|---|
|Clean set|35 languages, 57,366 items|48 languages (+ yue bn ur ta te mr sw sr sl lt lv et mk), 67,693 items; the nine omniASR-scored Clean languages are built from FLEURS-R dev+test only|[Data](#data)|
|In-the-wild set|VoxBlink2, 20 languages, 17,155 items; held-out recording from another video of the speaker|YODAS3, 48 languages (8 with no Clean data: am gu kn ml ne pa si uz), 58,082 items; held-out recording from another segment of the prompt's own video|[Data](#data)|
|ASR|Qwen3-ASR for zh ko th vi hi fa; Whisper-large-v3 elsewhere|omniASR-7B (`omniASR_LLM_Unlimited_7B_v2`) for am bn et gu kn lt lv ml mr ne pa si sl sw ta te uz; Qwen3-ASR for zh ko th vi hi fa yue; fluid-speech-pro for en; Whisper-large-v3 elsewhere; routing enforced, revisions pinned|[ASR comparison](docs/asr_whisper_vs_qwen.md)|
|Speaker similarity|ReDimNet2-B6 (`vb2+vox2_v0`)|MECT-B2 (AntSpeaker `mect_b2_vb2.pt`)|[Metrics](#metrics)|
|Audio quality|MSR-UTMOS|SOTA-MOS (AudioMOS 2025 Track 3 system, bandwidth-aware)|[Metrics](#metrics)|
|Text prep|CER for zh ja ko th; orthographic fold for ar fa he|+ yue scored as CER; + sr ur folded; digits expanded with num2words on both sides as before|[edit nature](docs/edit_nature.md)|
|Reading and prompt robustness|—|condition cross: twelve text families × reference conditions `clean tel gsm short room xling`, fixed roster, up to three draws per item, family-specific grades|[Condition cross](#condition-cross-reference-condition)|
|Prosody|prosody v1|prosody v1 unchanged (char/s, rhythm, pitch range, MPM span on Clean); paired prosody against the YODAS3 held-out recordings|[rhythm](docs/rhythm.md), [pitch range](docs/pitch_range.md)|
|Near-duplicates|filter introduced (22 Clean, 164 In-The-Wild items)|same filter: 29 Clean items removed; the YODAS3 builder skips such pairs, so none on the In-The-Wild set|[Data](#data)|
|Version stamps|`BENCHMARK_VERSION` 1 with ReDimNet2 / MSR-UTMOS stamps|`BENCHMARK_VERSION` 1 with the ZTTS3 scorer stamps (`ASR`, `#EMBEDDER`, `SOTA_MOS`); files stamped by ZTTS2-Eval scorers are stale here|[Evaluation](#evaluation)|
|Coreset|Clean and VoxBlink2 panels|Clean panels kept (35 languages, frozen); In-The-Wild panels selected from YODAS3 runs|[Coreset](#coreset-panels--the-same-numbers-for-110th-the-compute)|

ZTTS2-Eval and ZTTS3-Eval scores are not comparable — prompts, languages, the
In-The-Wild corpus and its speaker-similarity reference, the ASR routing, the
speaker embedder and the MOS predictor all changed; compare systems within one
release.

## Data

> **Licensing:** the code is Apache-2.0, but the data carries its own terms — the
> FLEURS-R set is CC-BY-4.0 and the YODAS3 set is CC-BY-3.0; several condition-set
> sources (ESD, MELD, CoT-TTS, EARS, the nonverbal clips) are non-commercial and never
> committed. See [DATA_LICENSE.md](DATA_LICENSE.md) before using the data.

The explorer shows the core tasks, the voice, prosody and pronunciation detail, the
reading and item-bank families, and the frequency, likelihood and scaling readouts.

We release two evaluation sets:

* **Clean set (FLEURS-R)** — 48 languages, drawn from
  [FLEURS-R](https://huggingface.co/datasets/google/fleurs-r), a restored version
  of the original FLEURS dataset. The original 9 (en, zh, de, es, fr, it, ja, ko,
  ru) plus a higher-resource tier (pt, ar, hi, tr, pl, id, th, fil, nl, vi, cs,
  sv, da, fi, el, hu, ro, uk, nb, he, bg, hr, sk, ca, ms, fa), and a 2026-11 tier
  (yue, bn, ur, ta, te, mr, sw, sr, sl, lt, lv, et, mk). Each language is
  sampled to the maximum its FLEURS-R train+test pool allows with prompt and
  target kept disjoint (1,015–2,089 utterances per language). The exception is
  the nine Clean languages scored with omniASR (bn, mr, te, ta, sw, et, lt, lv,
  sl): omniASR was trained on FLEURS train, so they are built from the held-out
  dev+test pool only (253–718 utterances each). The set totals 67,693 utterances
  and lives at `data/clean/<lang>/`. The prompt is a duration-filtered clip; the
  target is the *text* of a random other utterance of the same language — FLEURS-R
  metadata carries no speaker IDs, so no speaker or session pairing is implied.
* **In-The-Wild set (YODAS3)** — built from
  [`espnet/yodas3`](https://huggingface.co/datasets/espnet/yodas3) (YouTube,
  CC-BY-3.0): the 48 languages with the most transcribed hours (minus jv and km, too
  few usable items, replaced by ne and zh): en es hi fr pt ar ru id de it ja vi pl
  ko tr ro pa bn th nl el te uk ta cs mr fil fa he ml kn hu sw bg fi sv sk gu nb lt
  uz am da si ms lv ne zh. It adds am gu kn ml ne pa si uz to the benchmark (no Clean
  data). Each item is a caption-aligned prompt clip, the caption text of another
  segment of the same video as the target, and that segment's real recording as the
  held-out reference: non-overlapping, at least 1 s apart, speaker-verified
  (ReDimNet2 cosine ≥ 0.60 at build time), language-checked (MMS-LID) and kept only
  when a strong ASR agrees with both captions (CER ≤ 0.15). One item per video, up to
  1,500 per language, prompts stratified over 5 prompt-MOS bins (the released build
  binned on MSR-UTMOS in [1, 4); `scripts/prep/prepare_yodas3.py` now bins on
  SOTA-MOS): 32 languages fill 1,500; the rest take what passes (down to am 135, ne
  145, uz 188 — 58,082 items in total). It lives at `data/in-the-wild/<lang>/` (the
  standard layout plus `target_wav.scp` / `target_wav/` and
  `target_provenance.json`); the per-item provenance (video, segment times, gate
  scores) is `data/in-the-wild/_selection/manifest.tsv`. The large per-language N is
  deliberate: TTS error metrics are tail-driven — dominated by rare catastrophic
  generations — so more samples give a materially more stable estimate. The held-out
  recording comes from the prompt's own video, so its speaker similarity is a
  same-session ceiling, **not comparable** with ZTTS2-Eval's cross-video one.

**Near-duplicate filter.** Items whose prompt transcript and target text are the
same sentence (equal after case/punctuation folding, or ≥ 0.8 `difflib` ratio;
`utils/text_norm.near_duplicate`) are removed, because a system can score well on
them by repeating its prompt: 29 Clean items. The YODAS3 builder skips such pairs
when it pairs segments, so the In-The-Wild set has none. They are listed in
[`data/near_duplicates_removed.json`](data/near_duplicates_removed.json);
`python scripts/prep/drop_near_duplicates.py` re-applies the filter idempotently
(`--dry-run` prints the counts and writes nothing).

Each language directory uses the layout the scoring pipeline expects:

```
text            # "<uttid> <target_text>"      (what the TTS model synthesizes)
prompt_text     # "<uttid> <reference_text>"
prompt_wav.scp  # "<uttid> <path_to_prompt.wav>"
waveform/       # prompt_audio_<N>.wav          (reference speaker prompts)
target_wav.scp  # In-The-Wild only: "<uttid> <path_to_real_target.wav>"
target_wav/     # In-The-Wild only: <uttid>.wav (held-out real recording of the same speaker)
```

**What is in git.** The `data/` metadata of both sets is tracked (`text`,
`prompt_text`, `prompt_wav.scp`, the In-The-Wild `target_wav.scp` /
`target_provenance.json` and `_selection/manifest.tsv`,
`data/near_duplicates_removed.json`). The audio is not: the Clean prompt wavs
(`data/clean/<lang>/waveform/`, ~23 GB) are rebuilt byte for byte by
`scripts/prep/prepare_fleurs_r.py` (see [Data preparation](#data-preparation)), and the
YODAS3 clips (`data/in-the-wild/*/waveform/` and `target_wav/`, ~58k each) by
`scripts/prep/prepare_yodas3.py` from the pinned `espnet/yodas3` revision (see
[YODAS3 set](#yodas3-set)). The condition-cross sets (`data/<family>_<refcond>/`)
are not committed either; `scripts/prep/build_eval_sets.py --all` rebuilds them
deterministically.

The coreset panels `clean_{mini,delta}/` and `in-the-wild_{mini,delta}/` are task
directories of the same layout: `panel.json` holds the item
weights and the panel's `source_task` / `selector`, their `waveform/` entries point
into the full-set trees, and an In-The-Wild panel's `target_wav.scp` lists its
subset of the full set's `target_wav/` files.

* **Condition sets (derived)** — the same layout, built by
  `scripts/prep/build_eval_sets.py`. Each family sits on the part of the cross that
  measures something: the prompt condition moved reading metrics only within
  noise, so the **reading families are built `clean` only**, and the
  **prompt-robustness families get every condition**. The cross holds twelve
  families — two prompt-robustness, ten reading — and seven item-bank families
  (one prompt-robustness, six reading), plus `entity` (the
  instrument-validation set), `nonverbal` and the archived dialogue families,
  which are built but not run by default.

  *Prompt robustness* — `clean`, `tel` (G.711 µ-law at 8 kHz), `gsm` (GSM
  06.10), `short` (the first 3 s of the prompt), `room` (a measured room
  impulse response from OpenSLR 28 plus noise recorded in that room, 10–20 dB
  SNR, one seeded draw per item; `scripts/prep/acquire_rirs_noises.py` fetches the
  corpus) and `xling` (a clean prompt in another language: zh for en, en for
  every other language):
  - `vbsent` — In-The-Wild (YODAS3) sentences with their own prompts, en zh de es
    fr it ja ko ru, `min(500, pool)` items per language (500 each). The speaker
    reference (`spk_ref_wav.scp`) is the item's held-out YODAS3 recording — the
    prompt speaker reading the target text in a distinct segment of the same
    video — so the cross-recording (`xrec`) similarity is a same-session measure,
    and the as-heard − clean-ref gap measures channel copying. Under `xling` the
    reference follows the prompt's speaker.
  - `emotionx` — ESD acted angry / happy / sad prompts (500 each, en and zh,
    1,500 per language), the target text another ESD sentence of the language,
    never the prompt's own. ESD is non-commercial: built locally, never
    committed (`ESD_META`, `ESD_AUDIO` locate the VoxBox copy).

  *Reading* (`clean` only):
  - `nsw` — numbers and written forms in en zh de es fr it ja ko ru: twelve
    classes (digits, characters, telephone, money, date, address, cardinal,
    ordinal, decimal, percent, time, measure) × 125, each value drawn by
    `utils/nsw_items.py` in the language's own written format and put in an
    authored carrier sentence (`assets/nsw/carriers_<lang>.jsonl`, admitted by
    `utils/nsw_carriers.py`); graded on the value by `utils/nsw_value.py`
    (en: `utils/norm_eval`, value and written form) — independent of NeMo.
  - `entityx` — alphanumeric entities at scale: 1,500 items per category, 9,000
    in all, every item its own authored carrier sentence
    (`assets/entity/entityx_carriers.jsonl`), the value drawn by the builder.
    `entity` (120 items) stays as the instrument-validation set behind
    `RESULTS_ENTITY.md`; it is not in the cross.
  - `norm` (120 EngConf sentences with ambiguous semiotic tokens; frozen) and
    `normcase` (4 reported reading failures as regression cases).
  - `homograph` — minimal pairs: two consecutive items, one word in two
    readings (`pair_id`). en 750 pairs from Wikipedia Homograph Data, zh 750
    pairs over 51 CPP words whose two readings the exemplar bank can grade, ja
    604 pairs (1,208 items) over 86 words from Beam-JA-Yomi / ja-tts-g2p-bench,
    Wiktionary, human-labelled modern text and agreed Aozora sentences (132 pairs
    until 2026-12-12; at most 30 pairs per word; docs §11.10).
  - `names` — 1,500 person (1,125) and place (375) names of ≥ 30 origins from
    `vendor/names/names_inventory_v1.jsonl`, each in an authored English
    carrier (`assets/names/carriers.jsonl`, `utils/name_carriers.py`). Graded
    on the 394 names that have an authored reading the grader can hear
    (`assets/names/readings_en.jsonl`; the item's `pron` field): a forced choice on
    one token of the name between its accepted readings and the likely misreading
    (`score_irregular.py --out-name namepron --contract pron`; docs §11.9).
  - `longform` (passages of ~16–25 s of speech in nine languages), `oration`
    (40 whole-sentence windows of ~4–6 min inside one public-domain speech,
    eight languages), `joyo` (the [Joyo Kanji Yomi
    Benchmark](https://github.com/sbintuitions/Joyo-Kanji-Yomi-Benchmark),
    13,095 items, ja), `emotion` (CV3-Eval's `emotion_zeroshot`, 150 items per
    language, en zh, kept for comparability).
  - `nonverbal` — tagged laughs, sighs and cries (en 207, zh 80 items); run on
    the drama3 systems and graded by NVMOS against the human recordings.
  - Archived, not in the cross: `dialogue`, `multidialog` and their analysis
    samples (`docs/dialogue_tone_following.md`); their clean sets and locked
    scripts stay reproducible.
  - `cottts` — 400 en CoT-TTS lines, part of the archived dialogue study.
  - `dialogueroll` / `multidialogroll` — 2,000 / 585 items, analysis samples of
    the archived dialogue study.

  *Item-bank families* (items authored in `scripts/prep/suite_family_items.py`, prompts
  from FLEURS-R except `stylechan`; `clean` only except `stylechan`; scored by
  `scripts/score/score_<family>.py`):
  - `irregular` — 261 English exception words, each in a carrier sentence with a
    rule-regularized foil pronunciation (IPA) and a training-frequency band; graded
    by a PhoneticXeus CTC forced choice between the established and the regularized
    reading (`utils/pron.py` `PronScorer.decide_sense`). The established reading is a
    set of accepted dictionary variants (2026-12-07: dilettante also /dɪlətɑnt/,
    croissant also /kɹəsɑnt/; `IRREGULAR_VARIANTS`): an item passes when its best
    accepted reading beats the foil. `mauve` stays in the set but is not graded: its
    spelling-rule foil /mɔv/ is itself a dictionary reading, so no misreading is left to
    contrast. Most leaves of every system had failed these three items, each with one
    consistent realisation of the variant (margins −1.8 to −9.9). `cello` is not graded
    either (2026-12-08, `IRREGULAR_UNGRADED`): every system lost it by about 1.5 to the
    foil /sɛloʊ/ while the recognizer's free transcription of the word was tʰʃɛloʊ in all
    12 leaves, so the choice graded the recognizer's /t͡ʃ/, not the reading. Since
    2026-12-12 another 53 words are not graded: a known-answer check (Kokoro saying each
    word with its canonical and with its foil reading) could not show that the grader
    tells their two readings apart (knight, thumb, wreck ...; docs §11.3). 206 graded
    items.
  - `pseudoword` — 120 regular control words and 120 two-syllable nonce words unseen
    in the training subsample; a span passes at phone error rate ≤ 0.25 with no flag
    and, since 2026-12-13, only if it fits its accepted reading better than every
    clearly different reading one phone away (`assets/gop/span_rule_en.json`; docs §11.12).
    That rule also rejects some correct words: Kokoro saying the invented words right
    passes 86.7%, so the scores are read against that ceiling, not 100
    (`assets/gop/span_ceiling_en.json`).
  - `pseudoword_v2` — the rebuilt invented-word set (2026-12-13), beside the first:
    439 invented words of three shapes (two closed syllables, one syllable twice,
    three closed syllables), each with one reading two letter-to-sound sources agree
    on, in 40 name-like sentences ("My sister moved to Blonrim after she finished her
    studies."), and 113 regular control words in natural sentences. Foreign-style
    vowels are accepted (Dafdaf as "dahf-dahf"); a word is in the set only if Kokoro
    saying it right passed the grader in two voices, for 395 of the 439 words in
    another of the 40 sentences than the one the set gives it. On the set's own
    sentences correct speech passes 95.1% (ceiling). Since 2026-12-14 the span
    graders read the words around the target from a dictionary
    (`assets/gop/context_lexicon_en.json`, misaki): the letter-to-sound model had
    spelled out short words ("at" as ei-ti-eit), which cut the first sound off a
    word after "at" or "as"; every span-graded leaf was graded again (docs §11.12).
  - `phoneseq` — 180 words with common, mid-frequency or rare consonant clusters;
    the same pass rule, by cluster tier (ceiling on correct speech: 98.3% common,
    86.7% mid, 89.2% rare).
  - `repetition` — 60 exact-count items (N = 2–5), 45 near-loop clauses and 45
    shared-prefix lists; graded on the WER transcript by the exact heard count
    (undercount, overcount, runaway).
  - `lengthsweep` — single-request passages in 3 / 8 / 15 / 25 / 50 / 100 s buckets,
    10 each, in nine languages, cut from the oration, longform, clean and In-The-Wild
    texts and deliberately not run through the long-form harness; WER_CLIP, failure
    modes, onset/tail drop and MECT-B2 speaker drift per bucket.
  - `punctprosody` — 90 minimal pairs differing only in punctuation (`.`/`?`, commas,
    `!`, dash/ellipsis), both members sharing a prompt; graded by the paired F0
    terminal slope, aligned boundary pause and pitch range.
  - `stylechan` — 100 EARS speakers reading the same 25 target lines under five
    prompt conditions: `clean`, `whisper` and `shout` are the speaker's regular,
    whispered and loud reading of one passage (~8 s); `room` (OpenSLR 28) and `tel`
    (G.711, 3% packet loss) are the clean prompt through a channel. Core metrics plus
    style/channel markers against `stylechan_clean`. EARS is CC-BY-NC-4.0: built
    locally (`EARS_ROOT`), never committed.

  Sets live at `data/<family>_<refcond>/<lang>/`. Within a family the uttid is
  fixed by (family, language, seed): the same uttid is the same speaker saying
  the same text under every degrading condition, and the same text under
  `xling`, so a condition effect is a per-item paired contrast. Degraded sets
  also carry `ref_wav.scp`, the clean original, so speaker similarity can be
  scored both as-heard and clean-ref. Families with their own prompts copy them
  into `data/<family>_clean/<lang>/waveform/`, so no set reads another repo.
  Per-item gold is in each set's `provenance.json`. Build them with
  `python scripts/prep/build_eval_sets.py --all` (deterministic: same seed, same
  items, byte-identical waveforms; `--all --text <family>` builds one family,
  `--all --verify-only` checks every set).

## Tasks

Every set under `data/`, what it measures and where it is reported.

| Set (`data/<name>/`) | Languages | Items | Reference conditions | Scored by | Reported in | Status |
|---|---|---|---|---|---|---|
| `clean` | 48 (`CLEAN_LANGS`) | 67,693 (253–2,089 per language) | — | WER (routed ASR), speaker similarity, SOTA-MOS, prosody | `RESULTS_CURRENT.md`, explorer | core |
| `in-the-wild` | 48 (`ITW_LANGS`) | 58,082 (135–1,500) | — | WER, prompt and held-out speaker similarity, SOTA-MOS, prosody | `RESULTS_CURRENT.md`, explorer | core |
| `clean_mini` / `clean_delta` | 35 (`CLEAN_PANEL_LANGS`) | 3,500 / 200 | — | panel estimate (`scripts/coreset/score_panel.py`) | `RESULTS_CORESET.md` | panel (frozen) |
| `in-the-wild_mini` / `in-the-wild_delta` | 48 | 2,000 / 200 | — | panel estimate | `RESULTS_CORESET.md` | panel |
| `vbsent_<ref>` | de en es fr it ja ko ru zh | 500 | clean tel gsm short room xling | WER, similarity to another recording (xrec), SOTA-MOS | `RESULTS_CONDITIONS.md` Part 2 | family (not scored yet) |
| `emotionx_<ref>` | en zh | 1,500 | six refs | WER, emotion match | Part 2 | family (not scored yet) |
| `nsw_clean` | de en es fr it ja ko ru zh | 1,500 | clean | value accuracy (`scripts/score/score_nsw.py`) | Part 1 §1–3, families view | family |
| `entityx_clean` | en | 9,000 | clean | entity match (`scripts/score/score_entity_match.py`) | Part 1 §4, families view | family |
| `entity_clean` | en | 120 | clean | entity match | `RESULTS_ENTITY.md` | instrument validation (opt-in) |
| `norm_clean` | en | 120 | clean | span accuracy (`scripts/score/score_norm.py`) | §5 | family |
| `normcase_clean` | en | 4 | clean | per-case right/wrong | §6 | family |
| `homograph_clean` | en, zh (1,500), ja (1,208) | | clean | sense decision (`scripts/score/score_gop.py`) | §7, pronunciation page | family |
| `joyo_clean` | ja | 13,095 | clean | Kana-CER (`scripts/score/score_joyo.py`) | §8 | family |
| `longform_clean` | de en es fr it ja ko ru zh | 120 | clean | WER_CLIP | §11 | family |
| `oration_clean` | de en es fr it ja ru zh | 40 | clean | chunked WER_CLIP (`scripts/score/score_longform_wer.py`) | §12 | family |
| `emotion_clean` | en, zh | 150 | clean | emotion match (`scripts/score/score_emotion.py`) | Part 3 | family |
| `nonverbal_clean` | en (207), zh (80) | | clean | NVMOS (`scripts/score/score_nvmos.py`) | Part 3 | family (drama3 runs) |
| `irregular_clean` | en | 261 (206 graded) | clean | established reading (accepted variants) vs regularized-reading forced choice (`scripts/score/score_irregular.py`) | families view | family (3 systems) |
| `pseudoword_clean` | en | 240 (120 regular + 120 nonce) | clean | span phone error rate ≤ 0.25 (`scripts/score/score_pseudoword.py`) | families view | family (3 systems) |
| `pseudoword_v2_clean` | en | 552 (113 regular + 439 invented) | clean | the same rule, accepted readings incl. foreign-style vowels (`scripts/score/score_pseudoword.py`) | families view | family (5 systems) |
| `phoneseq_clean` | en | 180 | clean | span phone error rate by cluster tier (`scripts/score/score_phoneseq.py`) | families view | family (3 systems) |
| `repetition_clean` | en | 150 | clean | WER pass, then exact heard count (`scripts/score/score_repetition.py`) | families view | family (3 systems) |
| `lengthsweep_clean` | de en es fr it ja ko ru zh | 60 | clean | WER pass, then WER_CLIP / failure / onset-tail drop / speaker drift per bucket (`scripts/score/score_lengthsweep.py`) | families view | family (3 systems, en) |
| `punctprosody_clean` | en | 180 (90 pairs) | clean | paired F0 slope / pause / pitch range (`scripts/score/score_punctprosody.py`) | families view | family (3 systems) |
| `stylechan_<ref>` | en | 100 | clean whisper shout room tel | WER, similarity, SOTA-MOS; style/channel markers vs `stylechan_clean` (`scripts/score/score_stylechan.py`) | families view | family (3 systems; EARS, non-commercial) |
| `dialogue_clean`, `multidialog_clean`, `dialogueroll_clean`, `multidialogroll_clean`, `cottts_clean` | en | 224, 220, 2,000, 585, 400 | clean | WER, similarity, SOTA-MOS, emotion (cottts: no emotion) | `docs/dialogue_tone_following.md` | archived study |
| `homograph_probe` | ja | 2,516 | — | kana-rule check (`scripts/analysis/homograph_kana_check.py`) | `docs/pronunciation_gop.md` | probe |
| `joyo_probe` | ja | 800 | — | instrument check (`scripts/analysis/joyo_instrument_check.py`) | `docs/pronunciation_gop.md` | probe |
| `ceiling_entity` / `ceiling_snuc` | en | 120 / 11,362 | — | entity ceilings (`scripts/prep/build_entity_ceiling.py --source spelled` / `--source snuc`) | `RESULTS_ENTITY.md` | probe |
| `cv3check` | en | 500 | — | speaker-similarity cross-check (`scripts/analysis/matched_pair_spk.py`) | — | probe |

`data/longform51_controls` and `data/longform51_mls` belong to the retired protocol
v2 and are not part of this repository. `data/names_clean` is graded on the reading of
its 394 names with an authored, checked reading (`namepron`, above); the other 1,106 stay
for listening.

`emotion_clean` is built from CV3-Eval's emotional prompts (`data/emotion_zeroshot`,
read by `scripts/prep/build_eval_sets.py` `CV3_EMOTION` from a `CV3-Eval`
checkout); `nonverbal_clean` from `vendor/nonverbal`
(`scripts/prep/acquire_nonverbal.py`, internal). Neither source is shipped; the
built sets are rebuilt with `scripts/prep/build_eval_sets.py --text <family>`.
`irregular`, `pseudoword` and `phoneseq` are stratified by the internal training
frequency table (`ZTTS3_FREQ_TABLE`, not shipped), so only a checkout with that table
rebuilds them; `--verify-only` does not need it.

## Metrics

ZTTS3-Eval reports the standard intelligibility, speaker, and quality scores with
pinned scorers, then adds a prosody layer for speaking rate, rhythm, pitch range,
and contour. Scorer revisions, language baskets, and the ASR routing table are
defined once in [`utils/benchmark.py`](utils/benchmark.py).

* **Content accuracy** — Character / Word Error Rate of the ASR transcription
  against the target text (CER for zh, ja, ko, th, yue), after identical text prep
  on both sides (case, punctuation, apostrophes; orthographic folding for
  `ORTHO_NORM_LANGS`, default ar fa he sr ur). ASR is routed per language
  (`scripts/score/run_wer.py`): **omniASR-7B** (`omniASR_LLM_Unlimited_7B_v2`,
  `omnilingual-asr==0.2.0`, served from its own venv) for am bn et gu kn lt lv ml
  mr ne pa si sl sw ta te uz (`utils.benchmark.OMNIASR_LANG_CODE`), **Qwen3-ASR**
  (`Qwen/Qwen3-ASR-1.7B`) for zh ko th vi hi fa yue, **fluid-speech-pro**
  (`FluidVoice-Labs/fluid-speech-pro`, a Parakeet-TDT 0.6B v3 fine-tune served from its own
  venv) for English, and **Whisper-large-v3** with the language forced for every other
  language ([docs/asr_whisper_vs_qwen.md](docs/asr_whisper_vs_qwen.md)). Routing is the
  default and is enforced: scoring a routed language without its server is an
  error, not a silent fallback to Qwen. Setting `ASR_ROUTING=0` scores everything
  with Qwen3-ASR as a diagnostic; its results are not comparable and
  `build_results.py` refuses them. Every model is pinned (Hugging Face revisions;
  the omniASR package version).
  **Digits are expanded to words** (num2words) on both reference and hypothesis
  before alignment, so `20` and `twenty` match. Languages num2words does not cover
  stay in digits on both sides.
  Ground truth is scored through the same pipeline as a reference floor. Many
  systems score *below* human-speech WER on in-the-wild audio, i.e. read more
  cleanly than real people speak. Read WER alongside the prosody metrics, not in
  isolation.
  A generation the reference ASR cannot transcribe at all counts as **maximum
  error** (WER_CLIP 100), not as a missing utterance — otherwise a leaf mean is a
  survivor mean and the most degenerate output is the output that disappears from
  its own score. Each `.wer` footer reports `N_TRANSCRIBED:`/`N_IMPUTED:` so the
  imputed share is always visible. See `docs/unscoreable_2026-09.md`.
  A generation that is an **obvious runaway** — at least 60 s long and at least 4× what
  its text needs at the human speaking rate of the set's own reference recordings
  (`utils/runaway.py` `obvious()`; no ground-truth recording qualifies) — scores as
  maximum error without being sent to the ASR (`N_PREFILTERED:` in the footer;
  `WER_PREFILTER=0` turns this off). Since 2026-12-04; it moves no leaf by more than
  0.16 WER_CLIP points, and leaves scored earlier were not re-scored for it. An ASR
  server that runs out of GPU memory is a harness fault: the clip is retried and then
  left unscored (it counts against coverage), never charged to the model.
  The footer also reports `WER_TAIL50` — the **tail rate**, the percentage of
  utterances with WER above 50%. Confidence intervals on WER are bootstrapped over
  reference *sentences*: utterances that share a target sentence (FLEURS repeats
  sentences across speakers) resample together.
* **Speaker similarity** — cosine similarity between speaker embeddings of the
  generated and reference speech, extracted with **MECT-B2**
  ([AntSpeaker](https://github.com/ant-research/AntSpeaker), `mect_b2_vb2.pt`,
  code commit and Hugging Face revision pinned in `utils/mect_embedder.py`;
  CC-BY-NC-SA-4.0 weights; install with `bash scripts/setup/setup_antspeaker_env.sh`).
  On the **In-The-Wild set the primary score compares the generation with the
  held-out real recording of the target sentence** (the item's `target_wav`, a
  different segment of the prompt's video; `spk_simi_scores.xutt.txt`), so a system
  cannot score well merely by reproducing the prompt clip itself. Similarity to the
  **prompt** is kept as a secondary column, and the **copy gap** (prompt −
  held-out) shows how much a system leans on the prompt recording. The ceiling for
  the held-out score is the real prompt against the real target of the same item.
  The Clean set has no same-speaker target, so it reports prompt similarity only.
* **Audio quality** — **SOTA-MOS** ([Scicom SOTA-MOS](https://github.com/Scicom-AI-Enterprise-Organization/SOTA-MOS),
  HF `Scicom-intl/SOTA-MOS` at a pinned revision; the AudioMOS 2025 Track 3 system:
  frozen data2vec-audio-large / XLS-R 300M / XLS-R 1B early layers × 5 fold heads),
  predicting mixed-rate listening-test MOS on a 1–5 scale. It is bandwidth-aware:
  each file is scored at its native rate (resampled to the nearest of 16/24/48 kHz).
  It runs from its own venv (`bash scripts/setup/setup_sotamos_env.sh`).
* **Speaking-rate distance** — 2-Wasserstein distance between generated and
  reference characters-per-second distributions, computed at the same half-vs-half
  geometry as the ceiling. The duration is that of the file cut to its Silero VAD
  speech span (computed at 16 kHz, 30 ms edge pad), so lead-in silence, tones or
  noise do not count as speech time. Only utterances the ASR heard with WER ≤ 20% are
  scored, so a dropped or runaway sentence counts against intelligibility, not pace
  ([controls C7](docs/controls_2026-08.md)). Lower is better; the reference split-half
  distance is the finite-sample ceiling.
* **Rhythm** — per-utterance timing statistics of the run-length distribution of
  deduplicated mHuBERT-147 k-means tokens, on each file cut to its Silero VAD speech
  span (so generated lead-in tones or noise do not read as stalls; [controls
  C9](docs/controls_2026-08.md)), scored as the 2-Wasserstein distance to
  the reference at split-half geometry and reported as a multiple of the real-speech
  split-half ceiling (`× ceiling`; 1 = as close to real speech as two halves of real
  speech are to each other). Two dimensions are reported: the **pause/stall factor**
  (burstiness of the run lengths) and the **pace factor** (token rate). As for
  speaking rate, only generations the ASR heard with WER ≤ 20% are scored; the CSV's
  `heard_pct` column is the share of a system's utterances that pass (the real-speech
  reference is not filtered). Lower is better. See [docs/rhythm.md](docs/rhythm.md).
* **Pitch range** — per-utterance register-normalized pitch range: p90 − p10 of the
  voiced F0 (pYIN) in semitones around the utterance's own median, so it measures
  how much the melody moves and ignores whether the voice is high or low. Each file is
  cut to its Silero VAD speech span, and frames pYIN calls voiced without a voice
  (near-silent pauses, background hum) are removed
  ([controls C10](docs/controls_2026-08.md)). Scored as
  the 2-Wasserstein distance to the prompt recordings at split-half geometry, in
  `× ceiling`, on a fixed 500-utterance sample per (set, language), keeping only the
  generations heard with WER ≤ 20% (`heard_pct` as for rhythm). Lower is better.
  See [docs/pitch_range.md](docs/pitch_range.md).
* **Paired prosody (In-The-Wild only)** — every In-The-Wild item has a real
  recording of the prompt speaker saying the target sentence, so prosody is also
  compared utterance by utterance against it (same 500-utterance sample): median
  |log2 duration ratio| (durations of the Silero VAD speech spans, on the generations
  with WER ≤ 20%, as for speaking rate), mean |pause-count difference| (a pause is a
  gap ≥ 0.2 s between Silero VAD speech segments, which still finds pauses under
  background noise), and median |log2 pitch-range ratio|. 0 means the generation
  matches the real recording; lower is better.
* **MPM span (Clean set only)** — Masked Prosody Model distance normalized per
  language between the real-speech split-half floor (0) and a contour-scrambled
  floor (1). Lower is better, and **values above 1 are worse than the same speech
  with its contour scrambled**. Every utterance is first cut to its Silero VAD speech
  span (found at 16 kHz and mapped onto the 22.05 kHz MPM input; a file with no
  speech is dropped), since the FLEURS-R recordings carry ~2.45 s of leading/trailing
  silence and most systems almost none ([controls C6](docs/controls_2026-08.md)). It
  is not computed on in-the-wild audio: the anchors collapse there
  ([docs/mpm_itw_limits.md](docs/mpm_itw_limits.md), measured on ZTTS2-Eval's
  VoxBlink2 set). It runs from the TTSDS venv (`bash scripts/setup/setup_ttsds_env.sh`).

The `gt_clean` and `gt_in-the-wild` rows use a reproducible, disjoint random 50/50 split of each
reference corpus rather than comparing ground truth with itself. Seed and
language determine the split; `METRICS_KINDS="speaking_gt mpm_gt" bash slurm/submit_metrics.sh`
refreshes the char/s and MPM halves. For rhythm and pitch range the split-half ceiling is the
1× line that systems are measured against.

### Diagnostic readouts and reference layers

These sit beside the scores above, each in an explorer view. The first four are
computed from scores already on disk; the codec floor and the likelihood layer need
runs of their own.

* **Frequency axis** (frequency view; `utils/freq.py`,
  `scripts/results_doc/build_frequency.py`) — every reference token of a WER alignment
  (or every homograph / jōyō target item) is placed by its frequency in a 10% subsample
  of the in-house training data (also by raw exposure count and by a full-corpus
  estimate), and accuracy is reported per frequency band with utterance-clustered
  bootstrap CIs. `f50`/`f90` (`e50`/`e90` for exposure) are the frequency (count) at
  which a monotone logistic fit reaches 50% / 90% accuracy; lower is better, and "<"
  marks a value censored below the observed range. Tail mass is the share of errors on
  unseen and rare (frequency < 1e-6) tokens; Kendall's τ measures how monotonically
  accuracy rises with frequency. The frequency table is internal (gitignored,
  `ZTTS3_FREQ_TABLE`); the published payload holds band curves and frontiers only.
* **Duration-conditioned failure** (reliability view, `vs duration`;
  `scripts/results_doc/build_reliability.py`) — per bin of expected speaking duration
  or reference-token length: failure rate (runaway or length cap, empty transcript, or
  WER > 50%), runaway %, P(edits ≥ 5) and edits per 100 reference tokens, with a slope
  per 10 s. Bins use the real recording's trimmed duration, else text length ÷ the
  language's reference character rate — never the generated audio. A duration ladder
  runs English from In-The-Wild through `longform` to `oration` (harnessed, marked
  separately).
* **Speaker-rarity strata** (voice view, `by speaker rarity`;
  `scripts/prep/extract_speaker_rarity.py`, `scripts/results_doc/build_voice_rarity.py`)
  — In-The-Wild prompts split into within-language quintiles on three axes: distance to
  the nearest training voices (MECT-B2; in-house, `ZTTS3_TRAIN_MECT_DIR`), within-language
  k-NN distance, and acoustic extremity (F0 median, pitch IQR, speaking rate). Held-out
  and prompt similarity, their gap and WER are reported per quintile with the Q5 − Q1
  change.
* **Discreteness** (families view, `discreteness`; `utils/discreteness.py`) — for the
  families run with three draws: the per-item split of 0/3 … 3/3 correct draws against
  an i.i.d. Binomial null, the intraclass correlation ρ (bootstrap CI), Sarle's
  bimodality coefficient, and order violations between paired systems (items the
  stronger system misses that the weaker one gets).
* **Codec floor** (`results/codec_<codec>/<task>/<lang>/`) — the real recordings of a
  set passed through a codec's encode→decode loop with no TTS model
  (`python scripts/gen/resynthesize_codec.py --codec <id> --task <task> --test-set
  "<langs>"`), scored by `bash scripts/score/run_score.sh --decode-dir
  results/codec_<id>/<task> --test-set "<langs>"` in scoring mode `codec`
  (`utils.benchmark.scoring_mode`). On Clean sets the prompt clip is resynthesized and
  WER is against `prompt_text`; on In-The-Wild sets the held-out target is
  resynthesized, WER is against `text`, and its similarity to the prompt is the held-out
  similarity. Codec rows are `CODEC` reference rows beside GT: never ranked, not in the
  capability index.
* **Teacher-forced likelihood** (likelihood view; `scripts/score/score_likelihood.py`,
  backends in `utils/likelihood_backend.py`) — one forward pass of a TTS LM over a set's
  real recordings, with no generation and no ASR: per-codebook NLL (nats/frame;
  semantic `cb0` vs acoustic `cb1…K−1`) by rarest-word frequency band and by duration
  quartile, and minimal-pair preference P(ΔNLL > 0), ΔNLL = NLL(foil) − NLL(correct),
  for lexical, punctuation, speaker-match and homograph pairs. `score_likelihood.py
  --mode both --backend hf_qwen3_tts|lingua_zonos --model-id <hf id or checkpoint>
  --system <name> --task in-the-wild --lang en --device cuda` writes
  `results/<system>/likelihood_<task>_<lang>/` (one GPU; source
  `$ZONOS3_ENV` first for `lingua_zonos`).
* **Same-recipe scaling arms** (scaling view; `assets/scaling_arms.json`,
  `scripts/results_doc/build_scaling.py`) — checkpoints of one recipe (Qwen3-TTS
  0.6B → 1.7B, Zonos3 Mini training steps, post-training stages, conditioning modes)
  joined across every explorer payload, with the change from the first to the last
  point and the order violations along the arm. Add an arm by adding its points to
  `assets/scaling_arms.json`.

## Provenance & known confounds

Facts to keep next to the numbers when reading results:

* **FLEURS-R prompts are restored audio, not raw recordings.** FLEURS-R is the
  output of a speech-restoration model (Miipher) over FLEURS, so Clean-set
  prompts — and the "real-audio" MOS ceiling on that set — are enhanced
  speech.
* **ASR-scorer contamination on the Clean set.** Most of the set comes from
  FLEURS train, which ASR scorers may have trained on. Measured 2026-11 on the GT
  floor: the shipped Whisper-large-v3 / Qwen3-ASR routing shows no train-split
  advantage (macro WER_CLIP 9.93 on train clips vs 9.53 on test clips over the
  original 35 languages), whereas omniASR, which trained on FLEURS train, does
  (2.50 vs 8.20). omniASR therefore scores only Clean languages built from held-out
  splits; see [docs/asr_whisper_vs_qwen.md](docs/asr_whisper_vs_qwen.md).
* **In-the-wild reference texts are YouTube captions.** A YODAS3 item is kept only
  when a strong ASR agrees with both captions (CER ≤ 0.15), so the GT WER floor is
  caption-vs-ASR disagreement on ASR-legible speech, not human intelligibility —
  read "beats the GT floor" as an ASR-legibility margin.
* **In-The-Wild speaker similarity is same-session.** The held-out recording is
  another segment of the prompt's own video: same speaker, same channel and
  session. It separates a system from a verbatim copy of the prompt clip, not from
  a copy of its recording conditions, and it is not comparable with ZTTS2-Eval's
  cross-video score.
* **Possible seen-speaker regime.** The speaker embedder (MECT-B2
  `mect_b2_vb2.pt`) is trained on VoxCeleb2 + VoxBlink2, both YouTube corpora;
  overlap with YODAS3 speakers is unmeasured. The held-out-embedder control
  rescores with `mect_b2_vc2.pt` (VoxCeleb2 only) via
  `scripts/analysis/control_spk_embedder.sh`. On the ZTTS2-Eval setup (VoxBlink2
  In-The-Wild set, ReDimNet2) that control found system rankings robust (Kendall τ
  +0.91…+0.98 over en/zh/de/th); it has not been re-measured for MECT-B2 on YODAS3;
  see [docs/controls_2026-08.md](docs/controls_2026-08.md).
* **The YODAS3 build gates used earlier scorers.** Speaker verification used
  ReDimNet2 (cosine ≥ 0.60) and the five prompt-quality strata were MSR-UTMOS bins
  (manifest column `msr_prompt`); a rebuild gates and bins on SOTA-MOS.
* **Scorer/system family overlap.** Qwen3-ASR scores `zh ko th vi hi fa yue` and the
  evaluated qwen3-tts systems are the same model family. A scorer-swap control
  (ZTTS2-Eval setup) measured real self-favoritism on English (+0.5…+0.7 WER points
  vs a four-system cohort), so English left Qwen3-ASR for Whisper-large-v3, and on
  2026-11-17 for **fluid-speech-pro** (lower GT floor, no Whisper hallucinations, same
  system order); the zh effect was null and zh stays on Qwen. See
  [docs/controls_2026-08.md](docs/controls_2026-08.md) and
  [docs/asr_whisper_vs_qwen.md](docs/asr_whisper_vs_qwen.md).
* **One generation per prompt on the core sets.** Every core-set score is a single
  generation (zonos2 at seed 0; served models on unseeded server defaults), so the
  reported CIs cover prompt sampling, not generation sampling variance. A multi-seed
  study on the ZTTS2-Eval setup measured that variance over four systems × two
  languages × three generations: mean per-language sd is 0.15 WER_CLIP points
  (0.03–0.40 across cells) and ≤ 0.35 for speaker similarity, contributing ≈ ±0.10
  to a paired macro difference — a 3–7 % widening of the published CIs that changed
  no published verdict. Per-*language* cells are noisier: do not read a single-
  language gap below ~0.5 WER points. See
  [docs/controls_2026-08.md](docs/controls_2026-08.md). The condition cross runs up
  to three draws on its reading families.
* **The MOS predictor's in-the-wild reading is unvalidated.** Under MSR-UTMOS
  (ZTTS2-Eval's predictor) real VoxBlink2 speech ranked below every TTS system
  (GT ≈ 2.25): it read as clean-studio-TTS-ness, not naturalness. This has not been
  re-measured for SOTA-MOS on YODAS3; use MOS for channel comparisons, not quality
  rankings.
* **The Clean coreset panels predate this release.** They were selected on
  ZTTS2-Eval's 35-language, MSR-UTMOS-scored runs and cover 35 of the 48 Clean
  languages (`CLEAN_PANEL_LANGS`).
* **`experimental-tts*` rows are internal in-house checkpoints** — not externally
  downloadable or reproducible.
* **Open items that need humans:** a transcript-verification sample for the ITW
  floor, and a listener probe to perceptually anchor any headline metric.

## Requirements

Dependencies are managed with [uv](https://docs.astral.sh/uv/).

```bash
# install uv first: https://docs.astral.sh/uv/getting-started/installation/

uv sync                       # core deps, incl. the vLLM Qwen3-ASR / Whisper servers
source .venv/bin/activate     # or prefix the commands below with `uv run`

# scorers that need a one-time setup (run on a host with network access)
bash scripts/setup/setup_antspeaker_env.sh   # MECT-B2 code + weights (third_party/AntSpeaker)
bash scripts/setup/setup_sotamos_env.sh      # SOTA-MOS in its own venv (~/.venvs/sotamos)
bash scripts/setup/setup_omniasr_env.sh      # omniASR in its own venv (~/.venvs/omniasr)
bash scripts/setup/setup_fluid_env.sh        # fluid-speech-pro (English ASR) in its own venv (~/.venvs/fluidspeech)

# optional extras (install only what you need):
#   uv sync --extra viz       # matplotlib/scipy for the plots
#   uv sync --extra omni      # vllm-omni local multi-model TTS serving
#   uv sync --extra gemini    # (or --extra elevenlabs / cartesia / inworld / fish)
```

`torch`, `torchaudio`, `torchvision`, `torchcodec`, and `vllm` are pinned to CUDA
12.9 builds — the PyTorch `cu129` wheel index plus vLLM's `+cu129` release wheel,
configured in `pyproject.toml`. CUDA 12.9 builds run on a 12.8 driver via CUDA
minor-version compatibility. To target a different CUDA, change the
`pytorch-cu129` index URL and the vLLM wheel URL in `pyproject.toml` before
running `uv sync`. The benchmark needs a CUDA GPU — vLLM, speaker similarity, and
MOS scoring all run on GPU — and `torchcodec` requires FFmpeg shared libraries on
the system.

The repo supports Python 3.10–3.12 in `.venv`. `transformers` is pinned below 5.9
for vLLM-Omni compatibility. Shell entry points select their interpreter with
`repo_py` (`utils/lib_common.sh`): `$PYTHON` if set, else `.venv/bin/python` if it
exists, else `python3`. Jobs submitted with `sbatch` always use `.venv/bin/python`.
Shell scripts parse Kaldi-style `--name value` options (`utils/parse_options.sh`),
and every long flag, in shell and in Python, is spelled with dashes (`--test-set`,
`--out-root`, `--decode-dir`). Run every command from the repo root. The
environment variables the scripts read are listed in [`.env.example`](.env.example).
`.venv` and `vendor/` are local to each checkout
checkout (gitignored).

Scorers and models whose pins conflict with `.venv` run from their own venvs, each
built once (idempotent; `--force` rebuilds) and found through an override variable:

|Venv|Built by|Used by|
|---|---|---|
|`~/.venvs/sotamos`|`scripts/setup/setup_sotamos_env.sh`|SOTA-MOS, `scripts/score/score_sota_mos.py` re-execs into it (`SOTAMOS_PY`)|
|`~/.venvs/omniasr`|`scripts/setup/setup_omniasr_env.sh`|the omniASR server `scripts/score/serve_omniasr.py` (`OMNIASR_PY`)|
|`~/.venvs/fluidspeech`|`scripts/setup/setup_fluid_env.sh`|the English ASR server `scripts/score/serve_fluid.py` (`FLUID_PY`)|
|`~/.venvs/ttsds`|`scripts/setup/setup_ttsds_env.sh`|MPM span (`TTSDS_VENV`)|
|`~/.venvs/emotion2vec`|`scripts/setup/setup_emotion_env.sh`|emotion2vec+ match, `scripts/score/score_emotion.py` (`EMO_PY`)|
|`~/.venvs/nvmos`|`scripts/setup/setup_nvmos_env.sh`|NVMOS for the `nonverbal` family, `scripts/score/score_nvmos.py` (`NVMOS_PY`)|
|`~/.venvs/joyo`|`uv venv --python 3.12 ~/.venvs/joyo && uv pip install -p ~/.venvs/joyo -e vendor/joyo_kanji_yomi/toolkit`|`scripts/score/score_joyo.py` (`JOYO_PY`)|
|`~/.venvs/<model>`|`scripts/setup/setup_<model>_env.sh` for `kokoro`, `cosyvoice`, `moss_tts`, `neutts`, `vibevoice`, `vibevoice15`, `ming3`, `audio8`|the matching `scripts/gen/run_<model>.sh` (`<MODEL>_VENV`)|

## Repository layout

|Path|Contents|
|---|---|
|`scripts/gen/`|generation drivers `run_<model>.sh`, generators `generate_<model>.py`, TTS servers `serve_*.sh`, the shared driver library `lib_gen.sh`, the vLLM-Omni registry `omni_models.sh`, `run_system.sh` (system name → generator), `cross_rules.sh`, the long-form harness, the codec-resynthesis floor `resynthesize_codec.py`|
|`scripts/score/`|`run_score.sh`, `run_gt.sh`, `rescore_all.sh`, the per-leaf loop `lib_infer_scoring.sh` (modes `system`, `codec`, `gt_clean`, `gt_itw`), the WER chain, speaker similarity, SOTA-MOS, the ASR servers, the family scorers, the teacher-forced likelihood scorer|
|`scripts/prep/`|corpus acquisition and set builders (FLEURS-R, YODAS3, condition sets and their item banks, near-duplicate filter), speaker-rarity extraction|
|`scripts/setup/`|`setup_<x>_env.sh` venv builders, `lib_setup.sh`, `vendor_manifest.py`|
|`scripts/prosody/`|distribution metrics: char/s, rhythm, pitch range, paired ITW prosody, MPM span|
|`scripts/plots/`|figures and the reliability plates|
|`scripts/coreset/`|coreset panel selection, validation, export and scoring|
|`scripts/results_doc/`|report pipeline: results snapshot, `RESULTS_*.md`, explorer payloads|
|`scripts/analysis/`|controls, probes, validations, measurements and one-off reports|
|`utils/`|importable libraries (`benchmark.py`, text prep, score parsers, embedders, pitch trackers: pYIN `pitch_range.py` for the pitch-range metric and SwiftF0 `pitch_track.py` for the item-bank families and speaker rarity, the frequency-axis, discreteness, phone-span and likelihood-backend libraries) and sourced shell libraries (`lib_common.sh`, `lib_serve.sh`, `parse_options.sh`)|
|`slurm/`|sbatch bodies, submitters, `lib_slurm.sh`, slot hooks ([slurm/README.md](slurm/README.md))|
|`data/`|benchmark inputs: `clean/`, `in-the-wild/`, the coreset panels and the condition sets (tracked as described in [Data](#data))|
|`results/`|generations and scores, `results/<system>/<task>/<lang>/`; gitignored except the ground-truth score baselines `results/gt_clean/` and `results/gt_in-the-wild/` (scores only: no wavs, `wav.scp` or `.wer.raw`)|
|`explorer/`|stdlib web explorer, listening rooms, static-site build ([explorer/README.md](explorer/README.md))|
|`assets/`|plots, roster, analysis locks, coreset artifacts, authored carriers, GOP exemplars|
|`docs/`|method and measurement notes ([docs/README.md](docs/README.md))|
|`tests/`|`unittest` suites and the no-GPU smoke test|
|`third_party/`|gitignored upstream checkouts (AntSpeaker, pinned minisgl trees, …), except the vendored VibeVoice-1.5B code|
|`vendor/`|external corpora and toolkits read by the builders and scorers (untracked)|

## Quick start

A **CUDA GPU is required** for generation and scoring (vLLM, speaker similarity,
and MOS all run on GPU). With no GPU you can still validate the shared utilities
and browse the shipped benchmark inputs.

```bash
# 0. (no GPU needed) sanity-check the shared utils — no downloads, no network
python3 tests/smoke_test.py

# 1. install deps for the local vLLM-Omni path + the scorer venvs (GPU host)
uv sync --extra omni && source .venv/bin/activate
bash scripts/setup/setup_antspeaker_env.sh && bash scripts/setup/setup_sotamos_env.sh

# 2. fetch the English Clean prompt audio (not in git; rebuilt byte for byte from
#    google/fleurs-r, needs HuggingFace access), then generate the English slice of
#    the Clean Mini coreset panel with one local model
uv run python scripts/prep/prepare_fleurs_r.py --langs en --overwrite
bash scripts/gen/run_omni.sh --model qwen3-tts-0.6b --task clean_mini --test-set en

# 3. score it. scripts/score/run_score.sh auto-starts/stops the ASR servers and routes
#    each language to omniASR, Qwen3-ASR or Whisper-large-v3 as the published numbers
#    do (same settings as slurm/eval_job.sh)
bash scripts/score/run_score.sh --decode-dir results/omni_qwen3-tts-0.6b/clean_mini --test-set en

# 4. weighted estimate of the FULL Clean score, with a bootstrap CI
python scripts/coreset/score_panel.py --decode-dir results/omni_qwen3-tts-0.6b/clean_mini

# 5. browse results in the explorer
python scripts/results_doc/build_results.py    # builds the explorer snapshot from results/
python explorer/serve.py --port 8000           # open http://localhost:8000
```

> **Explorer note:** the explorer prefers the live build cache
> (`results_snapshot.json` in the gitignored `_cache/` of `scripts/results_doc/`,
> generated from your `results/` tree in step 5) and falls back to the **committed** snapshot in
> `explorer/snapshot/`, so a fresh clone serves a populated explorer. The snapshot,
> its allowlist and the API are documented in [explorer/README.md](explorer/README.md).
> `build_results.py` refuses score files that are not stamped with the current
> benchmark version and scorers, so score every leaf with the scripts above rather
> than copying score files in.

The bundled explorer (`python explorer/serve.py`) provides a leaderboard sortable by
any metric, a model × language heatmap, distribution views for characters/s and MPM
span, and a per-utterance drill-down with audio playback and ASR diffs;
`python explorer/build_static.py` builds the same site as static pages.
[Coreset panels](docs/coreset.md) show up as their own tasks, scored with their
published item weights and captioned with what they can and cannot resolve.

Data-prep and evaluation details follow. A fresh clone has every set's metadata but
no audio: [Data preparation](#data-preparation) rebuilds the Clean prompt wavs, and
[YODAS3 set](#yodas3-set) the In-The-Wild clips.

## Data preparation

The FLEURS-R set is built from
[`google/fleurs-r`](https://huggingface.co/datasets/google/fleurs-r) at a pinned revision
(`HF_REVISION` in the script); a fresh clone needs this step for its Clean audio:

```bash
uv run python scripts/prep/prepare_fleurs_r.py --overwrite
```

This downloads FLEURS-R for all 48 curated languages and writes `text`,
`prompt_text`, `prompt_wav.scp`, and `waveform/` into each language directory. By
default each language is sampled to the maximum its pooled train+test splits allow
(prompts and targets stay disjoint, and near-duplicate prompt/target pairs are
dropped after numbering, so their uids stay gaps; the nine omniASR-scored languages,
`utils.benchmark.OMNIASR_LANG_CODE`, always pool dev+test instead). With the defaults
the rebuild reproduces the committed metadata and the published prompt wavs byte for
byte (checked on all 48 languages, each rebuilt alone); `--langs` rebuilds only the
listed languages and `--count N` builds a different, smaller set. It requires
HuggingFace access to `google/fleurs-r` (`huggingface-cli login` or `--hf-token`).

### YODAS3 set

`data/in-the-wild/` ships its metadata (text, prompts, `target_wav.scp`,
`target_provenance.json`, `_selection/manifest.tsv`); the clips are built locally. To
rebuild the set from `espnet/yodas3` (pinned revision; public, no token) with
`scripts/prep/prepare_yodas3.py` — each step is incremental:

```bash
export YODAS3_WORK=/scratch/yodas3               # >= 500 GB free
bash scripts/setup/setup_omniasr_env.sh          # omniASR venv (one ASR gate backend)
python scripts/prep/prepare_yodas3.py select     # captions -> candidate pairs (CPU)
python scripts/prep/prepare_yodas3.py extract    # audio tars -> 16 kHz clips (CPU, ~3 TB download)
sbatch --array=0-1 --chdir="$(pwd -P)" --export=ALL slurm/yodas3_gate_job.sh   # GPU gates
python scripts/prep/prepare_yodas3.py finalize   # sample + write data/in-the-wild/
```

The GPU step alternates the MMS-LID / speaker / SOTA-MOS gate and the caption ASR
gate (`scripts/prep/prepare_yodas3_asr_gate.sh`); per video it examines pairs in rank
order and stops at the first that passes, which selects the same pair as gating all
of them.

The prep scripts live in `scripts/prep/`: `prepare_fleurs_r.py` (builds `clean/`),
`prepare_yodas3.py` (builds `in-the-wild/`), `drop_near_duplicates.py` (the
idempotent near-duplicate filter over both sets and the panels), `build_eval_sets.py`
(every condition set) and the corpus acquirers it reads (`acquire_*.py`).

## Generation

Every generation driver is `scripts/gen/run_<name>.sh` and writes
`<out_root>/<task>/<lang>/wavs/` plus a `gen_meta.json` (model, seed and sampling
fields, written once per leaf unless `--overwrite true`). All drivers share one
interface (`scripts/gen/lib_gen.sh`):

* `--task` (`clean`, `in-the-wild`, a panel, or a condition set such as
  `entityx_clean`) and `--test-set "<langs>"` (default: the task's frozen basket,
  `python3 -m utils.benchmark langs <task>`, or the language dirs of a condition set).
  Languages the model does not support are skipped with a `[skip]` line;
  `--list-langs true` prints the languages the driver would run and exits, before any
  venv or server check.
* `--out-root` (default `results/<model dir>`, from `gen_default_out_root`),
  `--overwrite true` to regenerate existing wavs (otherwise they are skipped), and
  `--seed` where the model accepts one (left empty, the generator's own default or
  an unseeded run is used, and `gen_meta.json` records it).
* At the end each driver prints the `scripts/score/run_score.sh` command for its output.

Models with their own venv (`cosyvoice`, `kokoro`, `ming3`, `moss_tts`, `neutts`,
`vibevoice`, `vibevoice15`, `audio8`) are installed with
`bash scripts/setup/setup_<model>_env.sh` (`--force` rebuilds); the venv path is
`<MODEL>_VENV`, and the upstream checkouts are pinned by `<MODEL>_COMMIT`.
`scripts/gen/run_phonon.sh` and `scripts/gen/run_pocket_tts.sh` name the venv they
expect in their headers.

**Servers.** Server-backed drivers launch a **fresh** server per run and stop it on
exit; a server already listening on the port is never adopted. Startup tries the
preferred `--port`, then OS-chosen free ports (three attempts), and the server's
process group is killed on exit (`utils/lib_serve.sh`). Pass `--server URL` to use an
external server instead (no launch/stop). Server logs go to `/tmp/<role>_<port>.log`,
or to `${SERVE_LOG_DIR}/<role>.log` when `SERVE_LOG_DIR` is set (the SLURM jobs set it
to `logs/slurm/servers/<tag>/`).

* **`scripts/gen/run_omni.sh`** is self-contained: it starts/stops a local vLLM-Omni
  server (`scripts/gen/serve_omni.sh`, `uv sync --extra omni`) per model of its
  registry (`scripts/gen/omni_models.sh`: qwen3-tts, cosyvoice3, voxcpm2, voxtral-tts,
  fish-s2-pro, indextts2, …) and is the recommended starting point. `OMNI_VENV` names
  a venv with the omni extra other than `.venv`.
* **`scripts/gen/run_zonos2.sh`** starts/stops a Zonos2 Mini-SGLang server
  (`scripts/gen/serve_zonos2.sh` → `python -m zonos2`; set `ZONOS2_HOME` to a
  [ZONOS2](https://github.com/Zyphra/ZONOS2) checkout with its own venv; health check
  `GET /tts/capabilities`), optionally `--gpu N --port N`.
  Sampling defaults match the released Zonos2 model's reference eval config
  (temperature 1.15, topk 106, min-p 0.18; speaking-rate off, re-enable with
  `--speaking-rate-bucket N`). Server-side NeMo text normalization is **on** (the
  server default); `--text-norm false` turns it off. Before 2026-10-30 the client
  sent this flag under a name the server ignores, so every earlier Zonos2 run in this
  repo was normalized even where `gen_meta.json` says `text_normalization: false`.
  Non-English sets with no TN code (`clean/ru`, the cross-condition `zh` sets) fall
  back to request language `en_us`; the English normalizer would put English number
  words into their text, so they are always sent raw. ZONOS2's `sent_*/zh` leaves had
  that defect; they were regenerated on 2026-10-31 and the old ones are in
  `results/_superseded_2026-10-31/`. Zonos2 has two modes: **stable/accurate**
  (`--accurate-mode true`, closer voice match, → `results/zonos2_accurate`) and
  **expressive** (`--accurate-mode false`, → `results/zonos2_expressive`). Under
  SLURM, `slurm/submit_eval.sh --engine zonos2 --accurate-mode {true|false}` runs each
  mode as its own job. For large sets, `--speaker-cache DIR` sends precomputed prompt
  embeddings (`scripts/prep/zonos2_speaker_cache.py`; see the condition cross below).
* **`scripts/gen/run_zonos3.sh`** generates ZONOS3 Mini through the release minisgl
  server (`scripts/gen/serve_zonos3.sh` → `python -m zonos2` from the `ZONOS3_HOME`
  checkout, optional site env `ZONOS3_ENV`; client `scripts/gen/generate_zonos3.py` →
  `POST /tts/generate`), one conditioning mode per call: `--speaker-mode reference`
  (raw reference prefix) or `--speaker-mode embedding` (speaker embedding only) →
  `results/zonos3-mini_<mode>`. ZONOS3 Mini is the round-2 GRPO checkpoint: source
  `$ZONOS3_ENV (configured in .env)` (or set `ZONOS3_MODEL`) so the server loads it. The
  server's own default, the 60k-step LM `lm/mect_60k`, is a different set of weights and
  is filed as `zonos3-mini-step60k_<mode>`. It sends the release server's sampling defaults
  explicitly, seed 0, server TN for en zh de es fr it pt ja ko (every other language
  raw, TN off); `--laci true` adds LACI decoding on a server started with
  `--laci-heads` (via `ZONOS3_SERVE_ARGS`). `slurm/zonos3_gen_job.sh` runs both modes
  over whole 8-GPU nodes (one server per GPU). The in-process ZONOS3 Mini path is
  `scripts/gen/run_zonos3_inproc.sh` ([below](#zonos3-mini-and-the-laci-guardrail-oration_cleanen-study)).
* **`scripts/gen/run_audio8.sh`** does the same for the Audio8 SGLang-Omni server
  (`scripts/gen/serve_audio8.sh`).

### Hosted providers

Each hosted-provider script installs via an extra (`uv sync --inexact --extra <name>`,
so the extras already in `.venv` stay installed) and reads its API key from an
environment variable; install only what you need. Only one instance per provider
account may run at a time (the clone purges are account-wide).

| Script | Extra | Env var |
| --- | --- | --- |
| `scripts/gen/run_gemini.sh` | `--extra gemini` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) |
| `scripts/gen/run_elevenlabs.sh` (+ `_clone`) | `--extra elevenlabs` | `ELEVENLABS_API_KEY` |
| `scripts/gen/run_cartesia.sh` | `--extra cartesia` | `CARTESIA_API_KEY` |
| `scripts/gen/run_inworld.sh` | `--extra inworld` | `INWORLD_API_KEY` |
| `scripts/gen/run_fish.sh` | `--extra fish` | `FISH_API_KEY` |

`scripts/gen/run_elevenlabs_clone.sh`, `scripts/gen/run_cartesia.sh --mode clone` and
`scripts/gen/run_inworld.sh --clone true` clone each prompt voice per utterance and
delete the clone after use; `scripts/gen/run_fish.sh` (Fish Audio S3 Pro) sends the
prompt wav and its transcript inline with every request, so it stores no voice and
several instances can share an account up to its concurrency cap; Gemini runs on
preset voices. `scripts/gen/run_gemini.sh`
uses the Gemini Batch API by default (`--batch true`: half the unary price, async;
jobs are tracked in `<out_dir>/batch_jobs.json` so an interrupted run re-attaches
instead of resubmitting). ElevenLabs and Cartesia have no batch TTS endpoint;
Inworld's `voice:synthesizeBatch` is not used because each item names a voice, so
every per-utterance clone would have to stay live for the batch's hours-long
turnaround, against the workspace's live-voice cap. See
[`.env.example`](.env.example) for the full set of environment variables the scripts
read.

## Evaluation

Evaluation has two complementary layers: the standard intelligibility, speaker
match, and MOS pass, plus a prosody pass that measures whether the generated
corpus keeps the reference distribution's speaking-rate, rhythm, pitch-range, and
contour behavior.

```bash
# WER, speaker similarity, and SOTA-MOS for one system's task directory; the task
# is the --decode-dir basename and --test-set defaults to its basket.
# (auto-starts and stops the ASR servers — Qwen3-ASR, plus Whisper-large-v3,
#  omniASR and fluid-speech-pro for the languages routed to them; the run fails if one
#  cannot start)
bash scripts/score/run_score.sh --decode-dir results/<system>/clean

# On the In-The-Wild set speaker similarity is also scored against the held-out
# real recordings (spk_simi_scores.xutt.txt)
bash scripts/score/run_score.sh --decode-dir results/<system>/in-the-wild --test-set "en zh"

# ground-truth baselines: real prompt clips (clean) or real target recordings
# (in-the-wild) through the same pipeline -> results/gt_<task>/<lang>/
bash scripts/score/run_gt.sh --task clean
bash scripts/score/run_gt.sh --task in-the-wild --test-set "en zh"
```

`scripts/score/run_score.sh` and `scripts/score/run_gt.sh` share one loop,
`score_lang_dir` in `scripts/score/lib_infer_scoring.sh`: WER
(`scripts/score/get_wav_res_ref_text.py` → `scripts/score/run_wer.py` →
`utils/average_wer.py`), speaker similarity (`scripts/score/eval_speaker_similarity.py`,
MECT-B2) and SOTA-MOS (`scripts/score/score_sota_mos.py`). The ASR servers come from
`scripts/score/serve_asr.sh`: a fresh Qwen3-ASR and Whisper-large-v3 server per run,
and the omniASR server (`scripts/score/serve_omniasr.py`, from `~/.venvs/omniasr`) and the
fluid-speech-pro server (`scripts/score/serve_fluid.py`, from `~/.venvs/fluidspeech`, built by
`scripts/setup/setup_fluid_env.sh`) when the run holds a language routed to them, logged like
the TTS servers (`/tmp/asr_<port>.log` or `${SERVE_LOG_DIR}/asr.log`). A preset
`ASR_BASE_URL` / `WHISPER_BASE_URL` / `OMNIASR_BASE_URL` / `FLUID_BASE_URL` points scoring
at an external server
instead. Routing is on by default; `ASR_ROUTING=0` is a diagnostic all-Qwen mode
that `build_results.py` refuses. `scripts/score/rescore_all.sh` (an `sbatch` array)
rescores every stale leaf under `results/`; `RESCORE_SYSTEMS="a b"` restricts it.
`scripts/score/repair_wer_raw.py` repairs `.wer.raw` records split by tabs/newlines
in an ASR hypothesis.

**Outputs.** Model generations nest as `results/<model>/<task>/<lang>/`
(`omni_<model>/`, `zonos2_<mode>/`, hosted-provider dirs); the GT and Whisper
baselines fold the task into the dir name and are flat — `results/gt_clean/<lang>/`,
`results/whisper_in-the-wild/<lang>/`. Each leaf holds `wavs/`, `wav.scp`,
`wav_res_ref_text.wer[.raw]`, `spk_simi_scores.txt` (vs the prompt),
`spk_simi_scores.xutt.txt` (In-The-Wild only: vs the held-out target recording),
`sota_mos_scores.txt` + `sota_mos_mean.txt` + `sota_mos_ci.txt`, and the metric
cache `pitch_range.tsv`. Distribution metrics write
`results/{rhythm,pitch_range}_<set>_<lang>.csv`, `results/paired_itw_<lang>.csv` (each
row with `benchmark_version`) and the MPM span aggregates in their own results
subtrees.

**Version stamps and rescoring.** Every score file records what produced it: the
`.wer` footer carries `WER_TAIL50` (% of utterances with WER > 50%),
`BENCHMARK_VERSION` and `ASR` (`<backend> <model>@<revision>`), the
`spk_simi_scores*.txt` files carry `#BENCHMARK_VERSION` and `#EMBEDDER`
(`mect_b2_vb2@<revision>`), and `sota_mos_ci.txt` carries `BENCHMARK_VERSION` and
`SOTA_MOS` (`<repo>@<revision>`). Each score kind of a leaf is redone only when it
is stale — a missing or outdated stamp, a `nan` WER, an all-zero speaker average, an
empty MOS mean, or coverage below `SCORE_MIN_COVERAGE` (0.98). `python3 -m
utils.benchmark stale <mode> <data_dir> <leaf> <lang>` prints the stale kinds of a
leaf, and `python3 -m utils.benchmark problems <leaf_dir> <lang>` lists why its
stamps are stale. The family scorers of the condition cross are not gated by these
stamps.

```bash
# Characters/s distributional distance (defaults to clean/en)
python scripts/prosody/speaking_rate_dist.py
python scripts/prosody/speaking_rate_dist.py --test-set in-the-wild --lang en

# mHuBERT rhythm (GPU): pause/stall and pace factors vs the real-speech ceiling
python scripts/prosody/rhythm_dist.py --test-set in-the-wild --lang en

# register-normalized pitch range (CPU; fixed 500-utterance sample)
python scripts/prosody/pitch_range_dist.py --test-set in-the-wild --lang en

# per-utterance paired prosody vs the real recording (In-The-Wild only; run after
# pitch_range_dist.py, it shares the pitch caches)
python scripts/prosody/paired_itw.py --lang en

# MOS shift: signed mean shift (dmean, with CI and the reference split-half band)
# and spread ratio of a system's per-utterance SOTA-MOS distribution vs. the
# reference's (needs the sota_mos_scores.txt leaves); W2 kept as a secondary column
python scripts/analysis/mos_shift.py --test-set in-the-wild --lang en

# SOTA-MOS level-sensitivity probe (gain sweep); writes assets/probes/mos_level.csv
python scripts/analysis/probe_mos_level.py

# MPM span against the real/scrambled anchors (Clean set only)
python scripts/prosody/score_mpm_shuffle_floor.py \
    --ref-dir data/clean/en/waveform \
    --synth-dir results/omni_qwen3-tts-1.7b/clean/en/wavs \
    --out results/_mpm_shuffle_floor/clean_en.tsv
```

The prosody scripts share `scripts/prosody/common.py` (split-half W2 ceiling, the
WER ≤ 0.2 `heard_uids` filter, system discovery) and the Silero VAD helpers in
`utils/vad.py`; their CLIs take `--models`, `--out` and `--workers` (default 48).
Speech-span trims are computed at 16 kHz. `scripts/plots/plot_rhythm_*.py` and
`scripts/plots/plot_pitch_carpet.py` draw the rhythm and pitch figures in
`assets/plots/`. The explorer exposes characters/s distance and MPM span as
dedicated distribution views. Under SLURM, `bash slurm/submit_metrics.sh` computes
every prosody kind (`speaking mpm rhythm pitch_range`; the ground-truth halves
`speaking_gt mpm_gt` via `METRICS_KINDS`).

Because TTS error metrics are tail-driven, the ground-truth baselines ship with a
**reliability gallery** — edit-distance survival/tail plates per language (and per
ASR backend) that show *how often* an utterance goes badly wrong and *by how much*.
`scripts/plots/tufte_common.py` rebuilds per-utterance edit counts from
`wav_res_ref_text.wer.raw` with `run_wer.py`'s tokenization and feeds the plotters
`tufte_p99.py`, `tufte_survival_overlay.py`, `tufte_survival_smallmultiples.py` and
`tufte_slopegraph.py`. Regenerate the plates and the self-contained page with `bash
scripts/plots/run_reliability.sh` (also run late in `scripts/results_doc/run.sh`,
before the explorer payload builders and `publish_snapshot.py`);
`scripts/plots/build_reliability_gallery.py` writes
[`assets/reliability_gallery.html`](assets/reliability_gallery.html). Context
in [docs/edit_nature.md](docs/edit_nature.md).

The report pipeline (`RESULTS_CURRENT.md`, the explorer snapshot, the plots) is
`bash scripts/results_doc/run.sh`; see
[scripts/results_doc/README.md](scripts/results_doc/README.md). SLURM launchers for
generation, scoring, metrics and the condition cross are documented in
[slurm/README.md](slurm/README.md).

Earlier releases of this repo also carried a heavyweight release protocol — "TTS
evaluation protocol v2.0": six leaves, release gates, an `[E#]` evidence ledger
and exit-report JSON. It is retired and its documents, runners, SLURM jobs and
tests are not part of this repository; the live evaluation is the build-a-set /
generate / score / read-the-table loop above.

### Condition cross (reference condition)

The condition sets (`data/<textfamily>_<refcond>/<lang>/`) are generated and
scored like any other set, but each family by its own grade only
(`slurm/submit_condition_cross.sh` maps a family to its metrics;
`slurm/set_score_job.sh` runs them). The prompt-robustness families (`vbsent`,
`emotionx`) keep WER, similarity and SOTA-MOS; a reading family skips speaker
similarity and SOTA-MOS and runs the ASR pass only where its grade is read off the
transcript (`nsw`, `entityx`, `norm`, `normcase`) or is WER (`longform`, `oration`):

- `vbsent` — WER_CLIP, SOTA-MOS and three speaker similarities: as-heard
  (against the prompt the model got), clean-ref (against its clean original,
  `ref_wav.scp`) and cross-recording (`xrec`: against the prompt speaker's held-out
  YODAS3 recording of the target text, `spk_ref_wav.scp`,
  `spk_simi_scores.xrec.txt`). As-heard − clean-ref under a degraded prompt is
  **channel copying**: a system that reproduces the telephone band scores higher
  against the telephone prompt.
- `emotionx` and `emotion` — emotion2vec+ match against the prompt's emotion,
  reported only on items whose *prompt* emotion2vec+ recognizes
  (`score_emotion.py --prompts` writes each set's `prompt_emotion.txt`).
- `nsw` — value accuracy (`scripts/score/score_nsw.py`: `utils/nsw_value.py` on the
  WER transcript; English through `utils/norm_eval`, which also gives form
  accuracy). `entityx` — entity match rate. `norm`, `normcase` — span accuracy
  on two transcripts: the written-form ASR and the spoken-form Parakeet channel,
  combined as **verified** (a correct written-form reading the spoken channel
  contradicts is wrong; `utils.norm_eval.verified_units`). WER against the
  *written* text is not a reading score for these families — it charges a
  correct "one hundred dollars" against `$100` (method, literature and limits in
  [`docs/norm_eval.md`](docs/norm_eval.md)).
- `homograph` — pronunciation grade per item, a pair right only when both
  readings are; `joyo` — exact kanji reading; `longform`, `oration` — WER_CLIP.
  `names` — the informed reading of one token of each of the 394 graded names
  (`namepron.txt`); WER is not a pronunciation grade and is not reported for it.

`scripts/results_doc/build_conditions.py` writes one table per question.
Reading tables (clean prompts, up to three draws) give pass@1 with a 95%
bootstrap interval, pass@k, pass^k and the never / sometimes / always split;
the normalizer contribution compares each `*_notn` system with its pair
(`normalizer_pairs` in `assets/roster.json`). Prompt-robustness tables give the
clean level and every condition as a paired Δ against clean (bootstrap over
items, stratified by language; Holm over the five conditions; `*` when the
adjusted p < 0.05). A failed generation (`utils/failures.py`: missing,
runaway, stopped at its length cap, empty transcript) counts as wrong on a
binary metric and 100 on WER_CLIP, is dropped from similarity and MOS, and
every table shows `fail %`. The analysis is pre-registered:
`--write-lock` records the code hashes and the spec
(`assets/locks/ztts3_protocol.json`) before any new-family leaf is scored, and
the report says whether it ran the locked code.

Archived, not in the cross: the dialogue families `dialogue` (en; MELD) and
`multidialog` (en; MultiDialog) — emotion2vec+ match against the target turn's
gold (MELD: annotated; MultiDialog:
acted), split into carry items (the turn before carries the gold emotion) and
shift items, with a human-ceiling line (emotion2vec+ on the real target turn,
`data/<family>_clean/en/human_emotion.txt`). Only the conversational
systems hear the context: `csmturns_<ckpt>` (a ZONOS3 Mini CSM-turns fine-tune
from `$CSMT_CKPT_ROOT/csm-turns-<ckpt>`, served by
`scripts/gen/serve_csm_turns.sh`; context sent as given audio turns; driver
`scripts/gen/run_csm_turns.sh`) and
`sesame_csm1b` (Sesame CSM-1B in-process, `scripts/gen/run_sesame.sh` →
`scripts/gen/generate_sesame.py`; context as earlier conversation segments, voice
prompt as an earlier turn of the target speaker; 32 conversations per batch);
`csmturnsnoctx_<ckpt>` / `sesamenoctx_csm1b` are the same models without the
context (`--context none`), and `csmturnsmismatch_<ckpt>` / `sesamemismatch_csm1b`
the control (`--context mismatched`): the same models
with `dialogue_mismatch.jsonl` as context — turns of the same speakers, in the
same order, from another conversation (every MultiDialog item has one, 154 of
MELD's 224; the control runs on `multidialog`). `slurm/dialogue_job.sh` fetches
both corpora, builds and verifies the sets, fetches CSM-1B, scores the human
ceiling and smoke-tests the four arms. `scripts/analysis/analyze_dialogue_context.py`
compares a model's arms item by item (no GPU; real − none, real − mismatched,
mismatched − none): top-1 match, the score of the gold class, and the
Jensen-Shannon divergence between the generation's emotion2vec+ class scores and
the real recording's (`human_emotion_scores.jsonl`), with bootstrap intervals
and sign-flip p-values, for all items, the items emotion2vec+ recognizes on the
real recording, and the carry / shift halves. Its tone-following table
(needs `score_emotion.py --context data/<family>_clean/en`, which scores every
context turn) asks whether a response — the real recording or any arm — is
closer to the turn heard right before it than to the turns heard before the
other items whose previous turn has the same speaker (other conversations).
Those turns went through the same item selection, so a response unrelated to
its own turn scores 0 on average; the control windows of `dialogue_mismatch.jsonl`
are drawn from every window of the corpus and are not comparable that way (on
MELD they are calmer than the turns before the selected targets). The
mismatched arm is scored against the control turns it heard, the no-context arm
against the real turns it never heard. Both analyses also run in arousal / dominance /
valence when `scripts/score/score_avd.py` (audEERING's MSP-Podcast model) has scored
the leaves (`--decode`), the real target turns (`--human`) and the context turns
(`--context`); unlike emotion2vec+'s class scores, these show the real recordings
following the preceding turn, though partly through shared recording conditions
(the real previous turn comes from the same scene or session, the control turn
does not). `scripts/score/score_laion_ev.py` (LAION's Whisper-Base emotion / voice
model, same three modes) adds two more: its 40 emotion intensities (`L-emo`) and
nine affective delivery dimensions such as warm vs cold and serious vs humorous
(`L-tone`), both as display z-scores. Failed generations — runaways and
generations stopped at the length cap (`generation_report.json`), audio in which
the ASR recovers none of the line's words, missing wavs — are left out of every
measure pair by pair, and every table row carries each arm's failure rate in a
`failed` column. Items whose target recording shares audio with a context turn
(5 MELD items, cut with a neighbouring utterance inside) are left out. Every
distance is shown in % of the set's chance distance (the mean distance between
two different real recordings: 0 = the real recording, 100 = no closer than an
unrelated real turn). By default the script prints a one-screen summary — per
set and model, the gain from context and from its content over all items, and
the tone following of the real recording and of each model with and without
the context; `--full` adds every comparison by subset with intervals, p-values
and the share of items on which the first arm is closer (`better`). For a
larger sample, `multidialogroll` (clean
only, not in the default cross) makes every usable turn of `multidialog`'s 220
windows a target with its own real history: the 220 base targets (same prompts
and control contexts) plus 365 context turns, 585 items in 220 conversations,
gold = the turn's acted label (unbalanced; "curious" turns count only for the
A/V/D and JS measures). The analysis covers it by default, pooling each set over
the reference conditions it was built in, and resamples whole conversations.
`scripts/analysis/confirm_tone_following.py` is the locked confirmatory test that came
out of this exploration: does hearing the dialogue make a model follow the tone
of the turn before its line? Its primary statistic is each model's context gain
— tone following with the real context minus without it, item by item, a failed
generation removing the item from both arms — on LAION tone and LAION emotions
(co-primary, Holm over the two per model, `*` = adjusted p < 0.05), clean
reference condition, all items; the real recording's following is reported as
a ceiling only. It runs on `dialogueroll` (the confirmation: 2,000 of the
~4,800 usable turns of MELD dev + train, several per conversation, clean only,
no turn of the test split — `scripts/prep/acquire_meld.py` fetches all three
splits), on `dialogue` (the 173 usable test-split items it was designed on,
for reference) and on `multidialogroll` (the negative control).
`assets/locks/tone_following.json` (written once with `--write-lock`, before
the confirmation generations were scored) records the sha256 of the analysis
code; every report states whether it ran the locked code.
`scripts/analysis/check_channel_copying.py` is a post-lock check on the same sets and
statistics, outside the lock: it confirms neither probe contains a noise or
quality score, measures the context gain on LAION's background-noise and
recording-quality scores alone (copying the scene's recording conditions), and
repeats the tone gains with those scores linearly regressed out, fitted on the
real recordings. On the MELD confirmation CSM-turns copies recording conditions
(+7.3 points, as strongly as the real recordings follow them) and about half of
its tone gain goes with it; Sesame barely copies; all four gains stay positive
after the regression. `scripts/analysis/replicate_tone_following.py` repeats the test on
`cottts` (the CoT-TTS English evaluation split: 400 lines from films, TV and
radio dramas, `scripts/prep/acquire_cottts.py` and `scripts/prep/transcribe_cottts.py`):
Sesame replicates, CSM-turns does not. The dialogue arm is archived, not a
benchmark dimension — the effect is about a tenth of a standard deviation and
LAION's tone probe responds to the recording room more than to the delivery;
[docs/dialogue_tone_following.md](docs/dialogue_tone_following.md) has the
results, the failed audio-editing controls and the design a usable test would
need.
`homograph` is graded by pronunciation (`gop.txt`, written by
`scripts/score/score_gop.py`): the share of generations read in
the sense the text intends. WER alone cannot see the wrong reading of a heteronym —
both are spelled the same. The instruments are EXC (the word's vector against the
centroids of mined in-the-wild human recordings of each sense; since 2026-12-11 on
Whisper large-v3 layer 28 with a whitened-centroid decision, in English and Chinese,
after a forced-reading control showed the earlier setup accepting wrong readings; docs §10)
and a CTC forced choice on PhoneticXeus; the literature review, method, measured win/loss tables
and limits are in [docs/pronunciation_gop.md](docs/pronunciation_gop.md). The grade
is a choice between the readings: the instruments' `neither` answer for an atypical
word was dropped (English 2026-12-06, Chinese 2026-12-07; docs §8) and is left for a
word that cannot be located in the audio. EXC has recordings for 137 of the 143
English homographs of the set (1,464 of 1,500 items) since 2026-12-07; an item of
the other six is not graded (docs §9). Since 2026-12-13 a word gate grades only the
102 English words on which the grader answers a forced-reading control right both
ways (1,079 items; the items of the other 41 words carry `excluded` and are NA;
`assets/gop/homograph_word_gate_en.json`, docs §11.6). Chinese is graded by EXC where
the two readings differ in their segments (296 pairs) and, since 2026-12-13, by a
pitch-only tone instrument where they differ in tone only (454 pairs, of which the
six validated tone pairs are graded and the rest are NA; `utils/tone_zh.py`,
docs §11.7); Japanese by kana transcription (kana-whisper must hear the
gold reading on the target span; docs §7). French and Russian were tried and dropped:
their validation missed the bar (docs §7). `names` is graded since 2026-12-12 on 394 of its 1,500 names (forced choice on one token between authored accepted readings and the likely misreading, kept only where a known-answer check shows the grader hears both; docs §11.9); an earlier pronunciation grade for names was dropped as too noisy.
The gold (sense, ARPAbet and IPA for heteronyms; origin, native-script name and IPA
for names) is stored in each set's `provenance.json`, and the listening room shows
the grade and the gold under the target. `joyo` leads with the share of items whose
target kanji is heard exactly, scored by the benchmark's own toolkit
(`scripts/score/score_joyo.py`; metrics in its own venv `~/.venvs/joyo`: transformers < 5,
torch ≤ 2.9): kana-whisper transcribes into katakana and Kana-CER is the CER of the
target kanji's reading span. The two Whisper models are served with vLLM by default,
about 6× faster than the toolkit's transformers pipeline; `--asr-backend transformers`
reproduces the pipeline for numbers comparable with published ones. The cell then gives
Kana-CER capped at 1 per item, the exact share on kanji with more than one reading,
Sent-Kana-CER, whisper-large-v3-turbo CER and the benchmark's uncapped Kana-CER
(`joyo.txt`, `joyo_scores.jsonl`, the toolkit's files in `joyo_eval/`). The uncapped
mean is dominated by a few looping generations and moves with the ASR backend; the
first two numbers do not. The toolkit drops an item without a transcription from its
mean; `joyo.txt` adds coverage and counts such an item as wrong. A Zonos2 server embeds each request's
prompt on CPU inside its event loop and so serves one request at a time; for a set
this large, `slurm/zonos2_set_job.sh` embeds each distinct prompt once with the
server's own code (`scripts/prep/zonos2_speaker_cache.py`) and sends the vectors
(`generate_zonos2.py --speaker-cache`): same conditioning, batched generation.

Whole cross in three commands (`slurm/submit_condition_cross.sh` writes the
unit TSV and packs 8 units per GPU node, one unit per GPU; units are idempotent,
so a preempted block costs only its unfinished units). With no system named it
runs the fixed roster (`assets/roster.json`, `utils/roster.py`): what each
system runs (its languages; the preset voice skips the clone families `vbsent`,
`emotionx`, `emotion`) and how many draws (3 on `entityx nsw norm normcase
homograph joyo irregular irregular_hard` for seeded systems, else 1; draw k samples with seed k−1, draw 1
is `results/<sys>/<set>/`, draws ≥ 2 are `results/_draws/run<k>/<sys>/<set>/`):

```bash
python scripts/prep/build_eval_sets.py --all           # every condition set
bash slurm/submit_condition_cross.sh generate          # every roster system, every draw
bash slurm/submit_condition_cross.sh score             # every decode dir
python scripts/results_doc/build_conditions.py         # -> RESULTS_CONDITIONS.md
```

One whole node runs it end to end: `slurm/cross_node_job.sh` (`gpu` partition,
8 GPUs) runs each GPU phase as a work queue — eight workers, one per GPU, each
starting its server once (TTS for generation, ASR for scoring;
`slurm/slot_hooks/`) and pulling units until none is left, so a
long harness set never idles the other GPUs — and exits nonzero if any leaf is
still missing audio. Each GPU slot gets its own 8-port window of the job's port
range (`slurm/lib_slurm.sh`: TTS, a second TTS port, Qwen3-ASR, Whisper, omniASR,
Parakeet). `slurm/cross_dev_job.sh` does the same serially on one `dev` GPU. Both
resume where a cut job stopped; `CROSS_SYSTEMS` narrows them to some systems.

```bash
CROSS_SYSTEMS="omni_voxcpm2" sbatch --export=ALL slurm/cross_node_job.sh
```

`scripts/gen/run_system.sh` maps a system name onto its generator. Cloning systems
are `zonos2_accurate` (its server's NeMo text normalizer on and accurate mode on, both
the server defaults; named `zonos2` until 2026-12-07), `zonos2_notn` (the same with the
normalizer off, `--text-norm false`), ZONOS3 Mini as `zonos3-mini_<mode>` and
`zonos3-mini-notn_<mode>` (the round-2 GRPO checkpoint below), and any
vLLM-Omni model in
`scripts/gen/omni_models.sh` as `omni_<key>` (next to its published `clean`
rows), each run with the registry's
published clone policy: Qwen3-TTS from the speaker x-vector only, VoxCPM2
without the reference transcript (`RESULTS_CURRENT.md` §1b). `kokoro` is the
preset-voice, deterministic baseline. The 60k-step ZONOS3 LM run in-process
(`--sys zonos3` / `zonos3_notn`, `scripts/gen/run_zonos3_inproc.sh`) left the roster
on 2026-12-07; what it produced is filed as `zonos3-mini-step60k_reference` and
`zonos3-mini-step60k-notn_reference`.

An internal ZONOS3 Mini checkpoint is run the way ZTTS2-Eval evaluates
one: a minisgl HTTP server (`scripts/gen/serve_zonos3.sh`) and its client
(`scripts/gen/generate_zonos3.py`; reference prefix or speaker embedding,
release sampling, server text normalization on where the server has a
normalizer, `--no-text-norm` to send the text raw), written to
`results/<system>_<mode>/<set>/`. The round-2 GRPO
checkpoint is ZONOS3 Mini and is on the roster as four systems,
`zonos3-mini{,-notn}_{reference,embedding}` (named
`ZONOS3 Mini release checkpoint{,-notn}_<mode>` until 2026-12-07); `scripts/gen/run_system.sh`
drives them like any other system (a packed generation worker starts one server
per GPU in `slurm/slot_hooks/generate.sh`, a lone unit starts its own). The
checkpoint (`ZONOS3 Mini release checkpoint`) runs on the Zonos3 minisgl tree pinned at `2c78070`
in `third_party/` (`$ZONOS3_ENV` points the site env's code path
at it) with the environment of its release rows. Those rows record runtime
`65ccd72`, but that tree carried the uncommitted rate-bucket change `2c78070`
committed: a clean `65ccd72` cannot load the checkpoint (31 rate rows against 11),
and the pinned `2c78070` reproduces 64 release `clean/en` wavs bit for bit, at 64
concurrent requests as at the release's 16. `$ZONOS3_ENV (configured in .env)` sets
the server environment (each variable only when unset).

```bash
# clone your zonos3-minisgl checkout into third_party/ or set ZONOS3_HOME in .env
git -C third_party/zonos3-minisgl-2c78070 sparse-checkout set minisgl
git -C third_party/zonos3-minisgl-2c78070 checkout 2c78070
bash scripts/gen/run_system.sh --sys zonos3-mini_embedding --task entityx_clean \
    --test-set en --out-root results/zonos3-mini_embedding --gpu 0 --port 1919
```

(`git clone` from another user's repository needs `safe.directory` in a global
config, e.g. `GIT_CONFIG_GLOBAL` pointing at one that sets it.)

The submitter knows how each family is generated and graded, so nothing is
per-family on the command line. Units that `scripts/gen/cross_rules.sh` marks —
every `oration_*` set (multi-minute speeches) — are generated through the
default long-form harness (`scripts/gen/generate_longform_harness.py`: sentence
units of ≤ 400 characters, one request each, stitched with 250 ms pauses —
identical for every system) and scored by the chunked long-audio WER scorer
(`scripts/score/score_longform_wer.py`, ≤ 28 s segments cut at silences, same text
prep as every other set); speaker similarity (as-heard and clean-ref) and
SOTA-MOS are scored on those same segments and averaged per item
(`scripts/score/score_longform_segments.py`, per-segment rows kept in
`*.segments.txt`), since the utterance-level scorers are not built for
minutes-long files; `vbsent_*` adds cross-recording similarity (`xrec`);
`entityx_*` the entity match; `nsw_*` the value grade (`scripts/score/score_nsw.py`;
English through `scripts/score/score_norm.py` first); `norm_*` / `normcase_*` the
span accuracy on the written and the spoken (Parakeet) transcripts
(`scripts/score/score_norm.py`); `emotionx_*` and `emotion_*` the
emotion2vec+ match (`scripts/score/score_emotion.py`, run in `~/.venvs/emotion2vec`
from `scripts/setup/setup_emotion_env.sh`). Emotion prompt ceilings — emotion2vec+ on
the prompts themselves, per prompt condition, which also gate the emotion
tables — are computed once per set with
`score_emotion.py --prompts data/<emotionx|emotion>_<ref>/<lang>`.

**Runaway generations** get a label of their own. `utils/runaway.py` judges
every generation's length against its text (the leaf's median speaking rate
× the item's letters/characters; harnessed items unit by unit): ≥ 3.5× and
≥ 10 s, ≥ 2.5× and ≥ 25 s, or stopped at the request's length cap with a text
that needed less than half of it. Both WER scorers write an ASR failure on a
runaway as `<UNSCOREABLE:RunawayGeneration>` instead of the
`APITimeoutError` it caused (the row is maximum error either way), the `.wer`
footer gains `N_RUNAWAY:` and `N_TRUNCATED_AT_CAP:`, and the per-item report
is `generation_report.json` in the generation leaf. Leaves scored before the
label existed are backfilled by `scripts/score/relabel_runaways.py`, which refuses
to keep any leaf whose numbers would move. After a matcher change,
`score_entity_match.py --regrade` re-grades from the kept transcripts without
the ASR.

`CROSS_SETS` / `CROSS_LANGS` narrow the run, `CROSS_DRAWS` caps the draws;
`CROSS_DRYRUN=1` prints the `sbatch` line instead of submitting. Opt-in sets
(not in the default list): `entity` (the 120-item instrument-validation set
behind `RESULTS_ENTITY.md`), `nonverbal`, and the archived `dialogue` /
`multidialog` families. Rebuild authored carriers from drafts with
`.venv/bin/python -m utils.entity_carriers freeze <drafts_dir> assets/entity/entityx_carriers.jsonl`,
`python -m utils.nsw_carriers freeze assets/nsw/drafts/<lang> assets/nsw/carriers_<lang>.jsonl --lang <lang>`
and `python -m utils.name_carriers freeze assets/names/drafts assets/names/carriers.jsonl`
(each module's `check` validates one draft).

The individual steps, if you want one leaf rather than the cross:

```bash
# entity family: match rate (not WER). Uses the same ASR client as the WER
# scorer; writes entity_match.txt beside the wavs, with per-category rates,
# their Wilson 95% intervals, the partial-credit edit rate and the matcher
# version, and entity_match.items.jsonl (one record per item).
.venv/bin/python scripts/score/score_entity_match.py \
    --data data/entity_clean/en --decode results/zonos2_accurate/entity_clean/en

# norm / normcase / nsw (en) families: span accuracy (not WER), regraded from the WER pass's
# transcripts (wav_res_ref_text.wer.raw; --transcribe runs the ASR if absent).
# Writes norm_eval.json / norm_eval.txt (per-class rates with Wilson 95%
# intervals, value vs. wording errors, carrier WER, scorer digest, ASR id) and
# norm_review.jsonl (spans no reading or judge label covers yet).
.venv/bin/python scripts/score/score_norm.py --decode 'results/*/norm_clean/en' \
    --queue-out assets/norm/review_queue.jsonl --table
# settle the review queue: an LLM judge on any OpenAI-compatible endpoint, or
# labels made elsewhere; a stratified sheet for the human calibration subset
.venv/bin/python scripts/score/adjudicate_norm.py judge --queue assets/norm/review_queue.jsonl
.venv/bin/python scripts/score/adjudicate_norm.py import --labels my_labels.jsonl --judge human:XX
.venv/bin/python scripts/score/adjudicate_norm.py sample --queue assets/norm/review_queue.jsonl \
    --n 60 --out calibration_sheet.jsonl
.venv/bin/python scripts/score/adjudicate_norm.py calibrate --human calibration_sheet.jsonl
# second, spoken-form transcript (Parakeet-CTC writes words, never "$100" / "No. 1"):
# norm_eval.spoken.*, and the two channels side by side (docs/norm_eval.md,
# "Spoken-form ASR")
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/score/serve_parakeet.py --port 8013 &
SPOKEN_ASR_BASE_URL=http://127.0.0.1:8013/v1 .venv/bin/python scripts/score/score_norm.py \
    --asr spoken --transcribe --decode 'results/*/norm*_*/en'
.venv/bin/python scripts/analysis/compare_norm_asr.py 'results/*/norm*_*/en' --by-system

# entity family, instrument checks (docs/entity_eval.md): a second recogniser
# (Cohere Transcribe on vLLM, entity_match.cohere.*), the ASR ceiling on
# spelled-out items and on SNuC's human-read codes, and k repeated generations
# for pass@k / pass^k -- the GPU side is one dev job.
.venv/bin/python scripts/prep/build_entity_ceiling.py          # data/ceiling_entity/en
.venv/bin/python scripts/prep/build_entity_ceiling.py --source snuc   # data/ceiling_snuc/en
sbatch slurm/entity_protocol_job.sh
.venv/bin/python scripts/results_doc/build_entity.py      # -> RESULTS_ENTITY.md

# degraded-reference sets: rescore speaker similarity against the CLEAN prompt
# (spk_simi_scores.txt stays the as-heard number; this writes .cleanref.txt), and
# vbsent against the prompt speaker's held-out recording (.xrec.txt)
bash scripts/score/score_cleanref_sim.sh \
    --data data/vbsent_tel/en --decode results/zonos2_accurate/vbsent_tel/en
bash scripts/score/score_cleanref_sim.sh --data data/vbsent_tel/en --decode results/zonos2_accurate/vbsent_tel/en \
    --ref-scp data/vbsent_tel/en/spk_ref_wav.scp --out spk_simi_scores.xrec.txt

# nsw: value accuracy per item (nsw_eval.items.jsonl, nsw_eval.txt)
.venv/bin/python scripts/score/score_nsw.py --data data/nsw_clean/de --decode results/zonos2_accurate/nsw_clean/de

# emotion family: CV3-Eval's emotion2vec+ protocol (scripts/eval_emotation.py:
# iic/emotion2vec_plus_large, utterance argmax over 9 labels, 16 kHz, 30 s cap,
# failure -> unk, classification_report for high/low/all), reference emotion and
# level from provenance.json. Runs in its own venv, built once (idempotent) by
# scripts/setup/setup_emotion_env.sh; EMO_PY defaults to ~/.venvs/emotion2vec/bin/python
# (the script re-execs itself there if started from another interpreter).
# Writes emotion_match.txt + emotion_scores.jsonl beside the wavs.
EMO_PY=${EMO_PY:-~/.venvs/emotion2vec/bin/python}
$EMO_PY scripts/score/score_emotion.py \
    --data data/emotionx_gsm/en --decode results/zonos2_accurate/emotionx_gsm/en
# prompt ceiling: emotion2vec+ on the set's own (condition-degraded) prompts
# -> data/emotionx_gsm/en/prompt_emotion.txt (the emotion tables' gate)
$EMO_PY scripts/score/score_emotion.py --prompts data/emotionx_gsm/en

# the tables: one per question (reading, prompt robustness, comparability)
python scripts/results_doc/build_conditions.py      # -> RESULTS_CONDITIONS.md
```

What the previous design (14 text families × five prompt conditions `clean tel
opus gsm short`, one generation per item; its leaves are under
`results/_superseded_2026-11-07_redesign/`) showed, and why the cross is now
split by question: ZONOS2,
Qwen3-TTS 1.7B and VoxCPM2 across the 50 sets that are not orations; Kokoro as
the preset-voice baseline on the clean ones. Pooled numbers
below are paired by
item over the 1,260 items the three cloning systems share:

* **VoxCPM2 copies the prompt's channel into its own output.** Its generations
  from GSM and telephone prompts score 8 points higher as-heard than clean-ref
  (ZONOS2 5, Qwen3 4–7), and its MSR-UTMOS (the MOS predictor before 2026-10-30)
  falls with the prompt — 3.27 clean, 2.95 G.711, 2.71 GSM — where ZONOS2's barely
  moves (3.32 → 3.30 / 3.20).
* **Prompt degradation costs identity, not intelligibility — except for
  VoxCPM2.** A telephony, GSM or 3-second prompt costs ZONOS2 9.3
  / 11.1 / 8.9 clean-ref points and Qwen3 7.2 / 9.3 / 5.5, while WER stays
  within about a point (`sent`/en, ZONOS2: 3.23 clean → 3.05 / 2.72 / 3.19).
  Opus at 24 kbps is transparent for both. VoxCPM2 instead clones *better*
  from the Opus copy of a prompt than from the clean FLEURS-R original (+6.8
  pooled, +11.7 on `sent`/en) and loses almost nothing to G.711 (−0.7) or GSM
  (−2.0). The clean prompts make it lose the voice on a subset of items — 131
  of 600 English sentence-family items (160 of all 1,260) are more than 20
  points better from the Opus prompt, and the 66 below 45 from the clean
  prompt sit a median 3.2 semitones off the prompt's pitch. It follows the
  prompt, not the draw: regenerating those 66 twice from the same clean
  prompts left 25 below 45 both times (mean 46 against 69 from the Opus
  copy). Why remains open; the gap correlates only with the prompt's energy
  above 6 kHz (Spearman +0.19), which Opus attenuates by 5 dB.
* **Reading entities: Qwen3 reads them best; letter codes and phone numbers
  are where systems differ.** On clean audio Qwen3 matches 86.7% of entities,
  Kokoro 84.2%, ZONOS2 83.3% and VoxCPM2 58.3%. ZONOS2 misses 4/20 letter codes
  (it drops the tail of long codes and confuses B/V); Kokoro 7/20 codes and
  7/20 phone numbers; VoxCPM2 16/20 phone numbers (partial or garbled digit
  runs) and 11/20 money amounts. ZONOS2's 12/20 addresses are house numbers
  read as cardinals ("four thousand nine hundred thirty-five Main Avenue"),
  which the grader counts as misses; Qwen3 and VoxCPM2 miss 6/20 each. Whether
  that reading is acceptable is not yet decided. **Dates are under-graded:** 18
  of the 19 date misses across the four systems are correct readings ("March
  fifth, two thousand four") that the digit-string fallback rejects — all of
  ZONOS2's 4 and Kokoro's 5, 9 of VoxCPM2's 10 (Qwen3 has none). A degraded
  prompt moves the rate by a few points.
* **The runaway is ZONOS2's failure, not the task's.** 3.8% of ZONOS2's
  generations across the cross (237 of 6,300 items) run far past their text — a
  fragment, then non-speech the ASR hears
  as "嗯", sometimes up to the 47.5 s length cap. On the same 6,300 items:
  Qwen3 18 (0.3%), VoxCPM2 9 (0.1%), Kokoro 0 of 1,260. It concentrates in
  Chinese: 4.8% of ZONOS2's `sent` sentences, and 27% of its `longform`
  passages contain a runaway sentence (Qwen3 at most 3 of 120 in any prompt
  condition, VoxCPM2 at most 1). That is most of ZONOS2's Chinese long-text
  error: passages without one read at 5.0% WER, passages with one at 21.8%.
  Telephone-band prompts suppress it — `longform`/zh passages with a runaway
  fall from 44 (clean prompt) to 18 (G.711), and WER from 11.2% to 6.3% — a
  ZONOS2 effect: Qwen3 (3.6–3.9%) and VoxCPM2 (3.7–4.1%) are flat across
  prompt conditions.
* **Kokoro's Chinese long-text failure was its input length, not its reading.**
  Given a whole 250–400-character passage it truncates (53.5% WER); given the
  same passage a sentence at a time through the default harness it reads it
  at 4.2% WER — level with Qwen3 (3.7%) and VoxCPM2 (3.9%) on the same harness.
* **Emotion carries over best in VoxCPM2 and Qwen3, and phone prompts cost
  it.** emotion2vec+ hears the prompt's emotion in 55.3% (VoxCPM2) and 54.7%
  (Qwen3) of English generations from clean prompts, against ZONOS2 38.7% and
  Kokoro 25.3%; in Chinese VoxCPM2 51.3%, ZONOS2 36.7%, Qwen3 36.0%. GSM
  prompts cut it for the two leaders (English 44.0% / 38.7%), as they cut the
  emotion2vec+ ceiling on the prompts themselves (79.3% → 48.7%).

### ZONOS3 Mini and the LACI guardrail (`oration_clean/en` study)

`zonos3` is the 60k-step LM (`lm/mect_60k`, the LM of the 2026-10-22 release package;
not the round-2 GRPO weights of the `zonos3-mini_*` rows) run in-process through
`zonos2.tts.llm.TTSLLM` from the `bingua2-z3m-laci` worktree (the frozen-arch
release runtime plus generic alignment-probe hooks, `python/zonos2/tts/align_probe.py`).
`bash scripts/gen/run_zonos3_inproc.sh` sources `$ZONOS3_ENV` and writes
`<out-root>/<task>/<lang>/{wavs,codes,gen_meta.json}` (default out-root
`results/zonos3-inproc`, `results/zonos3-inproc_laci` with `--laci true`; the
condition cross passes `results/zonos3`); one request per item with the
release ZTTS2-Eval policy (T 0.75, top-k 80, top-p 0.69, repetition 96 × 2.4 on 6
codebooks, CFG 1, raw reference prefix, 0.2 s codec-silence prefill, text normalization
on, `--text-norm false` turns it off), decoded in CUDA graphs (token-identical to eager
decode; `--eager true` turns them off). As a harness system
(`generate_longform_harness.py --sys zonos3 [--seed S]`) it gets the same ≤ 400-char
units as every system.

**LACI** (Localized Attention-Constrained Inference, arXiv 2609.16989) is
`--laci true`: the alignment heads' attention over the text is read at every decode
step; a skipped token bin, a stalled reading or an early EOS rolls the request back to
the failure onset, reseeds (`seed + 1000·retry`) and regenerates under an ACI hard
attention mask until the detection point is passed, ≤ 8 retries; generation stops once
the last bin has been read. It runs inside the ZONOS3 scheduler (`zonos2.tts.laci` in the
worktree): the readout runs batched inside the decode graphs and reaches the detector with
the sampled tokens, a rolled-back request re-joins the running batch at once as a
continuation of the same request, and only steps under an ACI mask can fall back to eager
(`scripts/analysis/laci_bench.py` measures the per-step cost). The server runs the same code:
start it with `--laci-heads en_us=<heads.json> cmn=<heads_zh.json>` (FA attention, TP 1,
speaker / emotion CFG 1) and send `"laci": true` on `/tts/generate` or `/v1/audio/speech`.
Only rows no later rollback can rewrite leave the scheduler, so streamed audio trails
generation by about one text bin; a rare deeper rollback (a regeneration's own, or a bin
its replay now counts as skipped) restarts at the first unsent row and is marked
`clamped` in the record. `scripts/prep/laci_discover_heads.py` picks the heads
(`assets/laci/zonos3_mini_mect60k_heads.json`: layer 7 heads 11, 14, 4 and layer 3 head
6). The study is `sbatch slurm/laci_zonos3_oration.sh` — arms `zonos3_whole`,
`zonos3_laci`, `zonos3` (harness) × seeds 0–2 under `results/_laci_zonos3/` — and
`scripts/analysis/laci_report.py` writes `results/_laci_zonos3/report/report.{md,json}` (mean and
worst-of-3 WER_CLIP, skip / hallucination counts, runaways, speaker similarity, MOS,
LACI overhead). The first runs — English on the old set (ZTTS1's 40 speeches), Chinese
(`LACI_LANG=zh`) on the draw before the author-balanced redraw — are kept under
`results/_superseded_2026-10-25/`; the harness skips unit wavs that already exist, so a
rerun needs an empty `results/_laci_zonos3{,_zh}/`.

### Coreset panels — the same numbers for 1/10th the compute

Running the full benchmark is 68k generations on the Clean set and 58k on the
In-The-Wild set. Smaller **panels** estimate the same scores from a weighted
subset, selected from the historical system × item result matrix and validated by
holding out entire model families:

| Panel | Task name | Items | Purpose |
|---|---|--:|---|
| Clean Mini | `clean_mini` | 3,500 | estimate the full Clean score (35 languages) |
| Clean Delta | `clean_delta` | 200 | detect a change between checkpoints (35 languages) |
| ITW Mini | `in-the-wild_mini` | 2,000 | estimate the full In-The-Wild score (48 languages) |
| ITW Delta | `in-the-wild_delta` | 200 | detect a change between checkpoints (48 languages) |

The **Clean panels are frozen**: they were selected on ZTTS2-Eval's MSR-UTMOS-scored
runs over the original 35 Clean languages (`CLEAN_PANEL_LANGS`; the 13 languages
added in 2026-11 have no panel), and their `mos` validation values are MSR-UTMOS
numbers. On held-out model families they estimated the full ZTTS2-Eval Clean set to
within 0.29 WER_CLIP, 0.20 speaker similarity and 0.007 MSR-UTMOS; quoting the shipped
panel's bootstrap CI, the full-set value fell inside it in 52 of 57 system × metric
estimates against a nominal 95%. The **In-The-Wild panels** are selected from the
YODAS3 system × item matrix of ten ZTTS3-scored systems by the same pipeline, which
exports them to
`data/in-the-wild_mini/` and `data/in-the-wild_delta/` (with the panel's subset of
`target_wav.scp`). On held-out model families the Mini panel estimates the full
In-The-Wild set to within 0.28 WER_CLIP, 0.17 speaker similarity and 0.005 SOTA-MOS,
and its bootstrap CI covered the full-set value in 28 of 29 system × metric estimates
([RESULTS_CORESET.md](RESULTS_CORESET.md)). On the
In-The-Wild set a panel estimates the prompt similarity, not the held-out one.

They are ordinary task directories, so nothing in the pipeline changes:

```bash
bash scripts/gen/run_omni.sh --model qwen3-tts-0.6b --task clean_mini --test-set en
bash scripts/score/run_score.sh --decode-dir results/omni_qwen3-tts-0.6b/clean_mini --test-set en

# weighted estimate of the FULL benchmark score, with a bootstrap CI
python scripts/coreset/score_panel.py --decode-dir results/omni_qwen3-tts-0.6b/clean_mini
```

Method, accuracy, and — importantly — the limits (Mini panels resolve tiers, not the
frontier; Delta panels estimate differences only) are in
[docs/coreset.md](docs/coreset.md), with the validation tables in
[RESULTS_CORESET.md](RESULTS_CORESET.md). Rebuild with `bash scripts/coreset/run.sh`
(offline, CPU-only — it reads the per-utterance scores already in `results/`;
`CORESET_SETS` picks the sets and defaults to `itw`, since the frozen Clean panels
cannot be re-exported): `build_matrix.py` assembles the system × item matrix
(`assets/coreset/matrix_<set>.npz`; `--verify` reproduces the published RESULTS
tables from it), `denoise.py` low-rank-shrinks item fingerprints, `panel_select.py`
holds the selectors and coverage quotas, `validate.py` / `validate_delta.py` run
leave-family-out and matched-pair power validation, `export_panel.py` writes a panel
as a runnable `data/<task>/` directory, and `score_panel.py` turns a panel run into a
weighted estimate of the full score.

Current numbers are in [RESULTS_CURRENT.md](RESULTS_CURRENT.md).

> **Reproducibility:** the benchmark is defined in one place,
> [`utils/benchmark.py`](utils/benchmark.py): `BENCHMARK_VERSION`, the language
> baskets, the ASR routing table, and the pinned revisions of the *scoring* models
> (Qwen3-ASR and Whisper-large-v3 weights, the omniASR package version, the MECT-B2
> embedder id, the SOTA-MOS Hugging Face revision, mHuBERT-147, Silero VAD). The
> MECT-B2 code commit (`976f462`) and weight revision (`7384b15`) are pinned in
> `utils/mect_embedder.py`, the SOTA-MOS code (`sotamos` commit `72771fbc1`) in
> `scripts/setup/setup_sotamos_env.sh`. Every score file is stamped with the version
> and scorer it came from, and `scripts/results_doc/build_results.py` refuses
> unstamped or stale inputs (leaves may be listed in
> `scripts/results_doc/excluded_leaves.txt`). The *generation* model ids in
> `scripts/gen/omni_models.sh` are best-effort and unpinned — pin them to a Hugging
> Face revision (`<id>@<commit>`) and record the revision if you need to reproduce a
> specific row of `RESULTS_CURRENT.md`. The CUDA 12.9 wheel pins in `pyproject.toml`
> can be retargeted to another CUDA build (see the comments there).

## Citation

ZTTS3-Eval builds on [ZTTS2-Eval](https://github.com/Zyphra/ZTTS2-Eval) (introduced alongside ZONOS3
Mini), the CV3-Eval / CosyVoice 3 subset design, and FLEURS-R / YODAS3 data (VoxBlink2
for the nonverbal clips). If this benchmark is useful, please cite:

```
@misc{ztts3eval,
  title={{ZTTS3-Eval}: Reading and Prompt Robustness in Multilingual, In-the-Wild Zero-Shot TTS},
  author={Zyphra},
  year={2026},
  howpublished={\url{https://github.com/Zyphra/ZTTS3-Eval}},
}

@misc{ztts2eval,
  title={{ZTTS2-Eval}: A Multilingual, In-the-Wild Zero-Shot TTS Benchmark},
  author={Zyphra},
  year={2026},
  howpublished={\url{https://github.com/Zyphra/ZTTS2-Eval}},
}

@misc{zyphra2026zonos3mini,
  title     = {ZONOS3 Mini Technical Report},
  author    = {Gabriel Clark and Sofian Mejjoute and Mohamed Osman and George Close and Beren Millidge},
  year      = {2026},
}

@misc{zyphra2025zonos,
  title     = {Zonos V2 Technical Report},
  author    = {Gabriel Clark and Sofian Mejjoute and Mohamed Osman and George Close and Beren Millidge},
  year      = {2026},
}

@article{du2025cosyvoice,
  title={CosyVoice 3: Towards In-the-wild Speech Generation via Scaling-up and Post-training},
  author={Du, Zhihao and Gao, Changfeng and Wang, Yuxuan and Yu, Fan and Zhao, Tianyu and Wang, Hao and Lv, Xiang and Wang, Hui and Shi, Xian and An, Keyu and others},
  journal={arXiv preprint arXiv:2505.17589},
  year={2025}
}

@article{ma2024fleursr,
  title={{FLEURS-R}: A Restored Multilingual Speech Corpus for Generation Tasks},
  author={Ma, Min and Koizumi, Yuma and Karita, Shigeki and Zen, Heiga and Riesa, Jason and Bapna, Ankur and Rosenberg, Andrew},
  journal={arXiv preprint arXiv:2408.06227},
  year={2024}
}

@inproceedings{chen26d_interspeech,
  title     = {{YODAS v3: Over 1 Million Hours of High-Bandwidth, Stereophonic, Multilingual Speech}},
  author    = {William Chen and Shinnosuke Takamichi and Sayaka Shiota and Satoru Fukayama and Samuele Cornell and Shinji Watanabe},
  year      = {2026},
  booktitle = {{Interspeech 2026}},
  pages     = {5367--5372},
  doi       = {10.21437/Interspeech.2026-386},
  issn      = {2958-1796},
}

@inproceedings{lin2024voxblink2,
  title={{VoxBlink2}: A 100K+ Speaker Recognition Corpus and the Open-Set Speaker-Identification Benchmark},
  author={Lin, Yuke and others},
  booktitle={Interspeech},
  year={2024}
}
```

## License

Code is licensed under the [Apache License 2.0](LICENSE) (Copyright 2025 Zyphra).
Third-party code and scoring models are acknowledged in [NOTICE](NOTICE). The
benchmark **data** has separate, dataset-specific terms — see
[DATA_LICENSE.md](DATA_LICENSE.md) (notably, the YODAS3 set is CC-BY-3.0, and the
ESD, MELD, CoT-TTS and nonverbal condition-set sources are non-commercial and never
committed).
