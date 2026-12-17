# Pronunciation scoring for `homograph`: GOP-SF-PC and EXC

`homograph_*` used to be graded by WER only, which cannot see the wrong reading of a heteronym. It now leads with a
pronunciation grade (`gop.txt`), produced by two instruments built here and validated head-to-head against every published
training-free GOP reimplemented on the same recognizer:

* **GOP-SF-PC**: phone-level, CTC on PhoneticXeus (segmentation-free GOP, prior normalisation, native-percentile calibration).
* **EXC**: word-level, typicality against the robust centroid of in-the-wild human recordings of the same word.

**Names were tried and dropped.** A pronunciation grade for the `names_*` sets was built alongside and removed as too noisy
(§0 item 6). The `names` text family itself is unchanged: it is still generated and graded by WER only.

**zv3 was tried and dropped.** A fifth exemplar source, the ZTTS3 training-subsample shards (15 English natural-speech sets, 7,888
heteronym and 40,223 word exemplars), moved dev EXC accuracy 0.918 → 0.931 and test accuracy 0.913 → 0.911 (EXC − CTC +0.100
[+0.075, +0.125], against +0.101 without it), at the cost of licence and provenance questions (unestablished per-dataset licences,
ASR-transcribed text, proxy speakers). It was rolled back; the banks, `instrument_en.json` and every leaf are the four-corpus ones.
The implementation is in git (`4afb74913`, reverted by `c1be04cd6`).

**French was tried and dropped.** A French `homograph` set (fr.wiktionary usage examples) was built, generated and run
through the Chinese pipeline. Its EXC validation missed the bar, and only 15 of its 60 words have both readings in speech
often enough. A deeper search found no French word list that would do better, and the CTC forced choice also missed the
bar against Blizzard 2023 listeners. The set, its staged sentences, mining, instrument, espeak lexicon and Blizzard
check were removed. The findings are in §7. The generated leaves are in `results/_superseded_2026-11-03/`, and the
implementation is in git (last commit that still has it: `ded16a4e4`).

**Russian was tried and dropped.** Once its labeler passed (Qwen ∧ MiMo, §6), Russian exemplars were mined and both
instruments validated before any set was built. EXC scored 0.758 and the CTC forced choice 0.789 against the 0.85 bar.
The mining path was removed; its data and the code that ran it are in `results/_gop_bench/exc_ru/` (§7).

**The `neither` gate was dropped: English on 2026-12-06, Chinese on 2026-12-07.** Until then a reading whose best
typicality was below 5% of the humans (EXC), or whose winning span was half flagged (CTC, English only), was called
`neither` and counted wrong. `homograph` is now the choice between the readings in both languages, and `neither` is left
for a word that cannot be located in the audio. The switch is `neither_gate` in `assets/gop/instrument_<lang>.json`. The
measurements behind the decision are English; Chinese follows it, and its own numbers were computed afterwards. Every
validation number quoted for the instrument as shipped is without the gate, and the runs with the gate are kept beside
them. The evidence, the change in every grade, where the change was carried to and what it leaves uncovered are in §8.

**EXC coverage was extended for English (2026-12-07).** Recordings were mined for 52 homographs of `homograph_clean/en`
that had none, so EXC grades 1,464 of the set's 1,500 items instead of 1,006; the rest are `NA`. The new words have no
labelled human speech of their own. They missed the held-out-speaker bar Chinese was accepted on (0.850 [0.821, 0.877]
against 0.85 on the lower bound) and beat the CTC forced choice on the same clips (0.854 against 0.721); the benchmark
owner shipped them on the second. Both checks, the words where EXC is weak, and what was left out are in §9.

**The encoder and the decision rule were changed on 2026-12-11, English and Chinese.** EXC now takes its word vectors
from layer 28 of the Whisper large-v3 encoder (English: HuBERT-large layer 18 until then; Chinese: Whisper layer 32) and
answers the reading with the higher whitened-centroid score instead of the more typical one (`exc_decision: wccn` in
`assets/gop/instrument_<lang>.json`). The reason is a control that human speech cannot provide: Kokoro speaking every
sentence of the set with each reading forced. On it the setup shipped until then accepted a forced wrong reading 35% of
the time in English and 52% in Chinese, because the word vector leans on the sentence; the new setup accepts 10% and
39%. English item accuracy falls by 2 to 8 points, Chinese rises by 0.4 to 4, and every `homograph` leaf was rescored.
Chinese characters whose readings differ only in tone are still graded mostly by the sentence. The control, every
alternative tried, the validation of the new setup and the change in the grades are in §10. Sections 0 to 9 describe
the instrument as it was built and validated before this change, and their numbers are those of that setup.

**Other languages.** §6 tries the heteronym grade beyond English, with Wiktionary standing in for WHD (exploratory). §7
builds `homograph` for Chinese, graded by EXC, and for Japanese, graded by kana transcription. It also records the
dropped French and Russian attempts.

## 0. Findings (all measured; nothing was re-selected on a test split)

1. **GOP-SF-PC does not beat the published training-free baselines.** On the Kokoro injection benchmark its phone AUC is
   0.804 against 0.873 for prior-normalised MaxLogit (Yeo et al.), delta -0.069 [-0.081, -0.057]; on speechocean762 it is 0.737
   against 0.847 (delta -0.110 [-0.126, -0.094]). Its uncalibrated score (`gop_sf_pc_nocal`, 0.813 on speechocean762) is
   competitive with the other GOP-family scores but still behind MaxLogit. The per-phone native-percentile calibration
   costs ranking power on L2 speech: everything below the native minimum ties at percentile 0. Prior normalisation
   (lambda > 0) was not selected on dev (lambda = 0, Norm on).
2. **EXC beats GOP-SF-PC at word level** on all three word benchmarks (speechocean762 PCC +0.056, AUC +0.065; Kokoro
   injection AUC +0.066; every CI above 0). **It does not beat the best CTC baseline** (`pn_maxlogit`): speechocean762 AUC
   +0.011 [-0.004, +0.026], PCC -0.033, Kokoro injection AUC -0.025.
3. **Heteronyms: EXC is clearly better than the CTC forced choice.** With exemplars mined from LibriTTS, VoxBlink2, Emilia and
   Granary and labelled by Qwen3.8-27B, EXC scores 0.913 [0.898, 0.928] on the 1,193 WHD-probe test utterances (every sense
   has a usable class, coverage 100%) against 0.811 [0.790, 0.832] for CTC: delta +0.101 [+0.076, +0.127]. By the
   pre-registered rule EXC therefore leads `homograph`, and it also grades the stress-only heteronyms CTC cannot see
   (0.902 [0.856, 0.948], n = 174). With the first-pass exemplars (frozen LibriTTS labels only) the same comparison was
   +0.016 [-0.020, +0.051] on the 75% of utterances EXC covered (`assets/gop/frozen_hom/`): the extra corpora and the larger,
   fully covering classes are what moved it. The CTC forced choice with the GOP "neither" gate equals the 2026-09
   instrument (0.7313 vs 0.7308; the gate fired on 0.04% of utterances).
4. **Coverage.** 183 of 186 heteronym-sense classes and 2,709 of 2,718 word classes have a usable exemplar class (>= 8
   exemplars from >= 4 speakers); in a homograph leaf 116 of 120 items are graded by EXC, 2 by CTC and 2 are `NA`.
5. **The heteronym labeler is used at 0.982 [0.9752, 0.9876]** (Qwen3.8-27B). The bar is on the 2.5th percentile. It was
   0.98 before the run, which this result narrowly missed. The benchmark owner then lowered it to **0.975** after seeing
   this result and the Russian one (§6), and the labeler passes that. With reasoning on (temperature 0, template-default
   effort xhigh, the configuration Russian needs), the same model scores **0.991 [0.986, 0.996]** on WHD and clears even
   0.98 (`assets/gop/qwen_validation_Qwen_Qwen3_8-27B_think.json`). The in-the-wild heteronym labels behind the shipped
   bank were made with reasoning off. The first pass, under the original bar, is preserved in `assets/gop/frozen_hom/`.
   See §5.

6. **Names were dropped as too noisy.** The names grade used EXC for the 41 of 120 names with a usable exemplar class and the
   GOP-SF-PC fallback for the other 79. Across all 656 EXC-graded name gradings (41 names × 16 scored leaves) none fell
   below the 0.05 typicality flag (lowest 0.095): typicality is `(rank + 1)/(n + 1)`, so a class with fewer than 19 human
   exemplars cannot reach 0.05 (15 of those 41 names), and the other 26 did not flag either. All 120 flagged name gradings in
   the study came from the fallback (79 names, 1,264 gradings, 9.5% flagged), whose phone scorer loses to PN-MaxLogit on every
   benchmark here, so the names headline was the fallback's rate with the EXC half contributing only passes. There was no
   name-level benchmark with known mispronunciations to say whether that was good TTS or insensitivity, the name-identity
   labels were LLM-authored without human gold, and the reading variants (en-US, origin-language, Wikidata IPA) made the
   fallback lenient. The code, mining, bank, `gop.txt` files, dashboard and explorer pages for names were removed; the
   exemplar embeddings were set aside in `results/_gop_bench/exc/dropped_names/` and the full implementation is in git history
   (last commit that still has it: `a3546df18`).

7. **Chinese, French and Russian (§7).** With exemplars mined from Emilia and VoxBlink2 and labelled by the validated
   two-labeler filter, EXC reads held-out human speakers of Chinese test words at 0.883 [0.859, 0.903] (pre-registered bar
   0.85 on the lower bound: passed; 51 of 60 words scorable). On Kokoro's own Chinese readings (known answer) it agrees
   0.753. French missed the same bar (0.833 [0.720, 0.905]; only 15 of 60 words have both readings in speech often
   enough), and the set was dropped. Russian was validated before any set was built. The labels are good (Qwen ∧ MiMo, §6)
   and coverage is not the problem (48 of 57 words scorable), but EXC reads the stress of held-out speakers at 0.758
   [0.705, 0.800], well under the bar. The CTC forced choice, under its own rule fixed beforehand, reaches 0.789 [0.745,
   0.832] on the 45 words whose readings differ segmentally, and misses too. Russian was dropped.

Grades for every `homograph_*` leaf are in `results/<sys>/<leaf>/<lang>/gop.txt` (+ `gop.jsonl`; English and Chinese), and
`RESULTS_CONDITIONS.md` leads that family with them. §2.4 lists the configuration in use.

## 1. Literature review

### Classic GOP

- **Witt & Young (2000)**, Speech Communication 30 ([doi](https://doi.org/10.1016/S0167-6393(99)00044-8)).
  - Defines GOP as the duration-normalised log posterior of the canonical phone over its forced-aligned segment, with a free phone-loop denominator.
  - Flags errors against **phone-specific thresholds**.
- HMM-era refinements:
  - lattice/N-best denominators (Song et al. 2010);
  - HMM transition probabilities (Sudhakara et al. 2019);
  - transition and duration context, "context-aware GOP" (Shi et al., Interspeech 2020).
- **Hu et al. (2013; Speech Communication 67, 2015): DNN-GOP.**
  - LPP is the mean frame log posterior.
  - GOP-NN is the log ratio between the canonical phone and the best competitor.
  - LPP/LPR vectors feed classifiers.
  - The reference implementation is Kaldi `egs/gop_speechocean762` ([recipe](https://github.com/kaldi-asr/kaldi/tree/master/egs/gop_speechocean762)): per-phone 2nd-order polynomial regression to the human score.

### Trained heads on GOP features (context only)

- **speechocean762** (Zhang et al. 2021, [arXiv:2104.01378](https://arxiv.org/abs/2104.01378)): 5,000 L2-English utterances from 250 Mandarin speakers. Five experts score at phone, word and sentence level. It is the standard benchmark.
- GOPT (Gong et al., ICASSP 2022, [code](https://github.com/YuanGongND/gopt)): phone PCC ≈ 0.61.
- Hierarchical multi-aspect models (Chao et al., Interspeech 2023): phone PCC 0.693.
- These are supervised on L2 labels and do not transfer to TTS audio.

### CTC-era, alignment-free GOP (current state of the art, training-free)

- **Cao et al., Interspeech 2024** ([paper](https://www.isca-archive.org/interspeech_2024/cao24b_interspeech.html)): self-aligned GOP-SA and alignment-free CTC GOP.
- **Cao et al., "Segmentation-Free Goodness of Pronunciation"** ([arXiv:2507.16838](https://arxiv.org/abs/2507.16838) v3, Feb 2026).
  - GOP-SF scores phone i as `log p(L_C|O) − log Σ_{L∈L_SD(i)} p(L|O)`, where slot i is replaced by any phone or by nothing. It marginalises over all segmentations.
  - It adds occupancy normalisation (GOP-SF-SD-Norm).
  - Results:
    - CMU Kids real-error AUC: 0.914, against 0.824 for GOP-Avg.
    - speechocean762 scalar poly-regression PCC: 0.450. Norm gives 0.449.
    - Feature vectors with GOPT: 0.648.
  - Code at [frank613/CTC-based-GOP](https://github.com/frank613/CTC-based-GOP) has no licence file, so we reimplement from the equations.
- **Parikh et al., "Evaluating Logit-Based GOP Scores"** (Interspeech 2025, [arXiv:2506.12067](https://arxiv.org/abs/2506.12067)).
  - Softmax posteriors are over-confident.
  - MaxLogit gives the best human PCC on speechocean762 (0.442 / 0.456).
  - Which score is best depends on the dataset.
- **Parikh et al., "Enhancing GOP in CTC-Based MDD with Phonological Knowledge"** ([Interspeech 2025](https://www.isca-archive.org/interspeech_2025/parikh25_interspeech.pdf)).
  - PP-AF: `min L_perturbed − L_original` over single substitutions and deletions.
  - Unrestricted substitutions reach PCC 0.488 / 0.502, the best published training-free number (wav2vec2-xlsr-53-espeak recognizer).
  - Hand-made confusion sets cut compute about 90%.

### Calibration and uncertainty

- **Yeo et al., Interspeech 2023** ([arXiv:2305.18392](https://arxiv.org/abs/2305.18392)): **prior-normalised MaxLogit** is the best GoP for dysarthric intelligibility. Relative gains are +5.7% (en), +3.9% (ko) and +23.7% (ta).
- **Raissi et al. 2026** ([arXiv:2609.30075](https://arxiv.org/abs/2609.30075)): native-reference phone-class geometry built from averaged SSL frames. It is label-free and correlates with proficiency (ρ −0.53 / −0.34).
- Witt's per-phone thresholds and Raissi's native reference agree: raw scores are only comparable once they are referenced to native speech.

### Exemplar / comparison-based assessment (the basis of EXC)

- **Lee & Glass**, comparison-based mispronunciation detection:
  - [SLT 2012](https://sls.csail.mit.edu/publications/2012/Lee-Ann_SLT12.pdf): DTW between a learner's and a native speaker's utterance of the same text detects word-level errors.
  - [ICASSP 2013](https://sls.csail.mit.edu/publications/2013/Lee_ICASSP-2013.pdf): the same on DBN posteriorgrams.
  - [SLaTE 2013](https://www.isca-archive.org/slate_2013/lee13b_slate.html): extended to scoring.
  - Multiple native references help. The references were recorded for the task, not mined.
- **Sanabria, Tang & Goldwater** ([arXiv:2210.16043](https://arxiv.org/abs/2210.16043)): mean-pooled HuBERT features over a word segment are training-free acoustic word embeddings that rival trained AWEs on word discrimination. Mid layers are best.
- **Sara & Chowdhury 2026** ([arXiv:2606.19910](https://arxiv.org/abs/2606.19910)): native-only discrete SSL tokens plus a token LM (surprisal) and text-guided DTW. Utterance PCC on speechocean762 rises from 0.60 to 0.66 with light calibration.
- **Gap.** No published method:
  - mines its native references ITW at scale;
  - selects them by text-side sense/identity labels;
  - or represents good pronunciation as a robust centroid over many speakers and channels.

  This makes stress observable (CTC phone recognizers have no stress symbols).

### Recognizers, G2P, encoders

- **PhoneticXEUS** (Bharadwaj et al. 2026, [arXiv:2603.29042](https://arxiv.org/abs/2603.29042)): state-of-the-art phone recognition, 17.7% multilingual PFER and 10.6% PFER on accented English. Vendored at `vendor/phoneticxeus`, class A.
- Alternatives: ZIPA ([ACL 2025](https://aclanthology.org/2025.acl-long.961/)), POWSM ([arXiv:2510.24992](https://arxiv.org/abs/2510.24992)), wav2vec2-xlsr-53-espeak-cv-ft.
- **CharsiuG2P** ([arXiv:2204.03067](https://arxiv.org/abs/2204.03067)): vendored at `vendor/charsiu_g2p`, MIT.
- EXC encoder candidates:
  - HuBERT-large (`facebook/hubert-large-ll60k`, Apache-2.0);
  - Whisper-large-v3 encoder (`openai/whisper-large-v3`, Apache-2.0 on the HF card; already cached).

### Pronunciation in TTS evaluation

- Seed-TTS-Eval and CV3-Eval use WER/CER only.
- EmergentTTS-Eval (NeurIPS 2025 D&B, [arXiv:2505.23009](https://arxiv.org/abs/2505.23009)) judges "complex pronunciation" with an audio-LLM judge, which is neither deterministic nor phone-level.
- Heteronym work is on the G2P side: Wikipedia Homograph Data (Gorman et al., LREC 2018); NeMo's RAD-TTS-aligner pipeline ([arXiv:2302.14523](https://arxiv.org/abs/2302.14523)).
- Synthesised mispronunciations have been used to *train* detectors ([Speech Communication 2022](https://www.sciencedirect.com/science/article/pii/S0167639322000863)), but never to *validate* a GOP instrument on TTS audio.
- No TTS benchmark publishes a validated pronunciation scorer.

### This repo's own evidence (retired protocol v2, evidence E24)

- The 2026-09 heteronym instrument is a full-sentence CTC NLL forced choice on PhoneticXeus. It scores **0.7308 [0.7121, 0.7492]** on 2,348 LibriTTS utterances (reproduced here: `assets/gop/whd_legacy_en.json`).
- Accuracy is 0.655 at phonemic edit distance 1.
- It is schwa-biased (`contest` 0.10). That is a class-prior bias.
- Stress-only heteronyms cannot be scored.

### Design consequences

**GOP-SF-PC** ("segmentation-free, prior-normalised, human-calibrated"):

1. GOP-SF-SD (Cao) as the base.
2. Prior normalisation (Yeo) inside the CTC graph, against the measured schwa bias.
3. Competitors drawn from the language's native-measured inventory: Parikh's restriction without hand lists.
4. Per-phone native-human percentile calibration with a fixed p1 flag (Witt, Raissi).
5. Wildcard junctions for unphonemisable words.
6. A contrastive sense decision with a GOP "neither" gate.

**EXC** ("ITW exemplar centroid"):

7. Mine human utterances of each target from 4 corpora.
8. A pinned LLM labels heteronym sense from text.
9. PhoneticXeus word alignment.
10. CMVN'd SSL-layer acoustic word embeddings.
11. Per-class geometric-median centroid, robust to label noise.
12. Typicality = the human leave-one-speaker-out distance percentile, with a fixed 5% human false-flag rate.

Hyperparameters are selected on dev splits only:

- GOP-SF-PC: λ and the Norm switch.
- EXC: encoder and layer.

## 2. Method

Everything below is implemented in `utils/ctc_gop.py` (exact CTC arithmetic, torch float64), `utils/pron.py`
(recognizer, G2P, canonical sequences, calibration, `PronScorer`), `utils/awe.py` + `utils/exc.py` (EXC) and run by
`scripts/score/score_gop.py`. `tests/test_gop.py` checks the arithmetic against brute-force path enumeration.

### 2.1 GOP-SF-PC (phone level, CTC)

PhoneticXeus (`changelinglab/PhoneticXeus@8d83dee`, 428 IPA symbols, blank = 0; ids 1–3 are never labels or
competitors) gives logits `z` and `lp = log_softmax(z)`. The canonical phones of a sentence come from
CharsiuG2P (`eng-us`) word by word or a WHD sense IPA string (heteronyms).
A word that contains a digit or gets an empty G2P output turns the junction at its position into a **wildcard**
(it absorbs any audio at zero cost).

* **Emissions.** `E[t,k] = lp[t,k] − λ·log π(k)` for `k ≠ 0`, `E[t,0] = lp[t,0]`, with `π` the native phone prior
  (FLEURS-R English, floored at 1e-4). λ = 0 is plain CTC.
* **GOP-SF-SD** (Cao et al.). For slot *i*, `GOP_SD(i) = log Z − log P_SD(i)` where `P_SD(i)` marginalises over every
  single substitution of slot *i* by a competitor phone `q ∈ Q` and over its deletion, under all segmentations. It is
  computed analytically from the forward and backward variables of the canonical graph (one loop over T for all
  slots and competitors together). `Q` = the phones whose native prior is ≥ 1e-4 (48 for English; Parikh's
  restriction without a hand-made confusion set) plus the slot's own label. `P_SD(i, l_i) = Z` is checked by the tests.
* **Occupancy normalisation** `GOP_SD_Norm = GOP_SD / Occ`, `Occ = max(1, E[frames in slot i])`. Cao et al. use filtered
  forward variables; this implementation uses the forward–backward *posterior* occupancy under the SD marginal
  (an intended difference, checked against brute force).
* **PP-AF** (Parikh et al.): `log Z − max(max_{q≠l_i} P_sub(i,q), P_del(i))`.
* **Calibration** (`scripts/prep/build_gop_calibration.py` → `assets/gop/calibration_en.json`). Odd-numbered FLEURS-R prompts
  (640 utterances, 319k frames) give, per canonical phone token, 101 quantiles of the raw score; tokens with fewer than
  50 samples use the pooled quantiles. `pct = F_token(raw)` is the human percentile. **A token is flagged when
  `pct < 0.01`.** A multi-token phone unit scores the minimum over its tokens. Held-out even-numbered utterances check the
  false-flag rate (0.0101–0.0112 for every one of the 20 configurations) and give `word_flag_k(n)`: the smallest
  number of flagged tokens such that ≤ 5% of held-out human words with *n* tokens reach it.
* **Configuration selection.** λ ∈ {0, .25, .5, .75, 1} × Norm ∈ {off, on} is selected by dev phone AUC on the Kokoro
  injection benchmark (§3, `assets/gop/config_en.json`): **λ = 0, Norm on**. Prior normalisation was *not* selected.
* **Contrastive decisions.** `PronScorer.decide_sense` picks the candidate reading with the largest sentence log
  likelihood; a 6-decimal tie is wrong; if the winner's own span is itself ≥ 50% flagged the answer is `neither`
  (wrong). That last part is the forced choice's `neither` gate, off since 2026-12-06 (§8).

Baselines, all on the same recognizer and the same Viterbi spans: `gop_sa` (mean frame log posterior, Cao 2024 /
Hu 2015), `gop_nn` (Hu 2015 / Kaldi), `maxlogit` (Parikh 2025a), `pn_maxlogit` (Yeo 2023), `gop_sf_sd`,
`gop_sf_sd_norm` (Cao 2026), `pp_af` (Parikh 2025b, unrestricted competitors), `per_align` (greedy decode and
Levenshtein match). Ablations: `gop_sf_pc_nocal` (raw score of the selected configuration), `gop_sf_pc_noprior`
(λ = 0), `gop_sf_pc_fullv` (full 424-phone competitor set).

### 2.2 EXC (word level, in-the-wild exemplar centroids)

* **Mining** (`scripts/prep/mine_pron_exemplars.py`). Text scans of LibriTTS, the VoxBlink2 enriched pickle, Emilia (EN tars, 64
  shards) and the English Granary/YODAS manifest find segments of 1–30 s containing a target exactly once. A target is a
  heteronym surface form or a benchmark word (speechocean762 vocabulary and the Kokoro-injection words, minus every WHD
  surface form).
* **Labels.** Heteronym sense: Qwen3.8-27B (`whd-sense-v1`, 0.982 on WHD's human labels, see §5) labels up to
  400 candidates per (homograph, corpus), 103,442 in all.
* **Selection.** ≤ 50 exemplars per (class, corpus) for heteronyms (≤ 30 for word classes), ≤ 3 per speaker per
  class, ordered by `sha256(target|corpus|key)`. Granary audio is fetched shard by shard (≤ 300 shards, shard deleted after
  the selected clips are cut). A class is **usable** with ≥ 8 exemplars from ≥ 4 speakers.
* **Alignment and QC.** Each exemplar is aligned with the reading that explains it best (WHD sense IPA);
  its word span is the Viterbi span extended to the midpoints of the neighbouring gaps; a first or last word ends 2
  frames (40 ms) past its own label frames (`utils.pron.EDGE_PAD_FRAMES`). Until 2026-12-07 such a word ran on to the
  clip edge and took in the leading or trailing silence; generated speech, the WHD probe and the exemplars are cut with
  the same rule (§2.4). Exemplars are dropped if the
  alignment is infeasible, the span is < 3 frames or > 2.5 s, or the span is ≥ 80% flagged by GOP-SF-PC (word absent).
* **Acoustic word embedding.** Hidden states of one encoder layer, per-clip mean/variance normalisation, the word span
  split into 4 chunks, chunk means concatenated and L2-normalised. Encoder and layer are selected on dev homographs (§3).
* **Centroid and typicality.** The class centroid is the Weiszfeld geometric median. For each exemplar, `D_c[e] =
  1 − cos(e, GM(class minus every exemplar of e's speaker))`; `typ(x) = (#{d ∈ D_c : d ≥ 1 − cos(x, GM_c)} + 1) / (|D_c| + 1)`.
  **A word is flagged when `typ < 0.05`** — by construction 5% of the humans are flagged.
* **Decisions.** Heteronym: `argmax_s typ_s` (defined only when every sense has a usable class; a tie or `max typ < 0.05`
  is wrong). The `max typ < 0.05` part is the `neither` gate: per language, off for English since 2026-12-06 and for
  Chinese since 2026-12-07 (§8).

### 2.3 Which instrument grades what (`assets/gop/instrument_en.json`; Chinese: §7)

* **homograph**: the winner of a rule fixed before the run — `exc` iff the 2.5th percentile of
  `acc_EXC − acc_CTC` on the WHD test homographs (paired, same utterances) is above 0, otherwise `ctc`. Result: `exc`
  (+0.101 [+0.076, +0.127]). Stress-only heteronyms go to EXC iff its accuracy CI has a lower bound above 0.5 (0.856),
  so they are scored too. A word EXC cannot decide (a reading without a usable exemplar class) was graded by the CTC
  forced choice until 2026-12-07; it is `NA` since (`ctc_fallback: false`). On the 1,500-item `homograph_clean` that
  fallback graded 462 of 1,468 gradable items (31%, 52 words), none of them validated (none in the LibriTTS check;
  the WHD test homographs are all EXC-graded; 2 items of the 120-item Kokoro set), and it was one-way on 24 of
  the 52 words across systems: every com-/con- noun was heard as the verb (`combine` 0 of 30 noun items), as it
  already was on human speech (contest 0.10, convict 0.125, contract 0.18, conduct 0.26; `whd_gop_en.json`). The
  switch and its evidence are recorded in `instrument_en.json` (`ctc_fallback_change`); a leaf keeps the CTC
  evidence, so `score_gop.py --regrade` restores those verdicts if the switch is turned back on. Later the same day
  recordings were mined for 47 of those 52 words (and for two stress-only words that had been `NA`), which EXC grades
  since (§9).
* **Corrections to WHD** (`utils/whd.py`, applied by the set builder and the inventory reader): the verb
  `approximate_vrb` is transcribed without its /k/ in WHD (/əˈpɹɑːsəˌmeɪt/); and the WHD sentence `eval/bass.tsv:10`
  ("…assigned its option to Richard Bass, …") is filed under the music sense, but Bass is a surname read /bæs/. Its
  item (`homograph_en_0181`) now asks for /bæs/ and carries `relabel`; its minimal pair is dissolved
  (`pair_dissolved`), since both members ask for the same reading. **Item fixes (2026-12-07, after the QA review of
  `homograph_clean/en`)**, keyed by WHD sentence id in `utils/whd.py`: two sentences ask for the other reading and are
  relabelled (`SENTENCE_FIXES`): `homograph_en_1424` "…sent to transport carriers…" is the noun compound (/ˈtɹænsˌpɔːɹt/,
  was the verb) and `homograph_en_1433` "Upset and unaware…" the predicative adjective /ʌpˈsɛt/ (`upset_vrb`'s reading,
  category "adjective (predicative)"; was the noun /ˈʌpˌsɛt/); both pairs are dissolved. Six sentences cannot test
  their reading and are dropped (`SENTENCE_DROPS`): `0210` "…Gemeinhardt and Buffet" (the maker Buffet Crampon), `0366`
  "He did no contest the seat" (typo), `0610` "variously estimate at" (typo), `0191` "…blessed was a common way…"
  (mentioned, not used), `0302` "comes to conflict with" (the noun reading is defensible) and `0778` pads marked
  "Increment," (a button label). A dropped item keeps its slot and pair id with `excluded` = why in the provenance;
  `score_gop.py` grades it `NA` (detail `item_excluded`, evidence kept), so its pair leaves pair accuracy.
* **Per-reading held-out accuracy, shown with the results; no bar (2026-12-07).** The bank had been validated per
  language and per word only, which hides weak readings: the QA review found failures tracking the word's held-out
  accuracy (19.8% on words below 0.80, 4.5% at 0.95 or more). `scripts/analysis/exc_coverage.py reading-accuracy`
  now measures every reading of the bank, and every word over its readings: each clip against the centroids of the
  readings EXC grades its word with, its own speaker left out (`mine_pron_exemplars._loso_typ`), 95% CI from a
  speaker-cluster bootstrap (`assets/gop/bench_exc_loso_en_reading.json`). On the shipped bank the median reading
  scores 0.89; the weakest include perfume_nou 0.046 [0.014, 0.082], fragment_nou 0.381 [0.286, 0.476], isolate
  0.574 [0.482, 0.664], minute 0.667 [0.591, 0.742] and upset_vrb 0.673 [0.600, 0.744]. A per-reading bar was
  considered and not adopted by the benchmark owner (`reading_bar_decision` in `instrument_en.json`): grading only
  readings whose lower bound is ≥ 0.80, and making a word with a tested reading below it `NA`, would have left 406 of
  the 1,500 items graded (100 of 137 words barred); the point estimate ≥ 0.80 instead, 745 (69 words). Every item EXC
  can grade stays graded (1,458: 1,500 less the 36 items of words without usable classes and the 6 excluded items),
  and each item carries the human accuracy of its intended reading and of its word: a chip and a "weakest instrument
  first" sort in the explorer's pronunciation view, the word's figure in the item detail, and "human acc (reading)"
  in the homograph drawer (`scripts/results_doc/pron_items.py`, `scripts/results_doc/set_items/reading.py`). A ✕ on a
  reading the instrument hears poorly in real speech may be the instrument's mistake.

### 2.4 Current configuration

Everything below is read from the pinned files in `assets/gop/`. The recognizer for every language is PhoneticXeus
(`changelinglab/PhoneticXeus@8d83dee`).

**Phone level, GOP-SF-PC** (`config_<lang>.json`, the same settings for `en` and `zh`):

| setting | value | source |
|---|---|---|
| method | `gop_sf_pc` (GOP-SF-SD with occupancy normalisation) | §2.1 |
| prior weight λ | 0 (prior normalisation off) | `en` dev grid on Kokoro injection phone AUC: 0.8293 at λ = 0, falling to 0.797 at λ = 1 |
| occupancy normalisation | on | tied with off on the `en` dev grid (0.8293) |
| competitor inventory | phones with native prior ≥ 1e-4 (48 for English) | §2.1 |
| flag | per-phone native percentile < 0.01 | `calibration_<lang>.json` (FLEURS-R, pinned by sha256) |
| `zh` | copies the `en` settings (no Chinese injection benchmark); used only for exemplar QC and target-span alignment | `config_zh.json` |

**Word level, EXC** (`exc_config_<lang>.json`): AWE = 4 chunk means of one encoder layer, CMVN'd, L2-normalised; a word
is flagged at typicality < 0.05 (the flag no longer gates the `homograph` answer, §8).

| lang | encoder : layer | selected on | dev accuracy |
|---|---|---|---|
| `en` | Whisper-large-v3 : 28 (since 2026-12-11, §10) | forced-reading control, dev words | 0.924 hears the spoken reading (n = 1,518) |
| `zh` | Whisper-large-v3 : 28 (since 2026-12-11, §10) | forced-reading control, dev characters | 0.783 (n = 1,588) |
| `en` until then | HuBERT-large : 18 | WHD probe dev homographs | 0.918 (n = 1,236) |
| `zh` until then | Whisper-large-v3 : 32 | dev heteronyms, held-out speakers | 0.863 (n = 2,821, 27 words) |

Since 2026-12-11 the answer is the reading with the higher whitened-centroid score (`exc_decision: wccn`, §10); typicality
is still computed and kept as evidence.

**Who grades `homograph`** (`instrument_<lang>.json`):

| lang | winner | fallback | evidence | coverage |
|---|---|---|---|---|
| `en` | EXC (bank `exc_bank_en.npz`); stress-only heteronyms also EXC | none since 2026-12-07 (`ctc_fallback: false`; was the CTC forced choice where EXC cannot decide, never validated there) | EXC − CTC +0.108 [+0.083, +0.134] on WHD test; stress-only 0.919 [0.879, 0.960] (n = 174). With the gate: +0.101 [+0.075, +0.126]; 0.908 [0.862, 0.948]. The rule was decided, with clip-edge spans, on +0.101 [+0.076, +0.127]; 0.902 [0.856, 0.948]. Per reading (held-out speakers, shown next to each item, no bar; §2.3): `bench_exc_loso_en_reading.json` | 284 of 291 sense classes usable (183 of 186 before the extension of 2026-12-07, §9); on `homograph_clean` 1,458 of 1,500 items are graded, all by EXC; `NA`: words without usable classes (36 items) and the 6 excluded items |
| `zh` | EXC (bank `exc_bank_zh.npz`) | none (`ctc_fallback: false`; CTC cannot hear tones) | held-out test 0.896 [0.870, 0.920], bar 0.85. With the gate: 0.879 [0.853, 0.900]. The rule was decided, with clip-edge spans, on 0.883 [0.859, 0.903] | 51 of 60 words; the rest `NA` |
| `ja` | kana transcription (`gold_pron` in each item, from `assets/gop/hetero_sets/ja_pron.json`) | none | human speech read right 0.969 [0.951, 0.987]; wrong readings flagged 0.974 [0.938, 0.997]; bar 0.85 on both | all 280 items (120 core + 160 Aozora, unchecked gold) |

English and Chinese run without the `neither` gate (`neither_gate: false`, §8). The evidence column leads with the
instrument as shipped (`evidence` in the instrument file) and then gives the numbers each rule was decided on, with the
gate (`evidence_with_gate`). Dropping the gate cannot make a right answer wrong (it only replaces a `neither`, which
counted wrong, by a reading), so both rules hold a fortiori.

**Word spans at the clip edge (2026-12-07).** A first or last word used to run on to the clip edge, so its embedding
averaged in the leading or trailing silence; the zonos3-large review traced 23 of 90 persistent homograph failures to it
(both typicalities near 0; systems that leave ~0.45 s of trailing silence failed final words twice as often). Since
2026-12-07 the outer edge stops `EDGE_PAD_FRAMES` = 2 frames past the word's own label frames (the rule
`utils/pron_span.py` already used; the mirrored inner gap was the alternative, and the WHD dev homographs chose the
pad: +0.0097 [+0.0008, +0.0186] against +0.0081 [0.0000, +0.0170]). The rule holds everywhere: the 2,917 utterance-edge
exemplars of the English bank (of 28,163), the 423 of the Chinese bank (of 5,956) and the 284 edge clips of the WHD
probe were embedded again and both banks rebuilt (same classes and counts). On human speech the change is neutral:
WHD test 0.9204 → 0.9195, Δ −0.0008 [−0.0084, +0.0067]; stress-only 0.9138 → 0.9195, Δ +0.006 [−0.012, +0.023]; Chinese
held-out test 0.901 → 0.896, Δ −0.005 [−0.010, +0.001] (dev +0.005 [+0.002, +0.009]; human clips are VAD-cut, with
little silence at the edges). The bound set beforehand (every lower bound above −0.01) was missed by stress-only
(one item lost at n = 174 already gives −0.0115) and by Chinese test (by 0.0003); it shipped on the check it targets:
Kokoro's known answer on the 1,500-item `homograph_clean/en`, agreement with misaki 0.826 → 0.848, Δ +0.022
[+0.010, +0.034], gold accuracy 0.843 → 0.860, with utterance-edge words 0.65 → 0.84 and medial ones unchanged.
Each leaf's `#CONFIG` carries `span=bounded`, so a leaf scored with the old spans is rescored. Record, numbers and
restore path: `edge_span_change` in `instrument_{en,zh}.json`; backups in `results/_gop_bench/exc_edge/backup/`.
Not redone: the word-level benches of Table B (`bench_gop.py exc-words` on the word bank `word_bank_en.npz`, whose
exemplars were cut with clip-edge spans; 14,550 of its 117,452 clips are utterance-edge words); no grade depends on them.

## 3. Results

Raw numbers: `assets/gop/bench_*.json`; these tables are `assets/gop/bench_en.md`.

Every cell is a point estimate with a 95% cluster-bootstrap CI (2000 resamples, rng 20261026). Higher is better. `labels: llm-authored` applies to every WHD-probe number.

### Table A. Phone level

| method | so762 AUC | so762 Kaldi PCC | so762 global PCC | inject phone AUC | inject utterance AUC |
|---|---|---|---|---|---|
| `gop_sa` | 0.792 [0.781, 0.804] | 0.193 [0.181, 0.205] | 0.241 [0.229, 0.252] | 0.814 [0.799, 0.828] | 0.496 [0.481, 0.511] |
| `gop_nn` | 0.740 [0.725, 0.754] | 0.132 [0.120, 0.145] | 0.194 [0.182, 0.205] | 0.709 [0.685, 0.734] | 0.506 [0.494, 0.519] |
| `maxlogit` | 0.831 [0.819, 0.842] | 0.231 [0.217, 0.246] | 0.301 [0.285, 0.318] | 0.867 [0.850, 0.883] | 0.520 [0.507, 0.533] |
| `pn_maxlogit` | 0.847 [0.835, 0.859] | 0.230 [0.216, 0.244] | 0.336 [0.318, 0.355] | 0.873 [0.856, 0.889] | 0.496 [0.471, 0.520] |
| `gop_sf_sd` | 0.807 [0.796, 0.819] | 0.243 [0.230, 0.255] | 0.253 [0.241, 0.264] | 0.800 [0.783, 0.817] | 0.478 [0.460, 0.493] |
| `gop_sf_sd_norm` | 0.811 [0.800, 0.822] | 0.236 [0.224, 0.249] | 0.255 [0.243, 0.267] | 0.801 [0.784, 0.819] | 0.496 [0.483, 0.508] |
| `pp_af` | 0.800 [0.788, 0.813] | 0.211 [0.199, 0.223] | 0.242 [0.230, 0.255] | 0.797 [0.779, 0.814] | 0.479 [0.460, 0.495] |
| `per_align` | 0.716 [0.707, 0.725] | 0.033 [0.015, 0.050] | 0.214 [0.205, 0.223] | 0.780 [0.757, 0.802] | 0.545 [0.537, 0.559] |
| `gop_sf_pc` (ours) | 0.737 [0.722, 0.753] | 0.191 [0.179, 0.203] | 0.205 [0.192, 0.217] | 0.804 [0.786, 0.822] | 0.492 [0.474, 0.508] |
| `gop_sf_pc_nocal` | 0.813 [0.802, 0.824] | 0.245 [0.232, 0.258] | 0.259 [0.247, 0.270] | 0.801 [0.784, 0.818] | 0.496 [0.483, 0.508] |
| `gop_sf_pc_noprior` | 0.737 [0.722, 0.753] | 0.192 [0.180, 0.204] | 0.205 [0.192, 0.217] | 0.804 [0.786, 0.822] | 0.492 [0.474, 0.508] |
| `gop_sf_pc_fullv` | 0.737 [0.722, 0.752] | 0.187 [0.175, 0.198] | 0.202 [0.190, 0.214] | 0.805 [0.787, 0.822] | 0.492 [0.474, 0.508] |
| `wer` | - | - | - | - | 0.558 [0.534, 0.583] |
| **ours - best baseline** | -0.110 [-0.126, -0.094] vs `pn_maxlogit` (does not beat) | -0.052 [-0.059, -0.045] vs `gop_sf_sd` (does not beat) | -0.131 [-0.145, -0.117] vs `pn_maxlogit` (does not beat) | -0.069 [-0.081, -0.057] vs `pn_maxlogit` (does not beat) | -0.067 [-0.097, -0.036] vs `wer` (does not beat) |

Notes: so762 = speechocean762 (L2 English, human audio; the only fitted part is a 1-D polynomial map fitted on its train split). inject = Kokoro single-phone edits (synthetic audio). `wer` is the utterance-level WER of the Qwen3-ASR transcript.

### Table B. Word level (words with a usable human exemplar class)

| method | so762 word PCC | so762 word AUC | inject word AUC |
|---|---|---|---|
| `exc` (ours, EXC) | 0.279 [0.266, 0.292] | 0.786 [0.775, 0.797] | 0.602 [0.583, 0.621] |
| `gop_sa` | 0.233 [0.215, 0.250] | 0.725 [0.710, 0.740] | 0.563 [0.545, 0.582] |
| `gop_nn` | 0.183 [0.165, 0.200] | 0.681 [0.666, 0.697] | 0.513 [0.495, 0.530] |
| `maxlogit` | 0.281 [0.260, 0.302] | 0.764 [0.750, 0.778] | 0.624 [0.609, 0.642] |
| `pn_maxlogit` | 0.311 [0.286, 0.336] | 0.775 [0.761, 0.789] | 0.627 [0.611, 0.646] |
| `gop_sf_sd` | 0.251 [0.231, 0.271] | 0.739 [0.724, 0.753] | 0.558 [0.540, 0.578] |
| `gop_sf_sd_norm` | 0.255 [0.235, 0.274] | 0.742 [0.727, 0.757] | 0.559 [0.541, 0.578] |
| `pp_af` | 0.270 [0.249, 0.290] | 0.761 [0.747, 0.776] | 0.595 [0.577, 0.615] |
| `per_align` | 0.228 [0.212, 0.244] | 0.725 [0.711, 0.739] | 0.599 [0.582, 0.617] |
| `gop_sf_pc` (ours) | 0.223 [0.207, 0.239] | 0.721 [0.708, 0.736] | 0.536 [0.514, 0.558] |
| **EXC - best CTC baseline** | -0.033 [-0.056, -0.012] vs `pn_maxlogit` (does not beat) | +0.011 [-0.004, +0.026] vs `pn_maxlogit` (does not beat) | -0.025 [-0.049, -0.004] vs `pn_maxlogit` (does not beat) |
| **EXC - GOP-SF-PC** | +0.056 [+0.040, +0.071] (**beats**) | +0.065 [+0.049, +0.081] (**beats**) | +0.066 [+0.036, +0.097] (**beats**) |

Coverage: so762 14968 test words / 14854 train words with a usable class; inject 352 edited + 118 faithful renditions.

### Table C. Heteronym sense decision

| instrument | WHD probe acc, test homographs | WHD probe acc, all gateable | Kokoro agreement (misaki) | Kokoro acc vs gold | neither rate | stress-only acc |
|---|---|---|---|---|---|---|
| legacy CTC NLL (2026-09) | 0.811 [0.790, 0.832] (n=1193) | 0.731 [0.712, 0.748] (n=2348) | - | - | 0.0 | not scoreable |
| GOP-SF-PC forced choice + neither gate | 0.811 [0.790, 0.832] (n=1193) | 0.731 [0.713, 0.748] (n=2348) | 0.798 [0.776, 0.821] | 0.676 [0.650, 0.701] | 0.0004 | not scoreable |
| EXC (exemplar centroid), no `neither` gate (as shipped) | 0.919 [0.904, 0.935] (n=1193, coverage 1.0) | - | 0.848 [0.828, 0.866] | 0.860 [0.842, 0.879] | - | 0.919 [0.879, 0.960] (n=174) |
| EXC with the `neither` gate (as shipped until 2026-12-06) | 0.912 [0.897, 0.928] (n=1193, coverage 1.0) | - | 0.838 [0.818, 0.857] | 0.852 [0.832, 0.870] | - | 0.908 [0.862, 0.948] (n=174) |

EXC - CTC on the same covered test utterances: +0.108 [+0.083, +0.134] (CTC 0.811, EXC 0.919).

EXC without - with the `neither` gate, same utterances and typicalities: +0.0075 [+0.0034, +0.0126]; the gate called 19 of them `neither`, 9 with the gold reading ahead. The CTC rows were run with the forced choice's own gate, which fired on 1 of its 2348 gateable utterances, 0 of them on a test homograph.

Since 2026-12-07 this table is measured with bounded word spans (§2.4) on the rebuilt bank, and the Kokoro columns on
the 1,500-item `homograph_clean/en` (the 120-item build has no audio left; senses from `gop_kokoro.py senses` on the
current build, `kokoro_homograph_senses_en.json`). With clip-edge spans the rows read: EXC 0.920 [0.905, 0.935],
stress-only 0.914 [0.868, 0.954], EXC − CTC +0.109 [+0.085, +0.134]; gated EXC 0.913, stress-only 0.902; on the 1,500
items, EXC agreement 0.826 [0.805, 0.846], accuracy vs gold 0.843 [0.823, 0.862]. The gated clip-edge run is the one
both the encoder choice and the instrument rule were decided on (2026-10-28); everywhere else in this document,
numbers dated before 2026-12-06 were measured with the gate.

**Standing known-answer check on the 1,500-item set (2026-12-07).** Kokoro's leaf is graded on the shipped set, so
its known answers there are re-measured after every bank or instrument change:
`.venv/bin/python scripts/analysis/bench_kokoro_misaki.py` (CPU, under a second, no audio) →
`assets/gop/bench_kokoro_misaki_en.json`. Scope: target words written in lowercase with a single entry in misaki's US
gold lexicon (`us_gold.json`, `--lexicon`), whose reading Kokoro speaks in every sentence; POS-keyed entries are left
out, since their reading depends on spaCy's tag. The entry is mapped to the WHD reading with the smallest
phone-token edit distance (`misaki_to_ipa` and the instrument's tokenizer; stress-only pairs such as `recount` and
`perfume` by the stressed syllable). Running Kokoro's own G2P on the 142 items gives the lexicon entry in all of them.
Before the 2026-12-07 rescore EXC agreed with the known reading on **88/140 = 0.629 [0.546, 0.704]** (19 words; 2
`ravel` items ungraded; medial 87/128, final 1/12). The weakest words: `protest` 3/12, `recount` 4/12, `aged` 4/10,
`impact` 2/5, `reading` 2/5, `sake` 6/12, `export` 6/11. On the 83 items where the lexicon reading is also the gold
one, agreement is 0.819 [0.723, 0.887]. After the rescore (extended bank, bounded edge spans, the item fixes) it is
**97/140 = 0.693 [0.612, 0.763]** (medial 90/128, final 7/12); on the 83 gold-matching items 0.892 [0.807, 0.942].
The file lists every disagreement with the instrument's typicalities and the leaf's `#CONFIG` line.

### Published numbers, not comparable

| source | number | why it is not comparable |
|---|---|---|
| Cao et al. 2026 (GOP-SF-SD, speechocean762 scalar poly-regression) | PCC 0.450 | different recognizer (CTC-fine-tuned wav2vec2), different label rounding and regression |
| Parikh et al. 2025 (MaxLogit / PP-AF, speechocean762) | PCC 0.456 / 0.502 | wav2vec2-xlsr-53-espeak recognizer |
| GOPT (Gong et al. 2022) | phone PCC about 0.61-0.65 | trained head on L2 labels |
| Hierarchical multi-aspect model (Chao et al. 2023) | phone PCC 0.693 | trained head |
| Sara & Chowdhury 2026 | utterance PCC 0.66 | utterance level, native-only SSL tokens + token LM |

The reimplementations here reach speechocean762 PCC 0.19-0.34 (global fit) on PhoneticXeus, below the published figures for
other recognizers. The phone mapping was checked against greedy decodes (`ARPA_IPA` in `utils/pron.py`); PhoneticXeus
transcribes English `t` as `ʈ` often, and the dataset's phone strings are lexicon phones, so absolute levels are
recognizer-specific. Only comparisons within a table are meaningful.

### Exploratory follow-up: fusing EXC with PN-MaxLogit, and trying to fix GOP-SF-PC

Not part of the pre-registered comparison and nothing here changes a shipped grade (`scripts/analysis/analysis_fusion.py`,
`scripts/analysis/analysis_temperature.py`; `assets/gop/analysis_{fusion,temperature}_en.json`). Variants are label-free (rank averaging or
equal-weight z-scores, no fitted weights), chosen on dev/train, and reported on test with paired cluster-bootstrap CIs.

| word-level score (covered words) | speechocean762 PCC | speechocean762 AUC | Kokoro injection AUC |
|---|---|---|---|
| EXC | 0.279 | 0.786 | 0.602 |
| PN-MaxLogit | 0.311 | 0.775 | 0.627 |
| **EXC + PN-MaxLogit** (equal weight) | **0.393** [0.370, 0.417] | **0.836** [0.825, 0.848] | **0.647** [0.631, 0.664] |
| EXC + PN-MaxLogit + GOP-SF-SD-Norm | 0.367 | 0.821 | 0.624 |

The fusion beats both of its parts with every CI above 0 (vs PN-MaxLogit: PCC +0.082, AUC +0.062, injection AUC +0.020
[+0.006, +0.033]); adding GOP-SF terms makes it worse or no better. At phone level nothing beats PN-MaxLogit alone: the variant
chosen on dev (rank-fusing PN-MaxLogit with GOP-SF-SD-Norm) is -0.003 [-0.009, +0.003] on speechocean762, and per-token
z-scored MaxLogit is +0.005 [-0.009, +0.019] on Kokoro injection. Temperature-scaling the posteriors (T in 1-5, the
over-confidence explanation of Parikh et al.) does not close the gap: T = 5 was chosen on dev and gains +0.005 [-0.007, +0.016]
over T = 1 on test, still -0.067 [-0.081, -0.054] behind PN-MaxLogit.
Caveats: the z-scores use speechocean762-train statistics (L2 speech), so a deployed fusion needs reference statistics from native
or human speech and its own flag threshold; only words with a usable human class are covered; and why the two are complementary is
not tested.

**Fusing the two for the reading itself does not help (2026-12-07).** The fusion above scores how well a word was said.
For the choice between readings, EXC's log typicality and the forced choice's sentence log-likelihood were combined per
reading (`scripts/analysis/bench_sense_fusion.py`, `results/_gop_bench/fusion/`; variants and weights fixed before any
fused number, one weight grid extended on dev before the test homographs were opened). The variant chosen on the dev
homographs (forced choice at a quarter of EXC's weight) scores 0.927 on the 1,193 test utterances against 0.920 for EXC
alone: +0.007 [-0.004, +0.018] over utterances, [-0.015, +0.032] over homographs; it fixes 27 of EXC's errors and
breaks 19 of its right answers. Equal weights are worse than EXC alone (0.910 and 0.899). On Kokoro's 104 known-answer
items the gold accuracy is unchanged (0.856). At least one of the two instruments is right on 0.969 of the utterances,
but the forced choice mostly disagrees with EXC when it is itself wrong (58 utterances the other way round against
188), so the choice stays with EXC alone.

### Exemplar bank

* Heteronyms: 186 sense classes, 183 usable, 19,988 exemplars (Emilia 8,372, VoxBlink2 6,161, LibriTTS 4,661, Granary 794).
* Words (3 rounds of 5 exemplars per class and corpus, of the 30 selected): 2,718 classes, 2,709 usable, 117,452 exemplars.
* Encoder and layer selected on dev homographs by EXC sense accuracy: `hubert_large` layer 18 (0.918 on 1,236 dev utterances;
  HuBERT 12/24: 0.877/0.901; Whisper-large-v3 16/24/32: 0.799/0.867/0.916; `assets/gop/exc_config_en.json`). The same
  layer was selected with the first-pass exemplars (0.893).
* Granary: all 300 budgeted shards were fetched and 1,059 of 1,059 selected clips written.
* Exemplar QC dropped few clips ("word absent", span >= 80% flagged: 2 of 19,990 heteronym and 5-15 per word round of ~39,900):
  the 5% human-calibrated flag is not a strong filter on text-aligned exemplars.

## 4. Commands

Everything runs from the worktree root. The overlay (symlinked `.venv`, `vendor/`, `data/<set>/`, results leaves) is described in the
commit message of the branch; new artifacts live only in the worktree.

```bash
# 1. exact math
.venv/bin/python -m unittest tests.test_gop -v

# 2. the legacy heteronym instrument reproduces the 2026-09 number (0.7308, n = 2348)
.venv/bin/python scripts/score/score_whd_forced_choice.py --instrument legacy --json assets/gop/whd_legacy_en.json
.venv/bin/python scripts/score/score_whd_forced_choice.py --instrument gop --json assets/gop/whd_gop_en.json

# 3. native calibration (FLEURS-R English prompts)
.venv/bin/python scripts/prep/build_gop_calibration.py --lang en --out assets/gop/calibration_en.json --devices cuda:0,cuda:0

# 4. Kokoro injected-mispronunciation benchmark, WER, config selection
~/.venvs/kokoro/bin/python scripts/analysis/gop_kokoro.py inject --data data/sent_clean/en \
    --out results/_gop_bench/kokoro_inject/en --manifest assets/gop/kokoro_inject_en.jsonl
(. utils/lib_common.sh && repo_py && . scripts/score/lib_infer_scoring.sh && . scripts/score/serve_asr.sh \
    && start_asr_server && maybe_start_whisper \
    && score_wer results/_gop_bench/kokoro_inject/en/text results/_gop_bench/kokoro_inject/en en; \
    stop_asr_server; stop_whisper_server)
.venv/bin/python scripts/analysis/bench_gop.py inject --devices cuda:0,cuda:0

# 5/6. speechocean762 and the heteronym known-answer test
.venv/bin/python scripts/setup/vendor_manifest.py fetch speechocean762
.venv/bin/python scripts/analysis/bench_gop.py so762 --devices cuda:0,cuda:0
~/.venvs/kokoro/bin/python scripts/analysis/gop_kokoro.py senses --data data/homograph_clean/en --out assets/gop/kokoro_homograph_senses_en.json
.venv/bin/python scripts/analysis/bench_gop.py kokoro-homograph

# 7. exemplar mining (Emilia as a 64-way array; every scan is CPU only)
.venv/bin/python scripts/prep/mine_pron_exemplars.py targets
.venv/bin/python scripts/prep/mine_pron_exemplars.py scan-libritts
.venv/bin/python scripts/prep/mine_pron_exemplars.py scan-voxblink2
for p in $(seq 0 63); do .venv/bin/python scripts/prep/mine_pron_exemplars.py scan-emilia --part $p --parts 64; done
for l in en bg cs da de el es et fi fr hr hu it lt lv nl; do .venv/bin/python scripts/prep/mine_pron_exemplars.py scan-granary --lang $l; done
.venv/bin/python scripts/prep/prelabel_whd_senses.py --validate --model Qwen/Qwen3.8-27B --json assets/gop/qwen_validation_Qwen_Qwen3_8-27B.json  # 0.982, see §5
.venv/bin/python scripts/prep/mine_pron_exemplars.py label --model Qwen/Qwen3.8-27B   # heteronym candidates; needs the labeler served (slurm/gop_llm_inalloc.sh)
.venv/bin/python scripts/prep/mine_pron_exemplars.py select
.venv/bin/python scripts/prep/mine_pron_exemplars.py fetch-granary

# 8. EXC
.venv/bin/python scripts/prep/mine_pron_exemplars.py embed --classes hom --group hn_hom --devices cuda:0,cuda:0
.venv/bin/python scripts/prep/mine_pron_exemplars.py embed-probe --devices cuda:0,cuda:0
.venv/bin/python scripts/analysis/bench_gop.py exc-select
.venv/bin/python scripts/prep/mine_pron_exemplars.py embed --classes word --configs <selected> --devices cuda:0,cuda:0
.venv/bin/python scripts/prep/mine_pron_exemplars.py bank && .venv/bin/python scripts/prep/mine_pron_exemplars.py bank --group word
.venv/bin/python scripts/analysis/bench_gop.py exc-whd
.venv/bin/python scripts/analysis/bench_gop.py kokoro-homograph
.venv/bin/python scripts/analysis/bench_gop.py exc-words --bench so762
.venv/bin/python scripts/analysis/bench_gop.py exc-words --bench inject
.venv/bin/python scripts/analysis/bench_gop.py instrument

# 9/10. grade a leaf, regenerate the tables
.venv/bin/python scripts/score/score_gop.py --data data/homograph_clean/en --decode results/<sys>/homograph_clean/en
.venv/bin/python scripts/analysis/bench_gop.py report
.venv/bin/python scripts/results_doc/build_conditions.py

# 11. recordings for more English homographs (§9): mine into a separate folder, stage, check, then go live
export GOP_EXC_DIR=$PWD/results/_gop_bench/exc_cov        # targets.json there lists the words; hom_source.txt holds `itw`
.venv/bin/python scripts/prep/mine_pron_exemplars.py scan-libritts     # also scan-voxblink2, scan-emilia --part I --parts 64
.venv/bin/python scripts/prep/mine_pron_exemplars.py label --model Qwen/Qwen3.8-27B --base-url <vLLM server>
.venv/bin/python scripts/prep/mine_pron_exemplars.py select            # rewrites assets/gop/exemplars_en.summary.json: keep a copy
.venv/bin/python scripts/prep/mine_pron_exemplars.py embed --classes hom --configs hubert_large:18 --group hn_cov --devices cuda:0
unset GOP_EXC_DIR
.venv/bin/python scripts/analysis/exc_coverage.py stage-bank           # shipped classes must come out identical
.venv/bin/python scripts/analysis/exc_coverage.py validate             # held-out speakers, the check Chinese was accepted on
.venv/bin/python scripts/analysis/exc_coverage.py ctc-scores && .venv/bin/python scripts/analysis/exc_coverage.py compare
.venv/bin/python scripts/analysis/exc_coverage.py assign               # items per instrument, shipped against staged
```

The runs above were executed as slurm jobs: `slurm/gop_pipeline.sh` (first pass: labeler check, heteronym
embedding on the frozen LibriTTS labels, selection, leaf scoring, word-level evidence) and `slurm/gop_pipeline_itw.sh`
(second pass with Qwen3.8-27B labelling the in-the-wild heteronym candidates; keeps the first-pass results in
`assets/gop/frozen_hom/`). `slurm/gop_llm_inalloc.sh` serves Qwen3.8-27B with `--enforce-eager --disable-custom-all-reduce`
(its CUDA-graph profiling hits an illegal memory access under TP=2 here).

The item browser (`explorer/gop_explorer.py`, a local tool with its own server, see `explorer/README.md`) browses every
item with audio, evidence and human recordings, and with `--judge` records listener labels to
`assets/gop/listening_labels.json`; those labels are the way to measure the instruments against what the TTS systems
actually said (§5, the sense-accuracy limit). Per-system results (every system and reference condition, item by item)
are in the explorer's pronunciation view.

Listening examples for the dashboard (`docs/gop_listen/`: about 90 short MP3s and `examples.json`) are built by
`.venv/bin/python scripts/results_doc/build_gop_listening.py` from the `gop.jsonl` evidence, the generated audio and the
exemplar corpora; selection inside a category is by a hash of the item id. Human reference clips are exported only from
LibriTTS and Granary/YODAS; the VoxBlink2 and Emilia exemplars (CC-BY-NC, mostly YouTube voices) are never written out. The
MP3s are generated artifacts and are git-ignored; `examples.json` is committed.

The dashboard (`docs/gop_dashboard.html`) is a standalone presentation of the instruments: headline numbers, the
phone-level, word-level and heteronym benchmarks with CIs, the listening examples and the dev-selection grids. It is
regenerated from the `assets/gop/*.json` benchmarks and `docs/gop_listen/examples.json` by
`.venv/bin/python scripts/results_doc/build_gop_dashboard.py` and opened directly in a browser (`docs/gop_dashboard.html`,
no server); it is one self-contained file that plays only the `gop_listen/*.mp3` clips next to it (its web fonts load
from Google Fonts). It is not part of the explorer site.

`slurm/submit_condition_cross.sh score <sys>` packs `gop` alone for every `homograph_*` set (no ASR pass,
similarity or MOS; `slurm/set_score_job.sh` runs `scripts/score/score_gop.py`). `score_gop.py` skips a leaf only when
its `gop.txt` grades every item of the set as built now, so a leaf scored on an older, smaller build is rescored.

## 5. Limits and deviations

* **Stress is invisible to CTC.** PhoneticXeus has no stress symbols. Heteronyms that differ only in stress (insult,
  overthrow, perfume, pervert, rerelease, transform, transplant) cannot be decided by GOP-SF-PC; they are graded by EXC only
  if EXC's accuracy on them is above 0.5 with 95% confidence (see `stress_only_exc` in `assets/gop/instrument_en.json`), else
  `NA` and left out of the average.
* **The labeler bar was lowered after seeing results.** The pre-registered check was that a local LLM agrees with WHD's human
  sense labels at >= 0.98 (2.5th bootstrap percentile) on the 1,615 `eval` sentences; the benchmark owner lowered it to 0.975
  on 2026-10-29, after the results below and the Russian check (§6) were known. Qwen3-8B reached 0.9108
  [0.8960, 0.9245], Qwen3-32B 0.9375 [0.9257, 0.9492] (`assets/gop/qwen3_whd_validation.json`; 45 of its 101 errors are
  replies outside the sense inventory) and Qwen3.8-27B 0.982 [0.9752, 0.9876]
  (`assets/gop/qwen_validation_Qwen_Qwen3_8-27B.json`; 29 errors, 1 unparsed). Under the original 0.98 even the last fails;
  under 0.975 it passes. With reasoning on it reaches 0.9913 [0.9864, 0.9957] (14 errors; 9 unparsed replies passed on a
  second, single-sentence ask), which clears both bars. The original-bar outcome (heteronym classes from the frozen 2026-09
  LibriTTS probe labels only) is kept as the first pass in `assets/gop/frozen_hom/`; EXC-vs-CTC there was
  +0.016 [-0.020, +0.051] on 75% coverage, so the homograph instrument depends on this decision. Heteronym exemplars from
  LibriTTS are speaker-disjoint from the test utterance (leave-one-speaker-out); the other corpora cannot contain the test
  utterances, but LLM label noise in the exemplars is unmeasured.
* **Sense accuracy on TTS audio is agreement with the intended sense, not ground truth.** The `homograph` grade counts a
  generation as right when the instrument hears the sense the text intends. When an instrument disagrees with the text the
  system may really have said the other sense, and then the disagreeing instrument is the correct one. The first listening
  check says so: for WHD item `homograph_en_0083` ("When freshly cut, lead is bluish-white", intended `lead_nou` /lɛd/) EXC heard
  /liːd/ for zonos2 and kokoro while the CTC forced choice said `lead_nou`, and the benchmark owner judged EXC correct. That
  card had been filed as "CTC right, EXC wrong"; the dashboard categories now describe agreement with the intended sense and
  show listener verdicts (`assets/gop/listening_judgments.json`) where they exist. Only that one item has been listened to, so
  the EXC-vs-CTC comparison on TTS output remains unadjudicated; the WHD-probe comparison on human speech (+0.101) is the one
  with real ground truth.
* **A garbled target still gets a reading (English since 2026-12-06, Chinese since 2026-12-07).** Without the `neither`
  gate the grade picks the closer of the two readings even when the word was mangled, so such an item is right about half
  the time by luck. A clip
  that is missing, runs away or stops at its length cap is still wrong under the report's failure rule
  (`utils/failures.py`); a clip of normal length with only the target word garbled is not caught. §8 has the candidate
  check and why it is not in the grade.
* **EXC flag unreachable for small classes.** `typ = (rank + 1)/(n + 1)` has minimum `1/(n + 1)`, which is above 0.05 for
  n < 19: 30 of 2,709 word classes and 3 of 183 heteronym-sense classes (where the same threshold gates the "neither" answer).
  The usability rule (>= 8 exemplars) was fixed before this was noticed. The same arithmetic is part of why the names grade was
  dropped (§0 item 6).
* **GOP-SF-PC flag recall on injected edits is low by design.** At the 1% human percentile only 33 of 358 test edits are flagged
  (9%; 11 of the faithful renditions are flagged too). The ranking quality is what Table A reports (AUC 0.804).
* **G2P errors.** Canonical phones come from CharsiuG2P word by word; a G2P error appears as a mispronunciation of
  every generation of that word. Wildcards remove digit words and empty outputs but not wrong ones.
* **Recognizer coverage.** XEUS pretraining includes FLEURS, LibriSpeech and YODAS, i.e. the calibration corpus, LibriTTS-adjacent
  audio and Granary/YODAS; PhoneticXeus's behaviour on them is not independent evidence. PhoneticXeus also transcribes English
  `t` frequently as `ʈ`; this shifts raw scores for those phones and is absorbed only by the per-phone calibration.
* **speechocean762 is L2 speech** (Mandarin speakers) with human annotators; TTS errors are a different distribution. The
  per-phone percentile calibration is built on native FLEURS-R speech, so on L2 audio a large share of phones fall below
  the calibration minimum and tie at percentile 0 — that is why `gop_sf_pc` loses ranking power against its own uncalibrated
  score on speechocean762 (Table A, `gop_sf_pc_nocal`).
* **Injection audio is synthetic.** The Kokoro benchmark has single-phone edits by construction but one engine and two
  voices; "positive" means edited, which is not the same as "audibly wrong to a human".
* **NC exemplars.** VoxBlink2 (CC-BY-NC-SA-4.0) and Emilia (CC-BY-NC-4.0) exemplars feed some centroids. Every grade that used
  one carries `#TAGS: nc` and the family note says so.
* **ITW exemplar channel variance.** Exemplars come from audiobooks, talks, podcasts and YouTube speech with very different
  channels; the centroid is a geometric median over speakers but the AWE is not channel-invariant. Per-class exemplar counts
  are in `assets/gop/exemplars_en.summary.json`; a heteronym whose senses lack a usable class (≥ 8 exemplars,
  ≥ 4 speakers) is graded by the CTC forced choice instead.
* **Granary.** Heteronym clips come from `espnet/yodas-granary` shard by shard in greedy-gain order within a 300-shard
  budget; all 1,059 selected clips were written (`results/_gop_bench/exc/granary_fetch_summary.json`).
* **Word classes are a subset.** The plan caps word classes at 30 exemplars per corpus; compute allowed 3 rounds of 5 per
  (class, corpus) (up to 45 per class). Usability and the centroid use those.
* **Word-level EXC on speechocean762 is L2 speech scored against native-speaker centroids**; the Kokoro injection word set is
  352 edited and 118 faithful renditions of covered words, a small test.
* **Occupancy** is the forward–backward posterior occupancy under the SD marginal (Cao et al. use filtered forward variables).
* **Published numbers are not comparable.** Cao 0.450, Parikh 0.456 / 0.502, GOPT 0.648, HiPAMA 0.693 and Sara & Chowdhury 0.66
  use other recognizers, other label handling (rounding, regression, pooling) and in two cases trained heads. The tables
  here reimplement every training-free method on one recognizer and one protocol.

## 6. Other languages: heteronym inventories from Wiktionary (exploratory)

WHD exists only for English. To see whether the heteronym grade can be built for other languages without a WHD,
`scripts/prep/wikt_heteronyms.py` derives the two things WHD provides — an inventory of words with several readings, and
sentences whose reading is known — from Wiktionary, for the 38 benchmark languages. Nothing here feeds a shipped grade.

**Method.** Source: the wiktextract extracts on kaikki.org (2026-10-25 dump): English Wiktionary, which covers every
language with English glosses, and 18 native editions (de, fr, ru, es, it, pt, pl, nl, ja, zh, ko, cs, el, th, tr, vi,
id, ms), which have far more usage examples for their own language. A reading is one (page, part of speech,
etymology) entry. In the French edition an entry's own pronunciation is the one on its headword line: the extraction
appends the page-wide « Prononciation » section to every entry of the page, which would merge *couvent* the noun
/ku.vɑ̃/ with the verb form /kuv/, so only the headword part is used. Its pronunciation keys are the IPA strings,
phonemic before phonetic, with transcription detail that editors write inconsistently folded away: syllable dots,
secondary stress, rhotic variants, non-syllabic and dental
diacritics, aspiration where it is not phonemic, and for English the GA/RP notation differences (length marks, GOAT,
LOT/THOUGHT, TRAP written `a`). Chinese uses Mandarin pinyin and Japanese the kana reading (suru-verbs without the
する). Readings that share a key are merged; a key written without stress marks matches the same key with them. A
**heteronym** has ≥ 2 groups with disjoint keys, each with a sense not labelled archaic, obsolete, dialectal, rare and
the like. Letters, affixes, abbreviations, numerals and citation pointers are dropped. "Lexical" heteronyms also
exclude groups that are only inflected forms or only names. A usage example is kept when the word occurs once in
its normally written form (stress marks, harakat and niqqud stripped; Russian ё written е) and that occurrence is
the one Wiktionary prints in bold.

**Inventories** (lexical heteronyms; full table and per-source counts in `assets/gop/wikt_heteronyms_summary.json`):

| lang | heteronyms, English Wiktionary / native edition | with examples for ≥ 2 readings | labeler accuracy on Wiktionary examples [95% CI] (n) | heteronyms with ≥ 40 transcript hits |
|---|---|---|---|---|
| en | 860 / – | 352 | 0.948 [0.930, 0.965] (600) | (WHD path, §2.2) |
| fr | 73 / 959 | 302 | 0.948 [0.930, 0.967] (600) | Granary 148, Emilia 195 |
| de | 200 / 385 | 166 | 0.918 [0.897, 0.940] (600) | Granary 77, Emilia 196 |
| ru | 225 / 1,040 | 159 | 0.869 [0.840, 0.897] (543) | Granary 148 |
| zh | 955 / 566 | 60 | 0.839 [0.792, 0.880] (274) | Emilia ≤ 423 (see below) |
| ja | 2,040 / 0 | 51 | 0.804 [0.743, 0.865] (148) | Emilia ≤ 601 (see below) |
| ar, fa, he | 985, 247, 172 / – | 18, 16, 8 | 0.87 (53), 0.91 (47), 0.76 (25): too few items | no open corpus scanned |
| tl, sh | 500, 293 / – | 7, 8 | too few items | – |
| pt, nl, it | 53, 150, 98 / 17, 47, 24 | 6, 13, 2 | too few items | Granary 21, 4, 8 |
| es, ca, cs, hu, sk, el, hi, vi, th, fi | ≤ 25 each | ≤ 2 | – | – |

Heteronyms concentrate where the spelling hides vowels or stress: abjads (Arabic, Persian, Hebrew), free-stress
languages (Russian, Tagalog), logographic scripts, and English, German and French. Languages with a transparent
spelling (Spanish, Catalan, Czech, Hungarian, Slovak, Vietnamese, Finnish, Hindi) have almost none, so a homograph set
barely applies to them.

**Recall against independent lists** (share of each list found as a heteronym; English-Wiktionary source):

| list | recall | given Wiktionary has the page | main reason for misses |
|---|---|---|---|
| WHD (en, 162) | 0.685 | 0.685 | one shared Pronunciation section lists both readings for every part of speech (aggregate, compound) |
| RussianHomographDataset (ru, 56) | 0.518 | 0.518 | inflected-form pairs on one page (до́ма / дома́) |
| HomographResolutionEval (ru, 509) | 0.519 | 0.714 | same |
| infopedia / bifonia-wild (pt-PT, 124 / 110) | 0.750 / 0.836 | 0.788 / 0.852 | verb forms without IPA |
| Beam-JA-Yomi homographs (ja, 29) | 0.828 | 0.857 | – |
| HomoRich (fa, 288) | 0.333 | 0.478 | thin Wiktionary coverage |
| Bulgarian homographs (1,017), Bangla heteronyms (183) | 0.04 / 0.05 | 0.13 / 0.13 | stress-only word lists; thin coverage |

**Can the LLM labeler be trusted outside English?** The Wiktionary examples play the role of WHD's human labels: the
gold reading is the entry the example sits under. Qwen3.8-27B (`wikt-sense-v1`, the WHD prompt generalised to any
language, readings described by part of speech, up to 3 glosses and the pronunciation) scores 0.948 on 600 English
items, against 0.982 on WHD itself. Reading 20 English errors per run: about half are noise in the derived items,
not labeler errors. Examples are a transcription variant split into two readings, an example filed under the other
reading, or a meta line. The rest are real mistakes on fine distinctions (adjective vs noun stress: *counterpublic*, *saturate*).
So Wiktionary-derived items understate the labeler by roughly 3 points in English. French (0.948) and German (0.918)
are at the English level. Russian (0.869) is lower partly for the same reason: variant stresses of one lexeme (комбайнёр),
weak and strong forms (да), aspect pairs (вырезать) and real hard cases (кругом, здорово). Japanese (0.804) and Chinese
(0.839) are lower. Many of their errors are readings that are both acceptable in context (例 れい / ためし, 後 ご / あと), so a
bar like WHD's (0.975) would need a cleaner gold than Wiktionary gives. Apart from Russian (below), none of these languages
has human-labelled sentences of WHD quality, so the bar cannot be checked the way it was for English.

**Russian against human labels.** Russian has a WHD-grade human-labelled set: RussianHomographDataset (iv-stoliar,
GPL-3.0, used for evaluation only and not redistributed). It holds 85k hand-annotated Russian National Corpus contexts
for 56 stress homograph pairs and one triad. `scripts/analysis/labeler_gold.py` samples ≤ 50 contexts per (word form, reading):
7,724 items over 57 homographs, the word once per context, written without stress marks and with ё as е. It holds the
same labeler and prompt to the WHD bar (0.975 on the 2.5th percentile; 0.98 when this was run). Homographs alternate between dev and test; the
rule fixed before the run was to adopt the model's reasoning mode iff it scores higher on dev. Unparsed replies are
asked once more on their own and count as wrong if they still fail (`assets/gop/labeler_gold_ru-stoliar*.json`,
`slurm/labeler_gold_job.sh`).

| labeler | all (n = 7,724) | dev | **test** | lexical + different-POS, test (n = 725) | intraparadigmatic, test (n = 1,900) |
|---|---|---|---|---|---|
| Qwen3.8-27B, reasoning off (the English configuration) | 0.949 [0.944, 0.954] | 0.956 | 0.939 [0.931, 0.947] | 0.966 [0.952, 0.977] | 0.923 [0.911, 0.935] |
| Qwen3.8-27B, reasoning on (adopted on dev) | 0.980 [0.977, 0.983] | 0.984 | **0.973 [0.968, 0.979]** | 0.982 [0.972, 0.990] | 0.969 [0.961, 0.977] |

With reasoning off, most errors are intraparadigmatic pairs after the numerals два / три / четыре. There the noun
takes the genitive singular and its stress (два сло́ва, три мо́ря, четыре козы́), and the model reads it as a plural
(254 of 280 intraparadigmatic errors go genitive → plural). Reasoning fixes most of them. The dataset's own labels are
not perfect either (родовыми замками "family castles" is labelled *lock*).

**Russian against the 0.975 bar.** The settings are temperature 0, seed 0 and reasoning on at the template's default effort
(xhigh). On all 7,724 items, the way English was read on all of WHD's `eval` split, the labeler **passes**: 0.980
[0.977, 0.983]. On the held-out test homographs alone, which is the clean read because reasoning was chosen on dev, it
**does not**: 0.973 [0.968, 0.979]. Its different-word homographs alone reach 0.982 [0.972, 0.990]. English stays on its
validated configuration (reasoning off) for the shipped labels. With reasoning on, English scores 0.991 [0.986, 0.996]
on WHD, so the reasoning-on labeler passes 0.975 in both languages on the full sets. It is 0.018 higher in English than
in Russian, and on Russian's held-out half it is still under the bar.

The model's own default sampling (temperature 1.0, top_k 20, top_p 0.95 from its `generation_config.json`, reasoning on
at the template's default effort, xhigh) does not change this. On 1,500 random test-homograph items, five seeds score
0.971–0.977, with lower bounds 0.963–0.969. A plurality vote over the five scores 0.975 [0.967, 0.983], against 0.972 for
temperature 0 on the same items. The paired difference is +0.003 [−0.001, +0.009] for the vote and +0.003 [−0.002,
+0.007] for the seed mean. No seed and not the vote clears 0.975 on the lower bound (best: 0.969), so the settings stay at
temperature 0. All five seeds miss the same 21 items
and disagree on only 34, so the remaining errors are systematic, not sampling noise
(`assets/gop/labeler_gold_ru-stoliar_sampling.json`).

**Letting the labeler abstain does not help.** The prompt `abstain-v1` (`wikt-sense-v1` plus "answer `unsure` if the
sentence does not settle the reading"; an abstained clip would get no label) was run with the rule fixed before any label
(`ABSTAIN_RULE` in `scripts/analysis/labeler_gold.py`). Abstention is scored as precision on answered items plus coverage. Test is
read only if dev beats the reasoning-on dev accuracy with coverage ≥ 0.80, and the labeler passes iff the test lower bound
is ≥ 0.975 with coverage ≥ 0.80. Dev: 0.985 [0.981, 0.988] against 0.984 before, coverage 99.9%, so it went to test.
Test: **0.976 [0.970, 0.981]**, coverage 99.9%, which **misses**. The model abstained on 5 dev and 2 test items. The +0.003
over `wikt-sense-v1` on the same test items comes from changed answers (24 errors fixed, 17 correct answers broken), not
from abstaining. The remaining errors are confident, matching the sampling result above: a prompt-side exit does not find
them (`assets/gop/labeler_gold_ru-stoliar_think_abstain-v1_{dev,test}.json`).

**French, German, Japanese and Chinese against the best available gold.** Same labeler and prompt, temperature 0, and the
same dev/test split by word (`scripts/analysis/labeler_gold.py`, `assets/gop/labeler_gold_<set>[_think].json`). The items are a
balanced sample per (word, reading), which is harder than a corpus's natural reading frequencies.

| set | gold | n | reasoning off | reasoning on | reasoning on, test words |
|---|---|---|---|---|---|
| `zh-cpp` | CPP test (g2pM, Apache-2.0): two native annotators, disagreements dropped; options are the CC-CEDICT readings | 4,103 | 0.702 [0.689, 0.716] | 0.884 [0.875, 0.894] | 0.890 [0.877, 0.903] |
| `ja-bench` | Beam-JA-Yomi homographs (native-approved) + ja-tts-g2p-bench, word level | 218 | 0.771 [0.711, 0.826] | 0.798 [0.748, 0.849] | 0.768 [0.688, 0.839] |
| `ja-kanji` | Zhang 2023: one kanji's reading in context, one annotator (CC-BY-SA) | 1,522 | 0.719 [0.697, 0.742] | 0.847 [0.828, 0.865] | 0.861 [0.836, 0.883] |
| `fr-wikt` | fr.wiktionary examples of words in « Homographes non homophones » (797 words; 131 with examples for two readings) | 763 | 0.971 [0.959, 0.983] | 0.983 [0.973, 0.992] | 0.986 [0.972, 0.997] |
| `de-wikt` | de.wiktionary examples (no curated list; transcription-variant pairs dropped) | 736 | 0.935 [0.917, 0.952] | 0.957 [0.942, 0.970] | 0.952 [0.929, 0.972] |

No Qwen run passes 0.975 on its own. A second predictor that errs differently can filter the labels: an exemplar is kept
only when both agree. The candidates were a dedicated reading model where one exists (g2pM for Chinese, OpenJTalk for
Japanese) and, for every set, a larger LLM from another family. That LLM is MiMo-V2.5-Pro (Xiaomi, 1.02T MoE / 42B
active, MIT), on Zyphra Cloud. It got the same prompt, at temperature 0 and seed 0, with the provider's default reasoning
(`labeler_gold.py validate --provider zyphra`). It is not pinned: the provider can change it. Results are in
`assets/gop/labeler_second_opinion.json` and `labeler_gold_<set>_mimo-v2.5-pro.json`. The rule was fixed before any
result: keep the label when Qwen (reasoning on) and the second predictor agree, and require the agreement's lower bound
to be ≥ 0.975.

| set | second predictor | second alone | Qwen ∧ second: coverage | accuracy [95% CI] | dev words | test words |
|---|---|---|---|---|---|---|
| `ru-stoliar` | MiMo-V2.5-Pro | 0.981 [0.978, 0.984] | 99% | **0.986 [0.984, 0.989]** | 0.989 [0.986, 0.992] | **0.982 [0.978, 0.987]** |
| `fr-wikt` | MiMo-V2.5-Pro | 0.987 [0.978, 0.995] | 98% | **0.993 [0.987, 0.999]** | 0.992 [0.982, 1.0] | 0.994 [0.986, 1.0] |
| `de-wikt` | MiMo-V2.5-Pro | 0.957 [0.942, 0.970] | 96% | 0.976 [0.965, 0.986] | 0.976 [0.960, 0.989] | 0.976 [0.958, 0.991] |
| `zh-cpp` | g2pM | 0.947 [0.940, 0.954] | 86% | **0.984 [0.980, 0.988]** | 0.982 [0.975, 0.988] | 0.987 [0.981, 0.992] |
| `zh-cpp` | MiMo-V2.5-Pro | 0.923 [0.915, 0.931] | 89% | 0.958 [0.952, 0.965] | 0.954 [0.943, 0.964] | 0.963 [0.954, 0.971] |
| `ja-bench` | MiMo-V2.5-Pro | 0.908 [0.867, 0.945] | 85% | 0.919 [0.876, 0.957] | 0.936 [0.883, 0.979] | 0.901 [0.835, 0.956] |
| `ja-bench` | OpenJTalk | 0.633 [0.569, 0.693] | 59% | 0.876 [0.822, 0.930] | 0.844 [0.750, 0.922] | 0.908 [0.831, 0.969] |
| `ja-kanji` | MiMo-V2.5-Pro | 0.909 [0.894, 0.923] | 85% | 0.945 [0.933, 0.958] | 0.956 [0.939, 0.972] | 0.935 [0.916, 0.953] |
| `ja-bench`, prompt ja-v3 | MiMo-V2.5-Pro | 0.913 | 86% | 0.941 [0.909, 0.973] | 0.967 [0.922, 1.0] | 0.918 [0.856, 0.969] |
| `ja-kanji`, prompt ja-v3 | MiMo-V2.5-Pro | 0.926 | 83% | 0.972 [0.962, 0.980] | 0.973 [0.959, 0.986] | 0.970 [0.956, 0.983] |

Notes by language:
- **French:** the first build of this gold (245 items, 61 words) lacked the classic heteronyms, because shared page
  pronunciations merged their readings (Method, above). With each entry's headword pronunciation, 737 of the editors'
  797 words are heteronyms (was 525) and 131 have examples for two readings. On that gold Qwen is 0.983 [0.973,
  0.992], 0.003 under the bar at the lower bound. About 10 of its 13 errors are its own: *mes gens* read as the Roman
  *gens*, *le lacs* "snare" as the plural of *lac*, *soit huit matchs*, *corner* "scrape a bowl". MiMo-V2.5-Pro alone
  passes (0.987 [0.978, 0.995]), and Qwen ∧ MiMo passes with margin on 98% of items, on dev and test words alike:
  **the French labeler is Qwen ∧ MiMo**. Verb-form readings of the *-ent* words (*président* /pʁe.zid/, *content*
  /kɔ̃t/) have no example sentence on Wiktionary, and the UD French treebanks have almost none (9 category words with
  both readings, 2 with ≥ 5). That class stays outside the gold.
- **German:** the gold, not the labeler, is the main problem. Qwen ∧ MiMo agree against the gold on 17 items, and about
  13 of those are gold errors: examples filed under the other reading of a merged page (*Band*, *Bug*, *Loser*, *Snack*,
  *Walker*, *Burren* the Irish region, *Aubergine* the colour), plus multiword entries that parse badly. The 0.976
  agreement is therefore a floor, but by the rule German has no validated labeler until its gold is cleaned.
- **Russian:** the set is human-labelled (RussianHomographDataset, above), so this is the cleanest check here. MiMo alone
  scores 0.981 [0.978, 0.984] (test homographs 0.977 [0.972, 0.982]). Qwen ∧ MiMo keeps 98.5% of the test items at
  **0.982 [0.978, 0.987]**, which clears 0.975 on the held-out homographs that Qwen alone (0.973) and Qwen with
  `abstain-v1` (0.976 [0.970, 0.981]) missed. **The Russian labeler is Qwen ∧ MiMo.** No reading loses its labels: the
  lowest per-(homograph, reading) agreement coverage is 82% (холода́, "colds"; the rest are ≥ 92%). The weak class is
  intraparadigmatic IV (feminine inanimate, *страны́* / *стра́ны*): 0.955 on the test items both agree on, so those
  homographs carry more label noise than the rest. MiMo is not pinned (see above).
- **Chinese:** the gold is good, and the labeler is weak on tone-only and rare readings. A dedicated polyphone model, g2pM
  (trained on CPP train), scores 0.947 [0.940, 0.954] on the same items. Keeping only labels on which g2pM and the LLM
  agree gives **0.984 [0.980, 0.988] on 86% of items**. That two-model filter passes, and is the Chinese exemplar
  labeler. MiMo is no substitute here: 0.923 alone and 0.958 in agreement with Qwen.
- **Japanese:** no combination passes. With the generic prompt, MiMo alone is 0.908 and 0.909, and in agreement with
  Qwen 0.919 and 0.945. When both LLMs agree against the gold, they mostly pick the everyday reading where the gold has
  the literary one (理由 わけ, 一日の長 いちじつ, 娘 こ). These are model errors, though a few gold readings are debatable
  (その後 ゴ vs あと). The generic prompt also suits Japanese badly: the options are bare kana (the gold sets carry no
  meanings), and it says nothing about a kanji inside a compound. Two Japanese prompts (`wikt_heteronyms.build_prompt_ja`)
  were run with both models. **ja-v2** explains readings: katakana on'yomi vs hiragana kun'yomi; find the whole word
  first; sound-changed forms are separate options; conventional readings in idioms, names and counters. **ja-v3** adds
  JMdict glosses for each (word, reading) that JMdict lists (EDRDG, CC-BY-SA; 233 of the 302 ja-bench pairs). The choice
  was made on dev words of both sets pooled, by Qwen ∧ MiMo agreement accuracy: original 0.954, ja-v2 0.966, ja-v3
  0.972. On the test words, ja-v3 raises the agreement to 0.918 [0.856, 0.969] on ja-bench (was 0.901) and 0.970 [0.956,
  0.983] on ja-kanji (was 0.935); pooled 0.963 [0.950, 0.975]. That is closer, but still under the bar. Qwen alone
  barely moves (ja-bench dev 0.849 vs 0.830). Under the longer instructions its reasoning more often exceeds the 6,000-token cap
  (96 ja-kanji items still unparsed after the re-ask, counted wrong; 14 with the original prompt). A first run of both
  variants asked for "the reading id" without an example; the models then often answered with the kana, so the
  wording now gives one (`1: r2`), and only the rerun is reported.

**Japanese gold, wider search.** The word-level gold above is 218 sentences. Sources searched for more human-labelled
readings in context, counted on yomikata's list of 130 heteronymous forms (MIT; the forms Sato et al. 2022 and yomikata
disambiguate):

| source | licence | what labels the reading | labelled occurrences of the 130 forms | forms with ≥ 2 readings attested | use |
|---|---|---|---|---|---|
| NDL furigana corpus, Aozora Bunko (huriganacorpus-aozora) | No Copyright | a human Braille transcriber's kana, aligned to the print text by dictionary matching | 87,924 (1.5M sentences) | 114 (90 with ≥ 10 each) | `ja-aozora` |
| Tatoeba / Tanaka corpus B-lines | CC-BY 2.0 FR | the reading an editor wrote on the JMdict index | 3,118 | 23 | `ja-modern` |
| KWDLC (web document leads) | none stated; kept local | morphological readings corrected by hand | 753 | 16 | `ja-modern` |
| JSUT basic5000 (jsut-label) | CC-BY-SA 4.0 | the kana actually uttered | 348 | 17 | `ja-modern` |
| AJIMEE-Bench (kana-kanji conversion) | – | input kana of 200 items | 9 | 0 | – |
| Joyo Kanji Yomi Benchmark (sbintuitions, 2026) | MIT | native-speaker-verified reading of one kanji, 3 sentences × 4,378 readings | kanji level | – | readings mostly fixed by the word or okurigana (固める / 固い / 固定), so not a context test; a ready TTS kanji-reading benchmark with its own kana ASR |
| YOMI-Bench (2026) | – | readings of words, no sentence context | – | – | – |
| Not open: BCCWJ core, CSJ, Kyoto Text Corpus (Mainichi text), the NDL book-title corpus (titles only), company polyphone sets | | | | | – |

Options for both sets come from the 130-form list by two rules, fixed on the inventory before any labeler ran
(`labeler_gold.ja_heteronym_options`). Readings whose first JMdict gloss is the same are variants of one word and
form one option (明日 あす / あした, 故郷 こきょう / ふるさと, 角 かど / すみ); forms left with one option drop out
(今日, 玩具). Readings JMdict does not list for that spelling are dropped (表 あら, 係 かか: stems whose okurigana
decides the reading). Both models used the chosen ja-v3 prompt; nothing was re-selected on these sets.

| set | items / forms | Qwen | MiMo-V2.5-Pro | Qwen ∧ MiMo: coverage | accuracy [95% CI] |
|---|---|---|---|---|---|
| `ja-aozora` (literature, Meiji to early Showa) | 1,060 / 50 | 0.687 | 0.783 [0.758, 0.808] | 74% | 0.865 [0.841, 0.887] |
| `ja-modern` (Tatoeba, KWDLC, JSUT) | 137 / 7 | 0.832 | 0.920 [0.869, 0.964] | 91% | 0.919 [0.871, 0.968] |

On `ja-aozora` most MiMo errors are its own, and they are literary readings: 博士論文 はくし, 気吹の舎大人 うし (an
honorific), 何分かの後 なんぷん, 日向 ひゅうが as a lord's title. Some items are ambiguous (夜中 やちゅう / よなか in
period dialogue), and a few golds look wrong (礼拝 at a Buddhist temple, transcribed れいはい). Qwen's reasoning
exceeds the 6,000-token cap on 158 of these items. On `ja-modern`, 8 of the 10 items where both models agree against
the gold are gold problems: the Tatoeba index tags 何時 as いつ in 何時に再開するか, and 米文学 as こめ; and 博士
はくし / はかせ varies by source. So the labeler is probably better on modern text than 0.92, but 137 items on 7 forms
cannot show it. The open, large Japanese gold is literary, and on it the labeler is far below the bar. A modern
word-level gold of a few hundred sentences per reading would need human checking.

**Three labelers for Japanese** (`labeler_second_opinion.py` → `labeler_second_opinion.json` `ja_three_way`; rule
`JA_THREE_RULE`, fixed before any number). This was tried as the first step of an EXC grade for the staged Japanese
set:

- A label is kept only when Qwen (ja-v3), MiMo (ja-v3) and OpenJTalk all pick the same option.
- The filter is held to the modern word-level gold (`ja-bench` + `ja-modern`, pooled), which is the kind of target and
  text the mining would use.
- Dev words come first; test is read only if dev clears 0.975 on the lower bound.

Dev: **0.927 [0.873, 0.973]** on 60% of 184 items, so the bar is missed and test stays unread. The three-way filter does
pass on the kanji-level sets: `ja-kanji` 0.989 [0.982, 0.996] and `ja-joyo` 0.990 [0.985, 0.994], both on ~60%. The
literary `ja-aozora` is 0.835. Of the eight dev items where all three agree against the gold, six are gold problems or
both readings fit:

- 何時 is tagged いつ / なんどき four times (何時に再開するか, 何時に帰ってくるの, 何時に来ると, 何時がご都合); all three
  labelers say なんじ, which is right or equally fine.
- 理由 わけ / りゆう are both acceptable in ちゃんとした理由がある.
- 市場に出す牛 いちば / しじょう is borderline.

Two are real labeler errors: 一分 いちぶ in a samurai's line, and 義兄さん にい. The labeler is probably near the bar
on modern words, but no open gold can show it. A Japanese exemplar labeler needs a human-checked modern word-level gold
of a few hundred sentences per reading. Until one exists, the EXC route for Japanese stops here, before any mining.

**Joyo Kanji Yomi Benchmark: its gold and its instrument.** The benchmark (sbintuitions, MIT; every reading of the
2,136 regular-use kanji in three native-speaker-verified sentences) now runs as the `joyo` set of the condition cross
(README; `scripts/score/score_joyo.py` runs the benchmark's own toolkit). Before its numbers are read, two checks.

*Labeler on its gold* (`ja-joyo`: 3,559 items, one sentence per reading of the 1,323 kanji with several readings;
options are the benchmark's reading keys, prompt ja-v3). Qwen 0.874, MiMo-V2.5-Pro 0.951 [0.944, 0.958], Qwen ∧ MiMo
0.972 [0.966, 0.977] on 88% (dev and test kanji alike), so not quite the bar. The 89 items where both agree against
the gold are of three kinds:
- **Labeler errors on rare but right readings**: 出初め ぞめ, 夜が明ける よ, 七日 なの, 土壇場 タン, 法主 ホッ, 開眼 ゲン,
  疾病 ヘイ, 発起 ホツ, 相殺 サイ.
- **Key granularity, not reading errors**: the benchmark keys one spoken reading several ways (白かった しろい / しろ,
  代わる かえる / かわる, 台風 フ with the long vowel left outside the tag).
- **Gold slips**: in the reading key only (惨状 ザン, 贈与 ソウ, whose tagged spans `<サン>`, `<ゾー>` are right, so
  Kana-CER is unaffected), or in the tagged span too (不用意 `<ブ>`, 畑で働く `<ハタ>`).

Across all 7,038 on-reading items the tagged span differs from the key's reading, beyond rendaku, gemination or a long
vowel left outside the tag, on 7 (併合 tagged `<イ>`). The scoring gold is clean to well under 1%.

*The instrument* (`scripts/analysis/joyo_instrument_check.py`; `assets/gop/joyo_instrument.json` on the vLLM transcriptions the
pipeline scores with, `joyo_instrument_transformers.json` on the toolkit's own transformers pipeline, in brackets):

| test | n | result |
|---|---|---|
| human speech, JSUT basic5000 (one speaker; the kana she uttered, hand-annotated), sentence Sent-Kana-CER | 5,000 | 1.08% [1.02, 1.14] (1.06%); 74% of sentences exact |
| same, heteronym spans (yomikata forms, reading pinned by the uttered kana): false errors on a right reading | 326 | 2.5% [0.9, 4.3] (2.1%) |
| sensitivity: Qwen3-TTS reads the target kanji written in hiragana as another on'yomi of it; flagged (Kana-CER > 0) | 400 | **98.8% [97.5, 99.8]** (98.8%) |
| control: the same with the gold reading in hiragana; exact | 400 | 91.3% [88.5, 94.0] (91.8%) |

So kana-whisper flags a wrong reading almost always. Two failure modes come with it:
- **A language prior that pulls toward the common reading.** On human speech it wrote 哀悼の意を表します as アラワシマス
  twice where the speaker said ひょう, 自動車の市場 as イチバ (said しじょう) and 銀一行 as イチコー (said いっこう). This
  is the bias that matters for heteronyms: a correct rare reading can be marked wrong, and a TTS that says the common
  reading where the rare one is gold may pass. It is also behind most of the 5 wrong readings the probe missed (主客
  read キャク, heard カク).
- **The toolkit's span alignment.** When the transcript differs near the target, the alignment can claim too much and
  give a Kana-CER above 1: 24 of the 33 flagged controls; the other 9 are the TTS stumbling on hiragana inside a
  compound (公へい → エイ). Uncapped, those dominate the mean (control 0.18 raw against 0.08 capped at 1). The
  benchmark's headline Kana-CER is that uncapped mean, so `joyo.txt` also carries the exact-reading rate and a capped,
  coverage-strict Kana-CER; compare systems on those.

*The two ASR backends.* The toolkit transcribes with the transformers Whisper pipeline. `score_joyo.py` serves the same
two models with vLLM by default (same decoder prompt, greedy). That runs about 6× faster: 3,400 clips a minute, against
about 13,000 in 25 minutes. Both backends were run on VoxCPM2 and Qwen3-TTS:
- **Kana transcriptions identical** (punctuation aside): 97.2% and 99.1%.
- **Exact-reading rate** moved by 0.02 points; **capped Kana-CER** by 0.03.
- **The toolkit's means moved more**: uncapped Kana-CER 1.60 → 0.68 and 0.92 → 1.04, Sent-Kana-CER up to 5 points,
  CER up to 4.

Most of that comes from the 0.1% of clips over 30 s (looping generations). The pipeline cuts them into 30 s chunks;
vLLM splits them at low-energy points. Results tables lead with the two invariant numbers.

*Results* (`joyo_clean/ja`, 13,095 items, vLLM backend; RESULTS_CONDITIONS.md):

| system | read exactly [95% CI] | Kana-CER capped | read exactly, kanji with ≥ 2 readings | on / kun | Sent-Kana-CER | CER | scored |
|---|---|---|---|---|---|---|---|
| kokoro (preset voice, G2P front end) | **94.7%** [94.4, 95.1] | 4.0% | 94.3% | 95.7 / 93.6% | 2.5% | 4.7% | 99.9% |
| zonos2 | 88.2% [87.6, 88.7] | 9.9% | 87.3% | 88.5 / 87.7% | 8.7% | 14.7% | 99.3% |
| Qwen3-TTS 1.7B | 74.6% [73.9, 75.4] | 21.0% | 71.9% | 75.9 / 73.1% | 13.3% | 11.4% | 100.0% |
| VoxCPM2 | 72.3% [71.5, 73.0] | 23.1% | 69.3% | 73.6 / 70.7% | 10.4% | 9.9% | 99.9% |

Kokoro reads through an explicit Japanese G2P (misaki, OpenJTalk), and on kanji readings the end-to-end cloning
systems trail it. A 2.5% false-error floor and a pull toward common readings apply to every row alike. The gaps between
systems (6 to 22 points) are far larger than either.

**Staged sets** (`scripts/prep/build_hetero_candidates.py` → `assets/gop/hetero_sets/<lang>.jsonl`; zh is built into a
`homograph` set by `build_eval_sets.py` and graded by EXC, ja is built and graded by kana transcription and grown from Aozora, §7; de is staging only). Each core is 60 heteronyms × 2 readings with a gold
reading per sentence, from human-labelled or human-written sentences that are TTS-ready (§7). Per-word in-the-wild
coverage counts transcripts with the word once in 1–30 s; Emilia is projected from 8 tars, and Granary is read in full for
de:

| lang | words | sentences from | words with ≥ 40 hits | caveat |
|---|---|---|---|---|
| zh | 60 | CPP train (human labels); of 93 candidates, 60 by seeded shuffle | 54 (51 with ≥ 20 per reading, by g2pM) | some rare surname readings (覃, 僮) |
| ja | 60 | 32 words with both readings human-approved, 28 from English-Wiktionary examples (rebuilt 2026-11-05, §7) | 46 (first build; 14 words changed since) | includes drama-name readings (一人 かずと) |
| de | 15 | de.wiktionary examples (≥ 2 TTS-ready per reading) | 10 | real stress pairs (*durchsetzen*, *umgehen*) mixed with loanwords |

Chinese went through the English pipeline (§7); French did too, from fr.wiktionary examples, and was dropped (§7). German
needs a curated word list and a cleaner gold before the bar can be read. Japanese has no labeler that passes; it is graded by kana transcription instead (§7).

**Human audio to mine.** Transcript hits per lexical heteronym (exactly once in a 1–30 s segment):
- Granary/YODAS ASR manifests (CC-BY): scanned in full for 9 European languages.
- Emilia (CC-BY-NC): a sample of 4 tars per language, scaled by the tar count.
- Japanese and Chinese counts are substring matches, which also count the word inside longer words. The Chinese
  figure comes from 4 of 920 tars (scale ×230). Both are upper bounds.

≥ 40 hits is roughly what 8 exemplars per reading needs before sense labelling. The minority reading of a word can
still be too rare.

**Verdict.** Russian is the one language here that can be validated the way WHD validated English (above). Qwen alone
passes 0.975 on all items and misses it on held-out homographs; Qwen ∧ MiMo passes on held-out homographs too (0.982
[0.978, 0.987]), but on the mined Russian clips both instruments then miss their bar (EXC 0.758, CTC 0.789, §7). French, German and Russian have everything else the English pipeline uses: an inventory, sense-labelled
examples, a labeler near its English accuracy on those examples, and enough in-the-wild audio for the common heteronyms.
Japanese and Chinese have large inventories and audio, but a weaker labeler check. Arabic, Persian, Hebrew and Tagalog
have heteronym-rich inventories but too few examples to validate a labeler, and no open corpus was scanned. The
inventories are noisy enough (transcription variants, variant stresses of one word) that a test set would still need
a curation pass: frequency, both readings current, and a native-speaker or labeler check per word.

**Licence.** Wiktionary text, including the examples, is CC-BY-SA 4.0 / GFDL. Sentences taken from it into a published
set carry share-alike. Inventories (word lists with pronunciations) are less of an issue.

```bash
# downloads (CPU): results/_gop_bench/wikt/raw-wiktextract-data.jsonl.gz and native/<code>-extract.jsonl.gz from kaikki.org
.venv/bin/python scripts/prep/wikt_heteronyms.py subset --source en && .venv/bin/python scripts/prep/wikt_heteronyms.py subset --source native
.venv/bin/python scripts/prep/wikt_heteronyms.py inventory --source en && .venv/bin/python scripts/prep/wikt_heteronyms.py inventory --source native
.venv/bin/python scripts/prep/wikt_heteronyms.py recall --source en          # gold lists in results/_gop_bench/wikt/gold/
sbatch slurm/wikt_validate_job.sh                                       # labeler on Wiktionary examples (GPU)
.venv/bin/python scripts/prep/wikt_heteronyms.py coverage --langs ru,de,fr,pt,nl,it,uk,pl,sv --corpus granary
.venv/bin/python scripts/prep/wikt_heteronyms.py coverage --langs de,fr,ja,ko,zh --corpus emilia
.venv/bin/python scripts/prep/wikt_heteronyms.py report                      # -> assets/gop/wikt_heteronyms_summary.json
```

## 7. Chinese and Japanese `homograph` grades, and the dropped French and Russian attempts

`homograph` is built for Chinese too (`build_eval_sets.FAMILY_LANGS`), in all five reference conditions, and graded by
EXC because its pre-registered validation passed. A French set was built the same way, missed the bar and was dropped
(end of this section).

**Set** (`scripts/prep/build_hetero_candidates.py` → `assets/gop/hetero_sets/zh.jsonl` →
`build_eval_sets.texts_homograph_hetero`). 60 heteronyms × 2 readings × 1 sentence from CPP train sentences (Chinese
Wikipedia, two native annotators). Rules fixed before any audio: the sentence must be TTS-ready (one line, sentence-final
punctuation, no markup or lyric separators, 10–50 characters starting with a Han character, an opening bracket or a
number followed by Han, no Latin word of 3+ letters). Provenance carries `wordid` = `<word>:<reading>`, `pron_ipa`
(pinyin → IPA by `utils/pinyin_ipa.py`, tone in `tone`) and `senses` (both readings, so the scorer needs no external
inventory). 17 of the 51 scorable words are tone-only pairs (丧 sang1 / sang4): PhoneticXeus has no tone symbols, so only
EXC can separate them.

Generated with zonos2, Qwen3-TTS 1.7B and VoxCPM2 in all five conditions and Kokoro (`zf_xiaobei`) on `clean`,
with `CROSS_SCORE=0 slurm/cross_dev_job.sh` (stops after generation). The leaves then got the core metrics (WER_CLIP,
speaker similarity and the MOS score of that checkout, MSR-UTMOS) from `slurm/cross_dev_job.sh` with `CROSS_LANGS=zh`,
whose core scorers matched the main checkout's for Chinese at the time (the main checkout's uncommitted changes added
other languages, omniASR, `norm` and NVMOS).

**Exemplar bank** (`scripts/prep/mine_pron_exemplars.py --target-lang zh`, under `results/_gop_bench/exc_zh/`):

| | Chinese |
|---|---|
| Corpora scanned | Emilia ZH (920 tars), VoxBlink2 (Granary has no Chinese) |
| Candidates (word once in a 1–30 s segment; ≤ 1,200 per word and corpus, ≤ 5 per speaker) | 68,411 |
| First labeler, whole pool | g2pM 0.1.2.5: 68,394 |
| Second labeler, where the first chose a tested reading (≤ 80 per reading and corpus, ≤ 3 per speaker) | Qwen3.8-27B, reasoning on: 10,288 |
| Agreement where both answered | 0.737 |
| Exemplars selected (≤ 50 per reading and corpus, ≤ 3 per speaker) | 5,975 (Emilia 4,699, VoxBlink2 1,276) |
| Usable reading classes (≥ 8 clips, ≥ 4 speakers) | 108 of 111 |
| Words with both readings usable | 51 of 60 |

A clip is labelled only when both labelers pick the same option and it is one of the word's two tested readings: the
validated filter (`assets/gop/labeler_second_opinion.json`: Qwen ∧ g2pM 0.984 on human gold), with the options built
exactly as for the validated sets (`labeler_gold.label_options`). Asking the second labeler only where the first chose a
tested reading keeps the same clips as asking both everywhere, up to the cap. Transcripts stay verbatim (g2pM was
validated on full-width punctuation).

**Alignment.** The canonical phone sequence of a clip is the sentence's G2P with the target replaced by the reading's IPA:
one word per Han character through CharsiuG2P `zho-s`; its tone letters are outside PhoneticXeus' vocabulary and drop out.
Chinese has its own FLEURS-R calibration (`calibration_zh.json`; held-out p1 flag rate 1.12%), used for the exemplar QC;
λ / norm are carried over from English (`config_zh.json`: no Chinese injection benchmark exists).

**Pre-registered rule** (`VALIDATE_RULE` in `mine_pron_exemplars.py`, fixed before any fr/zh EXC number): heteronyms split
by sorted word, even index dev, odd test; every embedded clip is read against its word's two reading centroids with its own
speaker left out (geometric median of the other speakers' clips; typicality table without that speaker's rows); prediction
= `decide_from_typ` (tie / neither wrong); a word counts only if both readings are usable; encoder:layer = highest dev
accuracy over HuBERT-large L12/18/24, Whisper-large-v3 L16/24/32 and multilingual mHuBERT-147 L6/9/12; EXC grades the
language iff the 2.5th percentile of test accuracy under a word-cluster bootstrap (10,000 draws) is ≥ 0.85. The CTC forced
choice is not a fallback here (`ctc_fallback: false`): it was validated for English only, and cannot hear tones.

| | Chinese |
|---|---|
| Encoder:layer chosen on dev words | Whisper-large-v3 L32 (dev 0.863, 27 words) |
| Test accuracy, held-out speakers [word-bootstrap 95% CI] | **0.883 [0.859, 0.903]**, 24 words, 2,789 clips |
| Bar: 2.5th percentile ≥ 0.85 | passed: graded by EXC |
| Tone-only / segmental test words | 0.874 (17) / 0.903 (7) |

Dev grid: HuBERT-large 0.810 / 0.799 / 0.778, Whisper 0.784 / 0.833 / 0.863, mHuBERT-147 0.814 / 0.808 / 0.798.

**Known answer on synthetic speech.** Human held-out speakers do not show how the instrument behaves on TTS audio. As for
English (`bench_kokoro_homograph_en.json`), Kokoro gives a known answer: Kokoro-82M reads Chinese through misaki's legacy
front end (cn2an, jieba, pypinyin citation tones), so the reading it was fed is known (`gop_kokoro.py senses`;
`mine_pron_exemplars.py tts-check` → `instrument_zh.json` `evidence.kokoro_known_answer`). EXC agrees with Kokoro's reading
on 0.753 of 101 items, 8 `neither`, 0.835 where it commits (English: 0.80, 5 of 116 `neither`). Kokoro's front end itself
reads the gold on 84 of 101. Both checks were run with the `neither` gate. English without it: 0.83 (§8). Those numbers
(the Kokoro leaf of the 120-item build) are kept under `evidence_with_gate` in `instrument_zh.json`. On the 1,500-item
build (key regenerated 2026-12-07 in Kokoro's own environment: its front end reads one of the two readings on 1,493
items and the gold on 1,174), without the gate and with bounded edge spans, EXC agrees with Kokoro's reading on 0.837
of 1,493 items (0.841 on the 1,486 it does not call a tie) (`evidence.kokoro_known_answer`).

**A bug this check found.** `utils.pron.WORD_RE`'s number pattern (`\S*\d\S*`) assumes space-separated words; on Chinese it
swallowed everything after a number into one wildcard, and when the target sat in that tail the whole tail was replaced by
the reading's IPA, so the span failed (`span_long`). 38 of the 120 Chinese sentences contain digits. With `WORD_RE_ZH`
stopping number runs at Han characters, Kokoro agreement went from 0.614 to 0.753 (`neither` 24 → 8, of which alignment
failures 10 → 0). Only 110 of 5,975 exemplars contain digits: the exemplars were re-embedded and the same rule re-run (held-out
accuracy 0.878 → 0.883, same encoder and layer).

**Chinese grades** on the 120-item build, scored with the `neither` gate (share of the 102 scorable items read in the
gold reading; then the `neither` count). The current grades, on the 1,500-item build and without the gate, are in
`RESULTS_CONDITIONS.md` and §8:

| System | `clean` | `tel` | `opus` | `gsm` | `short` |
|---|---|---|---|---|---|
| kokoro | 74.5 · 8 | – | – | – | – |
| zonos2 | 63.7 · 21 | 71.6 · 11 | 70.6 · 14 | 70.6 · 13 | 68.6 · 19 |
| Qwen3-TTS 1.7B | 80.4 · 5 | 81.4 · 4 | 82.3 · 4 | 81.4 · 3 | 81.4 · 3 |
| VoxCPM2 | 77.5 · 6 | 79.4 · 4 | 79.4 · 7 | 82.3 · 1 | 75.5 · 9 |

The instrument is right about 84–88% of the time on a single item, so a system that always read the gold would score
about that. A grade over 102 items carries a 95% interval of about ±8 points, so gaps under about 10 points between two
systems are noise. zonos2 draws 2–5× the `neither` of the other systems, and those are mostly broken generations: on `clean`
its 21 `neither` items have a median CER of 0.83 (13 above 30%), against 0.05 for the items it committed on; zonos2 also runs
away on 4–17 of the 120 items per condition. The other systems' `neither` items are mostly intelligible (median CER
0.13–0.19). Counting those as wrong is the intended reading: the word was not said. Since 2026-12-07 the gate is off
(§8), so such an item gets one of the two readings unless the clip fails the report's failure rule; this zonos2
observation is the one measurement on record in which the Chinese gate caught mostly broken audio.

**Limits.** The labels' precision on in-the-wild ASR transcripts is not measured: the filter was validated on human-written
sentences, and the low agreement (0.737) shows the gap. The bank is entirely CC-BY-NC (Emilia, VoxBlink2). Validation is
on held-out speakers of the same corpora (mostly spontaneous speech), not on read sentences.

```bash
.venv/bin/python scripts/prep/build_hetero_candidates.py                       # staged sets (zh, ja, de)
for c in clean tel opus gsm short; do
    .venv/bin/python scripts/prep/build_eval_sets.py --text homograph --ref $c --lang zh --n 120 --seed 0; done
CROSS_SCORE=0 CROSS_LANGS="zh" CROSS_SETS="homograph_clean homograph_tel homograph_opus homograph_gsm homograph_short" \
    CROSS_SYSTEMS=zonos2_accurate sbatch --export=ALL slurm/cross_dev_job.sh     # likewise omni_qwen3-tts-1.7b, omni_voxcpm2
.venv/bin/python scripts/prep/build_gop_calibration.py --lang zh --out assets/gop/calibration_zh.json --devices cuda:0
M=".venv/bin/python scripts/prep/mine_pron_exemplars.py --target-lang"
$M zh targets; $M zh scan-voxblink2; for p in $(seq 0 63); do $M zh scan-emilia --part $p --parts 64; done
PYTHONPATH=/tmp/g2pm_pkg $M zh label-hetero --labeler g2pm             # first labeler (CPU)
SHARD=0/2 sbatch --export=ALL slurm/gop_label_hetero_job.sh            # Qwen; SHARD=1/2 on a second job
$M zh label-hetero --labeler merge && $M zh select
$M zh embed --classes hom --devices cuda:0,cuda:0; $M zh validate; $M zh bank
.venv/bin/python scripts/score/score_gop.py --data data/homograph_clean/zh --decode results/<sys>/homograph_clean/zh
~/.venvs/kokoro/bin/python scripts/analysis/gop_kokoro.py senses --data data/homograph_clean/zh --out assets/gop/kokoro_homograph_senses_zh.json
$M zh tts-check --decode results/kokoro/homograph_clean/zh
```

### Japanese: graded by kana transcription (2026-11-05)

No Japanese exemplar labeler passes (§6), so EXC is ruled out. Japanese is graded the way the Joyo benchmark grades
kanji (§6, Joyo):

- kana-whisper transcribes the generation.
- The Joyo toolkit aligns that transcription to a gold katakana with the target tagged.
- An item counts as read in its gold reading iff that span's Kana-CER is 0.

The staged sentences have no hand-written kana, so the gold katakana outside the target is OpenJTalk's pronunciation kana
(pyopenjtalk-plus 0.4.1.post10) and the target is its gold reading (`assets/gop/hetero_sets/ja_pron.json`;
`scripts/analysis/homograph_kana_check.py pron`). `score_gop.py` hands `homograph_*/ja` leaves to `score_joyo.py`, which writes the
same `gop.txt` / `gop.jsonl`.

**Set.** `assets/gop/hetero_sets/ja.jsonl` was rebuilt before any audio:

- The first build had no Japanese TTS-ready rule and carried a romanized dictionary entry and a poem with its English
  translation. The rule added is one line, 4–100 characters, no Latin letter, bracket or arrow.
- Wiktionary examples filed under two readings of one word (*火口*) were dropped.

The rebuilt core has 32 words with human-approved readings (Beam-JA-Yomi 48 sentences, ja-tts-g2p-bench 16) and 28 filled
from English Wiktionary usage examples (56). Some human readings are names (一人 かずと, as a given name).

**Aozora growth** (`AOZORA_RULE` in `scripts/prep/build_hetero_candidates.py`). The core has one sentence per reading for
almost every word, and no other modern source has more. So the set was grown from the NDL Aozora furigana corpus, where a
human Braille transcriber wrote the reading. Its gold is unchecked: the transcriber is sometimes wrong (§6), and the
text is Meiji to early Showa literature.

- **Candidates** (`labeler_gold.py items --set ja-aozora-pool`): 2,877 TTS-ready sentences, up to 30 per reading of 49
  forms.
- **Filter:** a sentence is kept only when Qwen3.8-27B (reasoning, ja-v3), GLM-5.3-Flash (ja-v3) and OpenJTalk all choose
  the transcriber's reading. Words whose options merge spelling variants are left out, and at most 6 sentences are kept
  per reading.
- **Labeler swap.** The rule named MiMo-V2.5-Pro as the third labeler. Zyphra Cloud served no MiMo for hours (404), so it
  was replaced by GLM-5.3-Flash after Qwen's pool labels and before any GLM pool label. On the same human gold GLM is at
  least as good as MiMo on three of the four sets: ja-bench 0.940 [0.908, 0.973] vs 0.913; ja-kanji 0.957 vs 0.926;
  ja-aozora 0.822 vs 0.783; ja-modern 0.898 vs 0.920 (`labeler_gold_<set>_glm-5.3-flash_ja-v3.json`).
- **Result:** 160 Aozora items. 8 new words, and 11 words already in the set gained sentences (米, 中間, 日向, 表, 見物,
  骨 the most). The set grew from 120 items / 60 words to **280 items / 68 words**. Aozora items carry their own
  `source` and are reported apart.

**Validation** (`KANA_RULE` in `scripts/analysis/homograph_kana_check.py`, fixed before any number; `assets/gop/instrument_ja.json`;
bootstrap by word cluster). Re-run on the grown set; the 120-item run is in brackets:

| test | n | result | bar |
|---|---|---|---|
| human speech: JSUT basic5000 heteronym spans whose reading the uttered kana pins (71 forms), gold built the same way | 326 | read right **0.969 [0.951, 0.987]** | 0.85: passed |
| Qwen3-TTS reads every staged sentence with the target in hiragana as each of its other readings | 307 (128) | flagged **0.974 [0.938, 0.997]** (0.961) | 0.85: passed |
| control: the same with the gold reading in hiragana | 280 (120) | read right 0.950 [0.910, 0.979] (0.967) | reported |

**Grades** (share of the 280 items read in the gold reading; then the `neither` count, a span heard as neither reading).
The 120-item leaves are kept in `results/_superseded_2026-11-05_ja120/`.

| System | `clean` | `tel` | `opus` | `gsm` | `short` |
|---|---|---|---|---|---|
| kokoro | 61.1 · 44 | – | – | – | – |
| zonos2 | 57.0 · 68 | 56.1 · 72 | 53.9 · 76 | 55.0 · 79 | 53.0 · 81 |
| Qwen3-TTS 1.7B | 46.1 · 99 | 44.1 · 95 | 47.5 · 88 | 44.3 · 95 | 45.4 · 98 |
| VoxCPM2 | 41.1 · 114 | 40.4 · 116 | 42.5 · 111 | 42.9 · 110 | 42.9 · 109 |

By gold source, all conditions pooled:

| System | core (human + Wiktionary) | Aozora | `neither`, core / Aozora |
|---|---|---|---|
| kokoro | 0.492 | 0.700 | 0.20 / 0.13 |
| zonos2 | 0.478 | 0.604 | 0.25 / 0.28 |
| Qwen3-TTS 1.7B | 0.441 | 0.465 | 0.30 / 0.37 |
| VoxCPM2 | 0.415 | 0.422 | 0.36 / 0.43 |

On the 120 core items every system reads about half in the gold reading, which is roughly "the common reading
everywhere". The Aozora items separate the systems: Kokoro and zonos2 read 60–70% of them right, Qwen3-TTS and VoxCPM2
under 47%. The Aozora selection favours readings that three text-side predictors already agree on, and the systems that
read through a G2P front end (Kokoro: OpenJTalk; zonos2's text normalization) benefit from that, so the gap partly
measures front-end agreement rather than pronunciation alone. With 280 items per leaf the 95% interval is about ±6
points. zonos2 vs VoxCPM2 (≥ 10 points in every condition) is clear; Qwen3-TTS vs VoxCPM2 is not.

**Limits.**

- The instrument inherits Joyo's two failure modes (§6). Kana-whisper's language prior pulls toward the common reading,
  which can mark a right rare reading wrong. The span alignment can claim neighbouring kana: Kokoro's 一日の長 was heard
  `イチニチノチョー`, so its Kana-CER is above 0 whatever was said.
- An item counts as wrong whether the system read the other reading or garbled the word; `neither` counts the second case.
- The gold katakana outside the target is OpenJTalk's. Its errors move the alignment, not the target reading, and the JSUT
  check measured the instrument under exactly this construction.
- Diagnostic, not part of the rule: Kokoro reads Japanese through OpenJTalk (misaki). Where OpenJTalk's own sentence
  reading picks one of the item's readings (108 of 120), the instrument agrees with it on 69 (0.64), and 19 are heard as
  `neither`. So on synthetic speech the instrument is noisier than the human and probe checks show; the probe's TTS reads
  hiragana, which isolates the reading, while Kokoro reads the kanji.

```bash
PYTHONPATH=/tmp/ojt_pkg .venv/bin/python scripts/analysis/homograph_kana_check.py pron     # gold katakana (pyopenjtalk-plus)
for c in clean tel opus gsm short; do
    .venv/bin/python scripts/prep/build_eval_sets.py --text homograph --ref $c --lang ja --n 120 --seed 0; done
PYTHONPATH=/tmp/ojt_pkg .venv/bin/python scripts/analysis/homograph_kana_check.py build    # JSUT spans + probe inputs
sbatch slurm/homograph_kana_check_job.sh                                          # probe TTS, transcription, KANA_RULE
S="homograph_clean homograph_tel homograph_opus homograph_gsm homograph_short"
CROSS_LANGS=ja CROSS_SETS="$S" CROSS_SYSTEMS="zonos2_accurate omni_qwen3-tts-1.7b omni_voxcpm2" sbatch --export=ALL slurm/cross_dev_job.sh
```

### Russian: tried and dropped (2026-11-05)

Russian was run through the same pipeline before any eval set or audio, once the labeler passed (§6, Qwen ∧ MiMo). Both
instruments missed their pre-registered bar, and the Russian path was removed. Nothing Russian was built: no set, no
audio, no bank. The mined clips, labels and AWEs are kept in `results/_gop_bench/exc_ru/`. The code was never committed,
so the versions of `mine_pron_exemplars.py`, `labeler_gold.py`, `utils/pron.py` and `gop_label_hetero_job.sh` that ran it
are kept in `results/_gop_bench/exc_ru/code/`. The §6 labeler checks (`labeler_gold_ru-stoliar*.json`) stay.

* *Targets.* The lemma forms of the 57 RussianHomographDataset homographs, with the readings and label options the
  labeler was validated on. Inflected forms were not mined, because the dataset gives IPA for the lemma only.
  Transcripts were written as the validated items were (stress marks dropped, ё as е).
* *Bank.* Granary ru (all nine YODAS manifests) and VoxBlink2 gave 22,435 candidates; Emilia has no Russian. Qwen
  (reasoning on) labelled 22,198, and MiMo-V2.5-Pro checked 8,655 tested-reading picks (agreement 0.938). 6,353
  exemplars were selected (Granary 3,818, VoxBlink2 2,535) and 103 of 113 reading classes were usable. 48 of 57 words
  had every reading usable. Russian Granary shards hold ~48 MB, so all 2,425 needed were fetched (~118 GB). The FLEURS-R
  calibration (CharsiuG2P `rus`) had a held-out p1 flag rate of 1.13%.
* *EXC, `VALIDATE_RULE` unchanged.* Whisper-large-v3 L24 was chosen on dev (0.768, 23 words). Test was **0.758 [0.705,
  0.800]** (25 words, 2,923 clips): missed. Every homograph type is near the mean (intraparadigmatic 0.54–0.79 by
  class, mixed 0.72–0.77, lexical 0.77; worst *вечера* 0.42, *повара* 0.45, *села* 0.52), so the miss is not a few bad
  words.
* *CTC forced choice, rule fixed before its first number.* It used `PronScorer.decide_sense` with its p1 `neither`
  gate, on the same QC-ok clips. Only the 45 words whose readings still differ with stress marks removed were graded;
  the 12 stress-only ones (*атлас, мука, руки, страны*, ...) were NA. The word split was the same, λ was chosen on dev
  (0.5), and the bar was the same. Test was **0.789 [0.745, 0.832]** (24 words, 2,516 clips): missed. 506 of the 531
  misses were confident wrong picks. It did best on lexical pairs (0.905) and worst on masculine and feminine inanimate
  plurals (0.719; *звезды* 0.63).
* *Likely reason (not tested).* A stress contrast in in-the-wild speech is a small acoustic difference, smaller than the
  speaker and channel variation either instrument has to absorb. A trained stress classifier would need its own
  held-out validation.

### French: tried and dropped (2026-11-03)

A French set was built the same way: 60 fr.wiktionary usage examples of words in « Homographes non homophones en
français », the 60 with the most Granary hits, 30–250 characters starting with a capital. It was generated by the same four
systems (Kokoro voice `ff_siwis`). It was never graded, the CTC alternative failed too, and it was removed. The generated
leaves are kept in `results/_superseded_2026-11-03/`. The mined exemplars are kept in `results/_gop_bench/exc_fr/`, the
set search in `results/_gop_bench/fr_search/`, and the code in git (last commit that still has it: `ded16a4e4`).

* *Bank.* Emilia FR (100 tars), VoxBlink2 and Granary fr gave 40,735 candidates. Qwen3.8-27B (reasoning on) labelled 40,473
  of them, and MiMo-V2.5-Pro confirmed 7,245 of 8,497 tested-reading picks (agreement 0.937; the rest were lost to a Zyphra
  Cloud 503 outage). 4,153 exemplars were selected and 64 of 95 reading classes were usable. Canonicals came from an
  espeak-ng (fr-fr) lexicon, because CharsiuG2P misreads French function words (et → etete, est → ɛsteaʃ).
* *Validation, same rule as Chinese.* Whisper-large-v3 L32 (dev 0.780, 8 words); test **0.833 [0.720, 0.905]**, 7 words,
  954 clips. This missed the bar.
* *Why.* Only 15 of the 60 words have both readings in the bank. Most are loanword pairs whose second reading barely occurs
  in speech (*driver* /dʁive/, *rider*, *fixer*, *tanker*, *suspense*, *prononce*, *puter* have no clip Qwen labelled with
  that reading). With 7 test words the interval is too wide for the bar.
* *No better word list exists.* Lexique 3.83 has 78 French heterophonic spellings after folding e/ɛ, o/ɔ, ø/œ and schwa.
  Only about ten have a second reading spoken more than twice per million words (*sens, est, plus, as, fils, lis, vis, fier,
  supporter, but, porter, reporter, ranger*). In the GIPSA-aligned NEB audiobook corpus the second readings are rare: *est*
  /ɛst/ 2 of 1,354, *as* /as/ 0 of 99, *vis* /vis/ 1 of 22, *fils* /fil/ 7 of 146. The exceptions are *plus* /plys/,
  *fait* /fɛt/, *tous* /tus/ and *sens* /sɑ̃/. A 60-word set whose readings both occur in speech does not exist for French.
* *CTC instead of EXC.* Against native listeners on the Blizzard Challenge 2023 homograph test (36 Lexique pairs, 20
  systems, 2,852 judged cells), the CTC forced choice scored test **0.704 [0.592, 0.806]** (18 pairs, λ = 0), which missed
  the same 0.85 bar. It ranks systems as listeners do (Spearman 0.904) but fails where readings differ by a final consonant
  or vowel quality (*vis* 0.25, *est* 0.26, *plus* 0.41).

The French labeler checks of §6 (`labeler_gold_fr-wikt*.json`) are independent of the set and stay.

## 8. The `neither` gate, dropped (English 2026-12-06, Chinese 2026-12-07)

**What changed.** `neither_gate: false` in `assets/gop/instrument_en.json` and `instrument_zh.json`.
`utils.exc.decide_from_typ` and `utils.pron.sense_from_scores` take the switch; `score_gop.py` passes it on, writes
`neither_gate=off` into each leaf's `#CONFIG`, and treats a leaf scored under the other setting as stale. The grade is the
reading with the higher typicality (EXC) or the better fit (CTC, English only). `neither` is left for a word that cannot
be located in the audio (no such item in the English leaves below, 0 to 6 per Chinese leaf). Japanese has no gate to
drop: its `neither` is a transcription that matches neither reading.

**Who decided, and on what.** English: the benchmark owner, after reading the measurements below; no rule was fixed in
advance. Every comparison on the Kokoro injection benchmark used its dev split, and the test split was not opened for
them. Chinese: the same owner on 2026-12-07, carrying the English decision to every place the gate was still applied. No
Chinese measurement like items 1 to 4 exists (there is no Chinese injection benchmark); the Chinese numbers further down
were computed after that decision.

1. *The CTC gate decided nothing.* On the five systems' `homograph_clean/en` leaves it fired on 0 of 462 CTC-graded
   items each. Every `neither` there (22–55 per leaf, 155 in all) came from the typicality gate.
2. *The typicality gate rejects correct words at its design rate and catches few wrong ones.* Kokoro injection, dev: each
   edited rendition's own edited word against the same word in the faithful rendition, words with a human class (340
   edited, 318 faithful). `typ < 0.05` rejects 5.0% of the faithful words and catches 10.9% of the edited ones
   (`scripts/analysis/bench_neither_detector.py`, `bench_neither_free.py`; results in `results/_gop_bench/neither/`).

   | score, same words | edited caught at 1% of faithful rejected | at 5% | AUC |
   |---|---|---|---|
   | typicality | 2.3% | 10.8% | 0.773 |
   | PhoneticXeus decoded phone error rate of the word | 13.7% | 25.0% | 0.704 |
   | PN-MaxLogit, mean over the word | 13.5% | 46.5% | 0.806 |
   | GOP-SF-PC, worst phone (the shipped flag) | 1.5% | 1.5% | 0.603 |
   | typicality + PN-MaxLogit mean (rank average) | 17.1% | 43.5% | 0.846 [0.818, 0.874] |

   A yes/no check on the ASR transcript (is the target word there at its aligned position?) catches 18.2% of the edited
   words and rejects 0 of the 318 faithful ones; over all 694 words it catches 20.8% and rejects 4 of 334, a rare surname
   and the letter "C".
3. *A cutoff needs a reference scored the way the target is.* The word-level PN-MaxLogit of every word of the FLEURS-R
   prompts (26,452 words), of a system's own Clean-set generations, and of the other words of its homograph sentences all
   have the same low tail (bottom 5% about 11 / 5 / 8 / 6 / 8 / 12 for words of 3 to 8+ tokens): it comes from G2P
   mismatches on the text side, not from the audio. Targets scored against an exact pronunciation sit far above it, so a
   cutoff from any of those references flags 0 to 2 of 1,500 targets (`bench_neither_fixedref.py`, `bench_neither_leaf.py`).
   Words scored against the exact phones the system was given (Kokoro's faithful injection words, 1,872 of 3+ tokens)
   do work as a reference on the injection set: below their 5%, 38.6% of edited words are caught and 3.6% of faithful
   ones rejected (`bench_neither_relative.py`).
4. *On the real leaves the gate's calls are not corroborated.* Homograph targets of all five systems, best of the two
   readings, against that known-correct reference:

   | system | target score, bottom 5% / median | below known-correct 5% | below 1% | shipped `neither` below the 5% |
   |---|---|---|---|---|
   | known-correct words | 13.2 / 16.9 | 5% by construction | 1% | |
   | `kokoro` | 14.0 / 16.8 | 2.6% | 0.1% | 0 of 55 |
   | `qwen3-0.6b` | 13.6 / 16.6 | 4.0% | 0.7% | 1 of 22 |
   | `qwen3-1.7b` | 13.9 / 16.6 | 3.1% | 0.1% | 0 of 24 |
   | `zonos3-mini_embedding` | 13.5 / 16.4 | 4.3% | 0.9% | 2 of 31 |
   | `zonos3-mini_reference` | 13.6 / 16.4 | 4.3% | 0.5% | 3 of 23 |

   No system has more low-scoring targets than correct words do, and the gate's 155 `neither` items fall below the 5%
   cutoff at the rate of any other item (6 of 155). This score caught about 39% of single-phone errors at that cutoff on
   the injection set, cannot hear stress, and takes the better of two readings, so it bounds garbled targets loosely;
   nobody has listened to the 155 items.

**Effect on the English grades.** 13 leaves (draw 1 of five systems, draws 2 and 3 of four) were re-decided from their own
evidence with `score_gop.py --regrade`: 344 rows changed, all of them former `neither`, 227 now read in the gold sense
and 117 in the other. A fresh scoring run of `kokoro` from audio gave a `gop.txt` identical to the regraded one. The
gated files are kept in `results/_gop_bench/neither/gate_on_backup/`.

| system | pair pass@1, gate on → off | item accuracy, gate on → off |
|---|---|---|
| `kokoro` | 56.3 → 60.4 | 77.1 → 79.6 |
| `qwen3-0.6b` | 55.6 → 57.5 | 76.7 → 77.6 |
| `qwen3-1.7b` | 62.3 → 64.5 | 80.4 → 81.6 |
| `zonos3-mini_reference` | 66.0 → 68.0 | 82.3 → 83.4 |
| `zonos3-mini_embedding` | 64.9 → 66.8 | 81.9 → 83.0 |

The order of the five systems is unchanged. On the held-out human speech of Table C (1,193 test utterances) the
instrument without the gate scores 0.920 [0.905, 0.935], against 0.913 with it (+0.0075 [+0.0034, +0.0126]): the gate
called 18 of those utterances `neither`, and the gold reading was ahead in 9 of them. Stress-only heteronyms: 0.914
[0.868, 0.954] (n = 174), against 0.902. This re-reports the test split for the instrument as it is now used and was
computed after the decision (`assets/gop/bench_exc_whd_en.json`; the run with the gate is `bench_exc_whd_en_gated.json`).
Kokoro's known answers on the 120-item build, decided again from the stored typicalities: agreement with the reading
Kokoro was fed 0.83 [0.75, 0.90], against 0.80 with the gate; accuracy against the gold 0.856 [0.788, 0.913], against
0.827. The gate had called 5 of the 116 items `neither`.

**Chinese (2026-12-07).** Held-out speakers of the test heteronyms (2,789 clips, 24 words; the same clips and
typicalities, with and without the gate): 0.901 [0.876, 0.923] without it, against 0.883 [0.859, 0.903] with it
(+0.018 [+0.014, +0.023]). The gate called 81 of those human clips `neither`, and the gold reading was ahead in 51 of them.
Tone-only words 0.893 against 0.874, segmental 0.920 against 0.903. The run with the gate reproduces the numbers the
instrument rule was decided on exactly (`mine_pron_exemplars.py --target-lang zh revalidate`,
`assets/gop/bench_exc_loso_zh.json`). The 13 scored leaves were re-decided with `score_gop.py --regrade`: 661 rows
changed, all of them former `neither`, 415 now read in the gold reading and 246 in the other; 23 items stay `neither`
because the word could not be located.

| system | pair pass@1, gate on → off | item accuracy, gate on → off |
|---|---|---|
| `kokoro` | 51.6 → 56.4 | 73.1 → 76.6 |
| `qwen3-0.6b` | 63.0 → 65.8 | 79.8 → 81.4 |
| `qwen3-1.7b` | 65.9 → 69.0 | 81.8 → 83.5 |
| `zonos3-mini_reference` | 59.9 → 63.9 | 78.1 → 80.4 |
| `zonos3-mini_embedding` | 59.3 → 63.4 | 77.6 → 80.0 |

The order of the five systems is unchanged in Chinese too, and in the pooled `homograph` rows of the reliability table.
What speaks against the Chinese change is §7: on the 120-item build, zonos2's `neither` items were mostly broken
generations. No system of the current Chinese table was looked at that way, and the 63% of former `neither` items now
read in the gold reading is the share seen on the human clips (51 of 81).

**Carried everywhere (2026-12-07).**
- *Validation files.* `bench_exc_whd_en.json` and `bench_kokoro_homograph_en.json` hold the instrument as shipped; the
  runs with the gate are `bench_exc_whd_en_gated.json` and `bench_kokoro_homograph_en_gated.json`, byte for byte what
  those files were. In `instrument_en.json` and `instrument_zh.json`, `evidence` is the instrument as shipped and
  `evidence_with_gate` the numbers each rule was decided on. `bench_gop.py exc-whd`, `kokoro-homograph` and
  `score_whd_forced_choice.py` default to the shipped setting (`--neither-gate` overrides).
- *Reports.* Table C, `assets/gop/bench_en.md`, the dashboard (`docs/gop_dashboard.html`) and its listening examples
  (4 EXC answers decided again from their stored typicalities; the examples themselves were picked with the gate on).
  The sentence that introduces the `homograph` table of `RESULTS_CONDITIONS.md` reads those files, so it now cites the
  instrument as shipped without a change to the locked builder; the Chinese cells and the pooled reliability rows of
  that table were rebuilt.
- *Older leaves.* The 64 English leaves of the 120-item build (`homograph_clean__gsm`, `homograph_tel__tel0`, ...; no
  audio, read by no table) were re-decided too: 239 rows changed, 172 now in the gold reading. `--regrade` takes an
  item's category from its reading there, and refuses a leaf whose category counts it cannot reproduce.
- *Explorer and indices.* The families payload, the capability and reading indices, `RESULTS_CURRENT.md` and the
  published explorer snapshot were rebuilt from the regraded leaves on 2026-12-07. With every other input equal, the gate
  moves the reading index by at most 0.1 point and the capability index by 0.0, and no rank
  (`results/_gop_bench/neither/propagate/index/`).
- *Tools.* The local listening tool draws the 5% mark on its typicality bars only while the gate is on.
- All gated `gop.txt` / `gop.jsonl` files are in `results/_gop_bench/neither/gate_on_backup/`; switching `neither_gate`
  back and running `--regrade` restores them byte for byte.

**What it leaves uncovered.** A target that is garbled inside a clip of normal length now gets one of the two readings
(§5). The ASR word check of item 2 is the candidate for catching it and rejects almost no correct word, but the
`homograph_*` leaves are scored without an ASR pass, so it is not in the grade.

**Not changed.**
- The pinned forced-choice run on human speech (`whd_gop_en.json`) was made with the forced choice's gate. It fired on 1
  of 2,348 utterances, a dev homograph that the ungated 2026-09 run also reads wrong, so its numbers hold without it.
- The frozen first-pass files (`assets/gop/frozen_hom/`) and every dated result in §3 to §7, measured with the gate.
- Archived result trees (`results/_stale_prev_build/`, `results/_superseded_*`): the 32 English and Chinese leaves
  there keep their gated grades.
- The media bucket behind the hosted explorer (`explorer/r2_media.py export`) holds the per-item verdicts of its last
  export until it is exported again.
- The phone flag itself. A native-calibrated PN-MaxLogit flag ranks injected phone errors better than GOP-SF-PC on both
  dev sets (`scripts/analysis/bench_pnml_calibrated.py`, `results/_gop_bench/pnml/`), but with the gate off the flag
  decides nothing in `homograph`, so GOP-SF-PC stays. That comparison looked at the test split once before a rule was
  written; the dev run came after.

**Found on the way, not fixed.** The word-level Kokoro-injection numbers of Table B and of the fusion follow-up (§3) keep
one edited word per sentence (`bench_gop.py`, `_inject_word_rows`), but each edited rendition edits its own word, so
faithful words were counted as errors and every AUC there is understated. With each rendition scored on its own word
(dev split): typicality 0.773, PN-MaxLogit mean 0.806, both combined 0.846.

## 9. EXC coverage extended for English (2026-12-07)

**Why.** The exemplar bank was built for the 93 homographs of the first, 120-item build of the set. The 1,500-item
build has 143, so 53 words (480 items) had no recordings at all and two more (`conglomerate`, `rerelease`; 14 items)
had a reading below the usability bar. Those items were graded by the CTC forced choice, and are `NA` since it was
switched off the same morning (§2.3).

**What was built.** The text of LibriTTS, VoxBlink2 and Emilia was scanned for the 53 words with the pipeline of §2.2
pointed at a separate folder (`results/_gop_bench/exc_cov`, commands in §4), and the reading of each clip labelled by
the pipeline's own labeller (Qwen3.8-27B, `whd-sense-v1`): 31,453 clips, at most 400 per word and corpus. Seven readings
came out thin because their word is used the other way more than 97% of the time (`jesus` as a Spanish name, `reading`
the town, `mate` the drink, `house`, `analyses` and `predicate` as verbs, `affect` as a noun). For those, 733 further
scanned clips whose text has a context typical of the rare reading were sent to the same labeller; the context only
chose what was sent, and this second pass was queued before any validation number existed. 8,176 clips were selected
and 8,175 passed the audio checks. `august` was left out by the owner: its given-name clips mix names said like the
month with German ones. The staged bank (`scripts/analysis/exc_coverage.py stage-bank`) holds the 186 shipped classes
unchanged, value for value, and 105 new ones, 101 of them usable.

| | before | after |
|---|---|---|
| reading classes in the bank, usable | 186, 183 | 291, 284 |
| homographs of the set graded by EXC | 88 of 143 | 137 |
| items graded by EXC | 1,006 of 1,500 | 1,464 |
| items `NA` | 494 | 36 |

Still `NA`: `august` (12 items, left out), `rerelease` (12) and `conglomerate` (2), each with a reading below 8 clips as
before, and `deviate` (4), `ravel` (4) and `expatriate` (2), where one reading is too rare in these corpora (2, 5 and 2
clips). `mobile` (8 items) is graded although its inventory has a third sense, the hanging mobile, with 4 clips: with
`exc_tested_readings_suffice` in the instrument file a word goes to EXC when every reading the set tests has a usable
class, and the choice is then among those readings.

**Two checks, with the labeller's reading of the text as truth** (there is no labelled human speech for these words).

1. *Held-out speakers, the check Chinese was accepted on* (§7; `exc_coverage.py validate`,
   `assets/gop/bench_exc_loso_en_cov.json`): every clip is read against the centroids of its word's tested readings
   with its own speaker left out. 0.850 [0.821, 0.877] over 49 words and 7,987 clips; the rule asks for a lower bound
   of 0.85, so it is not met. Before the second labelling pass it was 0.826 [0.787, 0.860] over 48 words. The same
   check on the 88 words that were already shipped gives 0.860 [0.838, 0.878], where labelled human speech gives
   0.920 (Table C): on in-the-wild clips with text-derived labels the check reads low.
2. *Against the forced choice on the same clips, the comparison English was accepted on* (§2.3;
   `exc_coverage.py ctc-scores`, `compare`, `assets/gop/bench_exc_vs_ctc_en_cov.json`; fixed before either side was
   run). On the 47 words the forced choice can score (7,708 clips): EXC 0.854, forced choice 0.721, difference +0.133
   [+0.121, +0.145] over clips and [+0.067, +0.200] with words as clusters. The forced choice is below 0.5 on nine
   words (`conflict` 0.18, `reject` 0.29, `compound` 0.30, `conscript` 0.31, `reading`, `contrast`, `console`,
   `exploit`, `implant`) and ahead of EXC by 5 points or more on twelve (`fragment` 0.80 against 0.52, `initiate` 0.86
   against 0.71, `buffet` 0.83 against 0.69, and `bologna`, `compress`, `correlate`, `jesus`, `perfect`, `analyses`,
   `diagnoses`, `minute`, `predicate`). On the two stress-only words (`mobile`, `recount`; 279 clips), where the forced
   choice has no answer, EXC scores 0.742 [0.692, 0.792], above the 0.5 that rule asks for.

**Who decided.** The benchmark owner, on 2026-12-07, with both results in hand: the whole block goes to EXC, on the
second check. The first check's rule was not met and is recorded as such in `instrument_en.json`
(`coverage_extension`).

**Effect on the grades.** The 14 scored English leaves (draw 1 of six systems, draws 2 and 3 of four) were rescored
from audio with the extended bank; each grades 1,464 items and 731 pairs instead of 1,006 and 502. The files as they
were are in `results/_gop_bench/exc_cov/golive/backup/`.

| system | pair pass@1, 502 → 731 pairs | item accuracy, 1,006 → 1,464 items |
|---|---|---|
| `kokoro` | 71.9 → 70.6 | 85.3 → 84.4 |
| `qwen3-0.6b` | 71.5 → 69.0 | 84.8 → 83.5 |
| `qwen3-1.7b` | 78.8 → 76.4 | 88.9 → 87.6 |
| `zonos3-mini_reference` | 80.1 → 78.1 | 89.6 → 88.5 |
| `zonos3-mini_embedding` | 78.8 → 76.9 | 89.1 → 88.0 |

Every system loses 1 to 2.5 points of pair accuracy: the added words are read, or heard, a little worse than the ones
graded before. `zonos3-mini_reference` stays first and `qwen3-0.6b` last; `qwen3-1.7b` and `zonos3-mini_embedding`,
level before, are half a point apart, inside their intervals. The capability and reading indices are unchanged to the
first decimal. `RESULTS_CONDITIONS.md`, the families payload, the indices, `RESULTS_CURRENT.md` and the explorer
snapshot were rebuilt from the rescored leaves.

**Where EXC is weak on the new words** (check 1, lowest held-out accuracy per word): `fragment` 0.52, `reject` 0.64,
`compress` 0.66, `buffet` 0.69, `mobile` 0.71, `initiate` 0.71, `minute` 0.73, `contrast` 0.75. Most are noun and verb
pairs told apart by stress, and the labeller's reading comes from the text: a speaker who stresses the verb like the noun
is filed under the verb, so the two classes overlap and a clip is heard as either. The same holds for shipped words
(`perfume` 0.10, `isolate` 0.62 on this check). 27 of the 49 words are at 0.85 or better.

**Scorer changes that came with it.**
- A scored leaf is current only if its `#CONFIG` line equals the one the instrument would write now (calibration,
  recogniser, exemplar bank, candidate rule, switches). Before, a leaf graded with another bank was skipped as already
  scored, so a new bank would have left old leaves beside new ones as if they were comparable.
- `exc_tested_readings_suffice` (see `mobile` above); the tag `exc_readings=tested` in `#CONFIG`.

**Limits.**
- No labelled human speech covers these words, so nothing here is on the footing of Table C.
- For `approximate_vrb` the exemplars were aligned with WHD's transcription, which lacks the /k/ that `utils/whd.py`
  restores for the set and the inventory; this moves the word's boundaries in those clips by at most one phone.
- The 64 leaves of the 120-item build have no audio and keep their grades.

**Tried and not used.** The transcripts of the training index were scanned for the same words, restricted to datasets
with an open licence as judged from memory of their terms (YODAS, LibriLight, HiFiTTS-2, VoxPopuli, CourtListener,
People's Speech, Common Voice and smaller ones), with every clip by a reader of the LibriTTS validation set removed
and MLS left out for want of reader numbers (`results/_gop_bench/exc_cov/scan_index.py`, `index_scan_v2/`). By the
text it would supply the readings missing above for `ravel` (56 clips) and `expatriate` (36), not `deviate` (2). It
needs an audio loader for that index and a confirmed licence list, and was not built.

## 10. Encoder and decision rule changed: Whisper large-v3 layer 28, whitened centroid (2026-12-11)

Since 2026-12-11 EXC grades English and Chinese `homograph` with word vectors from layer 28 of the Whisper large-v3
encoder and answers the reading with the higher whitened-centroid score. Until then English used HuBERT-large layer 18,
Chinese used Whisper layer 32, and both answered the more typical reading. The benchmark owner decided both changes on
2026-12-11 from the results below ("keep whisper 28 for everything", and the whitened rule for both languages). The
exemplar clips, the classes, the word spans and the word-vector recipe (clip-normalised frames, four chunk means, unit
length) are unchanged. Japanese is graded by kana and is not affected.

**Why the validation on human speech was not enough.** The encoder layer and the rule had been chosen by accuracy on
human speech (the WHD probe, held-out speakers). People say the reading the sentence asks for, so on that check a word
vector that carries the sentence is rewarded exactly like one that hears the word. A TTS system that says the wrong
reading is the case the grade exists for, and human speech does not contain it.

**The control.** `scripts/analysis/build_homograph_control.py` has Kokoro-82M speak every sentence of the set once per
tested reading of its word, same voice and seed, with the target forced: by the phoneme override in English
(`results/_gop_bench/hom_control/full`, 2,984 clips, 137 words that EXC grades) and, in Chinese, by rebuilding the
front end's phoneme string with the character's pinyin replaced (`hom_control/zh`, 2,980 clips, 51 characters). So for
every sentence there is a clip that speaks the reading it asks for and one that speaks another, and the reading spoken
is known by construction. A rule that hears the word scores the same on both halves. Words are split by sorted order
(even index dev, odd test); choices were made on dev and the tables are test.

**What the shipped setup did on it.** When the spoken reading flips within one sentence, the score moves the right way
in 98% of English sentences, so the vector does hear the word. But its midpoint sits on the side of the sentence's
reading in 87% of them: the vector leans on the sentence, and a wrong reading is accepted whenever the lean is larger
than the movement. Cutting the word out of its sentence before the encoder removes the lean (55%) and too much of the
word with it (third table row from the bottom).

English, test words (1,394 control clips of 68 words; human speech = WHD probe test homographs, own speaker held out):

| Encoder layer, rule | Control: answers the spoken reading | when it is the gold one | when it is not | Human speech |
|---|---|---|---|---|
| HuBERT-large 18, typicality (shipped until 2026-12-11) | 0.798 | 0.947 | 0.648 | 0.920 |
| HuBERT-large 18, distance to the centroid | 0.827 | 0.971 | 0.683 | 0.962 |
| HuBERT-large 18, whitened centroid | 0.863 | 0.977 | 0.749 | 0.970 |
| HuBERT-large 15, whitened centroid | 0.922 | 0.968 | 0.877 | 0.933 |
| HuBERT-large 21, whitened centroid | 0.816 | 0.977 | 0.656 | 0.973 |
| PhoneticXeus block 16 of 19, whitened centroid | 0.915 | 0.976 | 0.855 | 0.943 |
| Whisper large-v3 24, whitened centroid | 0.919 | 0.956 | 0.882 | 0.913 |
| **Whisper large-v3 28, whitened centroid (shipped)** | **0.936** | 0.971 | 0.901 | 0.925 |
| Whisper large-v3 32, whitened centroid | 0.851 | 0.983 | 0.719 | 0.957 |
| HuBERT-large 18, the word alone given to the encoder, whitened centroid | 0.841 | 0.861 | 0.821 | 0.851 |
| vq-wav2vec context network, whitened centroid | 0.856 | 0.907 | 0.805 | 0.877 |
| HuBERT-large 18, per-word logistic probe (C = 10) | 0.764 | 0.974 | 0.554 | 0.977 |

Chinese, test characters (1,390 control clips of 24 characters; human speech = the exemplars with speakers held out):

| Encoder layer, rule | Control: answers the spoken reading | when it is the gold one | when it is not | Human speech |
|---|---|---|---|---|
| Whisper large-v3 32, typicality (shipped until 2026-12-11) | 0.655 | 0.830 | 0.480 | 0.896 |
| Whisper large-v3 32, whitened centroid | 0.740 | 0.902 | 0.578 | 0.955 |
| **Whisper large-v3 28, whitened centroid (shipped)** | **0.745** | 0.879 | 0.611 | 0.952 |
| Whisper large-v3 28, distance to the centroid | 0.775 | 0.877 | 0.674 | 0.924 |
| Chinese HuBERT-large 15 (TencentGameMate), whitened centroid | 0.773 | 0.882 | 0.664 | 0.939 |
| Chinese HuBERT-large 18, whitened centroid | 0.709 | 0.911 | 0.507 | 0.956 |
| PhoneticXeus block 16, whitened centroid | 0.722 | 0.896 | 0.549 | 0.927 |
| multilingual HuBERT-147 9, whitened centroid | 0.706 | 0.882 | 0.530 | 0.907 |
| vq-wav2vec feature encoder, whitened centroid | 0.681 | 0.800 | 0.562 | 0.829 |

Three things hold in both languages. The layers that score highest on human speech (the last ones) are the ones that
lean most and catch the fewest wrong readings. Removing sentence context altogether (the word cut out, vq-wav2vec's
30 ms features) removes the lean and loses more than it gains. And the stronger a classifier fitted on human speech,
the more it leans: the logistic probe is the best row on human speech and the worst on the control. Whisper layer 28 is
ahead of PhoneticXeus block 16 on the English control by 0.021 [0.010, 0.033] and of HuBERT-large 15 by 0.014
[0.003, 0.024] (word-cluster bootstrap), and behind PhoneticXeus on human speech by 0.018 [0.005, 0.034]; in Chinese it
is level with the best alternatives (Chinese HuBERT 15: +0.028 [-0.004, 0.064] over it).

**The whitened-centroid rule** (`utils.awe.wccn_directions`, alpha 0.5). The exemplar vectors are whitened by their
pooled within-class covariance, shrunk half-way to a sphere; a reading's score is the cosine between the whitened word
and the mean whitened direction of the reading's exemplars; the answer is the higher score. Between the readings of one
word this is a dot product with one stored vector per class (`w` in the bank file). Typicality compared each distance
with the spread of its own class, which favours the wider class; it is still computed and kept in `gop.jsonl`.

**The instrument rules, re-run on the new setup** (`assets/gop/bench_exc_whd_en.json`, `bench_exc_loso_zh.json`; the
files of the setup shipped until then are kept as `bench_exc_whd_en_hubert18_typicality.json` and
`bench_exc_loso_zh_whisper32_typicality.json`). English: EXC minus the CTC forced choice on the WHD test homographs is
+0.113 [0.091, 0.137] (0.925 against 0.811; the rule asks for a lower bound above 0), and stress-only accuracy is 0.874
[0.822, 0.920] (above 0.5). Chinese: held-out-speaker test accuracy is 0.952 [0.936, 0.965] against the 0.85 bar. In
both, the whitening and the class directions are fitted without the clip's speaker (English: whitening from the
non-LibriTTS exemplars; Chinese: ten folds by speaker).

**Kokoro's own leaf, re-checked.** The standing known-answer check (`bench_kokoro_misaki_en.json`, words whose
reading Kokoro's lexicon fixes) agrees with the instrument on 115 of 140 items, 0.821 [0.750, 0.876]; it was 97 of
140. Agreement with the reading Kokoro's front end intends on the wider key (`bench_kokoro_homograph_en.json`) is
0.917 [0.902, 0.932] (n = 1,275); it was 0.848 [0.828, 0.866] (n = 1,275; file kept as
`bench_kokoro_homograph_en_hubert18_typicality.json`). `perfume` (0 of 6) and `aged` (3 of 10) are still misheard.

**Effect on the grades** (all 46 English and 16 Chinese leaves rescored from their audio; mean of the draws):

| `homograph_clean` | Draws | Pair pass@1, before → after | Item accuracy, before → after |
|---|---|---|---|
| `en` zonos3-mini_reference | 3 | 80.5 → 72.2 | 89.6 → 85.5 |
| `en` zonos3-mini_embedding | 3 | 79.6 → 72.0 | 89.5 → 85.1 |
| `en` omni_qwen3-tts-1.7b | 3 | 78.0 → 68.6 | 88.3 → 83.5 |
| `en` kokoro | 1 | 73.7 → 67.9 | 86.4 → 83.3 |
| `en` omnivoice | 3 | 76.4 → 66.2 | 87.9 → 82.5 |
| `en` omni_qwen3-tts-0.6b | 3 | 69.7 → 55.0 | 83.8 → 76.0 |
| `zh` omni_qwen3-tts-1.7b | 3 | 70.8 → 78.8 | 84.4 → 88.6 |
| `zh` omnivoice | 3 | 69.8 → 75.4 | 83.6 → 86.7 |
| `zh` omni_qwen3-tts-0.6b | 3 | 67.0 → 74.3 | 82.2 → 86.2 |
| `zh` zonos3-mini_reference | 3 | 65.5 → 73.0 | 81.5 → 85.2 |
| `zh` zonos3-mini_embedding | 3 | 65.6 → 72.2 | 81.4 → 84.8 |
| `zh` kokoro | 1 | 61.5 → 63.2 | 79.5 → 79.9 |

English grades fall because fewer wrong readings pass, and the spread between systems widens (pair pass@1 from 11 to 17
points across these six). The order is the same except that Kokoro moves ahead of omnivoice. Chinese grades rise because
the new setup also hears more of the correct readings. Between 12% and 16% of single answers differ between the setups.
The fourteen zonos3-large checkpoints fall by 2.2 to 3.9 points of item accuracy; on `homograph_hard_clean/en` the
grades move by less than 2 points either way. The full list is `results/_gop_bench/w28/report_before_after.txt`.

**What it does not fix.**

* *Chinese tone.* For characters whose two readings differ only in tone (60% of the control), a forced wrong tone is
  caught 42% of the time by the setup shipped until then and 53% by the new one; where the sounds differ, 71% and 84%.
  It is not only Kokoro failing to say the tone: the pitch moves as the two tones predict in 77% of those pairs, and
  on them alone the catch rate is 57%. A Mandarin-trained encoder does no better (55%). Tone-only items are graded
  mostly by the sentence, and a different instrument (one that reads the pitch of the aligned syllable) is not built.
* *English stress.* Where the readings differ only in stress, half of the forced wrong readings are caught (34% with
  the earlier encoder under the same rule); the `-ment` noun/verb pairs stay weak. Eleven of 137 words catch fewer than
  half of their wrong readings (31 with the earlier encoder under the same rule, 34 under typicality).
* *One TTS system.* The control is Kokoro, four voices per language, and a clean swap to the other reading. Other
  systems and other kinds of error may behave differently. Nobody listened to the control; an acoustic check found the
  word's audio changed in all but one English word (`supplement`).
* *Selection.* Layer and rule were read on the control's dev words and reported on its test words; alpha was not tuned.
  `homograph_hard_clean/en` was assembled from failures graded by the earlier setup.
* Sections 0 to 9 and the dashboard's listening examples describe the instrument before this change.

**Files and commands.** Scorer switch: `exc_decision` (`scripts/score/score_gop.py`, `utils/exc.py`); the `#CONFIG` line
of a leaf carries `exc=whisper_large_v3:L28`, the bank's hash and `exc_decision=wccn`, so a leaf of the earlier setup is
rescored. The previous banks, configs, instruments and the 62 leaves' grades are in `results/_gop_bench/w28/backup/`
(`golive.py --revert` restores them).

```bash
# the control audio (CPU, Kokoro venv), then the comparisons (one GPU each for extraction, CPU for the reports)
HF_HUB_OFFLINE=1 ~/.venvs/kokoro/bin/python scripts/analysis/build_homograph_control.py --tag full   # --lang zh --tag zh
.venv/bin/python scripts/analysis/bench_exc_discriminative.py control-embed --tag full && \
  .venv/bin/python scripts/analysis/bench_exc_discriminative.py control-report --tag full            # rules
.venv/bin/python scripts/analysis/bench_exc_context.py report --open-test                            # word cut out
.venv/bin/python scripts/analysis/bench_exc_context.py report-layers --open-test --extra ...         # layers, encoders
.venv/bin/python scripts/analysis/bench_exc_context.py zh-report --open-test --extra ...             # Chinese
# the bank with whitened-centroid directions, and the validations of the shipped setup
.venv/bin/python scripts/prep/mine_pron_exemplars.py [--target-lang zh] bank --wccn-alpha 0.5
.venv/bin/python scripts/analysis/bench_gop.py exc-whd
.venv/bin/python scripts/prep/mine_pron_exemplars.py --target-lang zh revalidate
```

## 11. Audit of the pronunciation sets and what changed (2026-12-12)

Every pronunciation set was checked against the scores on disk, and its grader against clips whose answer is
known. This section records what was found and what was changed. Each decision rule was written down before its
numbers existed (in the script named beside it). Steps that still wait for audio or a GPU are listed at the end.

### 11.1 Findings

| Set | Finding |
|---|---|
| `homograph` zh | 454 of 750 pairs (31 of 51 characters) differ in tone only; on the forced-reading control EXC catches 53% of wrong tones (§10) |
| `homograph` en | 33 of 143 words are below 0.90 one way on the control, which had 6–14 clips per word and direction |
| `homograph` ja | 132 pairs (±6.5 points); 18–43% of items are heard as neither reading |
| `irregular` | 78% of the 259 words were passed by all 20 scored runs; 150 words carried the frequency label "unseen" |
| `pseudoword` | one assumed reading per invented word; the headline pooled a control arm at 97–100% with 120 invented words (±8) |
| `phoneseq` | 60 words per tier (±10); 59% of the words passed by every run |
| `names` | no pronunciation grade |
| all word-bank sets | no stored known-answer check of the base irregular, invented-word and cluster graders; one draw per system |

### 11.2 Frequency labels

`bank_freq_table()` (`scripts/prep/build_eval_sets.py`) read the eval-vocabulary table first. That table holds the
tokens of the eval texts at the time it was cut plus each language's top 5,000, so a bank word it lacks read as
count 0. It now reads the full table first (`ZTTS3_FREQ_TABLE` still overrides), and the eval-vocabulary table was
extended from the full one (3,877 rows added, none dropped or changed).

| Set | Items relabelled | "unseen" before | "unseen" now |
|---|---|---|---|
| `irregular_clean` | 150 of 261 | 150 | 0 |
| `pseudoword_clean`, regular arm | 49 of 120 | 49 | 0 |
| `phoneseq_clean` | 95 of 180 | 100 | 5 |
| `irregular_hard_clean` | 0 of 452 | 0 | 0 |

Only the three frequency fields of each item changed (`results/_gop_bench/pronsets/tools/reannotate_freq.py`); texts,
prompts and audio are the same. `score_irregular.py --rerender` rewrites a scored leaf from its stored evidence
(no recognizer): the 20 base leaves were re-rendered with identical verdicts. The failures now sit where they
belong: on the words graded today (§11.3) the rare band (under 1 per million tokens, 91 words) is read at 81–95%
by the 20 scored runs and the band above it (84 words) at 92–100%.

### 11.3 Known-answer bench of the word-bank graders

`scripts/analysis/bench_span_per.py`: Kokoro says every item's sentence with the target word forced to a known
reading, in two voices, and the graders score those clips as if they were a system's output.

**Irregular (forced choice).** Canonical rendering heard as canonical: 99.2%. Foil rendering heard as foil: 83.2%.
By the rule fixed beforehand (a word is gradable when both voices grade both renderings right) 206 of 259 words are
gradable. The other 53 are now `ungraded` (`irregular_not_gradable()` reads `assets/gop/bench_irregular_kokoro_en.json`):
27 silent-letter words whose spelling reading adds a consonant to a cluster (knight, thumb, wreck, hymn), 19 loanwords
and 7 others. Their audio and uttids are unchanged; the 20 base leaves were re-rendered on CPU.

| System | Base set before (259 words) | Now (206 words) |
|---|---|---|
| zonos3-mini reference | 96.5 | 96.1 |
| Qwen3-TTS 1.7B | 96.1 | 95.1 |
| Qwen3-TTS 0.6B | 92.7 | 91.7 |

**Invented words and clusters (span phone error rate).** The pass rule is: phone error rate on the word at most
0.25 and no GOP-SF-PC flag. On Kokoro's renderings:

| Clip | `pseudoword` set | `phoneseq` set |
|---|---|---|
| the gold reading passes | 93.5% [90.4, 96.3] | 95.8% [93.1, 98.3] |
| one vowel replaced: fails | 26% [21, 31] | 41% [34, 47] |
| one consonant replaced: fails | 49% [43, 55] | 40% [34, 46] |
| one consonant dropped: fails | 49% [42, 55] | 45% [38, 52] |

A word of five or six phones allows exactly one edit at 0.25, so most one-phone errors pass. Tightening the
threshold does not fix it: at 0.15 or below the wrong clips fail 79–100% of the time, and the gold reading then
passes only 57–86% (the recognizer's own transcription of a correct word is off by one phone that often). The grid
rule fixed beforehand therefore keeps the shipped threshold. What these two sets measure today is errors of more
than one phone (a dropped syllable, a garbled word); a single wrong phone is mostly invisible to them.

### 11.4 Invented words: accepted readings

An invented word has no dictionary reading, and the generator assigned lax vowels throughout (`spokol` → /spɑkɑl/).
`scripts/prep/build_nonce_readings.py` adds every reading that two of three letter-to-sound sources agree on
(CharsiuG2P, espeak-ng, a spelling-legal list: first vowel tense in an open syllable, later vowels reduced), compared
as broad phonemes: 47 of the 120 invented words gain a second reading (`assets/pseudoword/accepted_en.json`). The span
scorers grade against the accepted reading the audio is closest to (`utils/pron_span.span_metrics_accepted`), keep
every reading's metrics in the jsonl, and tag `#CONFIG` with `accepted=<sha8>`; the 20 leaves were scored again.

| System | Invented words, one reading | Accepted readings | Regular words (control) |
|---|---|---|---|
| Qwen3-TTS 1.7B | 78.3 | 83.3 | 97.5 |
| zonos3-mini reference | 78.3 | 83.3 | 97.5 |
| Qwen3-TTS 0.6B | 71.7 | 78.3 | 100.0 |
| zonos3-mini embedding | 69.2 | 75.0 | 98.3 |
| zonos3-mini step 60k | 67.5 | 75.0 | 100.0 |

`twopip` is accepted as "two-pip" because both letter-to-sound systems read it so; counted as an error instead it
moves one system by 0.8 points. The families payload now reports the invented arm as the headline and the regular
arm as `control`; for `phoneseq`, mid and rare clusters are the headline and common clusters the control.

### 11.5 Chinese and Japanese: what the leaves now say

`gop.txt` of a Chinese leaf carries `#KIND: tone_only|segmental <acc> <hits>/<total>` (CPU regrade of the 16 leaves),
and the families payload carries `pair_segmental` and `pair_tone`:

| System (zh, pairs) | All 750 | Segments differ (296) | Tone only (454) |
|---|---|---|---|
| Qwen3-TTS 1.7B | 78.7 | 77.8 | 79.4 |
| Qwen3-TTS 0.6B | 74.1 | 70.6 | 76.7 |
| zonos3-mini reference | 72.8 | 68.4 | 76.0 |
| zonos3-mini embedding | 72.2 | 67.0 | 75.6 |
| kokoro | 63.2 | 54.7 | 68.7 |

Systems are 23 points apart on the pairs the grader can hear and 11 points apart on the tone-only pairs.

A switch, `tone_only_instrument` in `instrument_zh.json`, decides who grades tone-only items: absent = EXC (today),
`na` = nobody (the headline then covers the 296 pairs), `tone` = the pitch instrument of `utils/tone_zh.py`. EXC's
evidence stays in the leaf, so the switch flips with a CPU `--regrade`; `tone` needs one rescore for its evidence.

For Japanese the payload separates a wrong item read as another listed reading from one heard as neither (this
table is the old 264-item set, as it stood before §11.10 replaced it):

| System (ja, 264 items) | Read right | Another reading | Neither |
|---|---|---|---|
| kokoro | 55.3 | 26.5 | 18.2 |
| zonos2 | 52.3 | 21.3 | 26.6 |
| zonos3-mini reference | 51.8 | 24.3 | 23.6 |
| Qwen3-TTS 1.7B | 40.8 | 22.0 | 35.6 |
| VoxCPM2 | 39.4 | 18.9 | 42.8 |

The systems differ mostly in "neither" (garbled, or the span bled into its neighbours), not in choosing the other
reading.

### 11.6 English homographs: a word gate from a larger control

The forced-reading control (§10) was extended from one voice to four for every word, and to twelve for the 12
words whose two to four sentences left them short of 20 pairs (`scripts/analysis/build_homograph_control.py
--voice-offset/--voices/--words`; 6,243 pairs of clips: the same sentence with the word forced to the reading the
sentence asks for and to its other reading). The live scorer graded every clip
(`results/_gop_bench/pronsets/tools/en_control/`), and `word_gate.py` writes `assets/gop/homograph_word_gate_en.json`.

The rule fixed beforehand counted only pairs in which Kokoro "realised" the difference, judged by a witness other
than the grader: the recognizer's forced choice where the readings differ in phones, the word's energy centroid
where they differ in stress only. That witness turned out to be the weak part. The recognizer's forced choice gives
the same answer on both clips of a pair for most words (`lead`, `close`, `contract`), so 3,145 of 6,243 pairs count
as not realised and 67 words fall short of 20 realised pairs, among them words the grader answers perfectly.

| Gate | Words graded | Items graded (of 1,500) |
|---|---|---|
| as written (realised pairs only) | 57 | 618 |
| every control pair, no witness (at least 20 pairs, both rates at least 0.90) | 102 | 1,084 (1,079 after the 6 sentence exclusions) |

Counting every pair needs no witness: the two clips of a pair share the sentence, so a grader that answers the
spoken reading on both is hearing the word, and a pair Kokoro did not realise counts against the word. On the 102
words that pass, the grader hears the gold clip as gold 99.2% of the time and catches the other reading 98.5% of the
time (4,585 pairs). On the 35 that fail it is 87.9% and 63.0% (1,515 pairs); most are verb/noun stress pairs
(`transform`, `upset`, `overthrow`, `discount`, `document`, `import`). Six words are NA in every leaf already
(no exemplar class).

| System (draw 1, items) | All graded words today | The 102 gated words | The 35 misheard words |
|---|---|---|---|
| zonos3-large step 118.8k | 87.4 | 89.8 | 80.7 |
| zonos3-mini reference | 86.0 | 88.2 | 79.7 |
| zonos3-mini embedding | 85.5 | 88.0 | 78.4 |
| Qwen3-TTS 1.7B | 83.7 | 84.9 | 80.2 |
| kokoro | 83.3 | 84.6 | 79.7 |
| omnivoice | 82.3 | 83.4 | 79.2 |
| Qwen3-TTS 0.6B | 75.9 | 76.8 | 73.4 |

**Status: applied on 2026-12-13, every-pair gate (benchmark owner's choice between the two).** The gate file
names the variant in force (`variant: all_pairs`, `graded_all_pairs` per word). The 415 items of the 41 words that
do not pass carry `excluded` in `data/homograph_clean/en/provenance.json` (texts, ids, prompts and audio unchanged;
`results/_gop_bench/pronsets/tools/sync_homograph_gate.py`, and `relabel_homograph_items(..., gate)` does the same in
a rebuild), so the scorer grades them NA. With the 6 sentences excluded before, 1,079 items of 102 words are graded
and 536 of the 747 pairs keep both items. The 34 leaves were regraded from their stored evidence on CPU (the
previous `gop.txt` files are in `results/_superseded_2026-12-13_homograph_en_gate/`):

| System (mean over draws) | Items: before | after | Pairs: before | after |
|---|---|---|---|---|
| zonos3-mini reference | 85.5 | 88.0 | 72.2 | 76.7 |
| zonos3-mini embedding | 85.1 | 87.2 | 72.0 | 75.5 |
| Qwen3-TTS 1.7B | 83.5 | 84.8 | 68.6 | 71.2 |
| kokoro | 83.3 | 84.6 | 67.9 | 69.4 |
| omnivoice | 82.5 | 83.9 | 66.2 | 68.5 |
| Qwen3-TTS 0.6B | 76.0 | 77.1 | 55.0 | 56.8 |
| zonos3-large, 22 checkpoints (range) | 85.1–89.8 | 87.0–92.1 | 72.2–79.9 | 75.6–84.9 |

Every system gains 1 to 3 points on items and 1.5 to 6 on pairs: the words taken out scored lower than the rest,
as words the grader mishears on the control would. Lifting the gate is a CPU operation too: set `variant` back,
run the sync tool and `score_gop.py --regrade`.

`scripts/analysis/homograph_hardness.py` recomputes the table behind the hard tier under the live grader
(`assets/gop/homograph_hardness_en.json`): 80 of 137 words have a reading that systems fail at least 20% of the
time on sentence-medial items (macro mean over 7 systems), and 34 of them also pass the every-pair gate and the
0.75 human-accuracy gate. The 12 words of the live hard tier (`homograph_hard_clean`) are all among the 34, so the
tier needs no exclusion and its leaves stand as they are. A re-selection would add little: 13 of the 34 words have
no sentence pair left that the base set does not use, and with at most 10 pairs per word the other 21 give 139
pairs (278 items) against the tier's 177 pairs (354 items). 44 of the 139 come from 8 words the tier does not
have (`precipitate`, `decrease`, `refuse`, `lead`, `analyses`, `sake`, `learned`, `nestle`) and 3 from `correlate`,
which the tier leaves out on purpose.

### 11.7 Chinese: a pitch instrument for tone-only pairs

`utils/tone_zh.py` and `scripts/prep/build_tone_zh.py`. The instrument sees pitch only: SwiftF0 over the clip,
semitones relative to the clip's voiced median, a 32-point window (the target syllable and one neighbour each side,
cut from one Viterbi path), a 1-D CNN over five tones. Labels come from characters with one dictionary reading in
30,076 mined utterances (683,301 syllables; third tone before third tone and 一/不 left out), speakers split
train / dev / test, with the FLEURS-R prompts as a read-speech test set that training never saw. A candidate
reading is scored by the probability of its admissible surface tones (a third tone before a third tone admits 2
and 3), precomputed per item in `assets/gop/tone_context_zh.json`.

TONE_RULE, written into the builder before validation: forced choice between a syllable's true tone and a foil,
pooled with the tone-pair mix of the set; read speech at least 0.85 and in-the-wild speech at least 0.80 (lower
95% bounds); at most 3% of labelled read-speech syllables without a pitch window; a tone pair is graded only if its
own read-speech bound is at least 0.80.

| Check (`assets/gop/bench_tone_zh.json`) | Result | Bar | |
|---|---|---|---|
| read speech (FLEURS-R, 31,920 syllables) | 0.871 [0.863, 0.878] | 0.85 | pass |
| in-the-wild (4,988 held-out speakers) | 0.859 [0.850, 0.867] | 0.80 | pass |
| read-speech syllables without a pitch window | 9.9% (8.1% too few voiced frames) | 3% | **fail** |
| tone pairs at 0.80 or more | 1-2, 1-3, 1-4, 1-5, 2-4, 3-4 (90% of the set's tone-only pairs); 2-3 and 3-5 below | | |

By the rule as written the instrument fails, on the third condition only.

Forced-reading control (`assets/gop/bench_tone_control_zh.json`, 1,796 tone-only clips, nothing tuned on it):

| | Hears the right tone | Catches a wrong tone |
|---|---|---|
| pitch instrument, three standard voices | 90.6% | 89.0% |
| live grader (EXC), same voices | 91.2% | 64.4% |
| pitch instrument, all four voices | 72.8% | 71.8% |
| live grader (EXC), all four voices | 83.2% | 52.8% |

On held-out characters the catch rate is 15.6 points above EXC's [6.5, 25.9]. The fourth voice, `zf_xiaoni`, is
answered at 28%, below chance, and the table of heard tones shows why: a forced tone 1 is heard as tone 3 in 81%
of its clips, tone 3 as tone 4 in 90%, tone 4 as tone 1 in 82%, tone 2 as tone 2 in 84%. Those are the tone values
of Xi'an Mandarin (low, rising, high falling, high level), so the instrument hears that voice's pitch correctly and
the voice does not speak Standard Mandarin tones. A system that clones a dialect speaker would be graded the same
way.

Staged scoring of the live leaves under the instrument (`results/_gop_bench/pronsets/tone_stage/`, live scores
untouched; draw 1, tone-only items):

| System | Live grader (EXC) | Pitch instrument | Items without a pitch window |
|---|---|---|---|
| Qwen3-TTS 1.7B | 89.0 | 80.9 | 4.5% |
| zonos3-mini embedding | 87.8 | 79.0 | 1.7% |
| omnivoice | 87.3 | 78.4 | 6.1% |
| Qwen3-TTS 0.6B | 86.3 | 79.7 | 5.2% |
| zonos3-mini reference | 86.3 | 78.5 | 2.9% |
| kokoro | 83.1 | 76.4 | 0.8% |

As pair accuracy over all draws (the headline unit; a pair needs both items right, so the instrument's own
error counts twice):

| System | Tone-only pairs: EXC | Pitch instrument | Segmental pairs | All pairs: today | With the instrument |
|---|---|---|---|---|---|
| Qwen3-TTS 1.7B | 79.4 | 65.2 | 77.8 | 78.8 | 70.6 |
| omnivoice | 77.7 | 61.9 | 71.8 | 75.4 | 66.2 |
| Qwen3-TTS 0.6B | 76.7 | 61.6 | 70.6 | 74.3 | 65.5 |
| zonos3-mini embedding | 75.6 | 59.9 | 67.0 | 72.2 | 62.9 |
| zonos3-mini reference | 76.0 | 57.7 | 68.4 | 73.0 | 62.2 |
| kokoro | 68.7 | 57.3 | 54.7 | 63.2 | 56.2 |

On items every system drops 7–9 points and the order hardly moves. With the control's rates (90.6% right heard as right,
11% wrong heard as right) a reading of 76–81% corresponds to 82–88% of tones said right; EXC's readings correspond
to 86–96% with its own rates. The instrument's own error (about one answer in ten) is of the size of the gaps
between systems.

**Status: adopted on 2026-12-13 (`tone_only_instrument: tone`).** TONE_RULE as written did not pass (the two
accuracy bars did, the share of syllables without a pitch window did not: 9.9% against 3%), and by that rule the
tone-only items would have gone NA. The benchmark owner adopted the instrument all the same for the six tone pairs
whose own read-speech bound is at least 0.80 (1-2, 1-3, 1-4, 1-5, 2-4, 3-4); `instrument_zh.json` records the
decision and the failed bar (`tone_change`). Tone-only items of the other tone pairs, and items without a pitch
window, are NA: 95 to 143 of the 1,500 items per leaf, so 684 to 699 of the 750 pairs are graded. The 16 leaves
took the staged scores (same audio, same model; `results/_gop_bench/pronsets/tools/golive_tone.py`, with
`--revert`; the EXC-only files are in `results/_superseded_2026-12-13_homograph_zh_tone/`), and the last two
columns of the table above are the headline before and after. EXC's verdict stays in each leaf as shadow evidence:
dropping the switch and `score_gop.py --regrade` gives the previous grades back without a GPU.

### 11.8 The span graders on human speech, and two detector prototypes

**Human speech.** 4,160 clips of 700 words that humans said (exemplar clips from LibriTTS, Emilia and VoxBlink2),
graded against the dictionary reading in the banks' notation: 90.8% pass [89.7, 91.9] (LibriTTS 94.1, Emilia 90.4,
VoxBlink2 88.0), above the 0.85 bar. A first run reported 74%: it wrote "-er" as schwa plus r where the banks and
the recognizer use one r-coloured vowel, so 126 words could not pass; the readings now go through the bank's
converter (`build_phoneseq_bank.bank_ipa`). At a threshold of 0.20 the human pass rate is 86.6%, at 0.15 it is
77.7%: the stricter thresholds that catch more one-phone errors (§11.3) fail the human bar, so the shipped
threshold stays by the rule fixed beforehand.

**Prototype 1: forced choice against every reading one phone away** (`neighbour_margin`). On clips where Kokoro
says the word correctly, some reading one phone away outscores the gold reading in 68% (invented words) and 47%
(clusters) of the clips, so no threshold passes 90% of the correct clips and the prototype fails its own floor.
Nine times in ten the winning neighbour is a vowel against schwa, a stop or fricative with the other voicing, or
the cot/caught pair: variants a correct rendering shows by itself.

**Prototype 2: the same forced choice without those variants** (`far_margin`): see §11.12.

### 11.9 Names: a pronunciation grade

`names` had no grade (an earlier attempt was dropped as too noisy, and WER is not one). The new grade reuses the
irregular-word method, where the grader's accuracy is measured: a forced choice on ONE token of the name between
its accepted readings and the most likely misreading.

- **Readings.** For each of the 1,500 names an authoring pass (ten batches, instructions and validator in
  `results/_gop_bench/pronsets/names/`) either wrote a reading or skipped the name: the token whose spelling
  misleads most, the reading an American broadcaster uses, every other accepted reading, and the misreading a
  reader applying English spelling rules would produce. The foil must differ from every accepted reading in a
  consonant or in the stressed vowel. 473 names received a reading; 1,027 were skipped (the spelling reading is
  itself accepted, no established reading, or the only trap is stress).
- **Known-answer check.** Kokoro says each carrier with the canonical and with the foil reading, two voices. A
  name is graded only if both canonical renderings grade `canonical` and both foil renderings grade `foil`:
  394 of 473 pass (canonical heard 98.0%, foil heard 88.1%). Of the 79 that fail, 67 fail on the foil side, and
  34 of those are names whose contrast is an initial /j/ against /d͡ʒ/ (Jarkko, Johannes), which the recognizer
  does not separate.
- **Rule fixed beforehand:** publish only with at least 300 graded names. 394 pass.

`assets/names/readings_en.jsonl` holds every reading with its check verdict, or the skip reason. The set's items
carry a `pron` contract (the token, its span, the readings); `scripts/prep/build_eval_sets.py` joins it at build
time, and `results/_gop_bench/pronsets/tools/sync_names_pron.py --apply` wrote it into the existing set (text,
prompts and audio unchanged). `scripts/score/score_irregular.py --out-name namepron --contract pron` writes
`namepron.txt` beside the leaf's other files; `slurm/submit_condition_cross.sh` and `slurm/set_score_job.sh` route
`names_*` to it, and the families payload has a `namepron` family.

| System (394 names, one draw) | Informed reading |
|---|---|
| zonos3-mini reference | 62.7 [57.9, 67.5] |
| zonos3-mini embedding | 61.7 [56.9, 66.5] |
| Qwen3-TTS 1.7B | 58.9 [54.1, 63.7] |
| Qwen3-TTS 0.6B | 52.0 [47.2, 57.1] |
| kokoro | 34.5 [29.9, 39.3] |

VoxCPM2 and zonos2 have 120 of the 1,500 clips and are not graded. What the number means: on these names, the
share read the informed way rather than off the spelling. The 394 are not a random sample of the 1,500 (they are
the names with a spelling trap the grader can hear), and the readings are authored, not recorded.

### 11.10 Japanese homographs: 264 to 1,208 items

`AOZORA_RULE` in `scripts/prep/build_hetero_candidates.py` no longer requires OpenJTalk to agree with the two
models on an Aozora sentence (the furigana and the two models must still agree), 20 human-labelled modern items were
added, a word takes at most 30 pairs, and a sentence serves one word. The set grows from 132 to 604 pairs over 86
words. The kana instrument was validated again on the new set before it replaced the old one (KANA_RULE unchanged,
both lower bounds at least 0.85; `homograph_kana_check.py` honours `ZTTS3_HETERO_SETS`, `ZTTS3_DATA_OUT`,
`ZTTS3_KANA_WORK` and `ZTTS3_KANA_OUT` so a staged set can be judged without touching the live one):

| Check | Old set (2026-11-05) | New set (2026-12-12) |
|---|---|---|
| human speech (JSUT) read right | see §7 | 96.9% [95.1, 98.7] (326 spans, 71 words) |
| wrong-reading probe flagged | see §7 | 97.6% [93.4, 99.9] (1,308 clips, 86 words) |
| probe control read right | see §7 | 96.4% [93.9, 98.2] |

`results/_gop_bench/pronsets/tools/golive_ja.py --apply` moved the old sentence files, the old set and its 22 leaves
to `results/_superseded_2026-12-12_homograph_ja/` (`--revert` puts them back) and rebuilt the set; the eight systems
were regenerated with their draws (job 105927: 20 leaves, 1,208 clips each, 0 to 10 unscoreable clips per leaf).

Scores on the new set, mean over draws (three for roster systems, one for kokoro and omnivoice). The interval is a
bootstrap over the 86 words; "both of a pair" counts a pair only when its two sentences are both read right:

| System (ja, 1,208 items) | Read right | Another reading | Neither | Both of a pair | Per draw |
|---|---|---|---|---|---|
| kokoro | 52.4 [47.9, 57.2] | 35.3 | 12.3 | 12.7 | 52.4 |
| omnivoice | 48.9 [44.3, 54.6] | 28.9 | 22.2 | 8.6 | 48.9 |
| zonos3-mini embedding | 47.1 [42.5, 51.3] | 29.7 | 23.2 | 7.3 | 47.5 / 46.8 / 47.1 |
| zonos2 | 46.5 [41.8, 51.0] | 26.7 | 26.8 | 9.4 | 46.8 / 46.8 / 45.9 |
| zonos3-mini reference | 46.5 [42.1, 50.8] | 28.1 | 25.4 | 7.4 | 46.0 / 46.6 / 46.9 |
| VoxCPM2 | 40.6 [35.7, 45.4] | 24.6 | 34.8 | 3.6 | 40.5 / 41.0 / 40.2 |
| Qwen3-TTS 1.7B | 39.6 [32.5, 45.5] | 27.3 | 33.2 | 4.4 | 39.4 / 40.0 / 39.3 |
| Qwen3-TTS 0.6B | 36.9 [29.5, 44.0] | 22.1 | 41.0 | 5.1 | 37.7 / 36.5 / 36.5 |

- Levels and order match the old 264-item set (§11.5: kokoro 55.3, zonos2 52.3, zonos3-mini reference 51.8,
  Qwen3-TTS 1.7B 40.8, VoxCPM2 39.4). Draws differ by at most 1.2 points.
- The interval is ±4 to ±7 points, not the ±2.8 that 1,208 independent items would give: items of one word succeed
  or fail together, so the 86 words set the resolution. More pairs per word would not narrow it; more words would.
- No system reads both sentences of a pair right more than 13% of the time. A system that always chose one reading
  of each word would score 50% read right and 0% on pairs, so every system here is close to that behaviour, plus
  12 to 41% of items heard as neither reading.
- Aozora sentences (1,048 items) score like the other sources: kokoro 52.9% against 45 to 54% on the three other
  sources with 20 items or more; zonos3-mini reference 45.9% against 36 to 49%.

Per-system numbers: `results/_gop_bench/pronsets/ja_new_scores.json`.

### 11.11 Irregular words: natural sentences against the eight frames

The irregular sets put each word in one of eight frames, two of which talk about the word ("They debated how to
pronounce {} after the meeting"). Four authoring passes wrote one ordinary sentence per word for all 713 words
(`results/_gop_bench/pronsets/sentences/`: the word used in its meaning, once, at a prescribed position, no
mention of words or pronunciation, no other test word, 40–110 characters). Two systems read both versions with the
same voice prompt per word, one draw.

AB_RULE, fixed in the plan: rebuild with natural sentences only if the paired difference exceeds 3 points with an
interval excluding 0 on either system. Compared on the 598 words graded in the frames that also pass the Kokoro
check in their natural sentence (there the foil is heard as foil 94.8% of the time):

| System | Frames | Natural sentences | Difference |
|---|---|---|---|
| Qwen3-TTS 1.7B | 62.4 | 61.9 | −0.5 [−3.7, +2.7] |
| zonos3-mini reference | 67.7 | 65.4 | −2.3 [−5.5, +0.8] |

The frames stay (`results/_gop_bench/pronsets/stage_ab/ab_result.json`). The frames neither help nor hurt
measurably: a system that knows the word says it right in either sentence. The irregular sets get three draws
instead of one (`utils/roster.FAMILY_DRAWS`).

### 11.12 The second detector prototype, and the rebuilt banks

**Prototype 2: forced choice against the clearly different readings one phone away.** `utils/pron_neighbours.py`:
the same forced choice as prototype 1, without the changes a correct rendering shows by itself (a vowel against
schwa, a change of voicing, the cot/caught pair, r-colouring). A word passes when it passes the shipped rule and its
best accepted reading beats every remaining neighbour by more than t nats on the word's frames. Acceptance was fixed
with prototype 1: t = the grid value with the best balanced accuracy on the dev words among those that pass at
least 90% of the dev known-right clips and 85% of the human clips, adopted only if it beats the shipped rule on the
test words with a paired bootstrap excluding 0. t = −5 is picked on both sets (human pass 87.5%).

| Test words (`assets/gop/bench_span_kokoro_en.json`) | Shipped rule | With the margin (t = −5) |
|---|---|---|
| `pseudoword`: the gold reading passes | 95.4% | 92.9% |
| one vowel replaced: fails | 24.2% | 88.8% |
| one consonant replaced: fails | 51.3% | 83.3% |
| one consonant dropped: fails | 51.7% | 93.3% |
| balanced accuracy | 0.689 | 0.907 (+0.218 [0.187, 0.249]) |
| `phoneseq`: the gold reading passes | 93.3% | 90.0% |
| one vowel replaced: fails | 41.7% | 92.2% |
| one consonant replaced: fails | 42.2% | 69.4% |
| one cluster consonant dropped: fails | 48.3% | 83.3% |
| balanced accuracy | 0.687 | 0.858 (+0.171 [0.137, 0.207]) |

The family of neighbours left out was chosen after looking at which neighbours beat the gold on the known-right
clips of all words, dev and test; the threshold was chosen on dev only. The mid-frequency clusters keep the
weakest spot: the gold reading passes 80.8% there (common 98.3%, rare 90.0%).

**Status: adopted on 2026-12-13 (benchmark owner).** `assets/gop/span_rule_en.json` holds `far_margin_min: -5.0`,
the value picked on the dev words; both span scorers apply it (tag `far=-5` in `#CONFIG`, margin kept in the jsonl
as `far_margin` / `far_nb`), and a leaf scored before it is stale. A leaf scored without the margin cannot be
refolded on CPU with the rule on; setting the number back to null and `--refold` gives the previous verdicts back.
Before adoption, a trial through the real scorers on copies of two leaves (`ZTTS3_SPAN_RULE`) had reproduced the
numbers below.

What it changed on the live leaves. The 23 `pseudoword_clean` and 23 `phoneseq_clean` leaves were rescored on
their existing audio (jobs 106316 and 106317; the scores of before are in
`results/_superseded_2026-12-13_span_far/`), and the figures equal those projected before adoption by
`results/_gop_bench/pronsets/tools/far_on_leaves.py`:

| System | Invented words | Regular words (control) | Clusters: common | mid | rare |
|---|---|---|---|---|---|
| Qwen3-TTS 1.7B | 83.3 → 79.2 | 97.5 → 95.0 | 98.3 → 96.7 | 96.7 → 86.7 | 90.0 → 86.7 |
| zonos3-mini reference | 83.3 → 77.5 | 97.5 → 96.7 | 98.3 → 96.7 | 90.0 → 81.7 | 76.7 → 70.0 |
| Qwen3-TTS 0.6B | 78.3 → 70.8 | 100.0 → 99.2 | 98.3 → 93.3 | 86.7 → 83.3 | 83.3 → 76.7 |
| zonos3-mini embedding | 75.0 → 71.7 | 98.3 → 98.3 | 98.3 → 96.7 | 88.3 → 83.3 | 76.7 → 73.3 |
| zonos3-mini step 60k | 75.0 → 68.3 | 100.0 → 97.5 | 96.7 → 91.7 | 91.7 → 85.0 | 76.7 → 73.3 |
| zonos3-large, mean of 18 checkpoints | 75.8 → 69.9 | 97.5 → 96.4 | 96.3 → 94.2 | 91.9 → 84.7 | 81.6 → 75.6 |

**The ceiling: read these scores against about 86 to 89, not 100.** The rule also rejects correct words. On every
word of the two sets, said right by Kokoro in two voices (`scripts/analysis/span_ceiling.py` →
`assets/gop/span_ceiling_en.json`; bootstrap over words):

| Group | Words | Correct clips passed before the margin | With the margin (live rule) |
|---|---|---|---|
| invented words (first set) | 120 | 87.1% | 85.8% [79.6, 91.2] |
| regular words (control) | 120 | 100.0% | 98.3% [95.8, 100.0] |
| clusters, common | 60 | 100.0% | 98.3% [95.8, 100.0] |
| clusters, mid | 60 | 90.8% | 86.7% [78.3, 93.3] |
| clusters, rare | 60 | 96.7% | 89.2% [81.7, 95.8] |

Human recordings of 700 lexicon words pass 87.5% (90.8% before the margin). So:

- Qwen3-TTS 1.7B on the mid and rare clusters (86.7% and 86.7%) is at what correct speech scores; those two
  cells cannot tell it from a system that says every word right. zonos3-mini reference on rare clusters (70.0%
  against 89.2%) is a real gap.
- The invented words of the first set had a low ceiling before the margin too (87.1%); under the live rule 21
  of the 120 fail in at least one voice when Kokoro says them right. The margin costs correct speech 1.3 points
  there and 7.5 on rare clusters. Systems lose more than that: 3 to 9 points on invented words and 2 to 13 on mid
  and rare clusters (the five systems and the 18 checkpoints).
- The families payload carries the ceiling on the invented-word and cluster metrics (`ceiling`,
  `ceiling_label`), and the families view draws it beside the scores.

Not applied (the maintainer's call): grading a word of these two live sets only if its correct rendering passes
in both voices, as the irregular set (§11.3) and the rebuilt invented-word set do. It would keep 99 of the 120
invented words, 117 regular words and 58 / 49 / 52 of the 60 common / mid / rare cluster words; on the kept words
Qwen3-TTS 1.7B reads 91.8% (mid) and 94.2% (rare), zonos3-mini reference 89.8% and 80.8%
(`results/_gop_bench/pronsets/farleaves/ceiling_live_sets.json`). The ceiling on the kept words would then have
to be measured on other voices, since these two selected them.

**Rebuilt invented-word bank: the pilot.** `scripts/prep/build_nonce_bank.py` generates candidates in five
strata, each built so that English spelling leaves one reading, and keeps a candidate only if CharsiuG2P and
espeak-ng give the same broad phonemes and that reading differs from the template's at most by a reduced vowel
(AGREE_RULE, fixed before any candidate was read): 13–34% of 5,073 candidates agree, 530 are staged
(`results/_gop_bench/pronsets/stage/assets/nonce_bank_en.jsonl`). The pilot set puts them in 40 neutral frames
that use the word as a name ("My sister moved to Blonrim after she finished her studies."), a third each with the
word early, in the middle and late. Kokoro's correct rendering of a word passes in both voices for 430 of the 530
under the shipped rule; with the far margin, 403 pass and their one-phone-wrong renderings then fail 90–100% of
the time (39–59% under the shipped rule, by stratum).

Pilot, one draw, failure rate on the words whose correct Kokoro rendering passes (shipped rule). A stratum is kept
iff one system fails at least 10% of it (rule stated before the pilot):

| Stratum | Example | Words | Qwen3-TTS 1.7B | zonos3-mini reference | Kept |
|---|---|---|---|---|---|
| plain: two closed syllables | Plimdop | 92 | 14.1% | 19.6% | yes |
| repeat: one syllable twice | Zopzop | 70 | 17.1% | 25.7% | yes |
| three closed syllables | Bantilgom | 97 | 15.5% | 33.0% | yes |
| nasal plus stop at the end | Flonk | 102 | 5.9% | 9.8% | no |
| neighbour of a real word | Gandom | 69 | 1.4% | 2.9% | no |

Words one phone away from a real word are the easiest, not the hardest. About 5 points of the failures are
foreign-style vowels (Dafdaf said "dahf-dahf"): the frames present the word as a name, and for a name that
reading is legitimate. Accepting those vowels moves Qwen3-TTS 1.7B from 83.0% to 88.1% on all 530 words. The
rebuilt set therefore needed either those readings accepted or frames that use the word as a common noun.

**The rebuilt set, `pseudoword_v2_clean` (2026-12-13).** Decisions of the benchmark owner: the far-neighbour rule
on, foreign-style vowels accepted, and the set placed beside `pseudoword_clean` rather than in its place, because
12 of the 18 scored zonos3-large checkpoints had been pruned and could not be generated again (the first set
keeps its 18-point curve; the new one covers the five systems, the checkpoints that still exist and later ones).

- Words: every agreed candidate of the three kept strata, at most 10 per two-letter beginning and 300 per
  stratum (`build_nonce_bank.py select-v2`: 300 plain, 95 repeat, 195 three; the pilot's 335 are among them).
- Accepted readings: the agreed reading, the template's, and every reading that gives one or more of their short
  vowels its foreign-style value (æ→ɑ, ɪ→i, ʌ→u or ʊ, ɑ→oʊ or ɔ, ɛ→eɪ; `foreign_readings`): a median of 6 and at
  most 36 readings per word. A word with more than 4 is measured in full against its gold reading and the three
  readings its frames fit best (`shortlist_readings`, tag `shortlist=4`); the margin still takes the best of all
  accepted readings.
- Per-word check (`check-set`, the bench, `final`): a word is kept iff Kokoro's correct rendering passes the live
  rule in both voices. 225 of 300 plain, 67 of 95 repeat and 147 of 195 three-syllable words pass (439), and 113
  of the 120 regular control words in their natural sentences; before the check the correct renderings passed
  81.7%, 78.4%, 82.1% and 96.2%.
- On the kept words a one-phone-wrong rendering is accepted 0.0 to 0.3% of the time when a consonant is dropped,
  1.5 to 6.5% when a consonant is swapped and 7.5 to 14.3% when a vowel is swapped (without the margin: 45 to 77%).
  On the regular words a swapped consonant is still accepted 26% of the time: most of those swaps are voicing
  pairs, which the far family leaves out.
- Set: 552 items, the 113 regular words first, then the invented words by stratum in the 40 name-like frames
  (`make_nonce_v2_items`; family `pseudoword_v2`, `assets/pseudoword/nonce_bank_v2_en.jsonl` and
  `regular_sentences_en.jsonl` hold every checked candidate with its verdict). `pseudoword.txt` of a leaf carries
  `#STRATUM` lines; the families payload has `pass_v2` / `control_v2`, the scaling view `fam_pseudoword_v2_en`
  (invented arm).

Scores on the new set (jobs 106340 to 106342; mean over draws, interval = bootstrap over words, as the families
payload publishes it (`pass_v2`); the last column is
the same system's invented words of the first set under the same rule, one draw of 120 words):

| System | Invented words (439) | plain (225) | repeat (67) | three (147) | Regular words (113) | Draws | First set |
|---|---|---|---|---|---|---|---|
| Qwen3-TTS 1.7B | 87.3 [84.8, 89.7] | 88.1 | 92.0 | 83.9 | 97.6 | 3 | 79.2 |
| Qwen3-TTS 0.6B | 83.4 [80.6, 86.0] | 85.0 | 83.6 | 80.7 | 96.8 | 3 | 70.8 |
| zonos3-mini reference | 82.8 [79.9, 85.5] | 83.1 | 88.1 | 79.8 | 97.9 | 3 | 77.5 |
| zonos3-mini embedding | 80.5 [77.6, 83.2] | 79.9 | 85.6 | 79.1 | 97.6 | 3 | 71.7 |
| zonos3-mini step 60k | 77.7 [73.8, 81.5] | 74.7 | 82.1 | 80.3 | 96.5 | 1 | 68.3 |
| *correct speech (Kokoro, two voices the words were not selected with), words in the sentences of the check, not the set's: see the correction below* | *96.6 [95.1, 97.8]* | *96.7* | *97.0* | *96.3* | *99.6* | | *85.8* |

- The interval is ±2.4 to ±2.9 points with three draws (±4.0 with one); the first set's invented arm had ±8.
- The ceiling was reported as 96.6% on voices that took no part in the selection (`results/_gop_bench/pronsets/
  jobs/nonce2_ceiling_job.sh`: af_bella and am_fenrir), against 85.8% for the first set. **That number does not
  describe the set as built: see the correction of 2026-12-14 below** (on the set's own sentences correct speech
  passes 89.4% [86.8, 91.8], and a score is 2 to 12 points below it, not 9 to 19).
- Order: Qwen3-TTS 1.7B first, zonos3-mini step 60k last, as on the first set; Qwen3-TTS 0.6B moves from fourth to
  second, inside the first set's interval.
- Of the items a system fails on draw 1, 64 to 89% fail on the phone error rate, 2 to 6% on the flag alone and
  9 to 31% on the margin alone. The three-syllable words are the hardest stratum for four of the five systems.
- zonos3-mini step 60k is not on the roster: one draw, generated with the in-process `zonos3` recipe (the same
  release LM and sampling settings as that system's other leaves).
- The zonos3-large checkpoints that still exist get the set through the zonos3-large pipeline (`CORE_LEAVES`), and
  so does every later checkpoint.

**Correction, 2026-12-14: the per-word check and the ceiling were measured in other sentences than the set's.**
Found while reading the failing clips. `make_nonce_v2_items` gives each invented word the carrier sentence at its
position in its stratum (`NONCE_FRAMES[j % 40]`). The check ran on the 590 candidates; the set was then built from
the 439 kept words, so the positions shifted: 44 of the 439 words have the sentence they were checked in. Two
consequences.

- The check blamed words for a fault of four carrier sentences. After "at" and "as far as" the grader's window
  starts after the word's first sound: the recognizer hears the sound ("as far a**z p** | anzal" for Banzal, the
  bar being the window's left edge), but it falls outside the slice that is graded. This happens to Kokoro's correct
  renderings as much as to the systems' (first sound inside the window for 60 to 70% of clips in the five
  sentences where the word follows "at", "as" or "of", 97% in three control sentences; `results/_gop_bench/pronsets/qual/boundary_diag.py`). In the check, correct speech
  passed 36 to 70% of the words in those four sentences, so 0, 2, 2 and 10 of their words were kept, and the
  re-deal then put 42 other words into them.
- On the set's own sentences (jobs 106726 and 106746: Kokoro, four voices, 552 items; `stage_nonce2_live/
  kbench4`), correct speech passes, under the full live rule:

| | Invented words | in the four sentences (42 items) | in the other 36 (397 items) | Regular words |
|---|---|---|---|---|
| Kokoro af_bella, am_fenrir (not used to select words) | 89.4 [86.7, 91.9] | 41.7 [28.6, 53.6] | 94.5 [92.6, 96.3] | 99.6 |
| Kokoro, all four voices | 90.1 | 47.0 | 94.6 | 99.6 |
| Qwen3-TTS 1.7B | 87.3 | 57.1 | 90.5 | 97.6 |
| Qwen3-TTS 0.6B | 83.4 | 57.9 | 86.1 | 96.8 |
| zonos3-mini reference | 82.8 | 56.3 | 85.6 | 97.9 |
| zonos3-mini embedding | 80.5 | 58.7 | 82.8 | 97.6 |
| zonos3-mini step 60k | 77.7 | 59.5 | 79.6 | 96.5 |
| zonos3-large, 8 checkpoints | 82.9 to 85.6 | 50.0 to 61.9 | 86.4 to 89.4 | 96.5 to 99.1 |

  The four sentences ("The letter was signed by a clerk at {}.", "At {} we changed trains and waited an hour in
  the cold.", "The last bus of the evening goes only as far as {}.", "I left my coat at {} and had to go back for
  it.") give every system 50 to 62% and correct speech 42 to 47%: those 42 items measure the grader, and they hold
  a quarter of all failures of the 21 leaves (377 of 1,521). On the other
  36 sentences the order of the systems is unchanged and each score rises 2 to 4 points.
- Not changed: the set, its audio and every published score. The ceiling stored in `assets/gop/
  span_ceiling_en.json` for this set is now the measurement on its own sentences (89.4% [86.8, 91.8], regular
  99.6%; the same two voices as before); the families payload shows it from its next rebuild. What to do about
  the fault is the benchmark owner's decision (the trial below sizes one answer).

**Cause, and the other sets (2026-12-14).** The fault is in the grader, not in the sentences. The sentence
alignment reads every word other than the target with the letter-to-sound model (CharsiuG2P, `build_canonical`),
and that model spells some short words out: at = eɪ ti eɪt, as = eɪ ɛs pi, it = ɪ ti ti, if = aɪ ɛf feɪ,
is = aɪ ɪ sə, a = eɪ eɪ, of = ɑ fɛn; also once = ɑnsəpə, inside = ɪnsaɪdɡ, costs = kɔstəspəlju, little = lɪtəlt
(`results/_gop_bench/pronsets/qual/neighbour_g2p_small.json`). The alignment has to place those phones that
nobody says, and they take the first frames of the next word: for "as far as Banzal" the labels p and i of "as"
sit on the frames where the recognizer hears the b and the a of Banzal, and the word's window starts after them.
Counted on every set graded with a word window (first or last sound of the target absent from its window's
transcript; correct speech = Kokoro):

| Set | Items next to a misread word | Systems: pass there / elsewhere | Correct speech: pass there / elsewhere | Edge sound missing there |
|---|---|---|---|---|
| `pseudoword_v2_clean`, target after at / as | 42 of 439 | 57.3 / 86.3 | 59.5 / 95.8 | first: 34% (systems), 44% (correct speech) |
| `pseudoword_v2_clean`, target before is / it | 21 | 79.8 / 86.3 | 91.7 / 95.8 | none |
| `pseudoword_v2_clean`, other misread neighbour (of, little, costs) | 81 | 87.9 / 86.3 | 95.1 / 95.8 | first: 3% (of + a word in n-) |
| `pseudoword_clean`, target before "as" | 20 of 120 | 69.6 / 71.2 | 85.0 / 86.0 | last: 2% |
| `phoneseq_clean`, target after "inside" or before "once" | 60 of 180 | 81.4 / 86.7 | 92.5 / 90.8 | last: 5% against 2% |

- The first invented-word set and the cluster set are not measurably affected: correct speech passes as often
  next to a misread word as elsewhere, so their ceilings (85.8%; 86.7% and 89.2%) do not come from this fault. In
  the cluster set a few word and sentence pairs lose a sound that the next word shares ("articulate tsunami"
  heard as "sunami" in 25 of 25 system clips and both Kokoro clips, "smoothed during" without its d in 19 of 25):
  at most 45 of the set's 677 failures, and some of those are how the words are ordinarily said.
- The irregular sets and the names grade compare whole-sentence likelihoods of the readings, with no window, and
  the irregular sentences have no misread neighbour; the names grade shows no difference (55 to 61% next to a
  misread word, 53.7% elsewhere). English homographs: 43 graded items sit next to at / as / it / if / is, and
  against the same reading's other items they differ by +3.0 points [-8.7, +13.2] (before) and -3.9 [-12.5,
  +5.6] (after): nothing the 43 items can show.
- **Staged trial of a fix** (`qual/trial_context_fix.py`, job 106746; nothing live): the words around the target
  are read from the misaki dictionary (684 of the set's context words; the model is kept for the rest), the
  target's readings and the rule are unchanged, and the same clips are graded again.

| Clips (invented words) | All 439: now → trial | The 42 after at / as | The other 397 |
|---|---|---|---|
| Kokoro af_bella, am_fenrir | 89.4 → 95.1 [93.4, 96.7] | 41.7 → 94.0 | 94.5 → 95.2 |
| Qwen3-TTS 1.7B, draw 1 | 86.6 → 89.7 | 57.1 → 85.7 | 89.7 → 90.2 |
| zonos3-mini reference, draw 1 | 83.1 → 86.8 | 54.8 → 90.5 | 86.1 → 86.4 |
| zonos3-large 161.7k | 82.9 → 87.0 | 50.0 → 85.7 | 86.4 → 87.2 |

  No invented-word clip that passes today fails in the trial; the few gains outside the 42 items are next to
  "of", "is" and "little". Regular words: one clip gained ("random" after "at") and one word lost in two of four
  voices ("talon" before "of": a t from the next word enters its window and its margin falls to -5.5 and -6.0,
  just under the bar). First invented-word set, as a control: one clip gained per leaf (Kokoro 85.0 → 85.8 and
  86.7 → 87.5, Qwen3-TTS 1.7B 79.2 → 80.0), none lost. The dictionary gives strong forms ("a" = eɪ, "the" = ði);
  a live fix would want weak forms and a check on the cluster set, and every span-graded leaf would be graded
  again from its audio.

**The fix, live (2026-12-14).** The user chose to make the trial's fix live and grade every span leaf again.
`assets/gop/context_lexicon_en.json` (80,975 words from misaki `us_gold`, built by
`scripts/prep/build_context_lexicon.py`) is read by `utils/pron_span.span_scorer` into the letter-to-sound cache
before scoring; words outside it and the target itself are still read by the model. Leaves carry `ctx=a307c28a` in
`#CONFIG`, and a leaf without the tag is graded again by the resume gate. Revert: delete the asset (the tag
disappears and the old behaviour returns).

- Rule written before the run (`results/_gop_bench/pronsets/ctxfix/validate.py`, `decide.py`). (1) Weak forms
  only if, on every set, correct speech passes at most 0.5 points below strong forms and wrong renderings are
  accepted at most 0.5 points more; otherwise strong. (2) Go-live guard against the model-only grader: on correct
  speech the first set and each cluster tier lose at most 1 point, the rebuilt set gains, and acceptance of wrong
  renderings rises by at most 1 point. Strong forms were picked (weak forms lose 3.8 points on the rebuilt set's
  regular words), and the guard passed.

| Correct Kokoro speech (rebuilt set: four voices; others: two) | Model only | Strong forms (live) | Weak forms |
|---|---|---|---|
| `pseudoword_v2`, invented | 90.1 | 95.3 | 95.2 |
| `pseudoword_v2`, regular | 99.6 | 99.3 | 95.6 |
| `pseudoword`, invented | 85.8 | 86.7 | 86.7 |
| `pseudoword`, regular | 98.3 | 99.6 | 99.6 |
| `phoneseq` | unchanged | unchanged | unchanged |
| Known-wrong renderings accepted (pooled) | 15.0 | 14.8 | 14.8 |

- Ceilings stored in `assets/gop/span_ceiling_en.json` from the live grader: `pseudoword_v2` 95.1% [93.4, 96.7]
  (plain 94.9, repeat 96.3, three 94.9, regular 99.1), `pseudoword` 86.7% [80.4, 92.1] (regular 99.6),
  `phoneseq` unchanged (98.3 / 86.7 / 89.2).
- All 74 span leaves graded again from their audio (jobs 106790–106793, and the pipeline for 172.7k); old
  scores kept in `results/_superseded_2026-12-14_span_ctx/`, per-leaf numbers in
  `results/_gop_bench/pronsets/ctxfix/before_after.json`. Change of the headline (invented arm; clusters: mid +
  rare) over all leaves: `pseudoword_v2` +3.4 points (+2.3 to +4.3, 21 leaves), `pseudoword` +1.1 (0 to +2.5, 25),
  `phoneseq` +0.5 (-0.9 to +1.7, 25); control arms -0.1 to +0.5.

| System (draw 1) | `pseudoword_v2` invented | `pseudoword` invented | `phoneseq` mid + rare |
|---|---|---|---|
| Qwen3-TTS 1.7B | 86.6 → 89.8 | 79.2 → 80.0 | 86.7 → 87.5 |
| Qwen3-TTS 0.6B | 84.7 → 88.4 | 70.8 → 70.8 | 79.5 → 79.5 |
| zonos3-mini reference | 83.1 → 86.8 | 77.5 → 79.2 | 75.0 → 76.0 |
| zonos3-mini embedding | 79.5 → 82.2 | 71.7 → 74.2 | 77.6 → 78.6 |
| zonos3-mini step 60k | 77.7 → 80.6 | 68.3 → 69.2 | 78.3 → 78.3 |
| zonos3-large 161.7k | 82.9 → 87.0 | 75.8 → 76.7 | 82.4 → 82.4 |

- The order of the systems is unchanged except that zonos3-large 161.7k and zonos3-mini reference, 0.2 apart
  before, are 0.2 apart the other way. The zonos3-large checkpoints on `pseudoword_v2` (the table below is from
  before the fix): 87.2, 87.9, 88.1, 87.9, 89.5, 87.9, 86.8, 87.0 at 26.4k to 161.7k, and 85.0 at 172.7k; a line
  through the nine falls 1.2 points per 100k steps, interval [-2.9, +0.5] (bootstrap over checkpoints): still no
  trend the set resolves.
- The tables above this paragraph and the checkpoint table below keep the numbers of the grader they were
  measured with.

What the failures are, from the recognizer's transcripts of the 9,219 invented-word clips (nobody has listened):

- Three quarters of the failures on the phone error rate are two-phone misses just over the threshold (0.26 to
  0.34); 5% are gross (above 0.5). In a three-draw system a third of the failures fall on
  words it fails once in three draws, two thirds on words it fails twice or three times.
- Recurring patterns: a voiced consonant after a voiceless one heard as voiceless (Glenbip as "glenpip", Zisgus
  as "ziskus", Bipzum as "bipsum"); a final -al / -el / -om said with a full vowel (Rilbal as "ril-pawl", all six
  Qwen clips; Mosval as "most-vawl"); a final f heard as th (Bofbef, Pefpef); a real word taking over (Smotfom as
  "smort-form" in 7 of 8 zonos3-large checkpoints, Twelpof with "twelve", Spikgap with "spike"); a sound or a
  syllable lost in three-syllable words (Vasrimrus as "vasemus", Nopvupsip as "nopupsip": mostly zonos3-mini); an
  inserted vowel (Posnalbim as "pozinalpim", every family).
- Differences between families are on single words: Qwen3-TTS says Tweprum as "twiprum" (5 of 6 clips, 0 of 15
  for the others), zonos3-mini drops one of two consonants that meet (Fepfep as "fefep", Snitdit as "snidit").

The zonos3-large checkpoints that have the set (reference-conditioned, one draw each, generated and scored by the
pipeline on 2026-12-13; interval = bootstrap over the 439 words; last column as above). The six of the 18 earlier
checkpoints whose weights still existed were reopened; 150.7k and 161.7k arrived the same day and got the set with
their other leaves. 118.8k, 134.2k and 139.7k were scored the day before and their weights were pruned since:

| Checkpoint | Invented words (439) | plain (225) | repeat (67) | three (147) | Regular words (113) | First set |
|---|---|---|---|---|---|---|
| 26.4k | 84.1 [80.4, 87.5] | 80.4 | 88.1 | 87.8 | 98.2 | 69.2 |
| 48.4k | 85.0 [81.5, 88.2] | 86.2 | 83.6 | 83.7 | 99.1 | 75.0 |
| 53.9k | 85.0 [81.5, 88.2] | 87.1 | 83.6 | 82.3 | 96.5 | 74.2 |
| 74.8k | 84.3 [80.9, 87.5] | 84.0 | 94.0 | 80.3 | 96.5 | 70.0 |
| 96.8k | 85.6 [82.2, 88.8] | 84.4 | 91.0 | 85.0 | 98.2 | 70.8 |
| 128.7k | 84.1 [80.4, 87.5] | 86.2 | 86.6 | 79.6 | 98.2 | 74.2 |
| 150.7k | 83.1 [79.5, 86.6] | 83.6 | 86.6 | 81.0 | 96.5 | 70.8 |
| 161.7k | 82.9 [79.3, 86.3] | 84.0 | 88.1 | 78.9 | 99.1 | 75.8 |

- The eight sit between 82.9 and 85.6 with an interval of ±3.5 each. A straight line through them falls 1.2
  points per 100k steps, interval [-3.3, +1.2] (bootstrap over words): no trend the set can resolve between 26.4k
  and 161.7k steps. The checkpoints before 26.4k, where a rise could show, were pruned before the set existed.
- They fall between the two Qwen3-TTS models and around zonos3-mini reference (82.8), inside the intervals.
- 232 of the 439 words pass at all eight checkpoints and 8 fail at all eight; the other 199 fail at one to seven
  of them. Most failures therefore move from one checkpoint to the next (the weights and the sampling draw both
  differ between two checkpoints, so this does not separate the two) rather than sit on a fixed list of words.

**Rebuilt cluster bank (staged, not adopted).** `scripts/prep/build_phoneseq_bank.py` selects 703 words from the
lexicon by how often their cluster occurs in the corpus (80 common, 374 mid, 249 rare); 28 are left out as not
ordinary words (stripped possessives such as `wifes`, names, clipped forms, `polk` whose l is silent), and each of
the other 675 has its own natural sentence. On the pilot the set is nearly saturated:

| System | Common (80) | Mid (362) | Rare (233) | The live set's rare tier (60) |
|---|---|---|---|---|
| Qwen3-TTS 1.7B | 95.0 | 96.4 | 91.8 | 90.0 |
| zonos3-mini reference | 97.5 | 95.6 | 89.7 | 76.7 |

53 of the 675 words fail on either system, and several of those are lexicon artefacts (`button` and `certain`
with a syllabic n, `tsetse`, `noir`). With the far margin the pass rates fall to 83–90%, which is where Kokoro's
own correct renderings of this bank sit under that rule, so the drop is the grader's and not the systems'. Both
systems articulate English clusters; a larger cluster set would cost audio for every system and resolve nothing
new. The live 180-word set stays.

### 11.13 Commands

```bash
# frequency labels
.venv/bin/python scripts/prep/frequency extractor --eval-vocab-from-full        # internal tables
.venv/bin/python results/_gop_bench/pronsets/tools/reannotate_freq.py --apply
.venv/bin/python scripts/score/score_irregular.py --data data/irregular_clean/en --decode <leaf> --rerender
# known-answer bench (Kokoro venv for render; one GPU for score, neighbours and human)
B=results/_gop_bench/pronsets/kbench
.venv/bin/python scripts/analysis/bench_span_per.py plan --out $B
HF_HUB_OFFLINE=1 ~/.venvs/kokoro/bin/python scripts/analysis/bench_span_per.py render --out $B --device cuda
.venv/bin/python scripts/analysis/bench_span_per.py score --out $B && \
  .venv/bin/python scripts/analysis/bench_span_per.py human --out $B && \
  .venv/bin/python scripts/analysis/bench_span_per.py report --out $B
# accepted readings of the invented words
~/.venvs/kokoro/bin/python scripts/prep/build_nonce_readings.py espeak && \
  .venv/bin/python scripts/prep/build_nonce_readings.py build
# Chinese breakdown and the tone switch (CPU)
.venv/bin/python scripts/score/score_gop.py --regrade --data data/homograph_clean/zh --decode <leaf>
# English word gate: control in more voices, graded by the live scorer, then the gate and the hardness table
~/.venvs/kokoro/bin/python scripts/analysis/build_homograph_control.py --tag full_v1 --voice-offset 1 --device cuda
.venv/bin/python results/_gop_bench/pronsets/tools/en_control/make_leaves.py full full_v1 full_v2 full_v3
.venv/bin/python scripts/score/score_gop.py --leaves-file results/_gop_bench/pronsets/en_control/leaves.tsv --min-coverage 0
.venv/bin/python results/_gop_bench/pronsets/tools/en_control/word_gate.py     # -> assets/gop/homograph_word_gate_en.json
.venv/bin/python scripts/analysis/homograph_hardness.py                       # -> assets/gop/homograph_hardness_en.json
# tone instrument (labels in the Kokoro venv; align, train and control on one GPU)
~/.venvs/kokoro/bin/python scripts/prep/build_tone_zh.py labels && ~/.venvs/kokoro/bin/python scripts/prep/build_tone_zh.py context
for c in align feats train validate control; do .venv/bin/python scripts/prep/build_tone_zh.py $c; done
# names: stage the authored readings, Kokoro check, then the contract and the grade
.venv/bin/python results/_gop_bench/pronsets/names/stage_gate.py
sbatch -A audio -p dev --gres=gpu:h100:1 results/_gop_bench/pronsets/jobs/names_gate_full_job.sh
.venv/bin/python results/_gop_bench/pronsets/tools/sync_names_pron.py --apply
.venv/bin/python scripts/score/score_irregular.py --data data/names_clean/en --decode <leaf> --out-name namepron --contract pron
# Japanese: validate a staged set, then make it live (--revert undoes it)
S=$PWD/results/_gop_bench/pronsets/stage
ZTTS3_HETERO_SETS=$S/hetero_sets ZTTS3_KANA_WORK=$S/kana_ja ZTTS3_DATA_OUT=$S/data ZTTS3_KANA_OUT=$S/instrument_ja.json \
  sbatch --export=ALL slurm/homograph_kana_check_job.sh
.venv/bin/python results/_gop_bench/pronsets/tools/golive_ja.py --apply
# irregular A/B and the detector on real leaves
.venv/bin/python results/_gop_bench/pronsets/tools/build_ab_set.py && .venv/bin/python results/_gop_bench/pronsets/tools/ab_irregular.py
.venv/bin/python scripts/analysis/bench_span_per.py neighbours --out $B && .venv/bin/python scripts/analysis/bench_span_per.py report --out $B
.venv/bin/python results/_gop_bench/pronsets/tools/far_on_leaves.py
# rebuilt banks (staged): invented words and clusters
.venv/bin/python scripts/prep/build_nonce_bank.py candidates    # then build_nonce_readings.py espeak / build, then `select`
.venv/bin/python results/_gop_bench/pronsets/tools/build_nonce_pilot.py
.venv/bin/python scripts/prep/build_phoneseq_bank.py select && .venv/bin/python results/_gop_bench/pronsets/tools/build_phoneseq_pilot.py
```
