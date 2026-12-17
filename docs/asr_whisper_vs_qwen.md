# Whisper large-v3 vs Qwen3-ASR — full-set GT WER comparison

Follow-up to [wer_tail_error_modes.md](wer_tail_error_modes.md), which found the GT
WER tail is a Qwen3-ASR language-routing artifact and that Whisper large-v3 with
forced language fixes it on a 40-clip probe. Here we score the **entire** GT set with
Whisper and compare, to decide which ASR to trust per language.

*Provenance:* the sections up to "Using it" were measured on the ZTTS2-Eval setup (35
Clean languages, VoxBlink2 as the In-The-Wild set, MSR-UTMOS as the quality score).
The 2026-11 sections (13 added Clean languages, omniASR, YODAS3) are ZTTS3-Eval's and
define its routing: omniASR for `utils.benchmark.OMNIASR_LANG_CODE`, Qwen3-ASR for
`QWEN_LANGS`, Whisper large-v3 forced-language for every other language.

## Method

- Both ASRs served by vLLM on the OpenAI `/v1/audio/transcriptions` endpoint.
- Whisper scored the **same audio and references** as the committed Qwen GT
  (reused each `results/gt_*/<lang>/wav_res_ref_text`), through the same
  `average_wer.py` aggregation and the same text-prep/CER path as `run_wer.py`, so
  numbers are directly comparable.
- Whisper decoded with the **correct language forced** for every lang (ISO codes;
  `nb`→`no`, `fil`→`tl`). 4 vLLM servers, ~74.5k utts, 100% scored (no skips).
- Qwen numbers are the committed GT (auto-detect, hint only for 9 langs — its
  production config).

## Clean set (FLEURS-R), macro-mean WER over 35 langs

**Qwen3-ASR 24.9 → Whisper 10.8 → routed best-of-both 10.0.** Whisper wins 24/35.

| lang | mode | Qwen | Whisper | Δ | | lang | mode | Qwen | Whisper | Δ |
|------|:--:|--:|--:|--:|-|------|:--:|--:|--:|--:|
| hr | A | 84.9 | **13.3** | −71.6 | | ro | C | 18.2 | **7.2** | −11.0 |
| he | A | 81.0 | **29.5** | −51.6 | | hi | – | 14.4 | 29.2 | **+14.8** |
| uk | A | 69.8 | **6.6** | −63.2 | | tr | C | 14.2 | **9.9** | −4.3 |
| sk | B | 65.0 | **12.3** | −52.7 | | pl | C | 12.5 | **4.6** | −7.9 |
| ca | B | 64.2 | **7.5** | −56.7 | | ms | – | 11.2 | **8.2** | −3.1 |
| bg | B | 61.9 | **14.7** | −47.2 | | nl | – | 8.5 | **7.1** | −1.5 |
| nb | B | 56.2 | **12.0** | −44.2 | | id | C | 7.6 | 7.8 | +0.2 |
| hu | C | 37.0 | **19.1** | −17.9 | | ru | – | 7.2 | **5.9** | −1.4 |
| el | C | 35.5 | **16.7** | −18.8 | | th | – | 6.1 | 8.7 | +2.7 |
| fi | C | 34.0 | **13.1** | −20.9 | | pt | – | 5.0 | **4.4** | −0.6 |
| fa | B | 31.2 | 33.2 | +2.1 | | vi | – | 4.8 | 6.5 | +1.8 |
| fil | B | 27.9 | **13.4** | −14.4 | | it | – | 4.7 | **4.2** | −0.4 |
| cs | C | 25.5 | **12.6** | −12.9 | | de | – | 4.6 | 4.8 | +0.2 |
| da | C | 20.2 | **11.9** | −8.2 | | ja | – | 4.5 | **4.1** | −0.4 |
| ar | C | 19.5 | 20.5 | +1.0 | | en | – | 3.8 | 4.5 | +0.7 |
| sv | C | 18.7 | **8.2** | −10.5 | | fr | – | 3.6 | 4.3 | +0.7 |
|    |    |      |         |       | | es | – | 3.5 | **3.1** | −0.4 |
|    |    |      |         |       | | ko | – | 3.0 | 4.9 | +1.9 |
|    |    |      |         |       | | zh | – | 3.0 | 5.3 | +2.3 |

## VoxBlink2 (in-the-wild), macro-mean WER over 21 langs

**Qwen3-ASR 14.6 → Whisper 13.9 → routed best-of-both 9.0.** Whisper wins 18/21, but
the mean is dragged by one catastrophic Whisper failure (`yo`).

| lang | Qwen | Whisper | Δ | | lang | Qwen | Whisper | Δ |
|------|--:|--:|--:|-|------|--:|--:|--:|
| uk | 74.2 | **12.2** | −62.0 | | ru | 11.3 | **9.5** | −1.8 |
| tl | 23.8 | **13.6** | −10.3 | | th | 10.8 | **8.9** | −1.9 |
| tr | 21.4 | **17.3** | −4.2 | | ko | 9.4 | **6.3** | −3.1 |
| ar | 20.3 | **14.2** | −6.1 | | ja | 9.2 | **6.4** | −2.7 |
| id | 16.8 | **15.4** | −1.4 | | zh | 9.0 | **6.1** | −2.9 |
| pl | 16.3 | **10.0** | −6.3 | | pt | 8.9 | **5.7** | −3.2 |
| hi | 12.5 | 13.7 | +1.2 | | de | 8.1 | **6.3** | −1.8 |
| nl | 11.6 | **6.5** | −5.1 | | es | 6.5 | **5.1** | −1.4 |
| vi | 11.2 | 13.1 | +1.9 | | en | 4.7 | **3.9** | −0.8 |
| it | 8.1 | **7.2** | −0.9 | | **yo** | **5.7** | **103.7** | **+98.0** |
| fr | 7.3 | **6.0** | −1.3 | |    |      |         |       |

## What this shows

- **No single ASR wins everywhere.** Whisper crushes the European / Slavic /
  cross-script tail (Mode A/B: −44 to −72 pts), the whole reason the GT tail existed.
- **Qwen3-ASR wins where Whisper is weaker:** CJK (`zh` +2.3, `ko` +1.9 on clean),
  `hi` (+14.8 — Whisper's Devanagari is noticeably worse), `th`, `vi`, and it is
  ~tied/marginally better on the easy Western langs (`en`, `fr`, `de`). On VoxBlink's
  noisier in-the-wild audio Whisper flips to winning CJK too.
- **`yo` is a landmine:** the VoxBlink "Yoruba" clips are actually code-switched
  English; forcing `language=yo` triggers Whisper's repetition-hallucination (output
  floods with a repeated Bengali glyph), WER 103.7 (WER_CLIP still 58.7). Qwen handled
  them at 5.7. Forcing a wrong language label can *cause* a Whisper meltdown.
  *(Update 2026-08-29: this observation was the tell — the set was not partially
  code-switched but wholesale Nigerian English mislabeled by Whisper LID, and `yo`
  has been removed from the benchmark entirely. The rows
  below are kept as the historical record of the comparison.)*

## Recommendation

Route ASR **per language** by whichever gives the lower GT WER, then score TTS models
with the same per-lang ASR. Best-of-both macro-WER: clean **24.9 → 10.0**, VoxBlink
**14.6 → 9.0**. Concretely:

- **Whisper large-v3 (forced lang)** for: bg ca cs da el es fi fil he hr hu it ja ms
  nb nl pl pt ro ru sk sv tr uk (+ most of VoxBlink incl. the CJK there).
- **Keep Qwen3-ASR** for: zh ko hi th vi yo, and the easy Western langs where it ties
  (en de fr, ar/fa where both are hard).

Both run as drop-in vLLM servers on the same endpoint, so routing is a per-lang
base-URL switch — now wired into `run_wer.py`.

## Applied to the committed GT baselines

The committed `results/gt_clean/<lang>/wav_res_ref_text.wer` (and, on ZTTS2-Eval, the VoxBlink2 GT) now use
this routing: the 42 non-`QWEN_LANGS` sets (28 clean + 14 VoxBlink) carry the
Whisper-forced-lang score, the 8 `QWEN_LANGS` (`en zh ko th vi hi fa yo`) stay on
Qwen. Macro-WER dropped **clean 24.9 → 10.1, VoxBlink 14.6 → 9.5** (a touch above the
per-lang-argmin 10.0/9.0 because the single global `QWEN_LANGS` keeps zh/ko/th/vi on
Qwen where Whisper is marginally better on VoxBlink, and keeps 4 clean langs — de/fr/ar/id
— on Whisper where Qwen is marginally better by <1 pt; the global policy is the price of
one routing shared by GT and models). The quality score (then MSR-UTMOS) and speaker-sim
are ASR-independent and unchanged.

**Caveat for the leaderboard:** when this comparison was made the model results in
`RESULTS_CURRENT.md` had been scored all-Qwen, so comparing them to the routed GT
numbers was apples-to-oranges on the tail langs. The versioned release closes this:
`scripts/score/rescore_all.sh` rescores every model leaf and the GT baselines with the same
enforced routing, and `build_results.py` refuses a leaf whose `ASR:` footer stamp does
not match the language's routed backend.

### Using it

Routing is the default. The scoring drivers start a fresh Whisper server themselves
(`maybe_start_whisper` in `scripts/score/serve_asr.sh`; it co-locates on the Qwen server's
GPU, 0.35 memory utilisation each, when no other GPU has ≥50000 MiB free), or use the
external one given by a preset `WHISPER_BASE_URL`. A Whisper-routed language with no Whisper server is an
error, never a silent fall-back to Qwen. `ASR_ROUTING=0` is a diagnostic all-Qwen
mode whose results are not benchmark-comparable and are refused by `build_results.py`.

```bash
bash scripts/score/run_score.sh --decode-dir results/<system>/clean --test-set en
# or reuse a running Whisper server:
export WHISPER_BASE_URL=http://127.0.0.1:8001/v1
```

Knobs: `WHISPER_GPU`, `WHISPER_BASE_URL`, `WHISPER_MODEL`, `ASR_REVISION` /
`WHISPER_REVISION` (default: the revisions pinned in `utils/benchmark.py`), the omniASR
server knobs `OMNIASR_BASE_URL`, `OMNIASR_GPU`, `OMNIASR_PORT`, `OMNIASR_PY` (next
sections), and `QWEN_LANGS` (space-separated override of the keep-on-Qwen set; default
`zh ko th vi hi fa yue` — `en` moved to Whisper on 2026-08-29 after the scorer-swap
control in [controls_2026-08.md](controls_2026-08.md); `yo` was removed from the
benchmark the same day; `yue` joined in 2026-11, below). A non-default `QWEN_LANGS`
no longer matches the `ASR:` stamp, so its results are refused like `ASR_ROUTING=0`.
Whisper codes are forced automatically (`nb`→`no`,
`fil`→`tl`) with an auto-detect fallback if a code is rejected.

Caveat: guard Whisper against its repetition/hallucination failure mode (a
max-new-tokens cap and a repeat-ngram check) before adopting it at scale, and never
force a language the audio may not actually be in — `yo` was kept on Qwen for
exactly this reason until the set was removed (its clips were Nigerian English).

## 2026-11: the 13 added Clean-set languages

Method: the same GT prompt audio (`results/gt_clean/<lang>/`, scored against
`prompt_text`) transcribed by both ASRs — Whisper large-v3 with a forced language and
Qwen3-ASR auto-detect (production hint config) — under the current text prep.

Routing rule: a language joins `QWEN_LANGS` only if its Qwen WER_CLIP is more than 1.0
point below Whisper's (the de/fr/ar/id precedent above); a Qwen leaf without a `WER:`
footer keeps the language on Whisper. Only **yue** moves; the default is now
`zh ko th vi hi fa yue`. Nine of the languages Whisper reads poorly (floors 20–78:
bn ta te mr sw sl lt lv et) were then moved to omniASR on held-out data — next section;
their rows below are the comparison on the original train+test build.

| lang | N | Qwen WER_CLIP | Whisper WER_CLIP | Δ | routed |
|---|---:|---:|---:|---:|---|
| yue | 1131 | 4.56 | 8.79 | −4.22 | Qwen |
| bn | 1932 | 97.60 | 77.63 | +19.97 | omniASR |
| ur | 1015 | 99.16 | 20.52 | +78.64 | Whisper |
| ta | 1456 | 98.70 | 50.07 | +48.63 | omniASR |
| te | 1366 | 99.89 | 72.03 | +27.86 | omniASR |
| mr | 2111 | 85.24 | 76.87 | +8.37 | omniASR |
| sw | 1327 | 54.75 | 33.58 | +21.17 | omniASR |
| sr | 1797 | 53.05 | 12.84 | +40.21 | Whisper |
| sl | 1450 | 97.33 | 20.06 | +77.27 | omniASR |
| lt | 1307 | 99.74 | 28.67 | +71.08 | omniASR |
| lv | 1474 | 98.70 | 26.70 | +72.00 | omniASR |
| et | 1634 | 91.34 | 30.21 | +61.14 | omniASR |
| mk | 1559 | 23.03 | 18.72 | +4.32 | Whisper |

Δ = Qwen − Whisper. Qwen3-ASR does not support most of these languages and
auto-detects them as a neighbour (~100% WER); a handful of Qwen requests timed out
(sl 2, lv 2, et 1, scored as maximum error), which moves no decision. The committed
yue leaf was re-scored on Qwen in the routed configuration (WER_CLIP 4.53).

Text prep: yue is scored as CER (`CHAR_LANGS`) with the same traditional → simplified
fold as zh on both sides. GT WER with each new fold, folded → unfolded
(`scripts/score/rescore_ortho.py` preview with `ORTHO_NORM_LANGS="ar fa he"`):

- `sr` Cyrillic → Latin (FLEURS-R references are Cyrillic, Whisper writes Latin):
  folded 12.84 → unfolded 96.24.
- `ur` harakat/ZWNJ strip plus Arabic → Urdu letters (ي ى ك ه → ی ی ک ہ):
  folded 20.52 → unfolded 21.30.

With Whisper on all 13, the Clean GT macro-WER over 48 languages was 17.12, driven by
bn 79.2, mr 78.5, te 72.8 and ta 50.2; after the omniASR move below it is **11.85**
(`scripts/analysis/report_gt.py --set clean`).

## 2026-11: omniASR for the languages Whisper cannot read

[Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr)
(`omniASR_LLM_Unlimited_7B_v2`, language-conditioned) transcribed every Clean GT clip
(76,947, all 48 languages; scratch leaves in `results/_gt_omniasr/`). Full-set, it beat
the routed Whisper/Qwen floor nearly everywhere — but it was **trained on FLEURS
train** (AllASR includes FLEURS-102; arXiv 2511.09690), and ~78% of our GT clips are
FLEURS train recordings. Splitting the GT clips by FLEURS split (macro WER_CLIP):

| GT clips | omniASR train | omniASR test | routed train | routed test |
|---|---:|---:|---:|---:|
| original 35 languages | 2.50 | 8.20 | 9.93 | 9.53 |
| 2026-11 tier (13) | 6.90 | 16.19 | 36.83 | 35.26 |

The routed scorers show no train advantage; omniASR's train-clip scores are
memorisation. The TTS side leaks too, through text only: on two published systems'
outputs (35 languages, ZTTS2-Eval leaves), omniASR read train-split target sentences
more favourably than test-split ones, relative to the routed scorer (difference in
differences, macro WER_CLIP, language bootstrap): omnivoice-reftext **−1.89**
[−2.16, −1.65], negative in 35/35 languages; voxtral-tts −0.58 [−0.92, −0.23], 23/35.
The bias is larger for the better system, i.e. differential, and the size of
adjacent-rank gaps — so omniASR cannot score FLEURS-train items at all.

On held-out clips only it still reads the languages Whisper cannot, so those languages
moved to omniASR **with their data rebuilt from FLEURS-R dev+test only**: every prompt
clip and target sentence is one omniASR never trained on (dev was only used to tune its
LM-fusion hyperparameters). `utils/benchmark.py` (`OMNIASR_LANG_CODE`) holds the language table;
`scripts/prep/prepare_fleurs_r.py` builds those languages from dev+test regardless of
`--splits`, `run_wer.py` routes them to the omniASR server and refuses to score them
without it (`OMNIASR_BASE_URL`), and `scripts/score/serve_asr.sh` starts that server on demand
(`maybe_start_omniasr`). It stays off for every other language: on held-out clips it
loses to the routed scorer on 19 of 48, including zh, ja, ko, yue, th, vi and the major
Western languages.

| lang | N (dev+test) | omniASR GT WER_CLIP | held-out reference¹: omniASR | held-out reference¹: routed | old Whisper floor (train+test) |
|---|---:|---:|---:|---:|---:|
| bn | 652 | 37.23 | 37.35 | 74.07 | 77.63 |
| mr | 719 | 25.48 | 26.06 | 77.54 | 76.87 |
| te | 389 | 26.03 | 26.48 | 71.73 | 72.03 |
| ta | 477 | 28.14 | 29.16 | 51.65 | 50.07 |
| sw | 253 | 8.99 | 9.92 | 35.40 | 33.58 |
| et | 630 | 7.96 | 7.87 | 21.03 | 30.21 |
| lt | 635 | 12.21 | 12.43 | 27.51 | 28.67 |
| lv | 599 | 8.47 | 8.17 | 20.42 | 26.70 |
| sl | 478 | 10.02 | 9.70 | 22.31 | 20.06 |

¹ FLEURS test-split clips of the original train+test build (150–490 per language).

The nine languages now hold 4,832 items instead of 14,057 (Clean set: 67,722). The
server micro-batches concurrent requests (length-sorted chunks of ≤16 clips), so a
leaf's score can move by a few hundredths with batch composition (bn 38.37 vs 38.33
WER across two runs). Co-located with the Qwen and Whisper vLLM servers on one 80 GB
GPU it adds ~20 GB; `make_room_for_omniasr` caps both vLLM servers at 0.25 mem-util
when it joins (at 0.35 each, the MOS scorer ran out of memory).

## YODAS3 new languages: Whisper large-v3 vs omniASR

The YODAS3 set (`in-the-wild`) has 15 languages that Qwen3-ASR does not support and
that the FLEURS-R routing above did not already settle for Whisper. Both remaining
backends scored the real target recordings of the full YODAS3 set (`scripts/score/run_gt.sh
--task in-the-wild`, once with every language on Whisper large-v3 with the
language forced, once with these 15 on Meta omniASR — `omniASR_LLM_Unlimited_7B_v2`,
`omnilingual-asr` 0.2.0, forced `{iso3}_{Script}` code). The rule was: omniASR when its
WER_CLIP is more than 0.5 below Whisper's. It holds for all 15, by 7–72 points.

In this repo seven of them — bn mr te ta sw lt lv — were already omniASR-scored by the
FLEURS-R dev+test rule above (`utils/benchmark.py` (`OMNIASR_LANG_CODE`)); YODAS3 confirms that choice on
independent in-the-wild audio. The other eight — **pa ml kn gu uz am si ne** — have no
Clean data, and this table is the evidence for adding them to `OMNIASR_LANG_CODE`. No
FLEURS split is involved for them, so the train-split leak that forced the dev+test
rebuild does not arise. Every other YODAS3 language keeps its existing routing, so no
published number changes.

| lang | items | Whisper WER_CLIP | omniASR WER_CLIP | Δ | routed |
|---|--:|--:|--:|--:|---|
| pa | 1363 | 75.51 | 21.81 | −53.70 | omniasr (new) |
| bn | 1500 | 73.01 | 19.20 | −53.81 | omniasr (already, FLEURS rule) |
| te | 1500 | 83.90 | 30.75 | −53.15 | omniasr (already, FLEURS rule) |
| ta | 1500 | 53.81 | 34.79 | −19.01 | omniasr (already, FLEURS rule) |
| mr | 1500 | 84.71 | 23.27 | −61.44 | omniasr (already, FLEURS rule) |
| ml | 1500 | 99.84 | 34.56 | −65.28 | omniasr (new) |
| kn | 1500 | 83.25 | 29.73 | −53.52 | omniasr (new) |
| sw | 549 | 53.95 | 16.82 | −37.14 | omniasr (already, FLEURS rule) |
| gu | 770 | 59.28 | 21.96 | −37.32 | omniasr (new) |
| lt | 635 | 29.97 | 22.68 | −7.30 | omniasr (already, FLEURS rule) |
| uz | 188 | 88.25 | 26.07 | −62.19 | omniasr (new) |
| am | 135 | 100.00 | 27.73 | −72.28 | omniasr (new) |
| si | 356 | 99.52 | 39.42 | −60.10 | omniasr (new) |
| lv | 772 | 28.88 | 17.25 | −11.64 | omniasr (already, FLEURS rule) |
| ne | 145 | 86.62 | 31.70 | −54.92 | omniasr (new) |

Caveat: the set itself was filtered by a caption ASR gate (a clip is kept when *any* of
Whisper, Qwen3-ASR or omniASR transcribes it within 0.15 CER of its caption), and in
these languages omniASR passed most of the kept clips. The GT floor is therefore
somewhat favourable to omniASR. The margins are too large for that to change a routing
decision; it does mean the omniASR floor understates how hard the audio is.

Scoring a YODAS3 leaf starts the omniASR server itself (`make_room_for_omniasr` then
`maybe_start_omniasr` in `scripts/score/serve_asr.sh`; venv from
`scripts/setup/setup_omniasr_env.sh`), or reuses one given by `OMNIASR_BASE_URL`. An
omniASR-routed language with no omniASR server is an error.

## 2026-11-17: English → fluid-speech-pro

[FluidVoice-Labs/fluid-speech-pro](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro)
(a Parakeet-TDT 0.6B v3 fine-tune, revision `46027a3b`) transcribed every English GT
clip and every system's English In-The-Wild leaf. Against the Whisper-large-v3
hypotheses already in each leaf's `.wer.raw`, with the same references and the same text
preparation (`utils.text_norm.process_one`):

| English leaf | clips | Whisper WER | fluid WER | clips differing by ≥ 0.5 WER |
|---|--:|--:|--:|--:|
| GT Clean | 1279 | 4.30 | 2.95 | 1 |
| GT In-The-Wild | 1500 | 9.17 | 8.20 | 16 |
| zonos3-mini_reference | 1500 | 4.20 | 2.77 | 3 |
| omni_qwen3-tts-1.7b | 1500 | 4.29 | 2.80 | 4 |
| omni_qwen3-tts-0.6b | 1500 | 4.65 | 3.02 | 5 |
| omni_fish-s2-pro | 1500 | 5.29 | 3.51 | 4 |
| omni_voxcpm2 | 1500 | 5.56 | 4.18 | 4 |
| zonos2_accurate | 1500 | 5.76 | 4.48 | 3 |
| omni_higgs-audio-v3 | 1500 | 10.09 | 9.24 | 33 |

The system ranking is unchanged (Kendall τ = 1.000 over the seven systems scored under
both). The clips where the two disagree most are Whisper hallucinating a short phrase
for a full In-The-Wild sentence ("Thank you.", "True.", "== References ==") and Whisper
spelling unfamiliar proper nouns phonetically ("Mero Chidor" for Maroochydore).

Training-data checks, in the form of the omniASR check above:

- **FLEURS.** The base model's training list (Granary and NeMo ASR Set 3.0) has no FLEURS;
  fluid-speech-pro's own fine-tuning data is not published. On the GT Clean clips the
  fluid − Whisper gap is −1.42 WER_CLIP on FLEURS-train clips (n = 1177) and −0.45 on
  FLEURS-test clips (n = 102): a difference of −0.97 [−2.10, +0.17] (95 % bootstrap CI),
  not significant and an order of magnitude below omniASR's 5.7–9.3. Clean English is
  built from FLEURS-R train+test, so a small train-split advantage cannot be ruled out.
- **YODAS.** The base model trained on pseudo-labelled YODAS (Granary). YODAS3, the
  In-The-Wild source, is a separate crawl that its dataset card describes as disjoint from
  YODAS v1/v2.

English is therefore routed to fluid-speech-pro (`utils/benchmark.py` `FLUID_LANGS`). It is
served by `scripts/score/serve_fluid.py` from its own venv (`scripts/setup/setup_fluid_env.sh`;
the transformers version it needs is newer than the main `.venv`'s), started on demand by
`maybe_start_fluid` in `scripts/score/serve_asr.sh` or reused from `FLUID_BASE_URL`; an
English leaf with no such server is an error. A `QWEN_LANGS` override that lists `en` still
takes it to Qwen3-ASR, which the scorer-swap and second-recogniser controls rely on.
Every English WER is re-scored under the new `ASR:` stamp.

The GT rows are the served rescoring (2026-11-22, stamp `ASR: fluid
FluidVoice-Labs/fluid-speech-pro@46027a3b…`): GT Clean 2.953, GT In-The-Wild 8.195. The
first served pass read 8.387 on In-The-Wild: in a padded batch the TDT decoder kept
decoding a finished clip into the padding and appended words to 123 of the 1,500 clips,
so the server now masks every token past a clip's own end (`scripts/score/serve_fluid.py`).
The same pass also showed that `run_wer.py`'s 60 s request timeout counted time spent
queued behind the other in-flight requests of an in-order server: on long but normal
omniASR leaves (ZONOS2 accurate ml, median clip 22.6 s) 670 of 1,500 clips timed out and
were imputed as maximum error. The omniASR, Parakeet and fluid servers now get an 1800 s
timeout (a dead-server bound); the vLLM backends keep 60 s.

Qwen3-ASR now gets 64 requests in flight instead of 16 (`run_wer.py` `MAX_WORKERS`). On
the GT In-The-Wild fa/hi/ko leaves this left the timeout count unchanged (7/3/4 vs 8/4/5
for a rerun at 16) and moved WER within run-to-run noise (vLLM's Qwen3-ASR is not
run-to-run deterministic: a rerun at 16 changed 474 of 1,500 fa transcripts), 14–25 %
faster. On a leaf of long hallucinated generations it does not hold: the server splits
each long clip into several engine requests, the KV cache stays full, and requests wait
out the 60 s timeout in vLLM's queue. Voxtral's th leaf, scored at 64, has 955 of 1,500
clips imputed as `UNSCOREABLE:API` (vi 33, zh 50); the result is kept as scored.
