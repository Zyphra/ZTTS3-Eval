# ZTTS3-Eval — Current Results Snapshot

Benchmark version 1

Regenerated from the `results/` directory tree by
`scripts/results_doc/run.sh`. Numbers are read directly from
`wav_res_ref_text.wer`, `spk_simi_scores.txt`, `spk_simi_scores.xutt.txt` (ITW),
`sota_mos_mean.txt` and the rhythm / pitch-range / paired-ITW CSVs. **WER_CLIP**
(per-utt WER capped at 100% before averaging) is the robust mean; raw WER, WER_L50
and the tail rate (share of utterances above 50% WER) are also tracked. Speaker
similarity is cosine × 100 (MECT-B2); SOTA-MOS is the MOS predictor.

> Scores are not comparable with ZTTS1-Eval or ZTTS2-Eval (different scorers and
> In-The-Wild set).

What the scores in this document reflect:

- per-language ASR routing, enforced: `am`, `bn`, `et`, `gu`, `kn`, `lt`, `lv`, `ml`, `mr`, `ne`, `pa`, `si`, `sl`, `sw`, `ta`, `te`, `uz` on `omniASR_LLM_Unlimited_7B_v2@omnilingual-asr==0.2.0`, `fa`, `hi`, `ko`, `th`, `vi`, `yue`, `zh` on `Qwen/Qwen3-ASR-1.7B@7278e1e`, `en` on `FluidVoice-Labs/fluid-speech-pro@46027a3`, every other language on `openai/whisper-large-v3@06f233f`; a leaf scored with any other ASR is refused by the build;
- digits expanded to words on both reference and hypothesis before WER;
- prompt/target near-duplicates removed (Clean 29 removed, 67,722 → 67,693; ITW 0 removed, 58,082 → 58,082; list in `data/near_duplicates_removed.json`);
- all 48 Clean and 48 ITW languages in the aggregates;
- the Clean coreset panels (`clean_mini`, `clean_delta`) cover 35 of the 48 Clean languages: they were selected before the 2026-11 Clean expansion (docs/coreset.md);
- ITW speaker similarity against a held-out recording of the same speaker (prompt similarity kept as a secondary column);
- pitch measured as a register-normalized pitch-range distance.

## 0. Headline

Macro = unweighted mean over the set's language basket (48 Clean, 48 ITW); a system is ranked only when it covers every language of the basket. Within a class tables are sorted by name, not by score: pick the axis you care about. **×ceil** columns are distances divided by the real-speech split-half ceiling (1.0 = indistinguishable from real speech, lower is better). The figure shows accuracy (x) against rhythm pause factor (left) and pitch-range distance (right); bottom-left is best.

### Capability index (both sets and the reading families)

One score per system, fit like Epoch's Capabilities Index ([ECI](https://epoch.ai/data/eci-documentation/methodology)): item response theory, `performance = sigmoid(slope_item · (capability_system − difficulty_item))`, over 745 items — one metric on one set in one language, or one reading family's headline grade in one language (34 items, `RESULTS_CONDITIONS.md`) — so a system scored on only some of them is still placed on the common scale, which no macro can do. Each metric enters as a performance in [0, 1]: 1 − WER_CLIP/100; 1 − Tail>50%/100; SPK prompt / 100 (Clean); SPK held-out / 100 (ITW); (SOTA-MOS − 1) / 4; 1 − MPM span, clipped to [0, 1]; min(1, 1 / rhythm pace ×ceil); min(1, 1 / rhythm pause ×ceil); min(1, 1 / pitch range ×ceil); entityx pass@1 / 100; norm verified span accuracy / 100; homograph pair accuracy / 100; joyo exact reading / 100; nsw value accuracy / 100; 1 − longform WER_CLIP/100; 1 − oration WER_CLIP/100; emotion match (gated) / 100. Intelligibility, voice, quality, prosody and reading weigh equally; longform and oration WER count as intelligibility, emotion match as prosody. A system needs at least 4 items (Epoch's minimum); one scored on the reading families alone is marked *families only*: it is placed through the systems scored on both. Scale anchors: real speech = 100, zonos2_accurate = 50. Interval = 90% bootstrap over each system's own items (500 refits); anchors have none by definition. Few items = wide interval.

Each system is scored only on the languages its developers declare (model card, README or paper; for in-house models, the languages of their training data — `assets/system_languages.json`, cited per system): a language it was never built for would measure breadth, not quality. 1510 out-of-distribution scores are left out; the Languages column reads scored / declared, and *Capability index, all languages* below keeps every language.

Over time, each system at its public release date (sources in `rd_common.RELEASES`; variants of one checkpoint share its date). The line is the frontier: the best system scored on every language it declares, released by that date.

![Capability index over time](assets/plots/capability_index_time.png)

| # | System | Index | 90% CI | Languages (Clean · ITW) |
|--:|---|--:|---|---|
| 1 | real speech | **100.0** | anchor | 48/48 · 48/48 declared |
| 2 | omnivoice-native | **69.9** | 68.0 – 73.7 | 48/48 · 48/48 declared |
| 3 | cosyvoice3 | **63.6** | 60.5 – 68.1 | 0/9 · 9/9 declared |
| 5 | omnivoice-reftext | **59.4** | 54.2 – 62.0 | 48/48 · 48/48 declared |
| 6 | moss-tts† | **58.4** | 54.9 – 61.3 | 0/19 · 19/19 declared |
| 7 | higgs-audio-v3 | **57.3** | 55.4 – 61.6 | 47/47 · 46/46 declared |
| 8 | zonos3-mini_embedding◇ | **54.5** | 52.8 – 61.8 | 48/48 · 47/47 declared |
| 9 | fish-s2-pro | **53.2** | 50.4 – 56.6 | 45/45 · 47/47 declared |
| 10 | zonos3-mini_reference† | **51.7** | 47.4 – 52.8 | 48/48 · 47/47 declared |
| 11 | zonos2_accurate† | **50.0** | anchor | 0/48 · 47/47 declared |
| 12 | kokoro‡ | **49.0** | 43.9 – 51.4 | families only (24 items) |
| 13 | qwen3-1.7b◇ | **47.2** | 43.6 – 50.2 | 10/10 · 10/10 declared |
| 14 | voxcpm2† | **45.5** | 42.4 – 50.1 | 0/28 · 27/27 declared |
| 15 | qwen3-0.6b◇ | **44.3** | 39.0 – 46.0 | 10/10 · 10/10 declared |
| 16 | voxtral‡ | **1.4** | -14.8 – 20.4 | 0/9 · 9/9 declared |

### Reading index

How well each system reads text, on the capability index's scale: Epoch's [domain-specific index](https://epoch.ai/data/eci-documentation/domain-specific-eci). The 15 reading items (entityx pass@1, norm verified, homograph pair accuracy, joyo exact reading, nsw value accuracy, one per family and language) keep their difficulty and slope from the capability fit; each system's capability is refit on its reading scores alone (squared error + 0.00028 · C²). A system needs at least 2 families scored between 5% and 95%. Neither anchor has reading scores, so the capability fit's scale is used as is. Interval: each bootstrap draw refits the systems on a resample of their reading scores with that draw's item parameters.

| # | System | Reading index | 90% CI | Reading items | Families |
|--:|---|--:|---|--:|---|
| 1 | zonos3-mini_embedding◇ | **53.1** | 48.4 – 58.0 | 15/15 | entityx, homograph, joyo, norm, nsw |
| 2 | zonos3-mini_reference† | **52.8** | 48.3 – 57.4 | 15/15 | entityx, homograph, joyo, norm, nsw |
| 3 | zonos2_accurate† | **51.1** | 48.4 – 54.9 | 4/15 | entityx, homograph, joyo, norm |
| 4 | kokoro‡ | **49.0** | 44.5 – 51.2 | 12/15 | entityx, homograph, joyo, norm, nsw |
| 5 | qwen3-1.7b◇ | **47.1** | 43.9 – 52.7 | 15/15 | entityx, homograph, joyo, norm, nsw |
| 6 | voxcpm2† | **45.2** | 37.1 – 46.7 | 4/15 | entityx, homograph, joyo, norm |
| 7 | qwen3-0.6b◇ | **44.2** | 39.5 – 46.5 | 15/15 | entityx, homograph, joyo, norm, nsw |

### Prosody index (both sets)

The same fit over 566 prosody items only (ECI's domain-specific index), with every prosody metric rather than the capability index's four: **pace** — min(1, 1 / rhythm pace ×ceil), min(1, 1 / char/s ×ceil), 1 / (1 + paired Dur |log2|) (ITW); **pauses** — min(1, 1 / rhythm pause ×ceil), 1 / (1 + paired Pause Δ) (ITW); **pitch** — min(1, 1 / pitch range ×ceil), 1 / (1 + paired Range |log2|) (ITW); **contour** — 1 − MPM span, clipped to [0, 1]. The 4 aspects weigh equally, so a quantity measured several ways does not outvote one measured once. Every prosody metric is scored on each file's Silero VAD speech span (`docs/controls_2026-08.md` C6, C9). Same anchors and interval as the capability index.

| # | System | Index | 90% CI | Languages (Clean · ITW) |
|--:|---|--:|---|---|
| 1 | real speech | **100.0** | anchor | 48/48 · 48/48 declared |
| 2 | omnivoice-native | **57.2** | 54.8 – 59.1 | 48/48 · 48/48 declared |
| 4 | cosyvoice3 | **52.0** | 50.6 – 53.8 | 0/9 · 9/9 declared |
| 5 | higgs-audio-v3 | **51.8** | 51.0 – 52.8 | 47/47 · 46/46 declared |
| 6 | moss-tts† | **50.6** | 49.9 – 51.1 | 0/19 · 19/19 declared |
| 7 | qwen3-1.7b◇ | **50.0** | 48.1 – 50.3 | 10/10 · 10/10 declared |
| 8 | zonos2_accurate† | **50.0** | anchor | 0/48 · 47/47 declared |
| 9 | qwen3-0.6b◇ | **50.0** | 48.6 – 50.4 | 10/10 · 10/10 declared |
| 10 | omnivoice-reftext | **49.9** | 48.1 – 50.1 | 48/48 · 48/48 declared |
| 11 | zonos3-mini_embedding◇ | **49.2** | 48.5 – 51.9 | 48/48 · 47/47 declared |
| 12 | fish-s2-pro | **48.8** | 48.3 – 50.2 | 45/45 · 47/47 declared |
| 13 | voxcpm2† | **48.5** | 46.8 – 49.4 | 0/28 · 27/27 declared |
| 14 | voxtral‡ | **48.0** | 44.2 – 49.0 | 0/9 · 9/9 declared |
| 15 | zonos3-mini_reference† | **47.1** | 45.4 – 48.2 | 48/48 · 47/47 declared |

### Capability index, all languages

The same capability fit over every scored language, including the ones a system was never built for: it rewards breadth as well as quality. Same anchors and interval.

| # | System | Index | 90% CI | Languages (Clean · ITW) |
|--:|---|--:|---|---|
| 1 | real speech | **100.0** | anchor | 48/48 · 48/48 |
| 2 | omnivoice-native | **68.1** | 64.1 – 70.1 | 48/48 · 48/48 |
| 4 | omnivoice-reftext | **55.7** | 52.4 – 57.9 | 48/48 · 48/48 |
| 5 | higgs-audio-v3 | **53.9** | 53.1 – 56.5 | 48/48 · 48/48 |
| 6 | zonos3-mini_embedding◇ | **53.4** | 52.8 – 58.5 | 48/48 · 48/48 |
| 7 | fish-s2-pro | **51.8** | 50.7 – 53.6 | 48/48 · 48/48 |
| 8 | zonos3-mini_reference† | **51.3** | 49.5 – 51.9 | 48/48 · 48/48 |
| 9 | zonos2_accurate† | **50.0** | anchor | 0/48 · 48/48 |
| 10 | kokoro‡ | **46.3** | 40.7 – 50.7 | families only (24 items) |
| 11 | moss-tts† | **45.6** | 43.6 – 47.1 | 0/48 · 48/48 |
| 12 | voxcpm2† | **43.7** | 40.7 – 45.9 | 0/48 · 40/48 |
| 13 | qwen3-1.7b◇ | **42.3** | 38.8 – 43.0 | 48/48 · 48/48 |
| 14 | qwen3-0.6b◇ | **39.0** | 35.1 – 39.8 | 48/48 · 48/48 |
| 15 | cosyvoice3 | **33.2** | 27.1 – 33.7 | 0/48 · 48/48 |
| 16 | voxtral‡ | **-29.1** | -41.3 – -15.5 | 0/48 · 48/48 |

### Clean (FLEURS-R)

![WER vs prosody, Clean (FLEURS-R)](assets/plots/tradeoff_clean.png)

**Real-speech reference**

| System | WER_CLIP | Tail >50% | SPK (prompt) | SOTA-MOS | Rhythm pace ×ceil | Rhythm pause ×ceil | Pitch range ×ceil | MPM span (Clean only) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| gt (clean) | 11.39 | 2.0 | — | 2.94 | — | — | — | -0.01 |

**with-transcript clones**

| System | WER_CLIP | Tail >50% | SPK (prompt) | SOTA-MOS | Rhythm pace ×ceil | Rhythm pause ×ceil | Pitch range ×ceil | MPM span (Clean only) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| fish-s2-pro | 14.93 | 5.2 | 78.4 | 2.98 | — | — | — | 0.16 |
| higgs-audio-v3 | 12.02 | 2.6 | 75.7 | 2.96 | 2.64 | 2.36 | 3.80 | 0.03 |
| omnivoice-native | 8.96 | 2.2 | 85.2 | 3.16 | 3.44 | 3.55 | 1.53 | 0.04 |
| omnivoice-reftext | 9.92 | 2.5 | 84.7 | 3.21 | 10.60 | 8.26 | 2.07 | 0.16 |

**no-transcript clones †**

| System | WER_CLIP | Tail >50% | SPK (prompt) | SOTA-MOS | Rhythm pace ×ceil | Rhythm pause ×ceil | Pitch range ×ceil | MPM span (Clean only) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| zonos3-mini_reference† | 10.89 | 3.0 | 73.4 | 2.93 | — | — | — | 0.24 |

**x-vector-only clones ◇**

| System | WER_CLIP | Tail >50% | SPK (prompt) | SOTA-MOS | Rhythm pace ×ceil | Rhythm pause ×ceil | Pitch range ×ceil | MPM span (Clean only) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| qwen3-0.6b◇ | 38.25 | 33.9 | 65.0 | 3.36 | — | — | — | 0.18 |
| qwen3-1.7b◇ | 31.12 | 23.6 | 65.8 | 3.28 | — | — | — | 0.27 |
| zonos3-mini_embedding◇ | 11.57 | 3.3 | 81.3 | 2.98 | 2.70 | 2.15 | — | 0.21 |

**Partial coverage — not comparable**

Missing WER for at least one basket language; no macro value is shown.

| System | Langs with WER | Missing |
|---|--:|---|

† = no-transcript clone (audio-only) · ◇ = x-vector-only clone · ‡ = preset voice (not cloning the prompt) · unmarked = ref transcript given. See §1b.

### ITW (YODAS3, in the wild)

Speaker similarity is scored against a held-out recording of the same speaker (**SPK held-out**); **SPK prompt** is similarity to the prompt, and the **copy gap** is their difference — a large gap means the system reproduces the prompt's channel rather than the speaker. **Dur**, **Pause Δ** and **Pitch-range |log2|** are per-utterance paired medians against the real recording (lower is better).

![WER vs prosody, ITW (YODAS3, in the wild)](assets/plots/tradeoff_in-the-wild.png)

**Real-speech reference**

| System | WER_CLIP | Tail >50% | SPK held-out | SPK prompt | Copy gap (prompt − held-out) | SOTA-MOS | Rhythm pace ×ceil | Rhythm pause ×ceil | Pitch range ×ceil | Dur \|log2\| | Pause Δ | Pitch-range \|log2\| |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| gt (in-the-wild) | 20.16 | 4.4 | 88.4 | 88.4 | 0.0 | 2.64 | — | — | — | — | — | — |

**with-transcript clones**

| System | WER_CLIP | Tail >50% | SPK held-out | SPK prompt | Copy gap (prompt − held-out) | SOTA-MOS | Rhythm pace ×ceil | Rhythm pause ×ceil | Pitch range ×ceil | Dur \|log2\| | Pause Δ | Pitch-range \|log2\| |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cosyvoice3 | 70.52 | 71.8 | 63.7 | 69.1 | 5.4 | 2.81 | — | — | — | — | 2.32 | 0.42 |
| fish-s2-pro | 23.34 | 11.5 | 67.9 | 71.7 | 3.7 | 2.72 | — | — | — | — | 1.36 | 0.52 |
| higgs-audio-v3 | 24.79 | 10.5 | 69.7 | 72.7 | 3.0 | 2.68 | — | — | — | — | 1.25 | 0.31 |
| omnivoice-native | 14.01 | 2.6 | 73.3 | 77.4 | 4.1 | 2.84 | — | — | — | — | 1.40 | 0.32 |
| omnivoice-reftext | 17.84 | 5.8 | 73.5 | 78.0 | 4.5 | 2.89 | — | — | — | — | 1.41 | 0.33 |

**no-transcript clones †**

| System | WER_CLIP | Tail >50% | SPK held-out | SPK prompt | Copy gap (prompt − held-out) | SOTA-MOS | Rhythm pace ×ceil | Rhythm pause ×ceil | Pitch range ×ceil | Dur \|log2\| | Pause Δ | Pitch-range \|log2\| |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| moss-tts† | 38.06 | 29.7 | 69.0 | 73.4 | 4.4 | 2.99 | — | — | — | — | 5.46 | 0.39 |
| zonos2_accurate† | 22.84 | 14.3 | 55.1 | 57.2 | 2.1 | 2.75 | — | — | — | — | 1.77 | 0.36 |
| zonos3-mini_reference† | 19.92 | 10.1 | 59.4 | 62.2 | 2.8 | 2.67 | — | — | — | — | 2.70 | 0.57 |

**x-vector-only clones ◇**

| System | WER_CLIP | Tail >50% | SPK held-out | SPK prompt | Copy gap (prompt − held-out) | SOTA-MOS | Rhythm pace ×ceil | Rhythm pause ×ceil | Pitch range ×ceil | Dur \|log2\| | Pause Δ | Pitch-range \|log2\| |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| qwen3-0.6b◇ | 47.66 | 43.8 | 53.6 | 56.8 | 3.2 | 2.98 | — | — | — | — | 2.36 | 0.35 |
| qwen3-1.7b◇ | 42.87 | 36.3 | 54.1 | 57.4 | 3.3 | 2.81 | — | — | — | — | 1.94 | 0.37 |
| zonos3-mini_embedding◇ | 20.03 | 10.1 | 71.1 | 76.1 | 5.0 | 2.73 | — | — | — | — | 1.80 | 0.50 |

**preset voices ‡ (not cloning the prompt)**

| System | WER_CLIP | Tail >50% | SPK held-out | SPK prompt | Copy gap (prompt − held-out) | SOTA-MOS | Rhythm pace ×ceil | Rhythm pause ×ceil | Pitch range ×ceil | Dur \|log2\| | Pause Δ | Pitch-range \|log2\| |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| voxtral‡ | 65.46 | 66.5 | 9.5 | 9.4 | -0.1 | 3.07 | — | — | — | — | 13.38 | 0.63 |

**Partial coverage — not comparable**

Missing WER for at least one basket language; no macro value is shown.

| System | Langs with WER | Missing |
|---|--:|---|
| voxcpm2† | 40/48 | `bn`, `gu`, `kn`, `ml`, `pa`, `si`, `ta`, `te` |

† = no-transcript clone (audio-only) · ◇ = x-vector-only clone · ‡ = preset voice (not cloning the prompt) · unmarked = ref transcript given. See §1b.

MPM span is reported for the Clean set only: its anchors collapse on in-the-wild audio (`docs/mpm_itw_limits.md`).

## 1. Coverage matrix

| Model | clean | in-the-wild |
|---|:-:|:-:|
| `fish-s2-pro` | ✓ | ✓ |
| `higgs-audio-v3` | ✓ | ✓ |
| `omnivoice-reftext` | ✓ | ✓ |
| `qwen3-0.6b` | ✓ | ✓ |
| `qwen3-1.7b` | ✓ | ✓ |
| `voxcpm2` | — | ✓ |
| `voxtral` | — | ✓ |
| `codec:opus-dual-15hz` | — | — |
| `codec:qwen3-12hz` | — | — |
| `cosyvoice3` | — | ✓ |
| `moss-tts` | — | ✓ |
| `omnivoice-native` | ✓ | ✓ |
| `zonos2_accurate` | — | ✓ |
| `zonos3-mini_embedding` | ✓ | ✓ |
| `zonos3-mini_reference` | ✓ | ✓ |
| `gt (clean)` | ✓ | — |
| `gt (in-the-wild)` | — | ✓ |

## 1b. Conditioning

The systems below are NOT all run under the same conditioning — what each one
is given alongside the target text is a harness policy that differs per
system (see `scripts/results_doc/rd_common.py:CONDITIONS` for the code
provenance). WER is strongly sensitive to it: the vLLM-Omni port of OmniVoice
scores 34.2 avg WER without the reference transcript vs 3.2 with it, on the same
weights (an earlier sweep, not the rows below). Rows in
the ranking tables carry the class markers († ◇ ‡) so classes are never
compared undisclosed.

| Model | ref transcript? | cloning class | sampling/config |
|---|:-:|---|---|
| `fish-s2-pro` | yes | with-transcript clone | ref_text kept (server rejects no-ref-text); no seed sent, server defaults (T 0.8 top-k 30 top-p 0.9). The deploy config's default seed 42 reaches only the semantic-token sampler and does not fix the audio: the same 12 clips generated twice share no waveform (correlation 0.00). Clean was served at 32 concurrent sequences, in-the-wild at the shipped 4 (same WER, similarity and MOS on 240 matched clips) |
| `higgs-audio-v3` | yes | with-transcript clone | ref_text kept (upstream prescribes ref_audio + ref_text); unseeded server defaults |
| `omnivoice-reftext` | yes | with-transcript clone | vLLM-Omni port, ref_text kept; unseeded server defaults. Not upstream's conditioning: the language tag is the request string ('English' for every language outside a 12-name table, 'Chinese' for Cantonese; upstream uses its language ID), clip length is set from the text alone at a fixed rate per character (upstream paces it on the reference), no silence handling of the reference or the output; float32; the 16 kHz reference is upsampled with torchaudio's default filter (upstream: librosa), which alone accounts for +1.2 speaker similarity and +0.05 SOTA-MOS against the native recipe on Clean hu (300 matched clips). Cantonese is the outlier: 26.7% WER against 10.9% for the native recipe on the same 300 clips (about 4 points from the clip-length rule, none from the tag, the rest not isolated) |
| `qwen3-0.6b◇` | no | x-vector-only clone ◇ | --no-ref-text --x-vector-only → x_vector_only_mode=True; unseeded server defaults |
| `qwen3-1.7b◇` | no | x-vector-only clone ◇ | --no-ref-text --x-vector-only → x_vector_only_mode=True; unseeded server defaults |
| `voxcpm2†` | no | no-transcript clone † | --no-ref-text (reftext_policy); unseeded server defaults |
| `voxtral‡` | n/a | preset voice ‡ | preset mode (task_type=CustomVoice); unseeded server defaults |
| `cosyvoice3` | yes | with-transcript clone | native upstream; prompt wav + transcript (endofprompt-terminated system prompt; ja→katakana) |
| `moss-tts†` | no | no-transcript clone † | audio-only clone (generate_moss_tts.py, no transcript); temp 0.9 reference-app sampling |
| `omnivoice-native` | yes | with-transcript clone | native upstream (omnivoice==0.1.4, generate_omnivoice.py), as omnivoice-infer-batch: prompt wav + transcript, upstream language ID, float16, length-sorted batches of up to 1000 s; upstream defaults (32 steps, guidance 2.0, reference and output silence handling, reference resampled with librosa); unseeded |
| `zonos2_accurate†` | no | no-transcript clone † | audio-only clone; accurate_mode=true, which is also the server default: the reading-family sets (filed under `zonos2` until 2026-12-07) leave the field unset; seed 0, temp 1.15 vendor sampling |
| `zonos3-mini_embedding◇` | no | x-vector-only clone ◇ | minisgl server, ownmect_s2 speaker embedding only (speaker_mode=embedding), no transcript; checkpoint and sampling as zonos3-mini_reference |
| `zonos3-mini_reference†` | no | no-transcript clone † | round-2 GRPO checkpoint (ZONOS3 Mini release checkpoint); minisgl server, raw reference prefix (speaker_mode=reference), no transcript; seed 0, T 0.75 top-k 80 top-p 0.69, rep 96×2.4, CFG 1, 0.2 s silence prefill, server TN for en zh de es fr it pt ja ko |

Seeding: `zonos2_*` and `zonos3-mini_*` runs are fixed-seed (0); `elevenlabs_*` requests send
seed 0 (provider best-effort); vLLM-Omni-served systems and the other hosted APIs pass no
seed (unseeded server-default sampling); native recipes note their sampling defaults above.

## 2. Clean WER_CLIP % (48 languages)

|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ar | 6.90 | 11.19 | 6.47 | 21.14 | 16.73 | 7.08 | — | 12.76 | 9.99 | 9.85 |
| bg | 12.90 | 12.05 | 7.98 | 32.02 | 28.01 | 7.73 | — | 9.72 | 9.04 | 13.89 |
| bn | 50.90 | 38.91 | 42.26 | 84.46 | 85.44 | 56.42 | — | 54.14 | 56.70 | 37.20 |
| ca | 6.19 | 7.34 | 3.83 | 10.14 | 10.38 | 4.32 | — | 5.70 | 4.68 | 5.16 |
| cs | 12.48 | 12.38 | 10.54 | 61.02 | 45.81 | 6.53 | — | 9.23 | 8.57 | 13.32 |
| da | 12.86 | 12.19 | 8.47 | 32.16 | 27.46 | 7.12 | — | 10.04 | 11.29 | 14.35 |
| de | 3.06 | 5.35 | 3.22 | 3.59 | 2.65 | 3.07 | — | 3.55 | 3.80 | 4.51 |
| el | 19.59 | 14.21 | 8.35 | 78.47 | 60.72 | 8.55 | — | 10.98 | 9.68 | 13.81 |
| en | 2.26 | 5.77 | 2.52 | 2.32 | 2.01 | 2.17 | 1.84 | 2.41 | 2.25 | 5.02 |
| es | 2.11 | 3.33 | 2.07 | 2.19 | 1.79 | 2.26 | — | 2.13 | 1.98 | 2.80 |
| et | 15.78 | 12.26 | 10.06 | 70.81 | 60.86 | 8.12 | — | 14.16 | 15.23 | 8.21 |
| fa | 30.65 | 29.11 | 22.02 | 43.05 | 42.08 | 21.30 | — | 27.57 | 26.21 | 27.81 |
| fi | 12.42 | 13.10 | 8.16 | 66.20 | 50.63 | 7.41 | — | 10.32 | 10.63 | 8.82 |
| fil | 16.67 | 10.74 | 11.28 | 31.84 | 19.75 | 7.95 | — | 11.11 | 9.63 | 12.44 |
| fr | 3.08 | 4.78 | 2.85 | 3.37 | 2.86 | 2.97 | — | 3.49 | 4.01 | 5.72 |
| he | 56.12 | 21.86 | 33.60 | 87.20 | 88.31 | 32.52 | — | 15.09 | 13.24 | 28.09 |
| hi | 12.79 | 14.66 | 12.57 | 22.23 | 15.77 | 10.67 | — | 12.53 | 12.12 | 15.46 |
| hr | 11.96 | 12.52 | 7.40 | 46.91 | 25.77 | 6.07 | — | 10.31 | 9.40 | 16.25 |
| hu | 11.54 | 15.30 | 8.98 | 66.18 | 51.85 | 8.49 | — | 11.13 | 11.21 | 15.74 |
| id | 9.13 | 6.83 | 8.36 | 19.82 | 6.97 | 7.15 | — | 4.62 | 4.68 | 7.38 |
| it | 2.37 | 4.46 | 2.65 | 2.81 | 2.03 | 2.17 | — | 2.42 | 2.10 | 2.33 |
| ja | 3.21 | 5.15 | 3.16 | 5.14 | 3.76 | 3.09 | — | 3.71 | 4.01 | 4.43 |
| ko | 3.66 | 6.34 | 3.51 | 3.39 | 3.20 | 3.29 | — | 5.00 | 5.27 | 2.98 |
| lt | 48.85 | 13.04 | 12.17 | 65.61 | 52.66 | 7.44 | — | 19.73 | 19.26 | 11.71 |
| lv | 20.51 | 7.98 | 8.63 | 74.40 | 60.95 | 4.82 | — | 15.81 | 13.72 | 8.40 |
| mk | 20.92 | 19.34 | 13.25 | 41.39 | 36.17 | 11.92 | — | 16.11 | 16.39 | 15.52 |
| mr | 36.09 | 27.65 | 25.49 | 47.70 | 45.55 | 30.25 | — | 34.14 | 31.86 | 25.52 |
| ms | 8.86 | 8.31 | 9.94 | 19.31 | 7.77 | 6.90 | — | 6.63 | 6.03 | 9.46 |
| nb | 9.97 | 11.91 | 7.08 | 32.21 | 23.07 | 6.59 | — | 9.65 | 9.58 | 8.74 |
| nl | 5.38 | 8.38 | 3.96 | 17.14 | 12.37 | 4.53 | — | 5.05 | 4.87 | 6.05 |
| pl | 5.20 | 6.27 | 3.41 | 67.01 | 53.55 | 2.91 | — | 3.74 | 3.90 | 5.65 |
| pt | 2.75 | 4.31 | 4.01 | 3.39 | 2.54 | 2.43 | — | 2.59 | 2.43 | 3.50 |
| ro | 19.95 | 7.33 | 5.21 | 37.11 | 27.29 | 4.76 | — | 7.26 | 6.36 | 10.32 |
| ru | 4.89 | 6.72 | 4.83 | 5.67 | 4.59 | 4.58 | — | 5.61 | 5.39 | 4.95 |
| sk | 11.50 | 13.70 | 8.86 | 56.03 | 36.89 | 8.02 | — | 11.17 | 9.98 | 10.16 |
| sl | 7.86 | 8.44 | 4.38 | 54.46 | 25.65 | 4.24 | — | 8.58 | 7.99 | 9.60 |
| sr | 18.17 | 11.63 | 9.61 | 48.65 | 37.45 | 6.48 | — | 11.31 | 12.20 | 13.42 |
| sv | 6.26 | 8.20 | 10.01 | 28.08 | 18.75 | 5.03 | — | 7.53 | 6.87 | 8.54 |
| sw | 12.98 | 8.22 | 6.18 | 29.71 | 12.68 | 6.30 | — | 8.13 | 8.60 | 8.86 |
| ta | 27.10 | 28.61 | 19.70 | 99.63 | 99.83 | 19.43 | — | 26.23 | 23.37 | 27.97 |
| te | 34.92 | 26.70 | 21.84 | 100.00 | 99.82 | 20.58 | — | 25.65 | 25.90 | 25.48 |
| th | 9.61 | 6.80 | 5.85 | 6.61 | 7.28 | 5.63 | — | 7.70 | 7.11 | 6.25 |
| tr | 6.77 | 8.40 | 6.81 | 60.53 | 43.33 | 6.62 | — | 6.51 | 7.30 | 6.02 |
| uk | 11.87 | 6.90 | 5.74 | 22.32 | 14.07 | 4.34 | — | 6.95 | 6.31 | 7.68 |
| ur | 20.34 | 18.17 | 13.56 | 44.95 | 40.91 | 12.87 | — | 19.02 | 19.20 | 22.66 |
| vi | 27.23 | 6.34 | 3.42 | 64.03 | 65.82 | 2.91 | — | 4.53 | 4.84 | 6.65 |
| yue | 16.05 | 17.17 | 28.28 | 10.19 | 6.71 | 11.02 | — | 29.59 | 13.55 | 4.64 |
| zh | 3.91 | 6.38 | 3.41 | 3.64 | 3.05 | 3.04 | — | 4.12 | 4.09 | 3.27 |
| **avg** | **14.93** | **12.02** | **9.92** | **38.25** | **31.12** | **8.96** | partial (1/48) | **11.57** | **10.89** | **11.39** |

The avg row is shown only for systems that cover all 48 languages;
others read `partial (n/48)` and are not comparable to full-coverage averages.
The `gt (clean)` column is real speech scored by the same ASR — the
achievable WER floor. Its WER is every FLEURS-R dev+test recording (3-20 s,
`results/gt_clean_heldout`), not the prompt clips: those are partly FLEURS train,
which one of the ASR models has memorised (it lowered English human WER from 5.0 to 3.0).
The column's other metrics (MOS, prosody) still come from the prompt clips.
zh/ja/ko/th/yue are char-tokenized, so their "WER" is a
CER and the `avg` column mixes WER and CER units.

† = no-transcript clone (audio-only) · ◇ = x-vector-only clone · ‡ = preset voice (not cloning the prompt) · unmarked = ref transcript given. See §1b.

### Clean WER_L50 % (mean of utts with WER < 50%, ignores catastrophic tail)

Caveat: when *every* utterance of a leaf is ≥50% WER, `utils/average_wer.py`
falls back to reporting L50 over the full set — so a cell can exceed 50 for a
model that collapsed on that language. The catastrophic tail itself is the
**Tail >50%** column of §0.

|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ar | 6.56 | 10.78 | 6.06 | 19.27 | 14.03 | 6.75 | — | 11.69 | 8.93 | 9.71 |
| bg | 12.46 | 11.37 | 7.47 | 27.68 | 25.04 | 7.27 | — | 9.22 | 8.47 | 13.57 |
| bn | 26.16 | 21.34 | 22.86 | 40.38 | 45.57 | 24.50 | — | 27.09 | 28.57 | 25.69 |
| ca | 6.06 | 7.15 | 3.80 | 9.58 | 9.94 | 4.32 | — | 5.47 | 4.61 | 5.04 |
| cs | 12.18 | 11.18 | 9.34 | 39.47 | 35.32 | 6.46 | — | 8.98 | 8.12 | 12.56 |
| da | 12.00 | 10.05 | 8.09 | 26.83 | 24.41 | 6.94 | — | 9.37 | 10.36 | 13.65 |
| de | 2.97 | 4.64 | 2.93 | 2.95 | 2.62 | 3.04 | — | 3.45 | 3.52 | 4.51 |
| el | 17.45 | 13.15 | 8.09 | 40.19 | 39.32 | 8.42 | — | 10.49 | 9.05 | 12.80 |
| en | 2.26 | 5.24 | 2.21 | 2.20 | 2.01 | 2.12 | 1.70 | 2.41 | 2.18 | 5.02 |
| es | 2.07 | 3.08 | 2.07 | 1.97 | 1.74 | 2.20 | — | 2.04 | 1.86 | 2.80 |
| et | 14.23 | 11.51 | 9.07 | 42.47 | 41.63 | 7.71 | — | 12.49 | 13.44 | 8.16 |
| fa | 26.87 | 25.92 | 20.54 | 32.71 | 32.59 | 19.86 | — | 24.89 | 23.60 | 24.66 |
| fi | 11.60 | 11.89 | 7.62 | 39.02 | 34.14 | 7.10 | — | 9.37 | 8.97 | 8.63 |
| fil | 16.07 | 10.29 | 11.10 | 29.25 | 19.52 | 7.89 | — | 10.44 | 9.31 | 12.28 |
| fr | 3.05 | 4.42 | 2.82 | 3.10 | 2.83 | 2.94 | — | 3.27 | 3.25 | 5.67 |
| he | 39.10 | 19.71 | 27.91 | 48.55 | 43.20 | 26.66 | — | 13.79 | 12.14 | 20.23 |
| hi | 12.38 | 13.75 | 12.05 | 15.31 | 11.86 | 10.40 | — | 11.71 | 10.98 | 13.26 |
| hr | 11.43 | 11.66 | 7.28 | 35.25 | 23.72 | 6.07 | — | 9.59 | 9.08 | 15.73 |
| hu | 10.97 | 14.24 | 8.58 | 41.49 | 37.83 | 8.27 | — | 10.38 | 10.12 | 14.80 |
| id | 8.63 | 6.02 | 7.10 | 16.93 | 6.66 | 6.31 | — | 4.45 | 4.55 | 7.06 |
| it | 2.34 | 3.87 | 2.13 | 2.56 | 1.97 | 2.17 | — | 2.39 | 2.07 | 2.27 |
| ja | 3.12 | 4.92 | 3.16 | 4.97 | 3.46 | 3.05 | — | 3.46 | 3.89 | 4.43 |
| ko | 3.49 | 5.71 | 3.32 | 3.35 | 3.15 | 3.06 | — | 4.81 | 4.46 | 2.89 |
| lt | 33.56 | 12.35 | 9.87 | 42.91 | 34.53 | 7.29 | — | 16.27 | 15.61 | 11.17 |
| lv | 18.20 | 7.79 | 8.05 | 44.63 | 40.19 | 4.73 | — | 13.29 | 11.94 | 8.40 |
| mk | 19.83 | 18.26 | 12.89 | 33.45 | 30.77 | 11.80 | — | 15.32 | 15.58 | 15.03 |
| mr | 29.25 | 20.53 | 20.30 | 34.02 | 33.37 | 22.28 | — | 25.33 | 24.19 | 20.28 |
| ms | 8.29 | 7.62 | 6.87 | 16.64 | 7.38 | 6.64 | — | 6.40 | 5.61 | 9.23 |
| nb | 9.52 | 9.97 | 6.65 | 26.28 | 20.82 | 6.30 | — | 9.29 | 8.88 | 8.47 |
| nl | 5.28 | 7.22 | 3.82 | 15.95 | 11.68 | 4.41 | — | 4.70 | 4.64 | 6.05 |
| pl | 5.15 | 5.66 | 3.22 | 38.46 | 35.90 | 2.88 | — | 3.64 | 3.56 | 5.33 |
| pt | 2.61 | 3.05 | 3.01 | 2.91 | 2.48 | 2.32 | — | 2.52 | 2.36 | 3.46 |
| ro | 19.00 | 6.80 | 5.15 | 30.07 | 25.04 | 4.71 | — | 7.08 | 6.08 | 9.93 |
| ru | 4.89 | 6.43 | 4.69 | 5.54 | 4.45 | 4.58 | — | 5.44 | 5.02 | 4.91 |
| sk | 11.20 | 12.97 | 8.56 | 37.33 | 31.12 | 7.79 | — | 10.57 | 9.51 | 9.67 |
| sl | 7.54 | 7.70 | 4.38 | 34.53 | 22.82 | 4.12 | — | 8.15 | 7.22 | 9.49 |
| sr | 17.48 | 10.93 | 9.32 | 36.57 | 31.46 | 6.38 | — | 10.81 | 11.66 | 13.12 |
| sv | 6.18 | 6.74 | 6.31 | 22.90 | 16.76 | 4.84 | — | 7.08 | 6.33 | 8.50 |
| sw | 12.82 | 7.39 | 5.99 | 23.69 | 11.61 | 4.79 | — | 7.60 | 7.47 | 8.64 |
| ta | 23.60 | 22.93 | 17.23 | 135.84 | 185.24 | 16.67 | — | 21.45 | 19.32 | 23.39 |
| te | 27.96 | 21.52 | 18.53 | 129.91 | 262.81 | 18.02 | — | 19.95 | 20.67 | 21.80 |
| th | 9.29 | 6.08 | 5.66 | 4.17 | 5.89 | 5.43 | — | 7.27 | 6.57 | 5.99 |
| tr | 6.51 | 7.49 | 6.54 | 37.68 | 31.68 | 6.29 | — | 5.93 | 5.82 | 5.97 |
| uk | 11.64 | 6.73 | 5.61 | 20.43 | 13.29 | 4.22 | — | 6.57 | 6.09 | 7.62 |
| ur | 19.21 | 17.33 | 13.22 | 35.22 | 33.92 | 12.62 | — | 15.94 | 15.55 | 22.20 |
| vi | 20.83 | 5.75 | 3.23 | 15.28 | 13.64 | 2.84 | — | 4.26 | 3.99 | 6.51 |
| yue | 12.98 | 14.43 | 12.15 | 9.24 | 5.34 | 10.02 | — | 23.39 | 8.68 | 4.64 |
| zh | 3.80 | 6.03 | 3.29 | 3.22 | 2.89 | 2.96 | — | 3.94 | 3.54 | 3.20 |

## 3. Clean speaker similarity (×100, higher better)

|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ar | 82.0 | 79.2 | 82.1 | 74.7 | 73.3 | 85.8 | — | 83.1 | 74.3 | — |
| bg | 75.1 | 73.5 | 83.2 | 63.3 | 63.7 | 83.2 | — | 78.4 | 69.1 | — |
| bn | 81.7 | 74.6 | 88.9 | 66.3 | 63.4 | 89.2 | — | 83.1 | 74.2 | — |
| ca | 76.1 | 73.1 | 82.9 | 66.2 | 62.6 | 83.6 | — | 79.9 | 71.1 | — |
| cs | 76.4 | 75.7 | 83.7 | 59.6 | 64.8 | 82.7 | — | 79.8 | 72.2 | — |
| da | 75.6 | 73.6 | 83.3 | 63.0 | 63.7 | 83.4 | — | 79.2 | 70.5 | — |
| de | 77.3 | 73.8 | 84.0 | 69.8 | 68.0 | 84.4 | — | 79.4 | 71.3 | — |
| el | 74.5 | 74.5 | 83.5 | 64.5 | 63.6 | 82.8 | — | 78.9 | 70.1 | — |
| en | 74.9 | 69.4 | 82.2 | 66.6 | 65.4 | 83.7 | 73.4 | 79.6 | 69.0 | — |
| es | 80.2 | 76.8 | 84.1 | 69.9 | 66.3 | 85.7 | — | 82.3 | 74.9 | — |
| et | 77.0 | 71.5 | 82.5 | 62.4 | 66.2 | 83.2 | — | 80.0 | 73.2 | — |
| fa | 84.5 | 82.0 | 89.6 | 65.1 | 64.3 | 89.4 | — | 85.7 | 80.9 | — |
| fi | 78.0 | 77.0 | 85.3 | 56.3 | 61.0 | 84.9 | — | 82.3 | 74.0 | — |
| fil | 82.3 | 81.5 | 86.9 | 59.3 | 65.5 | 87.0 | — | 84.2 | 79.2 | — |
| fr | 75.1 | 72.1 | 81.8 | 70.3 | 68.2 | 82.9 | — | 79.5 | 69.7 | — |
| he | 75.9 | 73.7 | 83.2 | 66.0 | 65.8 | 83.3 | — | 79.0 | 70.3 | — |
| hi | 81.6 | 78.5 | 87.0 | 73.9 | 73.8 | 87.4 | — | 83.7 | 77.0 | — |
| hr | 77.4 | 75.7 | 83.2 | 61.2 | 65.7 | 84.2 | — | 78.2 | 69.6 | — |
| hu | 76.7 | 74.6 | 82.9 | 60.8 | 66.7 | 81.7 | — | 79.6 | 71.0 | — |
| id | 78.8 | 79.8 | 85.9 | 56.7 | 64.6 | 87.5 | — | 83.3 | 77.1 | — |
| it | 77.8 | 75.6 | 84.9 | 73.3 | 72.3 | 85.3 | — | 79.4 | 71.9 | — |
| ja | 84.1 | 80.7 | 87.5 | 79.6 | 78.3 | 87.7 | — | 85.6 | 78.5 | — |
| ko | 80.4 | 78.3 | 86.1 | 74.6 | 73.8 | 85.7 | — | 83.4 | 75.4 | — |
| lt | 73.5 | 67.5 | 82.2 | 56.7 | 63.2 | 82.3 | — | 78.2 | 69.2 | — |
| lv | 75.7 | 67.5 | 82.9 | 62.8 | 67.7 | 82.9 | — | 76.9 | 69.9 | — |
| mk | 75.7 | 74.5 | 84.2 | 61.6 | 61.2 | 84.4 | — | 78.8 | 69.7 | — |
| mr | 82.2 | 72.8 | 87.8 | 75.0 | 71.0 | 88.0 | — | 85.1 | 77.5 | — |
| ms | 79.9 | 78.6 | 85.7 | 60.1 | 67.6 | 87.0 | — | 84.1 | 76.9 | — |
| nb | 77.0 | 73.8 | 81.5 | 54.9 | 55.7 | 82.5 | — | 78.8 | 70.2 | — |
| nl | 76.1 | 72.3 | 82.5 | 60.2 | 59.7 | 82.4 | — | 79.4 | 70.1 | — |
| pl | 77.6 | 75.2 | 84.5 | 60.1 | 64.8 | 84.4 | — | 80.1 | 72.6 | — |
| pt | 79.7 | 79.7 | 86.6 | 73.0 | 66.2 | 88.1 | — | 81.8 | 76.4 | — |
| ro | 76.5 | 75.9 | 84.8 | 58.9 | 65.3 | 83.6 | — | 79.7 | 71.9 | — |
| ru | 78.3 | 78.2 | 85.6 | 74.4 | 71.5 | 86.2 | — | 81.5 | 73.5 | — |
| sk | 76.1 | 74.1 | 84.0 | 60.2 | 66.9 | 83.5 | — | 79.7 | 72.1 | — |
| sl | 76.1 | 68.4 | 83.7 | 63.5 | 69.2 | 81.2 | — | 78.9 | 70.5 | — |
| sr | 77.5 | 76.1 | 83.0 | 62.5 | 64.6 | 84.3 | — | 80.9 | 72.7 | — |
| sv | 79.0 | 76.5 | 83.5 | 61.6 | 63.7 | 85.5 | — | 81.5 | 74.4 | — |
| sw | 82.2 | 81.2 | 87.8 | 63.4 | 69.7 | 89.0 | — | 84.0 | 79.7 | — |
| ta | 79.0 | 69.5 | 86.6 | 60.8 | 44.8 | 84.9 | — | 82.4 | 74.7 | — |
| te | 80.0 | 74.3 | 86.8 | 49.2 | 46.0 | 87.0 | — | 82.8 | 76.9 | — |
| th | 83.2 | 81.5 | 87.2 | 78.4 | 76.6 | 87.2 | — | 84.0 | 77.6 | — |
| tr | 78.8 | 76.3 | 84.1 | 58.1 | 62.2 | 84.1 | — | 81.9 | 74.3 | — |
| uk | 78.8 | 77.8 | 82.9 | 73.3 | 72.5 | 85.5 | — | 81.0 | 73.8 | — |
| ur | 80.4 | 79.7 | 87.9 | 61.3 | 66.2 | 87.9 | — | 81.4 | 74.8 | — |
| vi | 79.2 | 81.4 | 87.3 | 63.6 | 61.3 | 88.3 | — | 84.6 | 76.8 | — |
| yue | 79.5 | 76.8 | 81.6 | 67.1 | 64.9 | 87.3 | — | 83.0 | 67.9 | — |
| zh | 79.8 | 77.9 | 85.6 | 76.9 | 75.4 | 86.1 | — | 83.4 | 74.0 | — |

> Speaker-similarity gaps below ~1 point are embedder-dependent: under the previous ReDimNet2 embedder, a held-out embedder control (vox2-only ReDimNet) preserved the system ordering overall (Kendall tau +0.91...+0.98) but reversed one published pair on `de`; this has not been re-measured for MECT-B2. Read small spk differences as ties -- see docs/controls_2026-08.md.

† = no-transcript clone (audio-only) · ◇ = x-vector-only clone · ‡ = preset voice (not cloning the prompt) · unmarked = ref transcript given. See §1b.

## 4. Clean SOTA-MOS (higher better)

MOS predictor (`sota_mos_mean.txt`). Empty cells = SOTA-MOS not computed for that leaf.

|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ar | 2.96 | 2.93 | 3.11 | 3.36 | 3.23 | 3.09 | — | 2.99 | 2.89 | 2.97 |
| bg | 3.06 | 2.99 | 3.25 | 3.42 | 3.39 | 3.21 | — | 3.02 | 2.98 | 2.92 |
| bn | 2.77 | 2.83 | 3.02 | 3.16 | 2.81 | 3.02 | — | 2.80 | 2.75 | 2.84 |
| ca | 2.93 | 2.91 | 3.17 | 3.32 | 3.28 | 3.13 | — | 2.92 | 2.86 | 2.88 |
| cs | 3.06 | 3.03 | 3.32 | 3.48 | 3.45 | 3.26 | — | 3.06 | 3.03 | 3.01 |
| da | 3.12 | 3.11 | 3.39 | 3.54 | 3.48 | 3.34 | — | 3.13 | 3.12 | 3.08 |
| de | 3.03 | 3.01 | 3.28 | 3.42 | 3.40 | 3.25 | — | 3.03 | 2.99 | 2.95 |
| el | 2.99 | 2.99 | 3.20 | 3.34 | 3.25 | 3.18 | — | 3.01 | 2.94 | 2.95 |
| en | 3.07 | 3.05 | 3.33 | 3.54 | 3.49 | 3.22 | 3.17 | 3.13 | 3.07 | 3.06 |
| es | 2.92 | 2.89 | 3.15 | 3.32 | 3.31 | 3.10 | — | 2.91 | 2.85 | 2.93 |
| et | 2.96 | 2.95 | 3.26 | 3.32 | 3.31 | 3.22 | — | 2.97 | 2.90 | 2.94 |
| fa | 2.86 | 2.88 | 3.10 | 3.24 | 3.16 | 3.04 | — | 2.83 | 2.78 | 2.83 |
| fi | 3.05 | 3.04 | 3.28 | 3.44 | 3.37 | 3.27 | — | 3.00 | 2.99 | 3.00 |
| fil | 2.83 | 2.80 | 2.99 | 3.16 | 3.10 | 2.94 | — | 2.79 | 2.73 | 2.76 |
| fr | 3.09 | 3.06 | 3.29 | 3.51 | 3.49 | 3.25 | — | 3.12 | 3.06 | 3.06 |
| he | 2.96 | 2.97 | 3.18 | 3.38 | 3.14 | 3.17 | — | 2.99 | 2.97 | 2.93 |
| hi | 2.82 | 2.79 | 3.03 | 3.15 | 3.10 | 2.98 | — | 2.82 | 2.77 | 2.77 |
| hr | 3.06 | 3.08 | 3.34 | 3.45 | 3.43 | 3.28 | — | 3.09 | 3.04 | 3.05 |
| hu | 3.01 | 3.01 | 3.27 | 3.45 | 3.39 | 3.24 | — | 3.00 | 2.99 | 3.02 |
| id | 2.91 | 2.85 | 3.09 | 3.32 | 3.27 | 3.06 | — | 2.87 | 2.81 | 2.80 |
| it | 2.99 | 2.95 | 3.19 | 3.36 | 3.34 | 3.15 | — | 2.97 | 2.91 | 2.92 |
| ja | 3.11 | 3.06 | 3.28 | 3.52 | 3.50 | 3.26 | — | 3.13 | 3.05 | 2.98 |
| ko | 2.99 | 2.91 | 3.17 | 3.39 | 3.40 | 3.13 | — | 2.98 | 2.92 | 2.90 |
| lt | 3.07 | 3.03 | 3.29 | 3.38 | 3.36 | 3.23 | — | 3.03 | 2.97 | 3.03 |
| lv | 3.08 | 3.14 | 3.38 | 3.53 | 3.48 | 3.36 | — | 3.10 | 3.08 | 3.12 |
| mk | 3.11 | 3.08 | 3.34 | 3.50 | 3.44 | 3.30 | — | 3.05 | 3.05 | 3.10 |
| mr | 2.72 | 2.79 | 2.93 | 3.12 | 3.04 | 2.91 | — | 2.67 | 2.62 | 2.71 |
| ms | 2.89 | 2.86 | 3.09 | 3.31 | 3.23 | 3.08 | — | 2.86 | 2.80 | 2.83 |
| nb | 2.89 | 2.86 | 3.15 | 3.31 | 3.26 | 3.09 | — | 2.86 | 2.83 | 2.89 |
| nl | 3.07 | 3.01 | 3.31 | 3.46 | 3.41 | 3.27 | — | 3.02 | 2.99 | 3.01 |
| pl | 3.00 | 2.96 | 3.22 | 3.38 | 3.30 | 3.20 | — | 2.98 | 2.95 | 2.92 |
| pt | 2.95 | 2.93 | 3.17 | 3.34 | 3.33 | 3.11 | — | 2.93 | 2.90 | 2.87 |
| ro | 3.09 | 3.10 | 3.35 | 3.49 | 3.45 | 3.30 | — | 3.11 | 3.05 | 3.03 |
| ru | 3.16 | 3.12 | 3.37 | 3.55 | 3.55 | 3.32 | — | 3.17 | 3.11 | 3.08 |
| sk | 3.07 | 3.02 | 3.28 | 3.46 | 3.43 | 3.23 | — | 3.03 | 3.02 | 2.99 |
| sl | 3.05 | 2.97 | 3.26 | 3.37 | 3.35 | 3.21 | — | 3.04 | 2.98 | 3.03 |
| sr | 2.96 | 2.95 | 3.20 | 3.38 | 3.32 | 3.15 | — | 2.93 | 2.89 | 2.89 |
| sv | 3.08 | 3.09 | 3.35 | 3.51 | 3.49 | 3.29 | — | 3.04 | 3.05 | 3.05 |
| sw | 3.02 | 2.91 | 3.22 | 3.37 | 3.39 | 3.12 | — | 3.00 | 2.93 | 2.86 |
| ta | 2.95 | 2.93 | 3.14 | 3.02 | 2.12 | 3.11 | — | 2.93 | 2.85 | 2.89 |
| te | 2.82 | 2.78 | 2.92 | 2.60 | 2.06 | 2.92 | — | 2.77 | 2.72 | 2.71 |
| th | 2.86 | 2.86 | 3.10 | 3.27 | 3.24 | 3.04 | — | 2.90 | 2.81 | 2.89 |
| tr | 2.96 | 2.97 | 3.19 | 3.33 | 3.25 | 3.17 | — | 2.94 | 2.84 | 2.85 |
| uk | 3.04 | 3.05 | 3.30 | 3.46 | 3.41 | 3.25 | — | 3.05 | 3.03 | 3.03 |
| ur | 2.92 | 2.85 | 3.05 | 3.22 | 3.15 | 3.02 | — | 2.87 | 2.80 | 2.82 |
| vi | 2.91 | 2.82 | 3.15 | 3.37 | 3.29 | 3.10 | — | 2.96 | 2.90 | 2.90 |
| yue | 2.93 | 2.96 | 3.22 | 3.49 | 3.45 | 3.11 | — | 3.01 | 2.93 | 2.93 |
| zh | 3.08 | 2.97 | 3.32 | 3.52 | 3.53 | 3.21 | — | 3.10 | 3.04 | 2.97 |

The `gt (clean)` column is real speech: the MOS predictor's anchor, not a
ceiling models must beat — read model cells against it.

† = no-transcript clone (audio-only) · ◇ = x-vector-only clone · ‡ = preset voice (not cloning the prompt) · unmarked = ref transcript given. See §1b.

### Prosody

Prosody is read on four axes; all distances are to real speech, normalised by
the real-speech split-half ceiling (×ceil: 1.0 = as close as two halves of real
speech are to each other).

- **Rhythm** — distance between the generated and real rhythm distributions in
  mHuBERT space, reported as two factors: *pace* (speaking-rate distribution) and
  *pause* (burstiness: pause and stall structure), on the utterances with WER ≤ 20%.
  Method and ceiling: [`docs/rhythm.md`](docs/rhythm.md).
- **Pitch range** — register-normalized: each utterance's F0 contour is expressed
  in semitones around its own median and summarised by its p90−p10 range, so the
  speaker's absolute register drops out and only expressiveness remains; on the
  utterances with WER ≤ 20%. Method: [`docs/pitch_range.md`](docs/pitch_range.md).
- **Characters/s** — 2-Wasserstein distance to the reference speaking-rate
  distribution (explorer speaking-rate view), on the utterances with WER ≤ 20%
  (docs/controls_2026-08.md C7).
- **MPM span: Clean set only — anchors collapse on in-the-wild audio (docs/mpm_itw_limits.md); values >1 are worse than contour-scrambled speech.** 0 = real-speech split-half floor, 1 = contour-scrambled floor.

All four are scored on each file's Silero VAD speech span (16 kHz), so edge
silence, tones and noise do not count as speech (docs/controls_2026-08.md C6, C9).
The rhythm and pitch-range CSVs report the share of utterances kept as `heard_pct`.

On the ITW set the real target recording exists for every item, so prosody is also
measured *paired* per utterance (duration ratio, pause-count difference, pitch-range
ratio against the target): the **Dur**, **Pause Δ** and **Pitch-range |log2|**
columns of §0.

## 5. In-the-wild (YODAS3) multilingual zero-shot (48 languages)

Aggregates are in §0. The `gt (in-the-wild)` row is real in-the-wild speech: its WER
is the ASR floor, its speaker similarity is the prompt scored against the real
target recording (the same-speaker ceiling that **SPK held-out** is read against),
and its SOTA-MOS shows what the MOS predictor gives genuine in-the-wild audio.
zh/ja/ko/th/yue are char-tokenized, so their "WER" is a CER.

### Per-language WER_CLIP

|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| am | 27.86 | 97.69 | 43.22 | 32.25 | 99.87 | 99.74 | 99.95 | 99.91 | 99.79 | 100.00 | 30.01 | 100.00 | — | 71.78 | 76.39 |
| ar | 21.72 | 12.90 | 26.62 | 17.99 | 31.46 | 24.11 | 14.70 | 12.08 | 99.55 | 27.50 | 12.89 | 13.92 | — | 20.17 | 19.02 |
| bg | 18.45 | 14.48 | 21.40 | 12.07 | 36.42 | 29.51 | 42.52 | 84.89 | 50.53 | 22.78 | 9.49 | 11.77 | — | 11.79 | 11.05 |
| bn | 19.19 | 18.69 | 23.71 | 17.02 | 78.37 | 79.40 | — | 97.98 | 99.82 | 100.00 | 16.15 | 46.28 | — | 25.38 | 24.82 |
| cs | 18.36 | 13.15 | 26.21 | 16.36 | 56.21 | 43.47 | 37.24 | 76.05 | 85.85 | 14.94 | 9.64 | 9.61 | — | 11.48 | 11.32 |
| da | 16.78 | 15.92 | 20.58 | 14.76 | 40.96 | 32.99 | 13.98 | 45.34 | 81.17 | 16.58 | 11.20 | 12.30 | — | 13.46 | 14.20 |
| de | 15.22 | 7.96 | 15.94 | 10.70 | 7.17 | 6.89 | 9.50 | 7.19 | 12.03 | 10.38 | 8.31 | 7.33 | — | 7.07 | 7.52 |
| el | 27.73 | 20.41 | 34.21 | 24.33 | 88.59 | 66.30 | 15.54 | 98.72 | 99.78 | 24.65 | 12.40 | 11.11 | — | 13.20 | 13.65 |
| en | 7.91 | 3.50 | 9.02 | 4.62 | 3.07 | 2.78 | 4.11 | 3.03 | 5.91 | 4.44 | 4.25 | 4.47 | 5.63 | 3.56 | 2.74 |
| es | 12.80 | 5.07 | 11.52 | 8.24 | 4.94 | 4.92 | 6.39 | 4.11 | 9.42 | 6.70 | 6.02 | 4.64 | — | 4.83 | 4.42 |
| fa | 41.18 | 36.28 | 43.27 | 31.49 | 48.26 | 50.17 | 43.72 | 83.91 | 99.91 | 36.40 | 29.55 | 33.71 | — | 33.50 | 31.57 |
| fi | 23.57 | 18.11 | 26.08 | 18.66 | 63.88 | 51.08 | 17.15 | 74.56 | 71.12 | 22.10 | 13.83 | 13.84 | — | 15.72 | 15.54 |
| fil | 20.31 | 17.41 | 23.26 | 18.53 | 26.70 | 17.98 | 11.97 | 25.21 | 37.93 | 19.81 | 13.23 | 12.08 | — | 12.54 | 11.94 |
| fr | 14.49 | 9.44 | 15.94 | 12.56 | 8.57 | 8.21 | 10.53 | 8.40 | 14.58 | 11.11 | 9.75 | 8.95 | — | 8.82 | 8.95 |
| gu | 22.00 | 27.31 | 28.53 | 21.58 | 98.85 | 99.63 | — | 98.56 | 99.57 | 99.98 | 17.79 | 26.42 | — | 36.63 | 34.54 |
| he | 20.73 | 41.28 | 26.64 | 38.36 | 86.51 | 90.41 | 13.14 | 94.14 | 99.80 | 81.22 | 31.35 | 11.97 | — | 13.84 | 11.83 |
| hi | 21.95 | 16.41 | 22.92 | 16.81 | 22.27 | 16.91 | 13.00 | 10.47 | 99.92 | 19.95 | 14.61 | 15.36 | — | 15.97 | 16.01 |
| hu | 17.71 | 12.68 | 22.14 | 13.95 | 66.47 | 54.64 | 70.20 | 78.77 | 86.13 | 17.61 | 10.52 | 11.62 | — | 12.59 | 12.65 |
| id | 17.33 | 14.05 | 20.46 | 16.43 | 18.53 | 11.92 | 11.09 | 51.19 | 57.12 | 16.49 | 11.10 | 8.99 | — | 9.45 | 9.91 |
| it | 14.66 | 7.16 | 15.11 | 9.24 | 6.42 | 5.92 | 8.06 | 4.97 | 11.90 | 9.29 | 6.98 | 5.88 | — | 5.66 | 5.59 |
| ja | 10.91 | 6.78 | 13.85 | 10.70 | 9.54 | 6.94 | 8.13 | 96.04 | 19.74 | 14.60 | 7.47 | 8.88 | — | 8.15 | 8.48 |
| kn | 29.72 | 44.60 | 30.11 | 23.37 | 99.86 | 99.93 | — | 99.80 | 99.83 | 100.00 | 20.39 | 62.22 | — | 41.38 | 45.81 |
| ko | 8.91 | 4.11 | 10.91 | 5.20 | 4.06 | 3.82 | 4.56 | 96.23 | 9.98 | 5.48 | 4.45 | 5.72 | — | 6.21 | 5.87 |
| lt | 22.69 | 50.34 | 24.49 | 19.55 | 68.27 | 56.58 | 64.43 | 69.80 | 81.21 | 70.28 | 13.77 | 16.32 | — | 23.85 | 22.85 |
| lv | 17.25 | 23.03 | 15.63 | 12.41 | 72.24 | 61.41 | 72.93 | 74.59 | 87.92 | 32.48 | 9.20 | 10.73 | — | 16.59 | 14.67 |
| ml | 34.51 | 50.72 | 37.30 | 31.57 | 99.95 | 99.96 | — | 100.00 | 99.89 | 100.00 | 27.80 | 85.72 | — | 53.55 | 50.24 |
| mr | 23.28 | 32.10 | 25.29 | 18.82 | 46.44 | 41.68 | 22.47 | 59.38 | 99.68 | 48.55 | 15.21 | 27.95 | — | 27.22 | 26.74 |
| ms | 21.17 | 17.62 | 23.89 | 17.82 | 21.32 | 14.11 | 11.30 | 51.17 | 55.17 | 18.48 | 13.35 | 12.86 | — | 12.88 | 12.20 |
| nb | 17.57 | 14.52 | 22.38 | 14.78 | 38.61 | 30.44 | 14.26 | 45.44 | 70.97 | 15.68 | 10.56 | 12.22 | — | 14.04 | 13.16 |
| ne | 31.70 | 43.64 | 37.91 | 30.96 | 63.58 | 58.01 | 50.24 | 67.56 | 99.88 | 65.63 | 26.14 | 46.94 | — | 38.96 | 43.40 |
| nl | 17.12 | 10.66 | 19.41 | 13.49 | 21.84 | 17.75 | 12.28 | 21.40 | 67.41 | 13.07 | 9.85 | 10.39 | — | 9.66 | 9.77 |
| pa | 21.81 | 36.21 | 38.57 | 42.10 | 99.97 | 99.39 | — | 95.00 | 99.03 | 99.98 | 26.85 | 38.98 | — | 43.08 | 40.78 |
| pl | 14.92 | 8.40 | 16.74 | 10.41 | 67.44 | 59.97 | 8.82 | 81.99 | 91.34 | 10.02 | 6.80 | 6.77 | — | 7.74 | 8.24 |
| pt | 14.67 | 7.51 | 15.44 | 11.35 | 7.97 | 7.17 | 9.20 | 6.69 | 54.81 | 9.95 | 7.75 | 7.33 | — | 7.06 | 6.41 |
| ro | 17.99 | 23.59 | 20.94 | 15.16 | 45.36 | 36.38 | 39.65 | 53.40 | 73.79 | 15.32 | 9.74 | 7.85 | — | 10.85 | 10.03 |
| ru | 18.21 | 10.00 | 17.82 | 13.61 | 9.95 | 8.73 | 11.03 | 94.59 | 15.55 | 13.03 | 9.55 | 9.76 | — | 10.29 | 9.51 |
| si | 39.37 | 99.46 | 99.79 | 38.41 | 99.97 | 99.94 | — | 100.00 | 99.69 | 100.00 | 33.40 | 99.97 | — | 99.67 | 99.46 |
| sk | 18.85 | 13.45 | 21.04 | 13.88 | 47.28 | 36.09 | 35.16 | 67.02 | 80.03 | 18.83 | 10.92 | 11.31 | — | 12.51 | 12.29 |
| sv | 16.48 | 11.14 | 20.53 | 13.04 | 34.46 | 24.51 | 12.87 | 40.83 | 69.04 | 13.53 | 9.82 | 10.10 | — | 11.16 | 10.52 |
| sw | 16.83 | 23.96 | 19.96 | 14.10 | 33.15 | 23.49 | 13.17 | 44.93 | 45.47 | 33.21 | 9.97 | 13.16 | — | 15.78 | 16.09 |
| ta | 34.89 | 32.46 | 39.60 | 29.74 | 99.50 | 99.83 | — | 99.88 | 99.94 | 99.99 | 26.49 | 66.29 | — | 38.09 | 36.25 |
| te | 30.75 | 38.53 | 33.57 | 27.83 | 99.78 | 99.82 | — | 99.73 | 99.85 | 99.97 | 25.53 | 71.69 | — | 32.48 | 33.86 |
| th | 10.16 | 10.68 | 14.31 | 8.65 | 9.08 | 13.50 | 6.21 | 99.86 | 96.45 | 32.14 | 7.70 | 7.32 | — | 10.11 | 10.21 |
| tr | 17.38 | 9.23 | 20.63 | 14.96 | 60.56 | 44.80 | 9.05 | 65.43 | 89.22 | 11.86 | 11.63 | 8.05 | — | 9.29 | 8.84 |
| uk | 16.22 | 16.79 | 21.26 | 13.97 | 28.36 | 19.10 | 21.37 | 90.23 | 85.44 | 22.39 | 9.09 | 10.37 | — | 11.08 | 10.94 |
| uz | 26.17 | 37.25 | 27.66 | 18.50 | 62.81 | 51.69 | 45.99 | 70.63 | 66.15 | 56.37 | 15.84 | 43.91 | — | 26.52 | 29.47 |
| vi | 9.12 | 27.86 | 13.15 | 7.41 | 34.50 | 39.76 | 6.12 | 98.31 | 99.56 | 37.44 | 6.87 | 7.03 | — | 8.07 | 7.88 |
| zh | 9.31 | 5.73 | 10.98 | 8.34 | 8.33 | 5.98 | 6.75 | 92.61 | 6.13 | 6.67 | 7.17 | 6.18 | — | 7.52 | 8.59 |

### Per-language WER_L50

|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| am | 23.54 | 141.11 | 29.43 | 21.01 | 156.76 | 491.60 | 306.43 | 372.21 | 104.58 | 270.12 | 18.91 | 460.63 | — | 39.90 | 38.41 |
| ar | 18.05 | 11.61 | 21.77 | 13.85 | 26.57 | 20.26 | 13.07 | 11.51 | 100.94 | 24.05 | 11.62 | 12.81 | — | 17.05 | 15.85 |
| bg | 16.67 | 13.49 | 17.92 | 11.01 | 31.38 | 26.25 | 33.52 | 38.60 | 35.10 | 20.02 | 9.32 | 11.11 | — | 11.08 | 10.17 |
| bn | 18.77 | 16.75 | 20.73 | 15.18 | 42.43 | 41.88 | — | 50.00 | 101.78 | 441.33 | 14.03 | 33.33 | — | 20.90 | 20.60 |
| cs | 15.69 | 12.43 | 17.52 | 12.88 | 39.01 | 34.34 | 28.98 | 42.32 | 45.65 | 13.31 | 8.88 | 8.91 | — | 10.08 | 10.10 |
| da | 15.69 | 14.26 | 17.25 | 11.96 | 32.00 | 26.68 | 12.43 | 31.89 | 41.26 | 15.32 | 10.57 | 11.09 | — | 12.09 | 11.78 |
| de | 14.53 | 7.22 | 12.65 | 8.91 | 6.64 | 6.51 | 8.75 | 6.91 | 10.64 | 9.30 | 7.87 | 7.03 | — | 6.78 | 6.91 |
| el | 17.53 | 17.67 | 20.43 | 13.00 | 40.81 | 41.20 | 11.84 | 147.56 | 167.32 | 19.84 | 11.10 | 10.22 | — | 11.79 | 11.13 |
| en | 7.88 | 2.85 | 8.35 | 4.52 | 3.00 | 2.67 | 3.99 | 2.82 | 5.61 | 4.44 | 4.05 | 3.39 | 3.55 | 3.36 | 2.70 |
| es | 11.02 | 4.80 | 9.17 | 6.20 | 4.72 | 4.55 | 5.84 | 3.85 | 8.10 | 6.19 | 5.63 | 4.55 | — | 4.25 | 4.18 |
| fa | 32.89 | 30.78 | 33.50 | 27.83 | 35.63 | 36.32 | 34.10 | 42.87 | 101.40 | 30.56 | 26.86 | 29.41 | — | 28.98 | 27.40 |
| fi | 20.87 | 16.00 | 21.32 | 15.10 | 39.15 | 34.31 | 15.34 | 38.70 | 40.35 | 20.05 | 13.10 | 12.75 | — | 13.88 | 13.30 |
| fil | 16.91 | 15.87 | 17.68 | 15.81 | 23.68 | 16.37 | 11.08 | 20.39 | 29.53 | 18.02 | 12.81 | 11.15 | — | 11.59 | 11.13 |
| fr | 13.46 | 8.66 | 12.80 | 10.53 | 8.05 | 7.75 | 9.71 | 7.42 | 13.08 | 10.56 | 9.29 | 8.59 | — | 8.38 | 8.51 |
| gu | 21.07 | 24.64 | 23.96 | 19.08 | 161.60 | 257.81 | — | 40.74 | 106.39 | 683.75 | 16.58 | 21.41 | — | 27.32 | 25.28 |
| he | 19.50 | 34.31 | 22.88 | 30.85 | 43.59 | 44.65 | 12.09 | 41.62 | 100.28 | 44.21 | 28.18 | 10.52 | — | 12.06 | 10.53 |
| hi | 19.92 | 14.31 | 19.58 | 15.14 | 17.98 | 13.02 | 11.74 | 9.56 | 100.02 | 17.65 | 13.44 | 12.54 | — | 14.03 | 13.51 |
| hu | 15.88 | 11.86 | 18.92 | 11.75 | 41.25 | 37.65 | 40.46 | 42.54 | 44.78 | 15.93 | 10.12 | 10.64 | — | 11.37 | 11.47 |
| id | 15.01 | 12.17 | 15.16 | 12.31 | 15.82 | 10.68 | 8.94 | 33.25 | 35.59 | 14.49 | 10.34 | 8.54 | — | 8.68 | 8.67 |
| it | 13.24 | 6.29 | 12.13 | 7.08 | 6.00 | 5.77 | 7.16 | 4.60 | 10.18 | 8.36 | 6.56 | 5.57 | — | 5.33 | 5.17 |
| ja | 9.17 | 6.10 | 10.82 | 8.51 | 9.01 | 6.81 | 7.65 | 38.73 | 16.69 | 12.61 | 7.29 | 7.99 | — | 7.68 | 7.65 |
| kn | 28.31 | 35.89 | 26.71 | 21.91 | 168.43 | 182.63 | — | 288.21 | 103.42 | 522.89 | 19.03 | 26.58 | — | 27.58 | 28.58 |
| ko | 8.54 | 4.01 | 10.23 | 4.99 | 3.82 | 3.52 | 4.33 | 39.59 | 9.29 | 5.09 | 4.28 | 5.18 | — | 5.72 | 4.84 |
| lt | 21.52 | 34.80 | 21.93 | 17.36 | 41.55 | 39.04 | 41.30 | 43.13 | 44.24 | 41.80 | 13.13 | 14.14 | — | 20.20 | 18.73 |
| lv | 16.50 | 20.77 | 14.38 | 11.42 | 42.55 | 41.14 | 39.92 | 43.68 | 50.00 | 27.50 | 8.90 | 10.20 | — | 14.87 | 13.06 |
| ml | 31.43 | 38.53 | 31.77 | 27.39 | 158.66 | 111.93 | — | 369.70 | 104.08 | 415.25 | 24.73 | 42.29 | — | 34.00 | 33.66 |
| mr | 22.95 | 28.73 | 23.43 | 18.17 | 35.53 | 32.96 | 21.51 | 30.26 | 102.47 | 37.01 | 14.75 | 22.94 | — | 24.53 | 23.78 |
| ms | 16.42 | 13.79 | 16.69 | 12.42 | 17.39 | 11.71 | 10.60 | 31.78 | 34.09 | 15.09 | 12.67 | 11.01 | — | 10.51 | 10.62 |
| nb | 17.14 | 13.49 | 18.64 | 12.02 | 29.49 | 25.21 | 13.23 | 32.06 | 40.70 | 14.69 | 10.03 | 11.25 | — | 12.84 | 12.28 |
| ne | 30.11 | 35.73 | 32.12 | 27.32 | 40.68 | 41.19 | 37.63 | 35.87 | 100.57 | 41.59 | 24.43 | 30.11 | — | 32.28 | 35.50 |
| nl | 16.04 | 9.81 | 15.51 | 10.46 | 18.55 | 15.10 | 10.92 | 15.55 | 39.19 | 11.86 | 9.45 | 9.35 | — | 9.03 | 8.78 |
| pa | 21.17 | 29.50 | 23.59 | 19.81 | 107.18 | 166.59 | — | 45.21 | 100.84 | 171.69 | 16.90 | 25.94 | — | 30.60 | 30.43 |
| pl | 12.61 | 7.50 | 12.15 | 7.96 | 40.06 | 38.37 | 7.31 | 41.10 | 36.00 | 8.80 | 6.32 | 6.20 | — | 6.27 | 6.59 |
| pt | 12.98 | 6.81 | 10.58 | 8.86 | 7.28 | 6.46 | 8.27 | 5.78 | 33.06 | 8.84 | 7.32 | 6.69 | — | 6.50 | 5.87 |
| ro | 13.37 | 21.41 | 14.60 | 9.91 | 34.55 | 29.92 | 30.94 | 37.51 | 41.56 | 12.98 | 8.70 | 7.10 | — | 9.23 | 8.84 |
| ru | 16.29 | 8.79 | 14.48 | 10.85 | 9.53 | 8.14 | 10.51 | 34.90 | 13.07 | 11.77 | 9.26 | 9.24 | — | 9.49 | 8.78 |
| si | 32.29 | 113.77 | 113.52 | 29.46 | 190.93 | 311.14 | — | 174.63 | 102.98 | 585.07 | 27.76 | 239.35 | — | 116.77 | 109.83 |
| sk | 16.70 | 12.15 | 17.33 | 11.78 | 35.62 | 30.38 | 26.73 | 41.00 | 45.53 | 16.64 | 10.26 | 10.29 | — | 11.50 | 11.04 |
| sv | 14.73 | 9.81 | 14.93 | 10.21 | 26.25 | 20.16 | 11.02 | 28.64 | 37.90 | 11.86 | 8.72 | 9.10 | — | 9.43 | 8.61 |
| sw | 15.80 | 19.35 | 17.08 | 12.59 | 26.62 | 19.34 | 11.13 | 30.88 | 30.60 | 26.76 | 9.18 | 11.79 | — | 13.86 | 13.94 |
| ta | 30.87 | 28.23 | 31.77 | 26.03 | 143.49 | 166.63 | — | 265.63 | 101.90 | 162.22 | 24.25 | 35.68 | — | 28.94 | 28.06 |
| te | 28.80 | 32.18 | 28.47 | 24.76 | 13.89 | 13.89 | — | 27.78 | 102.43 | 168.53 | 22.89 | 27.93 | — | 26.54 | 26.72 |
| th | 9.86 | 10.01 | 13.35 | 8.29 | 6.41 | 10.70 | 5.85 | 106.94 | 96.55 | 29.38 | 7.40 | 6.43 | — | 9.05 | 8.78 |
| tr | 15.43 | 8.91 | 15.38 | 12.51 | 37.14 | 31.33 | 8.27 | 37.07 | 43.13 | 11.12 | 10.89 | 7.84 | — | 8.68 | 8.17 |
| uk | 14.10 | 14.93 | 16.57 | 10.66 | 24.73 | 17.01 | 18.06 | 39.94 | 38.59 | 18.23 | 8.63 | 9.43 | — | 10.19 | 9.07 |
| uz | 24.48 | 29.64 | 24.35 | 16.60 | 41.81 | 37.88 | 34.16 | 39.94 | 40.05 | 38.06 | 15.13 | 32.38 | — | 21.93 | 23.56 |
| vi | 9.02 | 22.30 | 12.10 | 6.79 | 14.08 | 16.58 | 5.39 | 101.59 | 102.05 | 29.05 | 6.10 | 6.05 | — | 6.87 | 6.72 |
| zh | 9.12 | 5.00 | 10.40 | 7.84 | 7.44 | 5.35 | 6.33 | 46.20 | 5.81 | 6.24 | 7.08 | 5.63 | — | 6.71 | 7.09 |

### Per-language speaker similarity, held-out recording (×100)

|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| am | 87.1 | 66.9 | 67.9 | 74.2 | 47.7 | 46.8 | 59.4 | 10.0 | 51.4 | 61.0 | 72.7 | 39.0 | — | 66.8 | 48.2 |
| ar | 90.1 | 72.0 | 72.4 | 75.9 | 61.0 | 62.6 | 74.1 | 21.8 | 46.9 | 73.9 | 75.1 | 58.4 | — | 72.6 | 62.0 |
| bg | 87.0 | 66.4 | 69.4 | 73.5 | 53.2 | 57.5 | 64.5 | 8.0 | 70.9 | 71.5 | 73.0 | 55.6 | — | 71.0 | 59.8 |
| bn | 89.9 | 72.6 | 72.0 | 77.0 | 56.3 | 50.6 | — | 8.4 | 39.0 | 52.1 | 76.2 | 54.7 | — | 73.1 | 61.9 |
| cs | 86.1 | 65.3 | 68.8 | 71.9 | 51.0 | 55.2 | 66.4 | 7.5 | 68.0 | 71.4 | 71.8 | 56.1 | — | 70.9 | 58.9 |
| da | 85.1 | 62.9 | 65.0 | 69.1 | 48.7 | 51.9 | 67.6 | 5.5 | 65.5 | 68.9 | 69.0 | 51.1 | — | 68.6 | 55.1 |
| de | 86.6 | 65.0 | 67.5 | 71.2 | 60.0 | 61.9 | 68.7 | 11.7 | 74.6 | 70.2 | 71.4 | 52.5 | — | 69.6 | 57.1 |
| el | 86.6 | 64.5 | 68.5 | 72.5 | 50.5 | 51.4 | 69.8 | 9.1 | 55.1 | 70.9 | 71.9 | 54.7 | — | 70.0 | 58.7 |
| en | 86.0 | 63.9 | 65.9 | 69.6 | 56.6 | 59.2 | 67.9 | 7.2 | 72.6 | 70.5 | 70.6 | 49.5 | 70.0 | 69.8 | 57.6 |
| es | 88.0 | 67.4 | 69.1 | 71.3 | 58.8 | 60.6 | 68.2 | 12.1 | 75.1 | 72.3 | 72.2 | 53.8 | — | 71.1 | 60.2 |
| fa | 90.0 | 73.1 | 74.9 | 78.7 | 58.1 | 58.5 | 72.3 | 12.8 | 48.8 | 77.9 | 78.2 | 63.8 | — | 75.3 | 66.9 |
| fi | 86.0 | 64.3 | 68.6 | 71.4 | 45.5 | 50.4 | 70.5 | 4.7 | 69.4 | 71.2 | 71.8 | 55.6 | — | 70.5 | 58.2 |
| fil | 88.6 | 68.2 | 72.7 | 74.8 | 53.7 | 59.4 | 74.2 | 10.3 | 73.2 | 74.8 | 74.6 | 61.1 | — | 73.4 | 65.1 |
| fr | 86.9 | 65.8 | 67.9 | 70.0 | 61.0 | 63.2 | 67.9 | 14.0 | 75.5 | 71.3 | 71.5 | 52.6 | — | 69.7 | 58.4 |
| gu | 90.1 | 70.1 | 66.9 | 72.4 | 49.6 | 32.5 | — | 6.6 | 52.2 | 56.0 | 71.5 | 53.0 | — | 68.8 | 57.1 |
| he | 87.0 | 65.9 | 68.8 | 71.9 | 51.9 | 49.0 | 69.9 | 9.8 | 48.9 | 68.5 | 69.8 | 52.5 | — | 69.7 | 58.7 |
| hi | 89.7 | 69.3 | 68.8 | 74.0 | 61.2 | 62.9 | 72.3 | 22.0 | 42.4 | 73.2 | 73.2 | 54.9 | — | 71.0 | 60.4 |
| hu | 86.3 | 64.9 | 67.7 | 71.0 | 50.4 | 55.3 | 64.9 | 7.0 | 70.2 | 70.7 | 70.6 | 54.0 | — | 69.8 | 57.4 |
| id | 89.6 | 68.1 | 71.2 | 73.3 | 53.1 | 60.0 | 73.8 | 6.6 | 73.6 | 73.7 | 74.4 | 59.3 | — | 73.8 | 63.5 |
| it | 87.8 | 66.6 | 68.9 | 72.4 | 60.7 | 63.0 | 69.7 | 15.1 | 75.6 | 71.9 | 72.1 | 54.3 | — | 70.8 | 59.6 |
| ja | 93.2 | 77.3 | 79.7 | 78.3 | 79.4 | 81.8 | 80.9 | 20.0 | 84.4 | 81.8 | 81.8 | 68.1 | — | 80.6 | 72.9 |
| kn | 90.4 | 68.9 | 68.7 | 75.4 | 35.5 | 30.5 | — | 6.9 | 54.4 | 53.0 | 73.7 | 52.5 | — | 70.3 | 57.4 |
| ko | 89.7 | 72.9 | 73.0 | 77.0 | 68.3 | 70.0 | 75.0 | 9.9 | 80.6 | 75.6 | 76.2 | 59.4 | — | 75.2 | 63.5 |
| lt | 85.9 | 60.9 | 67.1 | 70.3 | 48.3 | 53.0 | 59.5 | 4.7 | 69.1 | 65.9 | 69.7 | 53.1 | — | 69.0 | 55.9 |
| lv | 86.1 | 61.3 | 66.6 | 70.1 | 51.8 | 55.4 | 59.6 | 8.6 | 70.5 | 69.6 | 68.8 | 53.2 | — | 69.2 | 56.8 |
| ml | 91.3 | 69.6 | 70.5 | 77.4 | 31.9 | 22.6 | — | 4.3 | 52.6 | 53.4 | 75.4 | 51.8 | — | 68.1 | 58.6 |
| mr | 90.2 | 68.5 | 67.4 | 73.6 | 59.5 | 60.4 | 70.1 | 9.1 | 43.0 | 71.4 | 72.4 | 49.8 | — | 70.4 | 57.2 |
| ms | 88.5 | 67.5 | 69.3 | 71.9 | 53.5 | 60.4 | 72.8 | 5.9 | 73.4 | 72.8 | 71.8 | 56.5 | — | 72.0 | 60.4 |
| nb | 86.7 | 66.3 | 68.2 | 70.9 | 48.8 | 51.4 | 71.5 | 4.3 | 68.7 | 72.9 | 71.5 | 56.4 | — | 70.6 | 59.1 |
| ne | 90.6 | 72.6 | 71.9 | 77.9 | 60.3 | 60.5 | 70.6 | 11.9 | 45.8 | 71.6 | 77.5 | 58.9 | — | 74.9 | 62.2 |
| nl | 86.2 | 64.9 | 67.7 | 70.7 | 52.7 | 53.4 | 68.3 | 8.6 | 65.3 | 70.1 | 70.3 | 52.6 | — | 69.0 | 56.8 |
| pa | 91.8 | 71.8 | 71.1 | 76.4 | 27.1 | 22.6 | — | 7.7 | 48.8 | 52.4 | 75.5 | 53.2 | — | 71.4 | 60.0 |
| pl | 86.9 | 66.4 | 69.6 | 72.2 | 50.3 | 54.1 | 70.5 | 7.4 | 67.3 | 70.8 | 72.0 | 56.8 | — | 71.4 | 59.4 |
| pt | 88.5 | 69.2 | 71.8 | 73.7 | 61.5 | 63.4 | 71.3 | 22.5 | 66.4 | 72.6 | 74.4 | 56.8 | — | 72.8 | 62.5 |
| ro | 87.8 | 66.0 | 69.3 | 72.6 | 52.0 | 57.5 | 68.2 | 9.6 | 72.8 | 71.9 | 72.2 | 56.6 | — | 72.0 | 60.8 |
| ru | 88.8 | 69.1 | 71.2 | 74.2 | 63.9 | 66.2 | 72.1 | 6.6 | 77.8 | 73.2 | 74.6 | 58.0 | — | 72.7 | 61.3 |
| si | 89.5 | 63.8 | 60.4 | 74.2 | 45.5 | 36.9 | — | 8.0 | 52.7 | 55.7 | 73.2 | 41.0 | — | 52.2 | 29.1 |
| sk | 85.1 | 63.5 | 66.7 | 70.2 | 50.2 | 54.8 | 65.2 | 8.2 | 68.3 | 68.9 | 69.6 | 53.5 | — | 69.6 | 57.3 |
| sv | 86.2 | 65.8 | 67.0 | 69.9 | 47.5 | 50.7 | 69.8 | 5.0 | 67.2 | 71.2 | 71.2 | 54.5 | — | 69.7 | 56.9 |
| sw | 87.8 | 67.5 | 69.5 | 71.1 | 54.4 | 58.9 | 71.9 | 8.0 | 73.9 | 70.5 | 72.9 | 53.5 | — | 70.5 | 59.6 |
| ta | 90.7 | 70.8 | 70.7 | 76.7 | 46.3 | 28.3 | — | 4.8 | 50.1 | 50.8 | 75.0 | 53.2 | — | 71.2 | 60.5 |
| te | 90.6 | 69.8 | 69.5 | 75.5 | 33.7 | 26.5 | — | 6.2 | 49.8 | 61.1 | 74.5 | 52.0 | — | 72.6 | 60.9 |
| th | 90.4 | 74.4 | 76.0 | 78.5 | 69.4 | 66.5 | 77.6 | 8.5 | 51.3 | 76.8 | 77.9 | 63.2 | — | 76.0 | 66.7 |
| tr | 89.4 | 71.4 | 73.2 | 75.9 | 50.9 | 55.8 | 74.3 | 9.3 | 69.2 | 74.6 | 75.5 | 59.6 | — | 73.7 | 63.4 |
| uk | 87.2 | 66.8 | 69.7 | 71.9 | 60.6 | 58.6 | 70.0 | 6.8 | 71.9 | 71.3 | 73.0 | 56.5 | — | 71.0 | 59.8 |
| uz | 88.5 | 68.8 | 71.1 | 74.7 | 52.1 | 58.7 | 70.4 | 9.3 | 74.0 | 72.6 | 73.0 | 56.3 | — | 72.2 | 59.6 |
| vi | 91.0 | 72.0 | 76.6 | 78.7 | 63.6 | 60.5 | 77.8 | 9.5 | 61.8 | 75.5 | 78.4 | 64.0 | — | 75.8 | 68.0 |
| zh | 87.4 | 69.6 | 69.3 | 71.7 | 63.6 | 65.5 | 73.5 | 14.0 | 78.3 | 74.1 | 72.7 | 56.6 | — | 72.4 | 59.1 |

### Per-language speaker similarity, prompt (×100)

|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| am | 87.1 | 71.4 | 71.4 | 78.5 | 50.1 | 49.1 | 63.9 | 9.6 | 55.8 | 66.0 | 76.9 | 41.3 | — | 71.5 | 50.3 |
| ar | 90.1 | 75.1 | 75.0 | 79.7 | 63.9 | 65.4 | 77.5 | 21.4 | 50.7 | 77.9 | 78.7 | 60.2 | — | 76.8 | 64.6 |
| bg | 87.0 | 71.0 | 73.0 | 78.8 | 57.5 | 62.1 | 70.1 | 7.9 | 78.0 | 77.2 | 78.0 | 58.6 | — | 77.2 | 63.5 |
| bn | 89.9 | 75.5 | 74.3 | 80.6 | 59.0 | 53.1 | — | 8.4 | 42.2 | 55.5 | 79.6 | 56.6 | — | 77.1 | 64.3 |
| cs | 86.1 | 69.7 | 72.3 | 77.4 | 55.4 | 60.0 | 71.9 | 7.4 | 75.6 | 76.5 | 76.7 | 58.7 | — | 76.9 | 62.5 |
| da | 85.1 | 67.5 | 68.9 | 75.0 | 53.8 | 57.1 | 72.8 | 5.0 | 73.3 | 74.4 | 73.9 | 53.8 | — | 75.0 | 58.4 |
| de | 86.6 | 69.3 | 71.1 | 76.7 | 63.9 | 66.0 | 73.8 | 11.3 | 81.4 | 75.6 | 76.5 | 55.2 | — | 75.7 | 60.6 |
| el | 86.6 | 69.4 | 71.9 | 77.8 | 54.6 | 55.8 | 74.3 | 9.0 | 61.5 | 76.0 | 76.9 | 57.4 | — | 76.0 | 62.2 |
| en | 86.0 | 68.4 | 69.5 | 74.9 | 60.4 | 63.0 | 72.8 | 6.8 | 79.0 | 75.5 | 76.0 | 52.3 | 73.5 | 76.0 | 61.2 |
| es | 88.0 | 71.5 | 72.6 | 76.5 | 62.2 | 64.5 | 72.9 | 11.7 | 81.3 | 77.3 | 77.0 | 56.4 | — | 76.7 | 63.8 |
| fa | 90.0 | 76.7 | 77.5 | 82.7 | 61.3 | 61.9 | 76.3 | 12.7 | 52.8 | 81.7 | 81.9 | 65.7 | — | 79.4 | 69.4 |
| fi | 86.0 | 68.6 | 71.9 | 76.7 | 49.9 | 55.2 | 74.6 | 4.9 | 76.5 | 75.7 | 76.5 | 57.7 | — | 76.2 | 61.3 |
| fil | 88.6 | 72.1 | 75.7 | 79.3 | 57.2 | 63.2 | 78.3 | 10.1 | 79.3 | 79.2 | 79.1 | 63.2 | — | 78.4 | 67.9 |
| fr | 86.9 | 69.5 | 71.1 | 75.2 | 64.2 | 66.3 | 72.3 | 13.5 | 81.6 | 76.1 | 76.1 | 55.2 | — | 75.2 | 61.5 |
| gu | 90.1 | 73.0 | 69.7 | 75.9 | 51.8 | 33.6 | — | 6.6 | 55.6 | 59.2 | 74.7 | 54.8 | — | 72.8 | 59.2 |
| he | 87.0 | 70.2 | 72.0 | 77.2 | 55.5 | 52.2 | 74.2 | 9.8 | 53.5 | 74.0 | 74.6 | 54.5 | — | 75.0 | 61.9 |
| hi | 89.7 | 72.8 | 71.6 | 78.2 | 64.1 | 66.0 | 76.0 | 21.9 | 45.6 | 77.3 | 77.2 | 57.0 | — | 75.3 | 63.1 |
| hu | 86.3 | 68.9 | 70.8 | 76.2 | 54.9 | 60.2 | 70.1 | 6.9 | 77.5 | 75.7 | 75.4 | 56.4 | — | 75.8 | 60.9 |
| id | 89.6 | 71.3 | 73.4 | 76.8 | 56.0 | 63.0 | 76.9 | 6.5 | 78.7 | 77.2 | 77.7 | 61.0 | — | 77.9 | 65.6 |
| it | 87.8 | 70.8 | 72.7 | 77.6 | 64.2 | 66.7 | 74.6 | 14.9 | 81.8 | 77.0 | 77.0 | 57.0 | — | 76.5 | 62.8 |
| ja | 93.2 | 78.8 | 80.9 | 80.5 | 80.1 | 82.4 | 82.4 | 19.9 | 87.0 | 83.7 | 83.6 | 69.0 | — | 82.7 | 74.0 |
| kn | 90.4 | 71.9 | 71.3 | 78.7 | 36.9 | 31.6 | — | 6.9 | 58.1 | 56.0 | 77.0 | 53.9 | — | 74.1 | 59.7 |
| ko | 89.7 | 75.6 | 75.5 | 80.7 | 71.0 | 72.7 | 78.3 | 9.8 | 85.5 | 79.2 | 79.7 | 61.2 | — | 79.7 | 65.8 |
| lt | 85.9 | 66.2 | 71.2 | 76.2 | 53.3 | 58.3 | 65.8 | 4.9 | 77.1 | 72.9 | 74.8 | 56.0 | — | 76.0 | 60.3 |
| lv | 86.1 | 66.1 | 70.7 | 75.8 | 56.5 | 60.4 | 65.0 | 8.6 | 77.9 | 75.7 | 74.2 | 56.5 | — | 75.8 | 60.5 |
| ml | 91.3 | 72.3 | 72.4 | 80.3 | 33.0 | 23.3 | — | 4.3 | 55.9 | 56.4 | 77.9 | 53.2 | — | 71.2 | 60.5 |
| mr | 90.2 | 71.5 | 70.0 | 77.1 | 62.1 | 63.4 | 73.3 | 9.0 | 46.0 | 75.3 | 75.6 | 51.9 | — | 74.4 | 59.6 |
| ms | 88.5 | 70.9 | 71.8 | 76.0 | 56.6 | 63.7 | 76.2 | 5.8 | 78.7 | 76.8 | 75.7 | 58.4 | — | 76.4 | 63.0 |
| nb | 86.7 | 70.9 | 72.1 | 76.8 | 53.6 | 56.5 | 76.2 | 4.2 | 76.2 | 78.1 | 76.3 | 59.1 | — | 77.0 | 63.1 |
| ne | 90.6 | 75.3 | 74.3 | 81.0 | 63.0 | 63.3 | 73.8 | 11.7 | 49.4 | 75.2 | 80.3 | 60.7 | — | 79.1 | 64.4 |
| nl | 86.2 | 68.8 | 71.0 | 75.8 | 56.7 | 57.8 | 73.0 | 8.2 | 72.5 | 74.9 | 75.1 | 54.8 | — | 75.2 | 60.2 |
| pa | 91.8 | 74.5 | 73.5 | 79.4 | 27.8 | 23.4 | — | 7.7 | 51.6 | 55.2 | 78.5 | 54.7 | — | 74.6 | 62.0 |
| pl | 86.9 | 70.5 | 73.0 | 77.2 | 54.6 | 58.6 | 74.9 | 7.3 | 74.2 | 75.4 | 76.7 | 59.0 | — | 77.1 | 62.3 |
| pt | 88.5 | 72.9 | 75.2 | 78.5 | 64.9 | 67.1 | 75.8 | 22.3 | 72.5 | 77.6 | 79.0 | 59.2 | — | 78.2 | 65.8 |
| ro | 87.8 | 70.1 | 72.4 | 77.2 | 55.5 | 61.3 | 72.8 | 9.4 | 79.1 | 76.3 | 76.6 | 58.6 | — | 77.2 | 63.6 |
| ru | 88.8 | 72.7 | 74.4 | 78.8 | 67.1 | 69.7 | 76.6 | 6.4 | 83.5 | 77.8 | 79.1 | 60.4 | — | 78.0 | 64.4 |
| si | 89.5 | 67.5 | 63.7 | 77.9 | 47.6 | 38.4 | — | 8.4 | 56.4 | 59.4 | 76.7 | 42.8 | — | 55.7 | 30.3 |
| sk | 85.1 | 68.6 | 70.7 | 76.0 | 55.0 | 60.0 | 71.0 | 8.2 | 76.5 | 74.7 | 75.0 | 56.1 | — | 76.4 | 60.8 |
| sv | 86.2 | 70.0 | 70.8 | 75.7 | 52.4 | 55.9 | 74.6 | 5.1 | 74.6 | 76.4 | 76.4 | 57.2 | — | 76.1 | 60.7 |
| sw | 87.8 | 71.1 | 72.5 | 75.4 | 57.8 | 62.6 | 75.7 | 7.6 | 79.7 | 75.0 | 76.8 | 55.4 | — | 75.4 | 62.7 |
| ta | 90.7 | 73.4 | 73.2 | 80.1 | 48.5 | 29.4 | — | 4.7 | 53.5 | 53.8 | 78.2 | 54.5 | — | 74.6 | 62.7 |
| te | 90.6 | 72.6 | 71.8 | 78.8 | 34.8 | 27.2 | — | 6.2 | 53.0 | 64.5 | 77.5 | 53.3 | — | 76.0 | 63.0 |
| th | 90.4 | 77.5 | 78.4 | 82.0 | 71.9 | 69.4 | 80.7 | 8.6 | 55.3 | 80.7 | 81.2 | 64.9 | — | 79.8 | 68.9 |
| tr | 89.4 | 74.7 | 75.8 | 80.0 | 54.1 | 59.2 | 77.8 | 9.4 | 74.5 | 78.4 | 79.3 | 61.5 | — | 78.0 | 65.8 |
| uk | 87.2 | 71.2 | 73.3 | 77.3 | 64.5 | 62.9 | 75.0 | 6.8 | 78.6 | 76.7 | 78.3 | 59.1 | — | 76.9 | 63.0 |
| uz | 88.5 | 73.3 | 73.5 | 79.0 | 55.4 | 62.4 | 74.3 | 10.0 | 80.3 | 77.5 | 76.9 | 59.0 | — | 77.2 | 62.9 |
| vi | 91.0 | 74.9 | 78.3 | 81.4 | 65.9 | 63.0 | 80.2 | 9.4 | 65.8 | 78.7 | 80.8 | 65.3 | — | 78.8 | 69.7 |
| zh | 87.4 | 73.0 | 72.4 | 76.5 | 67.0 | 69.0 | 77.5 | 14.0 | 84.2 | 78.0 | 77.0 | 58.5 | — | 77.7 | 61.6 |

> Speaker-similarity gaps below ~1 point are embedder-dependent: under the previous ReDimNet2 embedder, a held-out embedder control (vox2-only ReDimNet) preserved the system ordering overall (Kendall tau +0.91...+0.98) but reversed one published pair on `de`; this has not been re-measured for MECT-B2. Read small spk differences as ties -- see docs/controls_2026-08.md.

### Per-language SOTA-MOS (blank = not computed)

|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| am | 2.74 | 2.76 | 2.70 | 2.87 | 2.85 | 2.31 | 2.52 | 2.87 | 2.82 | 2.95 | 2.86 | 2.48 | — | 2.81 | 2.64 |
| ar | 2.60 | 2.64 | 2.62 | 2.80 | 3.01 | 2.91 | 2.70 | 3.03 | 2.77 | 2.95 | 2.76 | 2.63 | — | 2.65 | 2.60 |
| bg | 2.68 | 2.75 | 2.70 | 2.89 | 3.07 | 2.99 | 2.79 | 3.06 | 2.85 | 2.99 | 2.83 | 2.81 | — | 2.78 | 2.69 |
| bn | 2.61 | 2.66 | 2.63 | 2.81 | 2.95 | 2.52 | — | 2.98 | 2.81 | 2.86 | 2.77 | 2.70 | — | 2.70 | 2.63 |
| cs | 2.64 | 2.74 | 2.66 | 2.93 | 3.05 | 3.01 | 2.75 | 3.11 | 2.80 | 2.99 | 2.85 | 2.77 | — | 2.77 | 2.70 |
| da | 2.65 | 2.74 | 2.68 | 2.94 | 3.01 | 2.98 | 2.82 | 3.13 | 2.76 | 3.02 | 2.91 | 2.74 | — | 2.74 | 2.69 |
| de | 2.71 | 2.83 | 2.76 | 3.02 | 3.17 | 3.12 | 2.91 | 3.14 | 2.93 | 3.08 | 2.92 | 2.85 | — | 2.83 | 2.79 |
| el | 2.57 | 2.63 | 2.60 | 2.78 | 2.88 | 2.78 | 2.72 | 2.93 | 2.56 | 2.92 | 2.73 | 2.72 | — | 2.63 | 2.56 |
| en | 2.64 | 2.75 | 2.73 | 2.96 | 3.06 | 3.05 | 2.80 | 3.44 | 2.88 | 3.02 | 2.87 | 2.82 | 2.71 | 2.77 | 2.73 |
| es | 2.63 | 2.73 | 2.69 | 2.95 | 3.08 | 3.03 | 2.82 | 3.28 | 2.86 | 3.01 | 2.88 | 2.76 | — | 2.72 | 2.69 |
| fa | 2.67 | 2.72 | 2.72 | 2.90 | 3.06 | 2.97 | 2.73 | 3.10 | 2.83 | 3.00 | 2.85 | 2.70 | — | 2.73 | 2.68 |
| fi | 2.64 | 2.80 | 2.68 | 2.95 | 3.00 | 2.97 | 2.84 | 3.13 | 2.77 | 3.05 | 2.91 | 2.77 | — | 2.74 | 2.72 |
| fil | 2.51 | 2.64 | 2.59 | 2.82 | 2.95 | 2.90 | 2.68 | 3.17 | 2.73 | 2.92 | 2.78 | 2.72 | — | 2.65 | 2.60 |
| fr | 2.72 | 2.83 | 2.77 | 2.99 | 3.16 | 3.11 | 2.93 | 3.33 | 2.99 | 3.11 | 2.91 | 2.86 | — | 2.83 | 2.78 |
| gu | 2.61 | 2.56 | 2.54 | 2.68 | 2.83 | 2.03 | — | 2.90 | 2.69 | 2.89 | 2.64 | 2.65 | — | 2.61 | 2.51 |
| he | 2.55 | 2.59 | 2.59 | 2.77 | 2.87 | 2.36 | 2.63 | 2.98 | 2.72 | 2.83 | 2.74 | 2.65 | — | 2.61 | 2.59 |
| hi | 2.60 | 2.65 | 2.61 | 2.80 | 2.95 | 2.90 | 2.76 | 2.96 | 2.82 | 2.99 | 2.75 | 2.73 | — | 2.65 | 2.63 |
| hu | 2.67 | 2.73 | 2.70 | 2.92 | 3.05 | 3.00 | 2.71 | 3.09 | 2.79 | 3.02 | 2.87 | 2.75 | — | 2.77 | 2.71 |
| id | 2.58 | 2.70 | 2.67 | 2.91 | 3.07 | 3.02 | 2.79 | 3.13 | 2.83 | 3.04 | 2.86 | 2.81 | — | 2.75 | 2.69 |
| it | 2.63 | 2.68 | 2.67 | 2.92 | 3.05 | 3.00 | 2.75 | 3.16 | 2.83 | 3.00 | 2.84 | 2.74 | — | 2.71 | 2.64 |
| ja | 2.64 | 2.83 | 2.72 | 3.06 | 3.06 | 3.04 | 2.85 | 3.08 | 2.90 | 2.99 | 2.94 | 2.95 | — | 2.83 | 2.78 |
| kn | 2.65 | 2.70 | 2.65 | 2.82 | 2.59 | 2.00 | — | 2.90 | 2.74 | 2.90 | 2.78 | 2.68 | — | 2.67 | 2.56 |
| ko | 2.75 | 2.90 | 2.80 | 3.03 | 3.22 | 3.18 | 2.95 | 3.00 | 3.02 | 3.15 | 2.99 | 2.88 | — | 2.90 | 2.81 |
| lt | 2.70 | 2.77 | 2.75 | 2.91 | 3.01 | 3.00 | 2.75 | 3.10 | 2.82 | 2.98 | 2.86 | 2.82 | — | 2.79 | 2.70 |
| lv | 2.76 | 2.82 | 2.84 | 3.06 | 3.07 | 3.03 | 2.82 | 3.08 | 2.92 | 3.09 | 3.01 | 2.86 | — | 2.84 | 2.75 |
| ml | 2.64 | 2.64 | 2.62 | 2.75 | 2.56 | 1.86 | — | 2.73 | 2.71 | 2.89 | 2.71 | 2.62 | — | 2.67 | 2.56 |
| mr | 2.65 | 2.69 | 2.66 | 2.83 | 2.94 | 2.89 | 2.76 | 3.12 | 2.78 | 2.99 | 2.79 | 2.69 | — | 2.70 | 2.61 |
| ms | 2.62 | 2.64 | 2.64 | 2.85 | 2.99 | 2.96 | 2.71 | 3.13 | 2.76 | 3.00 | 2.81 | 2.74 | — | 2.69 | 2.62 |
| nb | 2.79 | 2.86 | 2.75 | 3.03 | 3.14 | 3.10 | 2.92 | 3.12 | 2.90 | 3.13 | 2.95 | 2.79 | — | 2.83 | 2.78 |
| ne | 2.66 | 2.69 | 2.69 | 2.82 | 2.94 | 2.88 | 2.71 | 3.13 | 2.78 | 2.96 | 2.80 | 2.78 | — | 2.67 | 2.63 |
| nl | 2.61 | 2.72 | 2.65 | 2.91 | 3.02 | 2.98 | 2.74 | 3.23 | 2.77 | 2.97 | 2.84 | 2.77 | — | 2.71 | 2.66 |
| pa | 2.42 | 2.51 | 2.48 | 2.63 | 2.42 | 1.87 | — | 2.95 | 2.63 | 2.80 | 2.61 | 2.61 | — | 2.56 | 2.48 |
| pl | 2.67 | 2.78 | 2.72 | 2.97 | 3.09 | 3.00 | 2.85 | 3.12 | 2.83 | 3.03 | 2.89 | 2.85 | — | 2.79 | 2.75 |
| pt | 2.67 | 2.75 | 2.70 | 2.95 | 3.09 | 3.06 | 2.84 | 3.37 | 2.85 | 3.05 | 2.88 | 2.82 | — | 2.77 | 2.73 |
| ro | 2.70 | 2.72 | 2.71 | 2.96 | 3.06 | 3.00 | 2.72 | 3.13 | 2.85 | 3.05 | 2.87 | 2.81 | — | 2.80 | 2.73 |
| ru | 2.73 | 2.82 | 2.78 | 3.00 | 3.19 | 3.12 | 2.94 | 3.15 | 2.98 | 3.11 | 2.94 | 2.88 | — | 2.84 | 2.76 |
| si | 2.76 | 2.75 | 2.71 | 2.92 | 2.85 | 2.16 | — | 2.56 | 2.79 | 2.98 | 2.88 | 2.57 | — | 2.49 | 2.41 |
| sk | 2.59 | 2.71 | 2.64 | 2.89 | 2.99 | 2.96 | 2.72 | 3.12 | 2.77 | 2.96 | 2.80 | 2.78 | — | 2.72 | 2.67 |
| sv | 2.71 | 2.79 | 2.71 | 2.98 | 3.04 | 3.01 | 2.84 | 3.13 | 2.80 | 3.06 | 2.92 | 2.76 | — | 2.78 | 2.71 |
| sw | 2.42 | 2.50 | 2.46 | 2.68 | 2.82 | 2.82 | 2.57 | 3.16 | 2.59 | 2.82 | 2.64 | 2.66 | — | 2.54 | 2.50 |
| ta | 2.61 | 2.65 | 2.60 | 2.76 | 2.76 | 1.90 | — | 2.90 | 2.77 | 2.84 | 2.73 | 2.65 | — | 2.65 | 2.57 |
| te | 2.63 | 2.66 | 2.64 | 2.77 | 2.57 | 1.93 | — | 2.91 | 2.76 | 2.88 | 2.74 | 2.68 | — | 2.67 | 2.62 |
| th | 2.55 | 2.63 | 2.59 | 2.82 | 2.97 | 2.95 | 2.73 | 2.65 | 2.77 | 2.93 | 2.76 | 2.70 | — | 2.66 | 2.62 |
| tr | 2.70 | 2.73 | 2.73 | 2.94 | 3.06 | 2.96 | 2.82 | 3.12 | 2.81 | 3.05 | 2.89 | 2.80 | — | 2.78 | 2.71 |
| uk | 2.74 | 2.81 | 2.78 | 3.00 | 3.12 | 3.06 | 2.88 | 3.08 | 2.84 | 3.08 | 2.94 | 2.89 | — | 2.83 | 2.74 |
| uz | 2.69 | 2.72 | 2.73 | 2.92 | 3.05 | 3.03 | 2.78 | 3.13 | 2.85 | 3.04 | 2.88 | 2.69 | — | 2.76 | 2.69 |
| vi | 2.65 | 2.73 | 2.70 | 2.98 | 3.12 | 3.09 | 2.84 | 2.98 | 2.75 | 3.05 | 2.91 | 2.86 | — | 2.85 | 2.82 |
| zh | 2.59 | 2.73 | 2.63 | 2.90 | 3.09 | 3.06 | 2.76 | 3.15 | 2.88 | 2.98 | 2.84 | 2.79 | — | 2.82 | 2.76 |

† = no-transcript clone (audio-only) · ◇ = x-vector-only clone · ‡ = preset voice (not cloning the prompt) · unmarked = ref transcript given. See §1b.

## 6. Methodology notes

- **WER_CLIP** caps per-utterance WER at 100% before averaging — a robust mean
  insensitive to runaway hallucinations. `WER` (raw) and `WER_L50` (mean of
  utts <50% WER) live in the `.wer` summary line alongside it.
- **Tail >50%** is the share of utterances with WER above 50% (`WER_TAIL50:`
  footer): the catastrophic-failure rate that the mean hides.
- **Confidence intervals** on WER are sentence-clustered bootstraps: repeated
  FLEURS sentences (the same text read by several speakers) resample together.
- **Unscoreable generations count as maximum error** (WER_CLIP 100), rather than
  dropping out of the mean — otherwise a leaf mean is a survivor mean and the
  most degenerate output is the output that disappears from its own score. Each
  leaf's `.wer` footer reports `N_TRANSCRIBED:`/`N_IMPUTED:` so the imputed share
  is always visible; see `docs/unscoreable_2026-09.md`.
- **WER prep** is applied identically to REF and HYP: apostrophes deleted,
  lowercase, Unicode punctuation strip, and digits expanded to words with
  `num2words` (languages without a `num2words` converter keep their digits —
  `utils/text_norm.py:NUM2WORDS_LANGS`); zh/ja/ko/th/yue scored as CER
  (`scripts/score/run_wer.py`).
- **ASR** is routed per language and the routing is enforced: am, bn, et, gu, kn, lt, lv, ml, mr, ne, pa, si, sl, sw, ta, te, uz use
  `omniASR_LLM_Unlimited_7B_v2` (`omnilingual-asr==0.2.0`; scripts/score/serve_omniasr.py), fa, hi, ko, th, vi, yue, zh use
  `Qwen/Qwen3-ASR-1.7B` (revision `7278e1e70fe206f11671096ffdd38061171dd6e5`), en uses `FluidVoice-Labs/fluid-speech-pro`
  (revision `46027a3bffc5817ce8f9b29add0a062610134a90`; scripts/score/serve_fluid.py); every other language uses
  `openai/whisper-large-v3` (revision `06f233fe06e710322aca913c1bc4249a0d71fce1`). Qwen3-ASR and Whisper are served via vLLM
  (`scripts/score/serve_asr.sh`). Revisions, language baskets and the version stamp
  live in `utils/benchmark.py`; every score file carries
  `BENCHMARK_VERSION: 1` and its scorer pin, and `build_results.py`
  leaves out (and lists) any input whose stamp does not match.
- **Speaker similarity** = cosine × 100, MECT-B2 (AntSpeaker, `mect_b2_vb2@7384b15a8e7c`;
  `utils/mect_embedder.py`). On the Clean set the reference is the
  prompt. On ITW the primary score (**SPK held-out**) is against a held-out
  recording of the same speaker (`target_wav/`); the prompt similarity is kept as
  **SPK prompt**, and **copy gap** = prompt − held-out.
- **SOTA-MOS** = Scicom SOTA-MOS MOS predictor (1–5), pinned `Scicom-intl/SOTA-MOS@cef719f2f43870fce75d50bce80a934928505bbc`
  (`scripts/score/score_sota_mos.py`).
- **Rhythm** = distance of the generated rhythm distribution (mHuBERT-147 features)
  to real speech, as pace and pause factors in units of the real-speech split-half
  ceiling, on the utterances the ASR heard with WER ≤ 20%
  (`scripts/prosody/rhythm_dist.py`, `docs/rhythm.md`); lower is better.
- **Pitch range** = 2-Wasserstein distance between the per-utterance p90−p10
  semitone-range distributions of generated and real speech, in units of the
  split-half ceiling, on a fixed 500-utterance sample per language, keeping the
  utterances with WER ≤ 20% (`scripts/prosody/pitch_range_dist.py`, `docs/pitch_range.md`).
- **Paired ITW prosody** = per-utterance median |log2| duration ratio (generations
  with WER ≤ 20% only), mean absolute pause-count difference (pauses = gaps ≥ 0.2 s
  between Silero VAD speech segments) and median |log2|
  pitch-range ratio of each generation against the real target recording
  (`scripts/prosody/paired_itw.py`); ITW only.
- **Characters/s distance** = 2-Wasserstein distance between generated and
  reference speaking-rate distributions on the utterances the ASR heard with
  WER ≤ 20% (`scripts/prosody/speaking_rate_dist.py`); lower is better.
- **MPM span** = distance from the real-speech split-half floor (0), normalized
  by the contour-scrambled floor (1) (`scripts/prosody/score_mpm_shuffle_floor.py`). Clean
  set only — anchors collapse on in-the-wild audio (`docs/mpm_itw_limits.md`);
  values >1 are worse than contour-scrambled speech.
- Durations, rhythm, pitch range and MPM are all computed on each file's Silero VAD
  speech span (`utils/vad.py`, found at 16 kHz).
- **Reliability gallery** — per-language edit-distance survival/tail plates for
  the GT baselines: [`assets/reliability_gallery.html`](assets/reliability_gallery.html)
  (`scripts/plots/run_reliability.sh`).
- Empty cells (`—`) = test set not run for that model, or score file missing.
- Refresh by re-running `scripts/results_doc/run.sh` (or just `gen_md.py` if
  only the markdown layout changed).
