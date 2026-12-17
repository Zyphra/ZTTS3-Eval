# ZTTS3-Eval — Results

Regenerated from the `results/` tree by `scripts/results_doc/build_conditions.py`.
One table per question; every number is aggregated from per-item score files.

Locked code: NO — changed since 2026-11-08

**Roster** (`assets/roster.json`): `kokoro` (en zh es fr it ja; preset voice, deterministic), `omni_qwen3-tts-0.6b` (en zh de es fr it ja ko ru; clone), `omni_qwen3-tts-1.7b` (en zh de es fr it ja ko ru; clone), `omni_voxcpm2` (en zh de es fr it ja ko ru; clone), `zonos2_accurate` (en zh de es fr it ja ko ru; clone), `zonos2_notn` (en zh de es fr it ja ko ru; clone), `zonos3-mini_reference` (en zh de es fr it ja ko ru; clone), `zonos3-mini_embedding` (en zh de es fr it ja ko ru; clone), `zonos3-mini-notn_reference` (en zh de es fr it ja ko ru; clone), `zonos3-mini-notn_embedding` (en zh de es fr it ja ko ru; clone).

**Failure rule** (`utils/failures.py`): an item whose generation is missing, runs away, stops at its length cap or transcribes empty counts as wrong on a binary metric, WER_CLIP 100 and capped Kana-CER 1, and is dropped from speaker similarity and MOS (a similarity of garbage audio is not an identity score). Every table shows `fail %`: failed (item, draw) pairs over all of them.

**Minimum resolvable difference** (pre-registered): 3 points on binary metrics, cells sized at ≥1,000 items where the data allows. Intervals are 95% percentile intervals from an item bootstrap (10000 resamples, seed 20260717); items, never draws, are resampled.

**Draws**: Part 1 uses up to 3 draws per item (pass@1 = mean per-draw pass rate, pass@k = right in at least one draw, pass^k = right in every draw); a system with one draw (deterministic) shows `-` for pass@k / pass^k. Items are those present in every draw used. `-` = not measured.

## Coverage

Each built set × roster system: `✓` scored in every draw the protocol asks for, `missing` not (yet), `n/a` the system does not run this language or, on a voice-cloning family, has no clone input (`utils/roster.py supports`).

| set / lang | `kokoro` | `qwen3-0.6b` | `qwen3-1.7b` | `voxcpm2` | `zonos2_accurate` | `zonos2_notn` | `zonos3-mini_reference` | `zonos3-mini_embedding` | `zonos3-mini-notn_reference` | `zonos3-mini-notn_embedding` |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `vbsent_clean/de` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_clean/en` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_clean/es` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_clean/fr` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_clean/it` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_clean/ja` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_clean/ko` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_clean/ru` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_clean/zh` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_tel/de` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_tel/en` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_tel/es` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_tel/fr` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_tel/it` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_tel/ja` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_tel/ko` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_tel/ru` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_tel/zh` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_gsm/de` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_gsm/en` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_gsm/es` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_gsm/fr` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_gsm/it` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_gsm/ja` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_gsm/ko` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_gsm/ru` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_gsm/zh` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_short/de` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_short/en` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_short/es` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_short/fr` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_short/it` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_short/ja` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_short/ko` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_short/ru` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_short/zh` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_room/de` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_room/en` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_room/es` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_room/fr` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_room/it` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_room/ja` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_room/ko` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_room/ru` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_room/zh` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_xling/de` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_xling/en` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_xling/es` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_xling/fr` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_xling/it` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_xling/ja` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_xling/ko` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_xling/ru` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `vbsent_xling/zh` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `emotionx_clean/en` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `emotionx_clean/zh` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `emotionx_tel/en` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `emotionx_tel/zh` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `emotionx_gsm/en` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `emotionx_gsm/zh` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `emotionx_short/en` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `emotionx_short/zh` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `emotionx_room/en` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `emotionx_room/zh` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `emotionx_xling/en` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `emotionx_xling/zh` | n/a | missing | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `nsw_clean/de` | n/a | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `nsw_clean/en` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `nsw_clean/es` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `nsw_clean/fr` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `nsw_clean/it` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `nsw_clean/ja` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `nsw_clean/ko` | n/a | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `nsw_clean/ru` | n/a | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `nsw_clean/zh` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `entityx_clean/en` | ✓ | missing (1/3 draws) | ✓ | missing (1/3 draws) | missing (1/3 draws) | missing (1/3 draws) | ✓ | ✓ | missing (1/3 draws) | missing (1/3 draws) |
| `norm_clean/en` | ✓ | ✓ | ✓ | missing (1/3 draws) | missing (1/3 draws) | missing (1/3 draws) | ✓ | ✓ | missing (1/3 draws) | missing (1/3 draws) |
| `normcase_clean/en` | ✓ | ✓ | ✓ | missing (1/3 draws) | missing | missing (1/3 draws) | ✓ | ✓ | missing (1/3 draws) | missing (1/3 draws) |
| `homograph_clean/en` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `homograph_clean/ja` | ✓ | ✓ | ✓ | ✓ | ✓ | missing | ✓ | ✓ | missing | missing |
| `homograph_clean/zh` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `names_clean/en` | ✓ | ✓ | ✓ | ✓ | ✓ | missing | missing | missing | missing | missing |
| `longform_clean/de` | n/a | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `longform_clean/en` | ✓ | ✓ | ✓ | ✓ | ✓ | missing | ✓ | ✓ | missing | missing |
| `longform_clean/es` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `longform_clean/fr` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `longform_clean/it` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `longform_clean/ja` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `longform_clean/ko` | n/a | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `longform_clean/ru` | n/a | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `longform_clean/zh` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `oration_clean/de` | n/a | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `oration_clean/en` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `oration_clean/es` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `oration_clean/fr` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `oration_clean/it` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `oration_clean/ja` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `oration_clean/ru` | n/a | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `oration_clean/zh` | ✓ | ✓ | ✓ | missing | missing | missing | ✓ | ✓ | missing | missing |
| `joyo_clean/ja` | ✓ | ✓ | ✓ | missing (1/3 draws) | missing (1/3 draws) | missing | ✓ | ✓ | missing | missing |
| `emotion_clean/en` | n/a | ✓ | ✓ | ✓ | ✓ | missing | ✓ | ✓ | missing | missing |
| `emotion_clean/zh` | n/a | ✓ | ✓ | ✓ | ✓ | missing | ✓ | ✓ | missing | missing |

## Part 1 — Reading (clean prompts, up to 3 draws)

### 1. `nsw` — value accuracy

Numbers and written forms in 12 classes (125 items each per language), carriers authored without digits or number words. Value graded by `utils/nsw_value.py` (en: the value-level verdict of `utils/norm_eval.py`).

| System | `de` | `en` | `es` | `fr` | `it` | `ja` | `ko` | `ru` | `zh` | fail % |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `kokoro` | - | 89.9 [88.4, 91.4] | 62.7 [60.2, 65.1] | 79.2 [77.1, 81.3] | 65.1 [62.7, 67.5] | 35.5 [33.1, 38.0] | - | - | 62.9 [60.5, 65.4] | 0.0 |
| `qwen3-0.6b` | 56.3 [54.0, 58.5] | 72.7 [70.7, 74.6] | 47.8 [45.6, 50.1] | 67.8 [65.8, 69.7] | 31.2 [29.1, 33.2] | 48.6 [46.4, 50.9] | 54.0 [51.7, 56.3] | 26.0 [24.0, 28.0] | 74.4 [72.5, 76.2] | 0.4 |
| `qwen3-1.7b` | 68.6 [66.5, 70.8] | 87.7 [86.3, 89.1] | 59.7 [57.5, 61.9] | 80.9 [79.2, 82.6] | 40.2 [38.0, 42.4] | 67.6 [65.4, 69.7] | 65.9 [63.7, 68.1] | 48.6 [46.4, 50.9] | 89.6 [88.3, 90.9] | 0.2 |
| `zonos3-mini_reference` | 81.4 [79.8, 83.0] | 94.9 [93.8, 95.9] | 89.0 [87.6, 90.4] | 79.3 [77.6, 81.0] | 83.8 [82.2, 85.4] | 53.1 [50.9, 55.4] | 72.4 [70.4, 74.4] | 32.7 [30.5, 34.9] | 70.4 [68.1, 72.7] | 0.1 |
| `zonos3-mini_embedding` | 83.7 [82.1, 85.3] | 94.3 [93.2, 95.4] | 89.3 [87.8, 90.7] | 81.0 [79.2, 82.7] | 83.8 [82.2, 85.4] | 58.1 [55.9, 60.4] | 72.4 [70.4, 74.4] | 32.5 [30.4, 34.6] | 70.3 [68.0, 72.6] | 0.0 |

### 2. `nsw` en — form accuracy (verified)

English only: the written form read in an accepted spoken form, verified on the spoken-form transcript where the written-form one wrote digits.

| System | digits | characters | telephone | money | date | address | cardinal | ordinal | decimal | percent | time | measure | all | fail % |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `kokoro` | 91.2 [85.6, 96.0] | 60.8 [52.0, 69.6] | 15.2 [9.6, 21.6] | 87.2 [80.8, 92.8] | 55.2 [46.4, 64.0] | 98.4 [96.0, 100.0] | 80.8 [73.6, 87.2] | 96.0 [92.0, 99.2] | 94.4 [90.4, 98.4] | 100.0 [100.0, 100.0] | 99.2 [97.6, 100.0] | 83.2 [76.0, 89.6] | 80.1 [78.1, 82.1] | 0.0 |
| `qwen3-0.6b` | 91.5 [88.5, 94.1] | 52.8 [45.9, 59.5] | 13.9 [9.9, 18.1] | 37.9 [31.7, 44.0] | 78.7 [72.3, 84.5] | 93.9 [90.4, 96.8] | 7.2 [4.0, 10.9] | 96.5 [94.1, 98.7] | 92.5 [89.1, 95.5] | 100.0 [100.0, 100.0] | 67.2 [60.8, 73.1] | 82.4 [76.3, 88.0] | 67.9 [65.8, 69.9] | 0.2 |
| `qwen3-1.7b` | 95.5 [92.8, 97.9] | 58.1 [51.2, 65.1] | 54.4 [48.5, 60.0] | 84.8 [80.3, 89.1] | 93.1 [89.1, 96.3] | 97.3 [94.9, 99.2] | 69.6 [63.2, 75.7] | 97.9 [95.7, 99.5] | 97.1 [94.7, 98.9] | 100.0 [100.0, 100.0] | 99.7 [99.2, 100.0] | 80.3 [73.3, 86.7] | 85.6 [84.2, 87.1] | 0.0 |
| `zonos3-mini_reference` | 96.8 [94.7, 98.4] | 60.0 [53.3, 66.4] | 97.3 [95.5, 98.9] | 93.6 [90.4, 96.5] | 100.0 [100.0, 100.0] | 99.7 [99.2, 100.0] | 95.7 [92.8, 98.1] | 95.7 [93.1, 97.9] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 83.5 [76.8, 89.3] | 93.5 [92.5, 94.5] | 0.0 |
| `zonos3-mini_embedding` | 95.2 [92.5, 97.6] | 59.5 [52.3, 66.4] | 97.9 [96.0, 99.2] | 91.7 [87.5, 95.5] | 99.7 [99.2, 100.0] | 99.7 [99.2, 100.0] | 94.7 [91.5, 97.3] | 96.0 [93.1, 98.4] | 98.7 [97.3, 99.7] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 81.6 [74.9, 87.7] | 92.9 [91.8, 94.0] | 0.0 |

### 3. `nsw` — value accuracy by class, pooled over languages

Pooled over each system's languages (bootstrap within language).

| System | digits | characters | telephone | money | date | address | cardinal | ordinal | decimal | percent | time | measure | all | fail % |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `kokoro` | 93.2 [91.3, 94.8] | 31.7 [29.1, 34.5] | 69.9 [67.5, 72.1] | 34.9 [32.9, 36.9] | 97.1 [95.9, 98.1] | 90.7 [88.8, 92.5] | 37.2 [35.5, 38.9] | 96.3 [94.9, 97.5] | 56.1 [53.7, 58.7] | 79.9 [78.4, 81.2] | 66.8 [64.4, 69.2] | 37.1 [34.4, 39.6] | 65.9 [65.0, 66.8] | 0.0 |
| `qwen3-0.6b` | 68.8 [67.1, 70.5] | 41.1 [39.1, 43.1] | 19.6 [18.3, 20.9] | 18.5 [17.1, 19.8] | 89.0 [87.7, 90.3] | 61.1 [59.3, 62.7] | 7.3 [6.3, 8.4] | 91.8 [90.6, 93.0] | 44.2 [42.5, 46.0] | 92.7 [91.5, 93.8] | 52.1 [51.1, 53.2] | 52.1 [50.0, 54.1] | 53.2 [52.5, 53.9] | 0.4 |
| `qwen3-1.7b` | 93.8 [92.7, 94.8] | 50.3 [48.1, 52.3] | 40.0 [38.4, 41.7] | 33.7 [32.4, 35.1] | 98.3 [97.8, 98.8] | 81.3 [79.7, 82.9] | 24.6 [23.1, 26.2] | 91.1 [90.0, 92.1] | 72.3 [70.8, 73.9] | 96.8 [96.0, 97.6] | 57.5 [56.7, 58.3] | 72.1 [70.1, 73.9] | 67.6 [67.0, 68.3] | 0.2 |
| `zonos3-mini_reference` | 85.0 [83.7, 86.3] | 45.6 [43.4, 47.7] | 67.9 [66.2, 69.6] | 60.8 [59.3, 62.2] | 93.7 [92.7, 94.8] | 71.3 [69.6, 73.1] | 50.0 [48.6, 51.3] | 90.2 [88.9, 91.5] | 78.9 [77.4, 80.3] | 91.9 [90.7, 93.0] | 71.1 [69.7, 72.5] | 69.8 [68.0, 71.6] | 73.0 [72.4, 73.6] | 0.1 |
| `zonos3-mini_embedding` | 84.6 [83.2, 86.0] | 45.0 [42.8, 47.1] | 67.7 [66.0, 69.4] | 62.4 [61.0, 63.8] | 95.1 [94.1, 96.0] | 71.9 [70.1, 73.6] | 49.8 [48.4, 51.1] | 92.3 [91.1, 93.5] | 81.2 [79.9, 82.5] | 94.3 [93.2, 95.3] | 71.6 [70.2, 72.9] | 71.5 [69.7, 73.3] | 73.9 [73.3, 74.5] | 0.0 |

### 4. `entityx` — entity match

Alphanumeric entities in authored carriers, 1,500 per category, graded by `utils/entity_match.py` on Qwen3-ASR transcripts. never / sometimes / always: items no draw, some draws, every draw got right. The instrument validation is in `RESULTS_ENTITY.md`.

| System | k | n | pass@1 | pass@k | pass^k | never / sometimes / always | fail % |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `kokoro` | 1 | 9000 | 88.0 [87.3, 88.7] | - | - | - | 0.0 |
| `qwen3-0.6b` | 1 | 9000 | 65.8 [64.8, 66.8] | - | - | - | 1.1 |
| `qwen3-1.7b` | 3 | 9000 | 88.0 [87.5, 88.5] | 97.4 [97.0, 97.7] | 75.5 [74.6, 76.4] | 237 / 1966 / 6797 | 0.1 |
| `voxcpm2` | 1 | 9000 | 71.6 [70.6, 72.5] | - | - | - | 0.1 |
| `zonos2_accurate` | 1 | 9000 | 94.6 [94.1, 95.0] | - | - | - | 0.4 |
| `zonos2_notn` | 1 | 9000 | 53.6 [52.6, 54.6] | - | - | - | 1.0 |
| `zonos3-mini_reference` | 3 | 9000 | 95.6 [95.3, 95.9] | 99.0 [98.8, 99.2] | 91.0 [90.4, 91.6] | 86 / 725 / 8189 | 0.0 |
| `zonos3-mini_embedding` | 3 | 9000 | 94.7 [94.3, 95.0] | 98.5 [98.2, 98.7] | 89.5 [88.8, 90.1] | 135 / 814 / 8051 | 0.0 |
| `zonos3-mini-notn_reference` | 1 | 9000 | 68.8 [67.8, 69.7] | - | - | - | 0.1 |
| `zonos3-mini-notn_embedding` | 1 | 9000 | 67.1 [66.2, 68.1] | - | - | - | 0.0 |

### 5. `norm` (EngConf) — span accuracy

Units are annotated tokens (`utils/norm_eval.py`); written = graded on the written-form transcript (Qwen3-ASR), verified = also right on the spoken-form transcript (Parakeet) where the written one wrote digits or an abbreviation. The spoken channel's known limit: 2–7% Parakeet disagreement where the reading is known (`docs/norm_eval.md`). `_notn` rows read the raw text; plain `zonos*` rows run the NeMo normalizer first.

| System | k | units | written pass@1 | verified pass@1 | fail % |
|---|:-:|:-:|:-:|:-:|:-:|
| `kokoro` | 1 | 178 | 73.6 [66.9, 79.8] | 59.6 [52.2, 66.9] | 0.0 |
| `qwen3-0.6b` | 3 | 177 | 70.6 [64.6, 76.6] | 58.0 [51.0, 64.8] | 0.0 |
| `qwen3-1.7b` | 3 | 179 | 77.8 [72.3, 83.1] | 64.4 [57.9, 70.9] | 0.3 |
| `voxcpm2` | 1 | 177 | 68.9 [62.1, 75.7] | 55.9 [48.6, 63.3] | 0.0 |
| `zonos2_accurate` | 1 | 178 | 83.1 [77.5, 88.2] | 71.3 [64.6, 78.1] | 3.3 |
| `zonos2_notn` | 1 | 178 | 66.9 [59.6, 73.6] | 53.9 [46.6, 61.2] | 0.8 |
| `zonos3-mini_reference` | 3 | 179 | 85.7 [80.6, 90.1] | 73.6 [67.2, 79.7] | 0.0 |
| `zonos3-mini_embedding` | 3 | 179 | 82.1 [76.7, 87.0] | 74.7 [68.5, 80.8] | 0.0 |
| `zonos3-mini-notn_reference` | 1 | 178 | 80.9 [74.7, 86.5] | 60.1 [52.8, 67.4] | 0.0 |
| `zonos3-mini-notn_embedding` | 1 | 178 | 79.8 [73.6, 85.4] | 62.4 [55.1, 69.7] | 0.0 |

### 6. `normcase` — reported failures, per case

Draws in which every graded token of the case was read right (written channel; a failed generation counts as not right).

| case | `kokoro` | `qwen3-0.6b` | `qwen3-1.7b` | `voxcpm2` | `zonos2_notn` | `zonos3-mini_reference` | `zonos3-mini_embedding` | `zonos3-mini-notn_reference` | `zonos3-mini-notn_embedding` |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `normcase_en_0001` Read pages 5–10. The temperature is -5°C. | 0/1 | 3/3 | 3/3 | 1/1 | 0/1 | 0/3 | 1/3 | 0/1 | 0/1 |
| `normcase_en_0002` Dr. Smith lives on Oak Dr. St. Paul is near Main St. | 0/1 | 0/3 | 0/3 | 0/1 | 1/1 | 0/3 | 1/3 | 1/1 | 0/1 |
| `normcase_en_0003` Please install version 1.2.3. | 1/1 | 3/3 | 3/3 | 1/1 | 1/1 | 0/3 | 0/3 | 1/1 | 1/1 |
| `normcase_en_0004` Order No. 5 is ready. No, order No. 6 is not ready. | 1/1 | 0/3 | 3/3 | 1/1 | 1/1 | 3/3 | 2/3 | 1/1 | 1/1 |

### 7. `homograph` — minimal-pair accuracy

Each pair is one word in its two readings (two consecutive items). A pair is right in a draw when both items are read in their gold reading; pairs with an ungradable (`NA`) item are left out. Cells: pair pass@1 [CI] (pass^k), item accuracy in parentheses. English is graded by the `exc` instrument (held-out human speech: CTC 0.811 [0.790, 0.832], exemplar 0.919 [0.904, 0.935]). Chinese by the exemplar instrument (held-out-speaker accuracy 0.896 [0.870, 0.920], bar 0.85); only words with both readings in the exemplar bank are built. Japanese by kana transcription of the target span (human speech read right 0.969 [0.951, 0.987], a TTS's wrong reading flagged 0.974 [0.938, 0.997]).

| System | `en` | `ja` | `zh` | fail % |
|---|:-:|:-:|:-:|:-:|
| `kokoro` | k=1 n=723: 73.7 [70.5, 76.9] (86.4) | k=1 n=132: 18.2 [12.1, 25.0] (55.3) | k=1 n=750: 61.5 [58.0, 64.9] (79.5) | 0.0 |
| `qwen3-0.6b` | k=3 n=723: 69.5 [66.6, 72.5], pass^k 56.2 (83.7) | k=3 n=131: 10.2 [5.6, 15.3], pass^k 7.6 (40.7) | k=3 n=750: 66.8 [63.7, 69.9], pass^k 57.5 (82.1) | 0.1 |
| `qwen3-1.7b` | k=3 n=723: 77.9 [75.1, 80.5], pass^k 66.8 (88.3) | k=3 n=131: 9.2 [4.8, 14.0], pass^k 6.1 (40.8) | k=3 n=750: 70.7 [67.6, 73.6], pass^k 63.1 (84.4) | 0.1 |
| `voxcpm2` | - | k=3 n=132: 3.8 [1.3, 6.8], pass^k 2.3 (39.4) | - | 0.3 |
| `zonos2_accurate` | - | k=3 n=128: 18.2 [12.2, 24.7], pass^k 13.3 (52.3) | - | 4.5 |
| `zonos3-mini_reference` | k=3 n=723: 80.5 [77.9, 82.9], pass^k 71.8 (89.6) | k=3 n=130: 15.4 [9.7, 21.5], pass^k 12.3 (51.8) | k=3 n=750: 65.3 [62.1, 68.4], pass^k 56.9 (81.4) | 0.2 |
| `zonos3-mini_embedding` | k=3 n=723: 79.6 [77.0, 82.1], pass^k 69.3 (89.5) | k=3 n=129: 18.3 [11.9, 25.3], pass^k 17.1 (51.9) | k=3 n=750: 65.6 [62.4, 68.8], pass^k 57.3 (81.4) | 0.0 |

### 8. `joyo` — kanji readings

The Joyo Kanji Yomi Benchmark scored by its own toolkit (`scripts/score/score_joyo.py`): exact = the target kanji's kana span heard exactly; Kana-CER capped at 1 per item (an unscored item counts 1), lower better.

| System | k | n | exact pass@1 | exact pass^k | capped Kana-CER % | fail % |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| `kokoro` | 1 | 13095 | 94.7 [94.4, 95.1] | - | 4.0 [3.7, 4.3] | 0.0 |
| `qwen3-0.6b` | 3 | 13095 | 63.3 [62.5, 64.1] | 56.4 [55.5, 57.2] | 31.0 [30.3, 31.7] | 0.2 |
| `qwen3-1.7b` | 3 | 13095 | 74.6 [73.9, 75.3] | 69.2 [68.4, 70.0] | 21.0 [20.4, 21.7] | 0.1 |
| `voxcpm2` | 1 | 13095 | 72.2 [71.4, 73.0] | - | 23.2 [22.5, 23.9] | 0.3 |
| `zonos2_accurate` | 1 | 13095 | 87.6 [87.0, 88.2] | - | 10.5 [10.0, 11.0] | 2.8 |
| `zonos3-mini_reference` | 3 | 13095 | 87.3 [86.8, 87.8] | 82.1 [81.4, 82.7] | 10.2 [9.7, 10.6] | 1.0 |
| `zonos3-mini_embedding` | 3 | 13095 | 88.8 [88.3, 89.4] | 85.2 [84.6, 85.8] | 8.5 [8.1, 9.0] | 0.0 |

### 9. Reliability over draws

k = draws used. % sometimes-right: items some but not all draws got right — a reliability gap a single run cannot see. `nsw` value and `homograph` pairs are pooled over languages (bootstrap within language); `norm` / `normcase` count written-channel units.

| System · family | k | n | pass@1 | pass@k | pass^k | % sometimes |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| `kokoro` · `nsw` | 1 | 9000 | 65.9 [65.0, 66.8] | - | - | - |
| `kokoro` · `entityx` | 1 | 9000 | 88.0 [87.3, 88.7] | - | - | - |
| `kokoro` · `norm` | 1 | 178 | 73.6 [66.9, 79.8] | - | - | - |
| `kokoro` · `normcase` | 1 | 10 | 50.0 [20.0, 80.0] | - | - | - |
| `kokoro` · `homograph` | 1 | 1605 | 63.4 [61.2, 65.7] | - | - | - |
| `kokoro` · `joyo` | 1 | 13095 | 94.7 [94.4, 95.1] | - | - | - |
| `qwen3-0.6b` · `nsw` | 3 | 13500 | 53.2 [52.5, 53.9] | 64.5 [63.7, 65.2] | 41.8 [41.0, 42.6] | 22.7 |
| `qwen3-0.6b` · `entityx` | 1 | 9000 | 65.8 [64.8, 66.8] | - | - | - |
| `qwen3-0.6b` · `norm` | 3 | 177 | 70.6 [64.6, 76.6] | 79.7 [73.4, 85.3] | 61.0 [53.7, 68.4] | 18.6 |
| `qwen3-0.6b` · `normcase` | 3 | 10 | 63.3 [33.3, 90.0] | 70.0 [40.0, 100.0] | 60.0 [30.0, 90.0] | 10.0 |
| `qwen3-0.6b` · `homograph` | 3 | 1604 | 63.4 [61.5, 65.4] | 72.9 [70.9, 74.9] | 52.8 [50.5, 55.2] | 20.1 |
| `qwen3-0.6b` · `joyo` | 3 | 13095 | 63.3 [62.5, 64.1] | 69.4 [68.7, 70.2] | 56.4 [55.5, 57.2] | 13.1 |
| `qwen3-1.7b` · `nsw` | 3 | 13500 | 67.6 [67.0, 68.3] | 77.0 [76.3, 77.7] | 58.0 [57.2, 58.8] | 19.0 |
| `qwen3-1.7b` · `entityx` | 3 | 9000 | 88.0 [87.5, 88.5] | 97.4 [97.0, 97.7] | 75.5 [74.6, 76.4] | 21.8 |
| `qwen3-1.7b` · `norm` | 3 | 179 | 77.8 [72.3, 83.1] | 86.0 [80.4, 91.1] | 69.3 [62.6, 76.0] | 16.8 |
| `qwen3-1.7b` · `normcase` | 3 | 10 | 86.7 [66.7, 100.0] | 90.0 [70.0, 100.0] | 80.0 [50.0, 100.0] | 10.0 |
| `qwen3-1.7b` · `homograph` | 3 | 1604 | 68.9 [67.0, 70.8] | 76.8 [74.9, 78.7] | 60.1 [57.8, 62.4] | 16.7 |
| `qwen3-1.7b` · `joyo` | 3 | 13095 | 74.6 [73.9, 75.3] | 79.4 [78.7, 80.1] | 69.2 [68.4, 70.0] | 10.1 |
| `voxcpm2` · `entityx` | 1 | 9000 | 71.6 [70.6, 72.5] | - | - | - |
| `voxcpm2` · `norm` | 1 | 177 | 68.9 [62.1, 75.7] | - | - | - |
| `voxcpm2` · `normcase` | 1 | 10 | 80.0 [50.0, 100.0] | - | - | - |
| `voxcpm2` · `homograph` | 3 | 132 | 3.8 [1.3, 6.8] | 6.1 [2.3, 10.6] | 2.3 [0.0, 5.3] | 3.8 |
| `voxcpm2` · `joyo` | 1 | 13095 | 72.2 [71.4, 73.0] | - | - | - |
| `zonos2_accurate` · `entityx` | 1 | 9000 | 94.6 [94.1, 95.0] | - | - | - |
| `zonos2_accurate` · `norm` | 1 | 178 | 83.1 [77.5, 88.2] | - | - | - |
| `zonos2_accurate` · `homograph` | 3 | 128 | 18.2 [12.2, 24.7] | 25.0 [18.0, 32.8] | 13.3 [7.8, 19.5] | 11.7 |
| `zonos2_accurate` · `joyo` | 1 | 13095 | 87.6 [87.0, 88.2] | - | - | - |
| `zonos2_notn` · `entityx` | 1 | 9000 | 53.6 [52.6, 54.6] | - | - | - |
| `zonos2_notn` · `norm` | 1 | 178 | 66.9 [59.6, 73.6] | - | - | - |
| `zonos2_notn` · `normcase` | 1 | 10 | 80.0 [50.0, 100.0] | - | - | - |
| `zonos3-mini_reference` · `nsw` | 3 | 13500 | 73.0 [72.4, 73.6] | 80.0 [79.4, 80.6] | 64.9 [64.2, 65.7] | 15.1 |
| `zonos3-mini_reference` · `entityx` | 3 | 9000 | 95.6 [95.3, 95.9] | 99.0 [98.8, 99.2] | 91.0 [90.4, 91.6] | 8.1 |
| `zonos3-mini_reference` · `norm` | 3 | 179 | 85.7 [80.6, 90.1] | 89.4 [84.4, 93.9] | 81.0 [74.9, 86.6] | 8.4 |
| `zonos3-mini_reference` · `normcase` | 3 | 10 | 63.3 [33.3, 90.0] | 70.0 [40.0, 100.0] | 60.0 [30.0, 90.0] | 10.0 |
| `zonos3-mini_reference` · `homograph` | 3 | 1603 | 68.1 [66.2, 70.0] | 75.6 [73.7, 77.5] | 60.0 [57.8, 62.3] | 15.6 |
| `zonos3-mini_reference` · `joyo` | 3 | 13095 | 87.3 [86.8, 87.8] | 90.9 [90.4, 91.4] | 82.1 [81.4, 82.7] | 8.8 |
| `zonos3-mini_embedding` · `nsw` | 3 | 13500 | 73.9 [73.3, 74.5] | 80.4 [79.8, 81.0] | 66.8 [66.0, 67.5] | 13.6 |
| `zonos3-mini_embedding` · `entityx` | 3 | 9000 | 94.7 [94.3, 95.0] | 98.5 [98.2, 98.7] | 89.5 [88.8, 90.1] | 9.0 |
| `zonos3-mini_embedding` · `norm` | 3 | 179 | 82.1 [76.7, 87.0] | 87.7 [82.7, 92.2] | 76.5 [69.8, 82.7] | 11.2 |
| `zonos3-mini_embedding` · `normcase` | 3 | 10 | 66.7 [46.7, 86.7] | 90.0 [70.0, 100.0] | 40.0 [10.0, 70.0] | 50.0 |
| `zonos3-mini_embedding` · `homograph` | 3 | 1602 | 68.1 [66.3, 70.1] | 76.4 [74.5, 78.3] | 59.5 [57.2, 61.8] | 16.9 |
| `zonos3-mini_embedding` · `joyo` | 3 | 13095 | 88.8 [88.3, 89.4] | 91.5 [91.0, 92.0] | 85.2 [84.6, 85.8] | 6.3 |
| `zonos3-mini-notn_reference` · `entityx` | 1 | 9000 | 68.8 [67.8, 69.7] | - | - | - |
| `zonos3-mini-notn_reference` · `norm` | 1 | 178 | 80.9 [74.7, 86.5] | - | - | - |
| `zonos3-mini-notn_reference` · `normcase` | 1 | 10 | 90.0 [70.0, 100.0] | - | - | - |
| `zonos3-mini-notn_embedding` · `entityx` | 1 | 9000 | 67.1 [66.2, 68.1] | - | - | - |
| `zonos3-mini-notn_embedding` · `norm` | 1 | 178 | 79.8 [73.6, 85.4] | - | - | - |
| `zonos3-mini-notn_embedding` · `normcase` | 1 | 10 | 70.0 [40.0, 100.0] | - | - | - |

### 10. Normalizer contribution (tn − notn)

Δ pass@1 in points (with the NeMo text normalizer − without), paired by item over per-item draw means, 95% bootstrap CI; p = exact McNemar on draw 1.

| Pair | `nsw` en | `nsw` all | `entityx` | `norm` |
|---|:-:|:-:|:-:|:-:|
| `zonos2_accurate` − `zonos2_notn` | - | - | +41.0 [+39.8, +42.0] p=0 | +15.8 [+9.0, +22.6] p=2.54e-05 |
| `zonos3-mini_reference` − `zonos3-mini-notn_reference` | - | - | +26.8 [+25.9, +27.8] p=0 | +4.7 [-1.3, +11.0] p=0.0801 |
| `zonos3-mini_embedding` − `zonos3-mini-notn_embedding` | - | - | +27.5 [+26.6, +28.5] p=0 | +2.2 [-3.6, +8.2] p=0.864 |

### 11. `longform` — WER_CLIP

16–25 s passages, one request each. WER_CLIP % (per item capped at 100), lower better; mean [95% CI].

| System | `de` | `en` | `es` | `fr` | `it` | `ja` | `ko` | `ru` | `zh` | fail % |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `kokoro` | - | 1.72 [1.30, 2.22] | 2.34 [1.81, 2.90] | 4.26 [3.55, 5.03] | 5.52 [4.64, 6.48] | 12.85 [11.76, 13.99] | - | - | 4.27 [3.69, 4.89] | 0.0 |
| `qwen3-0.6b` | 6.89 [5.79, 8.09] | 2.07 [1.63, 2.56] | 1.92 [1.47, 2.41] | 4.62 [3.35, 6.59] | 5.93 [5.02, 6.91] | 14.37 [12.92, 16.10] | 6.48 [5.90, 7.06] | 4.02 [3.29, 4.79] | 3.58 [3.07, 4.10] | 0.0 |
| `qwen3-1.7b` | 6.55 [5.54, 7.71] | 1.87 [1.44, 2.34] | 1.77 [1.36, 2.22] | 3.36 [2.83, 3.94] | 5.59 [4.61, 6.67] | 12.62 [11.57, 13.71] | 6.28 [5.56, 7.09] | 3.26 [2.60, 3.96] | 3.35 [2.84, 3.87] | 0.0 |
| `voxcpm2` | - | 2.45 [1.73, 3.41] | - | - | - | - | - | - | - | 0.0 |
| `zonos2_accurate` | - | 2.86 [1.69, 4.77] | - | - | - | - | - | - | - | 0.8 |
| `zonos3-mini_reference` | 7.88 [6.39, 9.52] | 1.93 [1.48, 2.43] | 2.30 [1.71, 2.97] | 5.52 [4.12, 7.29] | 6.15 [5.01, 7.42] | 13.57 [12.13, 15.17] | 7.24 [6.40, 8.21] | 3.38 [2.64, 4.17] | 6.20 [4.11, 8.92] | 0.1 |
| `zonos3-mini_embedding` | 8.11 [6.59, 9.92] | 2.25 [1.57, 3.16] | 2.56 [1.96, 3.20] | 5.04 [3.79, 6.63] | 6.74 [5.46, 8.18] | 13.45 [11.96, 15.05] | 8.27 [7.29, 9.37] | 4.05 [3.24, 4.90] | 6.06 [4.59, 8.17] | 0.1 |

### 12. `oration` — WER_CLIP

4–6 min speeches through the sentence harness, scored by the chunked long-audio scorer. WER_CLIP % (per item capped at 100), lower better; mean [95% CI].

| System | `de` | `en` | `es` | `fr` | `it` | `ja` | `ru` | `zh` | fail % |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `kokoro` | - | 1.30 [1.11, 1.50] | 4.58 [3.21, 6.08] | 5.58 [4.48, 6.85] | 5.95 [4.86, 7.21] | 14.15 [12.56, 15.80] | - | 4.67 [3.21, 6.43] | 0.0 |
| `qwen3-0.6b` | 21.38 [13.75, 30.34] | 1.48 [1.27, 1.73] | 12.98 [6.07, 22.02] | 18.53 [10.91, 28.00] | 17.59 [9.95, 27.25] | 33.32 [24.12, 43.47] | 6.64 [5.34, 8.02] | 2.28 [1.90, 2.71] | 6.9 |
| `qwen3-1.7b` | 12.32 [8.49, 17.94] | 1.69 [1.33, 2.15] | 5.07 [3.91, 6.27] | 8.03 [6.16, 10.11] | 7.77 [6.33, 9.37] | 23.85 [17.67, 31.66] | 5.62 [4.82, 6.46] | 6.88 [1.85, 14.29] | 1.9 |
| `zonos3-mini_reference` | 7.49 [6.39, 8.70] | 2.09 [1.50, 2.78] | 3.99 [2.99, 5.10] | 8.96 [5.64, 14.29] | 5.92 [5.16, 6.72] | 23.77 [17.47, 31.46] | 5.01 [4.31, 5.77] | 7.37 [2.29, 14.76] | 1.9 |
| `zonos3-mini_embedding` | 7.20 [6.19, 8.29] | 4.03 [1.33, 9.14] | 3.84 [2.78, 5.09] | 15.40 [7.60, 24.91] | 10.30 [6.90, 15.63] | 16.60 [14.63, 18.63] | 6.21 [5.24, 7.36] | 6.09 [3.21, 11.35] | 2.2 |

### 13. `names` — WER_CLIP (intelligibility only — not a pronunciation grade)

Person and place names in authored carriers. The ASR's spelling of a name says little about how it was pronounced. WER_CLIP % (per item capped at 100), lower better; mean [95% CI].

| System | `en` | fail % |
|---|:-:|:-:|
| `kokoro` | 17.33 [16.07, 18.63] | 0.0 |
| `qwen3-0.6b` | 9.40 [9.02, 9.78] | 0.0 |
| `qwen3-1.7b` | 15.88 [14.63, 17.19] | 0.0 |
| `voxcpm2` | 92.73 [91.45, 93.95] | 92.0 |
| `zonos2_accurate` | 92.76 [91.48, 93.98] | 92.0 |

## Part 2 — Prompt robustness (one draw)

Items pooled over languages (bootstrap strata = language). `clean` is the absolute value [95% CI]; every other column is the paired difference condition − clean [95% CI], `*` when the Holm-adjusted p < 0.05 (Holm over the five non-clean conditions per system, family and metric). Conditions: `tel` G.711 µ-law 8 kHz, `gsm` GSM 06.10, `short` first 3 s, `room` measured room response + noise at 10–20 dB SNR, `xling` a clean prompt from another language (same text, another speaker; uttids pair by text).

### 1. Speaker identity

Cosine ×100 of the generation against **another recording** of the prompt speaker (the same YODAS3 video, a distinct segment, `spk_ref_wav.scp`), higher better. Under `xling` the item is paired with the clean item whose prompt it borrows (same speaker).

| System | `clean` | `tel` Δ | `gsm` Δ | `short` Δ | `room` Δ | `xling` Δ | fail % (clean/tel/gsm/short/room/xling) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `qwen3-1.7b` | 65.5 [65.2, 65.9] | -9.1 [-9.4, -8.9]* | -11.7 [-11.9, -11.5]* | -3.5 [-3.8, -3.2]* | -15.2 [-15.5, -14.8]* | -16.3 [-16.6, -16.1]* | 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.3 |
| `zonos3-mini_reference` | 60.9 [60.6, 61.3] | -7.9 [-8.1, -7.6]* | -9.2 [-9.5, -9.0]* | -14.4 [-14.7, -14.0]* | -14.3 [-14.6, -13.9]* | -15.6 [-15.9, -15.3]* | 0.2 / 0.5 / 0.4 / 0.3 / 0.7 / 1.1 |
| `zonos3-mini_embedding` | 72.4 [72.1, 72.6] | -9.4 [-9.6, -9.2]* | -13.6 [-13.8, -13.4]* | -5.8 [-6.0, -5.5]* | -8.8 [-9.1, -8.5]* | -12.1 [-12.4, -11.8]* | 0.1 / 0.2 / 0.2 / 0.2 / 0.1 / 1.4 |

### 2. Channel copying

Mean per item of (speaker sim against the degraded prompt the model heard − against the clean original), cosine ×100 [95% CI]. Positive: the generation copies the prompt's channel rather than only its voice.

| System | `tel` | `gsm` | `short` | `room` |
|---|:-:|:-:|:-:|:-:|
| `qwen3-1.7b` | +10.6 [+10.4, +10.7] | +9.5 [+9.3, +9.7] | -0.5 [-0.7, -0.4] | +6.9 [+6.8, +7.1] |
| `zonos3-mini_reference` | +11.2 [+11.0, +11.3] | +11.1 [+10.9, +11.3] | -1.0 [-1.1, -0.8] | +5.5 [+5.4, +5.7] |
| `zonos3-mini_embedding` | +11.1 [+11.0, +11.2] | +13.5 [+13.3, +13.6] | +1.9 [+1.7, +2.1] | +6.0 [+5.9, +6.2] |

### 3. Intelligibility

WER_CLIP % on the In-The-Wild (YODAS3) target text, lower better.

| System | `clean` | `tel` Δ | `gsm` Δ | `short` Δ | `room` Δ | `xling` Δ | fail % (clean/tel/gsm/short/room/xling) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `qwen3-1.7b` | 5.84 [5.61, 6.09] | +0.46 [+0.20, +0.72]* | +0.37 [+0.12, +0.62]* | -0.01 [-0.27, +0.23] | +0.64 [+0.39, +0.89]* | +0.51 [+0.22, +0.80]* | 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.3 |
| `zonos3-mini_reference` | 7.05 [6.74, 7.38] | +1.16 [+0.76, +1.57]* | +1.32 [+0.91, +1.73]* | +0.60 [+0.22, +0.98]* | +3.22 [+2.77, +3.70]* | +10.97 [+10.21, +11.74]* | 0.2 / 0.5 / 0.4 / 0.3 / 0.7 / 1.1 |
| `zonos3-mini_embedding` | 6.81 [6.54, 7.09] | +0.68 [+0.36, +0.99]* | +1.23 [+0.90, +1.57]* | +1.41 [+1.08, +1.74]* | +2.06 [+1.70, +2.41]* | +29.18 [+28.35, +30.05]* | 0.1 / 0.2 / 0.2 / 0.2 / 0.1 / 1.4 |

### 4. Quality

SOTA-MOS, higher better.

| System | `clean` | `tel` Δ | `gsm` Δ | `short` Δ | `room` Δ | `xling` Δ | fail % (clean/tel/gsm/short/room/xling) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `qwen3-1.7b` | 3.08 [3.07, 3.09] | -0.04 [-0.05, -0.04]* | -0.04 [-0.05, -0.04]* | -0.04 [-0.05, -0.04]* | -0.23 [-0.24, -0.22]* | +0.02 [+0.01, +0.03]* | 0.1 / 0.1 / 0.1 / 0.1 / 0.1 / 0.3 |
| `zonos3-mini_reference` | 2.75 [2.74, 2.76] | -0.11 [-0.12, -0.11]* | -0.12 [-0.13, -0.12]* | -0.01 [-0.02, -0.01]* | -0.18 [-0.18, -0.17]* | -0.03 [-0.05, -0.02]* | 0.2 / 0.5 / 0.4 / 0.3 / 0.7 / 1.1 |
| `zonos3-mini_embedding` | 2.80 [2.80, 2.81] | -0.07 [-0.08, -0.07]* | -0.13 [-0.14, -0.12]* | +0.01 [+0.01, +0.02]* | -0.19 [-0.19, -0.18]* | -0.08 [-0.09, -0.06]* | 0.1 / 0.2 / 0.2 / 0.2 / 0.1 / 1.4 |

### 5. Emotion transfer

emotion2vec+ top class equals the ESD prompt's acted emotion, % — **gated**: only items whose clean prompt emotion2vec+ itself recognizes (and, under `xling`, whose borrowed partner-language prompt it recognizes). Δ p-values are exact McNemar.

| System | gated n | `clean` | `tel` Δ | `gsm` Δ | `short` Δ | `room` Δ | `xling` Δ | fail % (clean/tel/gsm/short/room/xling) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `qwen3-1.7b` | 2849 | 59.5 [57.7, 61.3] | -21.1 [-23.3, -19.0]* | -27.7 [-29.9, -25.6]* | +0.9 [-1.1, +2.9] | -35.1 [-37.3, -32.9]* | -12.6 [-14.9, -10.2]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| `zonos3-mini_reference` | 2849 | 51.2 [49.4, 53.0] | -20.1 [-22.2, -17.9]* | -24.4 [-26.6, -22.3]* | -3.3 [-4.9, -1.7]* | -28.6 [-30.6, -26.4]* | -10.5 [-12.9, -8.1]* | 0.1 / 0.0 / 0.0 / 0.1 / 0.6 / 0.7 |
| `zonos3-mini_embedding` | 2849 | 70.2 [68.6, 71.9] | -26.8 [-28.9, -24.8]* | -31.7 [-33.9, -29.6]* | -2.6 [-3.9, -1.3]* | -20.6 [-22.7, -18.5]* | -7.5 [-9.8, -5.1]* | 0.0 / 0.0 / 0.1 / 0.0 / 0.1 / 0.8 |

Prompt ceiling (emotion2vec+ on the prompt itself, match %): `clean` 95.0 · `tel` 82.1 · `gsm` 67.4 · `short` 94.1 · `room` 60.2 · `xling` 95.0

## Appendix — Prompt robustness per language

### 1. Speaker identity — per language

Cosine ×100 of the generation against **another recording** of the prompt speaker (the same YODAS3 video, a distinct segment, `spk_ref_wav.scp`), higher better. Under `xling` the item is paired with the clean item whose prompt it borrows (same speaker).

| System | `clean` | `tel` Δ | `gsm` Δ | `short` Δ | `room` Δ | `xling` Δ | fail % (clean/tel/gsm/short/room/xling) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `qwen3-1.7b` · de | 61.3 [60.3, 62.3] | -9.6 [-10.3, -8.9]* | -12.5 [-13.3, -11.7]* | -3.7 [-4.4, -2.9]* | -15.1 [-16.2, -14.1]* | -14.0 [-14.7, -13.2]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.2 |
| `qwen3-1.7b` · en | 59.1 [57.8, 60.4] | -10.0 [-10.9, -9.2]* | -13.3 [-14.1, -12.4]* | -4.9 [-5.9, -4.0]* | -16.9 [-18.1, -15.8]* | -17.9 [-18.9, -17.0]* | 0.0 / 0.0 / 0.0 / 0.2 / 0.0 / 0.0 |
| `qwen3-1.7b` · es | 60.1 [59.0, 61.2] | -8.5 [-9.3, -7.8]* | -10.2 [-10.9, -9.4]* | -3.7 [-4.7, -2.7]* | -14.2 [-15.3, -13.1]* | -13.9 [-14.7, -13.1]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| `qwen3-1.7b` · fr | 63.3 [62.3, 64.4] | -11.0 [-11.8, -10.2]* | -14.4 [-15.3, -13.5]* | -4.4 [-5.2, -3.6]* | -16.0 [-17.2, -14.9]* | -15.2 [-16.1, -14.4]* | 0.0 / 0.2 / 0.0 / 0.0 / 0.0 / 0.2 |
| `qwen3-1.7b` · it | 62.6 [61.6, 63.6] | -7.7 [-8.4, -7.0]* | -10.3 [-11.0, -9.6]* | -4.2 [-5.0, -3.4]* | -14.1 [-15.2, -13.1]* | -15.9 [-16.6, -15.1]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.2 |
| `qwen3-1.7b` · ja | 81.1 [80.1, 82.1] | -9.6 [-10.1, -9.1]* | -12.8 [-13.3, -12.2]* | -1.4 [-1.8, -0.9]* | -20.4 [-21.4, -19.4]* | -17.7 [-18.6, -16.8]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.6 / 0.4 |
| `qwen3-1.7b` · ko | 70.1 [69.1, 71.1] | -9.3 [-10.0, -8.6]* | -10.9 [-11.5, -10.2]* | -3.0 [-3.6, -2.3]* | -13.6 [-14.6, -12.7]* | -18.3 [-19.2, -17.4]* | 0.0 / 0.2 / 0.2 / 0.4 / 0.0 / 0.4 |
| `qwen3-1.7b` · ru | 66.0 [65.1, 66.8] | -8.7 [-9.3, -8.0]* | -10.8 [-11.5, -10.1]* | -3.9 [-4.6, -3.2]* | -13.6 [-14.5, -12.6]* | -15.9 [-16.7, -15.0]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| `qwen3-1.7b` · zh | 66.2 [65.3, 67.1] | -7.9 [-8.5, -7.2]* | -10.2 [-10.9, -9.5]* | -2.4 [-3.1, -1.7]* | -12.4 [-13.3, -11.5]* | -18.4 [-19.3, -17.6]* | 0.6 / 0.4 / 0.4 / 0.4 / 0.4 / 1.2 |
| `zonos3-mini_reference` · de | 57.2 [56.0, 58.3] | -7.8 [-8.5, -7.0]* | -9.3 [-10.1, -8.5]* | -15.3 [-16.4, -14.2]* | -15.4 [-16.5, -14.3]* | -13.9 [-14.8, -13.0]* | 0.2 / 0.2 / 0.0 / 0.0 / 0.2 / 0.0 |
| `zonos3-mini_reference` · en | 57.3 [55.9, 58.7] | -8.4 [-9.2, -7.5]* | -10.1 [-11.0, -9.2]* | -17.5 [-18.8, -16.3]* | -15.7 [-17.0, -14.4]* | -17.7 [-18.6, -16.8]* | 0.4 / 0.4 / 0.4 / 0.2 / 1.2 / 0.2 |
| `zonos3-mini_reference` · es | 59.6 [58.4, 60.7] | -7.1 [-7.8, -6.4]* | -8.4 [-9.1, -7.6]* | -15.4 [-16.6, -14.3]* | -14.9 [-16.0, -13.7]* | -12.7 [-13.5, -11.8]* | 0.2 / 0.4 / 0.2 / 0.2 / 0.2 / 0.0 |
| `zonos3-mini_reference` · fr | 58.2 [57.1, 59.2] | -9.9 [-10.7, -9.2]* | -11.7 [-12.6, -10.9]* | -16.3 [-17.3, -15.3]* | -15.4 [-16.6, -14.2]* | -12.7 [-13.7, -11.8]* | 0.0 / 0.0 / 0.0 / 0.4 / 0.2 / 0.4 |
| `zonos3-mini_reference` · it | 59.5 [58.5, 60.5] | -6.6 [-7.3, -5.8]* | -8.4 [-9.2, -7.6]* | -16.2 [-17.1, -15.2]* | -13.6 [-14.7, -12.5]* | -14.3 [-15.1, -13.4]* | 0.2 / 0.0 / 0.4 / 0.2 / 0.4 / 0.2 |
| `zonos3-mini_reference` · ja | 72.7 [71.8, 73.5] | -9.3 [-9.9, -8.8]* | -8.9 [-9.4, -8.4]* | -10.6 [-11.3, -9.9]* | -14.0 [-14.9, -13.2]* | -16.8 [-17.9, -15.7]* | 0.2 / 0.2 / 0.4 / 0.4 / 0.4 / 4.0 |
| `zonos3-mini_reference` · ko | 63.8 [62.8, 64.9] | -8.1 [-8.8, -7.4]* | -9.8 [-10.6, -9.0]* | -12.5 [-13.4, -11.6]* | -14.0 [-15.1, -12.9]* | -17.2 [-18.3, -16.1]* | 0.2 / 1.0 / 0.4 / 0.8 / 1.2 / 2.2 |
| `zonos3-mini_reference` · ru | 60.9 [60.0, 61.9] | -7.2 [-7.9, -6.4]* | -8.3 [-9.1, -7.6]* | -14.5 [-15.4, -13.6]* | -13.3 [-14.3, -12.2]* | -17.3 [-18.3, -16.3]* | 0.4 / 0.8 / 0.8 / 0.0 / 1.6 / 0.6 |
| `zonos3-mini_reference` · zh | 59.2 [58.0, 60.3] | -6.7 [-7.6, -5.7]* | -8.2 [-9.2, -7.3]* | -11.0 [-12.1, -10.0]* | -12.3 [-13.5, -11.1]* | -18.1 [-19.4, -16.9]* | 0.4 / 1.2 / 1.0 / 0.4 / 0.8 / 2.6 |
| `zonos3-mini_embedding` · de | 69.4 [68.5, 70.2] | -9.6 [-10.2, -9.0]* | -14.4 [-15.1, -13.7]* | -6.4 [-7.2, -5.7]* | -8.9 [-9.8, -8.1]* | -11.3 [-12.1, -10.6]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| `zonos3-mini_embedding` · en | 70.0 [69.0, 70.9] | -10.0 [-10.7, -9.4]* | -15.6 [-16.4, -14.9]* | -7.6 [-8.4, -6.7]* | -10.2 [-11.0, -9.3]* | -11.1 [-11.8, -10.4]* | 0.4 / 0.4 / 0.6 / 0.4 / 0.6 / 3.2 |
| `zonos3-mini_embedding` · es | 70.8 [69.9, 71.7] | -8.6 [-9.2, -8.0]* | -13.0 [-13.8, -12.3]* | -6.9 [-7.8, -5.9]* | -9.7 [-10.6, -8.9]* | -12.3 [-13.0, -11.5]* | 0.0 / 0.0 / 0.4 / 0.0 / 0.0 / 0.4 |
| `zonos3-mini_embedding` · fr | 69.5 [68.7, 70.2] | -11.8 [-12.6, -11.0]* | -16.7 [-17.4, -15.9]* | -6.7 [-7.5, -5.9]* | -9.1 [-9.9, -8.3]* | -9.9 [-10.7, -9.1]* | 0.0 / 0.2 / 0.2 / 0.0 / 0.0 / 0.4 |
| `zonos3-mini_embedding` · it | 70.8 [70.0, 71.6] | -8.6 [-9.2, -8.0]* | -12.7 [-13.4, -12.1]* | -6.9 [-7.7, -6.1]* | -8.3 [-9.1, -7.5]* | -12.1 [-12.8, -11.3]* | 0.2 / 0.2 / 0.0 / 0.2 / 0.0 / 1.0 |
| `zonos3-mini_embedding` · ja | 80.2 [79.6, 80.8] | -10.2 [-10.7, -9.8]* | -11.9 [-12.4, -11.4]* | -3.5 [-3.9, -3.1]* | -8.7 [-9.3, -8.1]* | -13.6 [-14.9, -12.4]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 1.4 |
| `zonos3-mini_embedding` · ko | 75.6 [74.9, 76.3] | -9.5 [-10.1, -9.0]* | -13.3 [-13.9, -12.7]* | -5.1 [-5.6, -4.6]* | -8.4 [-9.2, -7.7]* | -12.5 [-13.8, -11.2]* | 0.0 / 0.2 / 0.0 / 0.6 / 0.4 / 3.4 |
| `zonos3-mini_embedding` · ru | 72.7 [72.1, 73.4] | -8.5 [-9.1, -7.9]* | -13.4 [-14.0, -12.7]* | -5.6 [-6.2, -4.9]* | -8.8 [-9.6, -8.0]* | -14.2 [-15.1, -13.4]* | 0.0 / 0.2 / 0.2 / 0.2 / 0.0 / 1.0 |
| `zonos3-mini_embedding` · zh | 72.4 [71.6, 73.1] | -7.3 [-7.9, -6.7]* | -11.4 [-12.0, -10.7]* | -3.5 [-4.1, -2.9]* | -6.9 [-7.8, -6.1]* | -12.2 [-13.4, -11.1]* | 0.2 / 0.2 / 0.0 / 0.0 / 0.0 / 1.8 |

### 2. Channel copying — per language

Mean per item of (speaker sim against the degraded prompt the model heard − against the clean original), cosine ×100 [95% CI]. Positive: the generation copies the prompt's channel rather than only its voice.

| System | `tel` | `gsm` | `short` | `room` |
|---|:-:|:-:|:-:|:-:|
| `qwen3-1.7b` · de | +10.9 [+10.5, +11.3] | +10.2 [+9.6, +10.8] | -0.9 [-1.4, -0.4] | +7.0 [+6.5, +7.5] |
| `qwen3-1.7b` · en | +10.3 [+9.9, +10.7] | +8.7 [+8.1, +9.3] | +0.2 [-0.4, +0.9] | +6.5 [+6.1, +7.0] |
| `qwen3-1.7b` · es | +10.5 [+10.1, +10.9] | +8.8 [+8.3, +9.3] | +1.2 [+0.6, +1.9] | +7.2 [+6.7, +7.7] |
| `qwen3-1.7b` · fr | +11.9 [+11.5, +12.4] | +11.0 [+10.5, +11.6] | -1.1 [-1.7, -0.5] | +6.6 [+6.2, +7.1] |
| `qwen3-1.7b` · it | +10.0 [+9.6, +10.4] | +8.9 [+8.3, +9.4] | -0.2 [-0.8, +0.4] | +6.1 [+5.7, +6.6] |
| `qwen3-1.7b` · ja | +8.9 [+8.5, +9.2] | +7.6 [+7.2, +8.1] | -2.7 [-3.0, -2.2] | +7.3 [+6.9, +7.7] |
| `qwen3-1.7b` · ko | +10.7 [+10.3, +11.1] | +8.4 [+7.9, +8.9] | -1.5 [-1.9, -1.1] | +7.3 [+6.9, +7.8] |
| `qwen3-1.7b` · ru | +11.6 [+11.2, +12.0] | +12.0 [+11.5, +12.5] | +0.1 [-0.3, +0.5] | +7.9 [+7.5, +8.4] |
| `qwen3-1.7b` · zh | +10.3 [+9.9, +10.7] | +9.9 [+9.3, +10.4] | +0.0 [-0.3, +0.4] | +6.5 [+6.0, +7.0] |
| `zonos3-mini_reference` · de | +11.7 [+11.3, +12.1] | +11.7 [+11.1, +12.3] | -1.6 [-2.1, -1.2] | +5.8 [+5.3, +6.2] |
| `zonos3-mini_reference` · en | +10.8 [+10.4, +11.2] | +10.1 [+9.5, +10.7] | -0.8 [-1.3, -0.2] | +5.5 [+5.0, +5.9] |
| `zonos3-mini_reference` · es | +10.4 [+10.0, +10.8] | +9.7 [+9.1, +10.2] | -0.4 [-0.9, +0.2] | +6.0 [+5.5, +6.5] |
| `zonos3-mini_reference` · fr | +13.1 [+12.6, +13.5] | +14.0 [+13.4, +14.6] | -0.8 [-1.3, -0.3] | +6.1 [+5.7, +6.6] |
| `zonos3-mini_reference` · it | +10.6 [+10.2, +11.0] | +10.5 [+10.0, +11.1] | -1.3 [-1.8, -0.8] | +5.6 [+5.1, +6.0] |
| `zonos3-mini_reference` · ja | +11.3 [+10.9, +11.7] | +9.4 [+9.0, +9.8] | -1.4 [-1.7, -1.0] | +3.7 [+3.3, +4.1] |
| `zonos3-mini_reference` · ko | +10.7 [+10.3, +11.1] | +9.8 [+9.3, +10.3] | -1.5 [-1.9, -1.2] | +5.4 [+5.0, +5.8] |
| `zonos3-mini_reference` · ru | +11.8 [+11.4, +12.3] | +13.3 [+12.8, +13.8] | -0.8 [-1.2, -0.4] | +6.4 [+5.9, +6.8] |
| `zonos3-mini_reference` · zh | +10.2 [+9.8, +10.6] | +11.6 [+11.1, +12.0] | -0.4 [-0.7, -0.0] | +5.1 [+4.6, +5.6] |
| `zonos3-mini_embedding` · de | +11.7 [+11.3, +12.1] | +14.8 [+14.3, +15.4] | +1.5 [+1.0, +2.0] | +6.0 [+5.5, +6.5] |
| `zonos3-mini_embedding` · en | +11.4 [+11.0, +11.8] | +14.4 [+13.9, +15.0] | +2.3 [+1.6, +2.9] | +5.9 [+5.4, +6.4] |
| `zonos3-mini_embedding` · es | +10.6 [+10.2, +11.0] | +12.4 [+11.8, +12.9] | +2.9 [+2.2, +3.5] | +6.5 [+6.0, +7.0] |
| `zonos3-mini_embedding` · fr | +12.7 [+12.2, +13.2] | +16.3 [+15.8, +16.9] | +2.3 [+1.7, +2.9] | +6.5 [+6.0, +7.0] |
| `zonos3-mini_embedding` · it | +10.7 [+10.4, +11.1] | +12.8 [+12.3, +13.3] | +2.4 [+1.8, +3.1] | +5.5 [+5.0, +5.9] |
| `zonos3-mini_embedding` · ja | +10.4 [+10.0, +10.8] | +10.7 [+10.2, +11.1] | +0.4 [+0.1, +0.8] | +5.5 [+5.1, +5.9] |
| `zonos3-mini_embedding` · ko | +10.4 [+10.1, +10.8] | +11.4 [+11.0, +11.9] | +1.4 [+1.0, +1.9] | +6.0 [+5.5, +6.4] |
| `zonos3-mini_embedding` · ru | +11.5 [+11.1, +11.9] | +15.0 [+14.5, +15.4] | +2.3 [+1.8, +2.8] | +6.9 [+6.4, +7.4] |
| `zonos3-mini_embedding` · zh | +10.5 [+10.1, +10.8] | +13.4 [+12.9, +13.9] | +1.3 [+1.0, +1.8] | +5.7 [+5.2, +6.2] |

### 3. Intelligibility — per language

WER_CLIP % on the In-The-Wild (YODAS3) target text, lower better.

| System | `clean` | `tel` Δ | `gsm` Δ | `short` Δ | `room` Δ | `xling` Δ | fail % (clean/tel/gsm/short/room/xling) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `qwen3-1.7b` · de | 6.25 [5.44, 7.17] | +0.99 [-0.06, +2.08] | +0.96 [-0.08, +2.04] | +0.09 [-0.83, +1.00] | +0.55 [-0.26, +1.37] | +0.85 [-0.30, +2.09] | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.2 |
| `qwen3-1.7b` · en | 2.78 [2.38, 3.22] | -0.26 [-0.62, +0.12] | -0.09 [-0.46, +0.33] | -0.20 [-0.64, +0.36] | +0.17 [-0.22, +0.59] | +0.12 [-0.27, +0.55] | 0.0 / 0.0 / 0.0 / 0.2 / 0.0 / 0.0 |
| `qwen3-1.7b` · es | 4.78 [4.24, 5.38] | +0.16 [-0.36, +0.64] | +0.47 [-0.12, +1.10] | -0.12 [-0.68, +0.48] | +0.91 [+0.25, +1.62]* | +0.52 [-0.32, +1.42] | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| `qwen3-1.7b` · fr | 8.07 [7.28, 8.95] | +0.48 [-0.46, +1.48] | +0.36 [-0.56, +1.27] | -0.29 [-1.19, +0.58] | +0.11 [-0.76, +0.98] | +0.73 [-0.23, +1.71] | 0.0 / 0.2 / 0.0 / 0.0 / 0.0 / 0.2 |
| `qwen3-1.7b` · it | 5.94 [5.21, 6.75] | +1.37 [+0.34, +2.44]* | +1.06 [+0.11, +2.03] | -0.05 [-0.80, +0.69] | +0.63 [-0.19, +1.42] | +0.12 [-0.83, +1.15] | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.2 |
| `qwen3-1.7b` · ja | 7.04 [6.43, 7.68] | +0.72 [+0.07, +1.50] | +0.24 [-0.38, +0.88] | +0.33 [-0.30, +0.98] | +1.15 [+0.34, +2.07]* | +1.54 [+0.71, +2.43]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.6 / 0.4 |
| `qwen3-1.7b` · ko | 3.36 [2.98, 3.76] | +0.42 [-0.00, +0.96] | +0.33 [-0.06, +0.86] | +0.54 [+0.02, +1.20] | +0.99 [+0.59, +1.44]* | +0.52 [-0.15, +1.35] | 0.0 / 0.2 / 0.2 / 0.4 / 0.0 / 0.4 |
| `qwen3-1.7b` · ru | 8.32 [7.51, 9.20] | +0.35 [-0.46, +1.16] | +0.19 [-0.66, +1.06] | -0.20 [-0.96, +0.55] | +1.26 [+0.41, +2.12]* | -0.47 [-1.28, +0.33] | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| `qwen3-1.7b` · zh | 6.04 [5.14, 7.06] | -0.11 [-0.89, +0.61] | -0.20 [-0.94, +0.45] | -0.23 [-1.21, +0.74] | -0.03 [-0.96, +0.90] | +0.65 [-0.28, +1.63] | 0.6 / 0.4 / 0.4 / 0.4 / 0.4 / 1.2 |
| `zonos3-mini_reference` · de | 7.14 [6.25, 8.13] | +0.46 [-0.55, +1.44] | +0.69 [-0.36, +1.69] | -0.13 [-1.15, +0.86] | +2.54 [+1.42, +3.63]* | +1.44 [+0.37, +2.49]* | 0.2 / 0.2 / 0.0 / 0.0 / 0.2 / 0.0 |
| `zonos3-mini_reference` · en | 3.00 [2.40, 3.75] | +0.66 [-0.32, +1.66] | +0.75 [-0.18, +1.69] | +0.47 [-0.42, +1.33] | +2.43 [+1.23, +3.68]* | +1.05 [+0.19, +1.91] | 0.4 / 0.4 / 0.4 / 0.2 / 1.2 / 0.2 |
| `zonos3-mini_reference` · es | 4.64 [3.99, 5.35] | +0.90 [-0.06, +1.94] | +0.69 [-0.21, +1.61] | +0.32 [-0.57, +1.22] | +1.66 [+0.74, +2.61]* | +1.74 [+0.69, +2.86]* | 0.2 / 0.4 / 0.2 / 0.2 / 0.2 / 0.0 |
| `zonos3-mini_reference` · fr | 8.88 [8.17, 9.63] | +0.70 [-0.10, +1.60] | +0.79 [-0.00, +1.61] | +0.13 [-0.76, +1.10] | +2.82 [+1.62, +4.07]* | +7.19 [+5.26, +9.16]* | 0.0 / 0.0 / 0.0 / 0.4 / 0.2 / 0.4 |
| `zonos3-mini_reference` · it | 5.77 [4.97, 6.63] | +0.89 [-0.13, +1.93] | +1.43 [+0.30, +2.64]* | +1.07 [-0.00, +2.22] | +3.03 [+1.82, +4.29]* | +2.39 [+1.36, +3.42]* | 0.2 / 0.0 / 0.4 / 0.2 / 0.4 / 0.2 |
| `zonos3-mini_reference` · ja | 9.02 [8.07, 10.06] | +1.03 [-0.04, +2.11] | +1.60 [+0.43, +2.76]* | +0.46 [-0.75, +1.71] | +1.47 [+0.37, +2.59]* | +26.52 [+23.09, +29.98]* | 0.2 / 0.2 / 0.4 / 0.4 / 0.4 / 4.0 |
| `zonos3-mini_reference` · ko | 6.04 [5.07, 7.16] | +1.34 [+0.08, +2.70] | +1.24 [-0.13, +2.69] | +2.00 [+0.72, +3.36]* | +3.35 [+2.06, +4.69]* | +26.53 [+23.06, +30.11]* | 0.2 / 1.0 / 0.4 / 0.8 / 1.2 / 2.2 |
| `zonos3-mini_reference` · ru | 9.76 [8.72, 10.92] | +1.57 [+0.19, +2.94] | +1.67 [+0.21, +3.14] | -0.86 [-2.02, +0.24] | +5.34 [+3.64, +7.08]* | +5.02 [+2.95, +7.16]* | 0.4 / 0.8 / 0.8 / 0.0 / 1.6 / 0.6 |
| `zonos3-mini_reference` · zh | 9.25 [7.91, 10.70] | +2.93 [+1.07, +4.80]* | +3.05 [+1.24, +4.88]* | +1.94 [+0.34, +3.58]* | +6.38 [+4.24, +8.54]* | +26.88 [+23.35, +30.46]* | 0.4 / 1.2 / 1.0 / 0.4 / 0.8 / 2.6 |
| `zonos3-mini_embedding` · de | 6.49 [5.79, 7.24] | +0.80 [-0.00, +1.64] | +1.22 [+0.37, +2.11]* | +0.74 [-0.10, +1.64] | +2.30 [+1.41, +3.27]* | +6.95 [+5.38, +8.55]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| `zonos3-mini_embedding` · en | 3.63 [2.95, 4.42] | +0.47 [-0.54, +1.45] | +1.13 [+0.07, +2.20] | +0.86 [-0.15, +1.89] | +1.53 [+0.39, +2.69]* | +11.26 [+8.87, +13.74]* | 0.4 / 0.4 / 0.6 / 0.4 / 0.6 / 3.2 |
| `zonos3-mini_embedding` · es | 4.70 [4.10, 5.36] | +0.25 [-0.33, +0.81] | +0.79 [-0.10, +1.74] | +0.43 [-0.09, +0.99] | +1.36 [+0.57, +2.16]* | +4.88 [+3.54, +6.32]* | 0.0 / 0.0 / 0.4 / 0.0 / 0.0 / 0.4 |
| `zonos3-mini_embedding` · fr | 8.71 [8.00, 9.46] | +1.18 [+0.13, +2.32]* | +1.71 [+0.77, +2.74]* | +0.84 [+0.10, +1.58]* | +1.71 [+0.78, +2.73]* | +14.90 [+12.48, +17.35]* | 0.0 / 0.2 / 0.2 / 0.0 / 0.0 / 0.4 |
| `zonos3-mini_embedding` · it | 5.83 [5.05, 6.70] | +0.44 [-0.43, +1.31] | +0.41 [-0.39, +1.18] | +0.67 [-0.28, +1.61] | +1.93 [+0.86, +2.99]* | +9.22 [+7.36, +11.15]* | 0.2 / 0.2 / 0.0 / 0.2 / 0.0 / 1.0 |
| `zonos3-mini_embedding` · ja | 8.43 [7.62, 9.33] | +0.99 [-0.06, +2.06] | +1.39 [+0.30, +2.54]* | +1.11 [+0.03, +2.19] | +1.94 [+0.90, +3.05]* | +59.35 [+56.30, +62.47]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 1.4 |
| `zonos3-mini_embedding` · ko | 5.87 [5.19, 6.61] | +0.52 [-0.21, +1.28] | +1.01 [+0.22, +1.80]* | +3.63 [+2.48, +4.85]* | +2.38 [+1.43, +3.37]* | +71.92 [+68.92, +74.83]* | 0.0 / 0.2 / 0.0 / 0.6 / 0.4 / 3.4 |
| `zonos3-mini_embedding` · ru | 9.84 [8.92, 10.86] | +1.58 [+0.32, +2.85]* | +2.85 [+1.48, +4.27]* | +1.03 [-0.02, +2.12] | +4.21 [+2.81, +5.68]* | +23.57 [+20.49, +26.71]* | 0.0 / 0.2 / 0.2 / 0.2 / 0.0 / 1.0 |
| `zonos3-mini_embedding` · zh | 7.82 [6.76, 8.97] | -0.13 [-1.15, +0.94] | +0.59 [-0.42, +1.68] | +3.36 [+2.19, +4.52]* | +1.14 [+0.06, +2.25] | +60.58 [+56.99, +64.13]* | 0.2 / 0.2 / 0.0 / 0.0 / 0.0 / 1.8 |

### 4. Quality — per language

SOTA-MOS, higher better.

| System | `clean` | `tel` Δ | `gsm` Δ | `short` Δ | `room` Δ | `xling` Δ | fail % (clean/tel/gsm/short/room/xling) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `qwen3-1.7b` · de | 3.11 [3.09, 3.14] | -0.08 [-0.09, -0.06]* | -0.09 [-0.11, -0.07]* | -0.05 [-0.07, -0.04]* | -0.29 [-0.32, -0.27]* | -0.03 [-0.06, +0.01] | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.2 |
| `qwen3-1.7b` · en | 3.06 [3.04, 3.09] | -0.06 [-0.08, -0.05]* | -0.07 [-0.09, -0.06]* | -0.05 [-0.06, -0.03]* | -0.26 [-0.29, -0.23]* | -0.11 [-0.14, -0.07]* | 0.0 / 0.0 / 0.0 / 0.2 / 0.0 / 0.0 |
| `qwen3-1.7b` · es | 3.02 [2.99, 3.05] | -0.01 [-0.03, +0.00] | -0.03 [-0.04, -0.01]* | -0.05 [-0.06, -0.04]* | -0.21 [-0.23, -0.18]* | +0.07 [+0.03, +0.10]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| `qwen3-1.7b` · fr | 3.12 [3.09, 3.14] | -0.07 [-0.08, -0.05]* | -0.09 [-0.10, -0.07]* | -0.04 [-0.05, -0.03]* | -0.26 [-0.29, -0.24]* | -0.03 [-0.07, +0.00] | 0.0 / 0.2 / 0.0 / 0.0 / 0.0 / 0.2 |
| `qwen3-1.7b` · it | 3.01 [2.99, 3.03] | -0.06 [-0.08, -0.05]* | -0.06 [-0.08, -0.05]* | -0.04 [-0.05, -0.02]* | -0.23 [-0.25, -0.21]* | +0.07 [+0.04, +0.11]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.2 |
| `qwen3-1.7b` · ja | 3.04 [3.02, 3.06] | +0.02 [+0.00, +0.03]* | +0.07 [+0.06, +0.09]* | -0.03 [-0.04, -0.01]* | -0.05 [-0.07, -0.02]* | +0.12 [+0.09, +0.15]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.6 / 0.4 |
| `qwen3-1.7b` · ko | 3.19 [3.17, 3.21] | -0.06 [-0.07, -0.05]* | -0.04 [-0.06, -0.03]* | -0.03 [-0.05, -0.02]* | -0.25 [-0.28, -0.23]* | -0.03 [-0.07, -0.00]* | 0.0 / 0.2 / 0.2 / 0.4 / 0.0 / 0.4 |
| `qwen3-1.7b` · ru | 3.12 [3.10, 3.15] | -0.08 [-0.10, -0.07]* | -0.09 [-0.10, -0.07]* | -0.05 [-0.07, -0.04]* | -0.27 [-0.30, -0.25]* | +0.00 [-0.03, +0.03] | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| `qwen3-1.7b` · zh | 3.06 [3.03, 3.08] | +0.02 [+0.01, +0.04]* | +0.02 [+0.01, +0.04]* | -0.03 [-0.04, -0.01]* | -0.22 [-0.25, -0.20]* | +0.15 [+0.11, +0.18]* | 0.6 / 0.4 / 0.4 / 0.4 / 0.4 / 1.2 |
| `zonos3-mini_reference` · de | 2.78 [2.76, 2.81] | -0.14 [-0.15, -0.12]* | -0.16 [-0.18, -0.14]* | -0.01 [-0.02, +0.01] | -0.23 [-0.25, -0.21]* | -0.05 [-0.08, -0.02]* | 0.2 / 0.2 / 0.0 / 0.0 / 0.2 / 0.0 |
| `zonos3-mini_reference` · en | 2.73 [2.71, 2.76] | -0.11 [-0.12, -0.09]* | -0.13 [-0.15, -0.11]* | -0.03 [-0.05, -0.02]* | -0.19 [-0.21, -0.17]* | -0.10 [-0.13, -0.07]* | 0.4 / 0.4 / 0.4 / 0.2 / 1.2 / 0.2 |
| `zonos3-mini_reference` · es | 2.69 [2.66, 2.71] | -0.10 [-0.12, -0.09]* | -0.11 [-0.13, -0.10]* | -0.03 [-0.05, -0.01]* | -0.19 [-0.22, -0.17]* | +0.03 [+0.00, +0.07]* | 0.2 / 0.4 / 0.2 / 0.2 / 0.2 / 0.0 |
| `zonos3-mini_reference` · fr | 2.79 [2.76, 2.81] | -0.13 [-0.15, -0.12]* | -0.14 [-0.16, -0.13]* | -0.03 [-0.05, -0.01]* | -0.22 [-0.24, -0.20]* | -0.07 [-0.10, -0.04]* | 0.0 / 0.0 / 0.0 / 0.4 / 0.2 / 0.4 |
| `zonos3-mini_reference` · it | 2.65 [2.63, 2.67] | -0.09 [-0.11, -0.08]* | -0.10 [-0.12, -0.08]* | -0.01 [-0.03, +0.01] | -0.17 [-0.19, -0.15]* | +0.06 [+0.03, +0.10]* | 0.2 / 0.0 / 0.4 / 0.2 / 0.4 / 0.2 |
| `zonos3-mini_reference` · ja | 2.78 [2.76, 2.80] | -0.09 [-0.10, -0.08]* | -0.06 [-0.08, -0.05]* | +0.05 [+0.03, +0.06]* | -0.05 [-0.07, -0.03]* | -0.07 [-0.10, -0.04]* | 0.2 / 0.2 / 0.4 / 0.4 / 0.4 / 4.0 |
| `zonos3-mini_reference` · ko | 2.81 [2.79, 2.83] | -0.12 [-0.13, -0.10]* | -0.13 [-0.14, -0.11]* | -0.03 [-0.04, -0.01]* | -0.17 [-0.19, -0.15]* | -0.10 [-0.13, -0.07]* | 0.2 / 1.0 / 0.4 / 0.8 / 1.2 / 2.2 |
| `zonos3-mini_reference` · ru | 2.75 [2.73, 2.77] | -0.13 [-0.14, -0.11]* | -0.14 [-0.15, -0.12]* | -0.00 [-0.02, +0.02] | -0.20 [-0.22, -0.17]* | +0.00 [-0.03, +0.04] | 0.4 / 0.8 / 0.8 / 0.0 / 1.6 / 0.6 |
| `zonos3-mini_reference` · zh | 2.76 [2.74, 2.79] | -0.11 [-0.13, -0.09]* | -0.11 [-0.13, -0.10]* | -0.02 [-0.04, -0.00] | -0.17 [-0.19, -0.14]* | -0.02 [-0.05, +0.02] | 0.4 / 1.2 / 1.0 / 0.4 / 0.8 / 2.6 |
| `zonos3-mini_embedding` · de | 2.82 [2.79, 2.84] | -0.07 [-0.09, -0.06]* | -0.14 [-0.16, -0.13]* | +0.02 [+0.01, +0.04]* | -0.21 [-0.23, -0.19]* | -0.06 [-0.09, -0.02]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| `zonos3-mini_embedding` · en | 2.77 [2.74, 2.80] | -0.09 [-0.11, -0.08]* | -0.17 [-0.19, -0.15]* | +0.01 [-0.00, +0.03] | -0.22 [-0.24, -0.20]* | -0.11 [-0.15, -0.08]* | 0.4 / 0.4 / 0.6 / 0.4 / 0.6 / 3.2 |
| `zonos3-mini_embedding` · es | 2.72 [2.69, 2.74] | -0.04 [-0.06, -0.03]* | -0.11 [-0.12, -0.09]* | -0.00 [-0.02, +0.01] | -0.17 [-0.20, -0.15]* | +0.05 [+0.01, +0.09]* | 0.0 / 0.0 / 0.4 / 0.0 / 0.0 / 0.4 |
| `zonos3-mini_embedding` · fr | 2.84 [2.82, 2.86] | -0.09 [-0.11, -0.07]* | -0.15 [-0.17, -0.14]* | -0.00 [-0.02, +0.01] | -0.22 [-0.24, -0.20]* | -0.09 [-0.12, -0.05]* | 0.0 / 0.2 / 0.2 / 0.0 / 0.0 / 0.4 |
| `zonos3-mini_embedding` · it | 2.72 [2.69, 2.74] | -0.06 [-0.07, -0.04]* | -0.10 [-0.11, -0.08]* | +0.01 [-0.01, +0.02] | -0.18 [-0.20, -0.16]* | +0.04 [+0.01, +0.08]* | 0.2 / 0.2 / 0.0 / 0.2 / 0.0 / 1.0 |
| `zonos3-mini_embedding` · ja | 2.82 [2.80, 2.84] | -0.04 [-0.05, -0.02]* | -0.06 [-0.08, -0.05]* | +0.02 [+0.01, +0.03]* | -0.08 [-0.10, -0.06]* | -0.12 [-0.15, -0.08]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 1.4 |
| `zonos3-mini_embedding` · ko | 2.90 [2.88, 2.93] | -0.12 [-0.14, -0.10]* | -0.16 [-0.18, -0.14]* | +0.02 [+0.00, +0.04]* | -0.20 [-0.22, -0.18]* | -0.25 [-0.29, -0.21]* | 0.0 / 0.2 / 0.0 / 0.6 / 0.4 / 3.4 |
| `zonos3-mini_embedding` · ru | 2.83 [2.80, 2.86] | -0.09 [-0.11, -0.08]* | -0.17 [-0.19, -0.15]* | +0.02 [+0.01, +0.04]* | -0.23 [-0.25, -0.20]* | -0.07 [-0.10, -0.03]* | 0.0 / 0.2 / 0.2 / 0.2 / 0.0 / 1.0 |
| `zonos3-mini_embedding` · zh | 2.82 [2.80, 2.85] | -0.06 [-0.07, -0.04]* | -0.12 [-0.13, -0.10]* | +0.02 [+0.01, +0.04]* | -0.17 [-0.19, -0.15]* | -0.10 [-0.14, -0.06]* | 0.2 / 0.2 / 0.0 / 0.0 / 0.0 / 1.8 |

### 5. Emotion transfer — per language

emotion2vec+ top class equals the ESD prompt's acted emotion, % — **gated**: only items whose clean prompt emotion2vec+ itself recognizes (and, under `xling`, whose borrowed partner-language prompt it recognizes). Δ p-values are exact McNemar.

| System | gated n | `clean` | `tel` Δ | `gsm` Δ | `short` Δ | `room` Δ | `xling` Δ | fail % (clean/tel/gsm/short/room/xling) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `qwen3-1.7b` · en | 1385 | 56.8 [54.1, 59.4] | -22.5 [-25.6, -19.4]* | -31.3 [-34.5, -28.2]* | -1.4 [-4.5, +1.7] | -27.7 [-30.9, -24.5]* | +3.6 [+0.2, +7.1] | 0.0 / 0.1 / 0.1 / 0.0 / 0.1 / 0.1 |
| `qwen3-1.7b` · zh | 1464 | 62.1 [59.6, 64.6] | -19.9 [-22.8, -16.9]* | -24.3 [-27.2, -21.4]* | +3.0 [+0.4, +5.6]* | -42.1 [-44.9, -39.1]* | -28.8 [-32.1, -25.5]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| `zonos3-mini_reference` · en | 1385 | 55.1 [52.4, 57.7] | -27.4 [-30.5, -24.3]* | -30.8 [-33.8, -27.7]* | -1.2 [-3.3, +0.9] | -29.2 [-32.3, -26.0]* | -0.1 [-3.6, +3.3] | 0.1 / 0.0 / 0.0 / 0.1 / 1.0 / 1.3 |
| `zonos3-mini_reference` · zh | 1464 | 47.5 [45.0, 50.1] | -13.1 [-16.1, -10.1]* | -18.4 [-21.4, -15.4]* | -5.3 [-7.7, -2.9]* | -28.0 [-30.9, -25.1]* | -20.9 [-24.2, -17.6]* | 0.1 / 0.0 / 0.0 / 0.1 / 0.2 / 0.1 |
| `zonos3-mini_embedding` · en | 1385 | 63.5 [60.9, 66.0] | -25.8 [-28.9, -22.7]* | -33.2 [-36.3, -30.0]* | +0.0 [-1.8, +1.8] | -14.9 [-18.1, -11.9]* | +7.8 [+4.4, +11.2]* | 0.1 / 0.0 / 0.2 / 0.1 / 0.1 / 1.6 |
| `zonos3-mini_embedding` · zh | 1464 | 76.6 [74.5, 78.8] | -27.8 [-30.7, -25.0]* | -30.3 [-33.3, -27.4]* | -5.1 [-6.9, -3.1]* | -26.0 [-28.9, -23.2]* | -22.7 [-25.9, -19.4]* | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |

Prompt ceiling (emotion2vec+ on the prompt itself, match %, en): `clean` 92.3 · `tel` 74.5 · `gsm` 50.3 · `short` 90.9 · `room` 58.6 · `xling` 97.6
Prompt ceiling (emotion2vec+ on the prompt itself, match %, zh): `clean` 97.6 · `tel` 89.7 · `gsm` 84.5 · `short` 97.2 · `room` 61.9 · `xling` 92.3

## Part 3 — Comparability

### CV3 `emotion` — emotion match (clean)

CV3-Eval's emotional prompts (angry / happy / sad × high / low). Gated: only items whose prompt emotion2vec+ recognizes (`prompt_emotion.txt`); all: every item, as CV3-Eval reports it.

| System | `en` gated | `en` all | `zh` gated | `zh` all | fail % |
|---|:-:|:-:|:-:|:-:|:-:|
| `qwen3-0.6b` | 58.8 [49.6, 67.2] (n=119) | 52.0 [44.0, 60.0] | 41.8 [31.6, 52.0] (n=98) | 32.0 [24.7, 39.3] | 0.0 |
| `qwen3-1.7b` | 59.7 [50.4, 68.1] (n=119) | 54.7 [46.7, 62.7] | 48.0 [37.8, 58.2] (n=98) | 36.0 [28.7, 44.0] | 0.0 |
| `voxcpm2` | 60.5 [52.1, 68.9] (n=119) | 55.3 [47.3, 63.3] | 59.2 [49.0, 69.4] (n=98) | 51.3 [43.3, 59.3] | 0.3 |
| `zonos2_accurate` | 40.3 [31.9, 49.6] (n=119) | 38.0 [30.7, 46.0] | 49.0 [38.8, 59.2] (n=98) | 35.3 [28.0, 43.3] | 2.0 |
| `zonos3-mini_reference` | 56.3 [47.1, 64.7] (n=119) | 50.7 [42.7, 58.7] | 27.6 [19.4, 36.7] (n=98) | 22.0 [15.3, 28.7] | 0.0 |
| `zonos3-mini_embedding` | 63.9 [55.5, 72.3] (n=119) | 57.3 [49.3, 65.3] | 62.2 [52.0, 71.4] (n=98) | 49.3 [41.3, 57.3] | 0.0 |

### `nonverbal` — NVMOS

Real non-verbal vocalizations voiced by another clip of the same speaker (not on the roster: drama3 systems). Cells: **NVMOS 0–5, macro over NV tags (higher better)** · WER_CLIP % · speaker sim (as-heard) · speaker sim (clean-ref) · SOTA-MOS.

#### en

| System | `clean` |
|---|:-:|
| `drama3` | 3.33 · 1.74 · 57.7 · - · 2.82 |

Human ceiling (NVMOS on the real recordings, 0–5): `clean` 2.61

#### zh

| System | `clean` |
|---|:-:|
| `drama3` | 3.26 · 6.91 · 71.5 · - · 2.91 |

Human ceiling (NVMOS on the real recordings, 0–5): `clean` 2.82
