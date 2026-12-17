# ZTTS3-Eval — Entity family: reading the number

Regenerated from the per-item `entity_match*.items.jsonl` of every leaf by `scripts/results_doc/build_entity.py`. The protocol and the literature behind it are in `docs/entity_eval.md`. English only (the family is English-only); matcher v4. `-` means not measured, never zero.

The ZONOS rows come in pairs: `zonos2_accurate` and `zonos3-mini_<mode>` run their NeMo text normalizer on the text before the model (their default), so the model reads the normalizer's spoken form of each entity; `zonos2_notn` and `zonos3-mini-notn_<mode>` read the written text, as every other system does. The gap within a pair is what the front end does for the entity.

## 1. Headline with 95 % intervals

Entity match rate, % (Wilson 95 % interval), Qwen3-ASR grades, `clean` prompts (the reference condition moves reading metrics only within noise, so the entity sets are built clean only). n = 120 items per cell, which buys an interval of roughly ±6–9 points: a gap between two systems smaller than that is not a ranking. Re-drawing the same system moves a cell too (§6, draw range).

| System | `clean` |
|---|:-:|
| `kokoro` | 88.3 (81.4–92.9) |
| `qwen3-0.6b` | 66.7 (57.8–74.5) |
| `qwen3-1.7b` | 90.0 (83.3–94.2) |
| `voxcpm2` | 69.2 (60.4–76.7) |
| `zonos2_accurate` | 96.7 (91.7–98.7) |
| `zonos2_notn` | 47.5 (38.8–56.4) |
| `zonos3-mini-notn_embedding` | 63.3 (54.4–71.4) |
| `zonos3-mini-notn_reference` | 63.3 (54.4–71.4) |
| `zonos3-mini_embedding` | 98.3 (94.1–99.5) |
| `zonos3-mini_reference` | 97.5 (92.9–99.1) |

## 2. By category (`clean` reference)

Per category n = 20, so the interval is wide by construction: read the pattern across systems, not one cell. **edit** is the mean partial-credit edit rate of the Qwen3-ASR transcripts (0 = entity recovered, 1 = absent); it separates a one-digit slip from a missing entity.

| Category | `kokoro` match · edit | `qwen3-0.6b` match · edit | `qwen3-1.7b` match · edit | `voxcpm2` match · edit | `zonos2_accurate` match · edit | `zonos2_notn` match · edit | `zonos3-mini-notn_embedding` match · edit | `zonos3-mini-notn_reference` match · edit | `zonos3-mini_embedding` match · edit | `zonos3-mini_reference` match · edit |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| digits | 100.0 (83.9–100.0) · 0.00 | 100.0 (83.9–100.0) · 0.00 | 100.0 (83.9–100.0) · 0.00 | 95.0 (76.4–99.1) · 0.01 | 100.0 (83.9–100.0) · 0.00 | 45.0 (25.8–65.8) · 0.17 | 90.0 (69.9–97.2) · 0.04 | 60.0 (38.7–78.1) · 0.09 | 100.0 (83.9–100.0) · 0.00 | 100.0 (83.9–100.0) · 0.00 |
| telephone | 65.0 (43.3–81.9) · 0.05 | 35.0 (18.1–56.7) · 0.12 | 85.0 (64.0–94.8) · 0.02 | 20.0 (8.1–41.6) · 0.40 | 100.0 (83.9–100.0) · 0.00 | 20.0 (8.1–41.6) · 0.24 | 30.0 (14.5–51.9) · 0.15 | 50.0 (29.9–70.1) · 0.11 | 100.0 (83.9–100.0) · 0.00 | 95.0 (76.4–99.1) · 0.01 |
| characters | 65.0 (43.3–81.9) · 0.09 | 85.0 (64.0–94.8) · 0.03 | 80.0 (58.4–91.9) · 0.03 | 70.0 (48.1–85.5) · 0.05 | 80.0 (58.4–91.9) · 0.04 | 55.0 (34.2–74.2) · 0.11 | 80.0 (58.4–91.9) · 0.04 | 75.0 (53.1–88.8) · 0.06 | 90.0 (69.9–97.2) · 0.03 | 90.0 (69.9–97.2) · 0.03 |
| money | 100.0 (83.9–100.0) · 0.00 | 15.0 (5.2–36.0) · 0.46 | 85.0 (64.0–94.8) · 0.08 | 40.0 (21.9–61.3) · 0.12 | 100.0 (83.9–100.0) · 0.00 | 15.0 (5.2–36.0) · 0.40 | 20.0 (8.1–41.6) · 0.33 | 25.0 (11.2–46.9) · 0.27 | 100.0 (83.9–100.0) · 0.00 | 100.0 (83.9–100.0) · 0.00 |
| date | 100.0 (83.9–100.0) · 0.00 | 95.0 (76.4–99.1) · 0.00 | 100.0 (83.9–100.0) · 0.00 | 95.0 (76.4–99.1) · 0.00 | 100.0 (83.9–100.0) · 0.00 | 90.0 (69.9–97.2) · 0.02 | 100.0 (83.9–100.0) · 0.00 | 95.0 (76.4–99.1) · 0.02 | 100.0 (83.9–100.0) · 0.00 | 100.0 (83.9–100.0) · 0.00 |
| address | 100.0 (83.9–100.0) · 0.00 | 70.0 (48.1–85.5) · 0.04 | 90.0 (69.9–97.2) · 0.01 | 95.0 (76.4–99.1) · 0.00 | 100.0 (83.9–100.0) · 0.00 | 60.0 (38.7–78.1) · 0.05 | 60.0 (38.7–78.1) · 0.06 | 75.0 (53.1–88.8) · 0.03 | 100.0 (83.9–100.0) · 0.00 | 100.0 (83.9–100.0) · 0.00 |

## 3. Second recogniser

The same audio graded from Qwen3-ASR and from Cohere Transcribe 03-2026 (2 B encoder-decoder, served by vLLM like Qwen3-ASR, greedy); `docs/entity_eval.md` says why it is the second recogniser. **κ** is Cohen's kappa over the 0/1 grades (1 = the recognisers always agree, 0 = no better than chance; unstable when both pass almost everything). **Q only** / **2nd only** count items one recogniser passed and the other failed: those items are measurement-limited, not a verdict on the TTS.

### Qwen3-ASR vs Cohere Transcribe

| System | ref | Qwen % | Cohere Transcribe % | agree % | κ | Q only | 2nd only |
|---|---|--:|--:|--:|--:|--:|--:|
| `kokoro` | `clean` | 88.3 | 85.8 | 94.2 | 0.74 | 5 | 2 |
| `qwen3-0.6b` | `clean` | 66.7 | 70.0 | 90.0 | 0.77 | 4 | 8 |
| `qwen3-1.7b` | `clean` | 90.0 | 88.3 | 95.0 | 0.74 | 4 | 2 |
| `voxcpm2` | `clean` | 69.2 | 65.8 | 91.7 | 0.81 | 7 | 3 |
| `zonos2_accurate` | `clean` | 96.7 | 96.7 | 98.3 | 0.74 | 1 | 1 |
| `zonos2_notn` | `clean` | 47.5 | 46.7 | 92.5 | 0.85 | 5 | 4 |
| `zonos3-mini-notn_embedding` | `clean` | 63.3 | 62.5 | 95.8 | 0.91 | 3 | 2 |
| `zonos3-mini-notn_reference` | `clean` | 63.3 | 65.0 | 90.0 | 0.78 | 5 | 7 |
| `zonos3-mini_embedding` | `clean` | 98.3 | 94.2 | 94.2 | 0.20 | 6 | 1 |
| `zonos3-mini_reference` | `clean` | 97.5 | 97.5 | 96.7 | 0.32 | 2 | 2 |

## 4. Instrument ceilings

What each recogniser recovers from speech that reads the entity correctly. `kokoro` / `ceiling_entity`: the 120 entities spelled out in words (digits as digit words, letters as NATO words, money / date / address as words) and read by a preset voice, so the TTS has no reading decision left; NATO words are acoustically distinct, so it does not bound letter names. `snuc_human` / `ceiling_snuc`: SNuC, 51 British-English speakers reading alphanumeric codes as letter names and digits, kept only where every human transcription says the speaker read the prompt; it bounds letter names, confusable ones included, but only for `characters`. `†` marks a ceiling below 95 %: a system's rate in that category cannot be read as headroom.

| Category | `kokoro` Qwen3-ASR | `kokoro` Cohere Transcribe | `snuc_human` Qwen3-ASR | `snuc_human` Cohere Transcribe |
|---|:-:|:-:|:-:|:-:|
| digits | 100.0 (83.9–100.0) | 95.0 (76.4–99.1) | - | - |
| telephone | 100.0 (83.9–100.0) | 100.0 (83.9–100.0) | - | - |
| characters | 100.0 (83.9–100.0) | 90.0 (69.9–97.2) † | 89.5 (89.0–90.1) † | 90.8 (90.2–91.3) † |
| money | 100.0 (83.9–100.0) | 100.0 (83.9–100.0) | - | - |
| date | 100.0 (83.9–100.0) | 100.0 (83.9–100.0) | - | - |
| address | 100.0 (83.9–100.0) | 95.0 (76.4–99.1) | - | - |
| **all** | 100.0 (96.9–100.0) | 96.7 (91.7–98.7) | 89.5 (89.0–90.1) † | 90.8 (90.2–91.3) † |

`snuc_human` by code shape. Types 2 and 3 open with a fixed prefix that British speakers read by convention ("double R"; "C A T", whose "A T" sounds like "eighty"), so type 1 is the cleanest bound on random letter names and the one §5 uses.

| SNuC type | Code shape | n | Qwen3-ASR | Cohere Transcribe |
|---|---|--:|:-:|:-:|
| 1 | two random letters + 5 digits (+ `P0n`), e.g. `AC38149P01` | 3948 | 96.9 (96.4–97.4) | 96.1 (95.5–96.7) |
| 2 | `CAT` + 10 digits (+ `-A/B/C`), e.g. `CAT2563774458-A` | 3626 | 83.9 (82.6–85.0) | 86.7 (85.5–87.7) |
| 3 | `RR` + random letters and digits, e.g. `RRAL230810812` | 3788 | 87.2 (86.1–88.3) | 89.1 (88.0–90.0) |

## 5. Letter-level errors: human speech vs TTS

Error rate, % of characters (Wilson 95 % interval, n characters), in the `characters` category: a character is an error when the best alignment of the transcript to the gold substitutes or drops it. **human** is SNuC type 1 (§4: random letter pairs, no fixed prefix). The system columns are Qwen3-ASR grades (the headline recogniser), pooled over every reference condition and every repeated draw; the human columns show what each recogniser loses on human speech. With the same recogniser and matcher on both sides, a system's excess over **human Qwen3-ASR** is what its articulation or reading adds. Caveats: SNuC speakers are British and read bare codes; the systems read codes inside a carrier sentence, and a lost character includes one dropped when a code is cut short.

| Characters | human Qwen3-ASR | human Cohere Transcribe | `kokoro` | `qwen3-0.6b` | `qwen3-1.7b` | `voxcpm2` | `zonos2_accurate` | `zonos2_notn` | `zonos3-mini-notn_embedding` | `zonos3-mini-notn_reference` | `zonos3-mini_embedding` | `zonos3-mini_reference` |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **confusable** (B, D, P, T, V, M, N) | 1.1 (0.8–1.5) n=3480 | 1.1 (0.8–1.5) n=3480 | 3.1 (1.1–8.8) n=96 | 1.5 (0.7–3.0) n=480 | 2.5 (1.4–4.3) n=480 | 3.3 (2.1–5.3) n=480 | 6.9 (4.9–9.5) n=480 | 12.5 (7.3–20.6) n=96 | 4.2 (1.6–10.2) n=96 | 1.0 (0.2–5.7) n=96 | 4.2 (1.6–10.2) n=96 | 0.0 (0.0–3.8) n=96 |
| **other letters** | 1.4 (1.1–1.7) n=5558 | 1.6 (1.3–2.0) n=5558 | 0.0 (0.0–10.2) n=34 | 1.8 (0.6–5.1) n=170 | 0.6 (0.1–3.3) n=170 | 0.6 (0.1–3.3) n=170 | 4.7 (2.4–9.0) n=170 | 11.8 (4.7–26.6) n=34 | 0.0 (0.0–10.2) n=34 | 0.0 (0.0–10.2) n=34 | 0.0 (0.0–10.2) n=34 | 0.0 (0.0–10.2) n=34 |
| **digits** | 0.3 (0.2–0.3) n=22024 | 0.4 (0.3–0.5) n=22024 | 14.3 (5.7–31.5) n=28 | 2.9 (1.1–7.1) n=140 | 2.9 (1.1–7.1) n=140 | 4.3 (2.0–9.0) n=140 | 0.0 (0.0–2.7) n=140 | 10.7 (3.7–27.2) n=28 | 7.1 (2.0–22.6) n=28 | 3.6 (0.6–17.7) n=28 | 0.0 (0.0–12.1) n=28 | 0.0 (0.0–12.1) n=28 |
| `B` | 1.9 (0.9–4.2) n=310 | 2.6 (1.3–5.0) n=310 | 0.0 (0.0–18.4) n=17 | 0.0 (0.0–4.3) n=85 | 2.4 (0.6–8.2) n=85 | 0.0 (0.0–4.3) n=85 | 4.7 (1.8–11.5) n=85 | 0.0 (0.0–18.4) n=17 | 5.9 (1.0–27.0) n=17 | 0.0 (0.0–18.4) n=17 | 0.0 (0.0–18.4) n=17 | 0.0 (0.0–18.4) n=17 |
| `D` | 1.8 (0.8–3.9) n=334 | 0.6 (0.2–2.2) n=334 | 0.0 (0.0–19.4) n=16 | 0.0 (0.0–4.6) n=80 | 0.0 (0.0–4.6) n=80 | 5.0 (2.0–12.2) n=80 | 3.8 (1.3–10.5) n=80 | 6.2 (1.1–28.3) n=16 | 6.2 (1.1–28.3) n=16 | 6.2 (1.1–28.3) n=16 | 0.0 (0.0–19.4) n=16 | 0.0 (0.0–19.4) n=16 |
| `P` | 0.1 (0.0–0.5) n=1486 | 0.5 (0.2–1.0) n=1486 | 0.0 (0.0–25.9) n=11 | 0.0 (0.0–6.5) n=55 | 1.8 (0.3–9.6) n=55 | 0.0 (0.0–6.5) n=55 | 20.0 (11.6–32.4) n=55 | 9.1 (1.6–37.7) n=11 | 0.0 (0.0–25.9) n=11 | 0.0 (0.0–25.9) n=11 | 18.2 (5.1–47.7) n=11 | 0.0 (0.0–25.9) n=11 |
| `T` | 2.2 (1.1–4.5) n=316 | 0.6 (0.2–2.3) n=316 | 9.1 (1.6–37.7) n=11 | 0.0 (0.0–6.5) n=55 | 0.0 (0.0–6.5) n=55 | 0.0 (0.0–6.5) n=55 | 9.1 (3.9–19.6) n=55 | 27.3 (9.7–56.6) n=11 | 9.1 (1.6–37.7) n=11 | 0.0 (0.0–25.9) n=11 | 9.1 (1.6–37.7) n=11 | 0.0 (0.0–25.9) n=11 |
| `V` | 2.0 (1.0–4.0) n=352 | 2.3 (1.2–4.4) n=352 | 0.0 (0.0–22.8) n=13 | 0.0 (0.0–5.6) n=65 | 1.5 (0.3–8.2) n=65 | 6.2 (2.4–14.8) n=65 | 10.8 (5.3–20.6) n=65 | 30.8 (12.7–57.6) n=13 | 0.0 (0.0–22.8) n=13 | 0.0 (0.0–22.8) n=13 | 7.7 (1.4–33.3) n=13 | 0.0 (0.0–22.8) n=13 |
| `M` | 1.8 (0.8–3.8) n=338 | 2.1 (1.0–4.2) n=338 | 0.0 (0.0–35.4) n=7 | 11.4 (4.5–26.0) n=35 | 8.6 (3.0–22.4) n=35 | 0.0 (0.0–9.9) n=35 | 2.9 (0.5–14.5) n=35 | 0.0 (0.0–35.4) n=7 | 0.0 (0.0–35.4) n=7 | 0.0 (0.0–35.4) n=7 | 0.0 (0.0–35.4) n=7 | 0.0 (0.0–35.4) n=7 |
| `N` | 1.2 (0.5–3.0) n=344 | 0.9 (0.3–2.5) n=344 | 9.5 (2.7–28.9) n=21 | 2.9 (1.0–8.1) n=105 | 4.8 (2.1–10.7) n=105 | 7.6 (3.9–14.3) n=105 | 1.9 (0.5–6.7) n=105 | 14.3 (5.0–34.6) n=21 | 4.8 (0.8–22.7) n=21 | 0.0 (0.0–15.5) n=21 | 0.0 (0.0–15.5) n=21 | 0.0 (0.0–15.5) n=21 |

## 6. Reliability over repeated generations (`clean` reference)

k independent generations of the same 120 items (the published leaf plus `results/_draws/run<N>`, sampled with seed N−1; the vLLM-Omni systems re-drawn from their unseeded server sampling, as published), Qwen3-ASR grades. **pass@1** is the mean per-draw rate; **pass@k** the share of items any draw passed; **pass^k** the share every draw passed; **draw range** the spread of the k per-draw rates. Intervals are an item bootstrap (draws of one item are not independent). Kokoro is deterministic and has no row.

| System | k | pass@1 | pass@k | pass^k | draw range |
|---|--:|--:|--:|--:|--:|
| `qwen3-0.6b` | 5 | 64.5 (57.2–71.5) | 85.8 (79.2–91.7) | 48.3 (39.2–57.5) | 63.3–66.7 |
| `qwen3-1.7b` | 5 | 89.2 (85.2–92.7) | 98.3 (95.8–100.0) | 70.8 (62.5–79.2) | 86.7–91.7 |
| `voxcpm2` | 5 | 73.7 (67.3–79.8) | 89.2 (83.3–94.2) | 52.5 (43.3–61.7) | 69.2–78.3 |
| `zonos2_accurate` | 5 | 96.3 (93.7–98.5) | 100.0 (100.0–100.0) | 90.8 (85.0–95.8) | 94.2–97.5 |

### By category: never / sometimes / always right

Items per category (20 each) that no draw, some draws, or every draw passed. **never** is a capability gap; **sometimes** is a reliability gap, invisible to a single run.

| Category | `qwen3-0.6b` (k=5) | `qwen3-1.7b` (k=5) | `voxcpm2` (k=5) | `zonos2_accurate` (k=5) |
|---|:-:|:-:|:-:|:-:|
| digits | 0 / 1 / 19 | 0 / 0 / 20 | 0 / 1 / 19 | 0 / 0 / 20 |
| telephone | 3 / 16 / 1 | 0 / 13 / 7 | 11 / 7 / 2 | 0 / 1 / 19 |
| characters | 1 / 5 / 14 | 1 / 7 / 12 | 1 / 9 / 10 | 0 / 9 / 11 |
| money | 10 / 10 / 0 | 0 / 10 / 10 | 1 / 17 / 2 | 0 / 1 / 19 |
| date | 0 / 2 / 18 | 0 / 0 / 20 | 0 / 1 / 19 | 0 / 0 / 20 |
| address | 3 / 11 / 6 | 1 / 3 / 16 | 0 / 9 / 11 | 0 / 0 / 20 |

## 7. Matcher versions

v1 compared a transcript to the gold only as canonical digit/letter strings and as a money value. An ASR that writes numbers as words ("March fifth, two thousand four", "four thousand nine hundred thirty-five Main Avenue") gave it non-positional digit groups, so correct date and address readings failed; v2 reads the number runs of date and address transcripts as values. v3 drops spoken separators ("dash", "stroke") from the transcript, as the written gold always did. v2 and v3 only turn misses into hits. v4 only turns hits into misses: a gold found inside a longer number ("6048762" for 604876, "four hundred twenty-three one dollars and sixteen six one" for $4231.16) no longer passes. The v1 and v3 grades of every leaf are kept as `entity_match.matcher_v<N>.txt`.

| System | ref | v1 % | v3 % | v4 % | Δ v3→v4 |
|---|---|--:|--:|--:|--:|
| `kokoro` | `clean` | 84.2 | 88.3 | 88.3 | 0.0 |
| `qwen3-0.6b` | `clean` | - | 69.2 | 66.7 | -2.5 |
| `qwen3-1.7b` | `clean` | 86.7 | 90.0 | 90.0 | 0.0 |
| `voxcpm2` | `clean` | 58.3 | 70.0 | 69.2 | -0.8 |
| `zonos2_accurate` | `clean` | 83.3 | 96.7 | 96.7 | 0.0 |

## 8. `entityx`: 1,500 items per category

The `entity` question at scale: 9,000 items per cell, 1,500 per category, every item in its own carrier sentence, written by one of thirty author subagents and admitted by `utils/entity_carriers.py` (`docs/entity_eval.md`). Same recognisers and matcher as §1–3. Match rate, % (Wilson 95 % interval), Qwen3-ASR grades: a cell is known to about ±1 point, a category to about ±2.

| System | ref | all | digits | telephone | characters | money | date | address |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `kokoro` | `clean` | 88.0 (87.3–88.7) | 99.0 (98.4–99.4) | 54.8 (52.3–57.3) | 75.1 (72.9–77.3) | 99.7 (99.2–99.9) | 99.9 (99.6–100.0) | 99.7 (99.2–99.9) |
| `qwen3-0.6b` | `clean` | 65.9 (64.9–66.9) | 96.3 (95.2–97.1) | 41.8 (39.3–44.3) | 78.9 (76.7–80.9) | 15.2 (13.5–17.1) | 96.4 (95.3–97.2) | 66.7 (64.3–69.1) |
| `qwen3-1.7b` | `clean` | 87.1 (86.4–87.8) | 99.5 (99.0–99.7) | 77.9 (75.8–80.0) | 82.7 (80.7–84.5) | 71.9 (69.6–74.1) | 98.1 (97.2–98.7) | 92.6 (91.2–93.8) |
| `voxcpm2` | `clean` | 71.6 (70.6–72.5) | 98.7 (98.0–99.2) | 14.7 (13.0–16.5) | 84.4 (82.5–86.1) | 47.2 (44.7–49.7) | 97.9 (97.0–98.5) | 86.7 (84.9–88.3) |
| `zonos2_accurate` | `clean` | 94.7 (94.2–95.1) | 97.9 (97.0–98.5) | 98.0 (97.2–98.6) | 75.0 (72.7–77.1) | 99.1 (98.4–99.4) | 99.5 (99.0–99.8) | 98.5 (97.8–99.0) |
| `zonos2_notn` | `clean` | 53.6 (52.6–54.7) | 58.7 (56.2–61.2) | 25.3 (23.2–27.6) | 60.7 (58.2–63.2) | 18.5 (16.6–20.6) | 95.8 (94.7–96.7) | 62.7 (60.2–65.1) |
| `zonos3-mini-notn_embedding` | `clean` | 67.1 (66.2–68.1) | 93.1 (91.7–94.3) | 43.7 (41.2–46.2) | 80.8 (78.7–82.7) | 16.9 (15.1–18.8) | 99.2 (98.6–99.5) | 69.2 (66.8–71.5) |
| `zonos3-mini-notn_reference` | `clean` | 68.8 (67.8–69.7) | 89.5 (87.8–90.9) | 47.1 (44.6–49.6) | 84.3 (82.4–86.1) | 20.1 (18.1–22.2) | 98.8 (98.1–99.2) | 73.0 (70.7–75.2) |
| `zonos3-mini_embedding` | `clean` | 95.9 (95.5–96.3) | 99.2 (98.6–99.5) | 98.7 (98.0–99.2) | 79.9 (77.8–81.8) | 98.9 (98.3–99.3) | 99.7 (99.3–99.9) | 98.9 (98.2–99.3) |
| `zonos3-mini_reference` | `clean` | 97.0 (96.6–97.3) | 99.4 (98.9–99.7) | 99.3 (98.8–99.6) | 85.2 (83.3–86.9) | 98.7 (98.0–99.2) | 100.0 (99.7–100.0) | 99.1 (98.4–99.4) |

### Qwen3-ASR vs Cohere Transcribe

| System | ref | Qwen % | Cohere Transcribe % | agree % | κ | Q only | 2nd only |
|---|---|--:|--:|--:|--:|--:|--:|
| `kokoro` | `clean` | 88.0 | 84.9 | 89.3 | 0.54 | 625 | 342 |
| `qwen3-0.6b` | `clean` | 65.9 | 65.8 | 91.3 | 0.81 | 393 | 387 |
| `qwen3-1.7b` | `clean` | 87.1 | 88.8 | 93.2 | 0.68 | 227 | 382 |
| `voxcpm2` | `clean` | 71.6 | 73.1 | 92.5 | 0.81 | 268 | 405 |
| `zonos2_accurate` | `clean` | 94.7 | 94.4 | 98.3 | 0.83 | 88 | 68 |
| `zonos2_notn` | `clean` | 53.6 | 52.4 | 93.4 | 0.87 | 351 | 242 |
| `zonos3-mini-notn_embedding` | `clean` | 67.1 | 66.8 | 94.2 | 0.87 | 277 | 242 |
| `zonos3-mini-notn_reference` | `clean` | 68.8 | 69.9 | 93.3 | 0.84 | 248 | 351 |
| `zonos3-mini_embedding` | `clean` | 95.9 | 95.4 | 97.4 | 0.68 | 139 | 98 |
| `zonos3-mini_reference` | `clean` | 97.0 | 96.8 | 97.6 | 0.60 | 115 | 101 |

### Does the carrier sentence move the rate?

Each category's carriers come from five authors, about 300 items each (±5 points per author). Per category: the lowest and highest author pass rate (Qwen3-ASR) and the χ² p of "every author's carriers pass alike", six tests per leaf. A small p says the sentence, not only the entity, decides some readings.

| System | ref | digits | telephone | characters | money | date | address |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|
| `kokoro` | `clean` | 98.0–99.6 · p 0.351 | 51.5–59.2 · p 0.368 | 72.7–78.7 · p 0.267 | 99.1–100.0 · p 0.115 | 99.6–100.0 · p 0.350 | 99.3–100.0 · p 0.441 |
| `qwen3-0.6b` | `clean` | 93.8–98.5 · p 0.052 | 40.1–43.1 · p 0.927 | 78.1–80.5 · p 0.963 | 13.5–18.8 · p 0.328 | 95.8–97.8 · p 0.688 | 64.5–69.3 · p 0.805 |
| `qwen3-1.7b` | `clean` | 98.9–100.0 · p 0.185 | 75.8–81.4 · p 0.456 | 80.9–84.6 · p 0.717 | 69.6–73.6 · p 0.867 | 96.9–98.7 · p 0.548 | 88.4–94.8 · p 0.020 |
| `voxcpm2` | `clean` | 98.1–99.7 · p 0.387 | 12.8–17.9 · p 0.349 | 81.9–86.9 · p 0.513 | 44.3–49.5 · p 0.743 | 96.7–99.1 · p 0.188 | 84.6–89.9 · p 0.402 |
| `zonos2_accurate` | `clean` | 97.2–98.5 · p 0.851 | 96.6–98.9 · p 0.252 | 73.0–77.3 · p 0.665 | 98.7–99.4 · p 0.847 | 99.1–100.0 · p 0.332 | 98.1–99.3 · p 0.726 |
| `zonos2_notn` | `clean` | 54.6–62.2 · p 0.363 | 23.2–28.0 · p 0.692 | 57.9–62.5 · p 0.761 | 17.1–20.6 · p 0.842 | 94.9–97.1 · p 0.759 | 55.6–65.5 · p 0.089 |
| `zonos3-mini-notn_embedding` | `clean` | 92.7–93.7 · p 0.992 | 36.7–52.3 · p 0.002 | 78.7–84.0 · p 0.528 | 13.9–18.8 · p 0.503 | 98.6–99.7 · p 0.685 | 63.8–72.6 · p 0.116 |
| `zonos3-mini-notn_reference` | `clean` | 85.3–92.3 · p 0.085 | 44.6–50.0 · p 0.692 | 83.2–85.5 · p 0.946 | 17.7–22.5 · p 0.566 | 98.2–99.3 · p 0.584 | 71.4–74.7 · p 0.847 |
| `zonos3-mini_embedding` | `clean` | 98.7–99.6 · p 0.686 | 98.1–99.3 · p 0.526 | 74.9–83.3 · p 0.104 | 98.7–99.1 · p 0.996 | 99.3–100.0 · p 0.467 | 98.5–99.0 · p 0.976 |
| `zonos3-mini_reference` | `clean` | 98.7–99.7 · p 0.501 | 98.8–100.0 · p 0.348 | 82.9–86.2 · p 0.754 | 98.1–100.0 · p 0.156 | 100.0–100.0 · p - | 98.8–99.3 · p 0.967 |
