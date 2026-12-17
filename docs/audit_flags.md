# Audit flags

`utils/audit_flags.py` lists, per clip, evidence that a score may be the instrument's error
rather than the system's. It is the counterpart of `utils/failures.py`, which names clips the
generation failed. Flags never change a score. They are read from files the scorers already
write, so building them needs no GPU.

    python -m utils.audit_flags results/<sys>/<set>/<lang>
    .venv/bin/python scripts/analysis/audit_flags_report.py --out audit_flags.tsv

The report gives one row per leaf: the count of each flag, `audit_pct` (clips with any `audit`
flag), and the same share for the GT leaf of that set and language. When a leaf sits far above
its GT, read its flagged clips before reading its number.

| flag | severity | source | rule |
|---|---|---|---|
| `edge_pad` | info | `wav_res_ref_text.wer.raw.meta` | The WER transcript came from silence-padded audio: run_wer.py's edge-dropout fallback, below. |
| `asr_dropout` | audit | `.wer.raw` and `generation_report.json` | The transcript has fewer than half the reference tokens, at least 80% of them are reference tokens (character bigrams for zh/ja/ko/th/yue), and the audio is long enough for the whole text (at least 0.7× the human-rate duration, at most 60 s, not a runaway). |
| `repetition_count` | audit | `repetition_contrast.jsonl` | The likelihood count (`scripts/score/score_repetition_contrast.py`) is higher than the transcript count, by at least 5 nats. |
| `stutter` | audit | `stutter.jsonl` | The audio supports the reference with a 1–3 word span (1–6 characters in zh) said twice: the Qwen3-ASR or the verbatim-prompted Whisper standout (`scripts/score/score_stutter.py`) is above the 97.5th percentile of the human clean recordings of that language (`assets/audit/stutter_thresholds.json`), and the WER transcript does not already contain the doubled span. en, de and zh only. |

## Evidence

**Edge dropout (2026-12-08).** fluid-speech-pro returns an empty or truncated transcript for
many clips whose speech runs from the first to the last sample. Offline, Whisper large-v3 does
the same.
- On the omni_omnivoice-reftext In-The-Wild en leaf, 0.2 s of silence at both ends restored all
  10 empty and 7 truncated transcripts. Gain and resampling changed nothing.
- Padding every clip is not neutral. It hides real sentence-initial restarts and adds onset junk,
  which changed rankings on 2 of 8 clean and 5 of 14 In-The-Wild English leaves. So the padded
  transcript is used only as a fallback, for clips whose normal transcript holds less than half
  of the reference.
- Over the English leaves, the fallback changes only dropouts: port In-The-Wild 5.32 → 4.62,
  GT In-The-Wild 8.20 → 7.91, clean about 0, rankings unchanged.
- Whisper (offline, 34 In-The-Wild leaves): 91% of 1,195 short transcripts reproduce, padding
  restores 69% of them, and random controls are near-neutral (33.9 → 33.3).
- Scripts: `scripts/analysis/fluid_pad_rescore.py`, `fluid_pad_compare.py`,
  `dropout_edge_scan.py`, `whisper_pad_test.py`.

**ASR dropout.** The `asr_dropout` flag needs the length check. Without it, a TTS that stops
early (cosyvoice3 hi) and cap-length generations that utils/runaway.py misses (qwen3-tts-1.7b
ml: 164 s clips that its Malayalam human rate passes as normal) look the same as an ASR dropout
in the transcript. Thai garble shares single characters with any Thai reference, which is why
character languages compare bigrams.

**Repetition count (2026-12-06).** On 20 grader fails, the likelihood count matched the
transcript 14 times. In 5 of the other 6, the units are visible on the spectrogram, so the
transcript had collapsed repeats (or "tap-top" was hyphenated into one unit). The sixth was a
real under-count, which the likelihood got right.

Only that direction is flagged. On Kokoro (repetition_hard_clean, 300 items), which reads its text
exactly (its duration model gives every repeat its own ~0.3 s slot), the likelihood count is
exact for 96% of 6-repeat runs but only 66% of 11-repeat runs, and its misses are nearly all one
too few. The transcript is exact on 96-100% at every length. Of 15 confident disagreements there,
the likelihood was right in 0 of 11 where it counted fewer than the transcript and 3 of 4 where
it counted more (two of those transcripts had collapsed a 9- or 10-unit run to 1-2). So the
contrast score is an audit signal for collapsed transcripts, not a replacement count for long runs.

**Stutter (2026-12-07/08).** Recognisers clean stutters out of what they write (fluid,
Qwen3-ASR and Whisper all do), so WER under-counts real TTS restarts such as higgs's "The
first the first known…". The score is transcript-free: every 1–3 word span of the
reference is doubled in place, each candidate is scored against the audio, and the standout
is the best candidate's gain over the median candidate.
- Real higgs restarts (English clean, 162 positives found in fluid's transcripts, 169 WER-0
  negatives): AUC 0.90 for Qwen3-ASR, 0.87 for Whisper primed with a disfluent sentence
  (0.78 without the prompt). Both name the repeated words correctly about 90% of the time.
- Spliced stutters, 80 clips per language (AUC Qwen3 / prompted Whisper): de 0.85 / 0.91,
  zh 0.95 / 0.95 (character spans), en 0.91 / 0.90. Flagging when either is in the top
  2.5% of unedited clips caught 64% (en), 65% (de) and 92% (zh) of stutters while flagging
  4–5% of the originals. Deleted words barely move the score (AUC about 0.5), except
  Whisper in Chinese (about 0.7), so a zh flag raised by Whisper alone is weaker evidence.
- False alarms on real TTS run higher than on human speech: about 10–14% of WER-0 higgs
  clips were flagged by the earlier English cutoffs, and an acoustic twin check found most
  of them to be genuine false alarms. Treat the flag as "listen to this clip", not as an error.
- Cutoffs come from the human clean recordings (`results/gt_clean/<lang>`), not
  In-The-Wild, whose real disfluencies would raise them.
- Other languages need a splice test, a disfluent prompt in that language and GT cutoffs
  before the flag is turned on for them.

## Adding a flag

Write a `_<name>_flags(decode_dir, out)` that reads one artefact and appends
`{flag, source, detail}` per uttid, give it a severity in `SEVERITY`, and add a row to the
table above with the evidence behind its threshold.
