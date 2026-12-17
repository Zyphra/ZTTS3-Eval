# Dialogue tone following — what was found, and why it is archived

**Status: archived experiment, not a benchmark dimension.** The question was
whether a TTS model that hears the dialogue before its line delivers the line
in a tone that follows the conversation. It does, a little, and the result
replicates for one model — but the effect is about a tenth of a standard
deviation and the audio probes that measure it respond to the recording room
more than to the delivery, so it cannot rank systems. This note is the record:
the design, the results, the checks that limit them, and what a usable test
would need. Code and data stay in the repo so every number here can be
regenerated.

## Design

**Arms.** Each model generates every target line twice: with the real dialogue
before it (`real`: the turns that preceded the line, as audio with text) and
without it (`none`: the line and the voice prompt alone). Models:
CSM-turns (`csmturns_zonos3mini-mect60k-lead32-step-25000`, a ZONOS3 Mini
conversation fine-tune) and Sesame CSM-1B (`sesame_csm1b`).

**Following.** For an item, the response's mean distance to the previous turns
of other items — same speaker of the previous turn, other conversations —
minus its distance to its own previous turn. A response unrelated to its turn
scores 0 on average; all turns compared went through the same item selection.
Distances are in points of the set's chance distance (the mean distance
between two different real recordings; 100 = no closer than an unrelated
turn). The context gain is following with context minus without, item by item.
An earlier control (a randomly drawn turn from another conversation) was
dropped: the selected previous turns were more animated than random ones,
which made unrelated responses score below 0.

**Probes.** LAION's Whisper-Base emotion / voice model
(`scripts/score/score_laion_ev.py`): its nine affective delivery dimensions
(LAION tone) and 40 emotion intensities (LAION emotions), co-primary. Neither
contains a noise or recording-quality score.

**Lock.** `scripts/analysis/confirm_tone_following.py` fixed sets, probes, control,
failure rule (runaway, cut at the length cap, no word recovered by the ASR,
missing: removed from both arms), clean reference condition, all items, Holm
over the two probes per model, conversation-clustered bootstrap and sign-flip
tests. Its sha256 was recorded in `assets/locks/tone_following.json` before any
confirmation item was scored; every report states whether it ran the locked
code.

## Results

**Confirmation — MELD dev + train (`dialogueroll`, 2,000 items, 800 Friends
conversations, no turn of the test split the analysis was designed on).**
`*` = Holm-adjusted p < 0.05.

| model | probe | context gain | 95% CI | with context | without |
|---|---|--:|---|--:|--:|
| CSM-turns | LAION tone | +2.8* | [+1.4, +4.2] | +6.6 | +3.7 |
| CSM-turns | LAION emotions | +2.3* | [+1.4, +3.2] | +5.5 | +3.2 |
| Sesame CSM-1B | LAION tone | +2.3* | [+0.9, +3.6] | +6.5 | +4.3 |
| Sesame CSM-1B | LAION emotions | +1.2* | [+0.4, +2.1] | +4.8 | +3.6 |

Real recordings' own following (a ceiling; it includes the recording
conditions they share with their previous turn): tone +8.6, emotions +6.0.
Failed generations: 9.3 / 5.1 % (CSM-turns with / without), 9.0 / 7.7 %
(Sesame). The 173 MELD test-split items the analysis was designed on gave the
same direction (+1.2 to +2.3) with intervals crossing 0.

**Replication — CoT-TTS English evaluation split (`cottts`, 400 lines from
films, TV and radio dramas; `scripts/analysis/replicate_tone_following.py`, written
before its data were scored).**

| model | probe | context gain | 95% CI | Holm p |
|---|---|--:|---|--:|
| CSM-turns | LAION tone | +0.7 | [−1.6, +3.0] | 0.73 |
| CSM-turns | LAION emotions | −0.7 | [−2.4, +0.7] | 0.73 |
| Sesame CSM-1B | LAION tone | +3.0* | [+0.9, +5.2] | 0.005 |
| Sesame CSM-1B | LAION emotions | +2.3* | [+0.9, +3.7] | 0.001 |

The release has no speaker labels, turn boundaries or source ids, so partners
are all other items, the previous turn is the history's last 3 s, and each
item is its own resampling unit. Without speaker labels, voice similarity also
counts as following: both models already follow at +8 to +9 on tone without
context. The context gain cancels the reference clip's voice but not copying
the history speaker's voice.

## Checks that limit the result

**Recording-condition copying** (`scripts/analysis/check_channel_copying.py`, post-lock,
MELD confirmation). On LAION's background-noise and recording-quality scores
alone, CSM-turns' context gain is +7.3 [+4.6, +10.0], as large as the real
recordings' own following on those scores (+7.8); Sesame's is +1.6
[−0.9, +4.1]. With the six noise / quality scores linearly regressed out
(fitted on the real recordings only), the tone gains become CSM-turns +1.5
[+0.2, +2.9] and Sesame +1.7 [+0.3, +3.1]; emotions +1.9 and +0.9. About half
of CSM-turns' tone gain is reproducing the scene's recording conditions; its
CoT-TTS result (+0.7) is consistent with the regression-adjusted +1.5. Sesame
barely copies and replicates.

**Where the gain is.** Post-hoc split of the MELD confirmation by line length
(LAION tone): CSM-turns +4.0 / +3.2 / +1.8 and Sesame +2.8 / +2.7 / +1.6 for
3–5, 6–9 and 10+ words, while the actors follow equally at every length
(+8.5 to +8.8). Longer text fixes the delivery more, so hearing the dialogue
adds less. Not part of the locked test.

**No audio-editing control exists with these probes.** The clean test of
copying — regenerate with the real context heard in another room — needs a
transform that changes the recording conditions without changing the
delivery. Two were gated on 60 MELD turns and failed:

* Demucs vocal separation: MELD's context turns hold almost no separable
  background (median 0.02 % of energy outside the vocal stem); their
  recording conditions are the room and microphone on the voice itself.
* Measured room responses and noises (OpenSLR 28) in six combinations: every
  variant that moved LAION's recording-condition scores also moved its tone
  scores by about a third as much — 14 points of chance distance for the
  gentlest (noise at 20 dB), 41 for the strongest — systematically (more
  serious, more hesitant, colder). Any swapped context would differ in
  measured tone by more than the effect under test.

LAION's delivery dimensions respond to the room; any probe trained on
in-the-wild emotional speech is likely to share this.

## Why it is not a benchmark dimension

* **Small effect.** Context gains of +1 to +3 points are about 0.10–0.15
  standard deviations; even the actors' following is only about 0.2–0.35.
  Telling two systems' gains apart by 1 point would take about 3,000 items per
  comparison, and the two models already trade places between corpora.
* **Confounded probe.** Ordinary room and noise changes move the probe more
  than any context effect measured.
* **Not validated against listeners.** Every number is model-scored.

## What a usable test would need

Hold the line fixed and vary only the context: one target sentence, two
authored contexts calling for opposite deliveries ("Oh, great." after good
news vs after a disaster), and score whether the model's two readings differ
in the direction the contexts call for. Text, voice and recording conditions
are identical within a pair, so the room sensitivity cancels, and lines whose
text already fixes the delivery are excluded by construction. Natural corpora
do not supply such pairs — all of MELD has 62 lines of 3+ words that recur with
different emotion labels, mostly fillers — so they must be written. This is
the design of CAST (Turetzky et al., Interspeech 2026, word stress) applied to
tone.

## Reproduce

| step | command |
|---|---|
| MELD (all splits) | `python scripts/prep/acquire_meld.py` |
| CoT-TTS eval split | `python scripts/prep/acquire_cottts.py`, then `~/.venvs/ttsds/bin/python scripts/prep/transcribe_cottts.py` |
| sets | `python scripts/prep/build_eval_sets.py --all --text dialogueroll` (and `cottts`) |
| generations | `CROSS_SETS=dialogueroll_clean CROSS_SYSTEMS=<system> sbatch --export=ALL slurm/cross_dev_job.sh` for the four systems |
| scores | `scripts/score/score_emotion.py --human`; `scripts/score/score_laion_ev.py --human / --context / --previous / --decode` |
| locked test | `python scripts/analysis/confirm_tone_following.py --out results/tone_following.md` |
| copying check | `python scripts/analysis/check_channel_copying.py --out results/channel_copying.md` |
| replication | `python scripts/analysis/replicate_tone_following.py --out results/tone_following_cottts.md` |

The exploratory analysis behind the design is
`scripts/analysis/analyze_dialogue_context.py` (`--full` for every comparison); the
earlier dialogue families (`dialogue`, `multidialog`, `multidialogroll`) are
described in `../README.md`.
