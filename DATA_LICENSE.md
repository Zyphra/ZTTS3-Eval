# Data licensing

The **code** in this repository is licensed under Apache-2.0 (see [`LICENSE`](LICENSE)).
The **audio and text data** under `data/` and vendored annotations are *not*
covered by that license — each source dataset carries its own terms, summarized below. By using these data you
agree to the upstream licenses.

> **At a glance:** the FLEURS-R–derived Clean set is CC-BY-4.0; the YODAS3-derived
> In-The-Wild set is CC-BY-3.0 and is sourced from YouTube. Several family sets and
> vendored corpora below are non-commercial (research use only).

## `data/clean/` — FLEURS-R

Built from [`google/fleurs-r`](https://huggingface.co/datasets/google/fleurs-r)
(a restored version of Google FLEURS).

- **License:** Creative Commons Attribution 4.0 ([CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)).
- **Attribution:** Ma et al., *FLEURS-R: A Restored Multilingual Speech Corpus for
  Generation Tasks*, [arXiv:2408.06227](https://arxiv.org/abs/2408.06227); built on
  FLEURS (Conneau et al.). See the citation block in the [README](README.md#citation).

## `data/in-the-wild/` — YODAS3

A 48-language in-the-wild subset of [`espnet/yodas3`](https://huggingface.co/datasets/espnet/yodas3)
(revision `81d802f45a1c1e1f5331260484dacf1fbea81981`), YouTube audio with caption tracks.

- **License:** Creative Commons Attribution 3.0 ([CC-BY-3.0](https://creativecommons.org/licenses/by/3.0/)),
  the license under which the source videos were published.
- **Content:** per item, a prompt clip and the real recording of the target text
  (`waveform/`, `target_wav/`): two non-overlapping segments of one video, at least
  1 s apart, speaker-verified; texts are the video's own captions. The selection
  manifest (video id, shard, segment times, gate scores) is
  `data/in-the-wild/_selection/manifest.tsv`; `scripts/prep/prepare_yodas3.py` rebuilds
  the set from the source dataset.
- **Attribution:** Chen et al., *YODAS v3: Over 1 Million Hours of High-Bandwidth,
  Stereophonic, Multilingual Speech*, Interspeech 2026. The dataset card asks
  re-releases to carry this citation:

```
@inproceedings{chen26d_interspeech,
  title     = {{YODAS v3: Over 1 Million Hours of High-Bandwidth, Stereophonic, Multilingual Speech}},
  author    = {William Chen and Shinnosuke Takamichi and Sayaka Shiota and Satoru Fukayama and Samuele Cornell and Shinji Watanabe},
  year      = {2026},
  booktitle = {{Interspeech 2026}},
  pages     = {5367--5372},
  doi       = {10.21437/Interspeech.2026-386},
  issn      = {2958-1796},
}
```

## `vendor/nemo_tn/EngConf.txt` — NeMo context-aware normalization annotations

- **Attribution/source:** NVIDIA NeMo-text-processing contributors,
  [EngConf.txt at commit c44dbb5a362817c5893315bcd6c474c96add7ec5](https://github.com/NVIDIA/NeMo-text-processing/blob/c44dbb5a362817c5893315bcd6c474c96add7ec5/data/EngConf.txt).
- **License:** [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), as stated
  in the dataset header. This is separate from the repository's Apache-2.0 code license.
- **Changes:** none; the upstream file is retained verbatim. Commit, source URL
  and SHA-256 are recorded in `vendor/nemo_tn/EngConf.provenance.json`.
- **Use:** exact-context accepted/rejected verbalizations for §4.2 grading.
  Loading an annotation does not mean its prompt was synthesized or audio-adjudicated.

## `vendor/nemo_tn/data_text_normalization/test_cases_*.txt` — NeMo TN unit-test cases

- **Attribution/source:** NVIDIA NeMo-text-processing contributors,
  [NVIDIA/NeMo-text-processing](https://github.com/NVIDIA/NeMo-text-processing),
  the English text-normalization `test_cases_<class>.txt` files (`written~spoken`
  lines) and `test_cases_normalize_with_audio.txt` (a written form followed by its
  alternative spoken forms).
- **License:** Apache-2.0; the upstream license text is `vendor/nemo_tn/LICENSE`.
  The files carry no separate data license.
- **Changes:** none; the files are retained verbatim. The vendored copy does not
  record the upstream commit; the SHA-256 of every file used is recorded in the
  `text_source` of each `data/normx_*/en/provenance.json`.
- **Use:** the written tokens and accepted spoken forms of the `normx` text family
  (`scripts/prep/build_eval_sets.py`, `NORMX_TOKENS`). Only hand-selected pairs are used;
  lines marked `(incorrect normalization)` and forms that are not plain words are
  left out.

## `vendor/librispeech_long/` — LibriSpeech-Long

- **Attribution/source:** Google DeepMind's [LibriSpeech-Long](https://github.com/google-deepmind/librispeech-long),
  derived from [LibriSpeech](https://www.openslr.org/12) (Panayotov et al.).
  The vendored Hugging Face repackaging is
  [`ilyakam/librispeech-long`](https://huggingface.co/datasets/ilyakam/librispeech-long),
  revision `a5bb3ef1a678743ef6c6d1014f8f731d8c56c5e7`; file hashes are in `assets/manifest/core.json`.
- **License:** [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
- **Probe use:** the acoustic §4.2 experiment selects the shortest complete
  test-clean passage per speaker as a transfer check. Extracted audio bytes are
  unchanged; selection and provenance are recorded alongside the probe.

## `vendor/an4/an4/` — CMU AN4

- **Attribution:** Copyright 1991–2005 Carnegie Mellon University.
- **License:** permissive CMU terms, including retention of the copyright,
  conditions and disclaimer; see the complete [AN4 license](vendor/an4/an4/LICENSE).
- **Probe use:** original audio and supplied word transcripts, with
  speaker-disjoint tuning/held-out partitions. Counterfactual transcript edits
  are experimental candidates, not changes to the supplied transcript files.

## `vendor/meld/` and `data/dialogue_*/`, `data/dialogueroll_*/` — MELD (Friends)

- **Attribution/source:** Poria et al., MELD: A Multimodal Multi-Party Dataset
  for Emotion Recognition in Conversations (ACL 2019). Annotations:
  [declare-lab/MELD `{test,dev,train}_sent_emo.csv` at commit ca3e1266](https://github.com/declare-lab/MELD/tree/ca3e1266db4cc4a4e802156e2f721c4cd114a696/data/MELD);
  audio: the 16 kHz FLAC extraction in
  [ajyy/MELD_audio `archive/{test,dev,train}.tar.gz` at revision 90175e52](https://huggingface.co/datasets/ajyy/MELD_audio).
  `dialogue` uses the test split; `dialogueroll` dev and train only.
- **License:** annotations GPL-3.0; the audio is excerpts of the TV series
  *Friends*, usable for research only. Neither the audio nor the sets built
  from it are committed or released.
- **Changes:** none to the files; `scripts/prep/acquire_meld.py` pins every source by
  SHA-256 (`vendor/meld/provenance.json`), and the builder maps curly quotes,
  ellipses and dashes in the utterance text to ASCII.

## `vendor/multidialog/` and `data/multidialog_*/` — MultiDialog

- **Attribution/source:** Park et al., Let's Go Real Talk: Spoken Dialogue Model
  for Face-to-Face Conversation (ACL 2024),
  [IVLLab/MultiDialog at revision 18c793a3](https://huggingface.co/datasets/IVLLab/MultiDialog):
  Amazon Topical-Chat conversations performed by 12 actors in pairs, one wav per
  turn with the emotion it was acted in. Only the held-out splits (test_freq,
  test_rare, valid_freq, valid_rare) are fetched.
- **License:** the dataset card says `cc` without naming a variant; its loading
  script declares Apache-2.0; the texts are Topical-Chat's (CDLA-Sharing-1.0).
  Used for research only; neither the audio nor the `multidialog_*` sets are
  committed or released.
- **Changes:** none to the files; `scripts/prep/acquire_multidialog.py` pins every file
  by revision and SHA-256 (`vendor/multidialog/provenance.json`), and the builder
  applies the same quote/ellipsis/dash mapping as for MELD.

## `vendor/cottts/` and `data/cottts_*/` — ISCSLP 2026 CoT-TTS evaluation split

- **Attribution/source:** Xue et al., ISCSLP 2026 CoT-TTS Challenge (arXiv
  2606.21933) and Bian et al., COT-TTS (arXiv 2609.22697):
  [HKUSTAudio/ISCSLP2026-CoT-TTS `eval-dataset/en` at revision 968bbb0e](https://huggingface.co/datasets/HKUSTAudio/ISCSLP2026-CoT-TTS):
  400 English lines from films, TV and radio dramas, each with its dialogue
  history as audio, a reference clip of the speaker and the real target.
- **License:** the dataset's non-commercial research-use licence v1.0
  (`vendor/cottts/LICENSE.md`): research use only, no redistribution, no
  reconstruction of the source media. Neither the audio nor the `cottts_*`
  sets are committed or released.
- **Changes:** none to the files; `scripts/prep/acquire_cottts.py` pins the revision
  and records every file's SHA-256 (`vendor/cottts/provenance.json`).
  The release has no transcripts of the history or reference audio;
  `scripts/prep/transcribe_cottts.py` adds Whisper large-v3 transcripts
  (`vendor/cottts/transcripts.jsonl`).

## `vendor/nonverbal/` and `data/nonverbal_*/` — non-verbal vocalizations

- **Attribution/source:** real speech clips around one non-verbal vocalization
  (laugh, cough, throat-clear, sigh, panting, breath, crying), and a second clip of
  the same speaker as the voice prompt, from these research-licensed corpora:

  | source | license |
  |---|---|
  | HiFiTTS-2 | CC-BY-4.0 (HiFiTTS-2 metadata); audio: LibriVox, public domain |
  | VoxBlink2 | CC-BY-NC-SA-4.0 |
  | Emilia (en, zh), via VoxBox | CC-BY-NC-4.0 (Emilia; VoxBox aggregation CC-BY-NC-SA-4.0) |
  | seamless-interaction (`facebook/seamless-interaction`) | CC-BY-NC-4.0 |

- **Labels:** the laugh labels come from an in-house silver rule over in-house
  detector annotations (silver.v1, sha256
  `f1759eb3428f55229f236d196391584ef9e7acdf258e2916081fc78db03b9fba`; listening
  audit lower 90% bound 0.899). Every other label is an in-house detector proposal
  (the breath direction, inhale / exhale, is a hypothesis from the event's position
  between words) confirmed either by a human listener or, where no listener judged
  it right or wrong, by a yes answer from Qwen3-Omni-30B-A3B-Instruct (Apache-2.0)
  asked whether the clip contains that event; each item records which. The labels
  are not a published annotation of any of the sources.
- **Selection:** by an internal acquisition script that is not part of the
  repository; it writes `vendor/nonverbal/` (candidates, wavs and a
  `provenance.json` with every rule, count, the model judge's revision and the
  verdict files' sha256), which `scripts/prep/build_eval_sets.py` reads.
- **License:** non-commercial overall (Emilia, VoxBlink2 and seamless-interaction
  are NC). Neither `vendor/nonverbal/` nor the `nonverbal_*` sets are committed or
  released.
- **Excluded sources:** WenetSpeech4TTS (neighbouring windows are not the same
  speaker, so no same-speaker prompt can be found); Common Voice English and MLS
  English (their VoxBox ids carry no speaker); LibriTTS-R and VCTK (breaths only,
  already plentiful elsewhere); EARS and Expresso (fewer than 3 candidates of any
  tag); every other corpus for lacking a usable license or restricting use or
  redistribution.

## `data/stylechan_*/` — EARS

- **Attribution/source:** Richter et al., "EARS: An Anechoic Fullband Speech Dataset
  Benchmarked for Speech Enhancement and Dereverberation", Interspeech 2024
  ([facebookresearch/ears_dataset](https://github.com/facebookresearch/ears_dataset)):
  read by `scripts/prep/build_eval_sets.py` from a local copy (`EARS_ROOT`). The
  `stylechan` prompts are each speaker's regular, whispered and loud reading of one
  passage, cut to ~8 s; `room` and `tel` pass the regular prompt through the OpenSLR
  28 room chain and G.711.
- **License:** CC-BY-NC-4.0. The `stylechan_*` sets are built locally and never
  committed or released.
- **Changes:** trimming, resampling and the channel chains above. The target lines of
  `stylechan` and the items of `irregular`, `pseudoword`, `phoneseq`, `repetition` and
  `punctprosody` are authored in this repository (`scripts/prep/suite_family_items.py`,
  FLEURS-R prompts); `lengthsweep` reuses the texts of the `oration`, `longform`,
  Clean and In-The-Wild sets under their own terms.

## §4.2 provisional estimator calibration

- **SpeechJudge-Data:** [RMSnow/SpeechJudge-Data](https://huggingface.co/datasets/RMSnow/SpeechJudge-Data),
  CC-BY-NC-4.0, gated access under the publisher's terms. Calibration uses
  downloaded labels/audio locally; neither access approval nor this repository's
  Apache license grants blanket redistribution rights. Publisher snapshots and
  hashes are retained under local SpeechJudge-42 calibration files (not redistributed).
- **SNuC v3:** Barker et al., [The Sheffield Numbers Spoken Language Corpus](https://doi.org/10.15131/shef.data.19673772.v3),
  CC-BY-NC-4.0 as recorded by the v3 author metadata. This version-specific pin
  corrects the older unversioned CC-BY-NC-SA label in historical notes. Source
  hashes, the author transcription-method quote, and original rows are retained
  under local SNUC calibration files (not redistributed). The entity family's human
  instrument ceiling (`data/ceiling_snuc/en`, built locally by
  `scripts/prep/build_entity_ceiling.py --source snuc`) reads the same v3 audio; it is
  not redistributed.
- **Scope:** `normalization42-release-v1` is tagged `nc` because it uses these
  calibration sources and MMS-1B-all. It is not the class-A-only transcript
  diagnostic. Provisional estimates and source-bound model-panel projections
  are distinct from the underlying third-party calibration audio.

## `data/longform51_controls/{en,zh}/` — §5.1 long-chapter human controls

Built by the retired protocol-v2 acquisition scripts (`acquire_51_controls_en.py` /
`_zh.py`, not part of this repository); the directory is gitignored and every file
hash is pinned in `assets/manifest/core.json` under `longform51_controls_{en,zh}`.

- **Audio (both languages):** LibriVox chapter recordings, fetched from
  archive.org. LibriVox releases all its recordings into the
  [public domain](https://librivox.org/pages/public-domain/). Reader
  announcements are left in the files; the observer trims them from the scored span.
- **English texts:** Project Gutenberg etexts as redistributed in LibriSpeech
  `original-books.tar.gz` (public domain in the USA / Project Gutenberg License;
  the LibriSpeech redistribution and `raw-metadata` are CC-BY-4.0, (c) 2014
  Vassil Panayotov). Chapter mapping via `openslr.org/resources/12/raw-metadata.tar.gz`.
- **Chinese texts:** six books from Project Gutenberg (public domain); the rest
  from zh.wikisource, whose site text is
  [CC-BY-SA-4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.zh) over
  public-domain works (per-book statement in `provenance.json`). Reference texts
  are used only to force-align the recordings and are not redistributed.
- **Use:** the per-language human control behind the frozen §5.1 quantiles in
  `assets/manifest/longform51_calibration_{en,zh}.json`. No SUT is trained or
  tuned on them.

## `data/longform51_mls/en/` — §5.1 MLS passage arm

Derived text only: 20 passages of 3–4 minutes built by the retired protocol-v2 script
`acquire_51_mls_passages.py` (not part of this repository) from Multilingual LibriSpeech English, via
the HuggingFace repackaging [`parler-tts/mls_eng`](https://huggingface.co/datasets/parler-tts/mls_eng)
(`data/dev-00000-of-00001.parquet`; SHA-256 in `assets/manifest/core.json` and
`provenance.json`).

- **License:** [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), as MLS
  publishes it. MLS audio derives from LibriVox public-domain recordings.
- **Attribution:** Pratap et al., *MLS: A Large-Scale Multilingual Dataset for
  Speech Research*, Interspeech 2020.
- **What is kept:** the derived `index.json` / `provenance.json` (passage text and
  provenance) are tracked; the 248 MB source parquet under `_src/` is gitignored
  and re-downloaded by the script. No MLS audio is redistributed — this arm is
  SUT input only and has no paired human control.

## Scoring models

The models used to *score* generations have their own licenses; they are not
redistributed here (they are fetched at runtime). See [`NOTICE`](NOTICE) for the
full list with source URLs and licenses.

## Control & dialogue families (`duet`, `instruct`, `pauses`, `stream`)

All four control sets are generated locally by `scripts/prep/build_eval_sets.py` and gitignored:
- **`duet_clean`**: prompts from VCTK-Corpus-0.92 (CC-BY-4.0, requires `$VCTK_ROOT`) and scripts derived from Taskmaster-3.
- **`instruct_clean`**: prompts from FLEURS-R (CC-BY-4.0); scoring references optional local EARS (CC-BY-NC-4.0, `$EARS_ROOT`) and ESD (non-commercial research only, `$ESD_META` / `$ESD_AUDIO`).
- **`pauses_clean`** & **`stream_clean`**: prompts from FLEURS-R (CC-BY-4.0).
