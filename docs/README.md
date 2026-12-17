# docs/

Documentation and result reports for ZTTS3-Eval.

## Live (root of repo)
- [`../RESULTS_CURRENT.md`](../RESULTS_CURRENT.md) — results snapshot, regenerated from `results/`.
  (`experimental-tts*` rows are internal in-house checkpoints — not externally downloadable or reproducible.)
- [`../RESULTS_CONDITIONS.md`](../RESULTS_CONDITIONS.md) — condition cross: every text family under every reference condition (clean, telephone, GSM, short, room, cross-lingual), from `scripts/results_doc/build_conditions.py`.
- [`../RESULTS_ENTITY.md`](../RESULTS_ENTITY.md) — `entity` / `entityx` family results (method in [`entity_eval.md`](entity_eval.md)).
- [`../RESULTS_CORESET.md`](../RESULTS_CORESET.md) — coreset panels and their accuracy (method in [`coreset.md`](coreset.md)).
- [../README.md](../README.md) — overview, data, metrics, usage, repository layout
- [`../DATA_LICENSE.md`](../DATA_LICENSE.md) — dataset licenses (FLEURS-R, YODAS3, and the text-family sources).
- [`../NOTICE`](../NOTICE) — third-party code / scoring-model attribution.

## Here
- [`pitch_range.md`](pitch_range.md) — register-normalized pitch range (split-half ceiling, 500-uid sample), per-utterance paired prosody on ITW, and the melody-carpet contour view.
- [`mpm_itw_limits.md`](mpm_itw_limits.md) — why MPM span is FLEURS-R only: measured anchor collapse on VoxBlink2 (ZTTS2-Eval), four rejected fixes, and a known loudness confound.
- [`asr_whisper_vs_qwen.md`](asr_whisper_vs_qwen.md) — ASR-backend comparison (Qwen3-ASR vs Whisper, and omniASR for the languages neither covers) behind the routing rule.
- [`coreset.md`](coreset.md) — coreset panel method, accuracy, and limits, the Clean panel provenance and the YODAS3 In-The-Wild panels (see also `RESULTS_CORESET.md`).
- [`edit_nature.md`](edit_nature.md) — what the GT edit-distance tail is made of (context for the reliability plates).
- [`rhythm.md`](rhythm.md) — mHuBERT-token rhythm metric (pause/stall and pace factors) and its perturbation validation.
- [`wer_tail_error_modes.md`](wer_tail_error_modes.md) — WER-tail error modes per language and the cross-script routing fix.
- [`controls_2026-08.md`](controls_2026-08.md) — methodology controls: ASR scorer self-favoritism (why English moved to Whisper), seen-speaker embedder, generation sampling variance, MPM loudness and edge silence, with-transcript rows, content filtering, Silero pauses and spans, pitch-track cleanup.
- [`unscoreable_2026-09.md`](unscoreable_2026-09.md) — why an untranscribable generation scores as maximum error (WER_CLIP 100) instead of dropping out of the mean.
- [`entity_eval.md`](entity_eval.md) — how the `entity` family is graded and how far to trust it: the literature, the instrument checks (second recogniser, spelled-out and human-speech ceilings, letter-level errors, repeated draws), the matcher versions and their known limits (results in `../RESULTS_ENTITY.md`); and `entityx`, the 1,500-per-category set built from author-written carriers.
- [`norm_eval.md`](norm_eval.md) — how the `norm` / `normcase` families (and `nsw` in English) are graded (span accuracy against every accepted reading after canonicalizing both sides, the gold audit, LLM adjudication and its reliability), the reported-failure cases in `normcase` and the scorer-v2 changes they brought, why WER against the written text was dropped, and the literature behind it. (`normx`, built from NeMo's own unit tests, was retired in the ZTTS3 redesign: its gold was the normalizer's.)
- [`pronunciation_gop.md`](pronunciation_gop.md) — pronunciation grading of the `homograph` family: GOP-SF-PC (phone-level) and EXC (word-level exemplar typicality), their validation against published training-free GOPs, and why `names` and the zv3 exemplars were dropped.
- [`gop_dashboard.html`](gop_dashboard.html) and [`gop_listen/`](gop_listen/) — standalone presentation of the pronunciation instruments (GOP-SF-PC and EXC benchmarks, listening examples, dev selection) and the audio clips it plays; open the file directly in a browser. Rebuilt by `.venv/bin/python scripts/results_doc/build_gop_dashboard.py` (clips by `scripts/results_doc/build_gop_listening.py`). Per-system pronunciation results are in the explorer's pronunciation view.
- [`eval_suite_roadmap.md`](eval_suite_roadmap.md) — the plan behind the Eval suite additions (frequency axis, duration-conditioned failure, discreteness, the seven item-bank families, speaker rarity, codec floor, teacher-forced likelihood, scaling arms) and where each now lives; the methods themselves are in `../README.md` (Tasks, Metrics).
- [`dialogue_tone_following.md`](dialogue_tone_following.md) — **archived.** Does hearing the dialogue make a TTS model follow the tone of the turn before its line? A locked MELD confirmation and a CoT-TTS replication (a small effect for Sesame CSM-1B; CSM-turns' effect is mostly copying the recording conditions), the two failed audio-editing controls, why it is not a benchmark dimension, and the contrastive-pair design a usable test would need.
- **Retired:** the TTS evaluation protocol v2.0 (six leaves, release gates, the `[E#]` evidence ledger, exit reports). Its documents, runners, job scripts and tests are not part of this repository; the live evaluation is the flat set-based one described in `../README.md`.
  - Still in the live tree, because the set-based eval uses them: `utils/channels.py` (telephony / GSM / room), `utils/spans.py` (alphanumeric canonicalization), `utils/gates.py`, `utils/alignment.py`, `utils/report.py`, `utils/regression.py`, `utils/perturb.py`, `scripts/analysis/validate_channels.py`, `scripts/analysis/run_d4_probes.py`, `scripts/setup/vendor_manifest.py`, `scripts/analysis/measure_an4_floors.py`, `scripts/analysis/measure_snuc_floor.py`.
- [`../scripts/results_doc/README.md`](../scripts/results_doc/README.md) — results-report pipeline.
