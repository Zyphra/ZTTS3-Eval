#!/usr/bin/env python3
"""Grade the `emotion` and `dialogue` text families with emotion2vec+, exactly as CV3-Eval does.

    EMO_PY=${EMO_PY:-$HOME/.venvs/emotion2vec/bin/python}
    $EMO_PY scripts/score/score_emotion.py --data data/emotion_tel/en \\
                                     --decode results/<sys>/emotion_tel/en
    $EMO_PY scripts/score/score_emotion.py --prompts data/emotion_tel/en
    $EMO_PY scripts/score/score_emotion.py --human data/dialogue_tel/en

What is measured is CV3-Eval's `scripts/eval_emotation.py`, unchanged: the
ModelScope `emotion_recognition` pipeline over `iic/emotion2vec_plus_large`,
`granularity="utterance"`, each wav loaded with `librosa.load(sr=16000,
duration=30)` (the 30 s cap), the hypothesis is the argmax over CV3's fixed
9-label list, and any load/inference failure is graded as `unk`. The score is
sklearn's `classification_report` over (reference emotion, hypothesis) for the
high level, the low level and all items, which is also printed to stdout in
CV3's layout. The one deliberate difference: CV3 parses the reference emotion
and level out of its uttid (`happy_high_uttid_1`); our uttids are
`<family>_<lang>_<NNNN>`, so they come from the `emotion`/`level` keys of the
set's `provenance.json` (written by scripts/prep/build_eval_sets.py). The family
(`text_family` in provenance) fixes the valid golds and levels: `emotion` is
CV3's angry/happy/sad at high/low intensity, the dialogue families (`dialogue`:
MELD, `multidialog`: MultiDialog) angry/happy/neutral/sad at carry/shift (does
the turn before carry the gold).

Runtime: modelscope/funasr live in their own venv (they would fight the main
.venv's vLLM pins), built by `scripts/setup/setup_emotion_env.sh` at
`~/.venvs/emotion2vec`; `EMO_PY` defaults to its interpreter. Started under any
other interpreter that cannot import modelscope, this script re-executes itself
under `$EMO_PY`. The model is loaded from the ModelScope cache directory (same
files as the hub id CV3 names), so scoring runs offline.

Outputs (both resume-gated: present => skipped unless `--overwrite`):

* `--decode` mode, next to `wavs/`: `emotion_match.txt` and
  `emotion_scores.jsonl` (per item: uttid, ref/hyp emotion, level, all 9 class
  scores; `scores` is null for a failed item).
* `--prompts` mode (emotion sets): `prompt_emotion.txt` and
  `prompt_emotion_scores.jsonl` in the set dir -- the prompt ceiling: does
  emotion2vec+ still recognize the prompt's emotion after the set's reference
  condition (tel/gsm/short/room/xling)?
* `--human` mode (dialogue sets): `human_emotion.txt` and
  `human_emotion_scores.jsonl` in the set dir -- the human ceiling: emotion2vec+
  on the real recording of each target turn (`target_wav.scp`), identical audio
  in every refcond. Its score vectors are what
  `scripts/analysis/analyze_dialogue_context.py` compares each generation against.
* `--context` mode (dialogue sets): `context_emotion_scores.jsonl` in the set dir
  -- emotion2vec+ on every context turn, real (`dialogue.jsonl`) and mismatched
  (`dialogue_mismatch.jsonl`); no gold, no footer. Not resume-gated per turn:
  the file is written whole.

`emotion_match.txt` / `prompt_emotion.txt` / `human_emotion.txt`:

    <uttid> <0|1> <ref_emotion> <hyp_emotion> <level> <top_score>
    ...
    avg <accuracy 0-1>
    #N_SCORED: <n>
    #N_EXPECTED: <n>
    #LEVEL: <high|low|carry|shift> <accuracy 0-1> <hit>/<n>
    #CLASS: <label> <precision> <recall> <f1> <support>      (all items)
    #MACRO_F1: <x>
    #WEIGHTED_F1: <x>
    #BY_LEVEL_CLASS: <level> <label> <precision> <recall> <f1> <support>
    #BY_LEVEL_F1: <level> <macro_f1> <weighted_f1>

Emotions are single tokens of CV3's label list (`unk` for a failure);
`top_score` is the argmax class score (`nan` for a failure). `#CLASS` /
`#BY_LEVEL_CLASS` are classification_report's rows: one per label occurring in
the references or hypotheses. An item whose wav is absent is not scored (CV3
only scores the wavs that exist); the gap shows as N_SCORED < N_EXPECTED and
fails the `--min-coverage` gate.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from utils.scp import load_scp, load_text  # noqa: E402

LABELS = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'other', 'sad',
          'surprised', 'unk']
#: text family -> (gold emotions, levels)
FAMILY_GRADES = {"emotion": (("angry", "happy", "sad"), ("high", "low")),
                 # `emotionx`: ESD acted emotion, one level
                 "emotionx": (("angry", "happy", "sad"), ("acted",)),
                 "dialogue": (("angry", "happy", "neutral", "sad"), ("carry", "shift")),
                 "multidialog": (("angry", "happy", "neutral", "sad"), ("carry", "shift")),
                 # `multidialogroll`: every usable turn of MultiDialog's windows, gold
                 # = its acted label, unbalanced; "curious" (Topical-Chat's "Curious to
                 # dive deeper") is no emotion2vec+ class, so it can never match.
                 "multidialogroll": (("angry", "curious", "disgusted", "fearful", "happy",
                                      "neutral", "sad", "surprised"), ("carry", "shift")),
                 # `dialogueroll`: a sample of every usable MELD dev/train turn, gold =
                 # its corpus label, unbalanced.
                 "dialogueroll": (("angry", "disgusted", "fearful", "happy", "neutral", "sad",
                                   "surprised"), ("carry", "shift"))}
#: Families whose sets carry the real target turn (`target_wav.scp`, `--human`).
DIALOGUE_FAMILIES = ("dialogue", "multidialog", "multidialogroll", "dialogueroll")
MAX_SECONDS = 30            # CV3: cap runaway TTS outputs; emotion2vec OOMs above
SAMPLE_RATE = 16000
MODEL_ID = "iic/emotion2vec_plus_large"
DEFAULT_EMO_PY = Path.home() / ".venvs" / "emotion2vec" / "bin" / "python"

OUT_NAME = "emotion_match.txt"
SCORES_NAME = "emotion_scores.jsonl"
PROMPT_OUT_NAME = "prompt_emotion.txt"
HUMAN_OUT_NAME = "human_emotion.txt"
CONTEXT_SCORES_NAME = "context_emotion_scores.jsonl"


# --------------------------------------------------------------------------- #
# items
# --------------------------------------------------------------------------- #
def load_items(data_dir):
    """`([(uttid, emotion, level)] in `text` order, family)`, references from provenance.

    `text` fixes the item set (it is what was synthesized); the reference
    emotion and level are the `emotion` / `level` keys of the matching
    `provenance.json` item -- never parsed from the uttid -- and must be valid
    for the set's `text_family`.
    """
    data_dir = Path(data_dir)
    text_path = data_dir / "text"
    prov_path = data_dir / "provenance.json"
    if not text_path.is_file():
        raise SystemExit(f"error: {text_path} does not exist")
    if not prov_path.is_file():
        raise SystemExit(f"error: {prov_path} does not exist -- the reference "
                         f"emotion and level are only recorded there")
    with open(prov_path) as f:
        prov = json.load(f)
    family = prov.get("text_family")
    if family not in FAMILY_GRADES:
        raise SystemExit(f"error: {prov_path} is a {family!r} set; emotion2vec+ grades "
                         f"{', '.join(FAMILY_GRADES)} sets only")
    emotions, levels = FAMILY_GRADES[family]
    by_uid = {it["uttid"]: it for it in prov.get("items", []) if "uttid" in it}

    items, bad = [], []
    for uttid in load_text(str(text_path)):
        rec = by_uid.get(uttid) or {}
        emo, level = rec.get("emotion"), rec.get("level")
        if emo not in emotions or level not in levels:
            bad.append(f"{uttid} (emotion={emo!r}, level={level!r})")
            continue
        items.append((uttid, emo, level))
    if bad:
        raise SystemExit(
            f"error: {len(bad)} uttid(s) in {text_path} have no valid "
            f"emotion/level in {prov_path} (first: {bad[0]}); this is not an "
            f"emotion set")
    return items, family


# --------------------------------------------------------------------------- #
# classification (CV3's loop body)
# --------------------------------------------------------------------------- #
def default_model():
    """The cached model dir if present (offline), else CV3's hub id."""
    cache = Path(os.environ.get("MODELSCOPE_CACHE",
                                Path.home() / ".cache" / "modelscope" / "hub"))
    local = cache / "models" / MODEL_ID
    return str(local) if (local / "model.pt").is_file() else MODEL_ID


def build_pipeline(model):
    from modelscope.pipelines import pipeline
    from modelscope.utils.constant import Tasks
    return pipeline(task=Tasks.emotion_recognition, model=model)


def load_audio(path):
    import librosa
    y, _ = librosa.load(path, sr=SAMPLE_RATE, duration=MAX_SECONDS)
    return y


def classify(uttid, path, infer, load=load_audio):
    """(hyp_emotion, scores | None) for one wav -- CV3's per-line logic.

    `infer(y)` is the pipeline call; any exception from loading or inference
    makes the hypothesis `unk`, as in CV3.
    """
    try:
        y = load(path)
        rec_result = infer(y)
        scores = rec_result[0]['scores']
        hyp_emo = LABELS[scores.index(max(scores))]
    except Exception as e:
        print(f"[warn] {uttid} failed: {e}", file=sys.stderr)
        return "unk", None
    return hyp_emo, [float(s) for s in scores]


def run(items, wav_paths, infer, load=load_audio):
    """[(uttid, ref, hyp, level, scores|None)] for every item whose wav exists."""
    rows = []
    for uttid, ref, level in items:
        path = wav_paths.get(uttid)
        if path is None or not os.path.isfile(path):
            continue
        hyp, scores = classify(uttid, path, infer, load)
        rows.append((uttid, ref, hyp, level, scores))
    return rows


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def report(refs, hyps):
    """classification_report(refs, hyps) as a dict (sklearn's numbers)."""
    from sklearn.metrics import classification_report
    return classification_report(refs, hyps, output_dict=True, zero_division=0)


def _class_rows(rep):
    return [(lab, v) for lab, v in rep.items()
            if lab not in ("accuracy", "macro avg", "weighted avg",
                           "micro avg")]


def render(rows, n_expected, levels):
    """The `emotion_match.txt` / `prompt_emotion.txt` / `human_emotion.txt` body,
    footers included; `levels` are the set family's (`FAMILY_GRADES`)."""
    lines = []
    for uttid, ref, hyp, level, scores in rows:
        top = max(scores) if scores else math.nan
        lines.append(f"{uttid} {int(ref == hyp)} {ref} {hyp} {level} {top:.4f}")
    n_ok = sum(1 for _, ref, hyp, _, _ in rows if ref == hyp)
    lines.append(f"avg {(n_ok / len(rows)) if rows else 0.0:.4f}")
    lines.append(f"#N_SCORED: {len(rows)}")
    lines.append(f"#N_EXPECTED: {n_expected}")
    for level in levels:
        sub = [r for r in rows if r[3] == level]
        if not sub:
            continue
        hit = sum(1 for r in sub if r[1] == r[2])
        lines.append(f"#LEVEL: {level} {hit / len(sub):.4f} {hit}/{len(sub)}")
    if not rows:
        return "\n".join(lines) + "\n"

    rep = report([r[1] for r in rows], [r[2] for r in rows])
    for lab, v in _class_rows(rep):
        lines.append(f"#CLASS: {lab} {v['precision']:.4f} {v['recall']:.4f} "
                     f"{v['f1-score']:.4f} {int(v['support'])}")
    lines.append(f"#MACRO_F1: {rep['macro avg']['f1-score']:.4f}")
    lines.append(f"#WEIGHTED_F1: {rep['weighted avg']['f1-score']:.4f}")
    for level in levels:
        sub = [r for r in rows if r[3] == level]
        if not sub:
            continue
        lrep = report([r[1] for r in sub], [r[2] for r in sub])
        for lab, v in _class_rows(lrep):
            lines.append(f"#BY_LEVEL_CLASS: {level} {lab} {v['precision']:.4f} "
                         f"{v['recall']:.4f} {v['f1-score']:.4f} "
                         f"{int(v['support'])}")
        lines.append(f"#BY_LEVEL_F1: {level} {lrep['macro avg']['f1-score']:.4f} "
                     f"{lrep['weighted avg']['f1-score']:.4f}")
    return "\n".join(lines) + "\n"


def render_scores(rows):
    """`emotion_scores.jsonl`: one object per scored item, all 9 class scores."""
    out = []
    for uttid, ref, hyp, level, scores in rows:
        out.append(json.dumps({
            "uttid": uttid, "ref_emotion": ref, "hyp_emotion": hyp,
            "level": level,
            "scores": dict(zip(LABELS, scores)) if scores else None,
        }))
    return "\n".join(out) + ("\n" if out else "")


def print_cv3_report(rows, levels):
    """CV3's stdout: classification_report(digits=3) per level, then for all."""
    from sklearn.metrics import classification_report
    by_level = [(lv, [r for r in rows if r[3] == lv]) for lv in levels]
    for name, sub in by_level + [("all", rows)]:
        print(f"====Score for {name}====")
        if sub:
            print(classification_report([r[1] for r in sub],
                                        [r[2] for r in sub], digits=3))


# --------------------------------------------------------------------------- #
# runtime
# --------------------------------------------------------------------------- #
def ensure_runtime():
    """Re-exec under $EMO_PY when this interpreter lacks modelscope."""
    try:
        import modelscope  # noqa: F401
        import funasr  # noqa: F401
        return
    except ImportError:
        pass
    emo_py = Path(os.environ.get("EMO_PY", str(DEFAULT_EMO_PY)))
    # Venv interpreters are symlinks to one shared CPython, so compare by an
    # env marker, not by resolved path: re-exec at most once.
    if emo_py.is_file() and not os.environ.get("_SCORE_EMOTION_REEXEC"):
        os.environ["_SCORE_EMOTION_REEXEC"] = "1"
        os.execv(str(emo_py), [str(emo_py), *sys.argv])
    raise SystemExit(f"error: modelscope/funasr are not importable from "
                     f"{sys.executable} and EMO_PY={emo_py} is not usable; "
                     f"build it with: bash scripts/setup/setup_emotion_env.sh")


def main():
    ap = argparse.ArgumentParser(
        description="emotion2vec+ emotion accuracy (CV3-Eval protocol).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--decode", help="results/<sys>/<set>/<lang> "
                                       "(requires --data)")
    mode.add_argument("--prompts", help="data/<set>/<lang>: classify an emotion "
                                        "set's prompt wavs (the prompt ceiling)")
    mode.add_argument("--human", help="data/<set>/<lang>: classify a dialogue "
                                      "set's real target turns (the human ceiling)")
    mode.add_argument("--context", help="data/<set>/<lang>: classify every context "
                                        "turn of a dialogue set, real and mismatched")
    ap.add_argument("--data", help="data/<set>/<lang> (with --decode)")
    ap.add_argument("--model", default="",
                    help=f"model dir or hub id (default: the cached "
                         f"{MODEL_ID} dir, else the hub id)")
    ap.add_argument("--min-coverage", type=float,
                    default=float(os.environ.get("SCORE_MIN_COVERAGE", "0.98")),
                    help="exit non-zero below this scored/expected fraction")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-score even if the output exists")
    args = ap.parse_args()

    if args.context:
        return score_context(Path(args.context), args)
    if args.prompts or args.human:
        data_dir = Path(args.prompts or args.human)
        out_path = data_dir / (PROMPT_OUT_NAME if args.prompts else HUMAN_OUT_NAME)
        scores_path = out_path.with_name(out_path.stem + "_scores.jsonl")
        scp = data_dir / ("prompt_wav.scp" if args.prompts else "target_wav.scp")
        if not scp.is_file():
            raise SystemExit(f"error: {scp} does not exist")
        wav_paths = load_scp(str(scp))
    else:
        if not args.data:
            ap.error("--decode requires --data")
        data_dir, decode_dir = Path(args.data), Path(args.decode)
        if not decode_dir.is_dir():
            raise SystemExit(f"error: {decode_dir} does not exist")
        out_path, scores_path = decode_dir / OUT_NAME, decode_dir / SCORES_NAME
        wav_paths = None
    if out_path.is_file() and not args.overwrite:
        print(f"[skip] {out_path} already scored (--overwrite to redo)")
        return 0

    items, family = load_items(data_dir)
    if args.prompts and family not in ("emotion", "emotionx"):
        raise SystemExit("error: --prompts is the emotion families' prompt ceiling; "
                         "a dialogue set's ceiling is --human")
    if args.human and family not in DIALOGUE_FAMILIES:
        raise SystemExit("error: --human needs a dialogue set (target_wav.scp)")
    levels = FAMILY_GRADES[family][1]
    if wav_paths is None:
        wav_dir = decode_dir / "wavs"
        wav_paths = {u: str(wav_dir / f"{u}.wav") for u, _, _ in items}

    ensure_runtime()
    inference_pipeline = build_pipeline(args.model or default_model())

    def infer(y):
        return inference_pipeline(y, granularity="utterance",
                                  extract_embedding=False)

    rows = run(items, wav_paths, infer)
    out_path.write_text(render(rows, len(items), levels))
    if scores_path is not None:
        scores_path.write_text(render_scores(rows))
    print_cv3_report(rows, levels)
    n_ok = sum(1 for r in rows if r[1] == r[2])
    print(f"[emotion] {out_path}: {n_ok}/{len(rows)} correct "
          f"({len(rows)}/{len(items)} scored)")
    if len(items) and len(rows) < args.min_coverage * len(items):
        print(f"[emotion] ERROR: coverage {len(rows)}/{len(items)} below "
              f"{args.min_coverage}", file=sys.stderr)
        return 1
    return 0


def score_context(data_dir, args):
    """`--context`: emotion2vec+ on every turn of `dialogue.jsonl` and
    `dialogue_mismatch.jsonl` -> `context_emotion_scores.jsonl` in the set dir,
    one object per turn: uttid, arm (real / mismatched), turn (1-based), wav,
    hyp_emotion, the nine class scores (null on failure). What
    `scripts/analysis/analyze_dialogue_context.py` measures tone following against."""
    out_path = data_dir / CONTEXT_SCORES_NAME
    if out_path.is_file() and not args.overwrite:
        print(f"[skip] {out_path} already scored (--overwrite to redo)")
        return 0
    turns = []
    for arm, name in (("real", "dialogue.jsonl"), ("mismatched", "dialogue_mismatch.jsonl")):
        path = data_dir / name
        if not path.is_file():
            raise SystemExit(f"error: {path} does not exist; --context needs a dialogue set")
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                turns += [(rec["uttid"], arm, k, c["wav"])
                          for k, c in enumerate(rec["context"], 1)]
    ensure_runtime()
    inference_pipeline = build_pipeline(args.model or default_model())

    def infer(y):
        return inference_pipeline(y, granularity="utterance", extract_embedding=False)

    out, failed = [], 0
    for uttid, arm, k, wav in turns:
        hyp, scores = classify(f"{uttid}/{arm}/{k}", str(REPO / wav), infer)
        failed += scores is None
        out.append(json.dumps({"uttid": uttid, "arm": arm, "turn": k, "wav": wav,
                               "hyp_emotion": hyp,
                               "scores": dict(zip(LABELS, scores)) if scores else None}))
    out_path.write_text("\n".join(out) + "\n")
    print(f"[emotion] {out_path}: {len(turns)} context turns, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
