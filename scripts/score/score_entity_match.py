#!/usr/bin/env python3
"""Grade the `entity` text family: entity match-rate over a decode dir.

    .venv/bin/python scripts/score/score_entity_match.py \\
        --data data/entity_tel/en --decode results/<sys>/entity_tel/en

Writes `entity_match.txt` next to the wavs, in the same shape as the other
scorers in this repo (`spk_simi_scores.txt`, `*.wer`) so the ordinary resume
gates in `scripts/score/lib_infer_scoring.sh` can read it:

    <uttid> <0|1> <hypothesis>
    ...
    avg <rate>
    #N_SCORED: <n>
    #N_EXPECTED: <n>
    #CATEGORY: <category> <rate> <n_ok>/<n>
    ...

The transcripts come from the SAME ASR client the WER scorer uses --
`scripts/score/run_wer.py` is invoked exactly as the WER pass invokes it
(scripts/score/lib_infer_scoring.sh score_wer), so the
per-language backend routing, the seed, the repetition-hallucination guard, the
retry policy and the unscoreable-audio imputation are the WER scorer's, not a
second nearly-identical client. Its `.raw` is kept as `entity_match.raw` and
reused on a re-run unless `--overwrite`, which also makes a regrade (after a
matcher change) free. A leaf the WER scorer has already transcribed needs no
second pass: its `wav_res_ref_text.wer.raw` is the same client's output, and is
taken when it covers every item and its sidecar names the recogniser this run
would use; only the utterances it failed to read for a reason other than a
runaway generation (a transient ASR timeout, say) are transcribed again, and the
merged transcripts are kept as `entity_match.raw`. A second pass of the same
recogniser is not a better reading, only another draw: over 161,594 graded
entityx items, grading the WER pass's transcripts instead moved 0.25 % of grades,
195 up and 202 down.

An utterance the ASR could not read is imputed by `run_wer.py` as an
`<UNSCOREABLE:...>` row; it is graded 0, not dropped, because dropping it would
shrink the denominator and raise the score of the most broken system.

`--hyp <file>` ("<uttid> <transcript>" per line) grades transcripts that already
exist and skips the ASR entirely -- used to regrade a published run, and to
exercise the grader where no ASR server is reachable.

What it writes beyond the match bit (matcher v2):

* footers on `entity_match.txt`: the Wilson 95 % interval of the rate and of every
  category (`#CI95`, `#CATEGORY_CI95`), the mean partial-credit edit rate
  (`#EDIT_RATE`, `#CATEGORY_EDIT`; 0 = recovered, 1 = absent), the matcher version
  (`#MATCHER`) and, when it is known, the recogniser (`#ASR`);
* `entity_match.items.jsonl`: one record per item (match bit, edit rate, entity,
  transcript), the input of the reliability and agreement report
  (`scripts/results_doc/build_entity.py`);
* `--asr cohere`: the same grading on the second recogniser's transcripts, written
  beside the first as `entity_match.cohere.*`. The grader is an instrument and one
  instrument is a single point of failure; the report says where the two disagree.
  The second recogniser is Cohere Transcribe 03-2026 (docs/entity_eval.md says why),
  served by vLLM and transcribed by scripts/score/run_wer.py exactly like Qwen3-ASR, against
  the server the caller started on ASR_BASE_URL (slurm/entity_protocol_job.sh).
  `--asr qwen` pins Qwen3-ASR even when Whisper routing is on and writes the
  default names.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from utils.benchmark import asr_request  # noqa: E402
from utils.entity_match import MATCHER_VERSION, edit_rate, matches  # noqa: E402
from utils.entity_stats import wilson_interval  # noqa: E402
from utils.scp import load_text  # noqa: E402

STEM = "entity_match"                   # <stem>.txt / .raw / .lst / .items.jsonl
#: The second recogniser(s), by `--asr` name -> model id, written to `<STEM>.<name>.*`
#: beside the default (Qwen) files. Each is served by vLLM on ASR_BASE_URL and
#: transcribed by scripts/score/run_wer.py -- the Qwen3-ASR path with the model swapped.
SECOND_ASR = {"cohere": "CohereLabs/cohere-transcribe-03-2026"}
#: The WER scorer's transcripts (lib_infer_scoring.sh score_wer -> scripts/score/run_wer.py) and their sidecar.
WER_RAW = "wav_res_ref_text.wer.raw"


def stem_for(asr):
    return f"{STEM}.{asr}" if asr in SECOND_ASR else STEM


def asr_label(asr):
    """The recogniser named in `#ASR`, or None for run_wer.py's own routing."""
    if asr == "qwen":
        return f"qwen:{os.environ.get('ASR_MODEL', 'Qwen/Qwen3-ASR-1.7B')}"
    return f"{asr}:{SECOND_ASR[asr]}" if asr in SECOND_ASR else None


def load_items(data_dir):
    """[(uttid, target_text, entity, category)] in `text` order.

    `text` fixes the item set (it is what was synthesized); `provenance.json`
    carries the entity and its category for each uttid (see
    scripts/prep/build_eval_sets.py).
    """
    data_dir = Path(data_dir)
    text_path = data_dir / "text"
    prov_path = data_dir / "provenance.json"
    if not text_path.is_file():
        raise SystemExit(f"error: {text_path} does not exist")
    if not prov_path.is_file():
        raise SystemExit(f"error: {prov_path} does not exist -- the entity and "
                         f"its category are only recorded there")
    with open(prov_path) as f:
        prov = json.load(f)
    by_uid = {it["uttid"]: it for it in prov.get("items", []) if "uttid" in it}

    items = []
    missing = []
    for uttid, text in load_text(str(text_path)).items():
        rec = by_uid.get(uttid)
        if rec is None or not rec.get("entity"):
            missing.append(uttid)
            continue
        items.append((uttid, text, rec["entity"], rec.get("category", "")))
    if missing:
        raise SystemExit(
            f"error: {len(missing)} uttid(s) in {text_path} carry no entity in "
            f"{prov_path} (first: {missing[0]}); this is not an entity set")
    return items


def _asr_manifest(items, wav_dir, path):
    """`<wav>|<reference text>` per item -- run_wer.py's input format.

    Every item is listed, including one whose wav is absent: run_wer.py records
    a missing wav as maximum error, and silently omitting it here would hide a
    generation failure instead of scoring it.
    """
    with open(path, "w") as f:
        for uttid, text, _, _ in items:
            f.write(f"{wav_dir / (uttid + '.wav')}|{text}\n")


def _parse_raw(raw_path):
    """{uttid: hypothesis} from a run_wer.py `.raw` (wav \t wer \t ref \t hyp ...)."""
    out = {}
    with open(raw_path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            out[Path(parts[0]).stem] = parts[3]
    return out


def _asr_env(asr, lang):
    """The environment the recogniser `asr` names runs in.

    run_wer.py sends a language to Whisper when WHISPER_BASE_URL is set and the
    language is not in QWEN_LANGS, and to ASR_BASE_URL otherwise: `qwen` and the
    second recognisers pin it to ASR_BASE_URL (the latter with their model in
    ASR_MODEL), `default` leaves that routing alone (what the cross's scoring job
    has always done).
    """
    env = os.environ.copy()
    if asr == "qwen" or asr in SECOND_ASR:
        base = lang.split("_")[0]
        env["QWEN_LANGS"] = (env.get("QWEN_LANGS") or "zh ko th vi hi fa") + " " + base
    if asr in SECOND_ASR:
        env["ASR_MODEL"] = SECOND_ASR[asr]
    return env


def wer_transcripts(decode_dir, want):
    """`(meta, retry)` when the WER scorer's transcripts of `decode_dir` can stand in
    for an entity pass, else None: they cover every uttid in `want` and their sidecar
    names Qwen3-ASR with the model this run's default route would use (ASR_MODEL).
    `retry` holds the uttids the WER pass could not read for a reason other than a
    runaway generation, which a second pass may read; a runaway it cannot."""
    src = Path(decode_dir) / WER_RAW
    meta_path = Path(f"{src}.meta")
    if not (src.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text())
    except ValueError:
        return None
    model = os.environ.get("ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
    req = asr_request(meta)
    if req.get("backend") != "qwen" or req.get("model") != model:
        return None
    if not want <= set(_parse_raw(src)):
        return None
    retry = {Path(u["wav"]).stem for u in meta.get("unscored", []) if not u.get("runaway")}
    return meta, retry & want


def _run_asr(items, decode_dir, stem, lang, asr):
    """Transcribe `items` with scripts/score/run_wer.py into `<stem>.raw` (+ `.meta`)."""
    lst, raw = decode_dir / f"{stem}.lst", decode_dir / f"{stem}.raw"
    _asr_manifest(items, (decode_dir / "wavs").resolve(), lst)
    cmd = [sys.executable, str(REPO / "scripts" / "score" / "run_wer.py"), str(lst.resolve()),
           str(raw.resolve()), lang]
    print("[entity] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(REPO), check=True, env=_asr_env(asr, lang))
    return raw


def _take_wer_transcripts(items, decode_dir, raw, lang, asr, meta, retry):
    """Write `raw` (+ `.meta`) from the WER pass's transcripts, the `retry` uttids
    transcribed again; returns `{uttid: hypothesis}`."""
    src = decode_dir / WER_RAW
    redo = {}
    unscored = [u for u in meta.get("unscored", []) if Path(u["wav"]).stem not in retry]
    if retry:
        part = _run_asr([it for it in items if it[0] in retry], decode_dir,
                        f"{raw.stem}.retry", lang, asr)
        with open(part) as f:
            redo = {Path(line.split("\t", 1)[0]).stem: line for line in f if "\t" in line}
        part_meta = Path(f"{part}.meta")
        if part_meta.is_file():
            unscored += json.loads(part_meta.read_text()).get("unscored", [])
        for p in (part, part_meta, part.with_suffix(".lst")):
            p.unlink(missing_ok=True)
    with open(src) as f, open(raw, "w") as out:
        for line in f:
            uttid = Path(line.split("\t", 1)[0]).stem
            out.write(redo.get(uttid, line))
    merged = dict(meta, unscored=unscored,
                  n_transcribed=meta["n_expected"] - len(unscored),
                  n_imputed=sum(bool(u.get("imputed")) for u in unscored),
                  transcripts={"from": WER_RAW, "transcribed_again": sorted(retry)})
    Path(f"{raw}.meta").write_text(json.dumps(merged, indent=1))
    print(f"[entity] took the WER pass's transcripts {src}, {len(retry)} transcribed again")
    return _parse_raw(raw)


#: Exit status of `--no-asr` when grading needs a recogniser pass.
NEEDS_ASR = 75


class NeedsASR(Exception):
    """Grading needs a recogniser pass and `--no-asr` forbids one."""


def transcribe(items, decode_dir, lang, *, overwrite=False, stem=STEM, asr="default",
               allow_asr=True):
    """Hypotheses for every item, as `{uttid: hypothesis}`, via scripts/score/run_wer.py
    (the WER scorer's client). Reuses an existing `<stem>.raw` that already covers
    the item set, so a regrade costs no ASR, then the WER pass's transcripts
    (`wer_transcripts`); only otherwise does it run the ASR over every item.
    With `allow_asr` false, raises `NeedsASR` instead of running any.
    """
    decode_dir = Path(decode_dir)
    raw = decode_dir / f"{stem}.raw"
    want = {u for u, _, _, _ in items}
    if raw.is_file() and not overwrite:
        have = _parse_raw(raw)
        if want <= set(have):
            print(f"[entity] reusing {raw} ({len(have)} transcripts)")
            return have
    if not overwrite and asr in ("default", "qwen"):
        got = wer_transcripts(decode_dir, want)
        if got is not None and (allow_asr or not got[1]):
            return _take_wer_transcripts(items, decode_dir, raw, lang, asr, *got)
    if not allow_asr:
        raise NeedsASR(f"{decode_dir}: no transcripts cover every item without a recogniser pass")
    return _parse_raw(_run_asr(items, decode_dir, stem, lang, asr))


def grade(items, hyps):
    """[(uttid, ok, hypothesis, category)] for every item that has a transcript."""
    rows = []
    for uttid, _, entity, category in items:
        hyp = hyps.get(uttid)
        if hyp is None:
            continue                    # no transcript at all: a harness failure
        hyp = " ".join(hyp.split())
        rows.append((uttid, matches(entity, hyp, category), hyp, category))
    return rows


def edit_rates(items, rows):
    """{uttid: partial-credit edit rate} for the graded `rows` (`utils.entity_match.edit_rate`)."""
    by_uid = {u: (e, c) for u, _, e, c in items}
    return {uttid: edit_rate(by_uid[uttid][0], hyp, category)
            for uttid, _, hyp, category in rows}


def render(rows, n_expected, edits=None, asr=None):
    """The `entity_match.txt` body, footers included.

    `edits` ({uttid: rate}) adds the partial-credit footers; `asr` names the
    recogniser. Both are optional so a body without them stays the shape the
    resume gates and `build_conditions.py` already read.
    """
    lines = [f"{uttid} {int(ok)} {hyp}" for uttid, ok, hyp, _ in rows]
    rate = (sum(1 for _, ok, _, _ in rows if ok) / len(rows)) if rows else 0.0
    lines.append(f"avg {rate:.4f}")
    lines.append(f"#N_SCORED: {len(rows)}")
    lines.append(f"#N_EXPECTED: {n_expected}")
    per_cat = OrderedDict()
    for _, ok, _, category in rows:
        cat = category or "uncategorized"
        hit, tot = per_cat.get(cat, (0, 0))
        per_cat[cat] = (hit + int(bool(ok)), tot + 1)
    for cat in sorted(per_cat):
        hit, tot = per_cat[cat]
        lines.append(f"#CATEGORY: {cat} {hit / tot:.4f} {hit}/{tot}")
    if rows:
        lo, hi = wilson_interval(sum(1 for _, ok, _, _ in rows if ok), len(rows))
        lines.append(f"#CI95: {lo:.4f} {hi:.4f}")
        for cat in sorted(per_cat):
            lo, hi = wilson_interval(*per_cat[cat])
            lines.append(f"#CATEGORY_CI95: {cat} {lo:.4f} {hi:.4f}")
    if edits and rows:
        lines.append(f"#EDIT_RATE: {sum(edits[u] for u, _, _, _ in rows) / len(rows):.4f}")
        by_cat = OrderedDict()
        for uttid, _, _, category in rows:
            by_cat.setdefault(category or "uncategorized", []).append(edits[uttid])
        for cat in sorted(by_cat):
            lines.append(f"#CATEGORY_EDIT: {cat} {sum(by_cat[cat]) / len(by_cat[cat]):.4f}")
    lines.append(f"#MATCHER: {MATCHER_VERSION}")
    if asr:
        lines.append(f"#ASR: {asr}")
    return "\n".join(lines) + "\n"


def write_items(path, items, rows, edits):
    """`<stem>.items.jsonl`: one record per graded item."""
    by_uid = {u: (e, c) for u, _, e, c in items}
    with open(path, "w") as f:
        for uttid, ok, hyp, category in rows:
            f.write(json.dumps({"uttid": uttid, "category": category,
                                "entity": by_uid[uttid][0], "ok": int(bool(ok)),
                                "edit": round(edits[uttid], 4), "hyp": hyp},
                               ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(
        description="Entity match-rate for the `entity` text family.")
    ap.add_argument("--data", required=True, help="data/<set>/<lang>")
    ap.add_argument("--decode", required=True,
                    help="results/<sys>/<set>/<lang>")
    ap.add_argument("--lang", default="",
                    help="ASR language (default: the --data leaf's name)")
    ap.add_argument("--asr", choices=("default", "qwen", *SECOND_ASR), default="default",
                    help="recogniser: `default` = run_wer.py's routing (the cross's "
                         "scorer); `qwen` pins Qwen3-ASR; " + " / ".join(f"`{a}`" for a in SECOND_ASR)
                         + " grade a second recogniser's transcripts into entity_match.<asr>.*")
    ap.add_argument("--out", default="",
                    help="output file name under --decode (default <stem>.txt)")
    ap.add_argument("--hyp", default="",
                    help="'<uttid> <transcript>' file; grade these instead of "
                         "running the ASR")
    ap.add_argument("--min-coverage", type=float,
                    default=float(os.environ.get("SCORE_MIN_COVERAGE", "0.98")),
                    help="exit non-zero below this scored/expected fraction")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-transcribe and re-grade even if outputs exist")
    ap.add_argument("--regrade", action="store_true",
                    help="re-grade from the kept transcripts (<stem>.raw) "
                         "after a matcher change; never calls the ASR")
    ap.add_argument("--no-asr", action="store_true",
                    help=f"grade only from transcripts already on disk (this scorer's "
                         f"or the WER pass's); exit {NEEDS_ASR} when a recogniser pass is "
                         f"needed, so a caller starts the ASR server only then")
    args = ap.parse_args()

    stem = stem_for(args.asr)
    data_dir, decode_dir = Path(args.data), Path(args.decode)
    if not decode_dir.is_dir():
        raise SystemExit(f"error: {decode_dir} does not exist")
    out_path = decode_dir / (args.out or f"{stem}.txt")
    if out_path.is_file() and not (args.overwrite or args.regrade):
        print(f"[skip] {out_path} already scored (--overwrite to redo)")
        return 0

    items = load_items(data_dir)
    lang = args.lang or data_dir.resolve().name
    label = asr_label(args.asr)
    if args.hyp:
        hyps = load_text(args.hyp)
    elif args.regrade:
        raw = decode_dir / f"{stem}.raw"
        if not raw.is_file():
            raise SystemExit(f"error: --regrade needs {raw}; score it once first")
        hyps = _parse_raw(raw)
    else:
        try:
            hyps = transcribe(items, decode_dir, lang, overwrite=args.overwrite,
                              stem=stem, asr=args.asr, allow_asr=not args.no_asr)
        except NeedsASR as e:
            print(f"[entity] {e}; exiting {NEEDS_ASR} (--no-asr)")
            return NEEDS_ASR
    rows = grade(items, hyps)
    edits = edit_rates(items, rows)
    out_path.write_text(render(rows, len(items), edits=edits, asr=label))
    write_items(decode_dir / f"{stem}.items.jsonl", items, rows, edits)
    n_ok = sum(1 for _, ok, _, _ in rows if ok)
    print(f"[entity] {out_path}: {n_ok}/{len(rows)} matched "
          f"({len(rows)}/{len(items)} scored)")
    if len(items) and len(rows) < args.min_coverage * len(items):
        print(f"[entity] ERROR: coverage {len(rows)}/{len(items)} below "
              f"{args.min_coverage}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
