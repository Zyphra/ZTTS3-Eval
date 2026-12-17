#!/usr/bin/env python3
"""Two-speaker dialogue scorer for `duet_clean` (scripts/prep/families/duet.py).

    .venv/bin/python scripts/score/score_duet.py \\
        --data data/duet_clean/en --decode results/<sys>/duet_clean/en [--device cuda] [--overwrite]

Every item is a scripted dialogue of `n_turns` turns between two reference voices, voiced either one request per
turn (`form` turns) or in one request with `[speaker:k]` labels (`form` labels). The clip is cut into its turns:

  - turns form: the generator's `turn_samples` (gen/<uid>.json, sample offsets at 44.1 kHz);
  - labels form: MMS-1B-all forced alignment of the turn texts (the z-speech-alignment checkout of
    utils/alignment.py, one aligner process per leaf); a turn runs from its first word's start to its last word's
    end. An alignment that errs, returns another word count or gives a turn an empty span or one starting before the
    previous turn's leaves the item unsegmented: not ok, `seg` = "align_failed". The word confidences
    are evidence only (`align_conf_min` / `align_conf_median`): `utils.alignment.alignment_failed`'s band
    (0.933) is not on this aligner's scale, every one of 36 oracle dialogues of real VCTK speech has words below
    it (11-30 each, minimum 0.02-0.79). A clip whose words do not match its text fails on intact (WER pass) anyway.

Each turn of at least `MIN_TURN_S` seconds is embedded with MECT-B2 and attributed to the reference it is closer to
(cosine); shorter turns are not scored. A turn is correct when its attribution is its scripted speaker. The item is
`ok` when it is segmented, both speakers have a scored turn and every scored turn is correct (`attr_ok`), and it is
intact: not failed (empty, WER > 50%, cut at max tokens, runaway) and no run of `MAX_RUN` reference words missing or
inserted (score_lengthsweep.edit_runs).

Reads the WER pass's transcript (`wav_res_ref_text.wer.raw`, else `.wer`; without either the leaf is not ready:
exit 75). Writes, next to the wavs:

  duet.txt    <uttid> <ok> form= gender= attr=<correct>/<scored> wer= intact= seg=    per scored item
              avg <item pass %>, #N_SCORED, #N_EXPECTED, #METRIC: duet_pass, #DUET_PASS_PCT, #TURN_ATTR_PCT,
              #ATTR_OK_PCT, #INTACT_PCT, #SEG_FAIL_PCT,
              #FORM: <form> pass= turn_attr= attr_ok= intact= seg_fail= n=
              #GENDER: <cross|same> pass= turn_attr= attr_ok= intact= n=
              #FORM_GENDER: <form>/<class> pass= turn_attr= n=
              #EMBEDDER: <MECT tag>
  duet.jsonl  one row per item: `ok` and its evidence (form, gender_class, per-turn spans, cosines, attributions)

A leaf whose duet.txt is newer than its transcript is skipped unless --overwrite.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from scripts.score.score_lengthsweep import MAX_RUN, edit_runs  # noqa: E402
from utils.alignment import ALIGNER_REPO  # noqa: E402
from utils.atomic import write_text_atomic  # noqa: E402
from utils.per_uid import parse_wer, wer_clip  # noqa: E402

OUT_NAME = "duet.txt"
JSONL_NAME = "duet.jsonl"
NOT_READY = 75
SR = 16000
#: The generator's sample rate: `turn_samples` offsets count at it.
GEN_SR = 44100
#: A turn shorter than this is not attributed (too little speech for a stable speaker embedding).
MIN_TURN_S = 0.8
#: Item fields copied from provenance into the evidence.
ITEM_FIELDS = ("form", "dialogue_id", "gender_class", "pair_genders", "ref_similarity", "n_turns", "turn_speakers",
               "source_corpus")
_MMS_LOCAL = os.path.join(REPO, "vendor", "mms_1b_all")
#: Run by the aligner checkout's interpreter: aligns each job's turns (one list of sentences) in one lattice and
#: prints `[{words: [[word, start, end, confidence]]} | {error}]`.
_ALIGN_DRIVER = r"""
import json, sys
from z_speech_alignment.mms import load_mms
jobs = json.load(open(sys.argv[1]))
al = load_mms(sys.argv[3], sys.argv[2])
out = []
for j in jobs:
    try:
        words, _ = al.align(j["wav"], j["turns"])
        out.append({"words": [[w.word, float(w.start), float(w.end), float(w.confidence)] for w in words]})
    except Exception as e:
        out.append({"error": repr(e)})
json.dump(out, open(sys.argv[4], "w"))
"""


def spans_from_samples(turn_samples, n_turns: int, sr: int = GEN_SR) -> list[tuple[float, float]] | None:
    """Turn spans in seconds from the generator's `[[start, end]]` sample offsets; None unless one per turn."""
    if not isinstance(turn_samples, list) or len(turn_samples) != n_turns:
        return None
    return [(float(a) / sr, float(b) / sr) for a, b in turn_samples]


def spans_from_words(words, turn_texts) -> list[tuple[float, float]] | None:
    """Turn spans in seconds from the aligned `words` (`[[word, start, end, confidence]]`, one per whitespace token
    of the turn texts in order): first word start to last word end; None when the alignment is missing, has another
    word count, or a span is empty or starts before the previous turn's."""
    counts = [len(t.split()) for t in turn_texts]
    if not words or len(words) != sum(counts):
        return None
    spans, i = [], 0
    for c in counts:
        s, e = float(words[i][1]), float(words[i + c - 1][2])
        if e <= s or (spans and s < spans[-1][0]):
            return None
        spans.append((s, e))
        i += c
    return spans


def attribute_turns(turn_speakers, cos) -> dict:
    """Attribution of each turn from `cos` (per turn `(cos to reference 1, cos to reference 2)`, or None when it is
    not scored): the closer reference. `attr_ok`: both speakers have a scored turn and every scored turn matches
    its scripted speaker; `collapsed`: every scored turn went to one reference."""
    attributed = [None if c is None else (1 if c[0] > c[1] else 2) for c in cos]
    scored = [i for i, a in enumerate(attributed) if a is not None]
    correct = [attributed[i] == turn_speakers[i] for i in scored]
    both = {turn_speakers[i] for i in scored} == {1, 2}
    return {"attributed": attributed, "n_scored_turns": len(scored), "n_correct_turns": sum(correct),
            "turn_attr_acc": round(sum(correct) / len(scored), 4) if scored else None,
            "attr_ok": bool(both and all(correct)),
            "collapsed": bool(len(scored) >= 2 and len({attributed[i] for i in scored}) == 1)}


def turn_cosines(audio: np.ndarray, spans, refs, embed_fn, sr: int = SR) -> list[tuple[float, float] | None]:
    """Per span of `audio` (mono at `sr`) lasting `MIN_TURN_S`, the cosines of its MECT embedding to the two unit
    reference embeddings `refs`; None for a shorter span."""
    import torch
    out = []
    for s, e in spans:
        a, b = max(0, int(round(s * sr))), min(len(audio), int(round(e * sr)))
        if (b - a) / sr < MIN_TURN_S:
            out.append(None)
            continue
        v = embed_fn(torch.from_numpy(np.ascontiguousarray(audio[a:b])).unsqueeze(0)).flatten().double().numpy()
        v = v / np.linalg.norm(v)
        out.append((round(float(v @ refs[0]), 4), round(float(v @ refs[1]), 4)))
    return out


def grade(item: dict, spans, cos, wer: float, hyp: str, ref: str, gen: dict, lang: str = "en") -> dict:
    """The item's row: attribution (`attribute_turns`), intact (not failed and no `MAX_RUN` edit run), `ok`."""
    att = attribute_turns(item["turn_speakers"], cos) if spans is not None else {
        "attributed": None, "n_scored_turns": 0, "n_correct_turns": 0, "turn_attr_acc": None, "attr_ok": False,
        "collapsed": False}
    empty = (not hyp.strip()) or hyp.startswith("<UNSCOREABLE:")
    fail = bool(empty or wer > 0.5 or gen.get("hit_max_tokens") or gen.get("runaway"))
    runs = edit_runs(ref, hyp, lang)
    intact = bool(not fail and (runs is None or max(runs) < MAX_RUN))
    return {"uttid": item["uttid"], "ok": bool(spans is not None and att["attr_ok"] and intact),
            **{k: item[k] for k in ITEM_FIELDS if k in item},
            "seg_failed": spans is None, **att, "intact": intact, "fail": fail,
            "wer": round(100.0 * wer, 3), "wer_clip": round(wer_clip(wer), 3),
            "miss_run": None if runs is None else runs[0], "ins_run": None if runs is None else runs[1],
            "hit_max_tokens": bool(gen.get("hit_max_tokens")),
            "turn_spans": None if spans is None else [[round(s, 3), round(e, 3)] for s, e in spans],
            "turn_cos": cos}


def read_16k(path) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = np.ascontiguousarray(x.mean(axis=1))
    if sr != SR:
        g = math.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def unit_embedding(path, embed_fn) -> np.ndarray:
    import torch
    v = embed_fn(torch.from_numpy(read_16k(path)).unsqueeze(0)).flatten().double().numpy()
    return v / np.linalg.norm(v)


def mms_align(jobs: list[dict], device: str = "cpu") -> list[dict]:
    """`[{words} | {error}]` per job (`{wav, turns}`) from one aligner process (utils.alignment.ALIGNER_REPO)."""
    if not jobs:
        return []
    py = ALIGNER_REPO / ".venv" / "bin" / "python"
    if not py.exists():
        raise FileNotFoundError(f"aligner checkout not found at {ALIGNER_REPO} (set $Z_SPEECH_ALIGNMENT)")
    model = _MMS_LOCAL if os.path.isfile(os.path.join(_MMS_LOCAL, "adapter.eng.safetensors")) else "facebook/mms-1b-all"
    with tempfile.TemporaryDirectory(prefix="duet_align_") as tmp:
        jin, jout = os.path.join(tmp, "jobs.json"), os.path.join(tmp, "out.json")
        with open(jin, "w", encoding="utf-8") as f:
            json.dump(jobs, f)
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        r = subprocess.run([str(py), "-c", _ALIGN_DRIVER, jin, device, model, jout], cwd=str(ALIGNER_REPO),
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            raise RuntimeError(f"aligner failed ({r.returncode}): {r.stderr.strip()[-800:]}")
        with open(jout, encoding="utf-8") as f:
            return json.load(f)


def voice_paths(item: dict) -> list[str]:
    """The item's two reference wavs (the writer's repo-relative `gen.voices`, else the builder's `voice_wavs`)."""
    paths = (item.get("gen") or {}).get("voices") or item["voice_wavs"]
    return [p if os.path.isabs(p) else os.path.join(REPO, p) for p in paths]


def score_leaf(data_dir: Path, decode_dir: Path, *, embed_fn, align_fn) -> tuple[list[dict], int]:
    prov = json.loads((data_dir / "provenance.json").read_text(encoding="utf-8"))
    items, lang = prov["items"], prov.get("lang", "en")
    wer_raw = decode_dir / "wav_res_ref_text.wer.raw"
    wer_map = parse_wer(str(wer_raw if wer_raw.is_file() else decode_dir / "wav_res_ref_text.wer"))
    report = {}
    gp = decode_dir / "generation_report.json"
    if gp.is_file():
        report = (json.loads(gp.read_text(encoding="utf-8")) or {}).get("items") or {}

    todo = []
    for it in items:
        wd = wer_map.get(it["uttid"])
        if wd and wd.get("wer") is not None and (decode_dir / "wavs" / f"{it['uttid']}.wav").is_file():
            todo.append(it)
    jobs = [it for it in todo if it["form"] == "labels"]
    aligned = dict(zip((it["uttid"] for it in jobs),
                       align_fn([{"wav": str((decode_dir / "wavs" / f"{it['uttid']}.wav").resolve()),
                                  "turns": it["turn_texts"]}
                                 for it in jobs])))
    ref_emb: dict[str, np.ndarray] = {}
    rows = []
    for it in todo:
        uid = it["uttid"]
        wd = wer_map[uid]
        gpath = decode_dir / "gen" / f"{uid}.json"
        gen = json.loads(gpath.read_text(encoding="utf-8")) if gpath.is_file() else {}
        gen = {**gen, "runaway": (report.get(uid) or {}).get("runaway")}
        if it["form"] == "turns":
            spans, seg = spans_from_samples(gen.get("turn_samples"), it["n_turns"]), "samples"
        else:
            spans, seg = spans_from_words(aligned[uid].get("words"), it["turn_texts"]), "aligned"
        cos = None
        if spans is not None:
            for p in voice_paths(it):
                if p not in ref_emb:
                    ref_emb[p] = unit_embedding(p, embed_fn)
            refs = [ref_emb[p] for p in voice_paths(it)]
            cos = turn_cosines(read_16k(decode_dir / "wavs" / f"{uid}.wav"), spans, refs, embed_fn)
        row = grade(it, spans, cos, float(wd["wer"]), wd.get("hyp_text") or "", wd.get("ref_text") or it["text"],
                    gen, lang)
        row["seg"] = seg if spans is not None else ("no_turn_samples" if seg == "samples" else "align_failed")
        if it["form"] == "labels":
            al = aligned[uid]
            if "error" in al:
                row["align_error"] = al["error"]
            confs = [w[3] for w in al.get("words") or []]
            row["align_conf_min"] = round(min(confs), 4) if confs else None
            row["align_conf_median"] = round(float(np.median(confs)), 4) if confs else None
        rows.append(row)
    return rows, len(items)


def _pct(rows, key) -> str:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return f"{100.0 * sum(map(bool, vals)) / len(vals):.2f}" if vals else "na"


def _turn_pct(rows) -> str:
    n = sum(r["n_scored_turns"] for r in rows)
    return f"{100.0 * sum(r['n_correct_turns'] for r in rows) / n:.2f}" if n else "na"


def render_duet(rows: list[dict], n_expected: int, embedder: str = "") -> str:
    lines = [f"{r['uttid']} {int(r['ok'])} form={r['form']} gender={r['gender_class']} "
             f"attr={r['n_correct_turns']}/{r['n_scored_turns']} wer={r['wer_clip']:.2f} intact={int(r['intact'])} "
             f"seg={r['seg']}" for r in rows]
    pass_pct = _pct(rows, "ok")
    lines += [f"avg {pass_pct if rows else '0.00'}",
              f"#N_SCORED: {len(rows)}",
              f"#N_EXPECTED: {n_expected}",
              "#METRIC: duet_pass",
              f"#DUET_PASS_PCT: {pass_pct}",
              f"#TURN_ATTR_PCT: {_turn_pct(rows)}",
              f"#ATTR_OK_PCT: {_pct(rows, 'attr_ok')}",
              f"#INTACT_PCT: {_pct(rows, 'intact')}",
              f"#SEG_FAIL_PCT: {_pct(rows, 'seg_failed')}"]
    by = collections.defaultdict(list)
    for r in rows:
        by[("form", r["form"])].append(r)
        by[("gender", r["gender_class"])].append(r)
        by[("fg", f"{r['form']}/{r['gender_class']}")].append(r)
    for key in sorted(k for k in by if k[0] == "form"):
        g = by[key]
        lines.append(f"#FORM: {key[1]} pass={_pct(g, 'ok')}% turn_attr={_turn_pct(g)}% attr_ok={_pct(g, 'attr_ok')}% "
                     f"intact={_pct(g, 'intact')}% seg_fail={_pct(g, 'seg_failed')}% n={len(g)}")
    for key in sorted(k for k in by if k[0] == "gender"):
        g = by[key]
        lines.append(f"#GENDER: {key[1]} pass={_pct(g, 'ok')}% turn_attr={_turn_pct(g)}% "
                     f"attr_ok={_pct(g, 'attr_ok')}% intact={_pct(g, 'intact')}% n={len(g)}")
    for key in sorted(k for k in by if k[0] == "fg"):
        g = by[key]
        lines.append(f"#FORM_GENDER: {key[1]} pass={_pct(g, 'ok')}% turn_attr={_turn_pct(g)}% n={len(g)}")
    if embedder:
        lines.append(f"#EMBEDDER: {embedder}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="data/duet_clean/en")
    ap.add_argument("--decode", required=True, help="results/<sys>/duet_clean/en")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true", help="regrade a scored leaf")
    args = ap.parse_args()

    data_dir, decode_dir = Path(args.data), Path(args.decode)
    src = [p for p in (decode_dir / "wav_res_ref_text.wer.raw", decode_dir / "wav_res_ref_text.wer") if p.is_file()]
    if not src:
        print(f"[score_duet] {decode_dir}: no WER transcript yet (run the core WER pass first)", file=sys.stderr)
        return NOT_READY
    txt = decode_dir / OUT_NAME
    if (not args.overwrite and txt.is_file() and (decode_dir / JSONL_NAME).is_file()
            and txt.stat().st_mtime >= src[0].stat().st_mtime):
        print(f"[skip] {txt} already scored (--overwrite to redo)")
        return 0

    from utils import mect_embedder
    embed_fn = mect_embedder.load(mect_embedder.PRIMARY, device=args.device)
    rows, n_exp = score_leaf(data_dir, decode_dir, embed_fn=embed_fn,
                             align_fn=lambda jobs: mms_align(jobs, args.device))
    write_text_atomic(str(decode_dir / JSONL_NAME), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    write_text_atomic(str(txt), render_duet(rows, n_exp, mect_embedder.embedder_id(mect_embedder.PRIMARY)))
    print(f"[score_duet] {decode_dir}: pass={_pct(rows, 'ok')}% turn_attr={_turn_pct(rows)}% ({len(rows)}/{n_exp})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
