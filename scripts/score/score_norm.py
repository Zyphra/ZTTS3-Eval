#!/usr/bin/env python3
"""Grade the `norm` / `normcase` / `nsw` (English) text families: did the system read the
non-standard words right? (utils/norm_eval.py has the metric, docs/norm_eval.md
the design.)

Per leaf this writes, next to the generic WER files:

  norm_eval.json    summary + one row per item + provenance (scorer version and
                    code digest, data/audit/adjudication/transcript hashes, ASR)
  norm_eval.txt     the summary as text
  norm_review.jsonl regions the grader did not accept and no judge has labelled

The transcripts are the ones the WER scorer already produced
(`wav_res_ref_text.wer.raw`), so a regrade costs no ASR; `--transcribe` runs
scripts/score/run_wer.py first for a leaf that has none.

`--asr spoken` grades a second transcript instead, from the spoken-form scorer
(omniASR CTC v1: lowercase words, no digits; docs/norm_eval.md, "Spoken-form
ASR"). Its files carry a `.spoken` infix (`wav_res_ref_text.spoken.raw`,
`norm_eval.spoken.json`, ...); `--transcribe` makes them with run_wer.py's
`spoken` route, which needs SPOKEN_ASR_BASE_URL.

    python scripts/score/score_norm.py --decode results/zonos2_accurate/norm_clean/en
    python scripts/score/score_norm.py --decode 'results/*/norm_clean*/en' \
        --queue-out assets/norm/review_queue.jsonl --table
    SPOKEN_ASR_BASE_URL=http://127.0.0.1:8013/v1 python scripts/score/score_norm.py \
        --asr spoken --transcribe --decode 'results/*/norm*_*/en'
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from utils import norm_eval as N  # noqa: E402
from utils.benchmark import asr_request  # noqa: E402

WER_NAME = "wav_res_ref_text.wer"
DEFAULT_ADJ = REPO / "assets/norm/adjudications.jsonl"
FAMILIES = ("norm", "normcase", "nsw")
#: Transcript channels: `default` grades the WER pass's own transcript (written
#: form); `spoken` grades the spoken-form scorer's (scripts/score/run_wer.py route `spoken`).
CHANNELS = {
    "default": {"list": "wav_res_ref_text", "raw": "wav_res_ref_text.wer.raw",
                "json": "norm_eval.json", "txt": "norm_eval.txt",
                "queue": "norm_review.jsonl", "route": []},
    "spoken": {"list": "wav_res_ref_text.spoken.lst", "raw": "wav_res_ref_text.spoken.raw",
               "json": "norm_eval.spoken.json", "txt": "norm_eval.spoken.txt",
               "queue": "norm_review.spoken.jsonl", "route": ["spoken"]},
}


def _sha(path):
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def data_dir_for(decode_dir):
    """results/<sys>/<family>_<ref>[__<chan>]/<lang> -> data/<family>_<ref>/<lang>."""
    d = Path(decode_dir)
    set_name = d.parent.name.split("__")[0]
    if set_name.split("_")[0] not in FAMILIES:
        raise SystemExit(f"{decode_dir}: not a norm/normcase/nsw leaf ({set_name})")
    return REPO / "data" / set_name / d.name


def load_items(data_dir):
    with open(Path(data_dir) / "provenance.json", encoding="utf-8") as f:
        prov = json.load(f)
    return prov, prov["items"]


def load_hyps(raw_path):
    """{uttid: hypothesis} from a run_wer.py `.raw` (wav, wer, ref, hyp, ...)."""
    out = {}
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4:
                out[os.path.basename(parts[0])[:-4]] = parts[3]
    return out


def written_wer_clip(decode_dir):
    """The leaf's existing WER_CLIP against the written text, for comparison."""
    p = Path(decode_dir) / WER_NAME
    if not p.is_file():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("WER:") and "WER_CLIP:" in line:
            return float(line.split("WER_CLIP:")[1].split(",")[0])
    return None


def transcribe(decode_dir, items, lang, ch):
    """Run scripts/score/run_wer.py over the leaf, as score_entity_match.py does."""
    d = Path(decode_dir).resolve()
    lst = d / ch["list"]
    with open(lst, "w", encoding="utf-8") as f:
        for it in items:
            f.write(f"{d / 'wavs' / (it['uttid'] + '.wav')}|{it['text']}\n")
    cmd = [sys.executable, str(REPO / "scripts" / "score" / "run_wer.py"), str(lst),
           str(d / ch["raw"]), lang, *ch["route"]]
    print("[norm] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(REPO), check=True)


def asr_record(decode_dir, ch):
    meta = Path(decode_dir) / (ch["raw"] + ".meta")
    if meta.is_file():
        with open(meta, encoding="utf-8") as f:
            m = json.load(f)
        req = asr_request(m)
        if req:
            return {**req, "source": str(meta.relative_to(REPO))}
    return {"backend": "qwen", "model": os.environ.get("ASR_MODEL", "Qwen/Qwen3-ASR-1.7B"),
            "source": "not recorded by the transcript's run_wer.py; the documented default"}


def score_leaf(decode_dir, adj, adj_path, data_dir=None, ch=CHANNELS["default"]):
    decode_dir = Path(decode_dir).resolve()
    data_dir = (Path(data_dir) if data_dir else data_dir_for(decode_dir)).resolve()
    prov, items = load_items(data_dir)
    raw = decode_dir / ch["raw"]
    hyps = load_hyps(raw)
    # A generation that produced no audio has no wav, and the WER pass drops it before
    # transcription; it is the system's failure, graded as run_wer.py grades a missing
    # wav (docs/unscoreable_2026-09.md). A missing transcript for audio that exists is
    # an incomplete scoring run and still stops the leaf.
    for it in items:
        u = it["uttid"]
        if u not in hyps and not (decode_dir / "wavs" / f"{u}.wav").is_file():
            hyps[u] = f"{N.UNSCOREABLE_TAG}:missing_wav>"
    missing = [it["uttid"] for it in items if it["uttid"] not in hyps]
    if missing:
        raise SystemExit(f"{decode_dir}: {len(missing)} items have no transcript in {raw} "
                         f"(first: {missing[0]}); rerun with --transcribe")
    rows, queue, excluded = [], [], []
    for it in items:
        if it.get("gold_excluded"):
            excluded.append({"uttid": it["uttid"], "reason": it["gold_excluded"]})
            continue
        spec = N.ItemSpec(it)
        res = N.score_item(spec, hyps[it["uttid"]], adj)
        rows.append(res)
        queue.extend(N.queue_rows(spec, res))
    summary = N.summarize(rows)
    summary["wer_written_clip"] = written_wer_clip(decode_dir)
    summary["n_gold_excluded"] = len(excluded)
    out = {
        "leaf": str(decode_dir.relative_to(REPO)) if decode_dir.is_absolute() else str(decode_dir),
        "data": str(data_dir.relative_to(REPO)),
        "summary": summary,
        "provenance": {
            "scorer": N.SCORER_VERSION, "scorer_digest": N.source_digest(),
            "data_provenance_sha256": _sha(data_dir / "provenance.json"),
            "gold_audit": prov.get("text_source", {}).get("audit"),
            "adjudications": {"file": str(Path(adj_path).relative_to(REPO))
                              if adj_path and Path(adj_path).is_absolute() else adj_path,
                              "sha256": _sha(adj_path) if adj_path else None,
                              "n_labels": len(adj)},
            "transcripts": {"file": ch["raw"], "sha256": _sha(raw)},
            "asr": asr_record(decode_dir, ch),
        },
        "gold_excluded": excluded,
        "items": [{k: r[k] for k in ("uttid", "wer", "exact", "carrier_edits",
                                     "carrier_len", "known_wrong", "unscoreable",
                                     "spans", "hyp")} for r in rows],
    }
    with open(decode_dir / ch["json"], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    (decode_dir / ch["txt"]).write_text(render(out), encoding="utf-8")
    with open(decode_dir / ch["queue"], "w", encoding="utf-8") as f:
        for q in queue:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    return out, queue


def _f(v, nd=1):
    return "-" if v is None else f"{v:.{nd}f}"


def render(out):
    s = out["summary"]
    sp = s["spans"]
    lines = [
        f"leaf: {out['leaf']}   data: {out['data']}   scorer: {out['provenance']['scorer']}"
        f" ({out['provenance']['scorer_digest']})",
        f"items scored: {s['n_items']}  (gold-excluded: {s['n_gold_excluded']}, "
        f"unscoreable: {s['n_unscoreable']})",
        f"SPAN_ACC: {_f(sp['span_accuracy'])}  CI95: [{_f(sp['span_accuracy_ci95'][0])}, "
        f"{_f(sp['span_accuracy_ci95'][1])}]  over {sp['n_scored']} regions",
        f"UNRECOVERABLE (value+missing): {_f(sp['unrecoverable_rate'])}% of regions, "
        f"{_f(s['unrecoverable_item_rate'])}% of items",
        f"verdicts: correct {sp['correct']}  wording {sp['wording']}  value {sp['value']}  "
        f"missing {sp['missing']}  asr_artifact {sp['asr_artifact']}  "
        f"(adjudicated {sp['adjudicated']}, known-wrong {sp['known_wrong']}, "
        f"review pending {s['n_review_pending']})",
        f"correct regions: strict {sp['strict_true']}  other accepted form "
        f"{sp['strict_false']}  unverifiable (ASR wrote digits/abbrev) "
        f"{sp['strict_unverifiable']}",
        f"WER_GOLD_CLIP: {_f(s['wer_gold_clip'], 2)}  CARRIER_WER: {_f(s['carrier_wer'], 2)}  "
        f"SENT_EXACT: {_f(s['sentence_exact'])}  (WER_CLIP vs written text: "
        f"{_f(s['wer_written_clip'], 2)})",
        f"ASR: {out['provenance']['asr'].get('model')}",
        "",
        "class          n   acc   ci95          value+miss",
    ]
    for c, b in s["by_class"].items():
        flag = "  (n<20: indicative)" if b["indicative_only"] else ""
        lines.append(f"{c:<12} {b['n_scored']:>4} {_f(b['span_accuracy']):>5}   "
                     f"[{_f(b['span_accuracy_ci95'][0])}, {_f(b['span_accuracy_ci95'][1])}]"
                     f"  {_f(b['unrecoverable_rate']):>6}{flag}")
    return "\n".join(lines) + "\n"


def table(outs):
    rows = ["| leaf | SPAN_ACC | CI95 | unrecoverable | review pending | WER_GOLD_CLIP | "
            "carrier WER | WER_CLIP (written) |",
            "|---|---:|---|---:|---:|---:|---:|---:|"]
    for o in outs:
        s, sp = o["summary"], o["summary"]["spans"]
        rows.append(f"| `{o['leaf']}` | {_f(sp['span_accuracy'])} | "
                    f"[{_f(sp['span_accuracy_ci95'][0])}, {_f(sp['span_accuracy_ci95'][1])}] | "
                    f"{_f(sp['unrecoverable_rate'])} | {s['n_review_pending']} | "
                    f"{_f(s['wer_gold_clip'], 2)} | {_f(s['carrier_wer'], 2)} | "
                    f"{_f(s['wer_written_clip'], 2)} |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--decode", nargs="+", required=True,
                    help="leaf dir(s) results/<sys>/<set>/<lang>; globs allowed")
    ap.add_argument("--data", help="data dir (default: inferred from the leaf name)")
    ap.add_argument("--adjudications", default=str(DEFAULT_ADJ),
                    help="judge labels JSONL (default: %(default)s); '' for none")
    ap.add_argument("--transcribe", action="store_true",
                    help="run scripts/score/run_wer.py for leaves without transcripts")
    ap.add_argument("--asr", choices=sorted(CHANNELS), default="default",
                    help="transcript to grade: the WER pass's (default) or the "
                         "spoken-form scorer's (spoken)")
    ap.add_argument("--queue-out", help="write the deduplicated review queue of all "
                                        "leaves here (one row per item/region/span)")
    ap.add_argument("--table", action="store_true", help="print a markdown table")
    args = ap.parse_args()

    ch = CHANNELS[args.asr]
    leaves = []
    for pat in args.decode:
        hits = sorted(glob.glob(pat)) or [pat]
        leaves += [Path(h).resolve() for h in hits]
    adj = N.load_adjudications(args.adjudications) if args.adjudications else {}
    outs, merged = [], {}
    for leaf in leaves:
        if not (leaf / ch["raw"]).is_file():
            if not args.transcribe:
                print(f"[norm] skip {leaf}: no {ch['raw']} (use --transcribe)", file=sys.stderr)
                continue
            _, items = load_items(Path(args.data) if args.data else data_dir_for(leaf))
            transcribe(leaf, items, leaf.name, ch)
        out, queue = score_leaf(leaf, adj, args.adjudications or None, args.data, ch)
        outs.append(out)
        sp = out["summary"]["spans"]
        print(f"[norm] {out['leaf']}: SPAN_ACC {_f(sp['span_accuracy'])} "
              f"unrecoverable {_f(sp['unrecoverable_rate'])} "
              f"pending {out['summary']['n_review_pending']}")
        for q in queue:
            key = N.adj_key(q["uttid"], q["region"], q["hyp_span"].split())
            row = merged.setdefault(key, {**q, "leaves": []})
            row["leaves"].append(out["leaf"])
    if args.queue_out:
        with open(args.queue_out, "w", encoding="utf-8") as f:
            for row in merged.values():
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[norm] review queue: {len(merged)} distinct spans -> {args.queue_out}")
    if args.table:
        print(table(outs))
    return 0 if outs else 1


if __name__ == "__main__":
    sys.exit(main())
