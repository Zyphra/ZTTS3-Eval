#!/usr/bin/env python3
"""Judge the regions the `norm` grader could not accept, and calibrate the judge.

utils/norm_eval.py accepts a region only when the transcript matches a listed
reading; everything else (Zhang et al. 2023: of 692 automatic TN errors only 264
were real) goes to a review queue (`scripts/score/score_norm.py --queue-out`). A label
is keyed by (uttid, region, transcript span), so one judgment covers every
system and condition that produced the same span. Labels (utils.norm_eval.LABELS):

  acceptable    a correct reading the gold does not list
  format        the value survives but the form is wrong (recoverable)
  value         the meaning changed, or part of it is missing (unrecoverable)
  asr_artifact  the transcript, not the audio, is evidently wrong
  unclear       cannot tell from the transcript

Subcommands:

  judge      label a queue with an LLM behind an OpenAI-compatible endpoint
             (NORM_JUDGE_BASE_URL, NORM_JUDGE_MODEL, NORM_JUDGE_API_KEY)
  import     validate a labels JSONL made elsewhere (a human sheet, another
             judge run) and append it to the label store
  sample     write a stratified sheet for human labelling (the calibration set)
  calibrate  agreement + Cohen's kappa of a judge against human labels

    python scripts/score/adjudicate_norm.py judge --queue assets/norm/review_queue.jsonl
    python scripts/score/adjudicate_norm.py sample --queue ... --n 60 --out sheet.jsonl
    python scripts/score/adjudicate_norm.py calibrate --human sheet.jsonl \
        --judge assets/norm/adjudications.jsonl
"""
import argparse
import collections
import datetime as dt
import json
import os
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from utils.norm_eval import LABELS, adj_key  # noqa: E402

STORE = REPO / "assets/norm/adjudications.jsonl"
RUBRIC_VERSION = "norm-judge-v1"
RUBRIC = """You grade how a text-to-speech system read one non-standard word (a number,
date, time, amount, abbreviation, symbol, code...). You see the written sentence,
the written span, the readings the reference lists as correct (and, if any, as
wrong), and what a speech recognizer transcribed for that span. The recognizer may
write digits or abbreviations for spoken words.

Answer with exactly one label:
- acceptable: a correct, natural way to read the span in this sentence that the
  reference list happens to miss (e.g. "nineteen oh five" for 1905, "the
  eighteenth of May" for May 18).
- format: the listener still gets the same value, but the reading is wrong in form
  (cardinal instead of ordinal day, "hash" for "#", digit-by-digit where a number
  is expected, wrong abbreviation expansion such as "Main Saint", a dropped unit
  word that the context restores).
- value: the listener would get a different value or lose part of it (wrong or
  missing digits, a date read as a fraction, a different word, the span skipped).
- asr_artifact: the transcript is evidently a recognition error, not a reading
  (e.g. a homophone or a word split that no reading of the span would produce).
- unclear: you cannot tell.
Judge the reading, not the recognizer's spelling or punctuation.
Reply as JSON: {"label": "<label>", "rationale": "<one short sentence>"}"""


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_labels(rows, path=STORE):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def labelled_keys(path=STORE):
    if not Path(path).is_file():
        return set()
    return {adj_key(r["uttid"], r["region"], r["hyp_span"].split()) for r in read_jsonl(path)}


def prompt_for(q):
    def cut(s, n):
        return s if len(s) <= n else s[:n] + " ..."
    lines = [f"Sentence: {q['sentence']}", f"Written span: {q['written']}",
             f"Correct readings: {' | '.join(q['readings'])}"]
    if q.get("rejected_readings"):
        lines.append(f"Listed wrong readings: {' | '.join(q['rejected_readings'])}")
    lines.append(f"Transcribed span: {cut(q.get('hyp_text') or '', 200) or '(nothing)'}")
    lines.append(f"Full transcript: {cut(q.get('transcript') or '', 400)}")
    return "\n".join(lines)


def validate(r):
    for k in ("uttid", "region", "hyp_span", "label"):
        if k not in r:
            raise ValueError(f"label row lacks {k!r}: {r}")
    if r["label"] not in LABELS:
        raise ValueError(f"unknown label {r['label']!r}: {r}")
    if not isinstance(r["region"], int):
        raise ValueError(f"region must be an int: {r}")


def cmd_judge(args):
    from openai import OpenAI
    base = os.environ.get("NORM_JUDGE_BASE_URL")
    model = os.environ.get("NORM_JUDGE_MODEL")
    if not base or not model:
        sys.exit("set NORM_JUDGE_BASE_URL and NORM_JUDGE_MODEL (an OpenAI-compatible "
                 "chat endpoint), or label elsewhere and use `import`")
    client = OpenAI(base_url=base, api_key=os.environ.get("NORM_JUDGE_API_KEY", "none"))
    done = labelled_keys(args.store)
    todo = [q for q in read_jsonl(args.queue)
            if adj_key(q["uttid"], q["region"], q["hyp_span"].split()) not in done]
    print(f"[judge] {len(todo)} spans to label with {model}")
    out = []
    for q in todo:
        resp = client.chat.completions.create(
            model=model, temperature=0,
            messages=[{"role": "system", "content": RUBRIC},
                      {"role": "user", "content": prompt_for(q)}])
        text = resp.choices[0].message.content.strip()
        try:
            ans = json.loads(text[text.index("{"):text.rindex("}") + 1])
            label = ans["label"] if ans.get("label") in LABELS else "unclear"
        except (ValueError, KeyError):
            ans, label = {"rationale": f"unparseable reply: {text[:80]}"}, "unclear"
        out.append({"uttid": q["uttid"], "region": q["region"], "hyp_span": q["hyp_span"],
                    "label": label, "rationale": ans.get("rationale", ""),
                    "judge": f"llm:{model}", "rubric": RUBRIC_VERSION,
                    "at": dt.date.today().isoformat()})
    append_labels(out, args.store)
    print(f"[judge] appended {len(out)} labels to {args.store}")


def cmd_import(args):
    rows = read_jsonl(args.labels)
    queue = {adj_key(q["uttid"], q["region"], q["hyp_span"].split())
             for q in read_jsonl(args.queue)} if args.queue else None
    done = labelled_keys(args.store)
    out = []
    for r in rows:
        validate(r)
        key = adj_key(r["uttid"], r["region"], r["hyp_span"].split())
        if queue is not None and key not in queue:
            raise ValueError(f"label for a span that is not in the queue: {key!r}")
        if key in done and not args.relabel:
            continue
        out.append({**r, "judge": r.get("judge") or args.judge,
                    "rubric": r.get("rubric") or RUBRIC_VERSION,
                    "at": r.get("at") or dt.date.today().isoformat()})
    append_labels(out, args.store)
    print(f"[import] appended {len(out)} labels to {args.store} "
          f"({len(rows) - len(out)} already labelled)")


def cmd_sample(args):
    """Stratified by (automatic verdict, class): every stratum is represented."""
    queue = read_jsonl(args.queue)
    rng = random.Random(args.seed)
    strata = collections.defaultdict(list)
    for q in queue:
        strata[(q["auto"], q["class"])].append(q)
    for v in strata.values():
        rng.shuffle(v)
    picked, depth = [], 0
    while len(picked) < min(args.n, len(queue)):
        added = False
        for k in sorted(strata):
            if depth < len(strata[k]) and len(picked) < args.n:
                picked.append(strata[k][depth])
                added = True
        if not added:
            break
        depth += 1
    with open(args.out, "w", encoding="utf-8") as f:
        for q in picked:
            f.write(json.dumps({"uttid": q["uttid"], "region": q["region"],
                                "hyp_span": q["hyp_span"], "label": "",
                                "prompt": prompt_for(q)}, ensure_ascii=False) + "\n")
    print(f"[sample] {len(picked)} spans from {len(strata)} strata -> {args.out}; "
          f"fill `label` with one of {', '.join(LABELS)}")


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca = collections.Counter(a for a, _ in pairs)
    cb = collections.Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def cmd_calibrate(args):
    def by_key(path, judge=None):
        out = {}
        for r in read_jsonl(path):
            if not r.get("label") or (judge and not r.get("judge", "").startswith(judge)):
                continue
            out[adj_key(r["uttid"], r["region"], r["hyp_span"].split())] = r["label"]
        return out
    human = by_key(args.human)
    judge = by_key(args.judge, args.judge_prefix)
    keys = sorted(set(human) & set(judge))
    pairs = [(human[k], judge[k]) for k in keys]
    # The metric only uses accept-or-not and value-or-not; report those too.
    coarse = {"acceptable": "accept", "format": "error", "value": "error",
              "asr_artifact": "drop", "unclear": "drop"}
    res = {"n_overlap": len(keys), "n_human": len(human),
           "agreement": round(sum(a == b for a, b in pairs) / len(pairs), 3) if pairs else None,
           "kappa": kappa(pairs),
           "kappa_accept_vs_error": kappa([(coarse[a], coarse[b]) for a, b in pairs]),
           "confusion_human_x_judge": {f"{a}->{b}": c for (a, b), c in
                                       sorted(collections.Counter(pairs).items())}}
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--queue", required=True)
    j.add_argument("--store", default=str(STORE))
    i = sub.add_parser("import")
    i.add_argument("--labels", required=True)
    i.add_argument("--judge", required=True, help="who labelled, e.g. human:<initials>")
    i.add_argument("--queue", help="refuse labels for spans not in this queue")
    i.add_argument("--store", default=str(STORE))
    i.add_argument("--relabel", action="store_true", help="append even if labelled")
    s = sub.add_parser("sample")
    s.add_argument("--queue", required=True)
    s.add_argument("--n", type=int, default=60)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--human", required=True)
    c.add_argument("--judge", default=str(STORE))
    c.add_argument("--judge-prefix", default="llm:", help="only judge rows whose `judge` "
                                                         "starts with this")
    args = ap.parse_args()
    {"judge": cmd_judge, "import": cmd_import, "sample": cmd_sample,
     "calibrate": cmd_calibrate}[args.cmd](args)


if __name__ == "__main__":
    main()
