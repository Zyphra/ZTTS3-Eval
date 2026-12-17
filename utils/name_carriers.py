"""Carrier sentences of the `names` family: the validator that admits them.

`names` (1,500 English items: 1,125 persons, 375 places) puts each name in an
authored carrier sentence. Authors write the sentence, never the name: the slot
is `{}`, and the builder (`scripts/prep/build_eval_sets.py texts_names`) deals the
carriers of each type from a seeded shuffle, re-dealt when exhausted. The
admitted sentences are frozen in `assets/names/carriers.jsonl`.

The family's metric is WER_CLIP, which grades intelligibility of the whole
sentence, so a carrier must leave the name the only hard word in it
(`check_carrier`):

* one `{}` slot, standing alone (space or , ; : before it; space or . , ; : ! ?
  after it, so no possessive "{}'s"), never the first token: the recogniser
  hears left context before the name;
* plain ASCII letters, spaces and , . ; : ! ? ' - only, so no digits;
* 6-30 words (the slot not counted); ends with . ! or ?;
* no capitalized word other than the first word and "I" (with its contractions
  "I'm", "I'll", ...): a second proper noun would be a second name.

Records: drafts are `{"carrier", "domain"}` per line in
`assets/names/drafts/<type>_<k>.jsonl` (one file per author); the frozen file
holds `{"type", "carrier", "domain", "author"}`.

CLI (the authors run `check` on their own drafts; `freeze` assembles the set):

    python -m utils.name_carriers check  <draft.jsonl> --type person
    python -m utils.name_carriers freeze assets/names/drafts assets/names/carriers.jsonl
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

TYPES = ("person", "place")
CARRIERS_PATH = "assets/names/carriers.jsonl"
FREEZE_CMD = ("python -m utils.name_carriers freeze assets/names/drafts "
              "assets/names/carriers.jsonl")

MIN_WORDS, MAX_WORDS = 6, 30

_ALLOWED = re.compile(r"^[A-Za-z ,.;:!?'\-]+$")
_SLOT_ISOLATED = re.compile(r"[\s,;:]\{\}(?=[\s.,;:!?]|$)")
_WORDS = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_TOKENS = re.compile(r"\{\}|[A-Za-z]+(?:'[A-Za-z]+)?")


# --- the validator -----------------------------------------------------------------
def check_carrier(carrier, ntype):
    """Every reason `carrier` cannot hold a name of `ntype`; empty when it can."""
    if ntype not in TYPES:
        return [f"unknown type {ntype!r}"]
    rest = carrier.replace("{}", "")
    if carrier.count("{}") != 1 or "{" in rest or "}" in rest:
        return ["needs exactly one {} slot"]
    problems = []
    bare = carrier.replace("{}", " ")
    if not _ALLOWED.match(bare):
        bad = sorted({c for c in bare if not re.match(r"[A-Za-z ,.;:!?'\-]", c)})
        problems.append(f"characters not allowed: {''.join(bad)!r}")
    if any(c.isdigit() for c in carrier):
        problems.append("contains a digit")
    tokens = _TOKENS.findall(carrier)
    if tokens and tokens[0] == "{}":
        problems.append("the {} slot must not be the first token")
    elif not _SLOT_ISOLATED.search(carrier):
        problems.append("the {} slot must stand alone (space or , ; : before it; "
                        "space or . , ; : ! ? after it)")
    if not carrier.rstrip().endswith((".", "!", "?")):
        problems.append("must end with . ! or ?")
    words = _WORDS.findall(bare)
    if not MIN_WORDS <= len(words) <= MAX_WORDS:
        problems.append(f"{len(words)} words, outside {MIN_WORDS}-{MAX_WORDS}")
    caps = sorted({w for w in words[1:] if w[0].isupper() and w.split("'")[0] != "I"})
    if caps:
        problems.append(f"capitalized words other than the first and I: {', '.join(caps)}")
    return problems


def dedupe_key(carrier):
    return re.sub(r"[^a-z{}]", "", carrier.lower())


# --- files -------------------------------------------------------------------------
def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append((lineno, json.loads(line)))
            except json.JSONDecodeError as e:
                rows.append((lineno, {"_error": f"not JSON: {e.msg}"}))
    return rows


def check_file(path, ntype):
    """`(passed, failed)`: `passed` [(lineno, record)], `failed` [(lineno, carrier, reasons)].
    A carrier repeating an earlier line of the file fails as a duplicate."""
    passed, failed, seen = [], [], {}
    for lineno, rec in read_jsonl(path):
        if "_error" in rec or not isinstance(rec.get("carrier"), str):
            failed.append((lineno, str(rec)[:80], [rec.get("_error", "no 'carrier' string")]))
            continue
        c = rec["carrier"].strip()
        reasons = check_carrier(c, ntype)
        key = dedupe_key(c)
        if not reasons and key in seen:
            reasons = [f"duplicate of line {seen[key]}"]
        if reasons:
            failed.append((lineno, c, reasons))
        else:
            seen[key] = lineno
            passed.append((lineno, {**rec, "carrier": c}))
    return passed, failed


def freeze(drafts_dir, out_path=CARRIERS_PATH):
    """Admit every draft carrier into one file, deduplicated within each type.

    Drafts are `<type>_<k>.jsonl`, one per author; files are read in sorted order
    and a carrier that repeats one admitted earlier (same letters, case and
    punctuation aside) is dropped. Each admitted record keeps its author batch
    (`<type>_<k>`). Returns `{type: n admitted}`.
    """
    counts, out = collections.Counter(), []
    seen = {t: set() for t in TYPES}
    paths = sorted(glob.glob(os.path.join(drafts_dir, "*.jsonl")))
    if not paths:
        raise SystemExit(f"error: no <type>_<k>.jsonl drafts in {drafts_dir}")
    for path in paths:
        author = os.path.basename(path)[:-len(".jsonl")]
        ntype = author.rsplit("_", 1)[0]
        if ntype not in TYPES:
            raise SystemExit(f"error: {path}: no type {ntype!r}")
        passed, _ = check_file(path, ntype)
        for _, rec in passed:
            key = dedupe_key(rec["carrier"])
            if key in seen[ntype]:
                continue
            seen[ntype].add(key)
            out.append({"type": ntype, "carrier": rec["carrier"],
                        "domain": rec.get("domain", ""), "author": author})
            counts[ntype] += 1
    if os.path.dirname(out_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return dict(counts)


def load_carriers(path=CARRIERS_PATH):
    """`{type: [record]}` from a frozen carrier file, in file order."""
    if not os.path.exists(path):
        raise SystemExit(f"[names] no carrier file at {path}; author drafts in "
                         f"assets/names/drafts/ and run `{FREEZE_CMD}`")
    out = {t: [] for t in TYPES}
    for lineno, rec in read_jsonl(path):
        if rec.get("type") not in TYPES:
            raise SystemExit(f"[names] {path}:{lineno}: bad record {str(rec)[:80]}")
        out[rec["type"]].append(rec)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate one draft file")
    c.add_argument("path")
    c.add_argument("--type", required=True, choices=TYPES)
    c.add_argument("--show", type=int, default=40, help="failures to print")
    fz = sub.add_parser("freeze", help="admit every draft into one carrier file")
    fz.add_argument("drafts_dir")
    fz.add_argument("out", nargs="?", default=CARRIERS_PATH)
    args = ap.parse_args()
    if args.cmd == "check":
        passed, failed = check_file(args.path, args.type)
        for lineno, carrier, reasons in failed[:args.show]:
            print(f"line {lineno}: {carrier}\n    -> {'; '.join(reasons)}")
        if len(failed) > args.show:
            print(f"... and {len(failed) - args.show} more failures")
        print(f"PASS {len(passed)} / {len(passed) + len(failed)}")
        return 0
    counts = freeze(args.drafts_dir, args.out)
    for t in TYPES:
        print(f"{t:<8}{counts.get(t, 0):>6}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
