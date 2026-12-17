"""Carrier sentences of the `entityx` family: the validator that admits them, and the values put in them.

`entity` (120 items) fills three hand-written carriers per category
(`utils/entity_items.CARRIERS`). `entityx` gives every one of its 9,000 items
(1,500 per category) a sentence of its own, written by many independent authors
across thirty service domains, each with exactly one `{}` slot for the entity.
The admitted sentences are frozen in `assets/entity/entityx_carriers.jsonl`.

An author writes the sentence, never the value. The entity is drawn here, seeded
and uniform, with the same distributions as `entity` (digits, telephone,
characters, money) or wider pools (date: all twelve months, every valid day, years
1990-2030; address: 39 street names x 6 street types). An author choosing values
would choose the numbers people choose, and the gold would no longer be exact.

A carrier is admitted only if the grader can still read the entity inside it
(`check_carrier`):

* shape: one isolated `{}`; plain ASCII letters and . , ; : ! ? ' - only; 4-30
  words; ends a sentence; no abbreviation with a period ("No.", "Dr.");
* nothing a recogniser could hear as part of the entity: no digits, no number
  word, ordinal, "oh"/"zero" or multiplier ("double check" doubles the next
  symbol), checked by running the grader's own canonicalizer over the carrier;
  for `money` no currency word, for `date` no month name (the date compare looks
  for the month word);
* function: for four probe values, the sentence with the written entity and with
  its spelled-out reading both pass `utils.entity_match.matches`, and the same
  sentence with a one-symbol-wrong entity, written or spelled out, fails -- so the
  carrier neither hides a correct reading nor lends a wrong one a match.

CLI (the authors run `check` on their own drafts; `freeze` assembles the set):

    python -m utils.entity_carriers check  <draft.jsonl> --category money
    python -m utils.entity_carriers freeze <drafts_dir> <out.jsonl>
"""
import argparse
import calendar
import collections
import glob
import json
import os
import random
import re
import string
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.entity_items import CATEGORIES, CONFUSABLE, spell_out  # noqa: E402
from utils.entity_match import matches  # noqa: E402
from utils.spans import (_BIG, _CURRENCY_WORD, _MONTHS, _MULT, _ORDINALS,  # noqa: E402
                         _SUBUNIT, _TEENS, _TENS, _UNITS, _ZEROS, canonical_variants)

MONTHS = tuple(calendar.month_name[1:])
YEARS = (1990, 2030)
#: Single words a recogniser writes one way, none a letter name, NATO word, month,
#: street-type word or number (asserted below).
STREET_NAMES = ("Oak", "Main", "Cedar", "Pine", "Maple", "Elm", "Washington", "Lake",
                "Hill", "Park", "Church", "Walnut", "Spring", "Highland", "Sunset",
                "Ridge", "River", "Lincoln", "Jackson", "Franklin", "Willow", "Meadow",
                "Forest", "Chestnut", "Mill", "Valley", "Cherry", "Madison", "Jefferson",
                "Hickory", "Birch", "Spruce", "Laurel", "Magnolia", "Poplar", "Sycamore",
                "Aspen", "Prospect", "Union")
#: Street types a recogniser writes in full ("Drive", "Court", "Boulevard" are left
#: out: "Dr.", "Ct.", "Blvd." are common transcriptions and the grader does not
#: expand abbreviations).
STREET_TYPES = ("Street", "Avenue", "Road", "Lane", "Way", "Place")

MIN_WORDS, MAX_WORDS, MAX_CHARS = 4, 30, 220
N_PROBES = 4

_ALLOWED = re.compile(r"^[A-Za-z ,.;:!?'\-]+$")
_SLOT_ISOLATED = re.compile(r"(?:^|[\s,;:])\{\}(?=[\s.,;:!?]|$)")
_ABBREV = re.compile(r"\b(?:mr|mrs|ms|dr|st|ave|rd|jr|sr|vs|etc|no|nos|inc|ltd|co|corp|"
                     r"dept|approx|appt|acct|apt|ste|ref|conf|tel|ph|ext|est|min|max|"
                     r"hr|hrs|mins|sec|secs)\.", re.I)
_DOTTED = re.compile(r"\b(?:[A-Za-z]\.){2,}")
_WORDS = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
#: Words the grader's canonicalizer reads as (part of) a number, whatever the context.
NUMBER_WORDS = (set(_UNITS) | set(_TEENS) | set(_TENS) | set(_BIG) | set(_ORDINALS)
                | {z for z in _ZEROS if z.isalpha()} | set(_MULT) | {"hundred"})
CATEGORY_BANNED = {"money": set(_CURRENCY_WORD) | set(_SUBUNIT) - {"p"},
                   "date": set(_MONTHS)}

assert not any(w.lower() in NUMBER_WORDS | set(_MONTHS) for w in STREET_NAMES)


# --- values ------------------------------------------------------------------------
def draw_entity(rng, cat):
    """`(entity, written)`: a random entity of `cat` and the form it is written in.

    digits / telephone / characters / money follow `utils.entity_items.make_items`;
    date and address draw from the wider pools above.
    """
    if cat == "digits":
        ent = "".join(rng.choice(string.digits) for _ in range(rng.choice([5, 6, 8])))
        return ent, " ".join(ent)
    if cat == "telephone":
        ent = f"({rng.randint(200, 989)}) {rng.randint(200, 989)}-{rng.randint(1000, 9999)}"
        return ent, ent
    if cat == "characters":
        ent = "".join(rng.choice(CONFUSABLE if rng.random() < 0.6
                                 else "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789")
                      for _ in range(rng.choice([6, 8, 10])))
        return ent, ent
    if cat == "money":
        ent = f"${rng.randint(1, 9999)}.{rng.randint(0, 99):02d}"
        return ent, ent
    if cat == "date":
        m = rng.randrange(12)
        year = rng.randint(*YEARS)
        day = rng.randint(1, calendar.monthrange(year, m + 1)[1])
        ent = f"{MONTHS[m]} {day}, {year}"
        return ent, ent
    if cat == "address":
        ent = f"{rng.randint(1, 9999)} {rng.choice(STREET_NAMES)} {rng.choice(STREET_TYPES)}"
        return ent, ent
    raise ValueError(f"unknown entity category {cat!r}")


def _swap_symbol(s, rng, pool_of):
    idx = [i for i, c in enumerate(s) if c.isalnum()]
    i = rng.choice(idx)
    choices = [c for c in pool_of(s[i]) if c != s[i]]
    return s[:i] + rng.choice(choices) + s[i + 1:]


def corrupt(entity, cat, rng):
    """`entity` with one component wrong: one symbol of a code, one digit of an
    amount, the day / month / year of a date, the number or name of a street."""
    if cat in ("digits", "telephone", "characters", "money"):
        def pool_of(c):
            return string.digits if c.isdigit() else "ABCDEFGHJKLMNPQRSTUVWXYZ"
        return _swap_symbol(entity, rng, pool_of)
    if cat == "date":
        month, day, year = entity.replace(",", "").split()
        which = rng.randrange(3)
        if which == 0:
            month = rng.choice([m for m in MONTHS if m != month])
            day = str(min(int(day), 28))
        elif which == 1:
            day = str(rng.choice([d for d in range(1, 29) if d != int(day)]))
        else:
            year = str(rng.choice([y for y in range(YEARS[0], YEARS[1] + 1) if y != int(year)]))
        return f"{month} {day}, {year}"
    if cat == "address":
        number, name, kind = entity.split()
        if rng.random() < 0.5:
            return f"{_swap_symbol(number, rng, lambda c: string.digits).lstrip('0') or '1'} {name} {kind}"
        return f"{number} {rng.choice([n for n in STREET_NAMES if n != name])} {kind}"
    raise ValueError(f"unknown entity category {cat!r}")


def fill(carrier, text):
    return carrier.replace("{}", text)


# --- the validator -----------------------------------------------------------------
def check_carrier(carrier, cat):
    """Every reason `carrier` cannot hold an entity of `cat`; empty when it can."""
    problems = []
    if cat not in CATEGORIES:
        return [f"unknown category {cat!r}"]
    if carrier.count("{}") != 1 or carrier.replace("{}", "").count("{") + \
            carrier.replace("{}", "").count("}"):
        return ["needs exactly one {} slot"]
    bare = carrier.replace("{}", " ")
    if not _ALLOWED.match(bare):
        bad = sorted({c for c in bare if not re.match(r"[A-Za-z ,.;:!?'\-]", c)})
        problems.append(f"characters not allowed: {''.join(bad)!r}")
    if not _SLOT_ISOLATED.search(carrier):
        problems.append("the {} slot must stand alone (space or , ; : before it; "
                        "space or . , ; : ! ? after it)")
    if not carrier.rstrip().endswith((".", "!", "?")):
        problems.append("must end with . ! or ?")
    if len(carrier) > MAX_CHARS:
        problems.append(f"longer than {MAX_CHARS} characters")
    words = [w.lower() for w in _WORDS.findall(bare)]
    if not MIN_WORDS <= len(words) <= MAX_WORDS:
        problems.append(f"{len(words)} words, outside {MIN_WORDS}-{MAX_WORDS}")
    if _ABBREV.search(carrier) or _DOTTED.search(carrier):
        problems.append("abbreviation with a period")
    hit = sorted({w for w in words if w in NUMBER_WORDS})
    if hit:
        problems.append(f"number words: {', '.join(hit)}")
    hit = sorted({w for w in words if w in CATEGORY_BANNED.get(cat, ())})
    if hit:
        problems.append(f"words a {cat} grader reads: {', '.join(hit)}")
    if not problems:
        digits = {v for v in canonical_variants(bare, "characters") if any(c.isdigit() for c in v)}
        if digits:
            problems.append(f"reads as containing a number: {sorted(digits)[0]}")
    if problems:
        return problems
    rng = random.Random(f"probe|{cat}|{carrier}")
    for _ in range(N_PROBES):
        ent, written = draw_entity(rng, cat)
        wrong = corrupt(ent, cat, rng)
        wrong_written = draw_written(wrong, cat)
        if not matches(ent, fill(carrier, written), cat):
            problems.append(f"hides a correct written entity: {fill(carrier, written)!r}")
        elif not matches(ent, fill(carrier, spell_out(ent, cat)), cat):
            problems.append(f"hides a correct spoken entity: {fill(carrier, spell_out(ent, cat))!r}")
        elif matches(ent, fill(carrier, wrong_written), cat):
            problems.append(f"passes a wrong entity: {ent!r} vs {fill(carrier, wrong_written)!r}")
        elif matches(ent, fill(carrier, spell_out(wrong, cat)), cat):
            problems.append(f"passes a wrong spoken entity: {ent!r} vs "
                            f"{fill(carrier, spell_out(wrong, cat))!r}")
        if problems:
            break
    return problems


def draw_written(entity, cat):
    """The written form of an entity (digit strings are written spaced)."""
    return " ".join(entity) if cat == "digits" else entity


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


def check_file(path, cat):
    """`(passed, failed)`: `passed` [(lineno, record)], `failed` [(lineno, carrier, reasons)].
    A carrier repeating an earlier line of the file fails as a duplicate."""
    passed, failed, seen = [], [], {}
    for lineno, rec in read_jsonl(path):
        if "_error" in rec or not isinstance(rec.get("carrier"), str):
            failed.append((lineno, str(rec)[:80], [rec.get("_error", "no 'carrier' string")]))
            continue
        c = rec["carrier"].strip()
        reasons = check_carrier(c, cat)
        key = dedupe_key(c)
        if not reasons and key in seen:
            reasons = [f"duplicate of line {seen[key]}"]
        if reasons:
            failed.append((lineno, c, reasons))
        else:
            seen[key] = lineno
            passed.append((lineno, {**rec, "carrier": c}))
    return passed, failed


def freeze(drafts_dir, out_path):
    """Admit every draft carrier into one file, deduplicated within each category.

    Drafts are `<category>_<k>.jsonl`, one per author; files are read in sorted
    order and a carrier that repeats one admitted earlier (same letters, case and
    punctuation aside) is dropped. Each admitted record keeps its author batch
    (`<category>_<k>`). Returns `{category: n admitted}`.
    """
    counts, out = collections.Counter(), []
    seen = {c: set() for c in CATEGORIES}
    for path in sorted(glob.glob(os.path.join(drafts_dir, "*.jsonl"))):
        author = os.path.basename(path)[:-len(".jsonl")]
        cat = author.rsplit("_", 1)[0]
        if cat not in CATEGORIES:
            raise SystemExit(f"error: {path}: no category {cat!r}")
        passed, _ = check_file(path, cat)
        for _, rec in passed:
            key = dedupe_key(rec["carrier"])
            if key in seen[cat]:
                continue
            seen[cat].add(key)
            out.append({"category": cat, "carrier": rec["carrier"],
                        "domain": rec.get("domain", ""), "author": author})
            counts[cat] += 1
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return dict(counts)


def load_carriers(path):
    """`{category: [record]}` from a frozen carrier file, in file order."""
    out = {c: [] for c in CATEGORIES}
    for _, rec in read_jsonl(path):
        out[rec["category"]].append(rec)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate one draft file")
    c.add_argument("path")
    c.add_argument("--category", required=True, choices=CATEGORIES)
    c.add_argument("--show", type=int, default=40, help="failures to print")
    fz = sub.add_parser("freeze", help="admit every draft into one carrier file")
    fz.add_argument("drafts_dir")
    fz.add_argument("out")
    args = ap.parse_args()
    if args.cmd == "check":
        passed, failed = check_file(args.path, args.category)
        for lineno, carrier, reasons in failed[:args.show]:
            print(f"line {lineno}: {carrier}\n    -> {'; '.join(reasons)}")
        if len(failed) > args.show:
            print(f"... and {len(failed) - args.show} more failures")
        print(f"PASS {len(passed)} / {len(passed) + len(failed)}")
        return 0
    counts = freeze(args.drafts_dir, args.out)
    for cat in CATEGORIES:
        print(f"{cat:<11}{counts.get(cat, 0):>6}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
