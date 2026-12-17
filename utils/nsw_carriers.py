"""Carrier sentences of the `nsw` family: the validator that admits them.

Every `nsw` item is an authored carrier sentence with one `{}` slot and a value
drawn by `utils.nsw_items.draw_value`. Authors (one per language, class and
author batch) write `assets/nsw/drafts/<lang>/<class>_<k>.jsonl`, one record per
line, `{"lang", "class", "carrier", "domain", "author"}`; `freeze` admits the
drafts of a language into `assets/nsw/carriers_<lang>.jsonl`. An author writes
the sentence, never the value.

A carrier is admitted only if the grader can still read the value inside it
(`check_carrier`):

* shape: exactly one `{}`, standing alone between spaces or punctuation (zh/ja:
  any neighbour; de `ordinal`, written "21.", needs a word right after the
  slot); 4-30 words (zh/ja 8-60 characters, ko 3-30 eojeol); ends in . ! ? or
  。！？; at most 220 characters;
* nothing number-like: no digit, no symbol (% € $ ₽ ¥ ₩ ° # +), no word of
  `utils.nsw_items.number_words(lang)` (zh/ja: no numeral character within 2
  characters of the slot), and -- except zh/ja -- nothing the grader itself
  reads as a number;
* no word of the class: currency words for money, month names for date, hour
  words for time, unit words for measure, percent words for percent, street-type
  words and the street names for address (zh/ja one-character words only within
  2 characters of the slot);
* function: for four probe values, the sentence with the written value and with
  its spoken reading both grade `ok`, and the same sentence with a corrupted
  value (`utils.nsw_items.corrupt`), written or spoken, does not. Non-English:
  `utils.nsw_value.grade`; English: `utils.nsw_value.grade_en` (norm_eval classes
  must grade every unit `correct`).

CLI (authors run `check` on their own drafts; `freeze` assembles a language):

    python -m utils.nsw_carriers check  <draft.jsonl> --lang de --class money
    python -m utils.nsw_carriers freeze assets/nsw/drafts/de assets/nsw/carriers_de.jsonl --lang de
    python -m utils.nsw_carriers sample --per-cell 5 --out assets/nsw/review_sheet.jsonl
"""
import argparse
import collections
import glob
import json
import os
import random
import re
import sys
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from utils import nsw_items as I  # noqa: E402
from utils import nsw_value as V  # noqa: E402

ASSETS = REPO / "assets" / "nsw"
DOMAINS = ("banking", "pharmacy", "parcel delivery", "travel booking", "restaurant",
           "utilities", "insurance", "clinic appointments", "retail", "telecom")
MAX_CHARS = 220
N_PROBES = 4
#: (min, max) words; zh/ja count characters, ko eojeol.
LENGTH = {"zh": (8, 60), "ja": (8, 60), "ko": (3, 30)}
WORD_RANGE = (4, 30)
CJK_SLOT_WINDOW = 2

_SYMBOLS = re.compile(r"[%€$₽¥₩°#+＋％℃]")
_WORD_RE = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*")
_SLOT_BEFORE = re.compile(r"(?:^|[\s(«\"“„‘'¿¡,;:—–-])\{\}")
_SLOT_AFTER = re.compile(r"\{\}(?=[\s.,;:!?)»\"”’'…—–-]|$)")
_ENDS = (".", "!", "?", "。", "！", "？")
_KO_PARTICLES = ("이", "가", "은", "는", "을", "를", "에", "의", "와", "과", "로", "으로", "도",
                 "까지", "부터", "에서", "입니다", "이에요", "예요", "만", "쯤", "이나", "나")

#: Words of a class a zh/ja/ko carrier may not use (space languages use the
#: grader's own class regexes, `utils.nsw_value.class_regex`).
CJK_CLASS_WORDS = {
    "ja": {"money": ("円", "えん"), "date": ("年", "月", "日"), "time": ("時", "分", "時間"),
           "percent": ("パーセント", "割"),
           "measure": ("キログラム", "グラム", "キロメートル", "メートル", "センチメートル", "センチ",
                       "リットル", "ミリリットル", "キロ", "度")},
    "zh": {"money": ("元", "块", "圆", "人民币", "角", "毛"), "date": ("年", "月", "日", "号"),
           "time": ("点", "时", "分", "钟"), "percent": ("百分之", "百分比"),
           "measure": ("公斤", "千克", "克", "公里", "千米", "米", "厘米", "升", "毫升", "摄氏度", "度")},
    "ko": {"money": ("원", "달러", "유로"), "date": ("년", "월", "일"), "time": ("시", "분", "시간"),
           "percent": ("퍼센트", "프로"),
           "measure": ("킬로그램", "그램", "킬로미터", "미터", "센티미터", "리터", "밀리리터", "킬로",
                       "센티", "도")},
}
for _lang in CJK_CLASS_WORDS:
    CJK_CLASS_WORDS[_lang]["address"] = tuple(I.STREET_TYPES[_lang]) + tuple(I.STREETS[_lang])


def author_domains(lang, cls, k):
    """The five domains author batch `k` (1-based) of a (lang, class) cell writes in:
    a `random.Random(f"nsw|{lang}|{cls}")` shuffle of `DOMAINS`, first half to odd
    batches, second half to even ones."""
    order = list(DOMAINS)
    random.Random(f"nsw|{lang}|{cls}").shuffle(order)
    return tuple(order[:5] if k % 2 else order[5:])


def fill(carrier, text):
    return carrier.replace("{}", text)


def _fold(lang, s):
    return V.fold(lang, s)


def _read_as_number(lang, bare):
    """The words of `bare` the grader reads as a number (empty when none)."""
    if lang == "en":
        from utils import norm_eval as N
        pairs, pre, _ = N.canon_full(bare)
        return sorted({" ".join(pre[s] for s in src) for tok, src in pairs
                       if any(c.isdigit() for c in tok)})
    a = V.Analysis(lang, bare)
    return [" ".join(t.text for t in a.tokens[n.i0:n.i1]) for n in a.nums]


def _probe(lang, cls, carrier, value, text, want):
    """`None` when `text` grades as `want`, else what the grader made of it."""
    if lang == "en":
        item = {"class": cls, "value": value, "carrier": carrier,
                **I.en_norm_fields(carrier, cls, value)}
        ok, _ = V.grade_en(item, text)
        if ok and want and I.EN_GRADER[cls] == "norm_eval":
            from utils import norm_eval as N
            units = N._units(N.score_item(N.ItemSpec(item), text)["spans"])
            if any(u["verdict"] != "correct" for u in units):
                return "norm_eval verdicts " + ", ".join(u["verdict"] for u in units)
        if ok == want:
            return None
        return "graded wrong" if want else "graded right"
    ok, reason = V.grade(lang, cls, value, text)
    if ok == want:
        return None
    heard = [str(x) for x in V.numbers(lang, text, decimals=cls != "time")]
    return f"grader reads numbers [{', '.join(heard) or 'none'}] ({reason})"


def _cjk_near_slot(carrier, chars):
    i = carrier.index("{}")
    near = carrier[max(0, i - CJK_SLOT_WINDOW):i] + carrier[i + 2:i + 2 + CJK_SLOT_WINDOW]
    return sorted({c for c in near if c in chars})


def _ko_eojeol(bare):
    return [re.sub(r"^[^\w]+|[^\w]+$", "", e) for e in bare.split() if re.sub(r"[^\w]", "", e)]


def _ko_has_word(eojeol, word):
    if eojeol == word or (len(word) >= 2 and word in eojeol):
        return True
    rest = eojeol[len(word):] if eojeol.startswith(word) else None
    return rest in _KO_PARTICLES


def check_carrier(carrier, lang, cls):
    """Every reason `carrier` cannot hold a `cls` value in `lang`; empty when it can.
    Each reason says what to change."""
    if lang not in I.LANGS:
        return [f"unknown language {lang!r} (one of {' '.join(I.LANGS)})"]
    if cls not in I.CLASSES:
        return [f"unknown class {cls!r} (one of {' '.join(I.CLASSES)})"]
    if not isinstance(carrier, str) or carrier.count("{}") != 1 or \
            carrier.replace("{}", "").count("{") + carrier.replace("{}", "").count("}"):
        return ["needs exactly one {} slot and no other { or }: write {} where the value goes"]
    problems = []
    cjk = lang in I.CJK_LANGS
    bare = carrier.replace("{}", " ")
    nfkc = unicodedata.normalize("NFKC", carrier)
    digits = sorted(set(re.findall(r"\d", nfkc)))
    if digits:
        problems.append(f"contains the digit(s) {' '.join(digits)}: write no numbers at all; "
                        "the value goes in {}")
    syms = sorted(set(_SYMBOLS.findall(carrier)))
    if syms:
        problems.append(f"contains the symbol(s) {' '.join(syms)}: remove them, the grader "
                        "reads them as part of the value")
    if not cjk:
        if not _SLOT_BEFORE.search(carrier) or not _SLOT_AFTER.search(carrier):
            problems.append("the {} slot must stand alone: a space (or opening punctuation) "
                            "before it and a space or punctuation after it")
        if lang == "de" and cls == "ordinal" and not re.search(r"\{\}\s+[^\W\d_]", carrier):
            problems.append("a German ordinal is written '21.': put a word right after {} "
                            "(e.g. 'der {} Kunde'), not punctuation or the sentence end")
    if not carrier.rstrip().endswith(_ENDS):
        problems.append("must end with . ! or ? (zh/ja: 。！？)")
    if len(carrier) > MAX_CHARS:
        problems.append(f"{len(carrier)} characters, more than {MAX_CHARS}: shorten it")
    lo, hi = LENGTH.get(lang, WORD_RANGE)
    if cjk:
        n = len(re.findall(r"[^\W\d_]", bare))
        unit = "characters"
    elif lang == "ko":
        n = len(_ko_eojeol(bare))
        unit = "eojeol"
    else:
        n = len(_WORD_RE.findall(bare))
        unit = "words"
    if not lo <= n <= hi:
        problems.append(f"{n} {unit}, outside {lo}-{hi}: make it "
                        f"{'longer' if n < lo else 'shorter'}")
    if cjk:
        near = _cjk_near_slot(carrier, I.CJK_NUMERALS)
        if near:
            problems.append(f"numeral character(s) {' '.join(near)} within {CJK_SLOT_WINDOW} "
                            "characters of {}: reword so no numeral touches the slot")
    else:
        words = I.number_words(lang)
        if lang == "ko":
            hit = sorted({e for e in _ko_eojeol(bare) if e in words})
        else:
            folded = {_fold(lang, w) for w in words}
            hit = sorted({w for w in _WORD_RE.findall(bare) if _fold(lang, w) in folded
                          or any(_fold(lang, p) in folded for p in w.split("-"))})
        if hit:
            problems.append(f"number words {', '.join(hit)}: remove them (the value is the "
                            "only number in the sentence)")
    banned = _class_words_used(carrier, bare, lang, cls)
    if banned:
        problems.append(f"words a {cls} grader reads: {', '.join(banned)}: remove them, the "
                        "value brings its own")
    if not problems and not cjk:
        read = _read_as_number(lang, bare)
        if read:
            problems.append(f"the grader reads {', '.join(repr(r) for r in read)} as a number: "
                            "rephrase those words")
    if problems:
        return problems
    rng = random.Random(f"probe|{lang}|{cls}|{carrier}")
    for _ in range(N_PROBES):
        value, written = I.draw_value(rng, cls, lang)
        wrong = I.corrupt(lang, cls, value, rng)
        for kind, text, want in (
                ("written value", I.written_form(lang, cls, value), True),
                ("spoken reading", I.spoken(lang, cls, value), True),
                ("wrong written value", I.written_form(lang, cls, wrong), False),
                ("wrong spoken reading", I.spoken(lang, cls, wrong), False)):
            got = _probe(lang, cls, carrier, value, fill(carrier, text), want)
            if got is None:
                continue
            if want:
                problems.append(f"hides a correct {kind}: {fill(carrier, text)!r} -> {got}. "
                                "Reword the words around {} so nothing joins or splits the "
                                "value")
            else:
                problems.append(f"passes a {kind} (gold {written!r}): {fill(carrier, text)!r} "
                                f"-> {got}. The sentence supplies part of the value; remove "
                                "words that sound like numbers or class words")
            return problems
    return problems


def _class_words_used(carrier, bare, lang, cls):
    if lang in CJK_CLASS_WORDS:
        words = CJK_CLASS_WORDS[lang].get(cls, ())
        if lang == "ko":
            eojeol = _ko_eojeol(bare)
            return sorted({w for w in words for e in eojeol if _ko_has_word(e, w)})
        i = carrier.index("{}")
        near = carrier[max(0, i - CJK_SLOT_WINDOW):i] + " " + carrier[i + 2:i + 2 + CJK_SLOT_WINDOW]
        return sorted({w for w in words if (len(w) > 1 and w in bare) or (len(w) == 1 and w in near)})
    rx = V.class_regex(lang, cls) if lang != "en" else _EN_CLASS_RE.get(cls)
    if rx is None:
        return []
    return sorted({m.group() for m in rx.finditer(V.fold(lang, bare))})


_EN_STREET = [re.escape(V.fold("en", s)) for s in I.STREET_TYPES["en"] + I.STREETS["en"]]
_EN_CLASS_RE = {cls: re.compile(r"(?<![^\W\d_])(?:" + "|".join(p) + r")(?![^\W\d_]|['’])") for cls, p in {
    "money": ["dollars?", "cents?", "bucks?", "euros?", "pounds?", "pence", "penny", "yen",
              "usd", "eur"],
    "date": [m.casefold() for m in I.MONTHS["en"]] + ["jan", "feb", "mar", "apr", "jun", "jul",
                                                        "aug", "sep", "sept", "oct", "nov", "dec"],
    "time": ["a\\.?m\\.?", "p\\.?m\\.?", "o'clock", "noon", "midnight", "hours?", "minutes?"],
    "percent": ["percent", "per cent", "percentage"],
    "measure": list(V.UNIT_PATTERNS["en"].values()),
    "address": _EN_STREET}.items()}


def dedupe_key(carrier):
    """Same words, case and punctuation aside."""
    return re.sub(r"[\W_\d]", "", unicodedata.normalize("NFKC", carrier).casefold()) + \
        "{}" * carrier.count("{}")


# --- files -----------------------------------------------------------------------------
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


def check_file(path, lang, cls):
    """`(passed, failed)`: `passed` [(lineno, record)], `failed` [(lineno, carrier,
    reasons)]. A carrier repeating an earlier line of the file fails as a duplicate."""
    passed, failed, seen = [], [], {}
    for lineno, rec in read_jsonl(path):
        if "_error" in rec or not isinstance(rec.get("carrier"), str):
            failed.append((lineno, str(rec)[:80], [rec.get("_error", "no 'carrier' string")]))
            continue
        c = rec["carrier"].strip()
        reasons = []
        for field, want in (("lang", lang), ("class", cls)):
            if rec.get(field, want) != want:
                reasons.append(f"record {field} {rec[field]!r}, checked as {want!r}")
        reasons = reasons or check_carrier(c, lang, cls)
        key = dedupe_key(c)
        if not reasons and key in seen:
            reasons = [f"duplicate of line {seen[key]}: write a different sentence"]
        if reasons:
            failed.append((lineno, c, reasons))
        else:
            seen[key] = lineno
            passed.append((lineno, {**rec, "carrier": c}))
    return passed, failed


def freeze(drafts_dir, out_path, lang):
    """Admit every draft carrier of `lang` into one file, deduplicated within each class.

    Drafts are `<class>_<k>.jsonl`, one per author batch; files are read in sorted
    order and a carrier repeating one admitted earlier in its class (same letters,
    case and punctuation aside) is dropped. Records are `{lang, class, carrier,
    domain, author}`, `author` the batch (`<class>_<k>`) unless the draft names
    one. Returns `{class: n admitted}`."""
    counts, out = collections.Counter(), []
    seen = {c: set() for c in I.CLASSES}
    for path in sorted(glob.glob(os.path.join(drafts_dir, "*.jsonl"))):
        batch = os.path.basename(path)[:-len(".jsonl")]
        cls = batch.rsplit("_", 1)[0]
        if cls not in I.CLASSES:
            raise SystemExit(f"error: {path}: no nsw class {cls!r}")
        passed, _ = check_file(path, lang, cls)
        for _, rec in passed:
            key = dedupe_key(rec["carrier"])
            if key in seen[cls]:
                continue
            seen[cls].add(key)
            out.append({"lang": lang, "class": cls, "carrier": rec["carrier"],
                        "domain": rec.get("domain", ""), "author": rec.get("author") or batch})
            counts[cls] += 1
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return dict(counts)


def carriers_path(lang, root=ASSETS):
    return Path(root) / f"carriers_{lang}.jsonl"


def load_carriers(lang, path=None):
    """`{class: [record]}` from `assets/nsw/carriers_<lang>.jsonl`, in file order."""
    out = {c: [] for c in I.CLASSES}
    for _, rec in read_jsonl(path or carriers_path(lang)):
        out[rec["class"]].append(rec)
    return out


def sample(per_cell, out_path, root=ASSETS):
    """A review sheet: `per_cell` frozen carriers per (lang, class), each shown with
    a drawn value written and spoken. Returns the number of rows written."""
    rows = []
    for lang in I.LANGS:
        path = carriers_path(lang, root)
        if not path.is_file():
            continue
        cells = load_carriers(lang, path)
        for cls in I.CLASSES:
            rng = random.Random(f"review|{lang}|{cls}")
            recs = cells[cls]
            for rec in rng.sample(recs, min(per_cell, len(recs))):
                value, written = I.draw_value(rng, cls, lang)
                rows.append({**rec, "value": value,
                             "example_written": fill(rec["carrier"], written),
                             "example_spoken": fill(rec["carrier"], I.spoken(lang, cls, value))})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate one draft file")
    c.add_argument("path")
    c.add_argument("--lang", required=True, choices=I.LANGS)
    c.add_argument("--class", dest="cls", required=True, choices=I.CLASSES)
    c.add_argument("--show", type=int, default=40, help="failures to print")
    fz = sub.add_parser("freeze", help="admit every draft of a language into one file")
    fz.add_argument("drafts_dir")
    fz.add_argument("out")
    fz.add_argument("--lang", required=True, choices=I.LANGS)
    sm = sub.add_parser("sample", help="write a review sheet of frozen carriers")
    sm.add_argument("--per-cell", type=int, default=5)
    sm.add_argument("--out", default=str(ASSETS / "review_sheet.jsonl"))
    sm.add_argument("--root", default=str(ASSETS))
    args = ap.parse_args(argv)
    if args.cmd == "check":
        passed, failed = check_file(args.path, args.lang, args.cls)
        for lineno, carrier, reasons in failed[:args.show]:
            print(f"line {lineno}: {carrier}\n    -> {'; '.join(reasons)}")
        if len(failed) > args.show:
            print(f"... and {len(failed) - args.show} more failures")
        print(f"PASS {len(passed)} / {len(passed) + len(failed)}")
        return 0 if not failed else 1
    if args.cmd == "freeze":
        counts = freeze(args.drafts_dir, args.out, args.lang)
        for cls in I.CLASSES:
            print(f"{cls:<11}{counts.get(cls, 0):>6}")
        print(f"-> {args.out}")
        return 0
    n = sample(args.per_cell, args.out, args.root)
    print(f"{n} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
