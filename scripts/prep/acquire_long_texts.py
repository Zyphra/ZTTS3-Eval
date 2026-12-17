#!/usr/bin/env python3
"""Acquire the public-domain texts behind the multilingual `longform` and `oration` sets.

Output (read by `scripts/prep/build_eval_sets.py: vendor_docs`):

    vendor/long_texts/<family>/<lang>/docs.jsonl   one document per line, registry order:
        {"doc_id", "title", "author", "author_died", "genre", "source_url", "paragraphs"}
    vendor/long_texts/provenance.json              sources (sha256), per-document sizes,
                                                   the cleaning rules
    vendor/long_texts/_raw/                        every HTTP response verbatim, keyed by
                                                   sha1(url), plus `index.json`

`oration` texts are spoken genres only (speeches, sermons, lectures, funeral orations);
`longform` texts are prose. Every source's author died before 1955 and the texts are
public domain (Project Gutenberg, Aozora Bunko, Wikisource).

Reproducibility: the raw cache is consulted first, so a rerun never refetches;
`--from-cache` forbids the network entirely and rebuilds the same files byte for byte.

CLI:
    python scripts/prep/acquire_long_texts.py                      # fetch (network) + build
    python scripts/prep/acquire_long_texts.py --from-cache
    python scripts/prep/acquire_long_texts.py --family oration --lang de
"""
import argparse
import hashlib
import html as htmllib
import io
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.longform_harness import SENTENCE_FINAL  # noqa: E402

OUT_DIR = REPO / "vendor" / "long_texts"
RAW = OUT_DIR / "_raw"
RAW_INDEX = RAW / "index.json"
PROVENANCE = OUT_DIR / "provenance.json"

ACQUISITION_VERSION = "long-texts-v1"
USER_AGENT = "ZTTS3-Eval long-text acquisition (scripts/prep/acquire_long_texts.py)"
MIN_INTERVAL_S = 1.0
MAX_ATTEMPTS = 6

#: Same mapping as `build_eval_sets.UNIT_SEP`; duplicated so this script does not
#: import the builder's numpy/scipy/soundfile dependencies.
JOIN = {"zh": "", "ja": ""}

CLEANING = [
    "1. collapse whitespace, NFC-normalize",
    "2. drop the paragraph if empty, a footnote body (^\\[(?:\\d+|Footnote)) or matching a "
    "registry `drop` regex",
    "3. remove \\[\\d+\\] and \\[(?:Illustration|Footnote)[^\\]]*\\]",
    "4. gutenberg only: remove `_`; remove `#`; =x= -> x; `--` -> em dash",
    "5. remove every registry `strip` regex, then apply every registry `sub` "
    "(regex, replacement) pair",
    "6. ru only: remove U+0301 (stress accent)",
    "7. collapse whitespace again",
    "8. drop the paragraph if empty, all-caps, or without any sentence-final mark",
    "9. en only: lowercase every word of two or more capitals that is not a Roman numeral "
    "(a drop cap or emphasis: `WHEN going`, `it DREW`), capitalized at a sentence start",
    "10. keep the paragraphs from the first one starting with `start` up to the first one "
    "ending with `end` (registry); zh converted to Simplified with zhconv zh-cn",
]

WS_API = ("https://{lang}.wikisource.org/w/api.php?action=parse&format=json&formatversion=2"
          "&prop=text&disablelimitreport=1")
PG_URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"


# --------------------------------------------------------------------------
# Registry: scripts/prep/long_texts_sources/ (one module per family and language)
# --------------------------------------------------------------------------
from scripts.prep.long_texts_sources import SOURCES  # noqa: E402


def source_url(fetch):
    if fetch["kind"] == "gutenberg":
        return PG_URL.format(id=fetch["id"])
    if fetch["kind"] == "aozora":
        return fetch["url"]
    q = {"page": fetch["page"]} if "page" in fetch else {"pageid": fetch["pageid"]}
    return (WS_API.format(lang=fetch["lang"]) + "&"
            + urllib.parse.urlencode(q, quote_via=urllib.parse.quote))


# --------------------------------------------------------------------------
# HTTP + raw cache
# --------------------------------------------------------------------------
_last_request = [0.0]


def _http(url):
    """GET `url`; at least `MIN_INTERVAL_S` after every request; 429/503 back off."""
    for attempt in range(MAX_ATTEMPTS):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == MAX_ATTEMPTS - 1:
                raise
            retry = e.headers.get("Retry-After") if e.headers else None
            wait = max(5, int(retry) if retry and retry.isdigit() else 10)
            print(f"[acquire] HTTP {e.code}, sleeping {wait}s: {url}", file=sys.stderr)
            time.sleep(wait)
        finally:
            time.sleep(MIN_INTERVAL_S)


def _load_index():
    return json.loads(RAW_INDEX.read_text("utf-8")) if RAW_INDEX.exists() else {}


def fetch(url, from_cache=False):
    """Bytes of `url`, from `_raw/` when cached, else fetched and cached."""
    index = _load_index()
    if url in index and (RAW / index[url]["file"]).exists():
        return (RAW / index[url]["file"]).read_bytes()
    if from_cache:
        raise SystemExit(f"[acquire] --from-cache: not in {RAW}: {url}")
    data = _http(url)
    name = hashlib.sha1(url.encode("utf-8")).hexdigest() + ".bin"
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / name).write_bytes(data)
    index[url] = {"file": name, "sha256": hashlib.sha256(data).hexdigest(),
                  "bytes": len(data), "fetched_at": time.strftime("%Y-%m-%d")}
    RAW_INDEX.write_text(json.dumps(index, ensure_ascii=False, indent=1, sort_keys=True),
                         "utf-8")
    return data


# --------------------------------------------------------------------------
# Paragraph extraction (pure)
# --------------------------------------------------------------------------
_PG_START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*")
_PG_END = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK")


def paragraphs_gutenberg(data, lang):
    """Paragraphs of a Project Gutenberg plain-text file, hard wraps joined."""
    text = data.decode("utf-8-sig") if isinstance(data, (bytes, bytearray)) else data
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    start, end = _PG_START.search(text), _PG_END.search(text)
    body = text[start.end() if start else 0: end.start() if end else len(text)]
    sep = JOIN.get(lang, " ")
    out = []
    for block in re.split(r"\n\s*\n", body):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if lines:
            out.append(sep.join(lines))
    return out


def paragraphs_aozora(zip_bytes):
    """Paragraphs of an Aozora Bunko ruby-annotated text zip (cp932)."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".txt"))
        text = z.read(name).decode("cp932")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    parts = re.split(r"\n-{20,}\n", text)
    body = parts[2] if len(parts) >= 3 else text
    body = body.split("\n底本：")[0]
    body = re.sub(r"《[^》]*》|｜|［＃[^］]*］", "", body)
    return [ln.strip(" \t\u3000") for ln in body.split("\n")]


_SKIP_CLASSES = frozenset(
    "reference mw-editsection pagenum ws-pagenum noprint mw-cite-backlink ws-noexport "
    "ws-header headertemplate reflist references mw-references-wrap licenseContainer "
    "licenseBanner".split())
_SKIP_TAGS = frozenset(("sup", "table", "style", "script"))
_VOID = frozenset("br img hr meta link input wbr area base col source".split())


class _ParagraphParser(HTMLParser):
    """Text of every `<p>` and `<dd>` outside skipped subtrees.

    `HTMLParser` reports `<br />` as start + end tag; the end tag would close the
    enclosing `<p>` early and lose most of the text (seen on es.wikisource pageid
    49215), so void elements are never pushed and their end tags are ignored.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.paragraphs, self._buf = [], []
        self._stack = []          # (tag, skips, collects)
        self._skip = self._collect = 0

    def handle_starttag(self, tag, attrs):
        if tag in _VOID:
            if tag == "br" and self._collect and not self._skip:
                self._buf.append(" ")
            return
        classes = set(dict(attrs).get("class", "").split())
        skips = tag in _SKIP_TAGS or bool(classes & _SKIP_CLASSES)
        collects = tag in ("p", "dd")
        self._stack.append((tag, skips, collects))
        self._skip += skips
        self._collect += collects

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag in _VOID or not any(s[0] == tag for s in self._stack):
            return
        while self._stack:
            t, skips, collects = self._stack.pop()
            self._skip -= skips
            self._collect -= collects
            if collects and not self._collect:
                text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
                self._buf = []
                if text:
                    self.paragraphs.append(text)
            if t == tag:
                break

    def handle_data(self, data):
        if self._collect and not self._skip:
            self._buf.append(data)


def paragraphs_wikisource_html(html):
    """Paragraphs of a Wikisource `action=parse` HTML fragment."""
    parser = _ParagraphParser()
    parser.feed(html)
    parser.close()
    return parser.paragraphs


def wikisource_html(data):
    return json.loads(data.decode("utf-8"))["parse"]["text"]


def raw_paragraphs(src, data):
    kind = src["fetch"]["kind"]
    if kind == "gutenberg":
        return paragraphs_gutenberg(data, src["lang"])
    if kind == "aozora":
        return paragraphs_aozora(data)
    return paragraphs_wikisource_html(wikisource_html(data))


# --------------------------------------------------------------------------
# Cleaning + span selection (pure)
# --------------------------------------------------------------------------
_FOOTNOTE_BODY = re.compile(r"^\[(?:\d+|Footnote)")
_MARKER = re.compile(r"\[\d+\]|\[(?:Illustration|Footnote)[^\]]*\]")
#: A word printed in capitals (drop cap, emphasis); a TTS system may spell it out.
_CAPS_WORD = re.compile(r"\b[A-Z][A-Z'’]*[A-Z]\b")
_ROMAN = re.compile(r"M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})")
#: What may stand between a sentence end and the first word of the next sentence.
_SENTENCE_START = re.compile(r"(?:^|[.!?…][\"'”’)\]]*\s+)[\"'“‘(\[—–]*$")


def _collapse(text):
    return re.sub(r"\s+", " ", text).strip()


def lower_caps(text):
    """CLEANING rule 9: `WHEN going` -> `When going`, `it DREW` -> `it drew`, `I'M` -> `I'm`,
    `Henry VIII` kept."""
    def repl(m):
        word = m.group()
        if _ROMAN.fullmatch(word):
            return word
        word = word.lower()
        if word[:2] in ("i'", "i’") or _SENTENCE_START.search(text, 0, m.start()):
            word = word[0].upper() + word[1:]
        return word
    return _CAPS_WORD.sub(repl, text)


def clean_paragraphs(paras, src):
    """Apply the CLEANING rules 1-9 to each paragraph; `src` supplies the regexes."""
    drop = [re.compile(r) for r in src.get("drop") or ()]
    strip = [re.compile(r) for r in src.get("strip") or ()]
    subs = [(re.compile(r), repl) for r, repl in src.get("sub") or ()]
    gutenberg = src["fetch"]["kind"] == "gutenberg"
    out = []
    for p in paras:
        p = unicodedata.normalize("NFC", _collapse(p))
        if not p or _FOOTNOTE_BODY.match(p) or any(r.search(p) for r in drop):
            continue
        p = _MARKER.sub("", p)
        if gutenberg:
            p = p.replace("_", "").replace("#", "")
            p = re.sub(r"=([^=]+)=", r"\1", p).replace("--", "—")
        for r in strip:
            p = r.sub("", p)
        for pattern, repl in subs:
            p = pattern.sub(repl, p)
        if src["lang"] == "ru":
            p = p.replace("\u0301", "")
        p = _collapse(p)
        if not p or p.isupper() or not any(c in SENTENCE_FINAL for c in p):
            continue
        if src["lang"] == "en":
            p = lower_caps(p)
        out.append(p)
    return out


def select_span(paras, start, end, offset=0, doc_id=""):
    """`(lo, hi)` inclusive paragraph indices of a document inside `paras`."""
    lo = offset
    if start is not None:
        lo = next((i for i in range(offset, len(paras)) if paras[i].startswith(start)), None)
    hi = None
    if lo is not None:
        hi = len(paras) - 1 if end is None else next(
            (i for i in range(lo, len(paras)) if paras[i].endswith(end)), None)
    if lo is None or hi is None or lo >= len(paras):
        raise SystemExit(f"[acquire] {doc_id}: start/end not found: {start!r} / {end!r}")
    return lo, hi


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------
def build_docs(family, lang, from_cache):
    """`[doc dict]` for one (family, lang), registry order."""
    raw_by_url, offsets, docs = {}, {}, []
    for src in (s for s in SOURCES if s["family"] == family and s["lang"] == lang):
        url = source_url(src["fetch"])
        if url not in raw_by_url:
            raw_by_url[url] = raw_paragraphs(src, fetch(url, from_cache))
        paras = clean_paragraphs(raw_by_url[url], src)
        lo, hi = select_span(paras, src["start"], src["end"], offsets.get(url, 0),
                             src["doc_id"])
        offsets[url] = hi + 1
        body = paras[lo:hi + 1]
        if lang == "zh":
            import zhconv
            body = [zhconv.convert(p, "zh-cn") for p in body]
        docs.append({"doc_id": src["doc_id"], "title": src["title"],
                     "author": src["author"], "author_died": src["author_died"],
                     "genre": src["genre"], "source_url": url, "paragraphs": body})
    return docs


def write_docs(family, lang, docs):
    path = OUT_DIR / family / lang / "docs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs), "utf-8")


def write_provenance():
    """Provenance of every docs.jsonl on disk, in registry order."""
    index = _load_index()
    on_disk = {}
    for s in SOURCES:
        path = OUT_DIR / s["family"] / s["lang"] / "docs.jsonl"
        if (s["family"], s["lang"]) not in on_disk and path.exists():
            on_disk[(s["family"], s["lang"])] = {
                json.loads(ln)["doc_id"]: json.loads(ln)
                for ln in path.read_text("utf-8").splitlines() if ln.strip()}
    docs, sources = [], {}
    for s in SOURCES:
        d = on_disk.get((s["family"], s["lang"]), {}).get(s["doc_id"])
        if d is None:
            continue
        docs.append({"doc_id": d["doc_id"], "family": s["family"], "lang": s["lang"],
                     "n_paragraphs": len(d["paragraphs"]),
                     "n_chars": sum(len(p) for p in d["paragraphs"])})
        sources.setdefault(d["source_url"], index[d["source_url"]])
    fetched = sorted(e["fetched_at"] for e in sources.values())
    prov = {"acquisition_version": ACQUISITION_VERSION,
            "fetched_on": fetched[0] if fetched else None,
            "user_agent": USER_AGENT,
            "sources": [{"url": u, "sha256": e["sha256"], "bytes": e["bytes"]}
                        for u, e in sources.items()],
            "docs": docs, "cleaning": CLEANING}
    PROVENANCE.write_text(json.dumps(prov, ensure_ascii=False, indent=1) + "\n", "utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from-cache", action="store_true", help="never touch the network")
    ap.add_argument("--family", choices=("longform", "oration"))
    ap.add_argument("--lang")
    a = ap.parse_args()
    groups = []
    for s in SOURCES:
        key = (s["family"], s["lang"])
        if key not in groups and a.family in (None, s["family"]) and a.lang in (None, s["lang"]):
            groups.append(key)
    if not groups:
        raise SystemExit("[acquire] nothing matches --family/--lang")
    for family, lang in groups:
        docs = build_docs(family, lang, a.from_cache)
        write_docs(family, lang, docs)
        print(f"[acquire] {family}/{lang}: {len(docs)} docs, "
              f"{sum(len(p) for d in docs for p in d['paragraphs'])} chars")
    write_provenance()


if __name__ == "__main__":
    main()
