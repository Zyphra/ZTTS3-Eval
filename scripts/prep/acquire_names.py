#!/usr/bin/env python3
"""Build the names inventory (`vendor/names/names_inventory_v1.jsonl`) for the `names` family.

Two sources, both open:
  * Wikidata (CC0) -- notable humans (`wdt:P31 wd:Q5`) with a country of citizenship
    (P27) AND a "name in native language" (P1559) in that country's language. P1559 is
    the origin signal: a person only counts for an origin when their own name is
    recorded in that origin's language, which keeps e.g. a naturalised citizen with an
    English-language name out of the wrong stratum. Notability = sitelink count.
  * GeoNames `cities15000` (CC-BY 4.0) -- places, stratified by GeoNames country code,
    ranked by population, populated-place feature codes only (no PPLX city districts).
    Each kept place is matched to a Wikidata item -- via its GeoNames ID (P1566), else by
    looking the GeoNames name up as a label within PLACE_MAX_KM of the GeoNames point --
    that is a human settlement or municipality (P31/P279* Q486972 | Q15284), has an en
    or mul label equal to the GeoNames name (case/diacritics folded) and
    >= PLACE_MIN_SITELINKS sitelinks (best known such item wins). That item supplies
    the English label (the written form the TTS reads), the native-script label and any
    IPA. "English label" = the `en`
    label, else the `mul` (default for all languages) label Wikidata now uses instead of
    identical per-language labels.

Origin convention (ONE, applied to persons and places alike): `origin` is the ISO 3166-1
alpha-2 country code, `origin_kind` is always "country". For persons it is the
citizenship country whose language matched P1559; for places the GeoNames country code.

Pronunciation gold is only what Wikidata states: P898 (IPA transcription) on the entity
itself, or -- for persons -- on the given-name (P735) and family-name (P734) items when
the person has exactly one of each and the English label is exactly those two English
labels in either order (the parts are joined in label order). A P898 value is chosen in
the order: qualifier language (P407 -> P424) = one of the origin's languages, then
English, then the single distinct untagged value; a value tagged with any other language
is never used; otherwise null. An entity's own value with more words than the written
form (a full legal name) is discarded. Enclosing /.../ or [...] delimiters are stripped.
Nothing is ever transcribed by us.

Exclusions (written form): digits or brackets, > 4 whitespace tokens, or identical
(case-insensitive) to a common English word, where "common English word" = a lower-case
base entry of the Hunspell en_US dictionary that is also in the Google 20k frequency
list (both cached under `_raw/`).

Reproducibility: every HTTP response is cached verbatim under `vendor/names/_raw/`;
`--from-cache` rebuilds the inventory and provenance byte-identically without network.
Fetch date and endpoint are pinned in `_raw/fetch_meta.json` and copied into
`vendor/names/provenance.json` together with the query texts and per-origin counts.

CLI:
    python scripts/prep/acquire_names.py            # fetch (network) + build
    python scripts/prep/acquire_names.py --from-cache
"""
import argparse
import csv
import datetime
import gzip
import io
import json
import math
import re
import sys
import time
import unicodedata
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT_DIR = REPO / "vendor" / "names"
RAW = OUT_DIR / "_raw"
INVENTORY = OUT_DIR / "names_inventory_v1.jsonl"
PROVENANCE = OUT_DIR / "provenance.json"

WDQS = "https://query.wikidata.org/sparql"
GEONAMES_URL = "https://download.geonames.org/export/dump/cities15000.zip"
GOOGLE20K_URL = "https://raw.githubusercontent.com/first20hours/google-10000-english/master/20k.txt"
HUNSPELL_URL = "https://raw.githubusercontent.com/LibreOffice/dictionaries/master/en/en_US.dic"
USER_AGENT = ("ZTTS3-Eval-names-inventory/1.0 "
              "(TTS pronunciation benchmark; https://www.wikidata.org/wiki/Wikidata:Data_access) "
              "python-requests")

#: (ISO 3166-1 alpha-2, Wikidata citizenship items, Wikimedia language codes of the origin).
#: One country per language, so the origins are distinct naming traditions. DK and NL list
#: the kingdom item too, because Wikidata records most of their citizens' P27 there.
ORIGINS = [
    ("FR", ["Q142"], ["fr"]), ("DE", ["Q183"], ["de"]), ("ES", ["Q29"], ["es"]),
    ("IT", ["Q38"], ["it"]), ("PT", ["Q45"], ["pt"]), ("NL", ["Q55", "Q29999"], ["nl"]),
    ("PL", ["Q36"], ["pl"]), ("CZ", ["Q213"], ["cs"]), ("SK", ["Q214"], ["sk"]),
    ("HU", ["Q28"], ["hu"]), ("FI", ["Q33"], ["fi"]), ("SE", ["Q34"], ["sv"]),
    ("NO", ["Q20"], ["nb", "nn", "no"]), ("DK", ["Q35", "Q756617"], ["da"]),
    ("IS", ["Q189"], ["is"]), ("EE", ["Q191"], ["et"]), ("LV", ["Q211"], ["lv"]),
    ("LT", ["Q37"], ["lt"]), ("IE", ["Q27"], ["ga"]), ("GR", ["Q41"], ["el"]),
    ("AL", ["Q222"], ["sq"]), ("RO", ["Q218"], ["ro"]), ("BG", ["Q219"], ["bg"]),
    ("RS", ["Q403"], ["sr", "sr-ec", "sr-el"]), ("HR", ["Q224"], ["hr"]),
    ("SI", ["Q215"], ["sl"]), ("MK", ["Q221"], ["mk"]), ("RU", ["Q159"], ["ru"]),
    ("UA", ["Q212"], ["uk"]), ("BY", ["Q184"], ["be", "be-tarask"]),
    ("GE", ["Q230"], ["ka"]), ("AM", ["Q399"], ["hy"]), ("AZ", ["Q227"], ["az"]),
    ("TR", ["Q43"], ["tr"]), ("KZ", ["Q232"], ["kk"]), ("UZ", ["Q265"], ["uz"]),
    ("MN", ["Q711"], ["mn"]), ("IL", ["Q801"], ["he"]), ("EG", ["Q79"], ["ar", "arz"]),
    ("IR", ["Q794"], ["fa"]), ("PK", ["Q843"], ["ur"]),
    ("IN", ["Q668"], ["hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "pa", "or"]),
    ("BD", ["Q902"], ["bn"]), ("NP", ["Q837"], ["ne"]), ("LK", ["Q854"], ["si", "ta"]),
    ("MM", ["Q836"], ["my"]), ("TH", ["Q869"], ["th"]), ("KH", ["Q424"], ["km"]),
    ("VN", ["Q881"], ["vi"]), ("MY", ["Q833"], ["ms"]), ("ID", ["Q252"], ["id", "jv", "su"]),
    ("PH", ["Q928"], ["tl", "fil"]), ("CN", ["Q148"], ["zh", "zh-hans", "zh-cn"]),
    ("JP", ["Q17"], ["ja"]), ("KR", ["Q884"], ["ko"]), ("ET", ["Q115"], ["am"]),
    ("KE", ["Q114"], ["sw", "ki", "luo"]), ("NG", ["Q1033"], ["yo", "ig", "ha"]),
    ("ZA", ["Q258"], ["zu", "xh", "af", "st", "tn"]),
]

#: Label languages accepted as the English written form, in preference order. Since 2024
#: Wikidata moves language-neutral names to the "mul" (default for all languages) label
#: and drops the identical "en" label, so "en"-only would silently lose many items.
EN_LABEL_LANGS = ["en", "mul"]

PERSON_SITELINK_FLOOR = 5      # notability floor (sitelinks)
PERSON_CANDIDATES = 500        # per-origin query LIMIT in rows (ordered by sitelinks;
                               # a person can span several rows: en+mul label, natives)
PERSON_KEEP = 80               # persons kept per origin after filtering
PLACE_CANDIDATES = 100         # per-country GeoNames candidates (by population)
PLACE_MIN_SITELINKS = 3        # linked item must be a real city article, not a stub
PLACE_MAX_KM = 25              # label-lookup fallback: item must lie this close to GeoNames point
PLACE_KEEP = 30                # places kept per origin after filtering
PLACE_BATCH = 200              # GeoNames ids per Wikidata VALUES query
FALLBACK_BATCH = 50            # GeoNames records per label-lookup fallback query
#: GeoNames feature codes kept: populated places and seats. Excluded: PPLX (section of a
#: populated place, i.e. city districts), PPLH/PPLQ/PPLW/PPLCH (historical/abandoned/destroyed).
PLACE_FEATURES = {"PPL", "PPLA", "PPLA2", "PPLA3", "PPLA4", "PPLA5", "PPLC", "PPLG",
                  "PPLS", "PPLF", "PPLL", "PPLR"}
DETAIL_BATCH = 50              # person QIDs per Wikidata VALUES query

PERSON_QUERY = """SELECT ?p ?native ?en ?sl WHERE {{
  VALUES ?c {{ {countries} }}
  ?p wdt:P27 ?c ; wdt:P1559 ?native ; wikibase:sitelinks ?sl .
  FILTER(LANG(?native) IN ({langs}))
  ?p wdt:P31 wd:Q5 .
  FILTER(?sl >= {floor})
  ?p rdfs:label ?en . FILTER(LANG(?en) IN ("en", "mul"))
}} ORDER BY DESC(?sl) ?p LIMIT {limit}"""

#: One row per (person, role, item, IPA statement). role = self | given | family.
PERSON_DETAIL_QUERY = """SELECT ?p ?role ?item ?itemEn ?ipa ?ipaLang WHERE {{
  VALUES ?p {{ {values} }}
  {{
    ?p p:P898 ?st . ?st ps:P898 ?ipa ; wikibase:rank ?rk .
    FILTER(?rk != wikibase:DeprecatedRank)
    OPTIONAL {{ ?st pq:P407 ?l . ?l wdt:P424 ?ipaLang . }}
    BIND("self" AS ?role)
  }} UNION {{
    ?p wdt:P735 ?item .
    OPTIONAL {{ ?item rdfs:label ?itemEn . FILTER(LANG(?itemEn) IN ("en", "mul")) }}
    OPTIONAL {{
      ?item p:P898 ?st . ?st ps:P898 ?ipa ; wikibase:rank ?rk .
      FILTER(?rk != wikibase:DeprecatedRank)
      OPTIONAL {{ ?st pq:P407 ?l . ?l wdt:P424 ?ipaLang . }}
    }}
    BIND("given" AS ?role)
  }} UNION {{
    ?p wdt:P734 ?item .
    OPTIONAL {{ ?item rdfs:label ?itemEn . FILTER(LANG(?itemEn) IN ("en", "mul")) }}
    OPTIONAL {{
      ?item p:P898 ?st . ?st ps:P898 ?ipa ; wikibase:rank ?rk .
      FILTER(?rk != wikibase:DeprecatedRank)
      OPTIONAL {{ ?st pq:P407 ?l . ?l wdt:P424 ?ipaLang . }}
    }}
    BIND("family" AS ?role)
  }}
}}"""

PLACE_QUERY = """SELECT ?gn ?item ?sl ?settle ?en ?nat ?natLang ?ipa ?ipaLang WHERE {{
  VALUES ?gn {{ {values} }}
  ?item wdt:P1566 ?gn ; wikibase:sitelinks ?sl .
  BIND(EXISTS {{ VALUES ?cls {{ wd:Q486972 wd:Q15284 }} ?item wdt:P31/wdt:P279* ?cls . }} AS ?settle)
  OPTIONAL {{ ?item rdfs:label ?en . FILTER(LANG(?en) IN ("en", "mul")) }}
  OPTIONAL {{ ?item rdfs:label ?nat . FILTER(LANG(?nat) IN ({langs})) BIND(LANG(?nat) AS ?natLang) }}
  OPTIONAL {{
    ?item p:P898 ?st . ?st ps:P898 ?ipa ; wikibase:rank ?rk .
    FILTER(?rk != wikibase:DeprecatedRank)
    OPTIONAL {{ ?st pq:P407 ?l . ?l wdt:P424 ?ipaLang . }}
  }}
}}"""

#: Fallback for GeoNames records without a usable P1566 link: the GeoNames name as an en/mul label.
PLACE_LABEL_QUERY = """SELECT ?gn ?item ?sl ?settle ?coord ?en ?nat ?natLang ?ipa ?ipaLang WHERE {{
  VALUES (?gn ?label) {{ {values} }}
  ?item rdfs:label ?label ; wdt:P625 ?coord ; wikibase:sitelinks ?sl .
  BIND(EXISTS {{ VALUES ?cls {{ wd:Q486972 wd:Q15284 }} ?item wdt:P31/wdt:P279* ?cls . }} AS ?settle)
  FILTER(?sl >= {min_sl})
  OPTIONAL {{ ?item rdfs:label ?en . FILTER(LANG(?en) IN ("en", "mul")) }}
  OPTIONAL {{ ?item rdfs:label ?nat . FILTER(LANG(?nat) IN ({langs})) BIND(LANG(?nat) AS ?natLang) }}
  OPTIONAL {{
    ?item p:P898 ?st . ?st ps:P898 ?ipa ; wikibase:rank ?rk .
    FILTER(?rk != wikibase:DeprecatedRank)
    OPTIONAL {{ ?st pq:P407 ?l . ?l wdt:P424 ?ipaLang . }}
  }}
}}"""

BAD_CHARS = re.compile(r"[0-9()\[\]{}<>]")
IPA_DELIMS = re.compile(r"^\s*[/\[](.*)[/\]]\s*$")
POINT = re.compile(r"^Point\(([-0-9.eE]+) ([-0-9.eE]+)\)$")


# --------------------------------------------------------------------------- fetching

class Fetcher:
    """Cache-first HTTP: in --from-cache mode a missing cache file is a hard error."""

    def __init__(self, from_cache):
        self.from_cache = from_cache
        self.session = None
        if not from_cache:
            import requests
            self.session = requests.Session()
            self.session.headers["User-Agent"] = USER_AGENT

    def _get(self, url, params=None, accept=None, is_json=False, post=False):
        import requests
        headers = {"Accept": accept} if accept else {}
        delay = 5.0
        for attempt in range(6):
            try:
                if post:  # WDQS accepts form-encoded POST; long VALUES lists exceed URI limits
                    r = self.session.post(url, data=params, headers=headers, timeout=180)
                else:
                    r = self.session.get(url, params=params, headers=headers, timeout=180)
            except requests.RequestException as e:
                err = repr(e)
            else:
                if r.status_code == 200:
                    time.sleep(1.0)  # stay well under WDQS per-client limits
                    if not is_json:
                        return r.content
                    try:  # WDQS can time out mid-stream behind a 200: never cache that
                        json.loads(r.content)
                        return r.content
                    except ValueError as e:
                        err = f"truncated JSON ({e})"
                else:
                    err = f"HTTP {r.status_code}"
                    if r.status_code in (429, 503) and r.headers.get("Retry-After", "").isdigit():
                        delay = max(delay, float(r.headers["Retry-After"]))
                    elif r.status_code not in (429, 500, 502, 503, 504):
                        raise RuntimeError(f"{url}: {err}: {r.text[:500]}")
            print(f"  retry {attempt + 1} after {err}; sleeping {delay:.0f}s", file=sys.stderr)
            time.sleep(delay)
            delay *= 2
        raise RuntimeError(f"{url}: giving up after retries")

    def file(self, name, url):
        path = RAW / name
        if not path.exists():
            if self.from_cache:
                sys.exit(f"--from-cache: missing {path}")
            print(f"download {url}", file=sys.stderr)
            path.write_bytes(self._get(url))
        return path.read_bytes()

    def sparql(self, name, query):
        """Cached SPARQL, response body stored verbatim as `<name>.json.gz`.

        `<name>.rq` pins the query text so a stale cache is never reused.
        """
        path, rq = RAW / f"{name}.json.gz", RAW / f"{name}.rq"
        fresh = path.exists() and rq.exists() and rq.read_text(encoding="utf-8") == query
        if not fresh:
            if self.from_cache:
                sys.exit(f"--from-cache: missing or stale {path} (query text differs from {rq.name})")
            print(f"sparql {name}", file=sys.stderr)
            body = self._get(WDQS, params={"query": query, "format": "json"},
                             accept="application/sparql-results+json", is_json=True, post=True)
            path.write_bytes(gzip.compress(body, mtime=0))
            rq.write_text(query, encoding="utf-8")
        return json.loads(gzip.decompress(path.read_bytes()))["results"]["bindings"]


def val(b, k):
    return b[k]["value"] if k in b else None


def qid(uri):
    return uri.rsplit("/", 1)[-1]


def add_label(labels, b, key):
    """Record a label binding under its language tag (en / mul)."""
    if key in b:
        labels[b[key].get("xml:lang")] = b[key]["value"]


def english(labels):
    """English written form: the first of EN_LABEL_LANGS present, else None."""
    for lang in EN_LABEL_LANGS:
        if labels.get(lang):
            return labels[lang]
    return None


# --------------------------------------------------------------------------- helpers

def common_words(fetch):
    freq = {w.strip().lower() for w in fetch.file("google_20k.txt", GOOGLE20K_URL).decode().split()}
    lines = fetch.file("hunspell_en_US.dic", HUNSPELL_URL).decode("utf-8", "replace").splitlines()[1:]
    lower = {ln.split("/", 1)[0].strip() for ln in lines}
    lower = {w for w in lower if w and w == w.lower()}
    return freq & lower


def excluded(name, common):
    if not name or BAD_CHARS.search(name):
        return "digits_or_brackets"
    if len(name.split()) > 4:
        return "too_many_tokens"
    if name.strip().lower() in common:
        return "common_english_word"
    return None


def strip_ipa(s):
    s = s.strip()
    m = IPA_DELIMS.match(s)
    return m.group(1).strip() if m else s


def choose_ipa(values, langs):
    """values: iterable of (ipa, lang|None). Returns (ipa, lang|None) or (None, None).

    Origin language first, then English, then a single distinct *untagged* value. A value
    tagged with any other language (e.g. the French reading of a German given name) is
    never used.
    """
    vals = sorted({(strip_ipa(i), l) for i, l in values if i and strip_ipa(i)},
                  key=lambda x: (x[0], x[1] or ""))
    for want in list(langs) + ["en"]:
        hits = [v for v in vals if v[1] == want]
        if hits:
            return hits[0]
    untagged = sorted({v[0] for v in vals if v[1] is None})
    if len(untagged) == 1:
        return untagged[0], None
    return None, None


def entity_ipa(values, langs, name):
    """choose_ipa over an entity's own P898 values that can transcribe `name`.

    An entity's P898 often transcribes the full legal name ("Konrad Hermann Joseph
    Adenauer" for the label "Konrad Adenauer"); such a value is not gold for the written
    form. A value with more words than the written form is therefore discarded (fewer is
    allowed: particles and compounds are often written jointly, e.g. "lə.pɛn").
    """
    n = len(name.split())
    return choose_ipa([(i, l) for i, l in values if i and len(strip_ipa(i).split()) <= n], langs)


def ipa_source(entity, lang):
    return f"wikidata:{entity}:P898" + (f"@{lang}" if lang else "")


# --------------------------------------------------------------------------- persons

def build_persons(fetch, common, stats):
    rows, seen_qid = [], set()
    for iso, cqs, langs in ORIGINS:
        query = PERSON_QUERY.format(countries=" ".join(f"wd:{c}" for c in cqs),
                                    langs=", ".join(f'"{l}"' for l in langs),
                                    floor=PERSON_SITELINK_FLOOR, limit=PERSON_CANDIDATES)
        bind = fetch.sparql(f"persons_{iso}", query)
        cand = {}
        for b in bind:
            q = qid(val(b, "p"))
            nat_lang = b["native"].get("xml:lang")
            rank = langs.index(nat_lang) if nat_lang in langs else len(langs)
            c = cand.setdefault(q, {"labels": {}, "sl": int(val(b, "sl")), "native": set()})
            add_label(c["labels"], b, "en")
            c["native"].add((rank, val(b, "native")))
        for c in cand.values():
            c["en"] = english(c["labels"])
        ordered = sorted(cand, key=lambda q: (-cand[q]["sl"], int(q[1:])))

        # Details (IPA, given/family names) for every candidate, so a filter change
        # never needs a new network fetch.
        detail = {}
        for k in range(0, len(ordered), DETAIL_BATCH):
            chunk = ordered[k:k + DETAIL_BATCH]
            dq = PERSON_DETAIL_QUERY.format(values=" ".join(f"wd:{q}" for q in chunk))
            for b in fetch.sparql(f"person_details_{iso}_{k // DETAIL_BATCH:02d}", dq):
                d = detail.setdefault(qid(val(b, "p")), {"self": [], "given": {}, "family": {}})
                role = val(b, "role")
                if role == "self":
                    d["self"].append((val(b, "ipa"), val(b, "ipaLang")))
                else:
                    it = d[role].setdefault(qid(val(b, "item")), {"labels": {}, "ipa": []})
                    add_label(it["labels"], b, "itemEn")
                    if val(b, "ipa"):
                        it["ipa"].append((val(b, "ipa"), val(b, "ipaLang")))

        kept, drops, seen_name = 0, {}, set()
        for q in ordered:
            if kept >= PERSON_KEEP:
                break
            c = cand[q]
            why = excluded(c["en"], common)
            if why is None and q in seen_qid:
                why = "duplicate_other_origin"
            if why is None and c["en"] in seen_name:
                why = "duplicate_name"
            if why:
                drops[why] = drops.get(why, 0) + 1
                continue
            seen_qid.add(q)
            seen_name.add(c["en"])
            d = detail.get(q, {"self": [], "given": {}, "family": {}})
            ipa, lang = entity_ipa(d["self"], langs, c["en"])
            src = ipa_source(q, lang) if ipa else None
            if ipa is None and len(d["given"]) == 1 and len(d["family"]) == 1:
                (gq, g), = d["given"].items()
                (fq, f), = d["family"].items()
                gi, gl = choose_ipa(g["ipa"], langs)
                fi, fl = choose_ipa(f["ipa"], langs)
                ge, fe = english(g["labels"]), english(f["labels"])
                if gi and fi and ge and fe:
                    if c["en"] == f"{ge} {fe}":
                        ipa, src = f"{gi} {fi}", f"{ipa_source(gq, gl)}+{ipa_source(fq, fl)}"
                    elif c["en"] == f"{fe} {ge}":
                        ipa, src = f"{fi} {gi}", f"{ipa_source(fq, fl)}+{ipa_source(gq, gl)}"
            native = sorted(c["native"])[0][1]
            rows.append({"name": c["en"], "name_native": native, "name_type": "person",
                         "origin": iso, "origin_kind": "country", "source": "wikidata",
                         "source_id": q, "ipa": ipa, "ipa_source": src, "notability": c["sl"]})
            kept += 1
        stats[iso] = {"person_candidates": len(ordered), "persons": kept, "person_drops": drops}
    return rows


# --------------------------------------------------------------------------- places

def fold(s):
    """Case/diacritic-insensitive comparison key for place names."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return " ".join(re.sub(r"[\W_]+", " ", s.casefold()).split())


def km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def collect_places(bindings, wd):
    """Fold place-query bindings into wd[gid][item] = {sl, labels, nat, ipa, coords}."""
    for b in bindings:
        gid, item = val(b, "gn"), qid(val(b, "item"))
        w = wd.setdefault(gid, {}).setdefault(
            item, {"sl": int(val(b, "sl")), "settle": val(b, "settle") == "true",
                   "labels": {}, "nat": set(), "ipa": set(), "coords": set()})
        add_label(w["labels"], b, "en")
        if val(b, "nat"):
            w["nat"].add((val(b, "natLang"), val(b, "nat")))
        if val(b, "ipa"):
            w["ipa"].add((val(b, "ipa"), val(b, "ipaLang")))
        m = POINT.match(val(b, "coord") or "")
        if m:
            w["coords"].add((float(m.group(2)), float(m.group(1))))


def pick_item(items, cand, need_near):
    """Best-known Wikidata item for a GeoNames record, or None.

    GeoNames often splits a city into a populated place and an admin unit, and Wikidata
    links the main city article to the admin unit; the populated place in cities15000 is
    then linked only from a 1-sitelink stub ("Torino") or a wrong item (an ancient
    predecessor, a district, a same-named rural district or meteorite). So an item must
    (a) be a human settlement or municipality (P31/P279* Q486972 | Q15284; Spanish and
    Portuguese municipalities are not modelled as settlements), (b) clear the sitelink floor and
    (c) carry an en or mul label equal to the GeoNames name (case/diacritics folded);
    label-lookup fallbacks must also lie within PLACE_MAX_KM of the GeoNames point.
    """
    names = {fold(cand["name"]), fold(cand["ascii"])}
    ok = []
    for q, w in items.items():
        if not w["settle"] or w["sl"] < PLACE_MIN_SITELINKS:
            continue
        if not english(w["labels"]) or not any(fold(v) in names for v in w["labels"].values()):
            continue
        if need_near and not any(km(cand["lat"], cand["lon"], la, lo) <= PLACE_MAX_KM
                                 for la, lo in w["coords"]):
            continue
        ok.append(q)
    if not ok:
        return None
    return min(ok, key=lambda q: (-items[q]["sl"], int(q[1:])))


def build_places(fetch, common, stats):
    langs_of = {iso: langs for iso, _, langs in ORIGINS}
    zbytes = fetch.file("cities15000.zip", GEONAMES_URL)
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        text = zf.read("cities15000.txt").decode("utf-8")
    by_cc = {}
    for rec in csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE):
        if rec[8] in langs_of and rec[7] in PLACE_FEATURES:
            by_cc.setdefault(rec[8], []).append({
                "gid": rec[0], "name": rec[1], "ascii": rec[2], "lat": float(rec[4]),
                "lon": float(rec[5]), "pop": int(rec[14] or 0)})
    cands = []
    for iso, _, _ in ORIGINS:
        top = sorted(by_cc.get(iso, []), key=lambda r: (-r["pop"], int(r["gid"])))[:PLACE_CANDIDATES]
        cands.extend(dict(r, iso=iso) for r in top)

    langs_sparql = ", ".join(f'"{l}"' for l in sorted({l for _, _, ls in ORIGINS for l in ls}))
    linked = {}
    for k in range(0, len(cands), PLACE_BATCH):
        pq = PLACE_QUERY.format(values=" ".join(f'"{c["gid"]}"' for c in cands[k:k + PLACE_BATCH]),
                                langs=langs_sparql)
        collect_places(fetch.sparql(f"places_wd_{k // PLACE_BATCH:02d}", pq), linked)
    choice = {}
    for c in cands:
        q = pick_item(linked.get(c["gid"], {}), c, need_near=False)
        if q:
            choice[c["gid"]] = (q, linked[c["gid"]][q])

    # Fallback: look the GeoNames name up as an en/mul label, keep only items near the point.
    rest = [c for c in cands if c["gid"] not in choice]
    found = {}
    for k in range(0, len(rest), FALLBACK_BATCH):
        values = " ".join(f'("{c["gid"]}" {json.dumps(c["name"], ensure_ascii=False)}@{lang})'
                          for c in rest[k:k + FALLBACK_BATCH] for lang in EN_LABEL_LANGS)
        pq = PLACE_LABEL_QUERY.format(values=values, langs=langs_sparql, min_sl=PLACE_MIN_SITELINKS)
        collect_places(fetch.sparql(f"places_label_{k // FALLBACK_BATCH:02d}", pq), found)
    for c in rest:
        q = pick_item(found.get(c["gid"], {}), c, need_near=True)
        if q:
            choice[c["gid"]] = (q, found[c["gid"]][q])

    rows, seen = [], set()
    for iso, _, langs in ORIGINS:
        kept, drops = 0, {}
        mine = [c for c in cands if c["iso"] == iso]
        for c in mine:
            if kept >= PLACE_KEEP:
                break
            if c["gid"] not in choice:
                drops["no_matching_wikidata_item"] = drops.get("no_matching_wikidata_item", 0) + 1
                continue
            item, w = choice[c["gid"]]
            en = english(w["labels"])
            why = excluded(en, common)
            if why is None and (iso, en) in seen:
                why = "duplicate_name"
            if why:
                drops[why] = drops.get(why, 0) + 1
                continue
            seen.add((iso, en))
            nat = sorted((langs.index(l), v) for l, v in w["nat"] if l in langs)
            ipa, lang = entity_ipa(w["ipa"], langs, en)
            rows.append({"name": en, "name_native": nat[0][1] if nat else None,
                         "name_type": "place", "origin": iso, "origin_kind": "country",
                         "source": "geonames", "source_id": c["gid"], "ipa": ipa,
                         "ipa_source": ipa_source(item, lang) if ipa else None,
                         "notability": c["pop"]})
            kept += 1
        stats[iso].update({"place_candidates": len(mine), "places": kept, "place_drops": drops})
    return rows


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from-cache", action="store_true",
                    help="rebuild only from vendor/names/_raw (no network); byte-identical output")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    meta_path = RAW / "fetch_meta.json"
    if args.from_cache:
        if not meta_path.exists():
            sys.exit(f"--from-cache: missing {meta_path}")
    elif not meta_path.exists():
        meta_path.write_text(json.dumps({
            "fetch_date": datetime.date.today().isoformat(), "wdqs_endpoint": WDQS,
            "user_agent": USER_AGENT}, indent=2) + "\n")
    meta = json.loads(meta_path.read_text())

    fetch = Fetcher(args.from_cache)
    common = common_words(fetch)
    stats = {}
    persons = build_persons(fetch, common, stats)
    places = build_places(fetch, common, stats)
    rows = persons + places

    with INVENTORY.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=False) + "\n")

    per_origin = {iso: {"persons": stats[iso]["persons"], "places": stats[iso]["places"],
                        "with_ipa": sum(1 for r in rows if r["origin"] == iso and r["ipa"])}
                  for iso, _, _ in ORIGINS}
    prov = {
        "inventory": str(INVENTORY.relative_to(REPO)),
        "script": "scripts/prep/acquire_names.py",
        "fetch_date": meta["fetch_date"],
        "user_agent": meta["user_agent"],
        "origin_convention": ("origin = ISO 3166-1 alpha-2 country code, origin_kind = 'country' "
                              "for every row. Persons: country of citizenship (P27) whose language "
                              "matched the person's P1559 name-in-native-language; places: "
                              "GeoNames country code."),
        "written_form": ("Wikidata English label: 'en', else 'mul' (default for all languages) "
                         "(persons: the human item; places: the matched settlement item, see "
                         "script docstring). Persons: one row per distinct written form per origin."),
        "ipa_rule": ("Wikidata P898 only: entity (values with more words than the written form, "
                     "i.e. full legal names, discarded), else (persons) exactly one P735 + one P734 "
                     "whose English labels form the English name; per-value preference origin "
                     "language > en > single distinct untagged value (other-language values never "
                     "used); /../ and [..] stripped; null otherwise."),
        "exclusions": ("written form with digits or brackets, > 4 tokens, or equal (case-insensitive) "
                       "to a lower-case Hunspell en_US base word that is also in Google 20k."),
        "sources": {
            "wikidata": {"endpoint": meta["wdqs_endpoint"], "licence": "CC0 1.0",
                         "person_query_template": PERSON_QUERY,
                         "person_detail_query_template": PERSON_DETAIL_QUERY,
                         "place_query_template": PLACE_QUERY,
                         "place_label_fallback_query_template": PLACE_LABEL_QUERY,
                         "person_sitelink_floor": PERSON_SITELINK_FLOOR,
                         "person_candidates_per_origin": PERSON_CANDIDATES,
                         "person_keep_per_origin": PERSON_KEEP,
                         "detail_batch": DETAIL_BATCH, "place_batch": PLACE_BATCH},
            "geonames": {"url": GEONAMES_URL, "licence": "CC BY 4.0 (GeoNames, geonames.org)",
                         "place_candidates_per_origin": PLACE_CANDIDATES,
                         "place_keep_per_origin": PLACE_KEEP,
                         "place_min_wikidata_sitelinks": PLACE_MIN_SITELINKS,
                         "place_label_fallback_max_km": PLACE_MAX_KM,
                         "place_feature_codes": sorted(PLACE_FEATURES)},
            "common_word_lists": {"google_20k": GOOGLE20K_URL, "hunspell_en_US": HUNSPELL_URL},
        },
        "origins": [{"origin": iso, "wikidata_citizenship": cqs, "languages": langs}
                    for iso, cqs, langs in ORIGINS],
        "raw_cache": sorted(p.name for p in RAW.iterdir()),
        "n_rows": len(rows),
        "n_persons": len(persons),
        "n_places": len(places),
        "n_with_ipa": sum(1 for r in rows if r["ipa"]),
        "n_origins": sum(1 for v in per_origin.values() if v["persons"] + v["places"] > 0),
        "per_origin": per_origin,
        "per_origin_detail": stats,
    }
    PROVENANCE.write_text(json.dumps(prov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {INVENTORY.relative_to(REPO)}: {len(rows)} rows "
          f"({len(persons)} persons, {len(places)} places), {prov['n_origins']} origins, "
          f"{prov['n_with_ipa']} with IPA", file=sys.stderr)


if __name__ == "__main__":
    main()
