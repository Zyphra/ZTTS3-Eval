"""Constructors for registry entries (`scripts/prep/long_texts_sources/*.py`).

An entry says where one document comes from and how to cut it out of the fetched
page: `start`/`end` select paragraphs (first one starting with `start` up to the
first one ending with `end`; `None` = whole source), `strip` removes regexes from
each paragraph, `sub` replaces `(regex, replacement)` pairs, `drop` discards whole
paragraphs matching a regex. Order of application: see `CLEANING` in
`scripts/prep/acquire_long_texts.py`.
"""
AOZORA = "https://www.aozora.gr.jp/cards/{card}/files/{file}"


def entry(family, lang, doc_id, title, author, died, genre, fetch,
          start=None, end=None, strip=(), drop=(), sub=()):
    return {"family": family, "lang": lang, "doc_id": doc_id, "title": title,
            "author": author, "author_died": died, "genre": genre, "fetch": fetch,
            "start": start, "end": end, "strip": list(strip), "drop": list(drop),
            "sub": [list(p) for p in sub]}


def ws(lang, **kw):
    """Wikisource page: `ws("de", page="Title")` or `ws("de", pageid=123)`."""
    return {"kind": "wikisource", "lang": lang, **kw}


def gb(gid):
    """Project Gutenberg plain text of ebook `gid`."""
    return {"kind": "gutenberg", "id": gid}


def az(card, file):
    """Aozora Bunko ruby-annotated zip."""
    return {"kind": "aozora", "url": AOZORA.format(card=card, file=file)}
