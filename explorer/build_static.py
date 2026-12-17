#!/usr/bin/env python3
"""Render the explorer as a static site for GitHub Pages.

The page is serve.py's index.html/css/js, marked with `window.ZTTS3_STATIC` (and
`window.ZTTS3_MEDIA` when --media-url is given: the R2 base holding the per-utterance
drill-down and the pronunciation items with their audio, see explorer/r2_media.py).
Each aggregate route `GET /api/<name>` becomes `api/<name>.json` beside the page,
produced by serve.py's own builders so the static payloads equal the server's.
The local listening pages (listen_cross.html, …) and the pronunciation instrument
presentation (docs/gop_dashboard.html) are not on the site.

    python explorer/build_static.py --out _site [--media-url https://…]
"""

import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serve  # noqa: E402


def payloads():
    """{name: payload} for every pre-rendered api/<name>.json; exits on a missing or
    unusable snapshot so CI never publishes an empty board."""
    meta = serve.build_meta()
    snap = serve.build_snapshot()
    if meta.get("error") or not snap["rows"]:
        sys.exit(f"[build_static] no usable {serve.SNAPSHOT}: {meta.get('error') or 'no rows'}")
    out = {"meta": meta, "snapshot": snap}
    for route, fname in serve.VIEW_FILES.items():
        data, err = serve._load_cache_json(fname)
        if err:
            sys.exit(f"[build_static] {fname}: {err}")
        out[route.rsplit("/", 1)[1]] = data
    return out


def page_mark(media_url, build=""):
    """The <script> injected before </head>: static mode, the optional media base (an
    absolute http(s) URL, or a root-relative path served by the same origin) and the
    build id the page appends to its api/*.json requests (see build_id)."""
    media_url = media_url.rstrip("/")
    if media_url and not re.fullmatch(r"https?://[A-Za-z0-9.\-]+(:\d+)?(/[A-Za-z0-9._~\-/]*)?"
                                      r"|/(?!/)[A-Za-z0-9._~\-/]*", media_url):
        sys.exit(f"[build_static] bad --media-url: {media_url!r}")
    mark = b"<script>window.ZTTS3_STATIC=true;"
    if media_url:
        mark += b"window.ZTTS3_MEDIA=" + json.dumps(media_url).encode() + b";"
    if build:
        mark += b"window.ZTTS3_BUILD=" + json.dumps(build).encode() + b";"
    return mark + b"</script>"


def build_id(blobs):
    """A content hash of the site's scripts, styles and payloads. index.html loads its
    scripts and stylesheet as `<file>?v=<id>` and the page asks for `api/<name>.json?v=<id>`:
    hosts that send no Cache-Control (the stage preview) leave browsers to guess how long
    a copy stays fresh, and a guessed-fresh old script or payload would show the previous
    build until a hard refresh."""
    h = hashlib.sha1()
    for b in blobs:
        h.update(hashlib.sha1(b).digest())
    return h.hexdigest()[:12]



def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.path.join(serve.ROOT, "_site"),
                    help="output directory (created; existing files are overwritten in place)")
    ap.add_argument("--media-url", default="",
                    help="base of the per-utterance drill-down and the pronunciation items "
                         "(explorer/r2_media.py): the R2 URL, or a root-relative path such as /media")
    args = ap.parse_args()

    # everything that can fail runs before the first write
    data = payloads()
    files = sorted({f for f, _ in serve.STATIC.values()})
    bodies = {}
    for fname in files:
        with open(os.path.join(HERE, fname), "rb") as fh:
            bodies[fname] = fh.read()
    api = {name: json.dumps(obj, separators=(",", ":")).encode("utf-8") for name, obj in data.items()}
    build = build_id([bodies[f] for f in files] + [api[n] for n in sorted(api)])
    mark = page_mark(args.media_url, build)
    for html_name in [f for f in files if f.endswith(".html")]:
        page = bodies[html_name]
        if b"</head>" not in page:
            sys.exit(f"[build_static] explorer/{html_name} has no </head>")
        page = page.replace(b"</head>", mark + b"</head>", 1)
        for fname in files:
            if fname.endswith((".js", ".css")):
                page = re.sub(rb'((?:src|href)=")' + re.escape(fname.encode()) + rb'"',
                              rb"\g<1>" + fname.encode() + b"?v=" + build.encode() + b'"', page)
        bodies[html_name] = page

    out = args.out
    os.makedirs(os.path.join(out, "api"), exist_ok=True)
    for fname in files:
        with open(os.path.join(out, fname), "wb") as fh:
            fh.write(bodies[fname])
    for name, body in api.items():
        with open(os.path.join(out, "api", name + ".json"), "wb") as fh:
            fh.write(body)
    media = args.media_url.rstrip("/") or "none"
    print(f"[build_static] {len(files)} page files + {len(data)} api/*.json → {out} "
          f"(media: {media}, build {build})")


if __name__ == "__main__":
    main()
