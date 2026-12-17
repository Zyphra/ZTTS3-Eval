#!/usr/bin/env python3
"""Phase 0 vendoring: pin every artifact with a checksum and a recorded license (§A.3).

One manifest entry per artifact, checked into the bundle. The manifest document of
the retired protocol v2.0 (not in this repository) is the human-readable source this is
built from; this file is the machine-readable pin a run validates against:

    {"name": "long_tts_eval", "source": "hf:wcy1122/Long-TTS-Eval",
     "revision": "<commit>", "sha256": {"file": "..."}, "license": "Apache-2.0",
     "class": "A", "items_used": "all 4 splits",
     "transform": "scripts/vendor/long_tts_eval.py@<commit>",
     "restrictions": [], "notes": "...", "verified_on": "2026-09-04"}

Handling follows the artifact's class, and the class is not a label but a rule:

    A / A-SA / NC   vendored into the bundle with LICENSE + attribution; NC
                    artifacts additionally tag every result computed through
                    them, so a commercial consumer can filter (§A.1)
    A-CL            copyleft *code*; admissible only after the §A.3 sign-off,
                    so until that line exists these rows are pinned as
                    specification and nothing is installed
    C               pinned URL + sha256, fetched at run time, NEVER mirrored.
                    Derived statistics are publishable, items are not -- so a
                    class-C row records the URL and the expected checksum and
                    this tool refuses to download it.

Two rules that matter more than the format:
  - Where a primary source contradicts itself on the license, every string is
    recorded and the class follows the **most restrictive** one -- unless a named
    person records a decision to the contrary. PhoneticXeus is the live example
    of both halves: card Apache-2.0 against a CC-BY-NC-SA-4.0 base, decided
    2026-09-12 to rely on the published tag, with the conflict and the accepted
    residual risk stored in `license_decision` on the entry [E17]. A `class`
    that departs from the strings must carry that field.
  - The manifest hash goes into every run report; a run against an artifact
    whose checksum does not match its manifest entry is invalid, not a warning.

CLI:
    python scripts/setup/vendor_manifest.py add <name> --source ... --license ... --class A [...]
    python scripts/setup/vendor_manifest.py fetch <name>          # class A/A-SA/NC only
    python scripts/setup/vendor_manifest.py verify [<name> ...]   # checksums vs. manifest
    python scripts/setup/vendor_manifest.py hash                  # the manifest hash
    python scripts/setup/vendor_manifest.py status                # what is pinned, what is fetched
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
MANIFEST = REPO / "assets" / "manifest" / "core.json"
VENDOR_ROOT = REPO / "vendor"

#: Classes whose items may be mirrored into the bundle at all (§A.3).
MIRRORABLE = {"A", "A-SA", "NC"}
#: Copyleft code: pinned as spec until the §A.3 sign-off exists.
PENDING_SIGNOFF = {"A-CL"}
#: Never mirrored; fetched at run time from the pinned URL.
RUNTIME_ONLY = {"C"}
CLASSES = MIRRORABLE | PENDING_SIGNOFF | RUNTIME_ONLY | {"X"}

#: Path components that are download bookkeeping rather than the artifact. They
#: churn independently of the data, so including them would make `verify` fail
#: on a re-download that fetched byte-identical content.
NOT_ARTIFACT = (".cache", ".git", ".gitattributes", ".huggingface")


def _is_artifact(rel_parts: tuple[str, ...]) -> bool:
    return not any(p in NOT_ARTIFACT for p in rel_parts)


def load() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"protocol": "v2.0-core", "entries": {},
            "a_cl_signoff": None, "updated_at": None}


def save(m: dict) -> None:
    m["updated_at"] = time.strftime("%Y-%m-%d")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, indent=2, ensure_ascii=False,
                                   sort_keys=False) + "\n", encoding="utf-8")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def manifest_hash(m: dict) -> str:
    """Hash of the pinned content only -- not of the bookkeeping fields.

    `updated_at` and fetch state must not change the hash, or every run report
    would disagree with every other for no substantive reason.
    """
    pinned = {
        name: {k: e.get(k) for k in
               ("source", "revision", "license", "class", "sha256",
                "items_used", "transform", "restrictions")}
        for name, e in sorted(m.get("entries", {}).items())
    }
    blob = json.dumps(pinned, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def cmd_add(args) -> int:
    m = load()
    if args.klass not in CLASSES:
        print(f"class must be one of {sorted(CLASSES)}", file=sys.stderr)
        return 2
    e = m["entries"].get(args.name, {})
    e.update({
        "source": args.source,
        "revision": args.revision or e.get("revision") or "",
        "license": args.license,
        "license_strings": args.license_string or e.get("license_strings") or [],
        "class": args.klass,
        "items_used": args.items_used or e.get("items_used") or "",
        "transform": args.transform or e.get("transform") or "",
        "restrictions": args.restriction or e.get("restrictions") or [],
        "notes": args.notes or e.get("notes") or "",
        "used_by": args.used_by or e.get("used_by") or [],
        "sha256": e.get("sha256", {}),
        "verified_on": e.get("verified_on"),
        "fetched": e.get("fetched", False),
    })
    m["entries"][args.name] = e
    save(m)
    print(f"pinned {args.name}  class={e['class']}  license={e['license']}")
    if e["class"] in PENDING_SIGNOFF and not m.get("a_cl_signoff"):
        print("  note: A-CL row recorded as specification; the §A.3 sign-off "
              "(name, date) is absent, so nothing is installed")
    if e["class"] in RUNTIME_ONLY:
        print("  note: class C -- pinned URL + checksum only, never mirrored")
    return 0


def _hf_snapshot(repo_id: str, dest: Path, *, repo_type: str, revision: str | None,
                 allow: list[str] | None) -> tuple[str, list[Path]]:
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo_id=repo_id, repo_type=repo_type,
                             revision=revision or None, local_dir=str(dest),
                             allow_patterns=allow or None)
    p = Path(path)
    try:
        from huggingface_hub import HfApi
        info = (HfApi().dataset_info(repo_id, revision=revision or None)
                if repo_type == "dataset" else
                HfApi().model_info(repo_id, revision=revision or None))
        rev = info.sha
    except Exception:
        rev = revision or ""
    files = [f for f in p.rglob("*") if f.is_file() and ".cache" not in f.parts]
    return rev, files


def _http_get(url: str, dest: Path) -> list[Path]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ZTTS3-Eval/vendor"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    return [dest]


def cmd_fetch(args) -> int:
    m = load()
    e = m["entries"].get(args.name)
    if e is None:
        print(f"{args.name} is not pinned; add it first", file=sys.stderr)
        return 2
    klass = e["class"]
    if klass in RUNTIME_ONLY:
        print(f"{args.name} is class {klass}: fetched at run time, never mirrored "
              "(§A.3). Nothing to do.")
        return 0
    if klass in PENDING_SIGNOFF and not m.get("a_cl_signoff"):
        print(f"{args.name} is class {klass} and the §A.3 sign-off is absent: "
              "specification only, not installed.")
        return 0
    if klass not in MIRRORABLE:
        print(f"{args.name} is class {klass}: excluded.")
        return 0

    src = e["source"]
    dest = VENDOR_ROOT / args.name
    dest.mkdir(parents=True, exist_ok=True)
    dest = dest.resolve()          # vendor/ may be a symlink; downloaded paths come back resolved
    try:
        if src.startswith("hf:") or src.startswith("hfmodel:"):
            repo_type = "dataset" if src.startswith("hf:") else "model"
            repo_id = src.split(":", 1)[1]
            rev, files = _hf_snapshot(repo_id, dest, repo_type=repo_type,
                                      revision=e.get("revision"),
                                      allow=args.allow)
            if rev:
                e["revision"] = rev
        elif src.startswith("http://") or src.startswith("https://"):
            name = args.filename or src.rstrip("/").split("/")[-1]
            files = _http_get(src, dest / name)
        elif src.startswith("git:"):
            url = src.split(":", 1)[1]
            pinned = e.get("revision")
            if not (dest / ".git").exists():
                cmd = ["git", "clone"] + ([] if pinned else ["--depth", "1"]) + [url, str(dest)]
                subprocess.run(cmd, check=True, capture_output=True)
            if pinned:
                subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", pinned],
                               check=True, capture_output=True)
            rev = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"],
                                 capture_output=True, text=True).stdout.strip()
            e["revision"] = rev
            files = [f for f in dest.rglob("*")
                     if f.is_file() and _is_artifact(f.relative_to(dest).parts)]
        else:
            print(f"unrecognized source scheme: {src}", file=sys.stderr)
            return 2
    except Exception as exc:
        print(f"FETCH FAILED {args.name}: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        e["fetch_error"] = f"{type(exc).__name__}: {exc}"
        m["entries"][args.name] = e
        save(m)
        return 1

    sums = {}
    kept = []
    for f in sorted(files):
        rp = f.relative_to(dest)
        if not _is_artifact(rp.parts):
            continue
        sums[str(rp)] = sha256_file(f)
        kept.append(f)
    files = kept
    e["sha256"] = sums
    e["verified_on"] = time.strftime("%Y-%m-%d")
    e["fetched"] = True
    e["bytes"] = sum(f.stat().st_size for f in files)
    e.pop("fetch_error", None)
    m["entries"][args.name] = e
    save(m)
    print(f"fetched {args.name}: {len(sums)} files, "
          f"{e['bytes'] / 1e6:.1f} MB, rev={e.get('revision','')[:12]}")
    return 0


def cmd_verify(args) -> int:
    m = load()
    names = args.names or sorted(m["entries"])
    bad = 0
    for name in names:
        e = m["entries"].get(name)
        if e is None:
            print(f"  {name:28} NOT PINNED")
            bad += 1
            continue
        if not e.get("fetched"):
            print(f"  {name:28} not fetched ({e['class']})")
            continue
        dest = VENDOR_ROOT / name
        mismatched = missing = 0
        for rel, want in e["sha256"].items():
            f = dest / rel
            if not f.exists():
                missing += 1
            elif sha256_file(f) != want:
                mismatched += 1
        if mismatched or missing:
            print(f"  {name:28} INVALID: {mismatched} changed, {missing} missing")
            bad += 1
        else:
            print(f"  {name:28} ok ({len(e['sha256'])} files)")
    print(f"\nmanifest_hash: {manifest_hash(m)}")
    if bad:
        print(f"{bad} artifact(s) do not match the manifest -- any run against "
              "them is invalid (§A.3)", file=sys.stderr)
    return 1 if bad else 0


def cmd_hash(args) -> int:
    print(manifest_hash(load()))
    return 0


def cmd_status(args) -> int:
    m = load()
    entries = m["entries"]
    by_class: dict[str, list[str]] = {}
    for name, e in sorted(entries.items()):
        by_class.setdefault(e["class"], []).append(name)
    print(f"manifest: {MANIFEST.relative_to(REPO)}  ({len(entries)} artifacts)")
    so = m.get("a_cl_signoff")
    if so:
        print(f"A-CL sign-off: {so['approved_by']} ({so['date']}) -- "
              f"copyleft tools are dependencies, not specification")
    else:
        print("A-CL sign-off: ABSENT -- A-CL rows are specification only")
    for klass in ("A", "A-SA", "NC", "A-CL", "C", "X"):
        names = by_class.get(klass, [])
        if not names:
            continue
        got = sum(1 for n in names if entries[n].get("fetched"))
        err = [n for n in names if entries[n].get("fetch_error")]
        tag = "" if klass in MIRRORABLE else "  (not mirrored by design)"
        print(f"\n  class {klass}: {len(names)} pinned, {got} fetched{tag}")
        for n in names:
            e = entries[n]
            mark = "+" if e.get("fetched") else ("!" if e.get("fetch_error") else ".")
            nfiles = len(e.get("sha256", {}))
            size = f"{e.get('bytes', 0) / 1e6:8.1f} MB" if e.get("fetched") else " " * 11
            print(f"    {mark} {n:26} {size}  {nfiles:>4} files  {e['license'][:34]}")
        if err:
            print(f"      fetch errors: {', '.join(err)}")
    nc = [n for n, e in entries.items() if e["class"] == "NC"]
    print(f"\n  nc-tagging artifacts ({len(nc)}): {', '.join(sorted(nc))}")
    print(f"  manifest_hash: {manifest_hash(m)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="pin an artifact")
    a.add_argument("name")
    a.add_argument("--source", required=True,
                   help="hf:<dataset>, hfmodel:<model>, git:<url>, or https://...")
    a.add_argument("--license", required=True, help="the license as recorded")
    a.add_argument("--license-string", action="append",
                   help="every license string the source states (repeatable); "
                        "the class follows the most restrictive")
    a.add_argument("--class", dest="klass", required=True,
                   help=f"one of {sorted(CLASSES)}")
    a.add_argument("--revision", default=None)
    a.add_argument("--items-used", default=None)
    a.add_argument("--transform", default=None)
    a.add_argument("--restriction", action="append",
                   help="use limit beyond the license string (repeatable)")
    a.add_argument("--used-by", action="append", help="leaf ids (repeatable)")
    a.add_argument("--notes", default=None)
    a.set_defaults(func=cmd_add)

    f = sub.add_parser("fetch", help="mirror a class A/A-SA/NC artifact")
    f.add_argument("name")
    f.add_argument("--allow", action="append",
                   help="glob of files to fetch (repeatable); keeps big repos small")
    f.add_argument("--filename", default=None)
    f.set_defaults(func=cmd_fetch)

    v = sub.add_parser("verify", help="checksums vs. the manifest")
    v.add_argument("names", nargs="*")
    v.set_defaults(func=cmd_verify)

    sub.add_parser("hash", help="the manifest hash").set_defaults(func=cmd_hash)
    sub.add_parser("status", help="what is pinned and fetched").set_defaults(func=cmd_status)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
