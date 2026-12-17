#!/usr/bin/env python3
"""Score the `nonverbal` text family with NVMOS: how good is the one tagged NV?

    NVMOS_PY=${NVMOS_PY:-$HOME/.venvs/nvmos/bin/python}
    $NVMOS_PY scripts/score/score_nvmos.py --data data/nonverbal_clean/en \\
                                     --decode results/<sys>/nonverbal_clean/en
    $NVMOS_PY scripts/score/score_nvmos.py --human data/nonverbal_clean/en

NVMOS (github.com/yongaifadian1/NVMOS, arXiv 2606.15888) predicts a 0-5 MOS for
the non-verbal vocalization marked by the single `[tag]` in an utterance's
text: SPEAR-L9 audio frames, an XLM-R large query averaged over the tag span,
a 2-layer cross-attention regression head. 0 means "barely audible or absent
NV". Each item is scored with its set `text` (exactly one NVMOS tag, at the
real event's position) and the tag recorded in `provenance.json` (`nv_tag`);
the two must agree or the set is refused. NVMOS truncates audio to 12 s; a
scored wav longer than that is counted in `#N_TRUNCATED`.

Runtime: NVMOS pins torch 2.5.1, so it lives in its own venv built by
`scripts/setup/setup_nvmos_env.sh` at `~/.venvs/nvmos` (`NVMOS_PY`), with the code
checked out at `NVMOS_HOME` (default `~/.venvs/nvmos/src/NVMOS`). Started
under any other interpreter, this script re-executes itself under
`$NVMOS_PY`. Models load offline from the Hugging Face cache at the
revisions in `PINS`; the scorer refuses a cached NVMOS or SPEAR snapshot that
is not the pinned one.

Outputs (resume-gated: present => skipped unless `--overwrite`):

* `--decode` mode, next to `wavs/`: `nvmos.txt` and `nvmos_scores.jsonl`.
* `--human` mode: `human_nvmos.txt` in the set dir -- the human ceiling, NVMOS
  on the real recordings (`target_wav.scp`).

`nvmos.txt` / `human_nvmos.txt`:

    <uttid> <score> <raw_score|nan> <nv_tag> <position> <source> <failed 0|1>
    ...
    avg <macro mean over tags: mean of the per-tag means>
    #MICRO: <mean over items>
    #N_SCORED: <n>
    #N_EXPECTED: <n>
    #N_FAILED: <n>
    #N_TRUNCATED: <n>
    #TAG: <nv_tag> <mean> <n>                     (sorted by tag)
    #POSITION: <initial|medial|final> <mean> <n>
    #SOURCE: <source> <mean> <n>                   (sorted)
    #MODEL: maimai11/NVMOS@<sha> spear@<sha> xlmr@<sha> code@<sha>

`score` is NVMOS's clipped 0-5 output, `raw_score` the unclipped regression.
A wav NVMOS fails on is scored 0.0 ("absent NV"), `raw_score` nan, failed 1.
An item whose wav is absent is not scored: the gap shows as N_SCORED <
N_EXPECTED and fails the `--min-coverage` gate.
"""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from utils.nv_tags import NVMOS_TAGS  # noqa: E402
from utils.scp import load_scp, load_text  # noqa: E402

DEFAULT_NVMOS_PY = Path(os.environ.get("NVMOS_PY", str(Path.home() / ".venvs" / "nvmos" / "bin" / "python")))
DEFAULT_NVMOS_HOME = Path(os.environ.get("NVMOS_HOME", str(Path.home() / ".venvs" / "nvmos" / "src" / "NVMOS")))
NVMOS_COMMIT = "14c7f03e26b8a17d47fa36f97535b2f3134d099c"
NVMOS_REPO = "maimai11/NVMOS"
SPEAR_REPO = "marcoyang/spear-large-speech-audio"
XLMR_REPO = "FacebookAI/xlm-roberta-large"
PINS = {
    NVMOS_REPO: "1e2c6ec47894d0cc4ffa9df8f483716ccf7b514b",
    SPEAR_REPO: "b840d9a5bd4b3cfda4cb7483746d6349c529411d",
    XLMR_REPO: "c23d21b0620b635a76227c604d44e43a9f0ee389",
}
XLMR_FILES = ("config.json", "model.safetensors", "sentencepiece.bpe.model", "tokenizer.json",
              "tokenizer_config.json")
MAX_SECONDS = 12.0
POSITIONS = ("initial", "medial", "final")

OUT_NAME = "nvmos.txt"
SCORES_NAME = "nvmos_scores.jsonl"
HUMAN_OUT_NAME = "human_nvmos.txt"
_BRACKETS = re.compile(r"\[[^\[\]]+\]")


# --------------------------------------------------------------------------- #
# items
# --------------------------------------------------------------------------- #
def load_items(data_dir):
    """`[(uttid, text, nv_tag, position, source)]` in `text` order.

    The tag, position and source are the `nv_tag` / `nv_position` /
    `nv_source` keys of the matching `provenance.json` item; the text must
    carry exactly that one bracketed tag and no other bracket span.
    """
    data_dir = Path(data_dir)
    text_path, prov_path = data_dir / "text", data_dir / "provenance.json"
    for p in (text_path, prov_path):
        if not p.is_file():
            raise SystemExit(f"error: {p} does not exist")
    with open(prov_path) as f:
        prov = json.load(f)
    if prov.get("text_family") != "nonverbal":
        raise SystemExit(f"error: {prov_path} is a {prov.get('text_family')!r} set; "
                         f"NVMOS scores nonverbal sets only")
    by_uid = {it["uttid"]: it for it in prov.get("items", []) if "uttid" in it}
    items = []
    for uttid, text in load_text(str(text_path)).items():
        rec = by_uid.get(uttid)
        if rec is None:
            raise SystemExit(f"error: {uttid} has no item in {prov_path}")
        tag = rec.get("nv_tag")
        if tag not in NVMOS_TAGS:
            raise SystemExit(f"error: {uttid}: nv_tag {tag!r} is not an NVMOS tag")
        spans = _BRACKETS.findall(text)
        if spans != [f"[{tag}]"]:
            raise SystemExit(f"error: {uttid}: text must carry exactly [{tag}], has {spans}")
        items.append((uttid, text, tag, rec.get("nv_position"), rec.get("nv_source")))
    return items


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def ensure_runtime():
    """Run inside the NVMOS venv: re-execute once under $NVMOS_PY from any other
    interpreter, even one that can import NVMOS (the main .venv can, but its
    transformers 5 cannot load SPEAR's remote code)."""
    venv = DEFAULT_NVMOS_PY.parent.parent
    inside = Path(sys.prefix).resolve() == venv.resolve()
    if not inside and DEFAULT_NVMOS_PY.is_file() and not os.environ.get("_SCORE_NVMOS_REEXEC"):
        os.environ["_SCORE_NVMOS_REEXEC"] = "1"
        os.execv(str(DEFAULT_NVMOS_PY), [str(DEFAULT_NVMOS_PY), *sys.argv])
    os.environ["HF_HUB_OFFLINE"] = "1"       # before transformers loads (build_pipeline)
    sys.path.insert(0, str(DEFAULT_NVMOS_HOME))
    try:
        import nvmos  # noqa: F401
        import soundfile  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        raise SystemExit(f"error: nvmos/torch/soundfile are not importable from {sys.executable} "
                         f"(NVMOS_HOME={DEFAULT_NVMOS_HOME}) and NVMOS_PY={DEFAULT_NVMOS_PY} is "
                         f"not usable; build it with: bash scripts/setup/setup_nvmos_env.sh")


#: Repos NVMOS loads by id, so their cached `main` must be the pin. SPEAR is one:
#: it ships remote code with nested relative imports (spear_model -> zipformer),
#: which transformers 4.50.1 only resolves from a hub id, not from a local dir.
BY_ID = (NVMOS_REPO, SPEAR_REPO)


def build_pipeline(device):
    """NVMOSPipeline over the pinned, cached snapshots; never touches the network."""
    # Before transformers is imported: it reads the flag once, and without it a
    # cached remote-code module is re-fetched from the hub on every load.
    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import LocalEntryNotFoundError
    sys.path.insert(0, str(DEFAULT_NVMOS_HOME))
    from nvmos import NVMOSPipeline

    try:
        xlmr = snapshot_download(XLMR_REPO, revision=PINS[XLMR_REPO], local_files_only=True)
        cached = {repo: snapshot_download(repo, local_files_only=True) for repo in BY_ID}
    except LocalEntryNotFoundError as e:
        raise SystemExit(f"error: NVMOS models are not cached ({e}); "
                         f"run scripts/setup/setup_nvmos_env.sh")
    for repo, path in cached.items():
        if os.path.basename(path) != PINS[repo]:
            raise SystemExit(f"error: cached {repo} is {os.path.basename(path)}, "
                             f"pinned {PINS[repo]}")
    return NVMOSPipeline(model_id=NVMOS_REPO, device=device, audio_encoder=SPEAR_REPO,
                         text_encoder=xlmr, local_files_only=True)


def wav_duration(path):
    import soundfile
    return soundfile.info(path).duration


def run(items, wav_paths, predict, duration=wav_duration):
    """Rows `(uttid, score, raw, nv_tag, position, source, failed, truncated, extras)`
    for every item whose wav exists; `predict(path, text, nv_tag)` is `pipe.predict`."""
    rows = []
    for uttid, text, tag, position, source in items:
        path = wav_paths.get(uttid)
        if path is None or not os.path.isfile(path):
            continue
        truncated = duration(path) > MAX_SECONDS
        try:
            r = predict(path, text, tag)
            score, raw, failed = float(r["score"]), float(r["raw_score"]), False
            extras = {"audio_frames": r.get("audio_frames"),
                      "attention_peak_frame": r.get("attention_peak_frame")}
        except Exception as e:
            print(f"[warn] {uttid} failed: {e}", file=sys.stderr)
            score, raw, failed, extras = 0.0, math.nan, True, {}
        rows.append((uttid, score, raw, tag, position, source, failed, truncated, extras))
    return rows


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def render(rows, n_expected):
    lines = [f"{u} {s:.4f} {raw:.4f} {tag} {pos} {src} {int(failed)}"
             for u, s, raw, tag, pos, src, failed, _, _ in rows]
    by_tag = {}
    for r in rows:
        by_tag.setdefault(r[3], []).append(r[1])
    lines.append(f"avg {_mean([_mean(v) for v in by_tag.values()]):.4f}")
    lines.append(f"#MICRO: {_mean([r[1] for r in rows]):.4f}")
    lines.append(f"#N_SCORED: {len(rows)}")
    lines.append(f"#N_EXPECTED: {n_expected}")
    lines.append(f"#N_FAILED: {sum(1 for r in rows if r[6])}")
    lines.append(f"#N_TRUNCATED: {sum(1 for r in rows if r[7])}")
    for tag in sorted(by_tag):
        lines.append(f"#TAG: {tag} {_mean(by_tag[tag]):.4f} {len(by_tag[tag])}")
    for pos in POSITIONS:
        sub = [r[1] for r in rows if r[4] == pos]
        if sub:
            lines.append(f"#POSITION: {pos} {_mean(sub):.4f} {len(sub)}")
    for src in sorted({r[5] for r in rows}):
        sub = [r[1] for r in rows if r[5] == src]
        lines.append(f"#SOURCE: {src} {_mean(sub):.4f} {len(sub)}")
    lines.append(f"#MODEL: {NVMOS_REPO}@{PINS[NVMOS_REPO]} spear@{PINS[SPEAR_REPO]} "
                 f"xlmr@{PINS[XLMR_REPO]} code@{NVMOS_COMMIT}")
    return "\n".join(lines) + "\n"


def render_scores(rows):
    out = []
    for u, s, raw, tag, pos, src, failed, truncated, extras in rows:
        out.append(json.dumps({
            "uttid": u, "score": s, "raw_score": None if math.isnan(raw) else raw,
            "nv_tag": tag, "position": pos, "source": src, "failed": failed,
            "truncated": truncated, "audio_frames": extras.get("audio_frames"),
            "attention_peak_frame": extras.get("attention_peak_frame")}))
    return "\n".join(out) + ("\n" if out else "")


def main():
    ap = argparse.ArgumentParser(description="NVMOS quality of the tagged non-verbal vocalization.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--decode", help="results/<sys>/<set>/<lang> (requires --data)")
    mode.add_argument("--human", help="data/<set>/<lang>: score the real recordings "
                                      "(target_wav.scp; the human ceiling)")
    ap.add_argument("--data", help="data/<set>/<lang> (with --decode)")
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    ap.add_argument("--min-coverage", type=float,
                    default=float(os.environ.get("SCORE_MIN_COVERAGE", "0.98")),
                    help="exit non-zero below this scored/expected fraction")
    ap.add_argument("--overwrite", action="store_true", help="re-score even if the output exists")
    args = ap.parse_args()

    if args.human:
        data_dir = Path(args.human)
        out_path, scores_path = data_dir / HUMAN_OUT_NAME, None
        scp = data_dir / "target_wav.scp"
        if not scp.is_file():
            raise SystemExit(f"error: {scp} does not exist")
        wav_paths = load_scp(str(scp))
    else:
        if not args.data:
            ap.error("--decode requires --data")
        data_dir, decode_dir = Path(args.data), Path(args.decode)
        if not decode_dir.is_dir():
            raise SystemExit(f"error: {decode_dir} does not exist")
        out_path, scores_path = decode_dir / OUT_NAME, decode_dir / SCORES_NAME
        wav_paths = None
    if out_path.is_file() and not args.overwrite:
        print(f"[skip] {out_path} already scored (--overwrite to redo)")
        return 0

    items = load_items(data_dir)
    if wav_paths is None:
        wav_paths = {u: str(decode_dir / "wavs" / f"{u}.wav") for u, *_ in items}

    ensure_runtime()
    import torch
    pipe = build_pipeline(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rows = run(items, wav_paths, pipe.predict)
    body = render(rows, len(items))
    out_path.write_text(body)
    if scores_path is not None:
        scores_path.write_text(render_scores(rows))
    avg = body.splitlines()[len(rows)].split()[1]
    n_failed = sum(1 for r in rows if r[6])
    n_trunc = sum(1 for r in rows if r[7])
    print(f"[nvmos] {out_path}: macro {avg} ({len(rows)}/{len(items)} scored, "
          f"{n_failed} failed, {n_trunc} truncated)")
    if len(items) and len(rows) < args.min_coverage * len(items):
        print(f"[nvmos] ERROR: coverage {len(rows)}/{len(items)} below {args.min_coverage}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
