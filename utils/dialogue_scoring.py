"""Shared harness of the per-clip scorers of the dialogue families
(scripts/score/score_avd.py, scripts/score/score_laion_ev.py).

Each scorer maps 16 kHz waveforms to flat dicts of numbers and runs in three
modes, each taking any number of directories so one process (one model load)
covers a whole run:

* `--decode results/<sys>/<set>/<lang> ...`: every item of `data/<set>/<lang>/text`
  whose wav exists -> `<stem>_scores.jsonl` beside `wavs/` (`--data` overrides
  the data dir when a single leaf is given);
* `--human data/<set>/<lang> ...`: the real target turns (`target_wav.scp`) ->
  `human_<stem>_scores.jsonl` in the set dir;
* `--context data/<set>/<lang> ...`: every turn of `dialogue.jsonl` (arm `real`)
  and `dialogue_mismatch.jsonl` (arm `mismatched`) -> `context_<stem>_scores.jsonl`;
* `--previous data/<set>/<lang> ...`: the cut previous turns of a set that has
  no turn boundaries (`previous_turn.scp`, `cottts`) ->
  `previous_turn_<stem>_scores.jsonl`.

Throughput: `--decode-workers` threads read and resample the next output file's
audio while the GPU scores the current one, and clips are scored in
`--batch-size` groups of similar length. A batch that fails is retried clip by
clip, so one bad wav only loses itself. Rows are `{"uttid", ["arm", "turn",]
**scores}` in input order; a wav that fails is reported and left out. Outputs
are resume-gated (`--overwrite` to redo) and written atomically.
"""
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

try:
    from .scp import load_scp, load_text
except ImportError:  # imported with utils/ itself on sys.path
    from scp import load_scp, load_text  # type: ignore

REPO = Path(__file__).resolve().parent.parent


def load_audio_16k(path, max_seconds=30):
    """Mono float32 samples at 16 kHz, capped at `max_seconds`."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        g = math.gcd(16000, sr)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x[:16000 * max_seconds]


def add_mode_args(ap, batch_size=16):
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--decode", nargs="+", metavar="LEAF",
                      help="results/<sys>/<set>/<lang> dirs (data dir: data/<set>/<lang>)")
    mode.add_argument("--human", nargs="+", metavar="SET",
                      help="data/<set>/<lang> dirs: the real target turns")
    mode.add_argument("--context", nargs="+", metavar="SET",
                      help="data/<set>/<lang> dirs: every context turn")
    mode.add_argument("--previous", nargs="+", metavar="SET",
                      help="data/<set>/<lang> dirs with previous_turn.scp: the cut "
                           "previous turns")
    ap.add_argument("--data", help="data/<set>/<lang> of a single --decode leaf "
                                   "(default: derived from the leaf path)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=batch_size)
    ap.add_argument("--decode-workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")


def _decode_target(leaf, data, stem):
    dec = Path(leaf)
    data = Path(data) if data else REPO / "data" / dec.parent.name / dec.name
    rows = [({"uttid": u}, dec / "wavs" / f"{u}.wav")
            for u in load_text(str(data / "text"))]
    return dec / f"{stem}_scores.jsonl", [(r, p) for r, p in rows if p.is_file()]


def _scp_target(set_dir, scp_name, out_name):
    d = Path(set_dir)
    scp = d / scp_name
    if not scp.is_file():
        raise SystemExit(f"error: {scp} does not exist")
    return d / out_name, [({"uttid": u}, Path(p)) for u, p in load_scp(str(scp)).items()]


def _human_target(set_dir, stem):
    return _scp_target(set_dir, "target_wav.scp", f"human_{stem}_scores.jsonl")


def _context_target(set_dir, stem):
    d = Path(set_dir)
    rows = []
    for arm, name in (("real", "dialogue.jsonl"), ("mismatched", "dialogue_mismatch.jsonl")):
        path = d / name
        if not path.is_file():
            raise SystemExit(f"error: {path} does not exist; --context needs a dialogue set")
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                rows += [({"uttid": rec["uttid"], "arm": arm, "turn": k}, REPO / c["wav"])
                         for k, c in enumerate(rec["context"], 1)]
    return d / f"context_{stem}_scores.jsonl", rows


def targets(args, stem):
    """`[(out_path, [(row_without_scores, wav_path)])]` of the selected mode."""
    if args.decode:
        if args.data and len(args.decode) > 1:
            raise SystemExit("error: --data goes with a single --decode leaf")
        return [_decode_target(leaf, args.data, stem) for leaf in args.decode]
    if args.human:
        return [_human_target(d, stem) for d in args.human]
    if args.previous:
        return [_scp_target(d, "previous_turn.scp", f"previous_turn_{stem}_scores.jsonl")
                for d in args.previous]
    return [_context_target(d, stem) for d in args.context]


def _load(path):
    try:
        return load_audio_16k(path)
    except Exception as e:                                         # noqa: BLE001
        return e


def _score_all(waves, score_batch, batch_size):
    """Scores (dict) or exceptions, aligned with `waves`, batching clips of
    similar length; a failed batch is retried clip by clip."""
    out = [w if isinstance(w, Exception) else None for w in waves]
    order = sorted((i for i, w in enumerate(waves) if not isinstance(w, Exception)),
                   key=lambda i: len(waves[i]))
    for k in range(0, len(order), batch_size):
        idx = order[k:k + batch_size]
        try:
            for i, s in zip(idx, score_batch([waves[i] for i in idx])):
                out[i] = s
        except Exception:                                          # noqa: BLE001
            for i in idx:
                try:
                    out[i] = score_batch([waves[i]])[0]
                except Exception as e:                             # noqa: BLE001
                    out[i] = e
    return out


def run(args, stem, build_scorer):
    """Score the selected mode with `build_scorer(device) -> score_batch(waves)`
    (a list of 16 kHz arrays in, a list of score dicts out) and write the
    jsonl files. Returns the process exit status."""
    todo = []
    for out_path, rows in targets(args, stem):
        if out_path.is_file() and not args.overwrite:
            print(f"[skip] {out_path} already scored (--overwrite to redo)")
        else:
            todo.append((out_path, rows))
    if not todo:
        return 0
    score_batch = build_scorer(args.device)
    failed_total = 0
    with ThreadPoolExecutor(max_workers=max(1, args.decode_workers)) as pool:
        def submit(rows):
            return [pool.submit(_load, str(p)) for _, p in rows]
        pending = submit(todo[0][1])
        for n, (out_path, rows) in enumerate(todo):
            waves = [f.result() for f in pending]
            if n + 1 < len(todo):
                pending = submit(todo[n + 1][1])        # decode the next file meanwhile
            scores = _score_all(waves, score_batch, args.batch_size)
            out, failed = [], 0
            for (row, path), s in zip(rows, scores):
                if isinstance(s, Exception):
                    print(f"[warn] {path}: {type(s).__name__}: {s}", file=sys.stderr)
                    failed += 1
                else:
                    out.append(json.dumps({**row, **s}))
            tmp = out_path.with_name(out_path.name + ".tmp")
            tmp.write_text("\n".join(out) + ("\n" if out else ""))
            os.replace(tmp, out_path)
            print(f"[{stem}] {out_path}: {len(out)} scored, {failed} failed", flush=True)
            failed_total += failed
    return 1 if failed_total else 0
