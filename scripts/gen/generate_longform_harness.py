#!/usr/bin/env python
"""Long-form generation through the system-neutral default harness.

    python scripts/gen/generate_longform_harness.py --sys <system> \
        --set <oration_ref> --lang en [--gpu N] [--port P] [--overwrite]

Policy (identical for every system): split each item's target text into
sentence units (`utils.longform_harness.plan`, <= MAX_CHARS characters,
abbreviation-safe), synthesize every unit as its own request with the item's
prompt, carry no context across requests, and concatenate the units with a
fixed PAUSE_MS of silence.

The harness never talks to a model itself. It writes a unit-level set in the
standard layout (text / prompt_text / prompt_wav.scp, uttids `<uttid>__u<kkk>`,
prompt paths shared with the parent item) to
    data/<set>/<lang>/_units/<sys>/<lang>/
runs the system's own generator on it (scripts/gen/run_system.sh --task
<set>/<lang>/_units/<sys> --test-set <lang>), which writes unit wavs to
    <out_root>/<sys>/_longform_units/<set>/<lang>/_units/<sys>/<lang>/wavs/
and stitches them into
    <out_root>/<sys>/<set>/<lang>/wavs/<uttid>.wav
with <out_root>/<sys>/<set>/<lang>/harness.json recording the harness spec, the
generator's gen_meta and, per item, unit texts, unit durations and offsets.

Idempotent: an item whose stitched wav exists and has a harness.json record is
skipped (the generators also skip unit wavs that already exist). An item with a
missing unit is not stitched; it is reported and the run exits non-zero.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from utils.longform_harness import HARNESS_VERSION, plan, spec, stitch  # noqa: E402
from utils.scp import load_scp, load_scp_items  # noqa: E402

MAX_CHARS = 400
PAUSE_MS = 250
#: Seed recorded in the spec and forwarded to scripts/gen/run_system.sh: zonos2*
#: and zonos3* take it; kokoro is deterministic (seed 0 only); vLLM-Omni systems
#: run at their unseeded server defaults.
SEED = 0


def system_name(value):
    """A name utils/roster.py knows (a roster system or any omni_<key>)."""
    rc = subprocess.call([sys.executable, str(REPO / "utils" / "roster.py"), "known", value])
    if rc == 0:
        return value
    raise argparse.ArgumentTypeError(f"unknown system {value!r}: a roster system or omni_<key>")


def unit_uttid(uttid, k):
    return f"{uttid}__u{k:03d}"


def write_atomic(path, content):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def write_unit_set(unit_dir, items):
    """Unit-level set for `items` [(uttid, text, prompt_wav, prompt_text, lang)].

    Returns {uttid: [unit text, ...]} in plan order.
    """
    os.makedirs(unit_dir, exist_ok=True)
    plans, text, wav, ptext = {}, [], [], []
    for uttid, target, prompt_wav, prompt_text, lang in items:
        units = plan(target, lang, MAX_CHARS)
        if not units:
            raise ValueError(f"{uttid}: empty plan (no text)")
        plans[uttid] = units
        for k, unit in enumerate(units):
            u = unit_uttid(uttid, k)
            text.append(f"{u} {unit}\n")
            wav.append(f"{u} {prompt_wav}\n")
            ptext.append(f"{u} {prompt_text}\n")
    write_atomic(os.path.join(unit_dir, "text"), "".join(text))
    write_atomic(os.path.join(unit_dir, "prompt_wav.scp"), "".join(wav))
    write_atomic(os.path.join(unit_dir, "prompt_text"), "".join(ptext))
    return plans


def generator_cmd(sys_name, task, lang, unit_out_root, gpu, port, overwrite, seed=SEED):
    """(argv, env) running scripts/gen/run_system.sh on the unit set."""
    argv = ["bash", "scripts/gen/run_system.sh", "--sys", sys_name, "--task", task,
            "--test-set", lang, "--out-root", unit_out_root, "--seed", str(seed)]
    if gpu is not None:
        argv += ["--gpu", str(gpu)]
    if port is not None:
        argv += ["--port", str(port)]
    if sys_name.startswith("zonos3"):
        # Units are <= MAX_CHARS characters; the frame cap (15 Hz) is over 3x the
        # longest unit's audio: en ~13 chars/s -> 1350 frames (90 s); zh ~4 chars/s -> 4200 (280 s).
        argv += ["--max-tokens", "1350" if lang == "en" else "4200"]
    if overwrite:
        argv += ["--overwrite", "true"]
    return argv, dict(os.environ)


def stitch_item(uttid, units, unit_wav_dir, dst):
    """Stitch one item's unit wavs (plan order) into `dst`; return its record.

    Raises FileNotFoundError naming every missing unit, ValueError on a
    sample-rate mismatch. `dst` is written atomically.
    """
    paths = [os.path.join(unit_wav_dir, unit_uttid(uttid, k) + ".wav")
             for k in range(len(units))]
    missing = [os.path.basename(p) for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)}/{len(paths)} units missing: "
                                + " ".join(missing))
    pieces, sr = [], None
    for k, p in enumerate(paths):
        w, rate = sf.read(p, dtype="float32", always_2d=True)
        if sr is None:
            sr = rate
        elif rate != sr:
            raise ValueError(f"unit {k} is {rate} Hz, unit 0 is {sr} Hz")
        pieces.append(w.mean(axis=1))
    wave, starts = stitch(pieces, sr, PAUSE_MS)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = f"{dst}.tmp{os.getpid()}.wav"
    sf.write(tmp, wave, sr, subtype="PCM_16")
    os.replace(tmp, dst)
    return {"n_units": len(units), "sr": sr,
            "duration_s": round(len(wave) / sr, 3),
            "units": [{"k": k, "text": t, "n_chars": len(t),
                       "start_s": round(s / sr, 3),
                       "duration_s": round(len(p) / sr, 3)}
                      for k, (t, s, p) in enumerate(zip(units, starts, pieces))]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sys", required=True, type=system_name,
                    help="a roster system (assets/roster.json) or omni_<scripts/gen/omni_models.sh key>")
    ap.add_argument("--set", required=True, help="set name, e.g. oration_clean")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--port", type=int, default=None, help="TTS server port")
    ap.add_argument("--overwrite", action="store_true",
                    help="regenerate every unit and re-stitch every item")
    ap.add_argument("--out-root", default="results", help="results root (default results)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N items")
    ap.add_argument("--seed", type=int, default=SEED,
                    help=f"sampling seed for scripts/gen/run_system.sh (default {SEED})")
    args = ap.parse_args(argv)
    os.chdir(REPO)  # the generators and scp paths are repo-relative

    data_dir = os.path.join("data", args.set, args.lang)
    for name in ("text", "prompt_wav.scp", "prompt_text"):
        if not os.path.isfile(os.path.join(data_dir, name)):
            ap.error(f"no {name} in {data_dir}")
    texts = load_scp_items(os.path.join(data_dir, "text"))
    prompts = load_scp(os.path.join(data_dir, "prompt_wav.scp"))
    ptexts = load_scp(os.path.join(data_dir, "prompt_text"))
    if args.limit > 0:
        texts = texts[:args.limit]
    lacking = [u for u, _ in texts if u not in prompts or u not in ptexts]
    if lacking:
        ap.error(f"{len(lacking)} items lack a prompt wav/text, e.g. {lacking[0]}")

    leaf = os.path.join(args.out_root, args.sys, args.set, args.lang)
    wav_dir = os.path.join(leaf, "wavs")
    meta_path = os.path.join(leaf, "harness.json")
    the_spec = {**spec(MAX_CHARS, PAUSE_MS, args.seed, args.lang), "split": "sentence",
                "unit_uttid": "<uttid>__u<kkk>"}
    meta = {"spec": the_spec, "system": args.sys, "set": args.set, "lang": args.lang,
            "items": {}}
    if os.path.exists(meta_path) and not args.overwrite:
        with open(meta_path, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("spec") != the_spec:
            sys.exit(f"error: {meta_path} was written by a different harness "
                     f"({old.get('spec', {}).get('harness_version')}, now {HARNESS_VERSION}); "
                     "rerun with --overwrite to regenerate")
        meta["items"] = old.get("items", {})

    pending = [(u, t, prompts[u], ptexts[u], args.lang) for u, t in texts
               if args.overwrite or u not in meta["items"]
               or not os.path.exists(os.path.join(wav_dir, u + ".wav"))]
    print(f"[harness] {args.sys} {args.set}/{args.lang}: {len(texts) - len(pending)} done, "
          f"{len(pending)} to generate ({HARNESS_VERSION}, <= {MAX_CHARS} chars, "
          f"{PAUSE_MS} ms pause)")
    if not pending:
        return 0

    # Per-system unit set: two systems on the same set never share (or race on) it.
    task = f"{args.set}/{args.lang}/_units/{args.sys}"
    unit_dir = os.path.join("data", task, args.lang)
    unit_out_root = os.path.join(args.out_root, args.sys, "_longform_units")
    unit_wav_dir = os.path.join(unit_out_root, task, args.lang, "wavs")
    plans = write_unit_set(unit_dir, pending)
    n_units = sum(len(v) for v in plans.values())
    print(f"[harness] unit set {unit_dir}: {n_units} units for {len(plans)} items")

    cmd, env = generator_cmd(args.sys, task, args.lang, unit_out_root,
                             args.gpu, args.port, args.overwrite, args.seed)
    print("[harness] " + " ".join(cmd), flush=True)
    gen_rc = subprocess.call(cmd, env=env)
    if gen_rc != 0:
        print(f"[harness] WARNING: generator exited {gen_rc}; stitching complete items",
              file=sys.stderr)
    gen_meta_path = os.path.join(os.path.dirname(unit_wav_dir), "gen_meta.json")
    if os.path.exists(gen_meta_path):
        with open(gen_meta_path, encoding="utf-8") as f:
            meta["generator_meta"] = json.load(f)
    meta["generator"] = " ".join(cmd)

    failed = []
    for uttid, units in plans.items():
        try:
            rec = stitch_item(uttid, units, unit_wav_dir, os.path.join(wav_dir, uttid + ".wav"))
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            failed.append(uttid)
            meta["items"].pop(uttid, None)
            print(f"[harness] FAIL {uttid}: {e}", file=sys.stderr)
            continue
        meta["items"][uttid] = rec
        print(f"[harness] {uttid}: {rec['n_units']} units -> {rec['duration_s']:.1f} s")
    meta["items"] = {u: meta["items"][u] for u, _ in load_scp_items(
        os.path.join(data_dir, "text")) if u in meta["items"]}
    os.makedirs(leaf, exist_ok=True)
    write_atomic(meta_path, json.dumps(meta, indent=1, ensure_ascii=False) + "\n")

    # The unit set is derived and per-run; the unit wavs persist for resumes.
    shutil.rmtree(unit_dir, ignore_errors=True)
    for d in (os.path.dirname(unit_dir), os.path.dirname(os.path.dirname(unit_dir))):
        try:
            os.rmdir(d)
        except OSError:
            break
    if failed:
        print(f"[harness] {len(failed)}/{len(plans)} items FAILED (missing units): "
              + " ".join(failed), file=sys.stderr)
        return 1
    if gen_rc != 0:
        print(f"[harness] generator exited {gen_rc}, but every item has all its units",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
