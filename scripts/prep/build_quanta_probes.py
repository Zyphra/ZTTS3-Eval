#!/usr/bin/env python3
"""Build the quanta probe set `data/quanta_probes/en/`: teacher-forced minimal audio pairs, one narrow skill per
suite (`scripts/prep/quanta_catalog.py`), Kokoro-82M renderings (`utils/kokoro_pairs.py`), scored like
`data/lik_probes` by `scripts/score/score_likelihood.py --mode minimal_pairs`.

Three stages, built in `<out>.partial` and renamed to `<out>` at the end:

  plan      (.venv)          every quantum's `make(Random("<seed>:<quantum id>"), Quantum.candidates)` items, in order;
                             voices alternate within a quantum; -> plan.jsonl, plan_meta.json
  render    (Kokoro venv)    one shard of the plan (pairs whose index % n == i): `render_pair` with its gates
                             (vocab, multi_chunk, same_phonemes, override, no_span, context_drift); shard 0 also
                             renders the reference clips -> wavs/, rendered-<i>.jsonl
  finalize  (.venv)          after `scripts/prep/check_quanta_probes.py` (gate.jsonl): per quantum, the first
                             `Quantum.n` pairs (plan order) that rendered and passed the content gate -> pairs.jsonl,
                             provenance.json; the other candidates' wavs are deleted

    .venv/bin/python scripts/prep/build_quanta_probes.py plan --out data/quanta_probes/en
    HF_HUB_OFFLINE=1 ~/.venvs/kokoro/bin/python scripts/prep/build_quanta_probes.py render \\
        --out data/quanta_probes/en --shard 0/3 --threads 16          # and 1/3, 2/3 in parallel
    .venv/bin/python scripts/prep/check_quanta_probes.py --out data/quanta_probes/en
    .venv/bin/python scripts/prep/build_quanta_probes.py finalize --out data/quanta_probes/en

A quantum with fewer than --min-kept pairs is listed in provenance `thin` and left out of pairs.jsonl.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.atomic import write_json_atomic, write_text_atomic  # noqa: E402
from utils.kokoro_pairs import VOICES  # noqa: E402

SEED = 20261211


def _paths(out: str) -> tuple[Path, Path]:
    o = Path(out)
    if not o.is_absolute():
        o = REPO / o
    return o, o.with_name(o.name + ".partial")


def _repo_rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path.resolve())


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# ----------------------------------------------------------------------------- plan
def cmd_plan(args) -> int:
    from scripts.prep.quanta_catalog import QUANTA
    from utils.kokoro_pairs import hash_int

    out, part = _paths(args.out)
    if out.exists():
        sys.exit(f"refusing to overwrite existing {out}")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True)
    voices = args.voices.split(",")
    plan, counts = [], {}
    for q in QUANTA:
        items = q.make(random.Random(f"{args.seed}:{q.id}"), q.candidates)
        uids = [it["uid"] for it in items]
        if len(set(uids)) != len(uids):
            sys.exit(f"{q.id}: duplicate uids")
        counts[q.id] = len(items)
        for i, it in enumerate(items):
            pid = f"{q.id}__{it['uid']}"
            plan.append({**it, "pair_id": pid, "suite": q.id, "family": q.family, "check": q.check,
                         "source": "quanta_catalog", "voice": voices[i % len(voices)],
                         "ref_index": hash_int(pid) % args.refs_per_voice, "plan_index": i})
    write_text_atomic(str(part / "plan.jsonl"), "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in plan))
    write_json_atomic(str(part / "plan_meta.json"), {
        "seed": args.seed, "voices": voices, "refs_per_voice": args.refs_per_voice,
        "quanta": [{"id": q.id, "family": q.family, "title": q.title, "skill": q.skill, "check": q.check,
                    "n": q.n, "freq_regex": q.freq_regex, "planned": counts[q.id]} for q in QUANTA],
        "planned": datetime.datetime.now().isoformat(timespec="seconds"),
    }, indent=2, ensure_ascii=False)
    print(f"[quanta] plan: {len(plan)} candidate pairs over {len(QUANTA)} quanta -> {part}", flush=True)
    for q in QUANTA:
        print(f"  {q.id:<28} {q.check:<5} {counts[q.id]:>3}", flush=True)
    return 0


# ----------------------------------------------------------------------------- render
def cmd_render(args) -> int:
    from utils.genclient import save_wav_atomic
    from utils.kokoro_pairs import REF_TEXTS, SR, Synth, hash_int, pair_row, render_pair

    out, part = _paths(args.out)
    meta = json.loads((part / "plan_meta.json").read_text(encoding="utf-8"))
    plan = _read_jsonl(part / "plan.jsonl")
    i, n = (int(x) for x in args.shard.split("/"))
    mine = [p for k, p in enumerate(plan) if k % n == i]
    wav_dir, final_wavs = part / "wavs", out / "wavs"
    wav_dir.mkdir(exist_ok=True)
    t0 = time.time()
    synth = Synth(args.device, args.threads)
    if i == 0:
        refs = []
        for v in meta["voices"]:
            for j in range(meta["refs_per_voice"]):
                name = f"ref_{v}_{j}.wav"
                r = synth(REF_TEXTS[j], v, hash_int(f"{meta['seed']}:ref:{v}:{j}"))
                save_wav_atomic(r["audio"], SR, str(wav_dir / name))
                refs.append({"voice": v, "index": j, "text": REF_TEXTS[j], "wav": _repo_rel(final_wavs / name),
                             "dur_s": round(r["dur"], 3)})
        write_json_atomic(str(part / "refs.json"), refs, indent=2)
    lines, reasons = [], Counter()
    for k, p in enumerate(mine, 1):
        seed = hash_int(f"{meta['seed']}:{p['pair_id']}")
        r, reason = render_pair(synth, p, seed, args.max_context_drift)
        rec = {"pair_id": p["pair_id"], "status": reason or "ok",
               "drift": round(r["drift"], 4) if r and "drift" in r else None}
        if not reason:
            c_name, f_name = f"{p['pair_id']}.correct.wav", f"{p['pair_id']}.foil.wav"
            save_wav_atomic(r["cor"]["audio"], SR, str(wav_dir / c_name))
            save_wav_atomic(r["foi"]["audio"], SR, str(wav_dir / f_name))
            ref = f"ref_{p['voice']}_{p['ref_index']}.wav"
            rec["row"] = pair_row(p, r, seed, _repo_rel(final_wavs / c_name), _repo_rel(final_wavs / f_name),
                                  _repo_rel(final_wavs / ref))
        reasons[rec["status"]] += 1
        lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
        if k % 100 == 0 or k == len(mine):
            print(f"  shard {i}/{n}: {k}/{len(mine)} {dict(reasons)} ({time.time() - t0:.0f}s)", flush=True)
    write_text_atomic(str(part / f"rendered-{i}.jsonl"), "".join(lines))
    return 0


# ----------------------------------------------------------------------------- finalize
def cmd_finalize(args) -> int:
    out, part = _paths(args.out)
    if out.exists():
        sys.exit(f"refusing to overwrite existing {out}")
    meta = json.loads((part / "plan_meta.json").read_text(encoding="utf-8"))
    plan = _read_jsonl(part / "plan.jsonl")
    rendered = {r["pair_id"]: r for f in sorted(glob.glob(str(part / "rendered-*.jsonl")))
                for r in _read_jsonl(Path(f))}
    if len(rendered) != len(plan):
        sys.exit(f"rendered {len(rendered)} of {len(plan)} planned pairs: run every render shard first")
    gate = {g["pair_id"]: g for g in _read_jsonl(part / "gate.jsonl")}
    n_of = {q["id"]: q["n"] for q in meta["quanta"]}
    rows, per = [], defaultdict(Counter)
    kept = Counter()
    keep = ("plan_index", "ref_index", "family", "check", "band")
    for p in plan:
        qid = p["suite"]
        r = rendered[p["pair_id"]]
        if r["status"] != "ok":
            per[qid]["render:" + r["status"]] += 1
            continue
        g = gate.get(p["pair_id"])
        if g is None or not g["pass"]:
            per[qid]["gate:" + (g["reason"] if g else "missing")] += 1
            continue
        if kept[qid] >= n_of[qid]:
            per[qid]["surplus"] += 1
            continue
        kept[qid] += 1
        row = {**r["row"], "family": p["family"], "check": p["check"], "band": p.get("band"),
               "item": {k: v for k, v in p.items() if k not in r["row"] and k not in keep}}
        rows.append(row)
    thin = sorted(q for q in n_of if kept[q] < args.min_kept)
    rows = [r for r in rows if r["suite"] not in thin]
    keep_wavs = {Path(r[k]).name for r in rows for k in ("correct_audio", "foil_audio", "ref_audio")}
    for w in (part / "wavs").iterdir():
        if w.name not in keep_wavs and not w.name.startswith("ref_"):
            w.unlink()
    write_text_atomic(str(part / "pairs.jsonl"), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    write_json_atomic(str(part / "provenance.json"), {
        "set": "quanta_probes", "lang": "en",
        "description": "Teacher-forced minimal audio pairs, one narrow skill per suite (scripts/prep/quanta_catalog.py);"
                       " Kokoro-82M renderings (utils/kokoro_pairs.py) that passed the render gates and the content "
                       "gate (scripts/prep/check_quanta_probes.py); scored by scripts/score/score_likelihood.py "
                       "--mode minimal_pairs --pairs-jsonl data/quanta_probes/en/pairs.jsonl.",
        "builder": "scripts/prep/build_quanta_probes.py", "seed": meta["seed"], "voices": meta["voices"],
        "refs": json.loads((part / "refs.json").read_text(encoding="utf-8")),
        "quanta": [{**q, "kept": kept[q["id"]], "dropped": dict(per[q["id"]])} for q in meta["quanta"]],
        "thin": thin, "min_kept": args.min_kept, "n_pairs": len(rows),
        "gate": json.loads((part / "gate_meta.json").read_text(encoding="utf-8")),
        "built": datetime.date.today().isoformat(),
    }, indent=2, ensure_ascii=False)
    os.replace(part, out)
    print(f"[quanta] wrote {out}: {len(rows)} pairs, {len(n_of) - len(thin)} quanta, thin={thin}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "render", "finalize"):
        s = sub.add_parser(name)
        s.add_argument("--out", default="data/quanta_probes/en")
        if name == "plan":
            s.add_argument("--seed", type=int, default=SEED)
            s.add_argument("--voices", default=VOICES)
            s.add_argument("--refs-per-voice", type=int, default=6)
        if name == "render":
            s.add_argument("--shard", default="0/1", help="i/n: render plan pairs whose index %% n == i")
            s.add_argument("--max-context-drift", type=float, default=0.3)
            s.add_argument("--device", default="cpu")
            s.add_argument("--threads", type=int, default=16)
        if name == "finalize":
            s.add_argument("--min-kept", type=int, default=40)
    args = ap.parse_args()
    return {"plan": cmd_plan, "render": cmd_render, "finalize": cmd_finalize}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
