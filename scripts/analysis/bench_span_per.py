#!/usr/bin/env python3
"""Known-answer checks of the word-bank graders (`irregular`, `pseudoword`, `phoneseq`).

Kokoro-82M says every bank item's sentence with the target word forced to a known reading
(phoneme override), and those clips are scored by the graders themselves, as if they were a
system's output:

  irregular             `canon` (the established reading) and `foil` (the spelling-rule
                        misreading): the forced choice must answer `canonical` and `foil`.
  pseudoword, phoneseq  `right` (the gold reading) must pass; `v` (one vowel replaced), `k` (one
                        consonant replaced) and `d` (one consonant dropped; for phoneseq, one of
                        its cluster) must fail.

Every variant is rendered in two voices. A third check runs the span grader on human speech:
words humans said (exemplar clips of `word:` classes in results/_gop_bench/exc/selected.jsonl)
against the reading misaki's gold lexicon gives them.

    B=results/_gop_bench/pronsets/kbench
    .venv/bin/python scripts/analysis/bench_span_per.py plan --out $B
    HF_HUB_OFFLINE=1 ~/.venvs/kokoro/bin/python scripts/analysis/bench_span_per.py render --out $B --device cuda
    .venv/bin/python scripts/analysis/bench_span_per.py score --out $B          # one GPU, minutes
    .venv/bin/python scripts/analysis/bench_span_per.py human --out $B          # one GPU, minutes
    .venv/bin/python scripts/analysis/bench_span_per.py report --out $B         # CPU
        -> assets/gop/bench_span_kokoro_en.json, bench_irregular_kokoro_en.json, bench_span_human_en.json

Rules, fixed before any number (2026-12-12):
  IRREGULAR_RULE  a word is gradable iff, in both voices, its canonical rendering grades
                  `canonical` and its foil rendering grades `foil`.
  SPAN_RULE       words sorted, even index = dev, odd = test. The shipped pass rule (span PER <=
                  0.25 and no GOP-SF-PC flag) stays unless the rule of `RULE_GRID` with the best
                  dev balanced accuracy (known-right pass rate and the mean known-wrong fail rate
                  over edit kinds, averaged) beats it on test with a paired word bootstrap whose
                  2.5th percentile is > 0, while keeping the human bar.
  HUMAN_BAR       2.5th percentile of the human pass rate (bootstrap over words) >= 0.85.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.pron_neighbours import (C_ALL, NEAR, UNITS, V_ALL, VOICING, VOWELS, near_change,  # noqa: E402,F401
                                   neighbour_margin, one_edit_neighbours, phones)

#: The two bench voices; `ZTTS3_BENCH_VOICES=a,b` renders and scores other ones (a held-out check of words that
#: were selected on the first two: scripts/analysis/span_ceiling.py).
VOICES = tuple(os.environ.get("ZTTS3_BENCH_VOICES", "af_heart,am_michael").split(","))
SETS = {"irregular": ("canon", "foil"), "pseudoword": ("right", "v", "k", "d"),
        "phoneseq": ("right", "v", "k", "d")}
REDUCED = {"ə", "ə˞"}
#: One-phone errors far enough from the gold to be wrong in any accent: a vowel goes to the other
#: end of the vowel space, a consonant changes place (stops, fricatives, nasals) or class (glides).
VOWEL_SWAP = {"i": "ɑ", "ɪ": "ɑ", "eɪ": "u", "ɛ": "u", "æ": "u", "ɑ": "i", "ɔ": "i", "oʊ": "i",
              "ʊ": "æ", "u": "æ", "ʌ": "i", "ə": "i", "ə˞": "i", "ɜ˞": "i", "aɪ": "u", "aʊ": "i",
              "ɔɪ": "u", "e": "u", "o": "i", "a": "u"}
CONS_SWAP = {"p": "k", "b": "ɡ", "t": "p", "d": "b", "k": "t", "ɡ": "d", "f": "s", "v": "z",
             "θ": "s", "ð": "z", "s": "f", "z": "v", "ʃ": "s", "ʒ": "z", "h": "w", "m": "n",
             "n": "m", "ŋ": "m", "l": "w", "ɹ": "l", "w": "l", "j": "l", "t͡ʃ": "k", "d͡ʒ": "ɡ"}
PASS_MAX_PER = 0.25
RULE_GRID = [(t, flag) for t in (0.0, 0.10, 0.15, 0.20, 0.25, 0.34) for flag in (True, False)]
HUMAN_BAR = 0.85
N_BOOT = 2000


def _pick(cands: list[int], key: str) -> int:
    return cands[int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % len(cands)]


def make_edit(ipa: str, kind: str, key: str, cluster: str | None = None) -> dict | None:
    """One-phone error of `ipa`: `{ipa, kind, pos, from, to}` or None when the word has no phone
    of that kind. `v`: a full vowel (a reduced one only when there is no other) -> `VOWEL_SWAP`;
    `k`: a consonant -> `CONS_SWAP`; `d`: a consonant dropped, taken from the consonant run named
    by `cluster` when it is found, else from the longest run, else any consonant."""
    ph = phones(ipa)
    vow = [i for i, p in enumerate(ph) if p in VOWELS]
    con = [i for i, p in enumerate(ph) if p not in VOWELS]
    if kind == "v":
        cands = [i for i in vow if ph[i] not in REDUCED] or vow
        if not cands:
            return None
        i = _pick(cands, key)
        new = ph[:i] + [VOWEL_SWAP[ph[i]]] + ph[i + 1:]
        to = VOWEL_SWAP[ph[i]]
    elif kind == "k":
        cands = [i for i in con if ph[i] in CONS_SWAP]
        if not cands:
            return None
        i = _pick(cands, key)
        new = ph[:i] + [CONS_SWAP[ph[i]]] + ph[i + 1:]
        to = CONS_SWAP[ph[i]]
    else:
        runs, cur = [], []
        for i in con + [-1]:
            if cur and i == cur[-1] + 1:
                cur.append(i)
            else:
                if cur:
                    runs.append(cur)
                cur = [i]
        cands = []
        if cluster:
            want = phones(cluster.split("+")[0])
            for s in range(len(ph) - len(want) + 1):
                if ph[s:s + len(want)] == want:
                    cands = [i for i in range(s, s + len(want)) if ph[i] not in VOWELS]
                    break
        if not cands and runs:
            cands = max(runs, key=len) if len(max(runs, key=len)) > 1 else con
        if not cands or len(ph) < 3:
            return None
        i = _pick(cands, key)
        new, to = ph[:i] + ph[i + 1:], ""
    return {"ipa": "".join(new), "kind": kind, "pos": i, "from": ph[i], "to": to}


NB_GRID = (-8.0, -5.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0)


def load_items(data_root: Path, fam: str) -> list[dict]:
    prov = json.loads((data_root / f"{fam}_clean" / "en" / "provenance.json").read_text(encoding="utf-8"))
    return [it for it in prov["items"] if not it.get("ungraded")]


# ----------------------------------------------------------------------------- plan
def cmd_plan(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for fam in args.sets:
        for it in load_items(Path(args.data_root), fam):
            base = {"set": fam, "uttid": it["uttid"], "word": it["word"], "text": it["text"],
                    "span": it["span"], "invented": it.get("arm") == "pseudoword"}
            if fam == "irregular":
                # `stress` / `foil_stress` (a names item): the stressed vowel of each reading, given by its author
                rows.append({**base, "variant": "canon", "ipa": it["canonical_ipa"], "nucleus": it.get("stress")})
                rows.append({**base, "variant": "foil", "ipa": it["foil_ipa"], "nucleus": it.get("foil_stress")})
                continue
            rows.append({**base, "variant": "right", "ipa": it["canonical_ipa"]})
            accepted = {"".join(phones(a)) for a in it.get("accepted_ipa", [it["canonical_ipa"]])}
            for kind in ("" if args.right_only else "vkd"):
                e = make_edit(it["canonical_ipa"], kind, f"{fam}:{it['uttid']}:{kind}", it.get("cluster"))
                if e is None or e["ipa"] in accepted:
                    continue
                rows.append({**base, "variant": kind, "ipa": e["ipa"],
                             "edit": {k: e[k] for k in ("pos", "from", "to")}})
    (out / "plan.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                    encoding="utf-8")
    c = collections.Counter((r["set"], r["variant"]) for r in rows)
    print(f"[plan] {len(rows)} readings x {len(VOICES)} voices -> {out / 'plan.jsonl'}")
    for k in sorted(c):
        print(f"   {k[0]:<11} {k[1]:<6} {c[k]}")


# ----------------------------------------------------------------------------- render (Kokoro venv)
def cmd_render(args):
    import numpy as np
    import soundfile as sf

    from utils.kokoro_pairs import SR, Synth, add_stress, ipa_to_misaki, override, stressed_nucleus

    out = Path(args.out)
    plan = [json.loads(ln) for ln in (out / "plan.jsonl").read_text(encoding="utf-8").splitlines() if ln]
    k, n = (int(x) for x in args.shard.split("/"))
    synth = Synth(args.device, args.threads)
    nucleus, log, done = {}, [], 0
    for idx, r in enumerate(plan):
        if idx % n != k:
            continue
        if r["word"] not in nucleus:      # the stressed vowel of the dictionary reading; first vowel when unknown
            nucleus[r["word"]] = 0 if r["invented"] else (stressed_nucleus(synth.word_ps(r["word"])) or 0)
        ps = add_stress(ipa_to_misaki(r["ipa"]), r["nucleus"] if r.get("nucleus") is not None else nucleus[r["word"]])
        bad = sorted({c for c in ps if c not in synth.vocab and c != "ˈ"})
        for vi, voice in enumerate(VOICES):
            wav = out / r["set"] / f"{r['variant']}.{voice}" / "wavs" / f"{r['uttid']}.wav"
            row = {"set": r["set"], "uttid": r["uttid"], "variant": r["variant"], "voice": voice, "ps": ps}
            if bad:
                log.append({**row, "error": f"vocab {bad}"})
                continue
            if wav.exists():
                continue
            res = synth(override(r["text"], r["span"], ps), voice, 1000 + 2 * idx + vi)
            forced = any(t["ps"] == ps for t in res["tokens"])
            log.append({**row, "forced": forced, "chunks": res["chunks"], "dur": round(res["dur"], 3)})
            if not forced or res["chunks"] != 1:
                continue
            wav.parent.mkdir(parents=True, exist_ok=True)
            tmp = str(wav) + ".tmp.wav"
            sf.write(tmp, res["audio"].astype(np.float32), SR)
            os.replace(tmp, wav)
            done += 1
        if idx % 200 == 0:
            print(f"[render] {idx}/{len(plan)} ({done} clips)", flush=True)
    with open(out / f"render_log.{k}of{n}.jsonl", "a", encoding="utf-8") as fh:
        fh.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in log)
    print(f"[render] shard {k}/{n}: {done} clips written, "
          f"{sum(1 for x in log if x.get('error') or x.get('forced') is False)} dropped", flush=True)


# ----------------------------------------------------------------------------- score (.venv, GPU)
def cmd_score(args):
    from scripts.score import score_irregular, score_phoneseq, score_pseudoword
    from utils.atomic import write_text_atomic
    from utils.pron import PronScorer

    out = Path(args.out)
    cfg = str(REPO / "assets" / "gop" / "config_en.json")
    from utils.pron_span import context_lexicon, seed_context

    scorer = PronScorer(config_path=cfg, device=args.device, lang="en")
    for fam in args.sets:
        seed_context(scorer, None if fam == "irregular" else context_lexicon())   # as each live scorer reads
        data = Path(args.data_root) / f"{fam}_clean" / "en"
        for leaf in sorted((out / fam).glob("*.*")):
            if not (leaf / "wavs").is_dir():
                continue
            if fam == "irregular":
                rows, evid, n_exp, n_ung = score_irregular.score_leaf(data, leaf, scorer)
                txt = score_irregular.render_irregular(rows, n_exp, score_irregular.config_line(cfg), n_ung)
                name = "irregular"
            else:
                mod = score_pseudoword if fam == "pseudoword" else score_phoneseq
                rows, evid, n_exp = mod.score_leaf(data, leaf, scorer)
                render = mod.render_pseudoword if fam == "pseudoword" else mod.render_phoneseq
                txt = render(rows, n_exp, "bench")
                name = fam
            write_text_atomic(str(leaf / f"{name}.jsonl"),
                              "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in evid))
            write_text_atomic(str(leaf / f"{name}.txt"), txt)
            acc = sum(1 for r in rows if r["ok"]) / max(1, len(rows))
            print(f"[score] {fam}/{leaf.name}: ok {acc:.3f} ({len(rows)})", flush=True)


# ----------------------------------------------------------------------------- neighbours (.venv, GPU)
def cmd_neighbours(args):
    """`neighbour_margin` of every clip of the span-set bench leaves -> <leaf>/neighbours.jsonl."""
    from utils.pron import PronScorer, load_audio_16k

    out = Path(args.out)
    from utils.pron_span import span_scorer

    scorer = span_scorer(str(REPO / "assets" / "gop" / "config_en.json"), args.device)
    for fam in args.sets:
        if fam == "irregular":
            continue
        items = load_items(Path(args.data_root), fam)
        for leaf in sorted((out / fam).glob("*.*")):
            rows = []
            for it in items:
                wav_p = leaf / "wavs" / f"{it['uttid']}.wav"
                if not wav_p.is_file():
                    continue
                _z, lp = scorer.posteriors(load_audio_16k(wav_p))
                m, nb, fm, fnb = neighbour_margin(scorer, lp, it["text"], it["span"],
                                                  list(it.get("accepted_ipa") or [it["canonical_ipa"]]))
                rows.append({"uttid": it["uttid"], "nb_margin": m, "nb": nb, "far_margin": fm, "far_nb": fnb})
            (leaf / "neighbours.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                                   encoding="utf-8")
            ok = [r["nb_margin"] for r in rows if r["nb_margin"] is not None]
            print(f"[neighbours] {fam}/{leaf.name}: {len(ok)} clips, median margin "
                  f"{sorted(ok)[len(ok) // 2] if ok else None}, share > 0: "
                  f"{sum(v > 0 for v in ok) / max(1, len(ok)):.3f}", flush=True)


# ----------------------------------------------------------------------------- human (.venv, GPU)
def cmd_human(args):
    from scripts.prep.mine_pron_exemplars import load_exemplar_audio
    from utils.phone_fold import apply_fold, fold_phones
    from scripts.prep.build_phoneseq_bank import bank_ipa
    from utils.pron import PronScorer
    from utils.pron_span import span_ctc_metrics

    out = Path(args.out)
    lex = json.loads(Path(args.lexicon).read_text(encoding="utf-8"))
    bank = {it["word"].lower(): it["canonical_ipa"] for fam in ("pseudoword", "phoneseq")
            for it in load_items(Path(args.data_root), fam) if it.get("arm") != "pseudoword"}
    by_word = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(REPO / "results" / "_gop_bench" / "exc" / "selected.jsonl", encoding="utf-8") as fh:
        for ln in fh:
            if '"word:' not in ln:
                continue
            r = json.loads(ln)
            w = r["cls"][5:]
            # the lexicon reading in the banks' notation (r-coloured vowels as one phone, flap as t): written
            # as schwa + r, every "-er" word failed by construction (2026-12-12, 126 of 700 words)
            ipa = bank.get(w) or (bank_ipa(lex[w]) if isinstance(lex.get(w), str) else None)
            if not ipa or not r.get("span") or (w not in bank and len(fold_phones(ipa)) < 4):
                continue
            lst = by_word[w][r["corpus"]]
            if len(lst) < args.per_word and r["speaker"] not in {x["speaker"] for x in lst}:
                lst.append({**r, "gold_ipa": ipa})
    words = sorted(by_word, key=lambda w: (w not in bank, hashlib.sha256(w.encode()).hexdigest()))
    words = words[:args.max_words]
    scorer = PronScorer(config_path=str(REPO / "assets" / "gop" / "config_en.json"), device=args.device, lang="en")
    n = 0
    with open(out / "human.jsonl", "w", encoding="utf-8") as fo:
        for w in words:
            for corpus, recs in by_word[w].items():
                for r in recs:
                    try:
                        z, lp = scorer.posteriors(load_exemplar_audio(r))
                        m = apply_fold(span_ctc_metrics(z, lp, scorer,
                                                        scorer.canonical(r["text"], tuple(r["span"]), r["gold_ipa"])))
                        nbm, nb, fm, fnb = neighbour_margin(scorer, lp, r["text"], r["span"], [r["gold_ipa"]])
                    except Exception as e:               # an unreadable clip is counted, not hidden
                        fo.write(json.dumps({"word": w, "corpus": corpus, "error": repr(e)[:200]}) + "\n")
                        continue
                    fo.write(json.dumps({"word": w, "corpus": corpus, "speaker": r["speaker"], "key": r["key"],
                                         "nb_margin": nbm, "nb": nb, "far_margin": fm, "far_nb": fnb,
                                         "in_bank": w in bank, "span_per": m["span_per"],
                                         "span_per_strict": m["span_per_strict"], "flagged": bool(m["flagged"]),
                                         "n_phones": m.get("n_phones"), "dec": m["decoded_ipa"],
                                         "gold": m["target_ipa"]}, ensure_ascii=False) + "\n")
                    n += 1
            fo.flush()                                   # a job cut short keeps what it measured
            if n and n % 500 < len(VOICES):
                print(f"[human] {n} clips", flush=True)
    print(f"[human] {n} clips of {len(words)} words -> {out / 'human.jsonl'}", flush=True)


# ----------------------------------------------------------------------------- report (CPU)
def _boot(by_word: dict, stat, n_boot: int = N_BOOT) -> list[float]:
    """`[value, 2.5th, 97.5th]` of `stat(words)` under a bootstrap over the words of `by_word`."""
    import numpy as np

    ws = sorted(by_word)
    rng = np.random.default_rng(0)
    draws = [stat([ws[i] for i in rng.integers(len(ws), size=len(ws))]) for _ in range(n_boot)]
    draws = [d for d in draws if d is not None]
    return [round(float(stat(ws)), 4), round(float(np.percentile(draws, 2.5)), 4),
            round(float(np.percentile(draws, 97.5)), 4)]


def _rate(rows, pred):
    return sum(1 for r in rows if pred(r)) / len(rows) if rows else None


def _ok(r, rule):
    t, flag = rule
    return r["span_per"] <= t and not (flag and r["flagged"])


def cmd_report(args):
    import datetime

    from utils.atomic import write_json_atomic

    out, assets = Path(args.out), Path(args.assets_out)
    assets.mkdir(parents=True, exist_ok=True)
    logs = [json.loads(ln) for p in sorted(out.glob("render_log.*.jsonl"))
            for ln in p.read_text(encoding="utf-8").splitlines() if ln]
    dropped = collections.Counter((x["set"], "vocab" if x.get("error") else "not_forced")
                                  for x in logs if x.get("error") or x.get("forced") is False
                                  or x.get("chunks", 1) != 1)
    today = datetime.date.today().isoformat()

    def leaf_rows(fam, name):
        rows = collections.defaultdict(dict)        # (variant, voice) -> uttid -> row
        for leaf in sorted((out / fam).glob("*.*")):
            p = leaf / f"{name}.jsonl"
            if p.is_file():
                variant, voice = leaf.name.split(".", 1)
                for ln in p.read_text(encoding="utf-8").splitlines():
                    if ln:
                        e = json.loads(ln)
                        rows[(variant, voice)][e["uttid"]] = e
        return rows

    # ---- irregular: the gradability of every word
    if (out / "irregular").is_dir():
        rows = leaf_rows("irregular", "irregular")
        items = load_items(Path(args.data_root), "irregular")
        words, per_voice = {}, collections.defaultdict(lambda: [0, 0])
        for it in items:
            v = {}
            for voice in VOICES:
                c, f = rows[("canon", voice)].get(it["uttid"]), rows[("foil", voice)].get(it["uttid"])
                if c is None or f is None:
                    v[voice] = None
                    continue
                v[voice] = [c["pred"], f["pred"]]
                per_voice[voice][0] += int(c["pred"] == "canonical" and f["pred"] == "foil")
                per_voice[voice][1] += 1
            heard = [x for x in v.values() if x is not None]
            words[it["word"]] = {"uttid": it["uttid"], "category": it.get("category"), "preds": v,
                                 "gradable": bool(len(heard) == len(VOICES)
                                                  and all(x == ["canonical", "foil"] for x in heard)),
                                 "rendered": len(heard)}
        res = {"date": today, "rule": "a word is gradable iff, in both voices, its canonical rendering grades "
                                      "`canonical` and its foil rendering grades `foil`",
               "voices": list(VOICES), "n_words": len(words),
               "n_gradable": sum(w["gradable"] for w in words.values()),
               "n_not_rendered_in_both_voices": sum(w["rendered"] < len(VOICES) for w in words.values()),
               "pairs_right_by_voice": {v: f"{h}/{t}" for v, (h, t) in per_voice.items()},
               "canonical_heard_canonical": _rate([e for (var, _), d in rows.items() if var == "canon"
                                                   for e in d.values()], lambda e: e["pred"] == "canonical"),
               "foil_heard_foil": _rate([e for (var, _), d in rows.items() if var == "foil" for e in d.values()],
                                        lambda e: e["pred"] == "foil"),
               "not_gradable": {w: d for w, d in sorted(words.items()) if not d["gradable"]},
               "render_dropped": {k[1]: n for k, n in dropped.items() if k[0] == "irregular"}}
        write_json_atomic(str(assets / "bench_irregular_kokoro_en.json"), res, indent=1, ensure_ascii=False)
        print(f"[report] irregular: {res['n_gradable']}/{res['n_words']} gradable; canonical heard "
              f"{res['canonical_heard_canonical']:.3f}, foil heard {res['foil_heard_foil']:.3f}")

    # ---- span graders
    human = [json.loads(ln) for ln in (out / "human.jsonl").read_text(encoding="utf-8").splitlines()
             if ln] if (out / "human.jsonl").is_file() else []
    human_ok = [r for r in human if "error" not in r]
    hw = collections.defaultdict(list)
    for r in human_ok:
        hw[r["word"]].append(r)

    def human_pass(rule, ws=None):
        sel = [r for w in (ws if ws is not None else hw) for r in hw[w]]
        return _rate(sel, lambda r: _ok(r, rule))

    shipped = (PASS_MAX_PER, True)
    span = {"date": today, "voices": list(VOICES), "shipped_rule": {"max_per": PASS_MAX_PER, "flag": True},
            "sets": {}}
    for fam in ("pseudoword", "phoneseq"):
        if not (out / fam).is_dir():
            continue
        rows = leaf_rows(fam, fam)
        items = {it["uttid"]: it for it in load_items(Path(args.data_root), fam)}
        # an invented word's stratum where the set has strata (the rebuilt bank), else its arm
        group = (lambda it: it.get("stratum") or it["arm"]) if fam == "pseudoword" else (lambda it: it["tier"])
        bw = collections.defaultdict(lambda: collections.defaultdict(list))      # word -> variant -> rows
        for (variant, _voice), d in rows.items():
            for u, e in d.items():
                bw[items[u]["word"]][variant].append(e)
        kinds = [k for k in "vkd" if any(k in v for v in bw.values())]

        def right(rule, ws):
            return _rate([e for w in ws for e in bw[w]["right"]], lambda e: _ok(e, rule))

        def wrong(rule, ws, kind):
            return _rate([e for w in ws for e in bw[w][kind]], lambda e: not _ok(e, rule))

        def bal(rule, ws):
            parts = [right(rule, ws)] + [sum(x for x in (wrong(rule, ws, k) for k in kinds)
                                             if x is not None) / len(kinds)]
            return None if None in parts else sum(parts) / 2

        ws_all = sorted(bw)
        dev, test = ws_all[0::2], ws_all[1::2]
        grid = {f"per<={t:.2f}{'+flag' if f else ''}": {
            "dev_right_pass": round(right((t, f), dev), 4), "dev_balanced": round(bal((t, f), dev), 4),
            **{f"dev_wrong_{k}_fail": round(wrong((t, f), dev, k), 4) for k in kinds}}
            for t, f in RULE_GRID}
        best = max(RULE_GRID, key=lambda r: (round(bal(r, dev), 6), r == shipped, -r[0]))
        test_w = {w: bw[w] for w in test}
        delta = _boot(test_w, lambda ws: (bal(best, ws) or 0) - (bal(shipped, ws) or 0))
        res = {"n_words": len(ws_all), "n_dev": len(dev), "n_test": len(test),
               "shipped": {"right_pass": _boot(bw, lambda ws: right(shipped, ws)),
                           **{f"wrong_{k}_fail": _boot(bw, lambda ws, k=k: wrong(shipped, ws, k)) for k in kinds},
                           "balanced": _boot(bw, lambda ws: bal(shipped, ws))},
               "by_group": {}, "by_voice": {}, "dev_grid": grid,
               "dev_best": {"max_per": best[0], "flag": best[1]},
               "test_best_minus_shipped_balanced": delta,
               "test": {name: {"right_pass": round(right(r, test), 4), "balanced": round(bal(r, test), 4),
                               **{f"wrong_{k}_fail": round(wrong(r, test, k), 4) for k in kinds}}
                        for name, r in (("shipped", shipped), ("dev_best", best))},
               "human_pass_dev_best": human_pass(best) if hw else None,
               "render_dropped": {k[1]: n for k, n in dropped.items() if k[0] == fam}}
        for g in sorted({group(it) for it in items.values()}):
            gw = {w for w in bw if any(group(items[e["uttid"]]) == g for e in bw[w]["right"])}
            res["by_group"][g] = {"n_words": len(gw), "right_pass": round(right(shipped, gw), 4),
                                  **{f"wrong_{k}_fail": round(wrong(shipped, gw, k), 4) for k in kinds
                                     if wrong(shipped, gw, k) is not None}}
        for voice in VOICES:
            res["by_voice"][voice] = {
                "right_pass": _rate(list(rows[("right", voice)].values()), lambda e: _ok(e, shipped)),
                **{f"wrong_{k}_fail": _rate(list(rows[(k, voice)].values()), lambda e: not _ok(e, shipped))
                   for k in kinds}}
        # ---- prototypes: the shipped rule plus a forced choice against the readings one phone away
        # (`neighbour_margin`): every such reading (`neighbour_rule`), or only the clearly different ones
        # (`far_neighbour_rule`). Same acceptance for both, fixed with the first (2026-12-12).
        nbm = {}
        for leaf in sorted((out / fam).glob("*.*")):
            pth = leaf / "neighbours.jsonl"
            if pth.is_file():
                variant, voice = leaf.name.split(".", 1)
                for ln in pth.read_text(encoding="utf-8").splitlines():
                    if ln:
                        e = json.loads(ln)
                        nbm[(variant, voice, e["uttid"])] = e
        for key, name, family in (("nb_margin", "neighbour_rule", "every reading one phone away"),
                                  ("far_margin", "far_neighbour_rule",
                                   "every reading one phone away except a vowel against schwa, the cot/caught "
                                   "pair, r-colouring and a change of voicing")):
            if not any(key in e for e in nbm.values()):
                continue
            for (variant, voice), d in rows.items():
                for u, e in d.items():
                    e[key] = nbm.get((variant, voice, u), {}).get(key)

            def nb_ok(e, t, key=key):
                return _ok(e, shipped) and e.get(key) is not None and e[key] > t

            def nb_rates(ws, t):
                rp = _rate([e for w in ws for e in bw[w]["right"]], lambda e: nb_ok(e, t))
                wf = {k: _rate([e for w in ws for e in bw[w][k]], lambda e: not nb_ok(e, t)) for k in kinds}
                return rp, wf, (rp + sum(wf.values()) / len(wf)) / 2

            hum = {t: (_rate(human_ok, lambda r: nb_ok(r, t)) if human_ok and any(key in r for r in human_ok)
                       else None) for t in NB_GRID}
            grid = {}
            for t in NB_GRID:
                rp, wf, ba = nb_rates(dev, t)
                grid[f"margin>{t:g}"] = {"dev_right_pass": round(rp, 4), "dev_balanced": round(ba, 4),
                                         **{f"dev_wrong_{k}_fail": round(v, 4) for k, v in wf.items()},
                                         "human_pass": None if hum[t] is None else round(hum[t], 4)}
            ok_t = [t for t in NB_GRID if nb_rates(dev, t)[0] >= 0.90 and (hum[t] is None or hum[t] >= HUMAN_BAR)]
            pick = max(ok_t, key=lambda t: nb_rates(dev, t)[2]) if ok_t else None
            res[name] = {
                "what": "prototype, not shipped: pass iff the shipped rule passes and the best accepted reading "
                        f"is more likely than {family} by more than t nats on the word's "
                        "frames; t = the grid value with the best dev balanced accuracy among those that pass "
                        ">= 0.90 of the dev known-right clips and >= 0.85 of the human clips",
                "dev_grid": grid, "picked_t": pick}
            if pick is not None:
                rp, wf, ba = nb_rates(test, pick)
                res[name]["test"] = {"right_pass": round(rp, 4), "balanced": round(ba, 4),
                                     **{f"wrong_{k}_fail": round(v, 4) for k, v in wf.items()}}
                res[name]["test_minus_shipped_balanced"] = _boot(
                    test_w, lambda ws: nb_rates(ws, pick)[2] - (bal(shipped, ws) or 0))
                res[name]["by_group_test"] = {}
                for g in sorted({group(it) for it in items.values()}):
                    gw = [w for w in test if any(group(items[e["uttid"]]) == g for e in bw[w]["right"])]
                    if gw:
                        rp, wf, _ = nb_rates(gw, pick)
                        res[name]["by_group_test"][g] = {
                            "right_pass": round(rp, 4), **{f"wrong_{k}_fail": round(v, 4) for k, v in wf.items()}}
        span["sets"][fam] = res
        s = res["shipped"]
        print(f"[report] {fam}: right passes {s['right_pass']}, wrong fails "
              + ", ".join(f"{k} {s[f'wrong_{k}_fail']}" for k in kinds)
              + f"; dev best {res['dev_best']}, test gain {delta}")
        for name in ("neighbour_rule", "far_neighbour_rule"):
            nr = res.get(name) or {}
            if nr.get("picked_t") is not None:
                print(f"[report] {fam} + {name} margin > {nr['picked_t']:g}: test {nr['test']}, "
                      f"gain over shipped {nr['test_minus_shipped_balanced']}")
            elif nr:
                print(f"[report] {fam} + {name}: no threshold meets the floor")
    write_json_atomic(str(assets / "bench_span_kokoro_en.json"), span, indent=1, ensure_ascii=False)

    if human:
        res = {"date": today, "bar": HUMAN_BAR, "n_clips": len(human_ok), "n_words": len(hw),
               "n_unreadable": len(human) - len(human_ok),
               "shipped_pass": _boot(hw, lambda ws: human_pass(shipped, ws)),
               "by_corpus": {}, "bank_words": {}, "by_rule": {}}
        res["passed"] = bool(res["shipped_pass"][1] >= HUMAN_BAR)
        for c in sorted({r["corpus"] for r in human_ok}):
            cw = collections.defaultdict(list)
            for r in human_ok:
                if r["corpus"] == c:
                    cw[r["word"]].append(r)
            res["by_corpus"][c] = {"n_clips": sum(map(len, cw.values())), "n_words": len(cw),
                                   "pass": _boot(cw, lambda ws: _rate([r for w in ws for r in cw[w]],
                                                                      lambda r: _ok(r, shipped)))}
        bk = collections.defaultdict(list)
        for r in human_ok:
            if r["in_bank"]:
                bk[r["word"]].append(r)
        if bk:
            res["bank_words"] = {"n_clips": sum(map(len, bk.values())), "n_words": len(bk),
                                 "pass": _boot(bk, lambda ws: _rate([r for w in ws for r in bk[w]],
                                                                    lambda r: _ok(r, shipped)))}
        for t, f in RULE_GRID:
            res["by_rule"][f"per<={t:.2f}{'+flag' if f else ''}"] = round(human_pass((t, f)), 4)
        res["strict_pass_before_folding"] = _rate(human_ok, lambda r: r["span_per_strict"] <= PASS_MAX_PER
                                                  and not r["flagged"])
        write_json_atomic(str(assets / "bench_span_human_en.json"), res, indent=1, ensure_ascii=False)
        print(f"[report] human: pass {res['shipped_pass']} on {res['n_clips']} clips of {res['n_words']} words; "
              f"bar {HUMAN_BAR}: {'passed' if res['passed'] else 'FAILED'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "render", "score", "neighbours", "human", "report"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--data-root", default=str(REPO / "data"))
        p.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
        p.add_argument("--device", default="cuda")
        if name == "plan":
            p.add_argument("--right-only", action="store_true",
                           help="span sets: only the correct rendering of each word, no one-phone-wrong ones")
        if name == "render":
            p.add_argument("--threads", type=int, default=8)
            p.add_argument("--shard", default="0/1")
        if name == "report":
            p.add_argument("--assets-out", default=str(REPO / "assets" / "gop"),
                           help="where the bench_*.json files go (another folder for a staged or a names bench)")
        if name == "human":
            p.add_argument("--per-word", type=int, default=2, help="clips per word and corpus")
            p.add_argument("--max-words", type=int, default=1500)
            p.add_argument("--lexicon", default=str(Path.home() / ".venvs/kokoro/lib/python3.11/site-packages"
                                                    "/misaki/data/us_gold.json"))
    args = ap.parse_args()
    {"plan": cmd_plan, "render": cmd_render, "score": cmd_score, "neighbours": cmd_neighbours,
     "human": cmd_human, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
