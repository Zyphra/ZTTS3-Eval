#!/usr/bin/env python3
"""EXC coverage for English: add newly mined homographs to the exemplar bank, validate them, count what moves.

    .venv/bin/python scripts/analysis/exc_coverage.py stage-bank    # shipped exemplars + the new group -> a staged bank
    .venv/bin/python scripts/analysis/exc_coverage.py validate      # held-out speakers on the new words
    .venv/bin/python scripts/analysis/exc_coverage.py assign        # items per instrument, shipped vs staged bank
    .venv/bin/python scripts/analysis/exc_coverage.py reading-accuracy   # per-reading held-out-speaker accuracy

The new exemplars are mined by `scripts/prep/mine_pron_exemplars.py` with `GOP_EXC_DIR` pointing at a separate folder
(default results/_gop_bench/exc_cov): scan, label, select, `embed --group hn_cov`. Only `reading-accuracy` writes to
assets/gop/.

`stage-bank` builds the bank the way `mine_pron_exemplars.py bank` does, from the shipped exemplars
(results/_gop_bench/exc) plus the new group, and refuses a new group that holds clips of an already shipped class.
The classes of the shipped bank must come out identical, or nothing is written.

`validate` is the check Chinese was accepted on (`mine_pron_exemplars.VALIDATE_RULE`), for words that have no labelled
human speech of their own: every embedded clip of a new word is read against the centroids of that word's tested
readings with its own speaker left out; a word counts only if each tested reading is usable (>= 8 clips, >= 4
speakers); the new words are graded by EXC iff the 2.5th percentile of the accuracy under a word-cluster bootstrap
(10,000 draws, seed 0) is >= 0.85. The encoder and layer are the shipped ones, so there is no dev split. The answer
follows the instrument file's `neither_gate`. The same check on the already shipped words is reported beside it,
where the labelled human speech of `bench_exc_whd_en.json` exists for comparison.

`assign` counts the items of data/homograph_clean/en that go to EXC, the forced choice or stay ungraded.

`reading-accuracy` (CPU, ~7 min) computes the held-out-speaker accuracy of every reading of the shipped bank
(assets/gop/exc_bank_en.npz), and of every word over its readings, on exactly the choice EXC grades the word with
(`score_gop.exc_candidates`, against the readings data/homograph_clean/en tests): each clip of a reading against the
centroids with its own speaker left out (`mine_pron_exemplars._loso_typ`), decided by the instrument file's
`neither_gate`; 95% CI from a speaker-cluster bootstrap (10,000 draws, seed 0). It writes
assets/gop/bench_exc_loso_en_reading.json, which the results show next to each item (scripts/results_doc/pron_items.py).
It also counts what a per-reading bar at 0.80 would have left graded (considered on 2026-12-07, not adopted:
`reading_bar_decision` in instrument_en.json).

`ctc-scores` (GPU) runs the CTC forced choice, as it grades these words today (every reading of the inventory, no
`neither` gate), on the embedded clips of the new words; `compare` sets it beside EXC's held-out-speaker answer on
the same clips. Fixed on 2026-12-07 before either was run: the comparison is the one of the English instrument rule
(`instrument_en.json`: EXC leads iff the 2.5th percentile of acc_EXC - acc_CTC is > 0, paired bootstrap over
clips as in `bench_gop.py exc-whd`), on the words the forced choice can score; the same difference with words as
clusters is reported beside it. Stress-only words, where the forced choice has no answer, are reported apart with
that rule's own criterion (EXC accuracy, lower bound > 0.5). Truth is the labeller's reading of the text.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

ASSETS = REPO / "assets" / "gop"
MAIN = REPO / "results" / "_gop_bench" / "exc"
BAR = 0.85
#: the per-reading bar considered on 2026-12-07 (not adopted): reported in the bench for the record
READING_BAR = 0.80


def _groups(a):
    from utils.awe import load_group
    xc = json.loads((ASSETS / "exc_config_en.json").read_text())
    enc, layer = xc["encoder"], int(xc["layer"])
    return enc, layer, load_group(MAIN, "hn", enc, layer), load_group(a.cov, "hn", enc, layer)


def _items():
    items = json.loads((REPO / "data" / "homograph_clean" / "en" / "provenance.json").read_text())["items"]
    tested = collections.defaultdict(set)
    for it in items:
        tested[it["homograph"]].add(it["wordid"])
    return items, tested


def cmd_stage_bank(a):
    from scripts.prep.mine_pron_exemplars import NC_CORPORA
    from utils.awe import ExemplarBank, build_bank, save_bank
    enc, layer, (idx1, X1), (idx2, X2) = _groups(a)
    old_cls, new_cls = {r["cls"] for r in idx1}, {r["cls"] for r in idx2}
    if old_cls & new_cls:
        raise SystemExit(f"error: the new group holds clips of shipped classes: {sorted(old_cls & new_cls)[:8]}")
    idx, X = idx1 + idx2, (np.concatenate([X1, X2]) if idx2 else X1)
    ok = [i for i, r in enumerate(idx) if r["qc"] == "ok"]
    bank = build_bank(X[ok], [idx[i]["cls"] for i in ok], [idx[i]["speaker"] for i in ok])
    corp = collections.defaultdict(collections.Counter)
    for i in ok:
        corp[idx[i]["cls"]][idx[i]["corpus"]] += 1
    for c, b in bank.items():
        b["extra"] = {"corpora": dict(corp[c]), "nc": bool(set(corp[c]) & NC_CORPORA)}
    out = Path(a.cov) / "exc_bank_en.staged.npz"
    tmp = out.with_suffix(".tmp.npz")
    save_bank(tmp, bank, {"encoder": enc, "layer": layer, "K": 4, "group": "hn"})
    ship, new = ExemplarBank(ASSETS / "exc_bank_en.npz"), ExemplarBank(tmp)
    diff = [c for c in ship.classes if c not in new._i or ship.info(c) != new.info(c)
            or not np.array_equal(ship.gm[ship._i[c]], new.gm[new._i[c]]) or not np.array_equal(ship.D(c), new.D(c))]
    if diff:
        tmp.unlink()
        raise SystemExit(f"error: {len(diff)} shipped classes do not come out the same (e.g. {diff[:5]}); not written")
    tmp.replace(out)
    added = [c for c in new.classes if c not in ship._i]
    qc = collections.Counter(r["qc"].split(":")[0] for r in idx2)
    print(f"{out}: {len(new.classes)} classes; the {len(ship.classes)} shipped ones identical; {len(added)} added, "
          f"{sum(new.usable(c) for c in added)} usable; new clips by audio check: {dict(qc)}; sha256 {new.sha256[:12]}")


def _loso(idx, X, words, tested, gate):
    """Held-out-speaker accuracy over `words`: (per-word hits, words left out for an unusable tested reading)."""
    from scripts.prep.mine_pron_exemplars import _loso_typ
    from utils.exc import decide_from_typ
    senses = {w: [{"wordid": x} for x in sorted(tested[w])] for w in words}
    by, by_on, by_rd = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    for w, g, typ in _loso_typ(idx, X, senses):
        hit = int(decide_from_typ(typ, gate) == g)
        by[w].append(hit)
        by_rd[g].append(hit)
        by_on[w].append(int(decide_from_typ(typ, True) == g))
    return by, by_on, sorted(set(words) - set(by)), by_rd


def _block(by):
    from scripts.prep.mine_pron_exemplars import _word_bootstrap
    hits = [h for v in by.values() for h in v]
    if not hits:
        return {"test_acc": None, "test_ci": [None, None], "test_n": 0, "test_words": 0}
    lo, hi = _word_bootstrap(by)
    return {"test_acc": round(sum(hits) / len(hits), 4), "test_ci": [round(lo, 4), round(hi, 4)],
            "test_n": len(hits), "test_words": len(by)}


def cmd_validate(a):
    enc, layer, (idx1, X1), (idx2, X2) = _groups(a)
    inst = json.loads((ASSETS / "instrument_en.json").read_text())
    gate = bool(inst.get("neither_gate", True))
    _, tested = _items()
    cls_word = {f"hom:{wid}": w for w, ws in tested.items() for wid in ws}
    new_words = sorted({cls_word[r["cls"]] for r in idx2 if r["cls"] in cls_word})
    old_words = sorted({cls_word[r["cls"]] for r in idx1 if r["cls"] in cls_word})
    by, by_on, left, by_rd = _loso(idx2, X2, new_words, tested, gate)
    blk = _block(by)
    ref, ref_on, ref_left, ref_rd = _loso(idx1, X1, old_words, tested, gate)
    balanced = lambda rd: round(float(np.mean([np.mean(v) for v in rd.values()])), 4) if rd else None  # noqa: E731
    passes = blk["test_acc"] is not None and blk["test_ci"][0] >= BAR
    out = {"bench": "loso_heldout_speaker_exc", "lang": "en", "set": "homographs mined for coverage (no labelled speech)",
           "encoder": enc, "layer": layer, "neither_gate": gate, **blk, "bar": BAR, "passes": bool(passes),
           "words_mined": len(new_words), "words_without_every_tested_reading_usable": left,
           "with_gate": _block(by_on),
           "mean_over_readings": balanced(by_rd),
           "per_word": {w: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for w, v in sorted(by.items())},
           "per_reading": {g: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for g, v in sorted(by_rd.items())},
           "reference_shipped_words": {**_block(ref), "with_gate": _block(ref_on), "words_left_out": ref_left,
                                       "mean_over_readings": balanced(ref_rd),
                                       "per_word": {w: {"n": len(v), "acc": round(sum(v) / len(v), 4)}
                                                    for w, v in sorted(ref.items())},
                                       "note": "same check on the words that also have labelled human speech "
                                               "(assets/gop/bench_exc_whd_en.json)"},
           "rule": "mine_pron_exemplars.VALIDATE_RULE without the encoder choice: no dev split, every new word is test",
           "labels": "Qwen3.8-27B whd-sense-v1 text labels (labeled.jsonl of the mining folder)"}
    p = Path(a.cov) / "bench_exc_loso_en_cov.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    show = {k: v for k, v in out.items() if k not in ("per_word", "per_reading", "rule", "labels")}
    show["reference_shipped_words"] = {k: v for k, v in show["reference_shipped_words"].items() if k != "per_word"}
    print(json.dumps(show, ensure_ascii=False))
    low = sorted(out["per_reading"].items(), key=lambda kv: kv[1]["acc"])[:16]
    print("lowest readings:", "; ".join(f"{g} {v['acc']} (n={v['n']})" for g, v in low))
    worst = sorted(out["per_word"].items(), key=lambda kv: kv[1]["acc"])[:12]
    print("lowest words:", "; ".join(f"{w} {v['acc']} (n={v['n']})" for w, v in worst))
    print(f"wrote {p}")


def cmd_assign(a):
    from scripts.score import score_gop as S
    from scripts.score import score_whd_forced_choice as W
    from utils.awe import ExemplarBank

    class _Exc:                      # pick_instrument only asks the bank which classes are usable
        def __init__(self, path):
            self.bank = ExemplarBank(path)
    items, tested = _items()
    inv = W.load_inventory()
    so = W.stress_only_set(inv)
    inst = json.loads((ASSETS / "instrument_en.json").read_text())
    staged = Path(a.cov) / "exc_bank_en.staged.npz"
    rows = [("shipped bank", ASSETS / "exc_bank_en.npz", inst)]
    if staged.exists():
        rows += [("staged bank", staged, {**inst, "exc_tested_readings_suffice": False}),
                 ("staged bank, tested readings suffice", staged, {**inst, "exc_tested_readings_suffice": True})]
    prev = None
    for name, path, ins in rows:
        exc = _Exc(path)
        which = {it["uttid"]: S.pick_instrument(it["homograph"], inv, so, ins, exc, tested[it["homograph"]]) for it in items}
        c = collections.Counter(which.values())
        words = collections.Counter(S.pick_instrument(h, inv, so, ins, exc, tested[h]) for h in tested)
        print(f"{name}: items exc {c['exc']} / ctc {c['ctc']} / na {c['na']}; words exc {words['exc']} / ctc {words['ctc']} / na {words['na']}")
        if prev is not None:
            moved = sorted({it["homograph"] for it in items if which[it["uttid"]] != prev[it["uttid"]]})
            print(f"   words whose instrument differs from the row above: {moved}")
        prev = which
        if name == rows[-1][0]:
            rest = collections.defaultdict(set)
            for it in items:
                if which[it["uttid"]] != "exc":
                    rest[which[it["uttid"]]].add(it["homograph"])
            print("   still not on EXC:", {k: sorted(v) for k, v in rest.items()})


_W = {}


def _ctc_init(q):
    from scripts.score import score_whd_forced_choice as W
    from utils.pron import PronScorer
    _W["sc"] = PronScorer(str(ASSETS / "config_en.json"), q.get())
    _W["inv"] = W.load_inventory()


def _ctc_job(task):
    import math
    from scripts.prep.mine_pron_exemplars import load_exemplar_audio
    i, rec = task
    try:
        sc = _W["sc"]
        _z, lp = sc.posteriors(load_exemplar_audio(rec))
        d = sc.decide_sense(lp, rec["text"], tuple(rec["span"]), _W["inv"][rec["target"]], gold=rec["label"], gate=False)
        return i, {"pred": d["pred"], "scores": {k: (float(v) if math.isfinite(v) else None) for k, v in d["scores"].items()}}
    except Exception as ex:  # noqa: BLE001
        return i, {"pred": None, "error": f"{type(ex).__name__}:{ex}"[:120]}


def cmd_ctc_scores(a):
    import multiprocessing as mp
    sel = {(r["cls"], r["corpus"], r["key"]): r for r in map(json.loads, open(a.cov / "selected.jsonl", encoding="utf-8"))}
    clips = []
    for p in sorted(a.cov.glob("index_hn*.jsonl")):
        for r in map(json.loads, open(p, encoding="utf-8")):
            if r["qc"] == "ok":
                clips.append(sel[(r["cls"], r["corpus"], r["key"])])
    if a.limit:
        clips = clips[:a.limit]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    devs = a.devices.split(",")
    for d in devs:
        q.put(d)
    out = {}
    with ctx.Pool(len(devs), _ctc_init, (q,)) as pool:
        for k, (i, r) in enumerate(pool.imap_unordered(_ctc_job, list(enumerate(clips)), chunksize=4)):
            out[i] = r
            if k % 500 == 0:
                print(f"  {k}/{len(clips)}", flush=True)
    with open(a.cov / "ctc_scores.jsonl", "w", encoding="utf-8") as f:
        for i, c in enumerate(clips):
            f.write(json.dumps({"cls": c["cls"], "corpus": c["corpus"], "key": c["key"], "target": c["target"], **out[i]}) + "\n")
    print(f"{len(clips)} clips; without an answer: {sum(1 for r in out.values() if r['pred'] is None)}; wrote {a.cov / 'ctc_scores.jsonl'}")


def cmd_compare(a):
    from scripts.analysis import bench_gop as B
    from scripts.prep.mine_pron_exemplars import _loso_typ
    from scripts.score import score_whd_forced_choice as W
    from utils.awe import load_group
    from utils.exc import decide_from_typ
    xc = json.loads((ASSETS / "exc_config_en.json").read_text())
    idx, X = load_group(a.cov, "hn", xc["encoder"], int(xc["layer"]))
    gate = bool(json.loads((ASSETS / "instrument_en.json").read_text()).get("neither_gate", True))
    _, tested = _items()
    so = W.stress_only_set(W.load_inventory())
    cls_word = {f"hom:{wid}": w for w, ws in tested.items() for wid in ws}
    words = sorted({cls_word[r["cls"]] for r in idx if r["cls"] in cls_word})
    ctc = {(r["cls"], r["corpus"], r["key"]): r for r in map(json.loads, open(a.cov / "ctc_scores.jsonl", encoding="utf-8"))}
    rows = []
    for w, g, typ, i in _loso_typ(idx, X, {w: [{"wordid": x} for x in sorted(tested[w])] for w in words}, with_rows=True):
        c = ctc.get((idx[i]["cls"], idx[i]["corpus"], idx[i]["key"]))
        if c is None:
            continue
        rows.append({"word": w, "gold": g, "exc": int(decide_from_typ(typ, gate) == g), "ctc": int(c["pred"] == g),
                     "stress_only": w in so})

    def stat(rs, paired):
        e, c = np.array([r["exc"] for r in rs], float), np.array([r["ctc"] for r in rs], float)
        boots = {"clips": B.ClusterBoot(range(len(rs))), "words": B.ClusterBoot([r["word"] for r in rs])}
        o = {"n": len(rs), "words": len({r["word"] for r in rs}), "acc_exc": B.fmt(e.mean()),
             "acc_exc_ci": {k: B.ci(b.stats(lambda ix: e[ix].mean())) for k, b in boots.items()}}
        if paired:
            o.update({"acc_ctc": B.fmt(c.mean()), "acc_ctc_ci": B.ci(boots["clips"].stats(lambda ix: c[ix].mean())),
                      "delta": B.fmt(e.mean() - c.mean()),
                      "delta_ci": {k: B.ci(b.stats(lambda ix: e[ix].mean() - c[ix].mean())) for k, b in boots.items()},
                      "both_right": int((e * c).sum()), "exc_only": int((e * (1 - c)).sum()),
                      "ctc_only": int(((1 - e) * c).sum()), "both_wrong": int(((1 - e) * (1 - c)).sum())})
        return o
    main_rows, so_rows = [r for r in rows if not r["stress_only"]], [r for r in rows if r["stress_only"]]
    per = {}
    for w in sorted({r["word"] for r in main_rows}):
        rs = [r for r in main_rows if r["word"] == w]
        per[w] = {"n": len(rs), "exc": round(float(np.mean([r["exc"] for r in rs])), 4),
                  "ctc": round(float(np.mean([r["ctc"] for r in rs])), 4)}
    out = {"truth": "the labeller's reading of the text", "neither_gate": gate,
           "words_the_forced_choice_can_score": stat(main_rows, True),
           "stress_only_words": {**stat(so_rows, False), "list": sorted({r["word"] for r in so_rows})} if so_rows else None,
           "per_word": per}
    m = out["words_the_forced_choice_can_score"]
    out["exc_leads_by_the_english_rule"] = bool(m["delta_ci"]["clips"][0] > 0)
    (a.cov / "bench_exc_vs_ctc_en_cov.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_word"}))
    d = sorted(per.items(), key=lambda kv: kv[1]["exc"] - kv[1]["ctc"])
    print("words where the forced choice is ahead:", "; ".join(f"{w} exc {v['exc']:.2f} ctc {v['ctc']:.2f}" for w, v in d if v["exc"] < v["ctc"]) or "none")
    print("largest EXC leads:", "; ".join(f"{w} exc {v['exc']:.2f} ctc {v['ctc']:.2f}" for w, v in d[::-1][:10]))
    print(f"wrote {a.cov / 'bench_exc_vs_ctc_en_cov.json'}")


def _speaker_bootstrap(hits_by_speaker: dict, n=10000, seed=0):
    """95% CI of an accuracy whose clips cluster by speaker (`_word_bootstrap` with speakers as clusters)."""
    from scripts.prep.mine_pron_exemplars import _word_bootstrap
    return _word_bootstrap(hits_by_speaker, n=n, seed=seed)


def cmd_reading_accuracy(a):
    import datetime
    from scripts.prep.mine_pron_exemplars import _loso_typ
    from scripts.score import score_gop as S
    from scripts.score import score_whd_forced_choice as W
    from utils.awe import ExemplarBank, load_group
    from utils.exc import decide_from_typ
    inst = json.loads((ASSETS / "instrument_en.json").read_text())
    gate = S.neither_gate(inst)
    xc = json.loads((ASSETS / "exc_config_en.json").read_text())
    enc, layer = xc["encoder"], int(xc["layer"])
    bank = ExemplarBank(REPO / inst["exc_bank"])
    idx, X = load_group(MAIN, "hn", enc, layer)
    ok = collections.Counter(r["cls"] for r in idx if r["qc"] == "ok")
    off = [c for c in set(ok) | set(bank.classes) if ok.get(c, 0) != (bank.info(c)["n"] if c in bank._i else 0)]
    if off:
        raise SystemExit(f"error: the bank was not built from the clips of {MAIN} (e.g. {sorted(off)[:5]}); "
                         "rebuild it or point MAIN at its clips")
    items, tested = _items()
    inv = W.load_inventory()
    word_of = {c["wordid"]: h for h, cs in inv.items() for c in cs}
    words = sorted({word_of[c[4:]] for c in bank.classes})
    exc = type("Exc", (), {"bank": bank})()
    senses, left = {}, []
    for w in words:
        cands = S.exc_candidates(w, inv, inst, exc, tested.get(w))
        (senses.__setitem__(w, cands) if cands else left.append(w))
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    by_word = collections.defaultdict(lambda: collections.defaultdict(list))
    for w, g, typ, i in _loso_typ(idx, X, senses, with_rows=True):
        hit = int(decide_from_typ(typ, gate) == g)
        by[(w, g)][idx[i]["speaker"]].append(hit)
        by_word[w][idx[i]["speaker"]].append(hit)

    def block(spk):
        hits = [h for v in spk.values() for h in v]
        lo, hi = _speaker_bootstrap(spk)
        return {"n": len(hits), "n_speakers": len(spk), "acc": round(sum(hits) / len(hits), 4),
                "ci": [round(lo, 4), round(hi, 4)]}
    per = {g: {"word": w, "tested": g in tested.get(w, ()), **block(spk)}
           for (w, g), spk in sorted(by.items(), key=lambda kv: kv[0][1])}
    per_word = {w: {**block(spk), "readings": sorted(g for g, v in per.items() if v["word"] == w)}
                for w, spk in sorted(by_word.items())}

    def effect(fail):
        """Words and items of data/homograph_clean/en a bar failing these readings would make NA."""
        barred = sorted(w for w in tested if w in senses and fail & tested[w])
        n_bar = sum(1 for it in items if it["homograph"] in barred)
        n_na = sum(1 for it in items if it["homograph"] not in senses)
        n_exc = sum(1 for it in items if it.get("excluded") and it["homograph"] in senses
                    and it["homograph"] not in barred)
        return {"readings_below": len(fail), "tested_readings_below": sum(1 for g in fail if per[g]["tested"]),
                "words_barred": len(barred), "items_barred": n_bar, "items_graded": len(items) - n_bar - n_na - n_exc,
                "items": len(items)}
    out = {"bench": "loso_heldout_speaker_exc_per_reading", "lang": "en", "date": datetime.date.today().isoformat(),
           "bank": inst["exc_bank"], "bank_sha256": bank.sha256, "encoder": enc, "layer": layer,
           "neither_gate": gate,
           "method": "every embedded clip (qc ok) of each reading, read against the centroids of the readings EXC "
                     "chooses between for its word (score_gop.exc_candidates; tested readings from "
                     "data/homograph_clean/en) with its own speaker left out (mine_pron_exemplars._loso_typ); "
                     "decided by utils.exc.decide_from_typ; a word pools the clips of its readings; 95% CI = "
                     "2.5th/97.5th percentile of a speaker-cluster bootstrap (10,000 draws, seed 0); truth is the "
                     "labeller's reading of the text",
           "readings": len(per), "words": len(per_word), "words_without_a_usable_choice": left,
           "bar_considered": {"note": f"a per-reading bar at {READING_BAR}, considered on 2026-12-07 and not adopted "
                                      "(instrument_en.json `reading_bar_decision`)",
                              "lower_bound_rule": effect({g for g, v in per.items() if v["ci"][0] < READING_BAR}),
                              "point_estimate_rule": effect({g for g, v in per.items() if v["acc"] < READING_BAR})},
           "per_reading": per, "per_word": per_word}
    p = ASSETS / "bench_exc_loso_en_reading.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(per)} readings of {len(per_word)} words; median reading accuracy "
          f"{np.median([v['acc'] for v in per.values()]):.3f}")
    for name, e in out["bar_considered"].items():
        if name != "note":
            print(f"bar at {READING_BAR}, {name}: {e}")
    print(f"wrote {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cov", default=str(REPO / "results" / "_gop_bench" / "exc_cov"), help="the mining folder of the new words")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("stage-bank", cmd_stage_bank), ("validate", cmd_validate), ("assign", cmd_assign),
                     ("compare", cmd_compare), ("reading-accuracy", cmd_reading_accuracy)):
        sub.add_parser(name).set_defaults(fn=fn)
    p = sub.add_parser("ctc-scores")
    p.add_argument("--devices", default="cuda:0,cuda:0,cuda:0", help="one worker per entry")
    p.add_argument("--limit", type=int, default=0, help="first N clips only (smoke test)")
    p.set_defaults(fn=cmd_ctc_scores)
    a = ap.parse_args()
    a.cov = Path(a.cov)
    a.fn(a)


if __name__ == "__main__":
    main()
