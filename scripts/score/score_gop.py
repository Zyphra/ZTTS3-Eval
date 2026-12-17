#!/usr/bin/env python3
"""Pronunciation grade for the `homograph` text family.

    .venv/bin/python scripts/score/score_gop.py \\
        --data data/homograph_tel/en --decode results/<sys>/homograph_tel/en

Writes `gop.txt` (one row per item, then `avg` and `#` footers, the same shape as
`entity_match.txt`) and `gop.jsonl` (the evidence behind every row) next to the
wavs. Method and validation: docs/pronunciation_gop.md.

Headline = share of generations read in the sense the text intends (higher is
better). The instrument is chosen by the pre-registered rule in
assets/gop/instrument_<lang>.json: the exemplar-centroid instrument (EXC: the
generation is closest to the robust centroid of in-the-wild human recordings of
one sense) or the CTC forced choice. Each instrument has a "neither" gate (EXC: best
typicality below 5% of the humans; CTC: half the winner's phones flagged), switched per
language by `neither_gate` in the instrument file (default on; off for English since
2026-12-06 and for Chinese since 2026-12-07, where the grade is the choice between the
readings and `neither` is left for a word that cannot be located in the audio). A ✗ means the
instrument heard another sense, which the system may really have said. Japanese leaves
are graded by kana transcription instead (scripts/score/score_joyo.py, rule in
scripts/analysis/homograph_kana_check.py); this script hands them over.

`--regrade` re-decides an already-scored leaf from its own evidence (`gop.jsonl` holds the
typicality of every reading, or the CTC scores and flagged share) under the instrument file's
current `neither_gate` and `ctc_fallback` settings, grading a relabelled item (`relabel` in the set's
provenance) against its corrected reading and an excluded one (`excluded`) as `NA`. It needs no audio
and no model, and gives exactly what a fresh scoring run would: both go through
`utils.exc.decide_from_typ` / `utils.pron.sense_from_scores`. With the CTC fallback off, an item it
graded is `NA` and keeps its CTC evidence, so switching the fallback back on restores its verdict; an
excluded item is `NA` the same way, measured and kept. `--data` only supplies the
readings' categories for the `#POS` footers, so a leaf of an older build of the set (or of a set
whose data folder is gone) is regraded against the current `homograph_clean/<lang>` list.

`names_*` sets are not scored: a pronunciation grade for names was built and
dropped as too noisy (docs/pronunciation_gop.md).
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

OUT_NAME = "gop.txt"
JSONL_NAME = "gop.jsonl"
FAMILY_RE = r"^homograph_"


def check_family(data_dir: Path) -> None:
    import re
    if not re.match(FAMILY_RE, Path(data_dir).resolve().parent.name):
        raise SystemExit("error: score_gop.py scores homograph_* sets only")


GATE_OFF_TAG = "neither_gate=off"
FALLBACK_OFF_TAG = "ctc_fallback=off"
#: `gop.txt` detail of an item only the switched-off CTC fallback could grade
FALLBACK_OFF_DETAIL = "fallback_not_validated"
#: `gop.txt` detail of an item the set excludes (`excluded` in its provenance: the sentence cannot test its reading)
EXCLUDED_DETAIL = "item_excluded"


def neither_gate(inst: dict) -> bool:
    """The instrument file's `neither_gate` switch; on unless the file turns it off."""
    return bool(inst.get("neither_gate", True))


DECISION_TAG = "exc_decision=wccn"


def exc_decision(inst: dict) -> str:
    """The instrument file's `exc_decision` switch, how EXC chooses between a word's readings: `typicality`
    (the default: the more typical reading) or `wccn` (the whitened-centroid score, `utils.awe.wccn_directions`;
    the exemplar bank must hold its directions and the typicality `neither` gate must be off)."""
    d = inst.get("exc_decision", "typicality")
    if d not in ("typicality", "wccn"):
        raise SystemExit(f"error: exc_decision must be typicality or wccn, not {d!r}")
    if d == "wccn" and neither_gate(inst):
        raise SystemExit("error: exc_decision=wccn is not defined with the typicality neither gate on")
    return d


def ctc_fallback(inst: dict) -> bool:
    """The instrument file's `ctc_fallback` switch: may the CTC forced choice grade a word the
    winner cannot? On unless the file turns it off."""
    return bool(inst.get("ctc_fallback", True))


#: `gop.txt` detail of a Chinese item whose readings differ in tone only, under `tone_only_instrument: na`
TONE_NA_DETAIL = "tone_only_not_graded"
_TONE_TAG_RX = re.compile(r" tone=[0-9a-f]+| tone_only=\w+")


def tone_mode(inst: dict) -> str | None:
    """The instrument file's `tone_only_instrument` switch (Chinese): who grades an item whose readings
    differ in tone only. Absent: EXC, as for every other item. `tone`: the pitch instrument
    (utils/tone_zh.py; `tone_model`, `tone_model_sha256`, `tone_context`, `tone_pairs_graded`). `na`: nobody,
    the item is NA (EXC answers such items mostly from the sentence: docs/pronunciation_gop.md section 10)."""
    m = inst.get("tone_only_instrument")
    if m not in (None, "tone", "na"):
        raise SystemExit(f"error: tone_only_instrument must be tone or na, not {m!r}")
    return m


def tone_tags(inst: dict) -> str:
    """The tone switch's `#CONFIG` tags, last on the line so that `--regrade` can take them off and put them
    back: ` tone=<sha12>` of the model when it grades, then ` tone_only=<mode>`."""
    m = tone_mode(inst)
    if m is None:
        return ""
    return (f" tone={inst['tone_model_sha256'][:12]}" if m == "tone" else "") + f" tone_only={m}"


def tone_router(inst: dict, load_model: bool) -> dict | None:
    """What the tone switch needs: `{mode, ctx (surface tones per item), pairs (tone pairs validated), model}`;
    None when the switch is absent. The model is loaded only to measure (`load_model`)."""
    m = tone_mode(inst)
    if m is None:
        return None
    out = {"mode": m, "ctx": {}, "pairs": set(inst.get("tone_pairs_graded") or []), "model": None}
    if m == "tone":
        out["ctx"] = json.loads((REPO / inst["tone_context"]).read_text(encoding="utf-8"))["items"]
        if load_model:
            from utils.tone_zh import ToneModel
            out["model"] = ToneModel(REPO / inst["tone_model"])
            if out["model"].sha256 != inst["tone_model_sha256"]:
                raise SystemExit(f"error: {inst['tone_model']} is not the model the instrument file names")
    return out


def measure_tone(scorer, wav, lp, it, model) -> dict:
    """The tone instrument's evidence on an item's character: `utils.tone_zh.tone_evidence` on the syllable
    spans of one Viterbi path (the readings of a tone-only word share their segments, so any of them aligns)."""
    from utils.ctc_gop import ctc_viterbi_spans
    from utils.tone_zh import syllable_spans, tone_evidence
    canon = scorer.canonical(it["text"], tuple(it["span"]), it["senses"][0]["pron_ipa"])
    if not canon.labels or not canon.span_idx:
        return {"why": "no_span"}
    spans = ctc_viterbi_spans(lp, canon.labels, canon.wild)
    if spans[0][0] < 0:
        return {"why": "infeasible"}
    sylls = syllable_spans(spans, canon, lp.shape[0], len(wav) / 16000.0)
    return tone_evidence(wav.numpy() if hasattr(wav, "numpy") else wav, sylls,
                         canon.word_of[canon.span_idx[0]], model)


def decide_tone_only(it, measured, tested, tone) -> tuple:
    """`(instrument, ok, pred, detail)` of an item whose readings differ in tone only, under the tone switch.
    `na` mode: NA. `tone` mode: the tested reading whose admissible surface tones (the item's `tone_context`)
    the pitch evidence makes most probable; NA when the candidates share a surface tone (a third tone before a
    third tone against a second tone), when their tone pair was not validated, or when no pitch window could be
    cut (`measured` = {why})."""
    import hashlib

    import numpy as np
    from utils.tone_zh import decidable, decide_from_tone
    if tone["mode"] == "na":
        return "na", None, "-", TONE_NA_DETAIL
    c = tone["ctx"].get(it["uttid"])
    if c is None or c["text_sha"] != hashlib.sha256(it["text"].encode("utf-8")).hexdigest()[:12]:
        return "na", None, "-", "tone_no_context"
    surf = {w: t for w, t in c["surfaces"].items() if w in tested}
    if it["wordid"] not in surf or not decidable(surf):
        return "na", None, "-", "tone_same_surface"
    pair = "-".join(str(t) for t in sorted({s["tone"] for s in it["senses"] if s["wordid"] in surf}))
    if pair not in tone["pairs"]:
        return "na", None, "-", "tone_pair_not_validated"
    if not measured or "why" in measured:
        return "na", None, "-", f"tone_{(measured or {}).get('why', 'unmeasured')}"
    pred, scores = decide_from_tone(np.array(measured["lp"]), surf)
    gold = it["wordid"]
    margin = scores[gold] - max(v for w, v in scores.items() if w != gold)
    return "tone", bool(pred == gold), pred, f"tone_margin={margin:.3f}"


#: Details of a tone-only item that is NA whatever the audio holds: such an item is not expected to be graded.
TONE_TEXT_NA = (TONE_NA_DETAIL, "tone_no_context", "tone_same_surface", "tone_pair_not_validated")


def tone_ungraded(it, tested, tone) -> bool:
    """Whether the tone switch leaves this item ungraded from its text alone (`TONE_TEXT_NA`)."""
    return bool(tone is not None and hetero_kind(it) == "tone_only"
                and decide_tone_only(it, None, tested, tone)[3] in TONE_TEXT_NA)


def _config_line(cfg: dict, recognizer: str, exc_cfg: dict | None, bank_sha: str | None,
                 gate: bool = True, tested: bool = False, fallback: bool = True,
                 decision: str = "typicality", tone: str = "") -> str:
    cal = os.path.basename(cfg["calibration"])
    line = (f"lambda={cfg['lambda']} norm={cfg['norm']} flag_pct={cfg['flag_percentile']} "
            f"calibration={cal} sha256={cfg['calibration_sha256'][:12]} recognizer={recognizer}")
    if exc_cfg and bank_sha:
        from utils.pron import SPAN_TAG      # the EXC word-span rule: a leaf cut with another rule is stale
        line += f" exc={exc_cfg['encoder']}:L{exc_cfg['layer']} bank_sha256={bank_sha[:12]} {SPAN_TAG}"
    if tested:
        line += f" {TESTED_TAG}"
    if decision == "wccn" and exc_cfg and bank_sha:
        line += f" {DECISION_TAG}"
    # the switch tags come last, so that `--regrade` can take them off and put them back in place
    if not fallback:
        line += f" {FALLBACK_OFF_TAG}"
    if not gate:
        line += f" {GATE_OFF_TAG}"
    return line + tone                    # `tone_tags`: the tone switch, after the other switch tags


def render_homograph(rows, n_expected, winner, config_line):
    """`gop.txt` body for homograph. rows: {uttid, ok (True/False/None), instrument, pred, gold, detail, pos}.

    `ok is None` (instrument `na`) is printed `NA` and excluded from `avg` and `#N_SCORED`. Rows with a
    `kind` (`hetero_kind`: Chinese) add `#KIND: <kind> <acc> <hits>/<total>` lines; no other leaf changes.
    """
    def cell(r):
        return "NA" if r["ok"] is None else str(int(r["ok"]))
    lines = [f"{r['uttid']} {cell(r)} {r['instrument']} {r['pred']} {r['gold']} {r['detail']}"
             for r in rows]
    scored = [r for r in rows if r["ok"] is not None]
    acc = sum(1 for r in scored if r["ok"]) / len(scored) if scored else 0.0
    n_na = len(rows) - len(scored)
    lines += [f"avg {acc:.4f}", f"#N_SCORED: {len(scored)}", f"#N_EXPECTED: {n_expected}",
              f"#N_UNSCOREABLE: {n_na}", "#METRIC: sense_acc"]
    cnt = collections.Counter(r["instrument"] for r in rows)
    lines.append("#INSTRUMENT: " + " ".join(f"{k} {cnt[k]}" for k in ("exc", "ctc", "kana", "tone", "na")
                                             if k not in ("kana", "tone") or cnt[k]))
    lines.append(f"#WINNER: {winner}")
    lines.append(f"#NEITHER: {sum(1 for r in rows if r['pred'] == 'neither')}")
    if cnt["kana"]:      # Japanese: a wrong item is either another listed reading or `neither` (garbled, or the
        lines.append(    # span bled into its neighbours); the two are different failures
            f"#OTHER_READING: {sum(1 for r in scored if not r['ok'] and r['pred'] != 'neither')}")
    per = collections.OrderedDict()
    for r in scored:
        h, t = per.get(r["pos"] or "uncategorized", (0, 0))
        per[r["pos"] or "uncategorized"] = (h + int(r["ok"]), t + 1)
    for k in sorted(per):
        h, t = per[k]
        lines.append(f"#POS: {k} {h / t:.4f} {h}/{t}")
    kinds = {}                      # Chinese: readings told apart by tone only / by their segments
    for r in scored:
        if r.get("kind"):
            h, t = kinds.get(r["kind"], (0, 0))
            kinds[r["kind"]] = (h + int(r["ok"]), t + 1)
    for k in sorted(kinds):
        h, t = kinds[k]
        lines.append(f"#KIND: {k} {h / t:.4f} {h}/{t}")
    if any(r.get("nc") for r in rows):
        lines.append("#TAGS: nc")
    lines.append(f"#CONFIG: {config_line}")
    return "\n".join(lines) + "\n"


TESTED_TAG = "exc_readings=tested"


def exc_candidates(h, inv, inst, exc, tested=None):
    """The readings EXC chooses between for homograph `h`, or None when it cannot grade it.

    Every reading of the inventory when each has a usable class. With `exc_tested_readings_suffice` in the
    instrument file, a word whose inventory holds a reading without recordings is still graded when each reading
    the set tests (`tested`: the gold readings of its items) has a usable class; the choice is then among those.
    A reading the set never asks for cannot be heard in that case."""
    if exc is None:
        return None
    if all(exc.bank.usable(f"hom:{c['wordid']}") for c in inv[h]):
        return inv[h]
    if inst.get("exc_tested_readings_suffice") and tested:
        sub = [c for c in inv[h] if c["wordid"] in tested]
        if len(sub) >= 2 and len(sub) == len(tested) and all(exc.bank.usable(f"hom:{c['wordid']}") for c in sub):
            return sub
    return None


def exc_detail(typ: dict, gold: str, w: dict | None = None) -> str:
    """`gop.txt` detail of an EXC row: the gold reading's typicality and the best other one's; under the
    whitened-centroid decision, first the gold reading's score minus the best other one's (`wmargin`)."""
    other = max((v for k, v in typ.items() if k != gold), default=0.0)
    out = f"typ={typ.get(gold, 0.0):.4f} typ_other={other:.4f}"
    if w and gold in w and len(w) > 1:
        out = f"wmargin={w[gold] - max(v for k, v in w.items() if k != gold):+.4f} " + out
    return out


def pick_instrument(h, inv, stress_only, inst, exc, tested=None) -> str:
    """exc | ctc | na by the pre-registered rule (assets/gop/instrument_<lang>.json). The CTC forced choice
    grades a word the winner cannot only where `ctc_fallback` is on: off for Chinese (it cannot hear tones)
    and, since 2026-12-07, for English (never validated on the words it graded there)."""
    exc_defined = exc_candidates(h, inv, inst, exc, tested) is not None
    if inst["homograph_winner"] == "exc" and exc_defined:
        return "exc"
    if h not in stress_only and ctc_fallback(inst):
        return "ctc"
    if inst.get("stress_only_exc") and exc_defined:
        return "exc"
    return "na"


def hetero_kind(it) -> str | None:
    """`tone_only` or `segmental` for an item whose readings carry tones (Chinese): tone-only when
    every reading of the word has the same segments (`pron_ipa`), so that only the tone tells them
    apart (the rule of scripts/prep/mine_pron_exemplars.py). None for any other item."""
    senses = it.get("senses") or []
    if len(senses) < 2 or any("tone" not in s for s in senses):
        return None
    return "tone_only" if len({s["pron_ipa"] for s in senses}) == 1 else "segmental"


def hetero_inventory(items) -> dict:
    """zh: {homograph: candidate readings} from the items' own `senses` (build_eval_sets.texts_homograph_hetero)."""
    return {it["homograph"]: [{"wordid": s["wordid"], "ipa": s["pron_ipa"]} for s in it["senses"]] for it in items}


def tested_readings(items) -> dict:
    """{homograph: the gold readings of its items}: what the set asks for."""
    t = collections.defaultdict(set)
    for it in items:
        t[it["homograph"]].add(it["wordid"])
    return t


def score_homograph(items, wav_dir, scorer, exc, inst, inv, stress_only, tone=None):
    """Rows and evidence of the items with a wav. An item the set excludes (`excluded`) is `NA` (detail
    EXCLUDED_DETAIL) but still measured: its evidence is kept, so lifting the exclusion and `--regrade` restores
    its verdict."""
    from utils.pron import load_audio_16k
    gate = neither_gate(inst)
    decision = exc_decision(inst)
    tested = tested_readings(items)
    rows, evid = [], []
    for it in items:
        wav_p = wav_dir / f"{it['uttid']}.wav"
        if not wav_p.exists():
            continue
        h, gold = it["homograph"], it["wordid"]
        cands = inv[h]
        which = pick_instrument(h, inv, stress_only, inst, exc, tested[h])
        na_why = EXCLUDED_DETAIL if it.get("excluded") else None
        row = {"uttid": it["uttid"], "gold": gold, "pos": it.get("pos"), "instrument": which,
               "kind": hetero_kind(it)}
        ev = {"uttid": it["uttid"], "instrument": which}
        if which == "na":
            row.update(ok=None, pred="-", detail=na_why or "-")
        else:
            wav = load_audio_16k(wav_p)
            z, lp = scorer.posteriors(wav)
            span = tuple(it["span"])
            if which == "exc":
                cands = exc_candidates(h, inv, inst, exc, tested[h])
                d = exc.sense(wav, lp, it["text"], span, cands, gate=gate, decision=decision)
                typ = d["typ"]
                row.update(ok=bool(d["pred"] == gold), pred=d["pred"], detail=exc_detail(typ, gold, d.get("w")),
                           nc=any(exc.bank.info(f"hom:{c['wordid']}").get("nc") for c in cands))
                ev.update(pred=d["pred"], typ=typ, ctc_winner=d.get("ctc_winner"),
                          **({"w": d["w"]} if d.get("w") else {}),
                          **({"why": d["why"]} if d.get("why") else {}))
            else:
                d = scorer.decide_sense(lp, it["text"], span, cands, gold=gold, gate=gate)
                pmr = d["span_pmr"] if d["span_pmr"] is not None else float("nan")
                row.update(ok=bool(d["pred"] == gold), pred=d["pred"],
                           detail=f"pmr={pmr:.4f} margin={d['margin']:.3f}")
                ev.update(pred=d["pred"], seq_scores=d["scores"], span_pmr=d["span_pmr"], margin=d["margin"])
            if na_why:                        # measured, not graded: gop.txt says NA, gop.jsonl keeps the evidence
                row.update(instrument="na", ok=None, pred="-", detail=na_why)
        if tone is not None and row["kind"] == "tone_only" and not na_why:
            # the tone switch: EXC's evidence above is kept (so the switch can be flipped back from the evidence)
            if tone["mode"] == "tone":
                if which == "na":
                    wav = load_audio_16k(wav_p)
                    z, lp = scorer.posteriors(wav)
                ev["tone"] = measure_tone(scorer, wav, lp, it, tone["model"])
            who, ok, pred, detail = decide_tone_only(it, ev.get("tone"), tested[h], tone)
            row.update(instrument=who, ok=ok, pred=pred, detail=detail)
        rows.append(row)
        evid.append(ev)
    return rows, evid


class Context:
    """Models and configs shared by every leaf of one language scored in one process."""

    def __init__(self, args, lang: str = "en"):
        self.args, self.lang = args, lang
        self.cfg_p = Path(args.config or REPO / "assets" / "gop" / f"config_{lang}.json")
        self.inst_p = Path(args.instrument_config or REPO / "assets" / "gop" / f"instrument_{lang}.json")
        for p in (self.cfg_p, self.inst_p):
            if not p.is_file():
                raise SystemExit(f"error: {p} does not exist")
        self.cfg = json.loads(self.cfg_p.read_text())
        self.inst = json.loads(self.inst_p.read_text())
        self._scorer = self._exc = self._bank = None
        self._exc_cfg = None
        self._cline = None
        self._tone = None

    def load(self):
        if self._scorer is not None:
            return
        from utils.awe import ExemplarBank
        from utils.exc import ExcScorer
        from utils.pron import RECOGNIZER_ID, PronScorer
        a, inst = self.args, self.inst
        self._scorer = PronScorer(self.cfg_p, a.device, lang=self.lang)
        bank_path = REPO / inst["exc_bank"]
        self._exc_cfg = json.loads((REPO / inst["exc_config"]).read_text()) if inst.get("exc_config") else None
        self._bank = ExemplarBank(bank_path) if bank_path.exists() else None
        if exc_decision(inst) == "wccn" and (self._bank is None or self._bank.w is None):
            raise SystemExit(f"error: exc_decision=wccn, but {bank_path} holds no whitened-centroid directions")
        if self._bank is not None:
            self._exc = ExcScorer(self._scorer, self._bank, self._exc_cfg["encoder"],
                                  self._exc_cfg["layer"], a.device)
        self._cline = _config_line(self.cfg, RECOGNIZER_ID, self._exc_cfg if self._bank else None,
                                   self._bank.sha256 if self._bank else None, neither_gate(inst),
                                   bool(inst.get("exc_tested_readings_suffice")), ctc_fallback(inst),
                                   exc_decision(inst), tone_tags(inst))
        self._tone = tone_router(inst, load_model=True)

    def expected_config_line(self) -> str:
        """The `#CONFIG` line a leaf scored now would carry, from the files alone (no model is loaded)."""
        import hashlib
        from utils.pron import RECOGNIZER_ID
        inst = self.inst
        bank_path = REPO / inst["exc_bank"]
        use = bank_path.exists() and (inst["homograph_winner"] == "exc" or inst.get("stress_only_exc"))
        xc = json.loads((REPO / inst["exc_config"]).read_text()) if use and inst.get("exc_config") else None
        sha = hashlib.sha256(bank_path.read_bytes()).hexdigest() if use else None
        return _config_line(self.cfg, RECOGNIZER_ID, xc, sha, neither_gate(inst),
                            bool(inst.get("exc_tested_readings_suffice")), ctc_fallback(inst), exc_decision(inst),
                            tone_tags(inst))

    def exc(self):
        """The EXC scorer when the instrument rule can route any item to it, else None."""
        use = self._bank is not None and (self.inst["homograph_winner"] == "exc" or self.inst.get("stress_only_exc"))
        return self._exc if use else None


def regrade_leaf(inst: dict, data_dir: Path, decode_dir: Path, out_name: str = OUT_NAME) -> int:
    """Re-decide a scored leaf from its evidence under the current `neither_gate` and `ctc_fallback`
    settings and the set's relabelled and excluded items; 0 on success or when nothing changes."""
    from utils.atomic import write_text_atomic
    from utils.exc import decide_from_typ, decide_from_w
    from utils.pron import sense_from_scores
    out_path, ev_path = decode_dir / out_name, decode_dir / JSONL_NAME
    if not (out_path.is_file() and ev_path.is_file()):
        print(f"[regrade] ERROR: {decode_dir} has no {out_name} / {JSONL_NAME}; score it instead", file=sys.stderr)
        return 1
    gate, fallback = neither_gate(inst), ctc_fallback(inst)
    text = out_path.read_text(encoding="utf-8")
    old = text.splitlines()
    foot = {l.split(":", 1)[0]: l.split(":", 1)[1].strip() for l in old if l.startswith("#") and ":" in l}
    # the EXC decision rule is the leaf's own: the whitened-centroid scores are evidence only a leaf graded
    # with that rule holds, so a leaf graded with the other rule has to be scored again from its audio
    wccn = DECISION_TAG in foot.get("#CONFIG", "").split()
    if "exc=" in foot.get("#CONFIG", "") and wccn != (exc_decision(inst) == "wccn"):
        print(f"[regrade] ERROR: {decode_dir} was graded with exc_decision="
              f"{'wccn' if wccn else 'typicality'}, the instrument now says {exc_decision(inst)}; score it instead",
              file=sys.stderr)
        return 1
    items = json.loads((data_dir / "provenance.json").read_text())["items"]
    by_utt = {it["uttid"]: it for it in items}
    tone = tone_router(inst, load_model=False)
    tested = tested_readings(items) if tone is not None else {}
    by_reading = collections.defaultdict(set)
    for it in items:
        by_reading[it.get("wordid")].add(it.get("pos"))

    def pos_of(uttid, gold):
        """The item's category. A leaf of an older build of the set holds other sentences under the same
        ids, so its category is taken from the reading (a reading has one category); the footer check
        below refuses the leaf if that does not reproduce its category counts."""
        it = by_utt.get(uttid)
        if it is not None and it.get("wordid", gold) == gold:
            return it.get("pos")
        cats = by_reading.get(gold, ())
        return next(iter(cats)) if len(cats) == 1 else None

    def gold_of(uttid, gold):
        """The reading the item asks for now: a relabelled item's corrected one, else the row's."""
        it = by_utt.get(uttid)
        if it is not None and (it.get("relabel") or {}).get("from") == gold:
            return it["wordid"]
        return gold

    def excluded(uttid, gold):
        """Does the set exclude the item (the same sentence: it still asks for the row's reading)?"""
        it = by_utt.get(uttid)
        return bool(it is not None and it.get("wordid") == gold and it.get("excluded"))
    evid = [json.loads(l) for l in open(ev_path, encoding="utf-8") if l.strip()]
    ev = {e["uttid"]: e for e in evid}
    rows, was = [], collections.Counter()
    for l in old:
        if not l.strip() or l.startswith(("#", "avg ")):
            continue
        uttid, cell, instrument, _, gold, detail = l.split(None, 5)
        e = ev.get(uttid)
        measured = e.get("instrument") if e else None
        # an item the switched-off fallback graded is `na` in gop.txt and keeps its CTC evidence; so is an excluded
        # item, with the evidence of the instrument that measured it
        # ... and so is, or was, an item the tone switch decides: its row says `tone` or `na`, its evidence EXC's
        if measured is None or not (measured == instrument or instrument == "tone"
                                    or (instrument == "na" and measured in ("ctc", "exc"))):
            print(f"[regrade] ERROR: {decode_dir}: no matching evidence for {uttid}", file=sys.stderr)
            return 1
        if cell != "NA":
            was[pos_of(uttid, gold) or "uncategorized"] += 1
        relabelled, gold = gold != gold_of(uttid, gold), gold_of(uttid, gold)
        row = {"uttid": uttid, "gold": gold, "pos": pos_of(uttid, gold), "instrument": measured, "detail": detail,
               "kind": hetero_kind(by_utt.get(uttid) or {})}
        na_why = EXCLUDED_DETAIL if excluded(uttid, gold) else None
        item = by_utt.get(uttid)
        if (tone is not None and row["kind"] == "tone_only" and not na_why
                and item.get("wordid") == gold):          # the tone switch decides this item
            if tone["mode"] == "tone" and "tone" not in e and not tone_ungraded(item, tested[item["homograph"]], tone):
                print(f"[regrade] ERROR: {decode_dir}: {uttid} has no tone evidence; score it instead",
                      file=sys.stderr)
                return 1
            who, ok, pred, det = decide_tone_only(item, e.get("tone"), tested[item["homograph"]], tone)
            row.update(instrument=who, ok=ok, pred=pred, detail=det)
            rows.append(row)
            continue
        if measured == "exc":
            # no typicalities = the word could not be located in the audio: `neither` either way
            if not e.get("typ"):
                pred = "neither"
            elif wccn:
                if not e.get("w"):
                    print(f"[regrade] ERROR: {decode_dir}: {uttid} has no whitened-centroid scores", file=sys.stderr)
                    return 1
                pred = decide_from_w(e["w"])
            else:
                pred = decide_from_typ(e["typ"], gate)
            if instrument in ("na", "tone") or relabelled:   # graded again, by EXC again, or against another reading
                row["detail"] = exc_detail(e.get("typ") or {}, gold, e.get("w") if wccn else None)
        elif measured == "ctc" and fallback:
            pred = sense_from_scores(e["seq_scores"], e.get("span_pmr"), gate)
            if instrument == "na":            # graded again: its detail comes back from the evidence
                pmr = e["span_pmr"] if e.get("span_pmr") is not None else float("nan")
                row["detail"] = f"pmr={pmr:.4f} margin={e['margin']:.3f}"
        else:
            row.update(instrument="na", ok=None, pred="-",
                       detail=na_why or (FALLBACK_OFF_DETAIL if measured == "ctc" else "-"))
            rows.append(row)
            continue
        e["pred"] = pred
        if na_why:                            # measured, not graded: the evidence keeps its decision
            row.update(instrument="na", ok=None, pred="-", detail=na_why)
        else:
            row.update(ok=bool(pred == gold), pred=pred)
        rows.append(row)
    # the categories must be the ones this leaf was scored with: same item count per category
    then = {}
    for l in old:
        if l.startswith("#POS:"):                 # "#POS: <category, may hold spaces> <acc> <hits>/<total>"
            k, _, frac = l[len("#POS:"):].strip().rsplit(None, 2)
            then[k] = frac.split("/")[1]
    if then != {k: str(v) for k, v in was.items()}:
        print(f"[regrade] ERROR: {decode_dir}: the readings' categories in {data_dir} do not reproduce "
              f"this leaf's category counts; not touched", file=sys.stderr)
        return 1
    config = _TONE_TAG_RX.sub("", foot.get("#CONFIG", "")).replace(f" {GATE_OFF_TAG}", "").replace(
        f" {FALLBACK_OFF_TAG}", "")
    config += ("" if fallback else f" {FALLBACK_OFF_TAG}") + ("" if gate else f" {GATE_OFF_TAG}") + tone_tags(inst)
    # expected = the items the rule grades: the graded rows, plus the set's items the leaf has no wav (row) for
    # (an excluded one is not graded). A leaf of an older, smaller build of the set expects only its own rows.
    text_p = data_dir / "text"
    texts = ({l.split(None, 1)[0] for l in text_p.read_text(encoding="utf-8").splitlines() if l.strip()}
             if text_p.is_file() else set(by_utt))
    row_ids = {r["uttid"] for r in rows}
    missing = (sum(1 for u in texts - row_ids if not (by_utt.get(u) or {}).get("excluded")
                   and not tone_ungraded(by_utt.get(u) or {}, tested.get((by_utt.get(u) or {}).get("homograph"), ()),
                                         tone))
               if len(row_ids & texts) >= 0.98 * len(texts) else 0)
    body = render_homograph(rows, sum(1 for r in rows if r["ok"] is not None) + missing,
                            foot.get("#WINNER", inst["homograph_winner"]), config)
    if "#TAGS" in foot:                       # the bank's `nc` tag does not depend on the decision
        body = body.replace("#CONFIG:", f"#TAGS: {foot['#TAGS']}\n#CONFIG:", 1)
    if body == text:
        print(f"[skip] {out_path} already current")
        return 0
    write_text_atomic(str(ev_path), "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in evid))
    write_text_atomic(str(out_path), body)
    n_ok = sum(1 for r in rows if r["ok"])
    n_sc = sum(1 for r in rows if r["ok"] is not None)
    print(f"[regrade] {out_path}: neither_gate={'on' if gate else 'off'}, ctc_fallback={'on' if fallback else 'off'}, "
          f"{n_ok}/{n_sc} read in the gold sense, {sum(1 for r in rows if r['pred'] == 'neither')} neither", flush=True)
    return 0


def score_leaf(ctx, data_dir: Path, decode_dir: Path) -> int:
    args = ctx.args
    check_family(data_dir)
    if not decode_dir.is_dir():
        raise SystemExit(f"error: {decode_dir} does not exist")
    out_path = decode_dir / args.out
    texts = {l.split(None, 1)[0] for l in open(data_dir / "text", encoding="utf-8") if l.strip()}
    prov = json.loads((data_dir / "provenance.json").read_text())
    items = [it for it in prov["items"] if it["uttid"] in texts]
    if out_path.is_file() and not args.overwrite:
        # current only when it grades every item of the set as built now: a leaf
        # scored on an older, smaller build of the set is rescored
        old = out_path.read_text(encoding="utf-8").splitlines()
        done = {l.split(None, 1)[0]: l.split(None, 5) for l in old if l.strip() and not l.startswith(("#", "avg "))}
        # ... and with the instrument as it is now: the same calibration, recogniser, exemplar bank, candidate
        # rule and gate setting, all of which the `#CONFIG` line records. A leaf graded with another exemplar
        # bank would otherwise sit beside newer ones as if they were comparable.
        want = f"#CONFIG: {ctx.expected_config_line()}"
        same_config = any(l == want for l in old)
        # ... and against the set's current corrections: each row asks for the item's reading, and an excluded
        # item is NA (`--regrade` applies corrections made since without the audio)
        same_items = all(r[4] == it["wordid"]
                         and (r[1] == "NA" and r[5] == EXCLUDED_DETAIL) == bool(it.get("excluded"))
                         for it in items for r in [done.get(it["uttid"])] if r and len(r) == 6)
        if texts <= set(done) and same_config and same_items:
            print(f"[skip] {out_path} already scored (--overwrite to redo)")
            return 0
        print(f"[gop] {out_path} grades {len(texts & set(done))}/{len(texts)} current items"
              + ("" if same_config else "; the instrument changed since it was scored")
              + ("" if same_items else "; the set's items were corrected since") + "; rescoring")
    ctx.load()
    from scripts.score import score_whd_forced_choice as W  # noqa: F401  (English inventory)
    from utils.pron import RECOGNIZER_ID
    scorer, inst = ctx._scorer, ctx.inst
    exc = ctx.exc()
    cline = _config_line(ctx.cfg, RECOGNIZER_ID, ctx._exc_cfg if exc is not None else None,
                         ctx._bank.sha256 if exc is not None else None, neither_gate(inst),
                         bool(inst.get("exc_tested_readings_suffice")), ctc_fallback(inst), exc_decision(inst),
                         tone_tags(inst))
    if ctx.lang == "en":
        inv = W.load_inventory()
        so = W.stress_only_set(inv)
    else:
        inv, so = hetero_inventory(items), set()
    rows, evid = score_homograph(items, decode_dir / "wavs", scorer, exc, inst, inv, so, ctx._tone)
    n_na = sum(1 for r in rows if r["ok"] is None)
    tested = tested_readings(items)
    n_unscoreable = sum(1 for it in items if it.get("excluded")
                        or tone_ungraded(it, tested[it["homograph"]], ctx._tone)
                        or (pick_instrument(it["homograph"], inv, so, inst, exc, tested[it["homograph"]]) == "na"
                            and not (ctx._tone is not None and ctx._tone["mode"] == "tone"
                                     and hetero_kind(it) == "tone_only")))
    n_scored, n_expected = len(rows) - n_na, len(items) - n_unscoreable
    # `#N_EXPECTED` = the items the rule grades (not the NA ones), as `--regrade` writes it
    body = render_homograph(rows, n_expected, inst["homograph_winner"], cline)
    out_path.write_text(body)
    with open(decode_dir / JSONL_NAME, "w", encoding="utf-8") as f:
        for e in evid:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"[gop] {out_path}: {n_scored}/{n_expected} scored", flush=True)
    if n_expected and n_scored < args.min_coverage * n_expected:
        print(f"[gop] ERROR: coverage {n_scored}/{n_expected} below {args.min_coverage}", file=sys.stderr)
        return 1
    return 0


def main():
    ap = argparse.ArgumentParser(description="Pronunciation grade for homograph_* sets.")
    ap.add_argument("--data", help="data/homograph_<ref>/<lang>")
    ap.add_argument("--decode", help="results/<sys>/<set>/<lang>")
    ap.add_argument("--leaves-file", help="TSV of <data><TAB><decode> lines; models load once for all of them")
    ap.add_argument("--config", default=None)
    ap.add_argument("--instrument-config", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=OUT_NAME)
    ap.add_argument("--min-coverage", type=float,
                    default=float(os.environ.get("SCORE_MIN_COVERAGE", "0.98")))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--regrade", action="store_true",
                    help="re-decide scored leaves from their gop.jsonl evidence under the current "
                         "neither_gate and ctc_fallback settings and the set's relabelled and excluded items "
                         "(CPU, no audio); Japanese leaves are left as they are")
    args = ap.parse_args()
    if args.leaves_file:
        pairs = [l.rstrip("\n").split("\t") for l in open(args.leaves_file, encoding="utf-8") if l.strip()]
    elif args.data and args.decode:
        pairs = [[args.data, args.decode]]
    else:
        ap.error("give --data and --decode, or --leaves-file")
    for d, _ in pairs:
        check_family(Path(d))                     # reject other sets before loading anything
    ctxs = {}
    rc = 0
    for d, o in pairs:
        lang = Path(d).resolve().name
        if args.regrade:
            if lang != "ja":
                ip = Path(args.instrument_config or REPO / "assets" / "gop" / f"instrument_{lang}.json")
                rc |= regrade_leaf(json.loads(ip.read_text()), Path(d), Path(o), args.out)
            continue
        if lang == "ja":       # graded by kana transcription (scripts/analysis/homograph_kana_check.py, score_joyo.py)
            cmd = [sys.executable, str(Path(__file__).with_name("score_joyo.py")), "--data", d, "--decode", o]
            rc |= subprocess.run(cmd + (["--overwrite"] if args.overwrite else [])).returncode
            continue
        if lang not in ctxs:
            ctxs[lang] = Context(args, lang)
        rc |= score_leaf(ctxs[lang], Path(d), Path(o))
    return rc


if __name__ == "__main__":
    sys.exit(main())
