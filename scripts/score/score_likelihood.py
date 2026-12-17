#!/usr/bin/env python3
"""Teacher-forced likelihood and minimal-pair scorer.

Scores real speech (or minimal pairs) under an autoregressive multi-codebook TTS
model with one teacher-forced forward pass: no generation, no ASR. Backends live in
`utils/likelihood_backend.py` (`hf_qwen3_tts`, `lingua_zonos`, `mock`, `zonos3_lm`).

Modes:
  --mode nll
      Per-codebook-level NLL (`cb0` semantic vs `cb1..K-1` acoustic), duration-position
      quartiles (onset -> tail), and each utterance's rarest word joined against the
      `corpus_10pct` corpus frequency table (`utils/freq.py`; `--freq-table`, else
      $ZTTS3_FREQ_TABLE, `_cache/corpus_10pct_freq.tsv.gz`, `assets/freq/corpus_10pct_eval_vocab.tsv.gz`).
      Writes likelihood_nll.jsonl (one row per utterance), likelihood_nll.txt and
      likelihood_meta.json (summary + backend metadata).
  --mode minimal_pairs
      Teacher-forced minimal-pair preference, delta_NLL = NLL(foil) - NLL(correct)
      (> 0: the model prefers the correct item), over the auto-built suites
      `punctuation` (? vs . on real utterances), `lexical` (one content word swapped),
      `speaker_match` (true vs mismatched speaker prompt), or a `--pairs-jsonl` spec
      (pair_type audio | text | speaker). Writes likelihood_pairs.jsonl and
      likelihood_pairs.txt (and likelihood_meta.json in this mode alone). Besides
      the per-frame-mean deltas, every pair gets summed margins (sum of NLL over
      the utterance, cb0 and total); audio pairs with `correct_span_s` /
      `foil_span_s` ([start, end] seconds of the target words, e.g. the Kokoro
      probe set `data/lik_probes/en/pairs.jsonl` from scripts/prep/build_lik_probes.py)
      also get span margins: summed NLL over the target frames only, and window
      margins: the same number of frames on both sides from each span's start,
      as many as the longer span holds (readings of different length).
      Accuracy = share of pairs with margin > 0. Relative audio paths in the
      spec resolve against the repo root.
  --mode both
      nll, then minimal_pairs.

Inputs: `--data data/<set>/<lang>` (default from --task/--lang) gives `text` /
`prompt_text` and the real recordings (`target_wav.scp` for in-the-wild sets, else
`prompt_wav.scp`; falls back to `results/gt_<task>/<lang>/wav.scp`).

Outputs: every file goes into `results/<system>/likelihood_<task>_<lang>/`
(`--out-dir` overrides), written atomically; a rerun replaces them. This is not a
decode leaf (`results/<system>/<set>/<lang>/` holds generated audio; this scorer reads
the set's real recordings), so it sits beside the leaves where
`scripts/results_doc/build_likelihood.py` collects every `results/*/likelihood_*/`.

Running: from the repo root with `.venv/bin/python` (torch, transformers and
vllm_omni are in the repo venv). One GPU (`--device cuda`) scores ~50 utterances in
seconds; `--device cpu --threads N` works but is slow. `lingua_zonos` reads the host
paths documented in `utils/likelihood_backend.py` (configure `ZONOS3_ENV` or `.env`
or set the variables); `hf_qwen3_tts` needs the checkpoint in the local HF cache.

    .venv/bin/python scripts/score/score_likelihood.py \\
        --mode both --backend hf_qwen3_tts \\
        --model-id Qwen/Qwen3-TTS-12Hz-0.6B-Base \\
        --system omni_qwen3-tts-0.6b --task in-the-wild --lang en \\
        --limit 48 --device cuda
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.atomic import write_json_atomic, write_text_atomic  # noqa: E402
from utils.freq import (  # noqa: E402
    CORPUS_BANDS,
    FreqTable,
    load_freq_table,
    prepare_tokens_fast,
)
from utils.likelihood_backend import make_likelihood_backend  # noqa: E402
from utils.scp import load_scp, load_text  # noqa: E402


def _default_freq_path() -> str | None:
    for rel in (
        os.environ.get("ZTTS3_FREQ_TABLE", ""),
        str(REPO / "scripts" / "results_doc" / "_cache" / "corpus_10pct_freq.tsv.gz"),
        str(REPO / "assets" / "freq" / "corpus_10pct_eval_vocab.tsv.gz"),
    ):
        if rel and os.path.isfile(rel):
            return rel
    return None


def _assign_corpus_band(log10_f: float | None) -> str:
    if log10_f is None:
        return "unseen"
    for b in CORPUS_BANDS[1:]:
        lo = b["lo"]
        hi = b["hi"]
        if (lo is None or log10_f >= lo) and (hi is None or log10_f < hi):
            return str(b["key"])
    return str(CORPUS_BANDS[-1]["key"])


# ---------------------------------------------------------------------------
# Utterance frequency & stratification helpers
# ---------------------------------------------------------------------------
def utterance_rarest_word(
    text: str, lang: str, freq_table: FreqTable | None
) -> dict[str, Any]:
    toks = prepare_tokens_fast(text, lang)
    if not toks or freq_table is None:
        return {
            "rarest_word": None,
            "rarest_log10_freq": None,
            "rarest_count": None,
            "freq_band": None,
            "n_words": len(toks),
        }
    best_tok = None
    best_logf = float("inf")
    best_cnt = 0.0
    for tok in toks:
        f_sub, _f_ful, c_sub, _c_ful = freq_table.lookup(lang, tok)
        if f_sub <= 0.0:
            return {
                "rarest_word": tok,
                "rarest_log10_freq": None,
                "rarest_count": 0,
                "freq_band": "unseen",
                "n_words": len(toks),
            }
        lf = math.log10(f_sub)
        if lf < best_logf:
            best_logf = lf
            best_tok = tok
            best_cnt = c_sub
    if best_tok is None or not math.isfinite(best_logf):
        return {
            "rarest_word": toks[0],
            "rarest_log10_freq": None,
            "rarest_count": 0,
            "freq_band": "unseen",
            "n_words": len(toks),
        }
    return {
        "rarest_word": best_tok,
        "rarest_log10_freq": round(float(best_logf), 4),
        "rarest_count": int(round(best_cnt)),
        "freq_band": _assign_corpus_band(best_logf),
        "n_words": len(toks),
    }


def load_dataset_items(
    task: str,
    lang: str,
    data_dir: str | None = None,
    wav_scp: str | None = None,
    ref_scp: str | None = None,
) -> list[dict[str, str | None]]:
    ddir = data_dir or str(REPO / "data" / task / lang)
    is_itw = task.startswith("in-the-wild")
    text_file = os.path.join(ddir, "text" if is_itw else "prompt_text")
    if not os.path.isfile(text_file):
        text_file = os.path.join(ddir, "text")
    texts = load_text(text_file)

    if wav_scp:
        audio_map = load_scp(wav_scp)
    elif is_itw:
        cand = os.path.join(ddir, "target_wav.scp")
        if not os.path.isfile(cand):
            cand = str(REPO / "results" / "gt_in-the-wild" / lang / "wav.scp")
        audio_map = load_scp(cand)
    else:
        cand = os.path.join(ddir, "prompt_wav.scp")
        if not os.path.isfile(cand):
            cand = str(REPO / "results" / "gt_clean" / lang / "wav.scp")
        audio_map = load_scp(cand)

    if ref_scp:
        prompt_map = load_scp(ref_scp)
    else:
        cand = os.path.join(ddir, "prompt_wav.scp")
        prompt_map = load_scp(cand) if os.path.isfile(cand) else {}

    def _abs(p: str | None) -> str | None:
        if not p:
            return None
        return p if os.path.isabs(p) else str(REPO / p)

    items = []
    for uid, txt in texts.items():
        ap = _abs(audio_map.get(uid))
        if not ap or not os.path.isfile(ap):
            continue
        rp = _abs(prompt_map.get(uid)) if (ref_scp or is_itw) else None
        if rp and not os.path.isfile(rp):
            rp = None
        items.append({"uid": uid, "text": txt, "audio": ap, "ref_audio": rp})
    return items


def stratified_subset(
    items: list[dict[str, Any]],
    lang: str,
    freq_table: FreqTable | None,
    limit: int,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Deterministic subset stratified across corpus_10pct frequency bands."""
    if limit <= 0 or len(items) <= limit:
        return items
    rng = np.random.default_rng(seed)
    by_band: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        finfo = utterance_rarest_word(it["text"], lang, freq_table)
        b = finfo["freq_band"] or "unknown"
        by_band.setdefault(b, []).append(it)
    bands = sorted(by_band.keys())
    per = max(1, limit // max(1, len(bands)))
    chosen: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    for b in bands:
        arr = list(by_band[b])
        idx = rng.permutation(len(arr))
        arr = [arr[i] for i in idx]
        chosen.extend(arr[:per])
        leftovers.extend(arr[per:])
    if len(chosen) < limit and leftovers:
        idx = rng.permutation(len(leftovers))
        chosen.extend(leftovers[i] for i in idx[: limit - len(chosen)])
    return chosen[:limit]


# ---------------------------------------------------------------------------
# Auto-constructed minimal-pair suites (real human audio, zero ASR bias)
# ---------------------------------------------------------------------------
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]{3,}")


def _swap_content_word(text: str, pool: list[str], seed_key: str) -> tuple[str, str, str] | None:
    """Replace one content word (>=4 chars) with a length-matched foil from pool."""
    matches = list(_WORD_RE.finditer(text))
    if not matches or not pool:
        return None
    # Prefer the longest (typically rarest / most lexical) word in the utterance
    matches.sort(key=lambda m: (-len(m.group(0)), m.start()))
    target = matches[0]
    w = target.group(0)
    h = int.from_bytes(hashlib.sha256(seed_key.encode("utf-8")).digest()[:4], "little")
    cands = [p for p in pool if p.lower() != w.lower() and abs(len(p) - len(w)) <= 2]
    if not cands:
        cands = [p for p in pool if p.lower() != w.lower()]
    if not cands:
        return None
    foil = cands[h % len(cands)]
    if w[0].isupper():
        foil = foil.capitalize()
    new_text = text[: target.start()] + foil + text[target.end() :]
    return new_text, w, foil


def build_auto_minimal_pairs(
    items: list[dict[str, Any]],
    lang: str,
    max_per_suite: int = 20,
) -> list[dict[str, Any]]:
    """Build three teacher-forced minimal-pair suites from real speech items:
      1. punctuation: terminal `?` <-> `.` flip on real sentences ending with ? or .
      2. lexical: single content-word substitution in text given real audio
      3. speaker_match: true prompt speaker vs mismatched prompt speaker
    """
    pairs: list[dict[str, Any]] = []

    # 1. Punctuation (? vs .)
    q_items = [it for it in items if it["text"].strip().endswith("?")]
    s_items = [it for it in items if it["text"].strip().endswith(".") and "?" not in it["text"]]
    half = max(1, max_per_suite // 2)
    for it in q_items[:half]:
        t = it["text"].strip()
        pairs.append({
            "pair_id": f"punct_q_{it['uid']}",
            "suite": "punctuation",
            "pair_type": "text",
            "uid": it["uid"],
            "audio": it["audio"],
            "ref_audio": it.get("ref_audio"),
            "correct_text": t,
            "foil_text": t[:-1] + ".",
            "lang": lang,
            "contrast": "? vs .",
        })
    for it in s_items[: max_per_suite - min(half, len(q_items))]:
        t = it["text"].strip()
        pairs.append({
            "pair_id": f"punct_s_{it['uid']}",
            "suite": "punctuation",
            "pair_type": "text",
            "uid": it["uid"],
            "audio": it["audio"],
            "ref_audio": it.get("ref_audio"),
            "correct_text": t,
            "foil_text": t[:-1] + "?",
            "lang": lang,
            "contrast": ". vs ?",
        })

    # 2. Lexical content-word substitution
    vocab_pool = sorted({
        m.group(0).lower()
        for it in items
        for m in _WORD_RE.finditer(it["text"])
        if len(m.group(0)) >= 5
    })
    lex_n = 0
    for it in items:
        if lex_n >= max_per_suite:
            break
        sw = _swap_content_word(it["text"], vocab_pool, it["uid"])
        if not sw:
            continue
        foil_txt, orig_w, foil_w = sw
        pairs.append({
            "pair_id": f"lex_{it['uid']}",
            "suite": "lexical",
            "pair_type": "text",
            "uid": it["uid"],
            "audio": it["audio"],
            "ref_audio": it.get("ref_audio"),
            "correct_text": it["text"],
            "foil_text": foil_txt,
            "lang": lang,
            "contrast": f"{orig_w} -> {foil_w}",
        })
        lex_n += 1

    # 3. Speaker-match (held-out prompt of same speaker vs different speaker)
    with_ref = [it for it in items if it.get("ref_audio")]
    if len(with_ref) >= 2:
        k = min(max_per_suite, len(with_ref))
        for i in range(k):
            it = with_ref[i]
            other = with_ref[(i + k // 2 + 1) % len(with_ref)]
            if other["ref_audio"] == it["ref_audio"]:
                continue
            pairs.append({
                "pair_id": f"spk_{it['uid']}",
                "suite": "speaker_match",
                "pair_type": "speaker",
                "uid": it["uid"],
                "audio": it["audio"],
                "text": it["text"],
                "correct_ref_audio": it["ref_audio"],
                "foil_ref_audio": other["ref_audio"],
                "lang": lang,
                "contrast": f"{it['uid']} vs {other['uid']}",
            })

    return pairs


# ---------------------------------------------------------------------------
# Main modes
# ---------------------------------------------------------------------------
def run_nll(args, backend) -> int:
    freq_path = args.freq_table or _default_freq_path()
    freq_table = load_freq_table(freq_path, langs=[args.lang]) if freq_path and os.path.isfile(freq_path) else None
    items = load_dataset_items(args.task, args.lang, args.data, args.wav_scp, args.ref_scp)
    if args.stratify and args.limit > 0:
        items = stratified_subset(items, args.lang, freq_table, args.limit, seed=args.seed)
    elif args.limit > 0:
        items = items[: args.limit]

    os.makedirs(args.out_dir, exist_ok=True)
    out_jsonl = os.path.join(args.out_dir, "likelihood_nll.jsonl")
    out_txt = os.path.join(args.out_dir, "likelihood_nll.txt")
    t0 = time.time()
    print(f"[likelihood:nll] {args.system} ({args.backend}) on {args.task}/{args.lang}: {len(items)} items",
          flush=True)

    rows = []
    for idx, it in enumerate(items, 1):
        res = backend.score_utterance(
            it["audio"], it["text"], lang=args.lang, ref_audio_path=it.get("ref_audio")
        )
        finfo = utterance_rarest_word(it["text"], args.lang, freq_table)
        rec = {
            "uid": it["uid"],
            "system": args.system,
            "task": args.task,
            "lang": args.lang,
            "text": it["text"],
            **res.to_dict(),
            **finfo,
        }
        rows.append(rec)
        if idx % 10 == 0 or idx == len(items):
            print(
                f"  {idx}/{len(items)} ({time.time()-t0:.1f}s) "
                f"last cb0={res.cb0_nll:.3f} ac={res.acoustic_nll:.3f} T={res.n_frames}",
                flush=True,
            )

    write_text_atomic(out_jsonl, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    cb0s = [r["cb0_nll"] for r in rows]
    acs = [r["acoustic_nll"] for r in rows]
    tots = [r["nll_total"] for r in rows]
    per_cb_mean = [
        round(float(np.mean([r["nll_per_cb"][k] for r in rows])), 5)
        for k in range(len(rows[0]["nll_per_cb"]))
    ] if rows else []

    summary = {
        "system": args.system,
        "task": args.task,
        "lang": args.lang,
        "n_utts": len(rows),
        "n_frames": int(sum(r["n_frames"] for r in rows)),
        "total_dur_s": round(float(sum(r["dur_s"] for r in rows)), 2),
        "cb0_nll_mean": round(float(np.mean(cb0s)), 5) if cb0s else None,
        "acoustic_nll_mean": round(float(np.mean(acs)), 5) if acs else None,
        "total_nll_mean": round(float(np.mean(tots)), 5) if tots else None,
        "nll_per_cb_mean": per_cb_mean,
        "non_streaming": bool(args.non_streaming),
        **backend.meta(),
    }
    write_json_atomic(os.path.join(args.out_dir, "likelihood_meta.json"), summary, indent=2)
    write_text_atomic(
        out_txt,
        f"SYSTEM: {args.system}\nTASK: {args.task}\nLANG: {args.lang}\n"
        f"N_UTTS: {summary['n_utts']}\nN_FRAMES: {summary['n_frames']}\n"
        f"CB0_NLL: {summary['cb0_nll_mean']}\nACOUSTIC_NLL: {summary['acoustic_nll_mean']}\n"
        f"TOTAL_NLL: {summary['total_nll_mean']}\n",
    )
    print(
        f"[likelihood:nll] DONE {args.system} {args.task}/{args.lang}: "
        f"cb0={summary['cb0_nll_mean']:.4f}, ac={summary['acoustic_nll_mean']:.4f}, "
        f"total={summary['total_nll_mean']:.4f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return 0


def run_minimal_pairs(args, backend) -> int:
    if args.pairs_jsonl:
        pairs = [
            json.loads(line)
            for line in Path(args.pairs_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        items = load_dataset_items(args.task, args.lang, args.data, args.wav_scp, args.ref_scp)
        pairs = build_auto_minimal_pairs(items, args.lang, max_per_suite=args.max_per_suite)

    if args.limit > 0:
        pairs = pairs[: args.limit]
    os.makedirs(args.out_dir, exist_ok=True)
    out_jsonl = os.path.join(args.out_dir, "likelihood_pairs.jsonl")
    out_txt = os.path.join(args.out_dir, "likelihood_pairs.txt")
    t0 = time.time()
    print(f"[likelihood:pairs] {args.system} ({args.backend}): {len(pairs)} minimal pairs", flush=True)

    def _abs(p: str | None) -> str | None:
        return p if not p or os.path.isabs(p) else str(REPO / p)

    rows = []
    for idx, p in enumerate(pairs, 1):
        pt = p["pair_type"]
        lg = p.get("lang", args.lang)
        if pt == "audio":
            res = backend.score_audio_pair(
                _abs(p["correct_audio"]), _abs(p["foil_audio"]), p["text"], lang=lg,
                ref_audio_path=_abs(p.get("ref_audio")),
                correct_span_s=p.get("correct_span_s"), foil_span_s=p.get("foil_span_s"),
            )
        elif pt == "text":
            res = backend.score_text_pair(
                _abs(p["audio"]), p["correct_text"], p["foil_text"], lang=lg, ref_audio_path=_abs(p.get("ref_audio"))
            )
        elif pt == "speaker":
            res = backend.score_speaker_pair(
                _abs(p["audio"]), p["text"], _abs(p["correct_ref_audio"]), _abs(p["foil_ref_audio"]), lang=lg
            )
        else:
            raise ValueError(f"Unsupported pair_type={pt!r}")
        rec = {
            "pair_id": p["pair_id"],
            "suite": p.get("suite", "custom"),
            "uid": p.get("uid", ""),
            "system": args.system,
            "lang": lg,
            "contrast": p.get("contrast", ""),
            **({"voice": p["voice"]} if p.get("voice") else {}),
            **res.to_dict(),
        }
        rows.append(rec)
        if idx % 10 == 0 or idx == len(pairs):
            print(
                f"  {idx}/{len(pairs)} ({time.time()-t0:.1f}s) "
                f"{rec['suite']} d_cb0={res.delta_cb0:+.4f} d_ac={res.delta_acoustic:+.4f}",
                flush=True,
            )

    write_text_atomic(out_jsonl, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    by_suite: dict[str, list[dict]] = {}
    for r in rows:
        by_suite.setdefault(r["suite"], []).append(r)
    lines = [f"SYSTEM: {args.system}", f"N_PAIRS: {len(rows)}"]

    def _acc_mean(srows: list[dict], key: str) -> tuple[int, float, float] | None:
        vals = [float(r[key]) for r in srows if r.get(key) is not None]
        if not vals:
            return None
        return len(vals), 100.0 * sum(1 for v in vals if v > 0.0) / len(vals), float(np.mean(vals))

    for suite, srows in sorted(by_suite.items()):
        acc_cb0 = 100.0 * sum(1 for r in srows if r["preferred_cb0"]) / len(srows)
        acc_tot = 100.0 * sum(1 for r in srows if r["preferred_total"]) / len(srows)
        d_cb0 = float(np.mean([r["delta_cb0"] for r in srows]))
        d_ac = float(np.mean([r["delta_acoustic"] for r in srows]))
        line = (
            f"SUITE {suite}: n={len(srows)} acc_cb0={acc_cb0:.1f}% acc_total={acc_tot:.1f}% "
            f"mean_d_cb0={d_cb0:+.4f} mean_d_ac={d_ac:+.4f}"
        )
        for tag in ("sum", "span", "win"):
            c0 = _acc_mean(srows, f"delta_cb0_{tag}")
            ct = _acc_mean(srows, f"delta_total_{tag}")
            if c0 and ct:
                line += (
                    f" | {tag}: n={c0[0]} acc_cb0={c0[1]:.1f}% acc_total={ct[1]:.1f}% "
                    f"mean_d_cb0={c0[2]:+.3f} mean_d_total={ct[2]:+.3f}"
                )
        lines.append(line)
    write_text_atomic(out_txt, "\n".join(lines) + "\n")
    if args.mode == "minimal_pairs":
        write_json_atomic(
            os.path.join(args.out_dir, "likelihood_meta.json"),
            {"system": args.system, "task": args.task, "lang": args.lang, "n_pairs": len(rows),
             "pairs_jsonl": args.pairs_jsonl, "non_streaming": bool(args.non_streaming), **backend.meta()},
            indent=2,
        )
    print("\n".join(lines), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=["nll", "minimal_pairs", "both"], required=True)
    ap.add_argument("--backend", choices=["hf_qwen3_tts", "lingua_zonos", "mock", "zonos3_lm"], required=True)
    ap.add_argument("--model-id", required=True, help="HF repo id or local checkpoint path")
    ap.add_argument("--system", required=True, help="system name in results/ (e.g. omni_qwen3-tts-0.6b)")
    ap.add_argument("--task", default="in-the-wild", help="source task (clean, in-the-wild, clean_mini, ...)")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--data", default=None, help="data dir (default: data/<task>/<lang>)")
    ap.add_argument("--wav-scp", default=None)
    ap.add_argument("--ref-scp", default=None)
    ap.add_argument("--pairs-jsonl", default=None, help="explicit minimal-pair JSONL spec")
    ap.add_argument("--freq-table", default=None, help="override corpus_10pct freq TSV.gz")
    ap.add_argument("--out-dir", default=None,
                    help="output dir (default: results/<system>/likelihood_<task>_<lang>)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--non-streaming", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--speaker-mode", default="reference", choices=["reference", "embedding", "unconditioned"],
                    help="speaker conditioning mode for lingua_zonos (reference prefix vs ownmect_s2 embedding)")
    ap.add_argument("--code-cache-dir", default=None, help="disk cache for dual-codec tokens & speaker embeddings")
    ap.add_argument("--server", default=os.environ.get("ZONOS3_NLL_SERVER", ""),
                    help="zonos3_lm: URL of scripts/gen/zonos3_nll_server.py")
    ap.add_argument("--stratify", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-per-suite", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.out_dir:
        args.out_dir = str(REPO / "results" / args.system / f"likelihood_{args.task}_{args.lang}")

    backend = make_likelihood_backend(
        args.backend,
        model_id=args.model_id,
        device=args.device,
        dtype=args.dtype,
        non_streaming=args.non_streaming,
        threads=args.threads,
        speaker_mode=args.speaker_mode,
        code_cache_dir=args.code_cache_dir,
        server=args.server,
    )
    if args.mode == "nll":
        return run_nll(args, backend)
    if args.mode == "minimal_pairs":
        return run_minimal_pairs(args, backend)
    rc = run_nll(args, backend)
    if rc != 0:
        return rc
    return run_minimal_pairs(args, backend)


if __name__ == "__main__":
    raise SystemExit(main())
