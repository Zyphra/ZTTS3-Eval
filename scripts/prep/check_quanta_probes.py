#!/usr/bin/env python3
"""Content gate of the quanta probes: keep a rendered pair only when both Kokoro renderings say what they should.

    .venv/bin/python scripts/prep/check_quanta_probes.py --out data/quanta_probes/en [--device cpu --threads 32]

Reads `<out>.partial/{plan.jsonl, rendered-*.jsonl, wavs/}` (`scripts/prep/build_quanta_probes.py plan/render`)
and writes `gate.jsonl` (one verdict per rendered pair) and `gate_meta.json`; `build_quanta_probes.py finalize`
keeps the passing pairs. By the quantum's `check`:

  asr    Parakeet-CTC spoken-form transcripts (nvidia/parakeet-ctc-1.1b, the norm scorer's model, run in-process
         with `scripts/score/serve_parakeet.py`'s padding and greedy decoding): `correct_target` in the correct
         rendering's transcript and `foil_target` in the foil's (token runs of `utils.text_norm.prepare`), and
         neither target in the other rendering's transcript unless it is part of the other target.
  count  the same transcripts: `unit` said exactly `n_correct` / `n_foil` times
         (`scripts/score/score_repetition.count_unit_occurrences`).
  phone  `scripts/score/score_irregular.py`'s forced choice (PhoneticXeus, accepted readings vs foil, affricates
         split by `recognizer_ipa`): the correct rendering graded `canonical`, the foil `foil`.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.atomic import write_json_atomic, write_text_atomic  # noqa: E402

ASR_MODEL = "nvidia/parakeet-ctc-1.1b"
PAD_SEC = 0.5   # scripts/score/serve_parakeet.py --pad-sec
SR16 = 16000


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class Parakeet:
    """In-process twin of `scripts/score/serve_parakeet.py` (same model, padding and greedy CTC decoding)."""

    def __init__(self, device: str, batch: int):
        import torch
        from transformers import AutoProcessor, ParakeetForCTC

        self.torch, self.device, self.batch = torch, device, batch
        self.proc = AutoProcessor.from_pretrained(ASR_MODEL)
        self.model = ParakeetForCTC.from_pretrained(ASR_MODEL, torch_dtype=torch.float32).to(device).eval()

    @staticmethod
    def _load(path: str) -> np.ndarray:
        import librosa
        import soundfile as sf

        a, sr = sf.read(path, dtype="float32")
        if a.ndim > 1:
            a = a.mean(axis=1)
        if sr != SR16:
            a = librosa.resample(a, orig_sr=sr, target_sr=SR16)
        pad = np.zeros(int(PAD_SEC * SR16), dtype=np.float32)
        return np.concatenate([pad, a.astype(np.float32), pad])

    def __call__(self, paths: list[str]) -> dict[str, str]:
        audio = {p: self._load(p) for p in paths}
        order = sorted(paths, key=lambda p: len(audio[p]))
        out = {}
        for i in range(0, len(order), self.batch):
            chunk = order[i:i + self.batch]
            x = self.proc([audio[p] for p in chunk], sampling_rate=SR16, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                ids = self.model.generate(**x)
            out.update(zip(chunk, self.proc.batch_decode(ids, skip_special_tokens=True)))
        return out


def _toks(s: str) -> list[str]:
    """Spoken-form tokens; "oh" as "o", the way Parakeet writes the clock's "ten oh five"."""
    from utils.text_norm import prepare
    return ["o" if t == "oh" else t for t in prepare(s or "", "en").split()]


def _has(seq: list[str], sub: list[str]) -> bool:
    """`sub` in `seq` as whole tokens, spacing aside: Parakeet writes a spelled letter run as one word ("m l" ->
    "ml", "x v i" -> "xvi", "k m h" -> "k mh"), so `sub`'s letters must start and end at token boundaries of `seq`."""
    if not sub:
        return False
    target, joined = "".join(sub), "".join(seq)
    starts, pos = [], 0
    for t in seq:
        starts.append(pos)
        pos += len(t)
    ends = {s + len(t) for s, t in zip(starts, seq)}
    return any(joined.startswith(target, s) and s + len(target) in ends for s in starts)


def asr_verdict(item: dict, hyp_c: str, hyp_f: str) -> tuple[bool, str]:
    ct, ft, hc, hf = _toks(item["correct_target"]), _toks(item["foil_target"]), _toks(hyp_c), _toks(hyp_f)
    if not _has(hc, ct):
        return False, "correct_not_heard"
    if not _has(hf, ft):
        return False, "foil_not_heard"
    if not _has(ct, ft) and _has(hc, ft):
        return False, "foil_in_correct"
    if not _has(ft, ct) and _has(hf, ct):
        return False, "correct_in_foil"
    return True, "ok"


def count_verdict(item: dict, hyp_c: str, hyp_f: str) -> tuple[bool, str]:
    from scripts.score.score_repetition import count_unit_occurrences

    nc, nf = count_unit_occurrences(hyp_c, item["unit"]), count_unit_occurrences(hyp_f, item["unit"])
    if nc != item["n_correct"]:
        return False, f"correct_heard_{nc}"
    if nf != item["n_foil"]:
        return False, f"foil_heard_{nf}"
    return True, "ok"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="data/quanta_probes/en")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    out = Path(args.out) if Path(args.out).is_absolute() else REPO / args.out
    part = out.with_name(out.name + ".partial")
    import torch
    torch.set_num_threads(args.threads)

    plan = {p["pair_id"]: p for p in _read_jsonl(part / "plan.jsonl")}
    rendered = [r for f in sorted(glob.glob(str(part / "rendered-*.jsonl"))) for r in _read_jsonl(Path(f))
                if r["status"] == "ok"]
    wav = lambda r, side: str(part / "wavs" / Path(r["row"][f"{side}_audio"]).name)  # noqa: E731
    t0 = time.time()
    verdicts, extra = {}, {}

    spoken = [r for r in rendered if plan[r["pair_id"]]["check"] in ("asr", "count")]
    if spoken:
        asr = Parakeet(args.device, args.batch)
        hyps = asr([wav(r, s) for r in spoken for s in ("correct", "foil")])
        for r in spoken:
            it = plan[r["pair_id"]]
            hc, hf = hyps[wav(r, "correct")], hyps[wav(r, "foil")]
            verdicts[r["pair_id"]] = (asr_verdict if it["check"] == "asr" else count_verdict)(it, hc, hf)
            extra[r["pair_id"]] = {"hyp_correct": hc, "hyp_foil": hf}
        print(f"[gate] {len(spoken)} spoken pairs transcribed ({time.time() - t0:.0f}s)", flush=True)

    phone = [r for r in rendered if plan[r["pair_id"]]["check"] == "phone"]
    cfg = REPO / "assets" / "gop" / "config_en.json"
    if phone:
        from scripts.score.score_irregular import candidates, config_line, grade_choice, recognizer_ipa
        from utils.pron import PronScorer, load_audio_16k

        scorer = PronScorer(config_path=str(cfg), device=args.device, lang="en")
        for r in phone:
            it = plan[r["pair_id"]]
            cands = [{**c, "ipa": recognizer_ipa(c["ipa"])} for c in candidates(it)]
            preds = {}
            for side in ("correct", "foil"):
                _z, lp = scorer.posteriors(load_audio_16k(wav(r, side)))
                d = scorer.decide_sense(lp, it["text"], tuple(it["span"]), cands)
                g = grade_choice(d["scores"], d["span_pmr"])
                preds[side] = (g["pred"], round(g["margin"], 3))
            ok = preds["correct"][0] == "canonical" and preds["foil"][0] == "foil"
            reason = "ok" if ok else f"correct_{preds['correct'][0]}_foil_{preds['foil'][0]}"
            verdicts[r["pair_id"]] = (ok, reason)
            extra[r["pair_id"]] = {"pred_correct": preds["correct"], "pred_foil": preds["foil"]}
        print(f"[gate] {len(phone)} phone pairs graded ({time.time() - t0:.0f}s)", flush=True)

    lines = [json.dumps({"pair_id": pid, "check": plan[pid]["check"], "pass": ok, "reason": reason, **extra[pid]},
                        ensure_ascii=False) + "\n" for pid, (ok, reason) in verdicts.items()]
    write_text_atomic(str(part / "gate.jsonl"), "".join(lines))
    by = Counter((plan[p]["suite"], ok) for p, (ok, _r) in verdicts.items())
    write_json_atomic(str(part / "gate_meta.json"), {
        "asr_model": ASR_MODEL, "asr_pad_sec": PAD_SEC,
        "phone_config": (config_line(str(cfg)) if phone else None),
        "device": args.device, "n_checked": len(verdicts),
        "passed": sum(ok for ok, _ in verdicts.values()),
        "per_quantum": {q: {"pass": by[(q, True)], "fail": by[(q, False)]} for q in sorted({s for s, _ in by})},
        "date": datetime.date.today().isoformat(), "seconds": round(time.time() - t0, 1),
    }, indent=2)
    print(f"[gate] {sum(ok for ok, _ in verdicts.values())}/{len(verdicts)} pairs pass -> {part / 'gate.jsonl'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
