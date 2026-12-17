"""Find ZONOS3 Mini's text-alignment heads for LACI.

Generates --n zero-shot sentences with an all-heads probe (every q head of both global-attention layers, layers 3 and
7), records per decode step each head's attention argmax / centroid / text mass / entropy over the text span, and keeps
the heads whose reading is a monotone sweep over the whole text.

Per head, per utterance, then averaged over utterances:
  text_mass  mean softmax mass on the text keys
  corr       Pearson(step, centroid)
  mono       fraction of steps whose argmax >= the previous argmax - 1
  coverage   max argmax / (text_len - 1)
  entropy    mean entropy (nats) of the normalized text distribution
Qualifying head: text_mass >= 0.3, corr >= 0.9, mono >= 0.9, coverage >= 0.9; at most 4 are kept, ranked by
corr * text_mass. With none, the best head by corr * text_mass is taken as a fallback when its corr >= 0.8; otherwise
the table is printed and the exit code is 2. Per-head ACI radius = clamp(round(8 * entropy) + 1, 2, 8).

Run in the ZONOS3 interpreter (configure ZONOS3_ENV / .env; CUDA_VISIBLE_DEVICES pins the GPU).
"""
import argparse
import json
import os
import random
import statistics
import sys
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from scripts.gen import generate_zonos3_inproc as gz  # noqa: E402

MIN_MASS, MIN_CORR, MIN_MONO, MIN_COV, MAX_HEADS, FALLBACK_CORR = 0.3, 0.9, 0.9, 0.9, 4, 0.8


class Recorder:
    """Per step: [argmax, centroid, text mass, entropy] for every head (kept on the GPU until the run ends)."""

    def __init__(self):
        self.heads = None
        self.stats = []

    def on_attention(self, probe, step, text_attn, text_mass):
        import torch

        if self.heads is None:
            self.heads = sorted(text_attn)
        a = torch.stack([text_attn[h] for h in self.heads])  # [H, L], rows sum to 1
        idx = torch.arange(a.shape[1], device=a.device, dtype=torch.float32)
        mass = torch.stack([text_mass[h] for h in self.heads])
        ent = -(a * (a + 1e-12).log()).sum(-1)
        self.stats.append(torch.stack([a.argmax(-1).float(), (a * idx).sum(-1), mass, ent]))

    def table(self):
        """[steps, 4, heads] numpy array for this utterance."""
        import torch

        return torch.stack(self.stats).cpu().numpy()


def head_metrics(s, text_len):
    import numpy as np

    steps = np.arange(1, s.shape[0] + 1, dtype=np.float64)
    out = []
    for h in range(s.shape[2]):
        am, cen, mass, ent = (s[:, k, h].astype(np.float64) for k in range(4))
        corr = 0.0 if cen.std() < 1e-9 else float(np.corrcoef(steps, cen)[0, 1])
        mono = float(np.mean(am[1:] >= am[:-1] - 1)) if len(am) > 1 else 0.0
        out.append(dict(text_mass=float(mass.mean()), corr=corr, mono=mono,
                        coverage=float(am.max() / max(text_len - 1, 1)), entropy=float(ent.mean())))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default="data/clean/en")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=None, help="default: the language's assets/laci file")
    ap.add_argument("--max-tokens", type=int, default=900)
    ap.add_argument("--model-path", default=os.environ.get("ZONOS3_RELEASE_LM"))
    ap.add_argument("--silence-prefill", type=int, default=3)
    args = ap.parse_args()
    os.chdir(REPO)
    lang = os.path.basename(os.path.normpath(args.data_dir))
    if lang not in gz.LANGS:
        sys.exit(f"error: supported languages are {', '.join(gz.LANGS)} (data dir {args.data_dir!r})")
    if args.out is None:
        args.out = gz.heads_path(lang)

    texts, prompts, _, uids = gz.load_test_set(args.data_dir, need_prompt_text=False)
    pick = set(random.Random(args.seed).sample(uids, min(args.n, len(uids))))
    uids = [u for u in uids if u in pick]

    z = gz.Zonos3(args.model_path, len(uids), args.silence_prefill)
    from zonos2.tts.align_probe import AlignProbe

    refs = [z.reference(prompts[u]) for u in uids]
    recs = [Recorder() for _ in uids]
    probes = [AlignProbe(heads=(), observer=r, all_heads=True) for r in recs]
    res = z.tts.generate([texts[u] for u in uids], z.params(args.seed, args.max_tokens), decode_audio=False,
                         language=gz.LANGS[lang], text_normalization=True, speaker_reference_codes=refs,
                         audio_prefill_rows=[z.silence] * len(uids), align_probes=probes)

    per_utt, fpt = [], []
    for u, r, rec, probe in zip(uids, res, recs, probes):
        if len(rec.stats) < 20:
            print(f"skip {u}: only {len(rec.stats)} steps", file=sys.stderr)
            continue
        per_utt.append(head_metrics(rec.table(), probe.text_len))
        fpt.append(len(r["audio_tokens"]) / probe.text_len)
        heads = rec.heads
    if not per_utt:
        sys.exit("error: no usable utterance")
    keys = ("text_mass", "corr", "mono", "coverage", "entropy")
    table = []
    for h, (layer, head) in enumerate(heads):
        row = {"layer": layer, "head": head}
        row.update({k: statistics.fmean(m[h][k] for m in per_utt) for k in keys})
        table.append(row)

    print(f"{len(per_utt)} utterances; frames/token median {statistics.median(fpt):.2f}")
    print(f"{'layer':>5} {'head':>4} {'mass':>6} {'corr':>6} {'mono':>6} {'cover':>6} {'entropy':>7}")
    for t in sorted(table, key=lambda t: -t["corr"] * t["text_mass"]):
        print(f"{t['layer']:5d} {t['head']:4d} {t['text_mass']:6.3f} {t['corr']:6.3f} {t['mono']:6.3f} "
              f"{t['coverage']:6.3f} {t['entropy']:7.3f}")

    ranked = sorted(table, key=lambda t: -t["corr"] * t["text_mass"])
    qual = [t for t in ranked if t["text_mass"] >= MIN_MASS and t["corr"] >= MIN_CORR
            and t["mono"] >= MIN_MONO and t["coverage"] >= MIN_COV][:MAX_HEADS]
    fallback = False
    if not qual:
        if ranked[0]["corr"] < FALLBACK_CORR:
            print(f"no head qualifies and the best corr is {ranked[0]['corr']:.3f} < {FALLBACK_CORR}: "
                  "no usable alignment head", file=sys.stderr)
            sys.exit(2)
        qual, fallback = ranked[:1], True
    for t in qual:
        t["radius"] = min(8, max(2, round(8 * t["entropy"]) + 1))

    manifest = json.loads((Path(os.environ["ZONOS3_RELEASE_LOCAL"]) / "manifest.json").read_text())
    out = {"model": "zonos3_mini_mect60k", "model_path": args.model_path,
           "model_sha256": manifest["lm/mect_60k/model.pth"]["sha256"], "data_dir": args.data_dir,
           "n_utts": len(per_utt), "seed": args.seed, "frames_per_token": statistics.median(fpt),
           "fallback": fallback, "heads": qual, "table": table}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}: heads {[(t['layer'], t['head']) for t in qual]} fallback={fallback}")


if __name__ == "__main__":
    main()
