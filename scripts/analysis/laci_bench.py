"""Per-step cost of the LACI alignment probe on ZONOS3 Mini.

On one engine (decode CUDA graphs carrying the probe readout; --eager: no graphs), the same --n items, seed and
--steps decode steps are generated as:
  whole   no probes
  probe   probes with a no-op observer (the readout alone)
  laci    the scheduler's LACI (zonos2.tts.laci) with retries off, so no rollback and the same token stream
Prints one JSON line per run: decode steps (graph + eager), decode seconds and ms per decode step (engine forwards
only; text normalization and prefill excluded), and whether the tokens equal the whole run's. Rollback cost is not
measured here (it depends on the failures; see laci/<uid>.json).

Run in the ZONOS3 interpreter (configure ZONOS3_ENV / .env; CUDA_VISIBLE_DEVICES pins the GPU):
  "$ZONOS3_PY" scripts/analysis/laci_bench.py --data-dir data/oration_clean/en [--eager]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from scripts.gen import generate_zonos3_inproc as gz  # noqa: E402


class DecodeClock:
    """Wall time between consecutive engine forwards, charged to the earlier forward's kind (graph / eager decode,
    prefill). Decode is host-bound, so this is the decode step cost including the scheduler work around it; text
    normalization, prompt building and prefill of a generate() call are excluded."""

    def __init__(self):
        from zonos2.engine import engine

        self.stats, self.last = {}, None
        original = engine.Engine.forward_batch_tts
        clock = self

        def forward(self_engine, batch):
            now = time.perf_counter()
            clock._charge(now)
            kind = "prefill" if batch.is_prefill else (
                "graph" if self_engine.graph_runner.can_use_cuda_graph(batch) else "eager")
            clock.last = (kind, now)
            entry = clock.stats.setdefault(kind, [0, 0.0])
            entry[0] += 1
            return original(self_engine, batch)

        engine.Engine.forward_batch_tts = forward

    def _charge(self, now):
        if self.last is not None:
            self.stats[self.last[0]][1] += now - self.last[1]

    def clear(self):
        self.stats, self.last = {}, None

    def close(self):
        self._charge(time.perf_counter())
        self.last = None

    def summary(self):
        g, e = self.stats.get("graph", [0, 0.0]), self.stats.get("eager", [0, 0.0])
        steps, seconds = g[0] + e[0], g[1] + e[1]
        return dict(decode_steps=steps, eager_steps=e[0], decode_s=round(seconds, 2),
                    decode_ms_per_step=round(1000 * seconds / max(steps, 1), 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default="data/oration_clean/en")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eager", action="store_true", help="no decode CUDA graphs")
    ap.add_argument("--heads", default=None)
    ap.add_argument("--model-path", default=os.environ.get("ZONOS3_RELEASE_LM"))
    args = ap.parse_args()
    os.chdir(gz.REPO)
    import torch
    from zonos2.tts.align_probe import AlignProbe
    from zonos2.tts.laci import LaciConfig, LaciHeads

    lang = os.path.basename(os.path.normpath(args.data_dir))
    heads_file = args.heads or gz.heads_path(lang)
    heads = LaciHeads.load(heads_file).heads
    texts, prompts, _, uids = gz.load_test_set(args.data_dir, need_prompt_text=False)
    uids = uids[: args.n]
    z = gz.Zonos3(args.model_path, len(uids), graphs=not args.eager, laci_heads={gz.LANGS[lang]: heads_file})
    z.tts.laci_config = LaciConfig(max_retries=0)  # failures are recorded, never rolled back: one token stream
    refs = [z.reference(prompts[u]) for u in uids]
    decode = DecodeClock()

    class Noop:
        def on_step(self, probe, step, pos, m):
            pass

    def run(kind, steps):
        decode.clear()
        res = z.tts.generate([texts[u] for u in uids], z.params(args.seed, steps), decode_audio=False,
                             language=gz.LANGS[lang], text_normalization=True, speaker_reference_codes=refs,
                             audio_prefill_rows=[z.silence] * len(uids),
                             align_probes=[AlignProbe(heads, Noop()) for _ in uids] if kind == "probe" else None,
                             laci=kind == "laci")
        torch.cuda.synchronize()
        decode.close()
        return decode.summary(), [r["audio_tokens"] for r in res]

    run("laci", 40)  # warm-up
    for rep in range(args.reps):
        base = None
        for kind in ("whole", "probe", "laci"):
            steps, tokens = run(kind, args.steps)
            base = tokens if kind == "whole" else base
            print(json.dumps(dict(mode="eager" if args.eager else "graph", kind=kind, rep=rep, **steps,
                                  tokens_equal_whole=tokens == base)), flush=True)


if __name__ == "__main__":
    main()
