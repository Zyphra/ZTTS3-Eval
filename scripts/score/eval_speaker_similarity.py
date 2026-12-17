"""Speaker-similarity scoring with MECT-B2 (AntSpeaker, https://github.com/ant-research/AntSpeaker).

Loads MECT-B2 through utils/mect_embedder (pinned code + HF AntResearch/AntSpeaker weights;
install once with `bash scripts/setup/setup_antspeaker_env.sh`, then offline), extracts an
embedding for each prompt (reference voice) and each generated utterance, and reports the
cosine similarity. --checkpoint picks mect_b2_vb2.pt (the default and the published number)
or mect_b2_vc2.pt (VoxCeleb2 only, the held-out seen-speaker control).

Usage:
    python scripts/score/eval_speaker_similarity.py \\
        --prompt-wavs prompt_wav.scp --hyp-wavs wav.scp \\
        --log-file spk_simi_scores.txt \\
        [--cleanref-wavs ref_wav.scp --cleanref-log spk_simi_scores.cleanref.txt]
    python scripts/score/eval_speaker_similarity.py --leaves leaves.tsv

--leaves scores many leaves with their own references in one run: one
'<prompt_scp>\t<hyp_scp>\t<log_file>' line each (e.g. every language of a coreset panel, and
its held-out pass against target_wav.scp), so the model loads once instead of once per leaf.

Several systems scored against the same prompts can share one run: pass the hyp scps
after --hyp-wavs and their log files after --log-file, in the same order. The model then
loads once and each reference file is embedded once and reused for every system. A
reference is keyed on its file (device, inode), so a set that reuses each prompt about
seven times (entityx, hard-linked under every item's name) embeds 1,279 prompts, not 9,000.

The .scp files have '<uttid> <wav_path>' per line. Output: '<uttid> <ref> <hyp>' per line
(cosine similarity x100) plus a final 'avg' line; <ref> is 0 unless --ref-wavs is given.
Four trailing footer lines ('#N_SCORED: <n>' / '#N_EXPECTED: <n>' /
'#BENCHMARK_VERSION: <v>' / '#EMBEDDER: <checkpoint-stem>@<hf-revision>', shaped so per-uid
parsers skip them) record how many of the given hyp wavs actually scored and what scored
them; utils/benchmark.py's resume gates treat a file without the current stamps as stale.
The exit code is non-zero when coverage falls below SCORE_MIN_COVERAGE (default 0.98) --
an `avg 0.00 0.00` stub must not look like a scored leaf.

--cleanref-wavs / --cleanref-log (one --hyp-wavs scp only) also score the same
generations against a second reference list (a degraded-reference set's clean
originals) into a second file, exactly as a separate run with --prompt-wavs
<cleanref-wavs> would (scripts/score/score_cleanref_sim.sh), from the same generation
embeddings.
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
# Ordered (uttid, path) list parser; '<uttid> <wav_path>' per line.
from utils.scp import load_scp_items as load_scp  # noqa: E402
from utils import mect_embedder  # noqa: E402
from utils.average_wer import MIN_COVERAGE  # noqa: E402
from utils.benchmark import BENCHMARK_VERSION  # noqa: E402
from utils.prefetch import prefetch  # noqa: E402


class ScoreLog:
    """One score file: '<uttid> <ref> <hyp>' lines, then the 'avg' line and the footer."""

    def __init__(self, path):
        log_dir = os.path.dirname(path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        self.path = path
        self.out = open(path, "w")
        self.ref_scores, self.hyp_scores = [], []

    def add(self, uttid, ref_score, hyp_score):
        if any(math.isnan(s) or math.isinf(s) for s in (ref_score, hyp_score)):
            print(f"Warning: {uttid}: ref_score={ref_score}, hyp_score={hyp_score}")
            return
        self.ref_scores.append(ref_score)
        self.hyp_scores.append(hyp_score)
        self.out.write(f"{uttid} {ref_score * 100.0:.2f} {hyp_score * 100.0:.2f}\n")
        self.out.flush()

    def close(self, n_expected, embedder, started):
        """Write the 'avg' line and footer; True when coverage meets MIN_COVERAGE."""
        ref, hyp = self.ref_scores, self.hyp_scores
        avg_ref = sum(ref) / len(ref) if ref else 0.0
        avg_hyp = sum(hyp) / len(hyp) if hyp else 0.0
        self.out.write(f"avg {avg_ref * 100.0:.2f} {avg_hyp * 100.0:.2f}\n")
        # Footer. '#'-prefixed with exactly TWO whitespace fields so every parser skips
        # it: utils.per_uid.parse_spk needs >=3 fields, the build_results/matched-pair
        # readers key on the 'avg' line. The version and embedder stamps are checked by
        # utils.benchmark (stamp_problems / leaf_problems).
        self.out.write(f"#N_SCORED: {len(hyp)}\n")
        self.out.write(f"#N_EXPECTED: {n_expected}\n")
        self.out.write(f"#BENCHMARK_VERSION: {BENCHMARK_VERSION}\n")
        self.out.write(f"#EMBEDDER: {embedder}\n")
        self.out.close()
        print(f"speaker similarity: avg hyp = {avg_hyp * 100.0:.2f}  "
              f"(n={len(hyp)}/{n_expected})  -> {self.path} ({time.time() - started:.0f}s)",
              flush=True)
        if n_expected == 0 or len(hyp) / n_expected < MIN_COVERAGE:
            print(f"error: speaker-sim coverage {len(hyp)}/{n_expected} < {MIN_COVERAGE} "
                  f"(SCORE_MIN_COVERAGE) -- {self.path} written but the leaf is not "
                  f"trustworthy", file=sys.stderr)
            return False
        return True


def make_embedder(checkpoint, device):
    """wav -> (emb_dim,) CPU embedding, with a CPU fallback.

    A runaway-long generation can exceed the GPU memory left next to the ASR servers;
    the allocator raises OutOfMemoryError (recoverable: that one utterance is embedded
    on the CPU), while an OOM inside a CUDA library raises a plain "CUDA error: out of
    memory" that poisons the context for the rest of the process, so after one of those
    every remaining utterance goes to the CPU. Embeddings always come back on the CPU,
    so cached reference embeddings survive either case."""
    model = mect_embedder.load(checkpoint, device)
    state = {"cpu": model if device == "cpu" else None, "gpu_ok": device != "cpu"}

    def cpu_model():
        if state["cpu"] is None:
            state["cpu"] = mect_embedder.load(checkpoint, "cpu")
        return state["cpu"]

    def embed(wav):
        if state["gpu_ok"]:
            try:
                return model(wav)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
            except RuntimeError as e:
                if "CUDA" not in str(e):
                    raise
                print(f"[spk] {e}; scoring the rest of this run on the CPU")
                state["gpu_ok"] = False
        return cpu_model()(wav)

    return embed


def score_system(hyp_scp, log_file, refs, embed, reference, clean_log_file, embedder):
    """Score one hyp scp into log_file (and clean_log_file); True when coverage holds."""
    started = time.time()
    prompt_wavs, ref_wavs, clean_wavs = refs
    hyp_wavs = load_scp(hyp_scp)
    main_log = ScoreLog(log_file)
    clean_log = ScoreLog(clean_log_file) if clean_log_file else None
    todo = [(u, p) for u, p in hyp_wavs
            if u in prompt_wavs or (clean_log is not None and u in clean_wavs)]

    # Decode the next generations on worker threads while the GPU embeds the current one.
    for (uttid, _), hyp_wav, err in prefetch(lambda it: mect_embedder.load_wav(it[1]), todo):
        try:
            if err is not None:
                raise err
            hyp_emb = embed(hyp_wav)
        except Exception as e:
            print(f"[spk] {uttid}: {e}")
            continue
        if uttid in prompt_wavs:
            try:
                prompt_emb = reference(prompt_wavs[uttid])
                hyp_score = F.cosine_similarity(prompt_emb, hyp_emb, dim=-1).item()
                ref_score = 0.0
                if uttid in ref_wavs:
                    ref_score = F.cosine_similarity(prompt_emb, reference(ref_wavs[uttid]),
                                                    dim=-1).item()
            except Exception as e:
                print(f"[spk] {uttid}: {e}")
            else:
                main_log.add(uttid, ref_score, hyp_score)
        if clean_log is not None and uttid in clean_wavs:
            try:
                clean_score = F.cosine_similarity(reference(clean_wavs[uttid]), hyp_emb,
                                                  dim=-1).item()
            except Exception as e:
                print(f"[spk] {uttid} (clean ref): {e}")
            else:
                clean_log.add(uttid, 0.0, clean_score)

    ok = main_log.close(len(hyp_wavs), embedder, started)
    if clean_log is not None:
        ok = clean_log.close(len(hyp_wavs), embedder, started) and ok
    return ok


def main():
    ap = argparse.ArgumentParser(description="Speaker similarity with MECT (AntSpeaker).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt-wavs", help="scp of prompt (reference) wavs")
    mode.add_argument("--leaves", help="TSV of '<prompt_scp>\\t<hyp_scp>\\t<log_file>' lines, scored in one run")
    ap.add_argument("--hyp-wavs", nargs="+", default=[],
                    help="scp of generated wavs; several systems may be given")
    ap.add_argument("--ref-wavs", default="", help="optional scp of ground-truth wavs")
    ap.add_argument("--log-file", nargs="+", default=[],
                    help="output score file, one per --hyp-wavs entry in the same order")
    ap.add_argument("--cleanref-wavs", default="",
                    help="optional second reference scp (clean originals) scored into "
                         "--cleanref-log from the same generation embeddings")
    ap.add_argument("--cleanref-log", default="", help="output file for --cleanref-wavs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--checkpoint", default=mect_embedder.PRIMARY,
                    choices=mect_embedder.CHECKPOINTS,
                    help="MECT checkpoint (HF AntResearch/AntSpeaker); "
                         "mect_b2_vc2.pt is the held-out control")
    args = ap.parse_args()
    if args.leaves:
        if args.hyp_wavs or args.log_file or args.ref_wavs or args.cleanref_wavs:
            ap.error("--leaves takes its references, hyp scps and log files from the TSV")
        jobs = [line.rstrip("\n").split("\t") for line in open(args.leaves) if line.strip()]
        if any(len(j) != 3 for j in jobs):
            ap.error(f"{args.leaves}: every line needs <prompt_scp>\\t<hyp_scp>\\t<log_file>")
    else:
        if not args.hyp_wavs or len(args.hyp_wavs) != len(args.log_file):
            ap.error(f"{len(args.hyp_wavs)} --hyp-wavs but {len(args.log_file)} --log-file; "
                     "pass one log file per hyp scp, in the same order")
        jobs = [(args.prompt_wavs, h, lg) for h, lg in zip(args.hyp_wavs, args.log_file)]
    if bool(args.cleanref_wavs) != bool(args.cleanref_log):
        ap.error("--cleanref-wavs and --cleanref-log go together")
    if args.cleanref_wavs and len(args.hyp_wavs) > 1:
        ap.error("--cleanref-wavs scores one --hyp-wavs scp")

    embed = make_embedder(args.checkpoint, args.device)
    references = {}

    def reference(wav_path):
        st = os.stat(wav_path)
        key = (st.st_dev, st.st_ino)
        if key not in references:
            references[key] = embed(mect_embedder.load_wav(wav_path))
        return references[key]

    gt = dict(load_scp(args.ref_wavs)) if args.ref_wavs and os.path.exists(args.ref_wavs) else {}
    clean = dict(load_scp(args.cleanref_wavs)) if args.cleanref_wavs else {}
    prompts = {}
    ok = True
    for prompt_scp, hyp_scp, log_file in jobs:
        if prompt_scp not in prompts:
            prompts[prompt_scp] = dict(load_scp(prompt_scp))
        ok = score_system(hyp_scp, log_file, (prompts[prompt_scp], gt, clean), embed, reference,
                          args.cleanref_log, mect_embedder.embedder_id(args.checkpoint)) and ok
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
