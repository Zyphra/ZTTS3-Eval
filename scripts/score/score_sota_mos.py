"""Audio-quality scoring with SOTA-MOS
(https://github.com/Scicom-AI-Enterprise-Organization/SOTA-MOS, HF Scicom-intl/SOTA-MOS).

CLI:
    python scripts/score/score_sota_mos.py --wav-scp wav.scp --out sota_mos_scores.txt \
        --mean-out sota_mos_mean.txt [--ci-out sota_mos_ci.txt]
    python scripts/score/score_sota_mos.py --leaves leaves.txt      # one leaf dir per line

Runtime: SOTA-MOS pins torch 2.8 / transformers<5, which the shared main .venv (vLLM,
torch 2.11, transformers 5) cannot satisfy, so it lives in its own venv
(bash scripts/setup/setup_sotamos_env.sh -> ~/.venvs/sotamos). Run this file from any
interpreter: when `sotamos` is not importable it re-execs itself under $SOTAMOS_PY
(default ~/.venvs/sotamos/bin/python). In-process callers must call ensure_runtime()
before load_model(); this module never imports sotamos at import time.

The model is the exported AudioMOS 2025 Track 3 ensemble (frozen data2vec-audio-large /
XLS-R 300M / XLS-R 1B early layers x 5 fold heads). It predicts mixed-rate listening-test
MOS on a 1-5 scale (tanh*2+3, so strictly inside (1, 5)). Each file is scored at its own
rate (resampled to the nearest trained rate of 16/24/48 kHz), so the score is
bandwidth-aware: the score depends on a file's sample rate and bandwidth, not only its content.

Outputs (byte-compatible with the previous MOS scorer's files):
    sota_mos_scores.txt   uid<TAB>wav<TAB>%.4f
    sota_mos_mean.txt     bare %.4f mean
    sota_mos_ci.txt       CI95 lo hi n N boot B seed S / N_SCORED: / N_EXPECTED: /
                          BENCHMARK_VERSION: / SOTA_MOS: <repo>@<revision>

A clip that runs the GPU out of memory (a runaway-long generation next to the ASR
servers) is scored on the CPU instead; a CUDA error that poisons the context moves the
rest of the run to the CPU.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils.scp import load_scp_items as load_scp  # noqa: E402
from utils.prefetch import prefetch  # noqa: E402
# 95% CI on the mean MOS via a seeded percentile bootstrap. The canonical
# implementation lives in utils/average_wer.py (memory-chunked, same B/seed);
# ndigits=4 keeps the historical 4-decimal rounding of the CI file.
from utils.per_uid import CI_BOOT, CI_SEED  # noqa: E402
from utils.average_wer import MIN_COVERAGE, boot_ci95  # noqa: E402
from utils.benchmark import (BENCHMARK_VERSION, SOTA_MOS_REPO, SOTA_MOS_REVISION,  # noqa: E402
                             SOTA_MOS_STAMP)

# Pinned in utils/benchmark.py (the SOTA_MOS stamp every CI file carries).
HF_REPO = SOTA_MOS_REPO
HF_REVISION = SOTA_MOS_REVISION
DEFAULT_SOTAMOS_PY = Path.home() / ".venvs" / "sotamos" / "bin" / "python"
# Plain (non-symlinked) copy of model/system.json + model/checkpoints. Not the HF
# hub cache: upstream SystemScorer resolves member run paths against
# Path(system.json).resolve().parent, and the hub cache's files are symlinks into
# blobs/, which breaks that lookup.
MODEL_DIR = Path(os.environ.get("SOTAMOS_MODEL_DIR",
                                str(Path.home() / ".cache" / "sotamos" / HF_REVISION)))

SCORES_NAME = "sota_mos_scores.txt"
MEAN_NAME = "sota_mos_mean.txt"
CI_NAME = "sota_mos_ci.txt"


def ensure_runtime():
    """Re-exec under $SOTAMOS_PY when this interpreter lacks sotamos."""
    try:
        import sotamos  # noqa: F401
        return
    except ImportError:
        pass
    py = Path(os.environ.get("SOTAMOS_PY", str(DEFAULT_SOTAMOS_PY)))
    # Venv interpreters are symlinks to one shared CPython, so compare by an
    # env marker, not by resolved path: re-exec at most once.
    if py.is_file() and not os.environ.get("_SCORE_SOTA_MOS_REEXEC"):
        os.environ["_SCORE_SOTA_MOS_REEXEC"] = "1"
        os.execv(str(py), [str(py), *sys.argv])
    raise SystemExit(f"error: sotamos is not importable from {sys.executable} and "
                     f"SOTAMOS_PY={py} is not usable; build it with: "
                     f"bash scripts/setup/setup_sotamos_env.sh")


def _model_complete(sj):
    if not sj.is_file():
        return False
    runs = [r for m in json.load(open(sj))["members"] for r in m.get("runs", [])]
    return all((sj.parent / r / "model.pt").is_file() for r in runs)


def system_json():
    """Local path of the pinned system.json; fetches it + its fold checkpoints once."""
    sj = MODEL_DIR / "model" / "system.json"
    if not _model_complete(sj):
        from huggingface_hub import snapshot_download
        snapshot_download(HF_REPO, revision=HF_REVISION, local_dir=str(MODEL_DIR),
                          allow_patterns=["model/system.json", "model/checkpoints/*"])
        if not _model_complete(sj):
            raise SystemExit(f"error: incomplete SOTA-MOS model under {MODEL_DIR}")
    return str(sj)


def load_model(device="cuda"):
    """Load the SOTA-MOS system ensemble, ready for score_wav / score_wave.

    Caps torch CPU threads (SOTAMOS_THREADS, default 4): the per-utterance CPU work
    is small, and torch's default of one thread per core oversubscribes the shared
    node, especially with one scorer per GPU running in parallel (rescore_all.sh).
    Returns `SharedBackboneScorer` over upstream's scorer when its members allow it
    (identical scores, about 3.5x faster, a quarter of the GPU memory), else
    upstream's `SystemScorer` itself."""
    torch.set_num_threads(int(os.environ.get("SOTAMOS_THREADS", "4")))
    from sotamos.predict import SystemScorer
    system = SystemScorer(system_json(), str(device))
    if not SharedBackboneScorer.shareable(system):
        print("[sota-mos] members do not share frozen backbones; scoring with upstream as is")
        return system
    scorer = SharedBackboneScorer(system)
    scorer.share_backbones()
    return scorer


#: Predictor configuration that must agree for a member's folds to share one
#: backbone pass and one spectral-feature computation.
_SHARED_CFG = ("input_mode", "freeze", "mel", "mfcc", "n_mels", "n_mfcc", "mel_fmax",
               "mel_win_ms", "mel_hop_ms", "mel_fmax_mode")


class SharedBackboneScorer:
    """`SystemScorer`, with each fine-tuned member's frozen backbone run once per clip.

    A fine-tuned member averages five fold heads over one frozen pretrained backbone
    (`freeze: all`; the fold checkpoints ship without SSL weights and MOSModel loads
    them pretrained, `sotamos.predict.load_weights`), so the five backbone passes
    upstream makes per clip compute the same thing five times, as do the five
    mel/MFCC extractions. Upstream's model takes a precomputed pass
    (`MOSModel.forward` reads `batch["ssl_out"]`, "e.g. shared by the folds of a
    frozen-SSL member"); this feeds it one, and the folds share one backbone module.
    Same weights, same input, same autocast: the per-fold scores are upstream's
    (checked equal to the last bit on 220 clips of four sets at 16 and 24 kHz).
    Used only when every member is fine-tuned and every member's folds provably share
    a backbone (frozen, same feature config, equal weights).
    """

    def __init__(self, system):
        self.members = system.members

    @staticmethod
    def shareable(system):
        for _, m, preds in system.members:
            if m["type"] != "finetuned":
                return False
            p0 = preds[0]
            if p0.cfg.get("freeze") != "all":
                return False
            want = tuple(p0.cfg.get(k) for k in _SHARED_CFG)
            ref = list(p0.model.ssl.model.state_dict().values())
            for p in preds[1:]:
                if tuple(p.cfg.get(k) for k in _SHARED_CFG) != want:
                    return False
                if p.model.ssl.do_normalize != p0.model.ssl.do_normalize:
                    return False
                vals = list(p.model.ssl.model.state_dict().values())
                if len(vals) != len(ref) or any(a.shape != b.shape or not torch.equal(a, b)
                                                for a, b in zip(ref, vals)):
                    return False
        return True

    def share_backbones(self):
        """Point every fold at its member's first backbone module (frees the copies)."""
        for _, _, preds in self.members:
            for p in preds[1:]:
                p.model.ssl.model = preds[0].model.ssl.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def __call__(self, x, sr, r16):
        from sotamos.data import SR_INDEX, TEST_INDEX
        from sotamos.features import normalise, raw_features
        from sotamos.predict import nearest_rate
        total, wsum, spec = 0.0, 0.0, {}
        for w, _, preds in self.members:
            p0 = preds[0]
            cfg, dev = p0.cfg, p0.device
            wav = x if cfg["input_mode"] == "native" else r16
            base = {"wav": wav[None], "lens": torch.tensor([len(wav)]),
                    "sr_idx": torch.tensor([SR_INDEX[nearest_rate(sr)]]),
                    "test_idx": torch.tensor([TEST_INDEX["mix"]])}
            base = {k: v.to(dev) for k, v in base.items()}
            raw = None
            if cfg["mel"] or cfg["mfcc"]:
                key = tuple(cfg[k] for k in _SHARED_CFG[4:])
                if key not in spec:
                    spec[key] = raw_features(x, sr, cfg["n_mels"], cfg["n_mfcc"], cfg["mel_fmax"],
                                             cfg["mel_win_ms"], cfg["mel_hop_ms"], cfg["mel_fmax_mode"])
                raw = spec[key]
            amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda"))
            with torch.autocast(**amp):
                ssl_out = p0.model.ssl.encode(base["wav"], base["lens"])
            scores = []
            for p in preds:
                b = dict(base, ssl_out=ssl_out)
                if raw is not None:
                    mel, mfcc = normalise(raw[0], raw[1], p.stats)
                    b.update(mel=mel[None].to(dev), mel_lens=torch.tensor([mel.shape[1]]).to(dev),
                             mfcc=mfcc[None].to(dev), mfcc_lens=torch.tensor([mfcc.shape[1]]).to(dev))
                with torch.autocast(**amp):
                    scores.append(float(p.model(b)["score"].float().item()))
            total += w * float(np.mean(scores))
            wsum += w
        return total / wsum


@torch.no_grad()
def score_wave(model, wav, sr):
    """Score an in-memory waveform: numpy/torch, (time,) or (channels, time)."""
    from sotamos.data import to_model_rates
    w = (wav if torch.is_tensor(wav) else torch.from_numpy(np.asarray(wav))).float()
    if w.dim() == 2:
        w = w.mean(dim=0)
    w = w.contiguous()
    x, tsr, r16 = to_model_rates(w, int(sr))
    return float(model(x, tsr, r16))


@torch.no_grad()
def score_wav(model, path):
    """Score an audio file exactly as upstream sotamos.predict does."""
    from sotamos.predict import load_audio
    return float(model(*load_audio(path)))


def score_scp(model, wav_scp, out, mean_out, ci_out=None, device="cuda"):
    """Score every utt in wav_scp; write scores/mean/CI. True when trustworthy."""
    from sotamos.predict import load_audio
    items = load_scp(wav_scp)
    scores = []
    cpu = {"model": model if device == "cpu" else None, "gpu_ok": device != "cpu"}

    def cpu_model():
        if cpu["model"] is None:
            cpu["model"] = load_model("cpu")
        return cpu["model"]

    # Decode the next files on worker threads while the GPU scores the current one.
    with open(out, "w") as fout:
        for (uid, wav_path), loaded, err in tqdm(prefetch(lambda it: load_audio(it[1]), items),
                                                 total=len(items)):
            try:
                if err is not None:
                    raise err
                score = None
                if cpu["gpu_ok"]:
                    try:
                        score = float(model(*loaded))
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                    except RuntimeError as e:
                        if "CUDA" not in str(e):
                            raise
                        print(f"[sota-mos] {e}; scoring the rest of this run on the CPU")
                        cpu["gpu_ok"] = False
                if score is None:
                    score = float(cpu_model()(*loaded))
            except Exception as e:
                print(f"[sota-mos] {wav_path}: {type(e).__name__}: {e}")
                continue
            scores.append(score)
            fout.write(f"{uid}\t{wav_path}\t{score:.4f}\n")
            fout.flush()

    if not scores:
        # Do NOT leave a 0.0000 mean behind: readers treat the file's existence as
        # "scored" and a literal 0.0 poisons any average built from it.
        if os.path.isfile(mean_out):
            os.remove(mean_out)
        print(f"error: SOTA-MOS scored 0/{len(items)} utterances -- no mean written",
              file=sys.stderr)
        return False
    mean = sum(scores) / len(scores)
    with open(mean_out, "w") as f:
        f.write(f"{mean:.4f}\n")

    # 95% CI to a separate file so mean_out stays a single float (parsed by
    # float(open(...).read()) in build_results.py / run_full_zonos2_generic.sh).
    if ci_out is None:
        mp = Path(mean_out)
        ci_out = str(mp.with_name(CI_NAME)) if "mean" not in mp.name \
            else str(mp.with_name(mp.name.replace("mean", "ci")))
    lo, hi = boot_ci95(scores, ndigits=4)
    with open(ci_out, "w") as f:
        f.write(f"CI95 {lo} {hi} n {len(scores)} boot {CI_BOOT} seed {CI_SEED}\n")
        # Coverage footer and stamps -- additive lines; the CI95 line above is unchanged
        # and its regex parsers (utils.benchmark.MOS_CI_RE, report_gt) match anywhere.
        f.write(f"N_SCORED: {len(scores)}\n")
        f.write(f"N_EXPECTED: {len(items)}\n")
        f.write(f"BENCHMARK_VERSION: {BENCHMARK_VERSION}\n")
        f.write(f"SOTA_MOS: {SOTA_MOS_STAMP}\n")
    print(f"SOTA-MOS mean: {mean:.4f}  95%CI [{lo}, {hi}]  (n={len(scores)}/{len(items)})")

    if not items or len(scores) / len(items) < MIN_COVERAGE:
        print(f"error: SOTA-MOS coverage {len(scores)}/{len(items)} < {MIN_COVERAGE} "
              f"(SCORE_MIN_COVERAGE) -- outputs written but the leaf is not trustworthy",
              file=sys.stderr)
        return False
    return True


def main():
    ensure_runtime()
    ap = argparse.ArgumentParser(description="Score audio quality with SOTA-MOS.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--wav-scp", help="single mode: wav.scp to score")
    mode.add_argument("--leaves", help="file with one leaf dir per line; scores "
                                       f"<leaf>/wav.scp into <leaf>/{SCORES_NAME} etc., "
                                       f"skipping leaves with a non-empty {MEAN_NAME}")
    ap.add_argument("--out", help=f"single mode: per-utt scores ({SCORES_NAME})")
    ap.add_argument("--mean-out", help=f"single mode: mean file ({MEAN_NAME})")
    ap.add_argument("--ci-out", default=None,
                    help=f"single mode: 95%% CI file (default: sibling {CI_NAME}). The "
                         "mean file stays a bare float for backward compatibility.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.wav_scp and not (args.out and args.mean_out):
        ap.error("--wav-scp needs --out and --mean-out")

    model = load_model(args.device)

    if args.wav_scp:
        if not score_scp(model, args.wav_scp, args.out, args.mean_out, args.ci_out, args.device):
            sys.exit(1)
        return

    leaves = [ln.strip() for ln in open(args.leaves) if ln.strip()]
    ok = skip = fail = 0
    for leaf in leaves:
        lp = Path(leaf)
        mean = lp / MEAN_NAME
        if mean.is_file() and mean.stat().st_size > 0:
            print(f"[skip] {leaf}")
            skip += 1
            continue
        scp = lp / "wav.scp"
        if not scp.is_file():
            print(f"[sota-mos] {leaf}: missing wav.scp", file=sys.stderr)
            fail += 1
            continue
        print(f"[sota-mos] {leaf}")
        if score_scp(model, str(scp), str(lp / SCORES_NAME), str(mean), str(lp / CI_NAME),
                     args.device):
            ok += 1
        else:
            fail += 1
    print(f"[sota-mos] leaves: {ok} scored, {skip} skipped, {fail} failed")
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
