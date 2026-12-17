"""MECT-B2 (AntSpeaker) speaker embeddings: the S2 speaker-similarity embedder.

Code: https://github.com/ant-research/AntSpeaker at CODE_COMMIT, cloned into
antspeaker_home() (default third_party/AntSpeaker, gitignored) and put on sys.path --
the repo has no setup.py. Weights: HF AntResearch/AntSpeaker at HF_REVISION.
License split: the code files carry Apache-2.0 headers; the repo LICENSE and the
weights are CC-BY-NC-SA-4.0 (non-commercial).

    bash scripts/setup/setup_antspeaker_env.sh        # online, once: clone + download + selftest
    python utils/mect_embedder.py --id [--checkpoint mect_b2_vc2.pt]
    python utils/mect_embedder.py --selftest [--checkpoint ...]

load() is offline (local_files_only): compute nodes never reach GitHub or HF.
Front end: mono, 16 kHz, Kaldi fbank of wav * 2**15 with the checkpoint's feature
config, dither 0 (deterministic scoring); output is the raw (unnormalized) embedding.

Top-level imports are stdlib only so the bash resume gates can call --id cheaply.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CODE_URL = "https://github.com/ant-research/AntSpeaker"
CODE_COMMIT = "976f462d7af33a36b5dc2f0d6d75d6f044220d27"
HF_REPO = "AntResearch/AntSpeaker"
HF_REVISION = "7384b15a8e7c8bb546a98fa83bdf578a041169c4"
PRIMARY = "mect_b2_vb2.pt"   # VoxCeleb2 + VoxBlink2: the published S2 number
HELDOUT = "mect_b2_vc2.pt"   # VoxCeleb2 only: seen-speaker control (no VoxBlink2)
CHECKPOINTS = (PRIMARY, HELDOUT)
SAMPLE_RATE = 16000

SETUP_HINT = "run: bash scripts/setup/setup_antspeaker_env.sh"


def antspeaker_home() -> Path:
    return Path(os.environ.get("ANTSPEAKER_HOME", REPO / "third_party" / "AntSpeaker"))


def embedder_id(checkpoint=PRIMARY) -> str:
    """Provenance tag written as the '#EMBEDDER:' footer of every score file."""
    return f"{Path(checkpoint).stem}@{HF_REVISION[:12]}"


def read_embedder_id(path):
    """The '#EMBEDDER:' tag of a score file; None if the file is missing or untagged."""
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("#EMBEDDER:"):
                    return line[len("#EMBEDDER:"):].strip()
    except FileNotFoundError:
        return None
    return None


def load_wav(path):
    """(1, T) float waveform: channel-mean downmix, resampled to SAMPLE_RATE."""
    import torchaudio

    wav, sr = torchaudio.load(path)                # (channels, time)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)        # downmix to mono
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    return wav


def fetch():
    """Online: clone the code at CODE_COMMIT and download both checkpoints at HF_REVISION."""
    from huggingface_hub import hf_hub_download

    home = antspeaker_home()
    if not (home / ".git").exists():
        home.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", CODE_URL, str(home)], check=True)
    subprocess.run(["git", "-C", str(home), "fetch", "--quiet", "origin"], check=True)
    subprocess.run(["git", "-C", str(home), "checkout", "--quiet", "--detach", CODE_COMMIT],
                   check=True)
    for name in CHECKPOINTS:
        print(hf_hub_download(HF_REPO, name, revision=HF_REVISION))


def load(checkpoint=PRIMARY, device="cpu"):
    """Offline: build MECT from the pinned code + checkpoint; returns embed(wav (1, T)) -> (D,) CPU."""
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"unknown MECT checkpoint {checkpoint!r}; expected one of {CHECKPOINTS}")
    home = antspeaker_home()
    head = home / ".git" / "HEAD"
    if not head.is_file() or head.read_text().strip() != CODE_COMMIT:
        raise FileNotFoundError(
            f"AntSpeaker code at {home} missing or not at {CODE_COMMIT}; {SETUP_HINT}")

    import torch
    import torchaudio.compliance.kaldi as kaldi
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        path = hf_hub_download(HF_REPO, checkpoint, revision=HF_REVISION, local_files_only=True)
    except LocalEntryNotFoundError as e:
        raise FileNotFoundError(
            f"{HF_REPO}/{checkpoint}@{HF_REVISION} not in the HF cache; {SETUP_HINT}") from e

    if str(home) not in sys.path:
        sys.path.insert(0, str(home))
    import antspeaker.models  # noqa: F401  (registers VPR, MECT_* and the poolings)
    from antspeaker.utils.registry import create_model

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    feat = ckpt["config"]["feature"]
    if int(feat["sampling_rate"]) != SAMPLE_RATE:
        raise ValueError(f"{checkpoint}: sampling_rate {feat['sampling_rate']} != {SAMPLE_RATE}")

    model = create_model(ckpt["config"]["model"])
    res = model.load_state_dict(ckpt["model"], strict=False)
    if res.missing_keys:
        raise RuntimeError(f"{checkpoint}: missing weights {res.missing_keys[:5]}")
    # Unexpected keys cannot reach forward(); upstream VPR.load_model is not used because
    # it reloads the file and only prints on mismatches.
    model.to(device).eval()
    del ckpt

    @torch.no_grad()
    def embed(wav):
        fbank = kaldi.fbank(wav.float() * (1 << 15),
                            num_mel_bins=int(feat["num_mel_bins"]),
                            frame_length=float(feat["frame_length"]),
                            frame_shift=float(feat["frame_shift"]),
                            dither=0.0, energy_floor=0.0, window_type="hamming",
                            sample_frequency=SAMPLE_RATE)
        x = fbank.T.unsqueeze(0).to(device)        # (1, num_mel_bins, frames)
        return model(x).reshape(-1).float().cpu()

    return embed


def _selftest(checkpoint):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    embed = load(checkpoint, "cpu")              # first: a missing install names the setup script
    wav = load_wav(antspeaker_home() / "data" / "id11251_ifnFC8CLILs_00003.wav")
    a, b = embed(wav), embed(wav)
    if not (a.dim() == 1 and b.dim() == 1 and torch.isfinite(a).all()
            and torch.isfinite(b).all() and torch.equal(a, b)):
        sys.exit(f"selftest FAILED {embedder_id(checkpoint)}: shapes {tuple(a.shape)}/"
                 f"{tuple(b.shape)}, finite/deterministic check failed")
    print(f"selftest ok {embedder_id(checkpoint)} dim={a.numel()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MECT (AntSpeaker) speaker embedder.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--id", action="store_true", help="print the #EMBEDDER: provenance tag")
    mode.add_argument("--fetch", action="store_true", help="online: clone code + download weights")
    mode.add_argument("--selftest", action="store_true", help="offline: embed the upstream example")
    ap.add_argument("--checkpoint", default=PRIMARY, choices=CHECKPOINTS)
    args = ap.parse_args()
    if args.id:
        print(embedder_id(args.checkpoint))
    elif args.fetch:
        fetch()
    else:
        _selftest(args.checkpoint)
