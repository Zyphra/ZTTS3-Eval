"""S6 channel simulations (retired protocol v2.0 §B "S6"): open DSP only.

Chains, ending in 16 kHz mono PCM for the routed ASR:

    telephony  8 kHz -> G.711 mu-law -> Gilbert-Elliott packet loss (20 ms packets,
               p_loss in {0, 1, 3, 5, 10}%, mean burst 3) -> 60 ms jitter buffer
               -> PLC (zero_fill | waveform_substitution) -> 16 kHz
    gsm        Mobile: GSM 06.10 full-rate (libgsm, 8 kHz) -> 16 kHz
    room       a measured room impulse response (OpenSLR 28) and noise recorded
               in that room at a seeded 10-20 dB SNR -> 16 kHz

CLI (audit / reproduction; the chains are normally imported):
    python utils/channels.py --chain telephony --in a.wav --out b.wav \\
        --item-id uttid_91 --loss 0.05 --plc waveform_substitution

THE LOSS PROCESS IS SEEDED, NOT STOCHASTIC PER RUN. `channel_seed(item_id, loss,
plc)` is a stable BLAKE2b digest of exactly those three fields -- never Python's
`hash()`, which is salted per process by PYTHONHASHSEED and would silently give a
different realization on every invocation. A 4.1 human-floor item and the SUT item
it is differenced against therefore see the *identical* drop pattern, so channel
variance cancels in `Delta_c` instead of sitting inside the floor half-width `h_c`
and inside every regression delta. Every chain returns its realization (seed, seed
key, dropped packet indices, burst structure, output checksum) for the report's
`channel_seeds` block; `seeds_manifest()` folds a run's realizations into it.

Lengths differ between a floor item and the SUT item saying the same text, so the
per-packet variates are drawn as one sequential stream from the seeded Generator:
the shorter file's drop pattern is a strict prefix of the longer file's, which is
the closest thing to "the same realization" that two different durations admit.
"""
import argparse
import functools
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

#: Telephony packetization: 20 ms of 8 kHz mu-law = 160 samples, the G.711 RTP default.
PACKET_MS = 20.0
#: De-jitter buffer depth. 60 ms = 3 packets; see `_conceal` for what it does.
JITTER_MS = 60.0
#: Gilbert-Elliott mean burst length, in packets (§B S6).
MEAN_BURST = 3.0
#: The loss grid the protocol reads (4.1 runs {0, 3, 5, 10}%; 1% is the S6 sweep).
LOSS_LEVELS = (0.0, 0.01, 0.03, 0.05, 0.10)
PLC_VARIANTS = ("zero_fill", "waveform_substitution")

#: Per-packet decay applied to a repeated packet during a concealment run, and the
#: point at which concealment mutes. Both are G.711 Appendix I behaviour and both
#: are what makes the 60 ms buffer load-bearing rather than a decorative stage:
#: a de-jitter buffer holds `JITTER_MS` of audio, so a substitution PLC has exactly
#: that much credible material to repeat. Past it a real endpoint mutes, because
#: repeating one 20 ms frame for longer turns a dropout into a periodic buzz that
#: an ASR reads as voiced speech -- an artifact the channel never actually produces.
PLC_DECAY = 0.8
SR_TELEPHONY = 8000
SR_ASR = 16000


def _ffmpeg(args):
    """One ffmpeg leg. `-nostdin` so a chain in a loop can never eat the terminal."""
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", *args],
                   check=True)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def channel_seed(item_id, loss, plc):
    """Stable 64-bit seed for the Gilbert-Elliott realization of one (item, loss, plc).

    `loss` is keyed as an integer of parts-per-million rather than its float repr,
    so 0.05 and 5/100 and 0.050000000000000003 are the same key; a float repr in
    the key would make the seed depend on how the caller spelled the loss level.
    """
    key = f"{item_id}|{round(float(loss) * 1_000_000)}|{plc}"
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(),
                          "big")


def _seed_key(item_id, loss, plc):
    return f"{item_id}|{round(float(loss) * 1_000_000)}|{plc}"


def gilbert_elliott(n_packets, loss, seed, mean_burst=MEAN_BURST):
    """Boolean drop mask over `n_packets`, from a seeded two-state Markov chain.

    States are Good (delivered) and Bad (dropped); `p = P(G->B)`, `q = P(B->G)`.

    Derivation of (p, q) from the two quantities the protocol fixes -- the target
    marginal loss `loss` and the mean burst length `mean_burst`:

        sojourn in Bad is geometric with success probability q, so its mean is
        1 / q;  mean_burst = 3  =>  q = 1/3.

        the chain's stationary distribution is pi_B = p / (p + q), and the marginal
        loss probability IS pi_B, so
            loss = p / (p + q)  =>  p (1 - loss) = q * loss
            =>  p = q * loss / (1 - loss) = loss / (mean_burst * (1 - loss)).

    At loss = 0 this gives p = 0: the chain never leaves Good and the mask is all
    False, which is the exact 0%-loss leg the §B S6 validation reads.

    The initial state is drawn from the stationary distribution, not pinned to
    Good: pinning it would make the first packets of every item systematically
    safer than the rest, and 4.1 items carry their entity early in the carrier.
    """
    if not 0.0 <= loss < 1.0:
        raise ValueError(f"loss must be a fraction in [0, 1), got {loss!r} "
                         "(percentages are not accepted: 5% is 0.05)")
    mask = np.zeros(int(n_packets), dtype=bool)
    if loss == 0.0 or n_packets <= 0:
        return mask

    q = 1.0 / float(mean_burst)
    p = loss / (float(mean_burst) * (1.0 - loss))
    pi_bad = p / (p + q)

    # One sequential draw per packet, plus one for the initial state. Drawing the
    # whole stream at once and stepping it keeps the prefix property: an item of
    # n packets and an item of n+k packets under the same seed agree on the first
    # n decisions (see the module docstring).
    u = np.random.default_rng(seed).random(int(n_packets) + 1)
    bad = u[0] < pi_bad
    for i in range(int(n_packets)):
        mask[i] = bad
        bad = (u[i + 1] >= q) if bad else (u[i + 1] < p)
    return mask


def _bursts(mask):
    """`[(start_packet, length), ...]` for each run of dropped packets."""
    out, i, n = [], 0, mask.size
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((int(i), int(j - i)))
            i = j
        else:
            i += 1
    return out


def _conceal(packets, mask, plc, buffer_depth):
    """Apply PLC in place over a (n_packets, packet_samples) frame matrix.

    `buffer_depth` is the de-jitter buffer in packets. Both variants mute once a
    concealment run exceeds it -- the buffer has underrun and there is nothing
    credible left to play (PLC_DECAY note). `zero_fill` is silence from the first
    lost packet; `waveform_substitution` repeats the last delivered packet,
    decaying, until the buffer runs dry.
    """
    if plc not in PLC_VARIANTS:
        raise ValueError(f"plc must be one of {PLC_VARIANTS}, got {plc!r}")
    run = 0
    last_good = None
    for i in range(packets.shape[0]):
        if not mask[i]:
            run = 0
            last_good = packets[i]
            continue
        run += 1
        if plc == "zero_fill" or last_good is None or run > buffer_depth:
            packets[i] = 0.0
        else:
            packets[i] = last_good * (PLC_DECAY ** run)
    return packets


def apply_telephony(wav_in, wav_out, *, loss=0.05, plc="zero_fill", item_id="",
                    sr_out=SR_ASR):
    """8 kHz -> G.711 mu-law -> seeded GE loss -> jitter buffer + PLC -> `sr_out`.

    Returns the realization dict (seed, seed_key, dropped packet indices, bursts,
    realized loss, output sha256) -- everything a re-run or an audit needs.
    """
    if plc not in PLC_VARIANTS:
        raise ValueError(f"plc must be one of {PLC_VARIANTS}, got {plc!r}")
    seed = channel_seed(item_id, loss, plc)
    packet_n = int(round(SR_TELEPHONY * PACKET_MS / 1000.0))      # 160 samples
    buffer_depth = int(round(JITTER_MS / PACKET_MS))              # 3 packets

    with tempfile.TemporaryDirectory() as td:
        ulaw = os.path.join(td, "ulaw.wav")
        lin = os.path.join(td, "lin8k.wav")
        # The codec leg is ffmpeg's, not a hand-rolled companding table, so the
        # quantization is exactly G.711 as any telephony endpoint applies it.
        _ffmpeg(["-i", wav_in, "-ar", str(SR_TELEPHONY), "-ac", "1",
                 "-c:a", "pcm_mulaw", "-f", "wav", ulaw])
        _ffmpeg(["-i", ulaw, "-c:a", "pcm_s16le", "-f", "wav", lin])
        x, sr = sf.read(lin, dtype="float32", always_2d=False)
        assert sr == SR_TELEPHONY, sr

        n_src = int(x.size)
        n_packets = int(np.ceil(n_src / packet_n)) if n_src else 0
        # Zero-pad the tail into a whole packet: the last partial packet is a real
        # packet on the wire and must be losable. The pad is trimmed back off below
        # so the chain never changes the item's duration.
        padded = np.zeros(n_packets * packet_n, dtype=np.float32)
        padded[:n_src] = x
        frames = padded.reshape(n_packets, packet_n) if n_packets else \
            np.zeros((0, packet_n), dtype=np.float32)

        mask = gilbert_elliott(n_packets, loss, seed)
        _conceal(frames, mask, plc, buffer_depth)

        played = os.path.join(td, "played8k.wav")
        sf.write(played, frames.reshape(-1)[:n_src], SR_TELEPHONY, subtype="PCM_16")
        os.makedirs(os.path.dirname(os.path.abspath(wav_out)) or ".", exist_ok=True)
        _ffmpeg(["-i", played, "-ar", str(sr_out), "-ac", "1",
                 "-c:a", "pcm_s16le", "-f", "wav", wav_out])

    dropped = [int(i) for i in np.flatnonzero(mask)]
    bursts = _bursts(mask)
    return {
        "chain": "telephony",
        "item_id": item_id,
        "seed": seed,
        "seed_key": _seed_key(item_id, loss, plc),
        "loss": float(loss),
        "plc": plc,
        "packet_ms": PACKET_MS,
        "mean_burst_target": MEAN_BURST,
        # The buffer is modeled as the concealment budget plus a fixed playout
        # delay; the delay is recorded, never inserted as leading silence, since a
        # constant 60 ms offset carries no information and would shift every S4
        # word boundary downstream of the chain.
        "jitter_ms": JITTER_MS,
        "buffer_depth_packets": buffer_depth,
        "playout_delay_ms": JITTER_MS,
        "n_packets": int(n_packets),
        "n_dropped": len(dropped),
        "dropped_packets": dropped,
        "realized_loss": (len(dropped) / n_packets) if n_packets else 0.0,
        "bursts": [list(b) for b in bursts],
        "mean_burst_realized": (float(np.mean([b[1] for b in bursts]))
                                if bursts else 0.0),
        "codec": "g711_mulaw",
        "sr_chain": SR_TELEPHONY,
        "sr_out": int(sr_out),
        "sha256": _sha256(wav_out),
    }


def apply_gsm(wav_in, wav_out, *, sr_out=SR_ASR, item_id=""):
    """Mobile chain: GSM 06.10 full-rate (libgsm, 13 kbps, 8 kHz) -> `sr_out`.

    libgsm, not the copyleft-encumbered alternatives -- §B S6 keeps the core path
    dependency-clean.
    """
    with tempfile.TemporaryDirectory() as td:
        enc = os.path.join(td, "mobile.gsm")
        _ffmpeg(["-i", wav_in, "-ar", str(SR_TELEPHONY), "-ac", "1",
                 "-c:a", "libgsm", "-f", "gsm", enc])
        os.makedirs(os.path.dirname(os.path.abspath(wav_out)) or ".", exist_ok=True)
        _ffmpeg(["-f", "gsm", "-ar", str(SR_TELEPHONY), "-i", enc,
                 "-ar", str(sr_out), "-ac", "1", "-c:a", "pcm_s16le",
                 "-f", "wav", wav_out])
    return {
        "chain": "gsm", "item_id": item_id, "codec": "gsm_06.10_fr",
        "sr_chain": SR_TELEPHONY, "sr_out": int(sr_out), "sha256": _sha256(wav_out),
    }


#: OpenSLR 28's measured responses and isotropic noises, fetched by
#: scripts/prep/acquire_rirs_noises.py; the lists' paths are relative to its parent.
ROOM_DIR = "vendor/rirs_noises/RIRS_NOISES/real_rirs_isotropic_noises"
ROOM_SNR_DB = (10.0, 20.0)
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _kaldi_list(path):
    """Lines of `--key value ... <path>` -> [({key: value}, path)]."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            tok = line.split()
            if not tok:
                continue
            opts = {tok[i][2:]: tok[i + 1] for i in range(0, len(tok) - 1, 2)
                    if tok[i].startswith("--")}
            out.append((opts, tok[-1]))
    return out


@functools.lru_cache(maxsize=None)
def room_inventory(root=ROOM_DIR):
    """`(rirs, noises)`: rirs = [{id, room, path}] sorted by id; noises =
    {room: [path]} (absolute paths)."""
    root = root if os.path.isabs(root) else os.path.join(_REPO, root)
    if not os.path.isdir(root):
        raise SystemExit("run scripts/prep/acquire_rirs_noises.py")
    base = os.path.dirname(os.path.dirname(root))
    rirs = sorted(({"id": o["rir-id"], "room": o["room-id"], "path": os.path.join(base, p)}
                   for o, p in _kaldi_list(os.path.join(root, "rir_list"))),
                  key=lambda r: r["id"])
    noises = {}
    for o, p in _kaldi_list(os.path.join(root, "noise_list")):
        noises.setdefault(o["room-linkage"], []).append(os.path.join(base, p))
    for v in noises.values():
        v.sort()
    return tuple(rirs), {k: tuple(v) for k, v in noises.items()}


@functools.lru_cache(maxsize=256)
def _channel0(path, sr):
    """Channel 0 of `path` at `sr`, float64.

    PCM files are read as integers and scaled here: libsndfile's float
    conversion of the 8-channel WAVEX noises is ~20x slower than the read, for
    the same values (int16 / 32768)."""
    info = sf.info(path)
    if info.subtype in ("PCM_16", "PCM_32"):
        dt, scale = ("int16", 32768.0) if info.subtype == "PCM_16" else ("int32", 2147483648.0)
        raw, got = sf.read(path, dtype=dt, always_2d=True)
        x = raw[:, 0].astype(np.float64) / scale
    else:
        x, got = sf.read(path, dtype="float64", always_2d=True)
        x = x[:, 0].copy()
    if got != sr:
        g = math.gcd(int(sr), int(got))
        x = resample_poly(x, int(sr) // g, int(got) // g)
    x.setflags(write=False)
    return x


def apply_room(wav_in, wav_out, *, item_id="", snr_db=ROOM_SNR_DB, sr_out=SR_ASR):
    """Room chain: convolve with one measured response, add noise recorded in that
    room at a seeded SNR, write `sr_out` PCM_16.

    Seeded per item (BLAKE2b of `room|<item_id>`, never `hash()`): the response,
    the noise file, its offset and the SNR are drawn in that order. The response
    starts at its peak (no pre-delay), the reverberant signal keeps the dry
    signal's RMS and length, and the result is peak-limited to 0.99.
    """
    seed_key = f"room|{item_id}"
    seed = int.from_bytes(hashlib.blake2b(seed_key.encode(), digest_size=8).digest(), "big")
    rng = np.random.default_rng(seed)
    rirs, noises = room_inventory()
    rir = rirs[int(rng.integers(len(rirs)))]
    pool = noises.get(rir["room"]) or tuple(sorted(p for v in noises.values() for p in v))
    noise_path = pool[int(rng.integers(len(pool)))]
    snr = float(rng.uniform(*snr_db))

    x, sr = sf.read(wav_in, dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    h = _channel0(rir["path"], sr)
    h = h[int(np.argmax(np.abs(h))):]
    y = fftconvolve(x, h)[:len(x)]
    rms_x, rms_y = np.sqrt(np.mean(x ** 2)), np.sqrt(np.mean(y ** 2))
    if rms_y > 0:
        y *= rms_x / rms_y
    n = _channel0(noise_path, sr)
    off = int(rng.integers(max(1, len(n) - len(x) + 1)))
    seg = np.resize(n[off:], len(x))
    p_y, p_n = np.mean(y ** 2), np.mean(seg ** 2)
    if p_n > 0 and p_y > 0:
        y = y + seg * np.sqrt(p_y / (p_n * 10 ** (snr / 10)))
    if int(sr_out) != int(sr):
        g = math.gcd(int(sr_out), int(sr))
        y = resample_poly(y, int(sr_out) // g, int(sr) // g)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.99:
        y *= 0.99 / peak
    os.makedirs(os.path.dirname(os.path.abspath(wav_out)) or ".", exist_ok=True)
    sf.write(wav_out, y, int(sr_out), subtype="PCM_16")
    rel = lambda p: os.path.relpath(p, _REPO)  # noqa: E731
    return {"chain": "room", "item_id": item_id, "seed": seed, "seed_key": seed_key,
            "rir": rel(rir["path"]), "rir_id": rir["id"], "room_id": rir["room"],
            "noise": rel(noise_path), "noise_offset": off, "snr_db": round(snr, 4),
            "sr_out": int(sr_out), "sha256": _sha256(wav_out)}


#: name -> callable. Every entry takes `(wav_in, wav_out, *, item_id=, sr_out=)`
#: plus its own chain parameters, and returns a realization dict.
CHAINS = {
    "telephony": apply_telephony,
    "gsm": apply_gsm,
    "room": apply_room,
}


def ffmpeg_version():
    """The ffmpeg build string, pinned into the manifest: the codec legs are its
    output, so a build change is a scorer change under §D.1."""
    exe = shutil.which("ffmpeg")
    if not exe:
        return "ffmpeg: not found"
    out = subprocess.run([exe, "-version"], capture_output=True, text=True,
                         check=True).stdout
    return out.splitlines()[0].strip() if out else "ffmpeg: unknown"


def seeds_manifest(realizations):
    """Fold realization dicts into the §A.7 report's `channel_seeds` block.

    Keyed by the seed key so a reader can look up exactly the row a floor item and
    its SUT counterpart shared. Only the telephony chain carries a realization;
    gsm is a deterministic codec leg and is recorded once, by parameters.
    """
    manifest = {"ffmpeg": ffmpeg_version(), "packet_ms": PACKET_MS,
                "jitter_ms": JITTER_MS, "mean_burst_target": MEAN_BURST,
                "items": {}, "codecs": {}}
    for r in realizations:
        if r.get("chain") == "telephony":
            manifest["items"][r["seed_key"]] = {
                "seed": r["seed"], "loss": r["loss"], "plc": r["plc"],
                "n_packets": r["n_packets"], "dropped_packets": r["dropped_packets"],
                "realized_loss": round(r["realized_loss"], 6),
                "sha256": r["sha256"],
            }
        else:
            manifest["codecs"][r["chain"]] = {
                k: v for k, v in r.items() if k not in ("item_id", "sha256")
            }
    return manifest


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chain", required=True, choices=sorted(CHAINS))
    ap.add_argument("--in", dest="wav_in", required=True)
    ap.add_argument("--out", dest="wav_out", required=True)
    ap.add_argument("--item-id", default="",
                    help="seed field: the uttid the floor and the SUT share")
    ap.add_argument("--loss", type=float, default=0.05,
                    help="telephony marginal packet-loss probability, a FRACTION")
    ap.add_argument("--plc", default="zero_fill", choices=PLC_VARIANTS)
    ap.add_argument("--sr-out", type=int, default=SR_ASR)
    args = ap.parse_args()

    kw = {"item_id": args.item_id, "sr_out": args.sr_out}
    if args.chain == "telephony":
        kw |= {"loss": args.loss, "plc": args.plc}
    print(json.dumps(CHAINS[args.chain](args.wav_in, args.wav_out, **kw), indent=2))


if __name__ == "__main__":
    main()
