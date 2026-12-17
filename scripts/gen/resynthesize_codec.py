#!/usr/bin/env python3
"""Codec-resynthesis floor: pass the real recordings of a set through an audio codec's
encode -> decode loop (no TTS model) and write a standard results leaf.

    results/codec_<codec>/<task>/<lang>/      (--out-root, default results/codec_<codec>)
        wavs/<uid>.wav
        gen_meta.json       provenance: codec, frame rate, codebooks, bitrate, checkpoint
        codec_stats.json    median round-trip SNR; per item duration, frames and SNR

Source audio (one rule, shared with lib_infer_scoring.sh's `codec` mode): the held-out
target recording when data/<task>/<lang>/target_wav.scp exists (in-the-wild*), else the
prompt clip (prompt_wav.scp; clean*). The leaf is scored by the same pinned scorers as
every system, in the `codec` mode (WER against `text` / `prompt_text` respectively,
speaker similarity against the prompt clip, SOTA-MOS; no held-out pass):

    bash scripts/score/run_score.sh --decode-dir results/codec_<codec>/<task> --test-set "<langs>"

build_results.py and the explorer show it as a CODEC reference row beside the GT row
(scripts/results_doc/rd_common.is_reference).

Codecs (--codec):
    qwen3_12hz      Qwen3-TTS Tokenizer V2 (12.5 Hz, 16 codebooks, 24 kHz)
    moss_audio      MOSS-Audio-Tokenizer (12.5 Hz, up to 32 codebooks, 24 kHz)
    mimi            Kyutai Mimi (transformers MimiModel, 12.5 Hz, 24 kHz)
    opus_dual_15hz  Zonos3 dual 10-codebook codec (15 Hz, 44.1 kHz; aliases: s1dac, zonos3_dual)
    dac_44k / dac_24k / dac_16k  Descript Audio Codec (dac package)
    pcm_passthrough Lossless PCM round trip (tests / sanity floor)

Environment:
    ZONOS2_DUAL_CODEC_PACKAGE  opus_dual_15hz codec package (source/ + checkpoints/), the
                               same variable the Zonos3 runtime reads; default
                               DUAL_CODEC_PACKAGE below. --checkpoint overrides it.

Example:
    python scripts/gen/resynthesize_codec.py --codec qwen3_12hz --task clean_mini \\
        --test-set en --device cpu --workers 4
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils.atomic import write_json_atomic  # noqa: E402
from utils.benchmark import langs_for  # noqa: E402
from utils.genclient import save_wav_atomic, write_gen_meta_once  # noqa: E402
from utils.scp import load_scp, load_text  # noqa: E402

DUAL_CODEC_PACKAGE = os.environ.get("ZONOS2_DUAL_CODEC_PACKAGE", "")


# ---------------------------------------------------------------------------
# Audio helpers (pure numpy / scipy / librosa)
# ---------------------------------------------------------------------------
def load_mono_f32(path: str) -> tuple[np.ndarray, int]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    return np.asarray(wav, dtype=np.float32), int(sr)


def resample_audio(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(wav) == 0:
        return wav.astype(np.float32, copy=False)
    from scipy.signal import resample_poly
    g = math.gcd(orig_sr, target_sr)
    out = resample_poly(wav, target_sr // g, orig_sr // g)
    return np.asarray(out, dtype=np.float32)


def roundtrip_snr_db(orig: np.ndarray, recon: np.ndarray) -> float | None:
    n = min(len(orig), len(recon))
    if n < 16:
        return None
    x = orig[:n].astype(np.float64)
    y = recon[:n].astype(np.float64)
    num = float(np.sum(x * x))
    den = float(np.sum((x - y) ** 2))
    if num <= 1e-12 or den <= 1e-12:
        return 60.0 if num > 1e-12 else None
    return round(10.0 * math.log10(num / den), 3)


# ---------------------------------------------------------------------------
# Pluggable codec backends
# ---------------------------------------------------------------------------
class CodecBackend:
    name: str = "base"
    sample_rate: int = 24000
    frame_rate: float = 0.0
    num_codebooks: int = 0
    bitrate_kbps: float | None = None
    checkpoint: str = ""

    def resynthesize(self, wav: np.ndarray, sr: int) -> tuple[np.ndarray, int, int]:
        """Return (reconstructed_wav_f32, out_sr, n_frames)."""
        raise NotImplementedError

    def meta(self) -> dict:
        return {
            "codec": self.name,
            "sample_rate": self.sample_rate,
            "frame_rate_hz": self.frame_rate,
            "num_codebooks": self.num_codebooks,
            "bitrate_kbps": self.bitrate_kbps,
            "checkpoint": self.checkpoint,
        }


class PCMPassthroughCodec(CodecBackend):
    name = "pcm_passthrough"
    sample_rate = 24000
    frame_rate = 0.0
    num_codebooks = 0
    bitrate_kbps = 384.0
    checkpoint = "lossless-pcm16"

    def __init__(self, target_sr: int | None = None, **_kw):
        self.target_sr = target_sr
        if target_sr:
            self.sample_rate = int(target_sr)
            self.bitrate_kbps = round(self.sample_rate * 16 / 1000.0, 1)

    def resynthesize(self, wav: np.ndarray, sr: int) -> tuple[np.ndarray, int, int]:
        out_sr = self.target_sr or sr
        out = resample_audio(wav, sr, out_sr)
        return np.clip(out, -1.0, 1.0).astype(np.float32), out_sr, 0


def _load_qwen3_tok12hz_modules():
    """Load Qwen3TTSTokenizerV2 classes without importing vllm_omni's CUDA stack."""
    if "_qwen3_tok12hz.modeling_qwen3_tts_tokenizer_v2" in sys.modules:
        return (
            sys.modules["_qwen3_tok12hz.configuration_qwen3_tts_tokenizer_v2"],
            sys.modules["_qwen3_tok12hz.modeling_qwen3_tts_tokenizer_v2"],
        )
    # Locate tokenizer_12hz inside the active Python environment's site-packages.
    cand_dirs = []
    for sp in sys.path:
        d = os.path.join(sp, "vllm_omni", "model_executor", "models", "qwen3_tts", "tokenizer_12hz")
        if os.path.isdir(d):
            cand_dirs.append(d)
    if not cand_dirs:
        raise RuntimeError(
            "Could not find vllm_omni/.../qwen3_tts/tokenizer_12hz in sys.path"
        )
    pkg_dir = cand_dirs[0]
    pkg = types.ModuleType("_qwen3_tok12hz")
    pkg.__path__ = [pkg_dir]
    sys.modules["_qwen3_tok12hz"] = pkg

    def _load(mod_name: str):
        spec = importlib.util.spec_from_file_location(
            f"_qwen3_tok12hz.{mod_name}", os.path.join(pkg_dir, f"{mod_name}.py")
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod

    cfg_mod = _load("configuration_qwen3_tts_tokenizer_v2")
    tok_mod = _load("modeling_qwen3_tts_tokenizer_v2")
    return cfg_mod, tok_mod


def find_local_hf_snapshot(repo_id: str) -> str | None:
    """Resolve an HF hub repo id (e.g. 'Qwen/Qwen3-TTS-12Hz-0.6B-Base') to its local snapshot dir."""
    if os.path.isdir(repo_id):
        return repo_id
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub"
    )
    folder = "models--" + repo_id.replace("/", "--")
    snaps = sorted(glob.glob(os.path.join(hub, folder, "snapshots", "*")))
    return snaps[-1] if snaps else None


class Qwen3_12HzCodec(CodecBackend):
    name = "qwen3_12hz"
    sample_rate = 24000
    frame_rate = 12.5
    num_codebooks = 16
    bitrate_kbps = round(12.5 * (12 + 15 * 11) / 1000.0, 3)  # ~2.213 kbps

    def __init__(self, device: str = "cpu", checkpoint: str | None = None,
                 num_quantizers: int | None = None, **_kw):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        cfg_mod, tok_mod = _load_qwen3_tok12hz_modules()
        if checkpoint and os.path.isdir(checkpoint):
            tok_dir = checkpoint
        else:
            snap = find_local_hf_snapshot("Qwen/Qwen3-TTS-12Hz-0.6B-Base") or \
                   find_local_hf_snapshot("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
            if not snap:
                raise FileNotFoundError(
                    "Local HF cache missing Qwen/Qwen3-TTS-12Hz-{0.6B,1.7B}-Base"
                )
            tok_dir = os.path.join(snap, "speech_tokenizer")
        self.checkpoint = tok_dir
        cfg = cfg_mod.Qwen3TTSTokenizerV2Config.from_pretrained(tok_dir)
        self.model = tok_mod.Qwen3TTSTokenizerV2Model.from_pretrained(
            tok_dir, config=cfg, dtype=torch.float32
        ).to(self.device).eval()
        self.sample_rate = int(self.model.get_output_sample_rate())
        self.in_sr = int(self.model.get_input_sample_rate())
        self.num_codebooks = int(num_quantizers or cfg.encoder_valid_num_quantizers)
        self.bitrate_kbps = round(
            self.frame_rate * (12 + max(0, self.num_codebooks - 1) * 11) / 1000.0, 3
        )

    def resynthesize(self, wav: np.ndarray, sr: int) -> tuple[np.ndarray, int, int]:
        torch = self.torch
        wav24 = resample_audio(wav, sr, self.in_sr)
        if len(wav24) == 0:
            return wav24, self.sample_rate, 0
        with torch.inference_mode():
            inp = torch.from_numpy(wav24).unsqueeze(0).to(self.device, dtype=torch.float32)
            mask = torch.ones((1, len(wav24)), dtype=torch.long, device=self.device)
            enc = self.model.encode(inp, mask, return_dict=True)
            codes = enc.audio_codes[0]  # [T, Q]
            if self.num_codebooks < codes.shape[-1]:
                # Keep first N quantizers, zero-mask remaining acoustic residuals
                # only if decoder supports subset; otherwise pass sliced if accepted.
                codes = codes[:, : self.num_codebooks]
            dec = self.model.decode(codes.unsqueeze(0), return_dict=True)
            out = dec.audio_values[0].detach().cpu().float().numpy().reshape(-1)
        out = out[: len(wav24)] if len(out) > len(wav24) else out
        return np.clip(out, -1.0, 1.0).astype(np.float32), self.sample_rate, int(codes.shape[0])


class MossAudioCodec(CodecBackend):
    name = "moss_audio"
    sample_rate = 24000
    frame_rate = 12.5
    num_codebooks = 32
    bitrate_kbps = round(12.5 * 32 * 10 / 1000.0, 3)

    def __init__(self, device: str = "cpu", checkpoint: str | None = None,
                 num_quantizers: int | None = None, **_kw):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.device = torch.device(device)
        snap = checkpoint or find_local_hf_snapshot("OpenMOSS-Team/MOSS-Audio-Tokenizer")
        if not snap:
            raise FileNotFoundError("Local HF cache missing OpenMOSS-Team/MOSS-Audio-Tokenizer")
        self.checkpoint = snap
        self.model = AutoModel.from_pretrained(
            snap, trust_remote_code=True, local_files_only=True, dtype=torch.float32
        ).to(self.device).eval()
        cfg = self.model.config
        self.sample_rate = int(getattr(cfg, "sampling_rate", 24000))
        self.downsample_rate = int(getattr(cfg, "downsample_rate", 1920))
        self.frame_rate = round(self.sample_rate / self.downsample_rate, 3)
        self.num_codebooks = int(num_quantizers or getattr(cfg, "n_vq", 32))
        self.bitrate_kbps = round(self.frame_rate * self.num_codebooks * 10 / 1000.0, 3)

    def resynthesize(self, wav: np.ndarray, sr: int) -> tuple[np.ndarray, int, int]:
        torch = self.torch
        w = resample_audio(wav, sr, self.sample_rate)
        if len(w) == 0:
            return w, self.sample_rate, 0
        with torch.inference_mode():
            x = torch.from_numpy(w).view(1, 1, -1).to(self.device, dtype=torch.float32)
            dur = len(w) / float(self.sample_rate)
            ctx = float(getattr(self.model.config, "causal_transformer_context_duration", 10.0))
            chunk = 8.0 if dur > ctx else None
            enc = self.model.encode(x, num_quantizers=self.num_codebooks, chunk_duration=chunk, return_dict=True)
            codes = enc.audio_codes  # [Q, B, T]
            dec = self.model.decode(codes, chunk_duration=chunk, return_dict=True)
            out = dec.audio[0].detach().cpu().float().numpy().reshape(-1)
        out = out[: len(w)] if len(out) > len(w) else out
        n_frames = int(codes.shape[-1])
        return np.clip(out, -1.0, 1.0).astype(np.float32), self.sample_rate, n_frames


class MimiCodec(CodecBackend):
    name = "mimi"
    sample_rate = 24000
    frame_rate = 12.5
    num_codebooks = 8
    bitrate_kbps = round(12.5 * 8 * 11 / 1000.0, 3)

    def __init__(self, device: str = "cpu", checkpoint: str | None = None,
                 num_quantizers: int | None = None, **_kw):
        import torch
        from transformers import MimiModel

        self.torch = torch
        self.device = torch.device(device)
        snap = checkpoint or find_local_hf_snapshot("kyutai/mimi") or "kyutai/mimi"
        self.checkpoint = snap
        self.model = MimiModel.from_pretrained(snap, local_files_only=os.path.isdir(snap)).to(self.device).eval()
        self.sample_rate = int(self.model.config.sampling_rate)
        self.num_codebooks = int(num_quantizers or 8)
        self.bitrate_kbps = round(self.frame_rate * self.num_codebooks * 11 / 1000.0, 3)

    def resynthesize(self, wav: np.ndarray, sr: int) -> tuple[np.ndarray, int, int]:
        torch = self.torch
        w = resample_audio(wav, sr, self.sample_rate)
        with torch.inference_mode():
            x = torch.from_numpy(w).view(1, 1, -1).to(self.device, dtype=torch.float32)
            enc = self.model.encode(x, num_quantizers=self.num_codebooks)
            codes = enc.audio_codes
            dec = self.model.decode(codes)
            out = dec.audio_values[0].detach().cpu().float().numpy().reshape(-1)
        out = out[: len(w)] if len(out) > len(w) else out
        return np.clip(out, -1.0, 1.0).astype(np.float32), self.sample_rate, int(codes.shape[-1])


class DACCodec(CodecBackend):
    def __init__(self, model_type: str = "44khz", device: str = "cpu",
                 checkpoint: str | None = None, num_quantizers: int | None = None, **_kw):
        import dac
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.name = f"dac_{model_type.replace('khz', 'k')}"
        ckpt = checkpoint or str(dac.utils.download(model_type=model_type))
        self.checkpoint = ckpt
        self.model = dac.DAC.load(ckpt).to(self.device).eval()
        self.sample_rate = int(self.model.sample_rate)
        self.num_codebooks = int(num_quantizers or self.model.n_codebooks)
        self.frame_rate = round(self.sample_rate / int(self.model.hop_length), 2)
        self.bitrate_kbps = round(self.frame_rate * self.num_codebooks * 10 / 1000.0, 3)

    def resynthesize(self, wav: np.ndarray, sr: int) -> tuple[np.ndarray, int, int]:
        torch = self.torch
        w = resample_audio(wav, sr, self.sample_rate)
        with torch.inference_mode():
            x = torch.from_numpy(w).view(1, 1, -1).to(self.device, dtype=torch.float32)
            x_pad = self.model.preprocess(x, self.sample_rate)
            z, codes, _, _, _ = self.model.encode(x_pad, n_quantizers=self.num_codebooks)
            out = self.model.decode(z)[0].detach().cpu().float().numpy().reshape(-1)
        out = out[: len(w)] if len(out) > len(w) else out
        return np.clip(out, -1.0, 1.0).astype(np.float32), self.sample_rate, int(codes.shape[-1])


class OpusDual15HzCodec(CodecBackend):
    """Zonos3 15 Hz 10-codebook dual semantic/acoustic codec (MossCodec + w2v-BERT layer 16)."""

    name = "opus_dual_15hz"
    sample_rate = 44100
    frame_rate = 15.0
    num_codebooks = 10
    bitrate_kbps = round(15.0 * 10 * 12 / 1000.0, 3)  # 1.800 kbps (10 x 12-bit codebooks @ 15 Hz)

    def __init__(self, device: str = "cpu", checkpoint: str | None = None,
                 num_quantizers: int | None = None, **_kw):
        import torch
        import torch.nn.functional as F

        self.torch = torch
        self.F = F
        self.device = torch.device(device)
        pkg = Path(checkpoint or DUAL_CODEC_PACKAGE)
        src_dir = str(pkg / "source")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from hybrid10_dual_encoding.model import MossCodec
        from resample_exact import resample_exact
        from s1dac.losses import SemanticTeacher
        from s1dac.same_data.npy_ogg_dataset import Wav2Vec2BertFeaturePreprocessor

        receipt = json.loads((pkg / "checkpoints" / "hybrid_10cb.json").read_text(encoding="utf-8"))
        self.checkpoint = str(receipt["checkpoint"])
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        cfg = state["config"]["model"]
        codec = MossCodec(cfg)
        codec.load_state_dict(state["generator"], strict=True, assign=True)
        codec.eval().requires_grad_(False)
        self.to_internal = codec.to_internal.cpu()
        del codec.to_internal
        self.codec = codec.to(self.device)
        self.teacher = (
            SemanticTeacher(
                str(pkg / "checkpoints" / "teacher"),
                layer=state["config"]["teacher"]["layer"],
                dtype=torch.bfloat16,
            )
            .to(self.device)
            .eval()
            .requires_grad_(False)
        )
        del state
        self.preproc = Wav2Vec2BertFeaturePreprocessor(44100)
        self.resample_exact = resample_exact
        self.sample_rate = 44100
        self.frame_rate = 15.0
        total_cb = 1 + int(cfg.get("residual_codebooks", 9))
        self.num_codebooks = int(num_quantizers or total_cb)
        if not 1 <= self.num_codebooks <= total_cb:
            raise ValueError(f"num_quantizers must be in [1, {total_cb}], got {self.num_codebooks}")
        self.bitrate_kbps = round(self.frame_rate * self.num_codebooks * 12 / 1000.0, 3)

    def resynthesize(self, wav: np.ndarray, sr: int) -> tuple[np.ndarray, int, int]:
        import torchaudio.functional as AF

        torch = self.torch
        F = self.F
        if len(wav) == 0:
            return wav.astype(np.float32), self.sample_rate, 0
        w = torch.from_numpy(np.asarray(wav, dtype=np.float32).copy()).unsqueeze(0)  # [1, N]
        if int(sr) != self.sample_rate:
            w = AF.resample(w, int(sr), self.sample_rate)
        orig_len = int(w.shape[-1])
        peak = float(w.abs().amax())
        scale = peak if peak > 1.0 else 1.0
        if scale > 1.0:
            w = w / scale

        # Encode in 20s chunks with 10s left context (exact match to codec_adapter.py)
        chunk_frames = 300
        ctx_frames = 150
        total_frames = (orig_len + 2939) // 2940
        with torch.inference_mode():
            wave_full = w.unsqueeze(0)  # [1, 1, N]
            internal_full = self.resample_exact(wave_full, self.to_internal)
            internal_full = F.pad(internal_full, (0, total_frames * 2944 - internal_full.shape[-1]))
            external_full = F.pad(wave_full, (0, total_frames * 2940 - wave_full.shape[-1]))

            chunks_out = []
            start_f = 0
            while start_f < total_frames:
                ctx_f = min(ctx_frames, start_f)
                seg_start = start_f - ctx_f
                seg_end = min(total_frames, seg_start + chunk_frames)
                ext_seg = external_full[:, :, seg_start * 2940 : seg_end * 2940]
                int_seg = internal_full[:, :, seg_start * 2944 : seg_end * 2944].to(self.device)
                info_dict: dict = {}
                self.preproc(ext_seg[0].float().cpu(), info_dict)
                feats = info_dict["w2v_bert_input_features"].unsqueeze(0).to(self.device)
                masks = info_dict["w2v_bert_attention_mask"].unsqueeze(0).to(self.device)
                ssl = self.teacher(feats, masks)
                if self.device.type == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        acoustic = self.codec.encoder(int_seg)
                        codes_seg = self.codec.quantize_dual(acoustic, ssl)["codes"]  # [1, 10, T_seg]
                else:
                    acoustic = self.codec.encoder(int_seg.float())
                    codes_seg = self.codec.quantize_dual(acoustic, ssl.float())["codes"]
                chunks_out.append(codes_seg[:, :, ctx_f:])
                start_f = seg_end

            codes = torch.cat(chunks_out, dim=-1)[:, : self.num_codebooks, :]  # [1, Q, T]
            if self.device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    recon = self.codec.decode_tokens(codes, length=orig_len)
            else:
                recon = self.codec.decode_tokens(codes, length=orig_len)
            out = (recon[0, 0].detach().cpu().float().numpy() * scale).reshape(-1)
        out = out[:orig_len] if len(out) > orig_len else out
        return np.clip(out, -1.0, 1.0).astype(np.float32), self.sample_rate, int(codes.shape[-1])


def make_codec(codec_name: str, **kwargs) -> CodecBackend:
    key = codec_name.lower()
    if key == "pcm_passthrough":
        return PCMPassthroughCodec(**kwargs)
    if key == "qwen3_12hz":
        return Qwen3_12HzCodec(**kwargs)
    if key == "moss_audio":
        return MossAudioCodec(**kwargs)
    if key == "mimi":
        return MimiCodec(**kwargs)
    if key in ("opus_dual_15hz", "s1dac", "zonos3_dual"):
        return OpusDual15HzCodec(**kwargs)
    if key in ("dac_44k", "dac_24k", "dac_16k"):
        mt = key.split("_", 1)[1].replace("k", "khz")
        return DACCodec(model_type=mt, **kwargs)
    raise ValueError(
        f"Unknown codec {codec_name!r}; choose from: qwen3_12hz, moss_audio, mimi, "
        f"opus_dual_15hz (s1dac), dac_44k, dac_24k, dac_16k, pcm_passthrough"
    )


# ---------------------------------------------------------------------------
# Worker & CLI
# ---------------------------------------------------------------------------
_WORKER_CODEC: CodecBackend | None = None


def _init_worker(codec_name: str, device: str, checkpoint: str | None,
                 num_quantizers: int | None, threads: int):
    global _WORKER_CODEC
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    try:
        import torch
        torch.set_num_threads(threads)
    except Exception:
        pass
    _WORKER_CODEC = make_codec(
        codec_name, device=device, checkpoint=checkpoint, num_quantizers=num_quantizers
    )


def _codec_meta() -> dict:
    assert _WORKER_CODEC is not None
    return _WORKER_CODEC.meta()


def _process_one(job: tuple[str, str, str]) -> dict:
    uid, src_path, out_wav_path = job
    codec = _WORKER_CODEC
    assert codec is not None
    t0 = time.time()
    wav, sr = load_mono_f32(src_path)
    recon, out_sr, n_frames = codec.resynthesize(wav, sr)
    dur = save_wav_atomic(recon, out_sr, out_wav_path)
    orig_matched = resample_audio(wav, sr, out_sr)
    snr = roundtrip_snr_db(orig_matched, recon)
    return {
        "uid": uid,
        "dur_s": round(dur, 3),
        "out_sr": out_sr,
        "n_frames": n_frames,
        "snr_db": snr,
        "elapsed_s": round(time.time() - t0, 3),
    }


def source_items(data_dir: str) -> list[tuple[str, str]]:
    """[(uid, wav)] of the real recordings to resynthesize, in `text` order: the held-out
    target (target_wav.scp) when the set has one, else the prompt clip (prompt_wav.scp).
    lib_infer_scoring.sh's `codec` mode picks the reference text by the same rule."""
    texts = load_text(os.path.join(data_dir, "text"))
    has_target = os.path.isfile(os.path.join(data_dir, "target_wav.scp"))
    scp_path = os.path.join(data_dir, "target_wav.scp" if has_target else "prompt_wav.scp")
    scp = load_scp(scp_path)
    items = [(u, scp[u]) for u in texts if u in scp]
    if not items:
        raise RuntimeError(f"no uid of {data_dir}/text has audio in {scp_path}")
    return items


def _cached_rows(out_dir: str) -> dict[str, dict]:
    """{uid: row} of a previous run's codec_stats.json, so a resumed leaf keeps the SNR
    of the clips it does not regenerate."""
    path = os.path.join(out_dir, "codec_stats.json")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["uid"]: r for r in json.load(f).get("items", [])}


def _median(xs: list[float]) -> float | None:
    return round(float(np.median(xs)), 3) if xs else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--codec", required=True,
                    help="qwen3_12hz | moss_audio | mimi | opus_dual_15hz | dac_44k | dac_24k | "
                         "dac_16k | pcm_passthrough")
    ap.add_argument("--task", required=True,
                    help="set under data/ (clean_mini, in-the-wild_mini, clean, in-the-wild, ...)")
    ap.add_argument("--test-set", default="",
                    help="languages, space-separated (default: the task's frozen basket, or "
                         "the language dirs of data/<task>/ for a family set)")
    ap.add_argument("--out-root", default="",
                    help="system dir; leaves go to <out-root>/<task>/<lang> "
                         "(default results/codec_<codec>)")
    ap.add_argument("--checkpoint", default=None,
                    help="local checkpoint dir (opus_dual_15hz: codec package; default "
                         "$ZONOS2_DUAL_CODEC_PACKAGE)")
    ap.add_argument("--num-quantizers", type=int, default=None, help="override codebook count")
    ap.add_argument("--device", default="cpu", help="cpu | cuda:0")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel worker processes (CPU only; cuda runs in-process)")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads per worker")
    ap.add_argument("--limit", type=int, default=0, help="only the first N utterances (0 = all)")
    ap.add_argument("--overwrite", action="store_true",
                    help="regenerate existing wavs and rewrite gen_meta.json")
    args = ap.parse_args()

    out_root = args.out_root or os.path.join(REPO, "results", f"codec_{args.codec}")
    model_name = os.path.basename(os.path.normpath(out_root))
    if args.test_set:
        langs = args.test_set.split()
    else:
        try:
            langs = list(langs_for(args.task))
        except KeyError:
            task_dir = os.path.join(REPO, "data", args.task)
            langs = sorted(d for d in os.listdir(task_dir)
                           if not d.startswith("_") and os.path.isdir(os.path.join(task_dir, d)))

    in_process = args.workers <= 1 or args.device.startswith("cuda")
    init = (args.codec, args.device, args.checkpoint, args.num_quantizers, args.threads)
    ex = None
    if in_process:
        _init_worker(*init)
        meta = _codec_meta()
    else:
        ex = ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=init)
        meta = ex.submit(_codec_meta).result()
    try:
        for lang in langs:
            data_dir = os.path.join(REPO, "data", args.task, lang)
            if not os.path.isfile(os.path.join(data_dir, "text")):
                print(f"[skip] {data_dir}: no data", flush=True)
                continue
            out_dir = os.path.join(out_root, args.task, lang)
            wav_dir = os.path.join(out_dir, "wavs")
            os.makedirs(wav_dir, exist_ok=True)
            items = source_items(data_dir)
            if args.limit > 0:
                items = items[: args.limit]
            prev = {} if args.overwrite else _cached_rows(out_dir)
            jobs = [(u, src, os.path.join(wav_dir, f"{u}.wav")) for u, src in items
                    if args.overwrite or not os.path.isfile(os.path.join(wav_dir, f"{u}.wav"))]
            print(f"[codec] {model_name} {args.task}/{lang}: {len(jobs)}/{len(items)} to "
                  f"resynthesize -> {out_dir}", flush=True)
            t0 = time.time()
            done = {}
            results = map(_process_one, jobs) if ex is None else ex.map(_process_one, jobs)
            for idx, r in enumerate(results, 1):
                done[r["uid"]] = r
                if idx % 10 == 0 or idx == len(jobs):
                    print(f"  {idx}/{len(jobs)} done ({time.time() - t0:.1f}s)", flush=True)
            rows = [done.get(u) or prev.get(u) or {"uid": u} for u, _ in items]
            snr = _median([r["snr_db"] for r in rows if r.get("snr_db") is not None])
            write_gen_meta_once(out_dir, args.overwrite, model=model_name,
                                kind="codec_resynthesis", task=args.task, lang=lang, **meta)
            write_json_atomic(
                os.path.join(out_dir, "codec_stats.json"),
                {"model": model_name, "task": args.task, "lang": lang, "n_items": len(rows),
                 "median_snr_db": snr,
                 "mean_dur_s": round(float(np.mean([r["dur_s"] for r in rows if "dur_s" in r]
                                                   or [0.0])), 3),
                 "items": rows},
                indent=2,
            )
            print(f"[codec] DONE {model_name} {args.task}/{lang}: {len(rows)} clips"
                  + (f", median SNR {snr:.2f} dB" if snr is not None else ""), flush=True)
    finally:
        if ex is not None:
            ex.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
