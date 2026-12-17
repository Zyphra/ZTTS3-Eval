"""Teacher-forced likelihood / per-codebook NLL backends.

Provides a uniform, ASR-free teacher-forced scoring interface for autoregressive
multi-codebook neural TTS models:

    score_utterance(audio_path, text, lang="en", ref_audio_path=None, ...) -> UtteranceNLL
    score_audio_pair(correct_audio, foil_audio, text, ...) -> PairNLL
    score_text_pair(audio, correct_text, foil_text, ...) -> PairNLL
    score_speaker_pair(audio, text, correct_ref_audio, foil_ref_audio, ...) -> PairNLL

Backends:
    hf_qwen3_tts   Pure PyTorch + transformers exact teacher-forced forward pass
                   for Qwen/Qwen3-TTS-12Hz-0.6B-Base and 1.7B-Base (0.6B -> 1.7B
                   same-recipe scaling arm), decomposing semantic cb0 (28-layer
                   talker) vs acoustic cb1..cb15 (5-layer code predictor). Needs the
                   checkpoint in the local HF cache and `vllm_omni` importable (its
                   12 Hz speech tokenizer).
    lingua_zonos   Adapter for Zonos3 / Lingua multi-codebook checkpoints.
    zonos3_lm      Client of scripts/gen/zonos3_nll_server.py (Zonos3 checkpoints converted to artifacts, chat
                   format v1); `server` / $ZONOS3_NLL_SERVER is its URL, the opus-dual codes are encoded locally.
    mock           Deterministic zero-dependency backend for unit tests.

Host paths of the lingua_zonos backend (configured via environment variables or .env):
    ZONOS3_RELEASE_LM                  RELEASE_LM: path to the Zonos3 Mini release LM checkpoint
                                       (default checkpoint and fallback params.json/tokenizer).
    ZONOS3_HOME                        MINISGL_HOME: minisgl checkout whose `python/` holds
                                       the antspeaker MECT-B2 encoder.
    ZONOS2_SPEAKER_ENCODER_REGISTRY    SPEAKER_REGISTRY: speaker-encoder registry JSON.
    ZONOS2_DUAL_CODEC_PACKAGE          DUAL_CODEC_PACKAGE: opus dual-codec package; its
                                       `source/` dir is put on sys.path.
    ZONOS3_CODE_CACHE                  CODE_CACHE: disk cache of dual-codec tokens and speaker
                                       vectors (scripts/results_doc/_cache/zonos3_dual_codes).
"""
from __future__ import annotations

import glob
import hashlib
import importlib.util
import json
import math
import os
import sys
import types
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]

LANG_TO_QWEN = {
    "en": "english",
    "zh": "chinese",
    "de": "german",
    "it": "italian",
    "pt": "portuguese",
    "es": "spanish",
    "ja": "japanese",
    "ko": "korean",
    "fr": "french",
    "ru": "russian",
}


@dataclass
class UtteranceNLL:
    nll_total: float
    cb0_nll: float
    acoustic_nll: float
    nll_per_cb: list[float]
    eos_nll: float | None
    n_frames: int
    dur_s: float
    quarter_cb0_nll: list[float | None]
    quarter_acoustic_nll: list[float | None]
    text_tokens: int = 0
    prompt_len: int = 0
    cb0_nll_sum: float | None = None     # sum_t NLL[t, cb0] over the utterance (nats; EOS excluded)
    total_nll_sum: float | None = None   # sum_t sum_k NLL[t, k] over the utterance (nats; EOS excluded)
    # Per-frame, per-codebook NLL [T, C] aligned to audio frames (codebook delay already undone), kept for span
    # sums; not serialized.
    frame_nll: np.ndarray | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name != "frame_nll"}


@dataclass
class PairNLL:
    pair_type: str             # "audio" | "text" | "speaker"
    delta_cb0: float           # NLL_cb0(foil) - NLL_cb0(correct); >0 = correct preferred
    delta_acoustic: float      # NLL_ac(foil) - NLL_ac(correct)
    delta_total: float         # NLL_total(foil) - NLL_total(correct)
    correct_cb0_nll: float
    foil_cb0_nll: float
    correct_acoustic_nll: float
    foil_acoustic_nll: float
    correct_total_nll: float
    foil_total_nll: float
    preferred_cb0: bool
    preferred_total: bool
    # Summed margins: sum of NLL over the whole utterance (foil - correct; > 0 = correct preferred).
    correct_n_frames: int | None = None
    foil_n_frames: int | None = None
    delta_cb0_sum: float | None = None
    delta_total_sum: float | None = None
    preferred_cb0_sum: bool | None = None
    preferred_total_sum: bool | None = None
    # Span margins: summed NLL over the frames [a, b) of the target word(s) only (audio pairs with spans).
    correct_span_frames: list[int] | None = None
    foil_span_frames: list[int] | None = None
    delta_cb0_span: float | None = None
    delta_total_span: float | None = None
    preferred_cb0_span: bool | None = None
    preferred_total_span: bool | None = None
    # Window margins: summed NLL over the same number of frames on both sides, from each span's start and as many
    # as the longer span holds (the shorter reading's window runs on into what follows it). The span margin of two
    # readings of different length mostly counts the longer one's extra frames: on the quanta probes at step 107.8k
    # it preferred the shorter reading in 63% of the pairs whose spans differ by 1-2 frames, 82% by 3-5, 97% by 6+.
    win_frames: int | None = None
    delta_cb0_win: float | None = None
    delta_total_win: float | None = None
    preferred_cb0_win: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _quartile_means(vec: np.ndarray) -> list[float | None]:
    n = len(vec)
    if n < 4:
        val = round(float(np.mean(vec)), 5) if n > 0 else None
        return [val, val, val, val]
    out: list[float | None] = []
    for q in range(4):
        s = (q * n) // 4
        e = ((q + 1) * n) // 4
        out.append(round(float(np.mean(vec[s:e])), 5) if e > s else None)
    return out


def _utterance_from_frames(
    frame_nll: np.ndarray, eos_nll: float, dur_s: float, text_tokens: int, prompt_len: int
) -> UtteranceNLL:
    """Summarize a per-frame, per-codebook NLL matrix [T, C] (cb0 = column 0, acoustic = columns 1..)."""
    T, C = frame_nll.shape
    cb0_np = frame_nll[:, 0].astype(np.float64)
    ac_frame_mean = frame_nll[:, 1:].mean(axis=1).astype(np.float64)
    per_cb = [round(float(frame_nll[:, k].mean()), 5) for k in range(C)]
    cb0_mean = float(cb0_np.mean())
    ac_mean = float(frame_nll[:, 1:].mean())
    tot_mean = float(frame_nll.mean())

    return UtteranceNLL(
        nll_total=round(tot_mean, 5),
        cb0_nll=round(cb0_mean, 5),
        acoustic_nll=round(ac_mean, 5),
        nll_per_cb=per_cb,
        eos_nll=round(eos_nll, 5),
        n_frames=T,
        dur_s=round(dur_s, 3),
        quarter_cb0_nll=_quartile_means(cb0_np),
        quarter_acoustic_nll=_quartile_means(ac_frame_mean),
        text_tokens=text_tokens,
        prompt_len=prompt_len,
        cb0_nll_sum=round(float(cb0_np.sum()), 4),
        total_nll_sum=round(float(frame_nll.astype(np.float64).sum()), 4),
        frame_nll=frame_nll,
    )


def _span_frames(span_s: list[float] | None, frame_rate_hz: float, n_frames: int) -> tuple[int, int] | None:
    """Seconds [start, end] -> audio frames [a, b): floor(start * rate), ceil(end * rate), clipped to [0, n_frames)."""
    if not span_s:
        return None
    a = max(0, int(math.floor(float(span_s[0]) * frame_rate_hz)))
    b = min(n_frames, int(math.ceil(float(span_s[1]) * frame_rate_hz)))
    return (a, b) if b > a else None


class LikelihoodBackend:
    name: str = "base"
    model_id: str = ""
    num_codebooks: int = 16
    frame_rate_hz: float = 12.5
    params_b: float | None = None
    codec_name: str = ""

    def score_utterance(
        self,
        audio_path: str,
        text: str,
        lang: str = "en",
        ref_audio_path: str | None = None,
        ref_text: str | None = None,
    ) -> UtteranceNLL:
        raise NotImplementedError

    def _pair_from(
        self,
        pair_type: str,
        cor: UtteranceNLL,
        foi: UtteranceNLL,
        correct_span_s: list[float] | None = None,
        foil_span_s: list[float] | None = None,
    ) -> PairNLL:
        d_cb0 = foi.cb0_nll - cor.cb0_nll
        d_ac = foi.acoustic_nll - cor.acoustic_nll
        d_tot = foi.nll_total - cor.nll_total
        pair = PairNLL(
            pair_type=pair_type,
            delta_cb0=round(d_cb0, 6),
            delta_acoustic=round(d_ac, 6),
            delta_total=round(d_tot, 6),
            correct_cb0_nll=round(cor.cb0_nll, 6),
            foil_cb0_nll=round(foi.cb0_nll, 6),
            correct_acoustic_nll=round(cor.acoustic_nll, 6),
            foil_acoustic_nll=round(foi.acoustic_nll, 6),
            correct_total_nll=round(cor.nll_total, 6),
            foil_total_nll=round(foi.nll_total, 6),
            preferred_cb0=bool(d_cb0 > 0.0),
            preferred_total=bool(d_tot > 0.0),
            correct_n_frames=cor.n_frames,
            foil_n_frames=foi.n_frames,
        )
        if cor.cb0_nll_sum is not None and foi.cb0_nll_sum is not None:
            pair.delta_cb0_sum = round(foi.cb0_nll_sum - cor.cb0_nll_sum, 4)
            pair.preferred_cb0_sum = bool(pair.delta_cb0_sum > 0.0)
        if cor.total_nll_sum is not None and foi.total_nll_sum is not None:
            pair.delta_total_sum = round(foi.total_nll_sum - cor.total_nll_sum, 4)
            pair.preferred_total_sum = bool(pair.delta_total_sum > 0.0)
        if cor.frame_nll is not None and foi.frame_nll is not None:
            cs = _span_frames(correct_span_s, self.frame_rate_hz, len(cor.frame_nll))
            fs = _span_frames(foil_span_s, self.frame_rate_hz, len(foi.frame_nll))
            if cs and fs:
                c_m = cor.frame_nll[cs[0]:cs[1]].astype(np.float64)
                f_m = foi.frame_nll[fs[0]:fs[1]].astype(np.float64)
                pair.correct_span_frames = list(cs)
                pair.foil_span_frames = list(fs)
                pair.delta_cb0_span = round(float(f_m[:, 0].sum() - c_m[:, 0].sum()), 4)
                pair.delta_total_span = round(float(f_m.sum() - c_m.sum()), 4)
                pair.preferred_cb0_span = bool(pair.delta_cb0_span > 0.0)
                pair.preferred_total_span = bool(pair.delta_total_span > 0.0)
                n = min(max(cs[1] - cs[0], fs[1] - fs[0]), len(cor.frame_nll) - cs[0], len(foi.frame_nll) - fs[0])
                c_w = cor.frame_nll[cs[0]:cs[0] + n].astype(np.float64)
                f_w = foi.frame_nll[fs[0]:fs[0] + n].astype(np.float64)
                pair.win_frames = n
                pair.delta_cb0_win = round(float(f_w[:, 0].sum() - c_w[:, 0].sum()), 4)
                pair.delta_total_win = round(float(f_w.sum() - c_w.sum()), 4)
                pair.preferred_cb0_win = bool(pair.delta_cb0_win > 0.0)
        return pair

    def score_audio_pair(
        self,
        correct_audio: str,
        foil_audio: str,
        text: str,
        lang: str = "en",
        ref_audio_path: str | None = None,
        correct_span_s: list[float] | None = None,
        foil_span_s: list[float] | None = None,
    ) -> PairNLL:
        """`correct_span_s` / `foil_span_s`: [start, end] seconds of the target word(s) in each audio; when both are
        given and the backend keeps per-frame NLL, the pair also gets span-restricted summed margins."""
        cor = self.score_utterance(correct_audio, text, lang=lang, ref_audio_path=ref_audio_path)
        foi = self.score_utterance(foil_audio, text, lang=lang, ref_audio_path=ref_audio_path)
        return self._pair_from("audio", cor, foi, correct_span_s, foil_span_s)

    def score_text_pair(
        self,
        audio_path: str,
        correct_text: str,
        foil_text: str,
        lang: str = "en",
        ref_audio_path: str | None = None,
    ) -> PairNLL:
        cor = self.score_utterance(audio_path, correct_text, lang=lang, ref_audio_path=ref_audio_path)
        foi = self.score_utterance(audio_path, foil_text, lang=lang, ref_audio_path=ref_audio_path)
        return self._pair_from("text", cor, foi)

    def score_speaker_pair(
        self,
        audio_path: str,
        text: str,
        correct_ref_audio: str,
        foil_ref_audio: str,
        lang: str = "en",
    ) -> PairNLL:
        cor = self.score_utterance(audio_path, text, lang=lang, ref_audio_path=correct_ref_audio)
        foi = self.score_utterance(audio_path, text, lang=lang, ref_audio_path=foil_ref_audio)
        return self._pair_from("speaker", cor, foi)

    def meta(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model_id": self.model_id,
            "num_codebooks": self.num_codebooks,
            "frame_rate_hz": self.frame_rate_hz,
            "params_b": self.params_b,
            "codec": self.codec_name,
        }


# ---------------------------------------------------------------------------
# Deterministic mock backend (tests / dry runs)
# ---------------------------------------------------------------------------
class MockLikelihoodBackend(LikelihoodBackend):
    name = "mock"
    num_codebooks = 16
    frame_rate_hz = 12.5
    codec_name = "mock_12hz"

    def __init__(self, model_id: str = "mock-0.6b", scale_bias: float = 0.0, **_kw):
        self.model_id = model_id
        self.scale_bias = float(scale_bias)
        self.params_b = 1.7 if "1.7" in model_id else 0.6

    def _seed(self, *parts: str) -> float:
        h = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
        return int.from_bytes(h[:4], "little") / float(2**32)

    def score_utterance(
        self,
        audio_path: str,
        text: str,
        lang: str = "en",
        ref_audio_path: str | None = None,
        ref_text: str | None = None,
    ) -> UtteranceNLL:
        u = self._seed(self.model_id, os.path.basename(audio_path), text, lang, str(ref_audio_path or ""))
        n_frames = max(16, min(200, int(len(text.split()) * 6 + 12)))
        dur_s = round(n_frames / self.frame_rate_hz, 3)
        # Mild rare/long text sensitivity + deterministic per-codebook curve
        cb0_base = 3.1 + 0.35 * u + self.scale_bias
        if "foil" in text.lower() or "foil" in os.path.basename(audio_path).lower():
            cb0_base += 0.45
        if ref_audio_path and "mismatch" in os.path.basename(ref_audio_path).lower():
            ac_pen = 0.55
        else:
            ac_pen = 0.0
        per_cb = [round(cb0_base, 5)]
        for k in range(1, self.num_codebooks):
            per_cb.append(round(3.6 + 0.14 * k + 0.15 * u + ac_pen + 0.5 * self.scale_bias, 5))
        ac = float(np.mean(per_cb[1:]))
        tot = float(np.mean(per_cb))
        q_cb0 = [round(cb0_base + 0.04 * q, 5) for q in range(4)]
        q_ac = [round(ac + 0.02 * q, 5) for q in range(4)]
        frames = np.tile(np.asarray(per_cb, dtype=np.float32), (n_frames, 1))
        return UtteranceNLL(
            nll_total=round(tot, 5),
            cb0_nll=round(cb0_base, 5),
            acoustic_nll=round(ac, 5),
            nll_per_cb=per_cb,
            eos_nll=round(0.45 + 0.2 * u, 5),
            n_frames=n_frames,
            dur_s=dur_s,
            quarter_cb0_nll=q_cb0,
            quarter_acoustic_nll=q_ac,
            text_tokens=max(1, len(text.split())),
            prompt_len=max(10, len(text.split()) + 9),
            cb0_nll_sum=round(float(frames[:, 0].astype(np.float64).sum()), 4),
            total_nll_sum=round(float(frames.astype(np.float64).sum()), 4),
            frame_nll=frames,
        )


# ---------------------------------------------------------------------------
# Pure PyTorch + transformers Qwen3-TTS teacher-forced NLL backend
# ---------------------------------------------------------------------------
def _find_hf_snapshot(repo_id: str) -> str:
    if os.path.isdir(repo_id):
        return repo_id
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub"
    )
    folder = "models--" + repo_id.replace("/", "--")
    snaps = sorted(glob.glob(os.path.join(hub, folder, "snapshots", "*")))
    if not snaps:
        raise FileNotFoundError(f"Local HF cache snapshot not found for {repo_id!r} in {hub}")
    return snaps[-1]


def _load_qwen3_tok12hz():
    if "_qwen3_tok12hz.modeling_qwen3_tts_tokenizer_v2" in sys.modules:
        return (
            sys.modules["_qwen3_tok12hz.configuration_qwen3_tts_tokenizer_v2"],
            sys.modules["_qwen3_tok12hz.modeling_qwen3_tts_tokenizer_v2"],
        )
    cand_dirs = [
        os.path.join(sp, "vllm_omni", "model_executor", "models", "qwen3_tts", "tokenizer_12hz")
        for sp in sys.path
        if os.path.isdir(os.path.join(sp, "vllm_omni", "model_executor", "models", "qwen3_tts", "tokenizer_12hz"))
    ]
    if not cand_dirs:
        raise RuntimeError("Could not find vllm_omni/.../qwen3_tts/tokenizer_12hz in sys.path")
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

    return _load("configuration_qwen3_tts_tokenizer_v2"), _load("modeling_qwen3_tts_tokenizer_v2")


def _build_ecapa_speaker_encoder(torch, nn, F, spk_cfg: dict):
    """Pure PyTorch ECAPA-TDNN matching Qwen3TTSSpeakerEncoder state_dict keys exactly."""

    class TimeDelayNetBlock(nn.Module):
        def __init__(self, in_c, out_c, k, d):
            super().__init__()
            self.conv = nn.Conv1d(in_c, out_c, kernel_size=k, dilation=d, padding="same", padding_mode="reflect")
            self.activation = nn.ReLU()

        def forward(self, x):
            return self.activation(self.conv(x))

    class Res2NetBlock(nn.Module):
        def __init__(self, in_c, out_c, scale=8, k=3, d=1):
            super().__init__()
            self.scale = scale
            self.blocks = nn.ModuleList(
                [TimeDelayNetBlock(in_c // scale, out_c // scale, k, d) for _ in range(scale - 1)]
            )

        def forward(self, x):
            outs = []
            prev = None
            for i, part in enumerate(torch.chunk(x, self.scale, dim=1)):
                if i == 0:
                    prev = part
                elif i == 1:
                    prev = self.blocks[0](part)
                else:
                    prev = self.blocks[i - 1](part + prev)
                outs.append(prev)
            return torch.cat(outs, dim=1)

    class SEBlock(nn.Module):
        def __init__(self, in_c, se_c, out_c):
            super().__init__()
            self.conv1 = nn.Conv1d(in_c, se_c, kernel_size=1, padding="same", padding_mode="reflect")
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv1d(se_c, out_c, kernel_size=1, padding="same", padding_mode="reflect")
            self.sigmoid = nn.Sigmoid()

        def forward(self, x):
            m = self.sigmoid(self.conv2(self.relu(self.conv1(x.mean(dim=2, keepdim=True)))))
            return x * m

    class SERes2NetBlock(nn.Module):
        def __init__(self, in_c, out_c, scale=8, se_c=128, k=1, d=1):
            super().__init__()
            self.tdnn1 = TimeDelayNetBlock(in_c, out_c, 1, 1)
            self.res2net_block = Res2NetBlock(out_c, out_c, scale, k, d)
            self.tdnn2 = TimeDelayNetBlock(out_c, out_c, 1, 1)
            self.se_block = SEBlock(out_c, se_c, out_c)

        def forward(self, x):
            return x + self.se_block(self.tdnn2(self.res2net_block(self.tdnn1(x))))

    class AttentiveStatsPool(nn.Module):
        def __init__(self, c, attn_c=128):
            super().__init__()
            self.tdnn = TimeDelayNetBlock(c * 3, attn_c, 1, 1)
            self.tanh = nn.Tanh()
            self.conv = nn.Conv1d(attn_c, c, kernel_size=1, padding="same", padding_mode="reflect")

        def forward(self, x):
            t_len = x.shape[-1]
            mean = x.mean(dim=2, keepdim=True)
            std = torch.sqrt(((x - mean).pow(2)).mean(dim=2, keepdim=True).clamp(1e-12))
            cat = torch.cat([x, mean.expand(-1, -1, t_len), std.expand(-1, -1, t_len)], dim=1)
            w = F.softmax(self.conv(self.tanh(self.tdnn(cat))), dim=2)
            w_mean = (w * x).sum(dim=2)
            w_std = torch.sqrt((w * (x - w_mean.unsqueeze(2)).pow(2)).sum(dim=2).clamp(1e-12))
            return torch.cat([w_mean, w_std], dim=1).unsqueeze(2)

    class SpeakerEncoder(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            mel_dim = int(cfg.get("mel_dim", 128))
            enc_dim = int(cfg.get("enc_dim", 1024))
            chs = list(cfg.get("enc_channels", [512, 512, 512, 512, 1536]))
            ks = list(cfg.get("enc_kernel_sizes", [5, 3, 3, 3, 1]))
            ds = list(cfg.get("enc_dilations", [1, 2, 3, 4, 1]))
            scale = int(cfg.get("enc_res2net_scale", 8))
            se_c = int(cfg.get("enc_se_channels", 128))
            attn_c = int(cfg.get("enc_attention_channels", 128))
            self.blocks = nn.ModuleList([TimeDelayNetBlock(mel_dim, chs[0], ks[0], ds[0])])
            for i in range(1, len(chs) - 1):
                self.blocks.append(SERes2NetBlock(chs[i - 1], chs[i], scale, se_c, ks[i], ds[i]))
            self.mfa = TimeDelayNetBlock(chs[-1], chs[-1], ks[-1], ds[-1])
            self.asp = AttentiveStatsPool(chs[-1], attn_c)
            self.fc = nn.Conv1d(chs[-1] * 2, enc_dim, kernel_size=1, padding="same", padding_mode="reflect")

        def forward(self, mel_b_t_c):
            x = mel_b_t_c.transpose(1, 2)
            hs = []
            for blk in self.blocks:
                x = blk(x)
                hs.append(x)
            x = self.mfa(torch.cat(hs[1:], dim=1))
            return self.fc(self.asp(x)).squeeze(-1)

    return SpeakerEncoder(spk_cfg)


def _compute_qwen_mel(torch, wav_24k: np.ndarray, device, dtype):
    """128-bin log-mel matching Qwen3TTSPromptEmbedsBuilder.mel_spectrogram."""
    import librosa

    n_fft, hop_size, win_size, n_mels, sr = 1024, 256, 1024, 128, 24000
    mel_basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=0, fmax=12000)
    mel_t = torch.from_numpy(mel_basis).to(device=device, dtype=torch.float32)
    win_t = torch.hann_window(win_size, device=device, dtype=torch.float32)
    y = torch.from_numpy(np.clip(wav_24k, -1.0, 1.0)).to(device=device, dtype=torch.float32).unsqueeze(0)
    pad = (n_fft - hop_size) // 2
    y = torch.nn.functional.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(
        y, n_fft, hop_length=hop_size, win_length=win_size, window=win_t,
        center=False, pad_mode="reflect", normalized=False, onesided=True, return_complex=True,
    )
    mag = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)
    mel = torch.log(torch.clamp(torch.matmul(mel_t, mag), min=1e-5))  # [1, 128, T_mel]
    return mel.transpose(1, 2).to(dtype=dtype)  # [1, T_mel, 128]


class HFQwen3TTSLikelihoodBackend(LikelihoodBackend):
    """Exact pure-PyTorch teacher-forced NLL backend for Qwen3-TTS-12Hz (0.6B / 1.7B)."""

    name = "hf_qwen3_tts"
    codec_name = "qwen3_12hz"
    frame_rate_hz = 12.5

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device: str = "cpu",
        dtype: str = "bfloat16",
        non_streaming: bool = True,
        threads: int = 16,
        **_kw,
    ):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, Qwen3Config, Qwen3Model

        self.torch = torch
        self.F = F
        if device == "cpu" and threads > 0:
            torch.set_num_threads(threads)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float32
        self.non_streaming = bool(non_streaming)

        snap = _find_hf_snapshot(model_id)
        self.snapshot_dir = snap
        self.model_id = model_id
        cfg = json.loads(Path(snap, "config.json").read_text(encoding="utf-8"))
        self.cfg = cfg
        tc = cfg["talker_config"]
        cpc = tc["code_predictor_config"]
        self.tc = tc
        self.cpc = cpc
        self.num_codebooks = int(tc["num_code_groups"])
        size_tag = str(cfg.get("tts_model_size", "")).lower()
        self.params_b = 1.7 if "1b7" in size_tag or "1.7" in model_id else 0.6

        # 1. Text tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(snap, local_files_only=True)

        # 2. Speech tokenizer (encoder only needed for teacher forcing)
        tok_dir = os.path.join(snap, "speech_tokenizer")
        tok_cfg_mod, tok_mod = _load_qwen3_tok12hz()
        tok_cfg = tok_cfg_mod.Qwen3TTSTokenizerV2Config.from_pretrained(tok_dir)
        self.speech_tok = tok_mod.Qwen3TTSTokenizerV2Model.from_pretrained(
            tok_dir, config=tok_cfg, dtype=torch.float32
        ).to(self.device).eval()
        # Drop heavy decoder weights to save RAM
        self.speech_tok.decoder = None
        self.in_sr = int(self.speech_tok.get_input_sample_rate())

        # 3. Load checkpoint tensors once
        sd = load_file(os.path.join(snap, "model.safetensors"), device="cpu")

        # 4. ECAPA speaker encoder
        self.speaker_encoder = _build_ecapa_speaker_encoder(torch, nn, F, cfg["speaker_encoder_config"])
        spk_sd = {k[len("speaker_encoder."):]: v for k, v in sd.items() if k.startswith("speaker_encoder.")}
        self.speaker_encoder.load_state_dict(spk_sd, strict=True)
        self.speaker_encoder.to(self.device, dtype=self.dtype).eval()

        # 5. Talker embeddings, text projection, 28-layer Qwen3 backbone, cb0 codec_head
        talker_h = int(tc["hidden_size"])
        text_h = int(tc["text_hidden_size"])
        self.text_embedding = nn.Embedding(int(tc["text_vocab_size"]), text_h)
        self.text_embedding.weight.data.copy_(sd["talker.model.text_embedding.weight"])
        self.text_embedding.to(self.device, dtype=self.dtype).eval()

        self.text_proj_fc1 = nn.Linear(text_h, text_h, bias=True)
        self.text_proj_fc2 = nn.Linear(text_h, talker_h, bias=True)
        self.text_proj_fc1.weight.data.copy_(sd["talker.text_projection.linear_fc1.weight"])
        self.text_proj_fc1.bias.data.copy_(sd["talker.text_projection.linear_fc1.bias"])
        self.text_proj_fc2.weight.data.copy_(sd["talker.text_projection.linear_fc2.weight"])
        self.text_proj_fc2.bias.data.copy_(sd["talker.text_projection.linear_fc2.bias"])
        self.text_proj_fc1.to(self.device, dtype=self.dtype).eval()
        self.text_proj_fc2.to(self.device, dtype=self.dtype).eval()

        self.codec_embedding = nn.Embedding(int(tc["vocab_size"]), talker_h)
        self.codec_embedding.weight.data.copy_(sd["talker.model.codec_embedding.weight"])
        self.codec_embedding.to(self.device, dtype=self.dtype).eval()

        self.codec_head = nn.Linear(talker_h, int(tc["vocab_size"]), bias=False)
        self.codec_head.weight.data.copy_(sd["talker.codec_head.weight"])
        self.codec_head.to(self.device, dtype=self.dtype).eval()

        talker_q3_cfg = Qwen3Config(
            vocab_size=int(tc["vocab_size"]),
            hidden_size=talker_h,
            intermediate_size=int(tc["intermediate_size"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]),
            hidden_act=tc.get("hidden_act", "silu"),
            max_position_embeddings=int(tc["max_position_embeddings"]),
            rms_norm_eps=float(tc["rms_norm_eps"]),
            rope_parameters={"rope_type": "default", "rope_theta": float(tc["rope_theta"])},
            attention_bias=bool(tc.get("attention_bias", False)),
            attention_dropout=0.0,
            use_cache=False,
        )
        self.talker_model = Qwen3Model(talker_q3_cfg)
        talker_sd = {}
        for k, v in sd.items():
            if k.startswith("talker.model.layers.") or k.startswith("talker.model.norm."):
                talker_sd[k[len("talker.model."):]] = v
        talker_sd["embed_tokens.weight"] = sd["talker.model.codec_embedding.weight"]
        self.talker_model.load_state_dict(talker_sd, strict=True)
        self.talker_model.to(self.device, dtype=self.dtype).eval()

        # 6. 5-layer Code Predictor (predicts acoustic codebooks cb1..cb15)
        cp_h = int(cpc["hidden_size"])
        cp_v = int(cpc["vocab_size"])
        self.cp_embeddings = nn.ModuleList(
            [nn.Embedding(cp_v, talker_h) for _ in range(self.num_codebooks - 1)]
        )
        for i in range(self.num_codebooks - 1):
            self.cp_embeddings[i].weight.data.copy_(sd[f"talker.code_predictor.model.codec_embedding.{i}.weight"])
        self.cp_embeddings.to(self.device, dtype=self.dtype).eval()

        if "talker.code_predictor.small_to_mtp_projection.weight" in sd:
            self.cp_proj = nn.Linear(talker_h, cp_h, bias=True)
            self.cp_proj.weight.data.copy_(sd["talker.code_predictor.small_to_mtp_projection.weight"])
            self.cp_proj.bias.data.copy_(sd["talker.code_predictor.small_to_mtp_projection.bias"])
            self.cp_proj.to(self.device, dtype=self.dtype).eval()
        else:
            self.cp_proj = nn.Identity()

        cp_q3_cfg = Qwen3Config(
            vocab_size=cp_v,
            hidden_size=cp_h,
            intermediate_size=int(cpc["intermediate_size"]),
            num_hidden_layers=int(cpc["num_hidden_layers"]),
            num_attention_heads=int(cpc["num_attention_heads"]),
            num_key_value_heads=int(cpc["num_key_value_heads"]),
            head_dim=int(cpc["head_dim"]),
            hidden_act=cpc.get("hidden_act", "silu"),
            max_position_embeddings=int(cpc["max_position_embeddings"]),
            rms_norm_eps=float(cpc["rms_norm_eps"]),
            rope_parameters={"rope_type": "default", "rope_theta": float(cpc["rope_theta"])},
            attention_bias=bool(cpc.get("attention_bias", False)),
            attention_dropout=0.0,
            use_cache=False,
        )
        self.cp_model = Qwen3Model(cp_q3_cfg)
        cp_sd = {}
        for k, v in sd.items():
            if k.startswith("talker.code_predictor.model.layers.") or k.startswith("talker.code_predictor.model.norm."):
                cp_sd[k[len("talker.code_predictor.model."):]] = v
        # Dummy embed_tokens (we always feed inputs_embeds directly to cp_model)
        cp_sd["embed_tokens.weight"] = torch.zeros((cp_v, cp_h), dtype=self.dtype)
        self.cp_model.load_state_dict(cp_sd, strict=True)
        self.cp_model.to(self.device, dtype=self.dtype).eval()

        self.cp_heads = nn.ModuleList(
            [nn.Linear(cp_h, cp_v, bias=False) for _ in range(self.num_codebooks - 1)]
        )
        for i in range(self.num_codebooks - 1):
            self.cp_heads[i].weight.data.copy_(sd[f"talker.code_predictor.lm_head.{i}.weight"])
        self.cp_heads.to(self.device, dtype=self.dtype).eval()
        del sd

        # Precompute special text embeddings
        with torch.inference_mode():
            spec = torch.tensor(
                [[int(cfg["tts_pad_token_id"]), int(cfg["tts_bos_token_id"]), int(cfg["tts_eos_token_id"])]],
                device=self.device, dtype=torch.long,
            )
            p_emb = self._text_proj(spec)
            self._tts_pad = p_emb[:, 0:1, :]
            self._tts_bos = p_emb[:, 1:2, :]
            self._tts_eos = p_emb[:, 2:3, :]

        # Small in-memory caches so minimal-pair evaluations avoid re-encoding audio
        self._code_cache: dict[str, tuple[Any, float]] = {}
        self._spk_cache: dict[str, Any] = {}

    def _text_proj(self, ids):
        return self.text_proj_fc2(self.F.silu(self.text_proj_fc1(self.text_embedding(ids))))

    def _load_wav24(self, audio_path: str) -> tuple[np.ndarray, float]:
        import soundfile as sf
        from scipy.signal import resample_poly

        wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        dur_s = len(wav) / float(sr) if sr > 0 else 0.0
        if sr != self.in_sr and len(wav) > 0:
            g = math.gcd(int(sr), self.in_sr)
            wav = resample_poly(wav, self.in_sr // g, int(sr) // g).astype(np.float32)
        return np.asarray(wav, dtype=np.float32), dur_s

    def _encode_codes(self, audio_path: str):
        key = os.path.abspath(audio_path)
        if key in self._code_cache:
            return self._code_cache[key]
        torch = self.torch
        wav24, dur_s = self._load_wav24(audio_path)
        with torch.inference_mode():
            inp = torch.from_numpy(wav24).unsqueeze(0).to(self.device, dtype=torch.float32)
            mask = torch.ones((1, len(wav24)), dtype=torch.long, device=self.device)
            enc = self.speech_tok.encode(inp, mask, return_dict=True)
            codes = enc.audio_codes[0].to(device=self.device, dtype=torch.long)  # [T, 16]
        if len(self._code_cache) > 512:
            self._code_cache.clear()
        self._code_cache[key] = (codes, dur_s)
        return codes, dur_s

    def _extract_speaker(self, audio_path: str):
        key = os.path.abspath(audio_path)
        if key in self._spk_cache:
            return self._spk_cache[key]
        torch = self.torch
        wav24, _ = self._load_wav24(audio_path)
        with torch.inference_mode():
            mel = _compute_qwen_mel(torch, wav24, self.device, self.dtype)
            emb = self.speaker_encoder(mel).view(1, 1, -1)
        if len(self._spk_cache) > 512:
            self._spk_cache.clear()
        self._spk_cache[key] = emb
        return emb

    def _build_prefill_and_audio_embeds(
        self,
        text: str,
        lang: str,
        codes,
        speaker_embed,
        ref_codes=None,
        ref_text: str | None = None,
    ):
        torch = self.torch
        tc = self.tc
        dev = self.device
        # Exact chat template from prompt_embeds_builder.py
        asst = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
        input_ids = self.tokenizer(asst, return_tensors="pt", padding=False)["input_ids"].to(dev)
        # Body text token ids are input_ids[:, 3:-5] (strip role header & trailing tags)
        text_body_ids = input_ids[:, 3:-5]
        n_text_toks = int(text_body_ids.shape[1])

        qwen_lang = LANG_TO_QWEN.get(lang.lower(), lang.lower())
        lang_id = (tc.get("codec_language_id") or {}).get(qwen_lang)
        if lang_id is None:
            prefill_ids = [[tc["codec_nothink_id"], tc["codec_think_bos_id"], tc["codec_think_eos_id"]]]
        else:
            prefill_ids = [[tc["codec_think_id"], tc["codec_think_bos_id"], int(lang_id), tc["codec_think_eos_id"]]]
        codec_in0 = self.codec_embedding(torch.tensor(prefill_ids, device=dev, dtype=torch.long))
        codec_in1 = self.codec_embedding(
            torch.tensor([[tc["codec_pad_id"], tc["codec_bos_id"]]], device=dev, dtype=torch.long)
        )
        codec_input = torch.cat([codec_in0, speaker_embed, codec_in1], dim=1)

        role_embed = self._text_proj(input_ids[:, :3])
        codec_prefix = torch.cat(
            [self._tts_pad.expand(-1, codec_input.shape[1] - 2, -1), self._tts_bos], dim=1
        ) + codec_input[:, :-1]
        talker_prompt = torch.cat([role_embed, codec_prefix], dim=1)

        # Target audio frame embeddings: sum of cb0 + residual cb1..15 embeddings
        T = int(codes.shape[0])
        frame_audio_emb = self.codec_embedding(codes[:, 0])  # [T, H]
        for k in range(self.num_codebooks - 1):
            frame_audio_emb = frame_audio_emb + self.cp_embeddings[k](codes[:, k + 1])
        frame_audio_emb = frame_audio_emb.unsqueeze(0)  # [1, T, H]

        if self.non_streaming:
            # Official non-streaming layout: full text + tts_eos paired with codec_pad,
            # followed by (tts_pad + codec_bos), then audio frames paired with tts_pad.
            text_all = torch.cat([self._text_proj(text_body_ids), self._tts_eos], dim=1)
            pad_c = torch.full((1, text_all.shape[1]), int(tc["codec_pad_id"]), device=dev, dtype=torch.long)
            bos_c = torch.tensor([[int(tc["codec_bos_id"])]], device=dev, dtype=torch.long)
            prefill = torch.cat(
                [talker_prompt, text_all + self.codec_embedding(pad_c), self._tts_pad + self.codec_embedding(bos_c)],
                dim=1,
            )
            audio_steps = frame_audio_emb + self._tts_pad
        else:
            # Official streaming Base layout: first text token with codec_bos, then remaining
            # text tokens + tts_eos zipped 1-per-audio-frame, then tts_pad.
            first_text = self._text_proj(input_ids[:, 3:4]) + codec_input[:, -1:]
            prefill = torch.cat([talker_prompt, first_text], dim=1)
            trailing = torch.cat([self._text_proj(input_ids[:, 4:-5]), self._tts_eos], dim=1)  # [1, L_tr, H]
            l_tr = int(trailing.shape[1])
            if l_tr >= T:
                text_stream = trailing[:, :T, :]
            else:
                text_stream = torch.cat([trailing, self._tts_pad.expand(-1, T - l_tr, -1)], dim=1)
            audio_steps = frame_audio_emb + text_stream

        full_seq = torch.cat([prefill, audio_steps], dim=1)  # [1, P + T, H]
        return full_seq, int(prefill.shape[1]), n_text_toks

    def score_utterance(
        self,
        audio_path: str,
        text: str,
        lang: str = "en",
        ref_audio_path: str | None = None,
        ref_text: str | None = None,
    ) -> UtteranceNLL:
        torch = self.torch
        F = self.F
        codes, dur_s = self._encode_codes(audio_path)  # [T, 16]
        T = int(codes.shape[0])
        if T == 0:
            raise ValueError(f"Empty audio codes for {audio_path}")
        spk_emb = self._extract_speaker(ref_audio_path or audio_path)

        with torch.inference_mode():
            full_seq, p_len, n_text_toks = self._build_prefill_and_audio_embeds(
                text=text, lang=lang, codes=codes, speaker_embed=spk_emb, ref_text=ref_text
            )
            # 1. Talker backbone pass: [1, P + T, H]
            out = self.talker_model(inputs_embeds=full_seq, use_cache=False)
            h_all = out.last_hidden_state[0]  # [P + T, H]

            # Positions [P-1 .. P+T-2] predict cb0[0 .. T-1]; position [P+T-1] predicts EOS
            h_pred = h_all[p_len - 1 : p_len + T - 1]       # [T, H]
            logits_cb0 = self.codec_head(h_pred).float()     # [T, 3072]
            cb0_frame_nll = F.cross_entropy(logits_cb0, codes[:, 0], reduction="none")  # [T]

            eos_logits = self.codec_head(h_all[p_len + T - 1 : p_len + T]).float()
            eos_target = torch.tensor([int(self.tc["codec_eos_token_id"])], device=self.device, dtype=torch.long)
            eos_nll = float(F.cross_entropy(eos_logits, eos_target).item())

            # 2. Batched 5-layer Code Predictor pass across all T frames simultaneously:
            # Input sequence per frame t (len 16):
            #   pos 0: cp_proj(h_pred[t])
            #   pos 1: cp_proj(talker.codec_embedding(cb0[t]))
            #   pos 2..15: cp_proj(cp.codec_embedding[k-1](cb_k[t])) for k=1..14
            # Causal hidden out at pos k (1..15) through lm_head[k-1] predicts cb_k[t]!
            cp_inputs = [h_pred, self.codec_embedding(codes[:, 0])]
            for k in range(self.num_codebooks - 2):  # k=0..13 -> codes[:, 1..14]
                cp_inputs.append(self.cp_embeddings[k](codes[:, k + 1]))
            cp_seq = torch.stack(cp_inputs, dim=1)           # [T, 16, talker_H]
            cp_seq = self.cp_proj(cp_seq)                    # [T, 16, cp_H]

            # Chunk along T to keep CPU cache / RAM footprint tiny on long utterances
            n_ac = self.num_codebooks - 1
            ac_frame_cb = np.empty((T, n_ac), dtype=np.float32)
            chunk_sz = 128
            for s in range(0, T, chunk_sz):
                e = min(T, s + chunk_sz)
                cp_h = self.cp_model(inputs_embeds=cp_seq[s:e], use_cache=False).last_hidden_state  # [B, 16, cp_H]
                for k in range(n_ac):
                    lg = self.cp_heads[k](cp_h[:, k + 1, :]).float()  # [B, 2048]
                    loss_k = F.cross_entropy(lg, codes[s:e, k + 1], reduction="none")
                    ac_frame_cb[s:e, k] = loss_k.detach().cpu().numpy()

        cb0_np = cb0_frame_nll.detach().cpu().numpy().astype(np.float64)
        ac_frame_mean = ac_frame_cb.mean(axis=1).astype(np.float64)
        per_cb = [round(float(cb0_np.mean()), 5)] + [
            round(float(ac_frame_cb[:, k].mean()), 5) for k in range(n_ac)
        ]
        cb0_mean = float(cb0_np.mean())
        ac_mean = float(ac_frame_cb.mean())
        tot_mean = float((cb0_mean + n_ac * ac_mean) / self.num_codebooks)

        return UtteranceNLL(
            nll_total=round(tot_mean, 5),
            cb0_nll=round(cb0_mean, 5),
            acoustic_nll=round(ac_mean, 5),
            nll_per_cb=per_cb,
            eos_nll=round(eos_nll, 5),
            n_frames=T,
            dur_s=round(dur_s, 3),
            quarter_cb0_nll=_quartile_means(cb0_np),
            quarter_acoustic_nll=_quartile_means(ac_frame_mean),
            text_tokens=n_text_toks,
            prompt_len=p_len,
            cb0_nll_sum=round(float(cb0_np.sum()), 4),
            total_nll_sum=round(float(cb0_np.sum() + ac_frame_cb.astype(np.float64).sum()), 4),
            frame_nll=np.concatenate([cb0_np[:, None].astype(np.float32), ac_frame_cb], axis=1),
        )


# ---------------------------------------------------------------------------
# Zonos3 / Lingua pure-PyTorch teacher-forced NLL backend (CPU or CUDA)
# ---------------------------------------------------------------------------
RELEASE_LM = os.environ.get("ZONOS3_RELEASE_LM", "")
MINISGL_HOME = os.environ.get("ZONOS3_HOME", "")
SPEAKER_REGISTRY = os.environ.get("ZONOS2_SPEAKER_ENCODER_REGISTRY", "")
DUAL_CODEC_PACKAGE = os.environ.get("ZONOS2_DUAL_CODEC_PACKAGE", "")
CODE_CACHE = os.environ.get("ZONOS3_CODE_CACHE") or str(
    REPO / "scripts" / "results_doc" / "_cache" / "zonos3_dual_codes"
)


def _pure_chunk_gated_delta_rule(torch, F, q, k, v, g, beta, chunk_size: int = 64):
    """Exact pure-PyTorch chunked gated delta rule matching fla.ops.gated_delta_rule.naive."""
    # Inputs: q, k, v: [B, T, H, D]; g, beta: [B, T, H] (all float32)
    BT = chunk_size
    scale = float(q.shape[-1]) ** -0.5
    q = q.transpose(1, 2).contiguous().float()
    k = k.transpose(1, 2).contiguous().float()
    v = v.transpose(1, 2).contiguous().float()
    beta = beta.transpose(1, 2).contiguous().float()
    g = g.transpose(1, 2).contiguous().float()

    T = int(q.shape[-2])
    pad_len = (BT - (T % BT)) % BT
    if pad_len > 0:
        q = F.pad(q, (0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, pad_len))
        beta = F.pad(beta, (0, pad_len))
        g = F.pad(g, (0, pad_len))

    b, h, l, d_k = q.shape
    d_v = v.shape[-1]
    n_chunks = l // BT
    q = q * scale
    v = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)

    q = q.view(b, h, n_chunks, BT, d_k)
    k = k.view(b, h, n_chunks, BT, d_k)
    v = v.view(b, h, n_chunks, BT, d_v)
    k_beta = k_beta.view(b, h, n_chunks, BT, d_k)
    decay = g.view(b, h, n_chunks, BT).cumsum(dim=-1)
    decay_exp = decay.exp().unsqueeze(-1)

    triu_diag = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), diagonal=0)
    triu_strict = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), diagonal=1)
    L_mask = (decay.unsqueeze(-1) - decay.unsqueeze(-2)).tril().exp().tril()
    attn = -((k_beta @ k.transpose(-1, -2)) * L_mask).masked_fill(triu_diag, 0.0)
    for i in range(1, BT):
        attn[..., i, :i] = attn[..., i, :i] + (
            attn[..., i, :i].unsqueeze(-1) * attn[..., :i, :i]
        ).sum(dim=-2)
    attn = attn + torch.eye(BT, dtype=torch.float32, device=q.device)
    v_cum = attn @ v
    k_cumdecay = attn @ (k_beta * decay_exp)

    S = torch.zeros((b, h, d_k, d_v), dtype=torch.float32, device=q.device)
    o = torch.empty_like(v_cum)
    for i in range(n_chunks):
        q_i, k_i, v_i = q[:, :, i], k[:, :, i], v_cum[:, :, i]
        a_i = (q_i @ k_i.transpose(-1, -2) * L_mask[:, :, i]).masked_fill(triu_strict, 0.0)
        v_new = v_i - k_cumdecay[:, :, i] @ S
        o_inter = (q_i * decay[:, :, i].exp().unsqueeze(-1)) @ S
        o[:, :, i] = o_inter + a_i @ v_new
        tail_decay = (decay[:, :, i, -1:] - decay[:, :, i]).exp().unsqueeze(-1)
        S = S * decay[:, :, i, -1].exp()[..., None, None] + (k_i * tail_decay).transpose(-1, -2) @ v_new

    o = o.reshape(b, h, l, d_v)[:, :, :T].transpose(1, 2).contiguous()
    return o


def _zonos3_shear(torch, codes, pad_id: int):
    """Delay codebook c by c autoregressive positions (apps.zonos.gom_jabbar._shear)."""
    length, n_cb = int(codes.shape[0]), int(codes.shape[1])
    padded = codes.new_full((length + n_cb - 1, n_cb), pad_id)
    padded[n_cb - 1 :] = codes
    rows = n_cb - 1 + torch.arange(length, device=codes.device).unsqueeze(1) - torch.arange(
        n_cb, device=codes.device
    )
    return padded.gather(0, rows)


def _load_antspeaker_mect(torch, reg_path: str, codec_name: str, device):
    """Load the antspeaker MECT-B2 speaker encoder without importing zonos2's sgl_kernel package."""
    import torchaudio.compliance.kaldi as kaldi

    reg = json.loads(Path(reg_path).read_text(encoding="utf-8"))
    entry = reg.get(codec_name)
    if not isinstance(entry, dict):
        raise KeyError(f"Speaker codec {codec_name!r} not found in {reg_path}")

    minisgl_py = os.path.join(MINISGL_HOME, "python")
    # Register lightweight namespace packages so importing antspeaker does NOT
    # execute zonos2/models/__init__.py (which imports CUDA-only sgl_kernel).
    for pkg_name, rel_parts in (
        ("zonos2", ("zonos2",)),
        ("zonos2.models", ("zonos2", "models")),
        ("zonos2.models.third_party", ("zonos2", "models", "third_party")),
    ):
        if pkg_name not in sys.modules:
            m = types.ModuleType(pkg_name)
            m.__path__ = [os.path.join(minisgl_py, *rel_parts)]
            sys.modules[pkg_name] = m
    import zonos2.models.third_party.antspeaker.models  # noqa: F401
    from zonos2.models.third_party.antspeaker.utils.registry import create_model

    embed_dim = int(entry.get("embed_dim", 192))
    cfg = {
        "type": "VPR",
        "config": {
            "backbone": {
                "type": str(entry.get("backbone_type", "MECT_B2")),
                "config": dict(entry.get("backbone_config") or {}),
            },
            "pooling": {"type": str(entry.get("pooling", "ASTP"))},
            "embed_dim": embed_dim,
        },
    }
    model = create_model(cfg)
    ckpt_path = str(entry["checkpoint"])
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "modules" in state:
        state = state["modules"]["spk_model"]
    # Strip the MECTFbank wrapper's leading `model.` prefix and training-only `bfbank.*` buffers
    cleaned = {}
    for k, v in state.items():
        if k.startswith("bfbank."):
            continue
        cleaned[k[6:] if k.startswith("model.") else k] = v
    model.load_state_dict(cleaned, strict=True)
    model.to(device).eval().requires_grad_(False)

    fb = dict(entry.get("fbank") or {})
    sr_target = int(entry.get("sample_rate", 16000))
    max_s = float(entry.get("max_seconds", 60.0))
    scale = float(fb.get("scale", 32768.0))
    fbank_kw = dict(
        num_mel_bins=int(fb.get("num_mel_bins", 80)),
        frame_length=float(fb.get("frame_length", 25.0)),
        frame_shift=float(fb.get("frame_shift", 10.0)),
        dither=float(fb.get("dither", 0.0)),
        energy_floor=float(fb.get("energy_floor", 0.0)),
        window_type=str(fb.get("window_type", "hamming")),
        sample_frequency=float(sr_target),
    )

    def encode_wav(wav_1d: np.ndarray, sr: int) -> np.ndarray:
        import torchaudio.functional as AF

        w = torch.from_numpy(np.asarray(wav_1d, dtype=np.float32)).unsqueeze(0)
        if int(sr) != sr_target:
            w = AF.resample(w, int(sr), sr_target)
        w = w[..., : int(max_s * sr_target)]
        with torch.inference_mode():
            feats = kaldi.fbank(w * scale, **fbank_kw).unsqueeze(0).transpose(1, 2).to(device=device, dtype=torch.float32)
            emb = model(feats).squeeze(0).float().cpu().numpy()
        return emb.astype(np.float32)

    return encode_wav


def _audio_cache_key(audio_path: str) -> str:
    ap = os.path.abspath(audio_path)
    st = os.stat(ap)
    return hashlib.sha1(f"{ap}|{st.st_mtime_ns}|{st.st_size}".encode("utf-8")).hexdigest()[:24]


class OpusDualCodes:
    """Opus dual-codec (10 x 4096, 15 Hz) encoder of DUAL_CODEC_PACKAGE with a disk cache of codes.

    `encode` returns int64 codes [T, 10] and the file duration in seconds; codes are cached as
    `<code_cache_dir>/<key>.codes.npy` (int16, full length; `max_seconds` truncates the returned view).
    """

    def __init__(self, device: str = "cuda", code_cache_dir: str | None = None):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.cache_dir = Path(code_cache_dir or CODE_CACHE)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: dict[str, tuple[np.ndarray, float]] = {}
        self._codec = None

    def cache_path(self, audio_path: str) -> Path:
        return self.cache_dir / f"{_audio_cache_key(audio_path)}.codes.npy"

    def _ensure_codec(self):
        if self._codec is not None:
            return self._codec
        torch = self.torch
        pkg = Path(DUAL_CODEC_PACKAGE)
        src_dir = str(pkg / "source")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from hybrid10_dual_encoding.model import MossCodec
        from resample_exact import resample_exact
        from s1dac.losses import SemanticTeacher
        from s1dac.same_data.npy_ogg_dataset import Wav2Vec2BertFeaturePreprocessor

        receipt = json.loads((pkg / "checkpoints" / "hybrid_10cb.json").read_text(encoding="utf-8"))
        state = torch.load(receipt["checkpoint"], map_location="cpu", weights_only=True, mmap=True)
        cfg = state["config"]["model"]
        codec = MossCodec(cfg)
        codec.load_state_dict(state["generator"], strict=True, assign=True)
        codec.eval().requires_grad_(False)
        to_internal = codec.to_internal.cpu()
        del codec.decoder, codec.to_external, codec.to_internal
        codec = codec.to(self.device)
        teacher = (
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
        preproc = Wav2Vec2BertFeaturePreprocessor(44100)
        self._codec = (codec, teacher, to_internal, preproc, resample_exact)
        return self._codec

    def encode(self, audio_path: str, max_seconds: float | None = None) -> tuple[np.ndarray, float]:
        import soundfile as sf

        ap = os.path.abspath(audio_path)
        if ap in self._mem:
            codes_np, dur_s = self._mem[ap]
            if max_seconds is not None:
                max_fr = int(math.floor(max_seconds * 44100 / 2940))
                codes_np = codes_np[:max_fr]
            return codes_np, dur_s

        cfile = self.cache_path(ap)
        if cfile.is_file():
            info = sf.info(ap)
            dur_s = float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
            codes_np = np.load(str(cfile)).astype(np.int64)
            self._mem[ap] = (codes_np, dur_s)
            if max_seconds is not None:
                codes_np = codes_np[: int(math.floor(max_seconds * 44100 / 2940))]
            return codes_np, dur_s

        import torch.nn.functional as F
        import torchaudio.functional as AF

        torch = self.torch
        codec, teacher, to_internal, preproc, resample_exact = self._ensure_codec()
        wav, sr = sf.read(ap, dtype="float32", always_2d=True)
        dur_s = float(wav.shape[0]) / float(sr) if sr > 0 else 0.0
        w = torch.from_numpy(wav.T.copy()).mean(dim=0, keepdim=True)  # [1, N]
        if int(sr) != 44100:
            w = AF.resample(w, int(sr), 44100)
        peak = float(w.abs().amax())
        if peak > 1.0:
            w = w / peak

        # Chunk long waveforms (> 20s) with 10s left context to match codec_adapter.py
        chunk_frames = 300  # 20s @ 15Hz
        ctx_frames = 150    # 10s @ 15Hz
        total_frames = (int(w.shape[-1]) + 2939) // 2940
        with torch.inference_mode():
            wave_full = w.unsqueeze(0)  # [1, 1, N]
            internal_full = resample_exact(wave_full, to_internal)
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
                info_dict: dict[str, Any] = {}
                preproc(ext_seg[0].float().cpu(), info_dict)
                feats = info_dict["w2v_bert_input_features"].unsqueeze(0).to(self.device)
                masks = info_dict["w2v_bert_attention_mask"].unsqueeze(0).to(self.device)
                ssl = teacher(feats, masks)
                if self.device.type == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        latent = codec.encoder(int_seg)
                        res = codec.quantize_dual(latent, ssl)
                else:
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        latent = codec.encoder(int_seg)
                    res = codec.quantize_dual(latent.float(), ssl.float())
                seg_codes = res["codes"].transpose(1, 2)[0, ctx_f:].cpu().numpy().astype(np.int16)
                chunks_out.append(seg_codes)
                start_f = seg_end

        codes_i16 = np.concatenate(chunks_out, axis=0)[:total_frames]
        tmp_f = str(cfile) + f".tmp.{os.getpid()}.npy"
        np.save(tmp_f, codes_i16)
        os.replace(tmp_f, str(cfile))
        codes_np = codes_i16.astype(np.int64)
        self._mem[ap] = (codes_np, dur_s)
        if max_seconds is not None:
            codes_np = codes_np[: int(math.floor(max_seconds * 44100 / 2940))]
        return codes_np, dur_s


class LinguaZonosLikelihoodBackend(LikelihoodBackend):
    """Exact pure-PyTorch teacher-forced NLL backend for Zonos3 Mini / R2-GRPO checkpoints.

    Reproduces the training forward pass (Full AttnRes, gdn3_global1 hybrid GDN +
    interleaved-RoPE GQA, quantile-balanced top-2 Latent MoE, 10-codebook sheared
    delay pattern, logit softcap 15.0, valid-class normalizer excluding audio_pad)
    on CPU or CUDA without requiring SonicMoE/sgl_kernel/FLA CUDA kernels.
    """

    name = "lingua_zonos"
    num_codebooks = 10
    frame_rate_hz = 15.0
    codec_name = "opus_dual_15hz_10cb"

    def __init__(
        self,
        model_id: str = "",
        device: str = "cpu",
        dtype: str = "bfloat16",
        threads: int = 16,
        speaker_mode: str = "reference",
        code_cache_dir: str | None = None,
        **_kw,
    ):
        import torch
        import torch.nn.functional as F
        from tokenizers import Tokenizer

        self.torch = torch
        self.F = F
        if device == "cpu" and threads > 0:
            torch.set_num_threads(threads)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float32
        self.speaker_mode = str(speaker_mode or "reference").strip().lower()
        if self.speaker_mode not in {"reference", "embedding", "unconditioned"}:
            raise ValueError(f"Unsupported speaker_mode={speaker_mode!r}; choose reference, embedding, or unconditioned")

        self.model_id = model_id or RELEASE_LM
        mdir = Path(self.model_id)
        if not mdir.is_dir():
            raise FileNotFoundError(f"Zonos3 checkpoint directory not found: {mdir}")
        self.model_dir = mdir

        params_path = mdir / "params.json"
        if not params_path.is_file():
            for cand in (
                mdir.parent / "params.json",
                mdir.parent.parent / "params.json",
                Path(RELEASE_LM) / "params.json",
            ):
                if cand.is_file():
                    params_path = cand
                    break
        params_obj = json.loads(params_path.read_text(encoding="utf-8"))
        mcfg = params_obj["model"] if "model" in params_obj else params_obj
        self.mcfg = mcfg

        self.n_layers = int(mcfg["n_layers"])
        self.dim = int(mcfg["dim"])
        self.head_dim = int(mcfg["head_dim"])
        self.n_heads = int(mcfg["n_heads"])
        self.n_kv_heads = int(mcfg["n_kv_heads"])
        self.norm_eps = float(mcfg.get("norm_eps", 1e-5))
        self.rope_theta = float(mcfg.get("rope_theta", 10000.0))
        self.num_codebooks = int(mcfg["n_codebooks"])
        self.codebook_size = int(mcfg["codebook_size"])
        self.codebook_sizes = [int(x) for x in (mcfg.get("codebook_sizes") or [self.codebook_size] * self.num_codebooks)]
        self.eoa_id = int(mcfg["eoa_id"])
        self.audio_pad_id = int(mcfg["audio_pad_id"])
        self.audio_vocab = self.codebook_size + 2
        self.text_vocab = int(mcfg["text_vocab"])
        self.loss_softcap = float(mcfg.get("loss_softcap", 15.0))
        self.attention_pattern = str(mcfg.get("attention_pattern", "gdn3_global1"))
        self.moe_start_from_layer = int(mcfg.get("moe_start_from_layer", 1))
        self.moe_end_from_layer = int(mcfg.get("moe_end_from_layer", 0))
        self.moe_topk = int(mcfg.get("moe_router_topk", 2))
        self.speaker_codec = str(mcfg.get("speaker_embedding_codec") or "ownmect_s2")
        self.codec_name = str(mcfg.get("audio_codec") or "opus_dual_15hz_10cb")
        self.params_b = 0.886

        # 1. SuperBPE text tokenizer (fallback to release params.json for raw Lingua DCP checkpoints)
        tspec = mcfg.get("text_tokenizer_spec")
        if not tspec:
            rel_p = Path(RELEASE_LM) / "params.json"
            rel_obj = json.loads(rel_p.read_text(encoding="utf-8"))
            rel_mcfg = rel_obj["model"] if "model" in rel_obj else rel_obj
            tspec = rel_mcfg["text_tokenizer_spec"]
            params_path = rel_p
        tpath = Path(tspec["path"])
        if not tpath.is_absolute():
            tpath = params_path.parent / tpath
        if not tpath.is_file() and tspec.get("_original_path"):
            tpath = Path(tspec["_original_path"])
        raw_tok = tpath.read_bytes()
        if tspec.get("sha256") and hashlib.sha256(raw_tok).hexdigest() != tspec["sha256"]:
            raise ValueError(f"SuperBPE tokenizer SHA256 mismatch at {tpath}")
        self.tokenizer = Tokenizer.from_str(raw_tok.decode("utf-8"))
        self.tok_bos = int(tspec.get("bos", 2))
        self.tok_eos = int(tspec.get("eos", 3))
        self.tok_offset = int(tspec.get("offset", 4))

        # 2. Load checkpoint tensors onto target device/dtype (supports converted model.pth OR raw Lingua .distcp)
        pth_file = mdir / "model.pth"
        if pth_file.is_file():
            raw_sd = torch.load(str(pth_file), map_location="cpu", weights_only=True, mmap=True)
            sd = raw_sd["model"] if isinstance(raw_sd, dict) and "model" in raw_sd and isinstance(raw_sd["model"], dict) else raw_sd
        elif (mdir / ".metadata").is_file():
            import torch.distributed.checkpoint as dcp

            reader = dcp.FileSystemReader(str(mdir))
            meta = reader.read_metadata()
            load_dict: dict[str, Any] = {}
            for k, v in meta.state_dict_metadata.items():
                if not k.startswith("model."):
                    continue
                if k.endswith(".router.ent_denom"):
                    continue
                dt = getattr(getattr(v, "properties", None), "dtype", torch.bfloat16)
                load_dict[k] = torch.empty(v.size, dtype=dt)
            dcp.load(load_dict, storage_reader=reader, no_dist=True)
            sd = {}
            for k, v in load_dict.items():
                nk = k[len("model."):]
                if nk.endswith(".experts.w13"):
                    # Lingua training stores interleaved [gate_0, up_0, gate_1, up_1, ...]; split to [gate, up]
                    nk = nk[: -len(".experts.w13")] + ".experts.gate_up_proj"
                    v = torch.cat([v[:, 0::2, :], v[:, 1::2, :]], dim=1).contiguous()
                elif nk.endswith(".experts.w2"):
                    nk = nk[: -len(".experts.w2")] + ".experts.down_proj"
                sd[nk] = v
            raw_sd = None
        else:
            raise FileNotFoundError(f"Expected model.pth or .metadata (DCP) in {mdir}")

        def _t(key: str, keep_fp32: bool = False):
            w = sd[key]
            dt = torch.float32 if keep_fp32 else self.dtype
            return w.to(device=self.device, dtype=dt).contiguous()

        self.embedders = [_t(f"multi_embedder.embedders.{i}.weight") for i in range(self.num_codebooks + 1)]
        self.spk_proj_w = _t("speaker_projection.weight") if "speaker_projection.weight" in sd else None
        self.spk_proj_b = _t("speaker_projection.bias") if "speaker_projection.bias" in sd else None
        self.cond_embs = []
        for i in range(int(mcfg.get("condition_count", 0))):
            k = f"condition_embeddings.{i}.weight"
            if k in sd:
                self.cond_embs.append(_t(k))
        self.attnres_q = _t("block_attnres_queries")
        self.out_norm_w = _t("out_norm.weight")
        self.multi_output_w = _t("multi_output.weight")

        self.layers: list[dict[str, Any]] = []
        for i in range(self.n_layers):
            p = f"layers.{i}"
            is_gdn = self.attention_pattern == "gdn3_global1" and ((i + 1) % 4 != 0)
            is_moe = (
                int(mcfg.get("moe_n_experts", 1)) > 1
                and i >= self.moe_start_from_layer
                and (self.n_layers - i) > self.moe_end_from_layer
            )
            ld: dict[str, Any] = {
                "is_gdn": is_gdn,
                "is_moe": is_moe,
                "attn_norm_w": _t(f"{p}.attention_norm.weight"),
                "ffn_norm_w": _t(f"{p}.ffn_norm.weight"),
            }
            if is_gdn:
                ld["in_proj_w"] = _t(f"{p}.attention.in_proj.weight")
                ld["conv_w"] = _t(f"{p}.attention.conv.weight")
                ld["A_log"] = _t(f"{p}.attention.A_log", keep_fp32=True)
                ld["dt_bias"] = _t(f"{p}.attention.dt_bias", keep_fp32=True)
                ld["out_weight"] = _t(f"{p}.attention.out_weight", keep_fp32=True)
                ld["wo_w"] = _t(f"{p}.attention.wo.weight")
            else:
                ld["wq_w"] = _t(f"{p}.attention.wq.weight")
                wkv = _t(f"{p}.attention.wkv.weight")  # [2, kv_dim, dim]
                ld["wk_w"] = wkv[0].contiguous()
                ld["wv_w"] = wkv[1].contiguous()
                ld["wo_w"] = _t(f"{p}.attention.wo.weight")
                ld["gater_w"] = _t(f"{p}.attention.gater.weight")
                ld["temp"] = _t(f"{p}.attention.temp").abs().contiguous()
            if is_moe:
                ld["router_norm_w"] = _t(f"{p}.feed_forward.router.rmsnorm_eda.weight")
                ld["router_w"] = _t(f"{p}.feed_forward.router.router_linear.weight")
                ld["router_bias"] = _t(f"{p}.feed_forward.router.balancing_biases", keep_fp32=True)
                ld["latent_down_w"] = _t(f"{p}.feed_forward.latent_down.weight")
                ld["latent_up_w"] = _t(f"{p}.feed_forward.latent_up.weight")
                ld["gate_up_proj"] = _t(f"{p}.feed_forward.experts.gate_up_proj")
                ld["down_proj"] = _t(f"{p}.feed_forward.experts.down_proj")
            else:
                win = _t(f"{p}.feed_forward.w_in.weight")  # [2, inter, dim]
                ld["w_up"] = win[0].contiguous()
                ld["w_gate"] = win[1].contiguous()
                ld["w_out"] = _t(f"{p}.feed_forward.w_out.weight")
            self.layers.append(ld)
        del sd, raw_sd

        # Precompute interleaved complex RoPE frequencies (matches RotaryEmbedding training RoPE)
        max_pos = 8192
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        pos_t = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(pos_t, inv_freq)
        self._freqs_cis = torch.polar(torch.ones_like(freqs), freqs).to(self.device)

        # Dual-codec tokens and ownmect_s2 speaker vectors share one disk cache dir
        self._codes = OpusDualCodes(device, code_cache_dir)
        self._spk_mem: dict[str, np.ndarray] = {}
        self._spk_encoder = None

    def meta(self) -> dict[str, Any]:
        m = super().meta()
        m["speaker_mode"] = self.speaker_mode
        return m

    def _extract_speaker_vec(self, audio_path: str) -> np.ndarray:
        import soundfile as sf

        ap = os.path.abspath(audio_path)
        if ap in self._spk_mem:
            return self._spk_mem[ap]
        ckey = _audio_cache_key(ap)
        sfile = self._codes.cache_dir / f"{ckey}.spk_{self.speaker_codec}.npy"
        if sfile.is_file():
            vec = np.load(str(sfile)).astype(np.float32)
            self._spk_mem[ap] = vec
            return vec
        if self._spk_encoder is None:
            reg_path = SPEAKER_REGISTRY
            self._spk_encoder = _load_antspeaker_mect(self.torch, reg_path, self.speaker_codec, self.device)
        wav, sr = sf.read(ap, dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
        vec = self._spk_encoder(mono, int(sr))
        tmp_f = str(sfile) + f".tmp.{os.getpid()}.npy"
        np.save(tmp_f, vec)
        os.replace(tmp_f, str(sfile))
        self._spk_mem[ap] = vec
        return vec

    def _encode_text_ids(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        return [self.tok_bos] + [int(i) + self.tok_offset for i in ids] + [self.tok_eos]

    def _apply_rope_interleaved(self, tensor):
        torch = self.torch
        T = int(tensor.shape[0])
        freqs = self._freqs_cis[:T, None, :]
        pairs = torch.view_as_complex(tensor.float().unflatten(-1, (-1, 2)))
        return torch.view_as_real(pairs * freqs).flatten(-2).to(dtype=tensor.dtype)

    def _forward_gdn(self, x, ld: dict[str, Any]):
        torch = self.torch
        F = self.F
        T = int(x.shape[0])
        mixed = F.linear(x, ld["in_proj_w"])  # [T, 2056]
        qkv, z, a, b = mixed.split([1536, 512, 4, 4], dim=-1)
        # Depthwise causal conv1d (width 4, zero left-pad 3) + SiLU
        qkv_t = qkv.transpose(0, 1).unsqueeze(0)  # [1, 1536, T]
        qkv_c = F.conv1d(F.pad(qkv_t, (3, 0)), ld["conv_w"], groups=1536)[0].transpose(0, 1)
        qkv_c = F.silu(qkv_c)
        q, k, v = [t.view(1, T, 4, 128) for t in qkv_c.split(512, dim=-1)]
        q = q.float() * torch.rsqrt((q.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6)
        k = k.float() * torch.rsqrt((k.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(b.unsqueeze(0).float())
        g = -ld["A_log"].exp() * F.softplus(a.unsqueeze(0).float() + ld["dt_bias"])
        out = _pure_chunk_gated_delta_rule(torch, F, q, k, v.float(), g, beta, chunk_size=64)  # [1, T, 4, 128]
        out = out.reshape(T * 4, 128)
        z_f = z.reshape(T * 4, 128).float()
        out = F.rms_norm(out, (128,), weight=ld["out_weight"], eps=1e-5) * F.silu(z_f)
        return F.linear(out.reshape(T, 512).to(dtype=x.dtype), ld["wo_w"])

    def _forward_attn(self, x, ld: dict[str, Any]):
        torch = self.torch
        F = self.F
        T = int(x.shape[0])
        gate = torch.sigmoid(F.linear(x, ld["gater_w"]))  # [T, 16]
        q = F.linear(x, ld["wq_w"]).view(T, self.n_heads, self.head_dim)
        k = F.linear(x, ld["wk_w"]).view(T, self.n_kv_heads, self.head_dim)
        v = F.linear(x, ld["wv_w"]).view(T, self.n_kv_heads, self.head_dim)
        q = F.rms_norm(q, (self.head_dim,), eps=1e-6) * ld["temp"]
        k = F.rms_norm(k, (self.head_dim,), eps=1e-6)
        q = self._apply_rope_interleaved(q)
        k = self._apply_rope_interleaved(k)
        # GQA causal SDPA
        rep = self.n_heads // self.n_kv_heads
        q_h = q.transpose(0, 1).unsqueeze(0)  # [1, 16, T, 32]
        k_h = k.repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0)
        v_h = v.repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0)
        o = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=True, scale=self.head_dim ** -0.5)
        o = o[0].transpose(0, 1) * gate.unsqueeze(-1)  # [T, 16, 32]
        return F.linear(o.reshape(T, self.n_heads * self.head_dim), ld["wo_w"])

    def _forward_moe(self, x, ld: dict[str, Any]):
        torch = self.torch
        F = self.F
        T = int(x.shape[0])
        h_r = F.rms_norm(x, (self.dim,), weight=ld["router_norm_w"], eps=self.norm_eps)
        r_logits = F.linear(h_r, ld["router_w"])  # [T, 64]
        scores = r_logits.float() - ld["router_bias"]
        _, topk_ids = torch.topk(scores, self.moe_topk + 1, dim=-1)
        topk_ids = topk_ids[:, : self.moe_topk]  # [T, 2]
        sel_logits = torch.gather(r_logits, dim=-1, index=topk_ids).float()
        topk_w = torch.softmax(sel_logits, dim=-1)  # [T, 2]

        routed_in = F.linear(x, ld["latent_down_w"])  # [T, 256]
        acc = torch.zeros((T, routed_in.shape[-1]), dtype=torch.float32, device=x.device)
        flat_e = topk_ids.reshape(-1)
        flat_w = topk_w.reshape(-1)
        flat_t = torch.arange(T, device=x.device).repeat_interleave(self.moe_topk)
        for eid in torch.unique(flat_e).tolist():
            mask = flat_e == eid
            t_idx = flat_t[mask]
            w_idx = flat_w[mask].unsqueeze(-1)
            gu = F.linear(routed_in.index_select(0, t_idx), ld["gate_up_proj"][eid])
            gate, up = gu.chunk(2, dim=-1)
            out_e = F.linear(F.silu(gate) * up, ld["down_proj"][eid]).float()
            acc.index_add_(0, t_idx, out_e * w_idx)
        return F.linear(acc.to(dtype=x.dtype), ld["latent_up_w"])

    def _forward_backbone(self, token_ids, spk_vec=None, cond_start: int = -1):
        torch = self.torch
        F = self.F
        # MultiEmbedding sum over all 11 columns
        x = F.embedding(token_ids[:, 0], self.embedders[0])
        for c in range(1, self.num_codebooks + 1):
            x = x + F.embedding(token_ids[:, c], self.embedders[c])

        # Inject projected speaker embedding at row 0 (embedding mode)
        if spk_vec is not None and self.spk_proj_w is not None:
            sv = torch.from_numpy(spk_vec).to(device=self.device, dtype=self.dtype).unsqueeze(0)
            x[0:1] = F.linear(sv, self.spk_proj_w, self.spk_proj_b)

        # Inject unknown condition bucket rows right before text (cond3 finetunes)
        if cond_start >= 0 and self.cond_embs:
            for ci, ctab in enumerate(self.cond_embs):
                x[cond_start + ci] = ctab[-1]  # last row = unknown bucket

        # Parameter-free emb_norm
        x = F.rms_norm(x, (self.dim,), weight=None, eps=self.norm_eps)

        # Full AttnRes over all 11 layers (zonos2._forward_full_attnres_reference)
        sources = [x]

        def _route(q_vec):
            src = torch.stack(sources, dim=0)  # [S, T, D]
            keys = F.rms_norm(src, (self.dim,), weight=None, eps=self.norm_eps)
            logits = torch.sum(keys * q_vec, dim=-1, dtype=torch.float32)
            weights = torch.softmax(logits, dim=0).to(dtype=src.dtype)
            return torch.sum(src * weights.unsqueeze(-1), dim=0)

        for i, ld in enumerate(self.layers):
            a_in = F.rms_norm(_route(self.attnres_q[2 * i]), (self.dim,), weight=ld["attn_norm_w"], eps=self.norm_eps)
            a_out = self._forward_gdn(a_in, ld) if ld["is_gdn"] else self._forward_attn(a_in, ld)
            sources.append(a_out)

            f_in = F.rms_norm(_route(self.attnres_q[2 * i + 1]), (self.dim,), weight=ld["ffn_norm_w"], eps=self.norm_eps)
            if ld["is_moe"]:
                f_out = self._forward_moe(f_in, ld)
            else:
                f_out = F.linear(F.linear(f_in, ld["w_up"]) * F.silu(F.linear(f_in, ld["w_gate"])), ld["w_out"])
            sources.append(f_out)

        h = F.rms_norm(_route(self.attnres_q[-1]), (self.dim,), weight=self.out_norm_w, eps=self.norm_eps)
        logits = F.linear(h, self.multi_output_w).view(int(h.shape[0]), self.num_codebooks, self.audio_vocab)
        if self.loss_softcap > 0:
            logits = self.loss_softcap * torch.tanh(logits / self.loss_softcap)
        return logits

    def score_utterance(
        self,
        audio_path: str,
        text: str,
        lang: str = "en",
        ref_audio_path: str | None = None,
        ref_text: str | None = None,
    ) -> UtteranceNLL:
        torch = self.torch
        F = self.F
        codes_np, dur_s = self._codes.encode(audio_path)  # [T, 10]
        T = int(codes_np.shape[0])
        if T == 0:
            raise ValueError(f"Empty dual-codec codes for {audio_path}")
        C = self.num_codebooks
        dev = self.device

        # Exact gom_jabbar._encode_example layout for text + target audio + EOA
        text_ids = self._encode_text_ids(text)
        n_text_toks = max(1, len(text_ids) - 2)
        audio_start = len(text_ids)
        base_len = audio_start + T + 1 + C - 1

        audio_cols = torch.full((base_len, C), self.audio_pad_id, dtype=torch.long, device=dev)
        text_col = torch.full((base_len,), self.text_vocab, dtype=torch.long, device=dev)
        text_col[:audio_start] = torch.tensor(text_ids, dtype=torch.long, device=dev)
        codes_t = torch.from_numpy(codes_np).to(device=dev, dtype=torch.long)
        audio_cols[audio_start : audio_start + T] = codes_t
        audio_cols[audio_start + T] = self.eoa_id

        delayed = _zonos3_shear(torch, audio_cols, self.audio_pad_id)
        core_in = torch.cat((delayed[:-1], text_col[:-1, None]), dim=-1)  # [base_len - 1, 11]

        # Prepend condition rows (3 unknown rows)
        n_cond = len(self.cond_embs)
        cond_start = -1
        if n_cond > 0:
            cond_rows = torch.full((n_cond, C + 1), self.audio_pad_id, dtype=torch.long, device=dev)
            cond_rows[:, -1] = self.text_vocab
            core_in = torch.cat((cond_rows, core_in), dim=0)
            cond_start = 0

        # Prepend speaker conditioning:
        # - embedding mode: 1 speaker slot at pos 0 using ownmect_s2(ref_audio or audio)
        # - reference mode: raw sheared reference prefix when a separate ref_audio is given
        #   (on clean sets with no separate prompt clip, run unconditioned to avoid target leakage)
        spk_vec = None
        prefix_len = 0
        if self.speaker_mode == "embedding":
            spk_vec = self._extract_speaker_vec(ref_audio_path or audio_path)
            spk_slot = torch.full((1, C + 1), self.audio_pad_id, dtype=torch.long, device=dev)
            spk_slot[:, -1] = self.text_vocab
            core_in = torch.cat((spk_slot, core_in), dim=0)
            prefix_len = 1
            if cond_start >= 0:
                cond_start += 1
        elif self.speaker_mode == "reference" and ref_audio_path:
            ref_codes_np, _ = self._codes.encode(ref_audio_path, max_seconds=30.0)
            ref_t = torch.from_numpy(ref_codes_np).to(device=dev, dtype=torch.long)
            r_len = int(ref_t.shape[0]) + C - 1
            r_cols = torch.full((r_len, C), self.audio_pad_id, dtype=torch.long, device=dev)
            r_cols[: ref_t.shape[0]] = ref_t
            r_del = _zonos3_shear(torch, r_cols, self.audio_pad_id)
            r_txt = torch.full((r_len, 1), self.text_vocab, dtype=torch.long, device=dev)
            ref_prefix = torch.cat((r_del, r_txt), dim=-1)
            core_in = torch.cat((ref_prefix, core_in), dim=0)
            prefix_len = r_len
            if cond_start >= 0:
                cond_start += r_len

        prompt_len = prefix_len + n_cond + audio_start
        with torch.inference_mode():
            logits = self._forward_backbone(core_in, spk_vec=spk_vec, cond_start=cond_start)
            # Training normalizer: ordinary classes [0..codebook_size-1] + eoa_id (excludes audio_pad_id)
            valid_vocab = self.codebook_size + 1  # 4097 (0..4095 + eoa 4096)
            frame_nll = np.empty((T, C), dtype=np.float32)
            for k in range(C):
                p0 = prompt_len - 1 + k
                lg_k = logits[p0 : p0 + T, k, :valid_vocab].float()
                frame_nll[:, k] = F.cross_entropy(lg_k, codes_t[:, k], reduction="none").cpu().numpy()
            eos_lg = logits[prompt_len - 1 + T : prompt_len + T, 0, :valid_vocab].float()
            eos_tgt = torch.tensor([self.eoa_id], device=dev, dtype=torch.long)
            eos_nll = float(F.cross_entropy(eos_lg, eos_tgt).item())

        return _utterance_from_frames(frame_nll, eos_nll, dur_s, n_text_toks, prompt_len)


class Zonos3LMLikelihoodBackend(LikelihoodBackend):
    """Teacher-forced NLL from a running `scripts/gen/zonos3_nll_server.py` (the ZONOS3-Small engine's LM kernels on
    a zonos3-large checkpoint's zonos3 artifact, one GPU, chat format v1 TTS draw with a refcomp reference prefix). The
    opus-dual codes are encoded here (shared code cache) and sent inline; the server returns the per-frame,
    per-codebook NLL."""

    name = "zonos3_lm"
    num_codebooks = 10
    frame_rate_hz = 15.0
    params_b = 61.378
    codec_name = "opus_dual_3n_600k_sched600k_r4096_step600000"

    def __init__(
        self,
        model_id: str = "",
        server: str = "",
        device: str = "cuda",
        speaker_mode: str = "reference",
        code_cache_dir: str | None = None,
        **_kw,
    ):
        self.server = (server or os.environ.get("ZONOS3_NLL_SERVER", "")).rstrip("/")
        if not self.server:
            raise ValueError("zonos3_lm needs --server URL (or ZONOS3_NLL_SERVER)")
        if speaker_mode != "reference":
            raise ValueError(f"zonos3_lm supports speaker_mode=reference only, got {speaker_mode!r}")
        self.model_id = model_id
        self.speaker_mode = speaker_mode
        self._codes = OpusDualCodes(device, code_cache_dir)
        self._server_meta = self._call("/meta", None)

    def _call(self, path: str, payload: dict | None) -> dict:
        import urllib.request

        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.server + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read())

    def meta(self) -> dict[str, Any]:
        m = super().meta()
        m["speaker_mode"] = self.speaker_mode
        for key in ("step", "runtime", "ptq"):
            m[key] = self._server_meta.get(key)
        return m

    def score_utterance(
        self,
        audio_path: str,
        text: str,
        lang: str = "en",
        ref_audio_path: str | None = None,
        ref_text: str | None = None,
    ) -> UtteranceNLL:
        codes_np, dur_s = self._codes.encode(audio_path)
        if len(codes_np) == 0:
            raise ValueError(f"Empty dual-codec codes for {audio_path}")
        ref = None
        if ref_audio_path:
            ref_np, _ = self._codes.encode(ref_audio_path, max_seconds=30.0)
            ref = ref_np.tolist()
        out = self._call("/nll", {"text": text, "target": codes_np.tolist(), "ref": ref})
        frame_nll = np.asarray(out["frame_nll"], dtype=np.float32)
        return _utterance_from_frames(frame_nll, float(out["eos_nll"]), dur_s, int(out["text_tokens"]),
                                      int(out["prompt_len"]))


def make_likelihood_backend(backend: str, **kwargs) -> LikelihoodBackend:
    key = backend.lower()
    if key == "mock":
        return MockLikelihoodBackend(**kwargs)
    if key == "hf_qwen3_tts":
        return HFQwen3TTSLikelihoodBackend(**kwargs)
    if key == "lingua_zonos":
        return LinguaZonosLikelihoodBackend(**kwargs)
    if key == "zonos3_lm":
        return Zonos3LMLikelihoodBackend(**kwargs)
    raise ValueError(
        f"Unknown likelihood backend {backend!r}; choose from: hf_qwen3_tts, lingua_zonos, mock, zonos3_lm"
    )
