"""Recognizer, G2P and canonical-sequence plumbing shared by every pronunciation scorer.

PhoneticXeus (CTC over 428 IPA symbols) is the single recognizer. Canonical phone
sequences come from a word G2P (CharsiuG2P) or a sense IPA string (heteronyms).
Mandarin is tokenised one Han character per word; tone letters are not in the
recognizer's vocabulary and drop out.
`PronScorer` bundles the pieces: sequence likelihood, GOP-SF-PC per-phone scores
and the contrastive sense decision.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
VENDOR_PXEUS = REPO / "vendor" / "phoneticxeus"
VENDOR_G2P = REPO / "vendor" / "charsiu_g2p"
SR = 16000
FRAME_S = 0.02
N_SPECIAL = 4
PRIOR_FLOOR = 1e-4
#: CharsiuG2P language code per eval language.
G2P_CODE = {"en": "eng-us", "zh": "zho-s"}


def _recognizer_id() -> str:
    m = json.loads((REPO / "assets" / "manifest" / "core.json").read_text())
    return "changelinglab/PhoneticXeus@" + m["entries"]["phoneticxeus"]["revision"][:7]


RECOGNIZER_ID = _recognizer_id()

# --------------------------------------------------------------------------- IPA

# WHD writes a few phones as ligatures / r-coloured vowels the model spells out.
NORM = {"ʤ": "d͡ʒ", "ʧ": "t͡ʃ", "ɚ": "ə˞", "ɝ": "ɜ˞"}


def normalize_ipa(s: str) -> str:
    s = "".join(c for c in s if c not in "ˈˌ'0123456789ː")
    for a, b in NORM.items():
        s = s.replace(a, b)
    return s


class IpaTokenizer:
    """Longest-match IPA string -> PhoneticXeus ids; unknown characters are skipped."""

    def __init__(self, vocab: dict):
        self.vocab = vocab
        self.inv = {v: k for k, v in vocab.items()}
        self._syms = sorted((s for s in vocab if not s.startswith("<")), key=len, reverse=True)

    def __call__(self, ipa: str) -> list[int]:
        s = normalize_ipa(ipa)
        out, i = [], 0
        while i < len(s):
            for t in self._syms:
                if s.startswith(t, i):
                    out.append(self.vocab[t])
                    i += len(t)
                    break
            else:
                i += 1
        return out


def load_vocab() -> dict:
    return json.loads((VENDOR_PXEUS / "ipa_vocab.json").read_text(encoding="utf-8"))


def load_phoneticxeus(device: str = "cuda"):
    """PhoneticXeus's custom class predates `all_tied_weights_keys`.

    The shim is installed only for this load and removed immediately: left on
    `nn.Module` it shadows the real property on classes that set it (T5 does).
    """
    import torch.nn as nn
    from transformers import AutoModel
    nn.Module.all_tied_weights_keys = property(lambda self: {})
    try:
        return AutoModel.from_pretrained(str(VENDOR_PXEUS), trust_remote_code=True).to(device).eval()
    finally:
        del nn.Module.all_tied_weights_keys


def load_audio_16k(src):
    """Mono 16 kHz float32 tensor from a path or encoded bytes."""
    import soundfile as sf
    import torch
    import torchaudio
    try:
        data, sr = sf.read(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(src),
                           dtype="float32", always_2d=True)
        w = torch.from_numpy(np.ascontiguousarray(data.mean(axis=1)))
    except Exception:
        w, sr = torchaudio.load(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(src))
        w = w.mean(0)
    if sr != SR:
        w = torchaudio.functional.resample(w, sr, SR)
    return w


def posteriors(model, wav, device: str | None = None):
    """(z, lp): logits and log-softmax, both (T, K) float64 on the model's device."""
    import torch
    device = device or next(model.parameters()).device
    with torch.no_grad():
        z = model(wav.unsqueeze(0).to(device)).logits[0].double()
    return z, torch.log_softmax(z, dim=-1)


def _byt5_tokenizer():
    """ByT5Tokenizer with its added-token tables computed once. transformers 5 rebuilds `added_tokens_encoder` (a
    sorted dict) and `all_special_ids` for every token it encodes or decodes: 40% of CharsiuG2P's time."""
    import functools
    from transformers import ByT5Tokenizer

    class _ByT5(ByT5Tokenizer):
        added_tokens_encoder = functools.cached_property(ByT5Tokenizer.added_tokens_encoder.fget)
        all_special_ids = functools.cached_property(ByT5Tokenizer.all_special_ids.fget)

    tok = _ByT5()
    tok.__dict__.pop("added_tokens_encoder", None)  # a table cached while __init__ was still adding tokens
    tok.__dict__.pop("all_special_ids", None)
    return tok


class CharsiuG2P:
    """CharsiuG2P (ByT5) word -> IPA, cached by (code, word)."""

    def __init__(self, device: str = "cuda"):
        from transformers import T5ForConditionalGeneration
        self.device = device
        self.tok = _byt5_tokenizer()
        self.model = T5ForConditionalGeneration.from_pretrained(str(VENDOR_G2P)).to(device).eval()
        self.cache: dict[tuple[str, str], str] = {}

    def __call__(self, words: list[str], code: str) -> list[str]:
        import torch
        todo = [w for w in dict.fromkeys(words) if (code, w) not in self.cache]
        for k in range(0, len(todo), 64):
            chunk = todo[k:k + 64]
            b = self.tok([f"<{code}>: {w}" for w in chunk], return_tensors="pt",
                         padding=True).to(self.device)
            with torch.no_grad():
                o = self.model.generate(**b, num_beams=1, max_length=48)
            for w, ids in zip(chunk, o):
                self.cache[(code, w)] = self.tok.decode(ids, skip_special_tokens=True)
        return [self.cache[(code, w)] for w in words]


ARPA_IPA = {
    "AA": "ɑ", "AE": "æ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ", "EY": "eɪ", "IH": "ɪ",
    "IY": "i", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "u",
    "B": "b", "CH": "t͡ʃ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "d͡ʒ",
    "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ",
    "T": "t", "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}
_ARPA_VOWELS = {"AA", "AE", "AO", "AW", "AY", "EH", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
                "AH", "ER"}


def arpa_word_to_ipa(phones: list[str]) -> list[str]:
    """ARPAbet phones of one word -> IPA strings (one per phone; diphthongs are 2 symbols)."""
    base = [re.sub(r"[_\d].*", "", p) for p in phones]
    one_vowel = sum(1 for p in base if p in _ARPA_VOWELS) == 1
    out = []
    for p in base:
        if p == "AH":
            out.append("ʌ" if one_vowel else "ə")
        elif p == "ER":
            out.append("ɜ˞" if one_vowel else "ə˞")
        else:
            out.append(ARPA_IPA.get(p, ""))
    return out


MISAKI_IPA = {"A": "eɪ", "I": "aɪ", "O": "oʊ", "W": "aʊ", "Y": "ɔɪ", "ʤ": "d͡ʒ", "ʧ": "t͡ʃ",
              "ᵊ": "ə", "ᵻ": "ɨ"}
_MISAKI_DROP = set("ˈˌ ;:,.!?—…\"“”()↓→↗↘-'")


def misaki_to_ipa(ps: str) -> str:
    return "".join(MISAKI_IPA.get(c, c) for c in ps if c not in _MISAKI_DROP)


WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|\S*\d\S*")
#: Mandarin: one word per Han character (CharsiuG2P reads characters; a span is one character). Text has no spaces, so
#: a digit run stops at the next Han character (`\S*\d\S*` would swallow the rest of the sentence into one wildcard).
WORD_RE_ZH = re.compile(r"[\u3400-\u9fff]|[^\W\d_\u3400-\u9fff]+(?:['’][^\W\d_\u3400-\u9fff]+)*"
                        r"|[^\s\u3400-\u9fff]*\d[^\s\u3400-\u9fff]*")


# --------------------------------------------------------------------- canonical

@dataclass
class Canonical:
    labels: list[int]
    wild: list[bool]                  # N+1 junction flags
    word_of: list[int]                # word index of each label
    span_idx: list[int] | None        # label indices belonging to the target span
    words: list[tuple[str, int, int]] = field(default_factory=list)   # (text, start, end)
    word_ranges: list[tuple[int, int]] = field(default_factory=list)  # label [a,b) per word


def build_canonical(text: str, g2p, code: str, tok: IpaTokenizer, span=None, span_ipa=None,
                    word_re=WORD_RE) -> Canonical:
    """Sentence -> label ids with wildcard junctions where a word cannot be phonemised.

    A word containing a digit, or whose G2P output is empty, makes the junction at
    its position a wildcard. `span=(char_start, char_end)` marks the target words;
    with `span_ipa` every word overlapping the span is replaced by one pseudo-word (the sense's IPA).
    """
    ms = [(m.group(0), m.start(), m.end()) for m in word_re.finditer(text)]
    labels: list[int] = []
    wild = [False]
    word_of: list[int] = []
    words: list[tuple[str, int, int]] = []
    ranges: list[tuple[int, int]] = []
    span_idx: list[int] | None = None
    in_span = [False] * len(ms)
    if span is not None:
        in_span = [s < span[1] and e > span[0] for _, s, e in ms]
    todo = [w.lower() for (w, _, _), sp in zip(ms, in_span)
            if not (sp and span_ipa is not None) and not re.search(r"\d", w)]
    ipas = dict(zip(todo, g2p(todo, code))) if todo else {}
    placed_span = False
    for (w, s, e), sp in zip(ms, in_span):
        if sp and span_ipa is not None:
            if placed_span:
                continue
            placed_span = True
            ids = tok(span_ipa)
            wi = len(words)
            sw = [m for m, q in zip(ms, in_span) if q]
            words.append((text[sw[0][1]:sw[-1][2]], sw[0][1], sw[-1][2]))
        else:
            ids = [] if re.search(r"\d", w) else tok(ipas.get(w.lower(), ""))
            wi = len(words)
            words.append((w, s, e))
        a = len(labels)
        if not ids:
            wild[-1] = True
            ranges.append((a, a))
        else:
            for i in ids:
                labels.append(i)
                word_of.append(wi)
                wild.append(False)
            ranges.append((a, len(labels)))
        if sp:
            idx = list(range(a, len(labels)))
            span_idx = (span_idx or []) + idx
    return Canonical(labels, wild, word_of, span_idx, words, ranges)


#: Frames of padding on a word's outer side when no neighbouring word bounds it (first / last word of a clip):
#: the span stops this far past the word's own label frames instead of running on to the clip edge, so leading
#: and trailing silence stays out of the word (utils/pron_span.py uses the same rule).
EDGE_PAD_FRAMES = 2
#: `#CONFIG` tag of the span rule (scripts/score/score_gop.py): leaves cut with the clip-edge rule are stale.
SPAN_TAG = "span=bounded"


def word_span_seconds(spans, canon: Canonical, label_idx, duration: float, T: int):
    """(t0, t1) seconds of the word owning `label_idx` (contiguous label indices).

    From the first label frame of its first token to the last label frame of its
    last token; each edge then moves to the midpoint of the gap to the neighbouring
    word's label frames or, with no neighbour on that side, `EDGE_PAD_FRAMES` past
    the word's own label frames (never past the clip edge). Before 2026-12-07 a
    first / last word ran on to the clip edge and took in the silence there.
    """
    fp = duration / T
    a, b = label_idx[0], label_idx[-1]
    f0, f1 = spans[a][0], spans[b][1]
    if f0 < 0:
        return None
    left = (spans[a - 1][1] + 1 + f0) / 2 if a > 0 and spans[a - 1][0] >= 0 else max(0, f0 - EDGE_PAD_FRAMES)
    right = ((f1 + 1 + spans[b + 1][0]) / 2 if b + 1 < len(spans) and spans[b + 1][0] >= 0
             else min(T, f1 + 1 + EDGE_PAD_FRAMES))
    return max(0.0, left * fp), min(duration, right * fp)


# ------------------------------------------------------------------ calibration

class Calibration:
    """Native-speech phone score quantiles (assets/gop/calibration_<lang>.json)."""

    MIN_TOKEN_N = 50

    def __init__(self, path):
        raw = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.data = json.loads(raw)
        self.prior: dict[str, float] = self.data["prior"]
        self._grid = np.linspace(0.0, 1.0, 101)

    def inventory(self, min_prior: float = PRIOR_FLOOR) -> set[str]:
        return {t for t, p in self.prior.items() if p >= min_prior}

    def percentile(self, key: str, tok: str, raw: float) -> float:
        cfg = self.data["configs"][key]
        ent = cfg["per_token"].get(tok)
        q = ent["q"] if ent and ent["n"] >= self.MIN_TOKEN_N else cfg["pooled"]
        if not np.isfinite(raw):
            return 0.0
        return float(np.interp(raw, q, self._grid))

    def word_flag_k(self, key: str, n: int) -> int:
        k = self.data["configs"][key]["word_flag_k"]
        return int(k["12+" if n >= 12 else str(n)])


def calib_key(lam: float, norm: bool, restricted: bool = True) -> str:
    return f"lam{lam:.2f}_norm{int(norm)}" + ("" if restricted else "_fullv")


def sense_from_scores(scores: dict, pmr=None, gate: bool = True) -> str:
    """The forced-choice answer from the candidates' sentence log-likelihoods (`{wordid: score}`, in
    candidate order): the best reading; `tie` on a 6-decimal tie; `neither` when the best cannot be
    aligned, or, with `gate`, when at least half of its span's phones are flagged (`pmr >= 0.5`)."""
    ids = list(scores)
    vals = [scores[k] for k in ids]
    order = sorted(range(len(vals)), key=lambda i: -vals[i])
    top = order[0]
    if not np.isfinite(vals[top]):
        return "neither"
    if len(order) > 1 and round(vals[order[0]], 6) == round(vals[order[1]], 6):
        return "tie"
    if gate and pmr is not None and pmr >= 0.5:
        return "neither"
    return ids[top]


class PronScorer:
    """GOP-SF-PC and contrastive readings on PhoneticXeus posteriors."""

    def __init__(self, config_path=None, device: str = "cuda", lam: float | None = None,
                 model=None, g2p=None, lang: str = "en"):
        self.device = device
        self.lang = lang
        self.code = G2P_CODE[lang]
        self.word_re = WORD_RE_ZH if lang == "zh" else WORD_RE
        self.vocab = load_vocab()
        self.tok = IpaTokenizer(self.vocab)
        self.K = len(self.vocab)
        self.model = model if model is not None else load_phoneticxeus(device)
        if g2p is None:
            g2p = CharsiuG2P(device)
        self.g2p = g2p
        self.config = None
        self.calib: Calibration | None = None
        self.lam = 0.0
        self.norm = False
        self.flag_pct = 0.01
        self.prior_vec = np.full(self.K, 1.0 / self.K)
        self.inv_ids: list[int] = list(range(N_SPECIAL, self.K))
        if config_path is not None:
            self.config = json.loads(Path(config_path).read_text())
            cpath = Path(self.config["calibration"])
            self.calib = Calibration(cpath if cpath.is_absolute() else REPO / cpath)
            self.lam = float(self.config["lambda"]) if lam is None else float(lam)
            self.norm = bool(self.config["norm"])
            self.flag_pct = float(self.config.get("flag_percentile", 0.01))
            self.prior_vec = np.array([self.calib.prior.get(self.tok.inv[k], 0.0)
                                       for k in range(self.K)], dtype=np.float64)
            minp = float(self.config.get("inventory_min_prior", PRIOR_FLOOR))
            inv = self.calib.inventory(minp)
            self.inv_ids = [k for k in range(N_SPECIAL, self.K) if self.tok.inv[k] in inv]
        elif lam is not None:
            self.lam = float(lam)

    # ---- low level -------------------------------------------------------
    def posteriors(self, wav):
        return posteriors(self.model, wav, self.device)

    def emissions(self, lp, lam=None):
        from utils.ctc_gop import emissions
        lam = self.lam if lam is None else lam
        return emissions(lp, self.prior_vec if lam else None, lam)

    def canonical(self, text, span=None, span_ipa=None):
        return build_canonical(text, self.g2p, self.code, self.tok, span, span_ipa, self.word_re)

    def seq_score(self, lp, canon: Canonical, lam=None) -> float:
        from utils.ctc_gop import sequence_logp
        if not canon.labels:
            return float("-inf")
        return sequence_logp(self.emissions(lp, lam), canon.labels, canon.wild)

    # ---- GOP-SF-PC ---------------------------------------------------------
    def phone_scores(self, lp, canon: Canonical, *, lam=None, norm=None, restricted=True) -> dict:
        from utils.ctc_gop import gop_sf_sd
        lam = self.lam if lam is None else lam
        norm = self.norm if norm is None else norm
        E = self.emissions(lp, lam)
        res = gop_sf_sd(E, canon.labels, canon.wild, competitors=self.inv_ids if restricted else None)
        raw = res.gop_sd_norm if norm else res.gop_sd
        toks = [self.tok.inv[k] for k in canon.labels]
        key = calib_key(lam, norm, restricted)
        if self.calib is not None:
            pct = np.array([self.calib.percentile(key, t, r) for t, r in zip(toks, raw)])
            flags = pct < self.flag_pct
        else:
            pct, flags = None, None
        return {"raw": raw, "pct": pct, "flags": flags, "logp": res.logp, "tokens": toks,
                "pp_af": res.pp_af, "key": key, "gop_sd": res.gop_sd, "occ": res.occ}

    def span_flag(self, scores: dict, canon: Canonical, *, key=None):
        """(k, n, flagged) over the span tokens at the human 5% word false-flag rate."""
        if scores["flags"] is None or not canon.span_idx:
            return 0, len(canon.span_idx or []), None
        idx = canon.span_idx
        k = int(np.sum(scores["flags"][idx]))
        n = len(idx)
        return k, n, bool(k >= self.calib.word_flag_k(key or scores["key"], n))

    # ---- contrastive readings ---------------------------------------------
    def decide_sense(self, lp, text, span, candidates, gold=None, gate: bool = True, phone: bool = True) -> dict:
        """Forced choice between candidate readings of one span, with a GOP 'neither' gate.

        `gate=False` drops the gate: `span_pmr` is still reported as evidence, but the answer is the
        better-fitting reading. A span that cannot be aligned is `neither` either way. `phone=False` skips the
        winner's GOP phone scores (`phone`, `span_pmr`, so the gate) for a caller that reads only `winner`/`canon`."""
        canons = [self.canonical(text, span, c["ipa"]) for c in candidates]
        scores = [self.seq_score(lp, c) for c in canons]
        ids = [c["wordid"] for c in candidates]
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        top = order[0]
        if gold in ids:
            g = ids.index(gold)
            others = [scores[i] for i in range(len(scores)) if i != g]
            margin = scores[g] - max(others) if others else float("nan")
        else:
            margin = scores[order[0]] - scores[order[1]] if len(order) > 1 else float("nan")
        winner = canons[top]
        pmr, neither, ps = None, False, None
        if phone and self.calib is not None and np.isfinite(scores[top]) and winner.span_idx:
            ps = self.phone_scores(lp, winner)
            pmr = float(np.mean(ps["flags"][winner.span_idx]))
            neither = gate and pmr >= 0.5
        pred = sense_from_scores(dict(zip(ids, scores)), pmr, gate)
        if not np.isfinite(scores[top]):
            neither = True
        return {"pred": pred, "winner": ids[top], "scores": dict(zip(ids, scores)),
                "margin": margin, "span_pmr": pmr, "neither": neither, "canon": winner,
                "phone": ps}
