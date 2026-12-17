"""Training-free acoustic word embeddings (AWE) and exemplar centroids for EXC.

An AWE is the K-chunk mean-pooled, per-clip mean/variance-normalised SSL (or ASR
encoder) hidden state over a word span, L2-normalised (Sanabria et al. 2022 recipe,
mid layers). A class centroid is the Weiszfeld geometric median of its exemplars,
robust to label noise. Typicality is calibrated leave-one-speaker-out: a new word
is "as typical as" the share of human exemplars whose own distance to the centroid
of everyone *else's* recordings is at least as large.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

FRAME_S = 0.02
MAX_CLIP_S = 30.0
WHISPER_REV = "06f233fe06e710322aca913c1bc4249a0d71fce1"
HUBERT_DIR = Path(__file__).resolve().parent.parent / "vendor" / "hubert_large_ll60k"
#: HuBERT-family encoders: English-only HuBERT-large (LibriLight) and multilingual mHuBERT-147 (base, 147 languages).
HUBERT_DIRS = {"hubert_large": HUBERT_DIR,
               "mhubert_147": Path(__file__).resolve().parent.parent / "vendor" / "mhubert_147"}
MIN_EXEMPLARS, MIN_SPEAKERS = 8, 4


class AweEncoder:
    """`.frames(wav16k, center)` -> ({layer: (T, D) CMVN'd frames}, offset_frames)."""

    def __init__(self, name: str, layers: list[int], device: str = "cuda"):
        import torch
        self.name, self.layers, self.device = name, sorted(set(layers)), device
        if name in HUBERT_DIRS:
            from transformers import HubertModel, Wav2Vec2FeatureExtractor
            self.fe = Wav2Vec2FeatureExtractor.from_pretrained(str(HUBERT_DIRS[name]))
            self.model = HubertModel.from_pretrained(str(HUBERT_DIRS[name])).to(device).eval()
        elif name == "whisper_large_v3":
            from transformers import WhisperFeatureExtractor, WhisperModel
            self.fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-large-v3",
                                                              revision=WHISPER_REV)
            self.model = WhisperModel.from_pretrained("openai/whisper-large-v3", revision=WHISPER_REV,
                                                      torch_dtype=torch.float16).encoder.to(device).eval()
        else:
            raise ValueError(name)

    def frames(self, wav, center: float | None = None):
        import torch
        n = wav.shape[0]
        off = 0
        if n > MAX_CLIP_S * 16000:
            c = int((center if center is not None else n / 32000) * 16000)
            a = max(0, min(n - int(MAX_CLIP_S * 16000), c - int(MAX_CLIP_S * 8000)))
            off = a // 320
            wav = wav[a:a + int(MAX_CLIP_S * 16000)]
        dur = wav.shape[0] / 16000
        x = wav.cpu().numpy()
        with torch.no_grad():
            if self.name in HUBERT_DIRS:
                inp = self.fe(x, sampling_rate=16000, return_tensors="pt")["input_values"].to(self.device)
                hs = self.model(inp, output_hidden_states=True).hidden_states
            else:
                inp = self.fe(x, sampling_rate=16000, return_tensors="pt").input_features
                hs = self.model(inp.to(self.device, torch.float16), output_hidden_states=True).hidden_states
        keep = math.ceil(dur / FRAME_S)
        out = {}
        for l in self.layers:
            h = hs[l][0].float()
            h = h[:keep] if self.name == "whisper_large_v3" else h
            out[l] = ((h - h.mean(0, keepdim=True)) / (h.std(0, keepdim=True) + 1e-5)).cpu().numpy()
        return out, off


def awe(frames: np.ndarray, t0: float, t1: float, K: int = 4, offset: int = 0) -> np.ndarray:
    """(K*D,) float32 unit vector for the span [t0, t1] seconds."""
    a = max(0, int(math.floor(t0 / FRAME_S)) - offset)
    b = min(len(frames), int(math.ceil(t1 / FRAME_S)) - offset)
    b = max(b, a + 1)
    seg = frames[a:b]
    if len(seg) == 0:
        seg = frames[-1:]
    n = len(seg)
    if n < K:
        seg = seg[np.floor(np.arange(K) * n / K).astype(int)]
        chunks = [seg[i:i + 1] for i in range(K)]
    else:
        chunks = np.array_split(seg, K)
    v = np.concatenate([c.mean(0) for c in chunks]).astype(np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def geometric_median(X: np.ndarray, iters: int = 100, tol: float = 1e-6) -> np.ndarray:
    """Weiszfeld from the mean; weights 1/max(dist, 1e-8); result re-normalised to unit length."""
    X = np.asarray(X, dtype=np.float64)
    y = X.mean(0)
    for _ in range(iters):
        d = np.maximum(np.linalg.norm(X - y, axis=1), 1e-8)
        w = 1.0 / d
        y_new = (X * w[:, None]).sum(0) / w.sum()
        shift = float(np.linalg.norm(y_new - y))
        y = y_new
        if shift < tol:
            break
    return (y / max(float(np.linalg.norm(y)), 1e-12)).astype(np.float32)


def _cos_dist(x, y):
    return 1.0 - float(np.dot(x, y) / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-12))


def build_bank(awes: np.ndarray, classes: list[str], speakers: list[str]) -> dict:
    """Per-class centroid and leave-one-speaker-out distance table D_c.

    `awes` (n, d) unit vectors; `classes[i]`, `speakers[i]` label row i. For each
    exemplar e, D_c[e] = 1 - cos(e, GM(class minus *every* exemplar of e's speaker)).
    """
    classes = np.asarray(classes)
    speakers = np.asarray(speakers)
    out = {}
    for c in dict.fromkeys(classes.tolist()):
        idx = np.flatnonzero(classes == c)
        X = awes[idx].astype(np.float32)
        spk = speakers[idx]
        gm = geometric_median(X)
        D = np.full(len(idx), np.nan, dtype=np.float32)
        for s in np.unique(spk):
            m = spk == s
            rest = X[~m]
            if len(rest) == 0:
                continue
            g = geometric_median(rest)
            for i in np.flatnonzero(m):
                D[i] = _cos_dist(X[i], g)
        n_spk = int(len(np.unique(spk)))
        out[c] = {"gm": gm, "D": D[np.isfinite(D)], "n": int(len(idx)), "n_speakers": n_spk,
                  "usable": bool(len(idx) >= MIN_EXEMPLARS and n_spk >= MIN_SPEAKERS)}
    return out


def wccn_directions(awes: np.ndarray, classes: list[str], alpha: float) -> dict:
    """Per-class direction w_c for the whitened-centroid decision: class -> (d,) float32.

    The rows are whitened by their pooled within-class covariance S (each class centred on its own mean),
    shrunk towards a sphere: with S = V diag(lam) V^T, T = V diag(((1 - alpha) lam + alpha mean(lam))^-1/2).
    A reading is scored by the cosine between the whitened word, x^T T, and its class's mean whitened unit
    vector m_c. Between the readings of one word the norm of x^T T is a common factor, so the better reading
    is argmax_c x . w_c with w_c = T m_c; only those vectors are kept (T is d x d)."""
    X = np.asarray(awes, np.float64)
    cls = np.asarray(classes)
    T = wccn_transform(X, cls, alpha)
    Z = X @ T
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    out = {}
    for c in dict.fromkeys(cls.tolist()):
        m = Z[cls == c].sum(0)
        out[c] = (T @ (m / np.linalg.norm(m))).astype(np.float32)
    return out


def wccn_transform(awes: np.ndarray, classes, alpha: float) -> np.ndarray:
    """The whitening T (d x d, float64) of `wccn_directions`: x^T T has the pooled within-class covariance of the
    rows, shrunk by `alpha` towards a sphere, as its identity."""
    X = np.asarray(awes, np.float64)
    cls = np.asarray(classes)
    Xc = X.copy()
    names = list(dict.fromkeys(cls.tolist()))
    for c in names:
        m = cls == c
        Xc[m] -= Xc[m].mean(0)
    lam, V = np.linalg.eigh((Xc.T @ Xc) / max(len(X) - len(names), 1))
    lam = np.clip(lam, 0, None)
    return V / np.sqrt((1 - alpha) * lam + alpha * float(lam.mean()))


def typicality(D: np.ndarray, gm: np.ndarray, x: np.ndarray) -> float:
    """(#{d in D: d >= dist(x, gm)} + 1) / (|D| + 1): 1 = as typical as the best human."""
    d = _cos_dist(x, gm)
    return float((np.sum(D >= d) + 1) / (len(D) + 1))


class ExemplarBank:
    """Centroids + calibration tables from `build_bank`, stored as npz (+ JSON meta)."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.classes = self.meta["classes"]
        self._i = {c: i for i, c in enumerate(self.classes)}
        self.gm = z["gm"].astype(np.float32)
        self.D_flat = z["D"].astype(np.float32)
        self.D_off = z["D_off"]
        self.w = z["w"].astype(np.float32) if "w" in z.files else None      # `wccn_directions`, row per class
        import hashlib
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def info(self, cls: str) -> dict:
        return self.meta["info"][cls]

    def usable(self, cls: str) -> bool:
        return cls in self._i and bool(self.meta["info"][cls]["usable"])

    def D(self, cls: str) -> np.ndarray:
        i = self._i[cls]
        return self.D_flat[self.D_off[i]:self.D_off[i + 1]]

    def typ(self, cls: str, x: np.ndarray) -> float:
        return typicality(self.D(cls), self.gm[self._i[cls]], x)

    def wscore(self, cls: str, x: np.ndarray) -> float:
        """x . w_c (`wccn_directions`): comparable between the readings of one word in one clip, not across clips."""
        return float(np.dot(np.asarray(x, np.float32), self.w[self._i[cls]]))


def save_bank(path, bank: dict, extra_meta: dict | None = None, wccn: dict | None = None, wccn_alpha: float | None = None):
    """`wccn` (class -> direction, from `wccn_directions` with `wccn_alpha`) adds the whitened-centroid decision."""
    classes = sorted(bank)
    gm = np.stack([bank[c]["gm"] for c in classes]).astype(np.float16)
    Ds = [bank[c]["D"] for c in classes]
    off = np.concatenate([[0], np.cumsum([len(d) for d in Ds])]).astype(np.int64)
    meta = {"classes": classes,
            "info": {c: {k: bank[c][k] for k in ("n", "n_speakers", "usable")} | (bank[c].get("extra") or {})
                     for c in classes}}
    meta.update(extra_meta or {})
    extra = {}
    if wccn is not None:
        meta["wccn"] = {"alpha": wccn_alpha}
        extra["w"] = np.stack([wccn[c] for c in classes]).astype(np.float32)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, gm=gm, D=np.concatenate(Ds).astype(np.float32), D_off=off,
                        meta=np.array(json.dumps(meta, ensure_ascii=False)), **extra)


def load_group(exc_dir, base: str, enc: str, layer: int):
    """(index rows, AWE matrix) of an embed group and every extension of it.

    `embed` writes `index_<group>.jsonl` + `awe_<group>_<enc>_L<layer>.npz`. Extensions of `base` are
    `<base>_granary` (Granary clips embedded once their audio exists) and `<base>_r<k>` (word
    classes embedded in rounds of N exemplars per class and corpus, as far as compute allowed).
    """
    exc_dir = Path(exc_dir)
    idx, xs = [], []
    names = sorted(p.stem[len("index_"):] for p in exc_dir.glob(f"index_{base}*.jsonl")
                   if p.stem[len("index_"):] == base or p.stem[len("index_") + len(base):].startswith("_"))
    for g in names:
        xp = exc_dir / f"awe_{g}_{enc}_L{layer}.npz"
        if xp.exists():
            idx += [json.loads(l) for l in open(exc_dir / f"index_{g}.jsonl", encoding="utf-8")]
            xs.append(np.load(xp)["x"].astype(np.float32))
    return idx, np.concatenate(xs) if xs else np.zeros((0, 1), np.float32)
