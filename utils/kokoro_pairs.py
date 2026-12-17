"""Kokoro-82M minimal audio pairs: one written text, two renderings in the same voice that differ only at the target
words (the correct reading and a foil). Shared by `scripts/prep/build_lik_probes.py` and
`scripts/prep/build_quanta_probes.py`; scored by `scripts/score/score_likelihood.py --mode minimal_pairs`.

A pair plan `p` carries `pair_id`, `voice`, `text` (the written text the TTS model reads) and either
`correct_spoken` / `foil_spoken` (spoken forms Kokoro reads as text) or `span` / `correct_ipa` / `foil_ipa` (the
target word forced with Kokoro's phoneme override `[word](/phonemes/)`, optional `stress_nucleus`).

`render_pair` drops a pair (returns its reason) when:
  vocab             a forced phoneme is outside Kokoro's vocabulary;
  multi_chunk       Kokoro split the sentence into several chunks;
  same_phonemes     the two renderings have identical phonemes;
  override          the target token did not receive the forced phonemes;
  no_span           the differing region lacks timestamps;
  context_drift     the audio outside the span differs in duration by more than `max_context_drift` s.

Runs in the Kokoro venv (`~/.venvs/kokoro`); imports only numpy and the standard library at module level.
"""
from __future__ import annotations

import hashlib

import numpy as np

SR = 24000
KOKORO_REPO = "hexgrad/Kokoro-82M"
VOICES = "af_heart,am_michael,af_bella,am_fenrir"
REF_TEXTS = (
    "The birch canoe slid on the smooth planks. Glue the sheet to the dark blue background.",
    "It is easy to tell the depth of a well. These days a chicken leg is a rare dish.",
    "Rice is often served in round bowls. The juice of lemons makes fine punch.",
    "The box was thrown beside the parked truck. The hogs were fed chopped corn and garbage.",
    "A large size in stockings is hard to sell. The boy was there when the sun rose.",
    "Help the woman get back to her feet. A pot of tea helps to pass the evening.",
)

# ----------------------------------------------------------------------------- IPA -> misaki phonemes
_IPA_SUBS = (
    ("\u0361", ""), ("ː", ""), ("ɜ˞", "ɜɹ"), ("ə˞", "əɹ"), ("ɝ", "ɜɹ"), ("ɚ", "əɹ"), ("˞", "ɹ"),
    ("eɪ", "A"), ("aɪ", "I"), ("aʊ", "W"), ("ɔɪ", "Y"), ("oʊ", "O"), ("dʒ", "ʤ"), ("tʃ", "ʧ"),
    ("g", "ɡ"), ("r", "ɹ"), ("e", "A"), ("o", "O"), ("ɫ", "l"),
)
MISAKI_VOWELS = set("AIOWYQaeiouæɑɐɒɔəɛɜɪʊʌᵊᵻ")
STRESS = "ˈˌ"


def ipa_to_misaki(ipa: str) -> str:
    """WHD / bank IPA -> misaki (Kokoro US) phonemes; each stress mark moves to just before the next vowel,
    which is where misaki writes it."""
    s = ipa
    for a, b in _IPA_SUBS:
        s = s.replace(a, b)
    out, held = [], ""
    for c in s:
        if c in STRESS:
            held = c
            continue
        if held and c in MISAKI_VOWELS:
            out.append(held)
            held = ""
        out.append(c)
    return "".join(out)


def stressed_nucleus(ps: str) -> int | None:
    """Index of the vowel nucleus (each misaki vowel letter is one) carrying the primary stress."""
    n = 0
    for c in ps:
        if c == "ˈ":
            return n
        if c in MISAKI_VOWELS:
            n += 1
    return None


def add_stress(ps: str, nucleus: int) -> str:
    vowels = [i for i, c in enumerate(ps) if c in MISAKI_VOWELS]
    if not vowels:
        return ps
    i = vowels[min(nucleus, len(vowels) - 1)]
    return ps[:i] + "ˈ" + ps[i:]


def override(text: str, span: list[int], ps: str) -> str:
    a, b = span
    return f"{text[:a]}[{text[a:b]}](/{ps}/){text[b:]}"


def hash_int(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16)


# ----------------------------------------------------------------------------- synthesis
class Synth:
    def __init__(self, device: str, threads: int):
        import torch
        from kokoro import KPipeline

        torch.set_num_threads(threads)
        self.torch = torch
        self.pipe = KPipeline(lang_code="a", repo_id=KOKORO_REPO, device=device)
        self.vocab = set(self.pipe.model.vocab)

    def word_ps(self, word: str) -> str:
        return self.pipe.g2p(word)[0].strip()

    def __call__(self, text: str, voice: str, seed: int) -> dict:
        self.torch.manual_seed(seed)
        res = list(self.pipe(text, voice=voice, split_pattern=None))
        audio = np.concatenate([r.audio.detach().cpu().numpy().reshape(-1) for r in res]).astype(np.float32)
        toks = [{"text": t.text, "ps": t.phonemes or "", "start": t.start_ts, "end": t.end_ts}
                for t in (res[0].tokens or [])] if len(res) == 1 else []
        return {"audio": audio, "ps": " ".join(r.phonemes for r in res), "tokens": toks, "chunks": len(res),
                "dur": len(audio) / SR}


def diff_span(a: list[dict], b: list[dict]) -> tuple[tuple[int, int], tuple[int, int], bool] | None:
    """Token index ranges [i, j) of the differing region in a and b (common phoneme prefix/suffix removed). A pure
    insertion/deletion (region empty on one side) is widened by one token on each side on both renderings; the
    flag says so. None when the token phonemes are identical."""
    p = 0
    while p < min(len(a), len(b)) and a[p]["ps"] == b[p]["ps"]:
        p += 1
    s = 0
    while s < min(len(a), len(b)) - p and a[-1 - s]["ps"] == b[-1 - s]["ps"]:
        s += 1
    ra, rb = (p, len(a) - s), (p, len(b) - s)
    if ra[0] >= ra[1] and rb[0] >= rb[1]:
        return None
    if ra[0] >= ra[1] or rb[0] >= rb[1]:
        ra = (max(0, ra[0] - 1), min(len(a), ra[1] + 1))
        rb = (max(0, rb[0] - 1), min(len(b), rb[1] + 1))
        return ra, rb, True
    return ra, rb, False


def span_seconds(toks: list[dict], r: tuple[int, int]) -> list[float] | None:
    sel = [t for t in toks[r[0]:r[1]] if t["start"] is not None and t["end"] is not None]
    if not sel:
        return None
    return [round(min(t["start"] for t in sel), 4), round(max(t["end"] for t in sel), 4)]


def render_refs(synth: Synth, voices: list[str], refs_per_voice: int, seed: int) -> dict:
    """`{(voice, j): synth result}` of the neutral reference passages (`REF_TEXTS[j]`)."""
    return {(v, j): synth(REF_TEXTS[j], v, hash_int(f"{seed}:ref:{v}:{j}"))
            for v in voices for j in range(refs_per_voice)}


def render_pair(synth: Synth, p: dict, seed: int, max_context_drift: float) -> tuple[dict | None, str | None]:
    """Render plan `p` (updated in place with `correct_phonemes` / `foil_phonemes` for override pairs). Returns
    `(result, None)` with `cor`, `foi` (synth results), `rng` (`diff_span`), `cs` / `fs` (span seconds), `c_txt` /
    `f_txt` (Kokoro inputs) and `drift` (s), or `(None, reason)`."""
    if "correct_ipa" in p:   # phoneme-override pairs
        c_ps, f_ps = ipa_to_misaki(p["correct_ipa"]), ipa_to_misaki(p["foil_ipa"])
        if p.get("stress_nucleus") is not None:
            c_ps, f_ps = add_stress(c_ps, p["stress_nucleus"]), add_stress(f_ps, p["stress_nucleus"])
        if any(c not in synth.vocab for c in c_ps + f_ps):
            return None, "vocab"
        c_txt, f_txt = override(p["text"], p["span"], c_ps), override(p["text"], p["span"], f_ps)
        p.update(correct_phonemes=c_ps, foil_phonemes=f_ps)
    else:
        c_txt, f_txt = p["correct_spoken"], p["foil_spoken"]
    cor, foi = synth(c_txt, p["voice"], seed), synth(f_txt, p["voice"], seed)

    if cor["chunks"] != 1 or foi["chunks"] != 1:
        return None, "multi_chunk"
    if cor["ps"] == foi["ps"]:
        return None, "same_phonemes"
    rng = diff_span(cor["tokens"], foi["tokens"])
    if "correct_phonemes" in p and rng and not (
            p["correct_phonemes"] in {t["ps"] for t in cor["tokens"][rng[0][0]:rng[0][1]]}
            and p["foil_phonemes"] in {t["ps"] for t in foi["tokens"][rng[1][0]:rng[1][1]]}):
        return None, "override"
    cs = span_seconds(cor["tokens"], rng[0]) if rng else None
    fs = span_seconds(foi["tokens"], rng[1]) if rng else None
    if cs is None or fs is None:
        return None, "no_span"
    drift = (cor["dur"] - (cs[1] - cs[0])) - (foi["dur"] - (fs[1] - fs[0]))
    if abs(drift) > max_context_drift:
        return {"drift": drift}, "context_drift"
    return {"cor": cor, "foi": foi, "rng": rng, "cs": cs, "fs": fs, "c_txt": c_txt, "f_txt": f_txt,
            "drift": drift}, None


def pair_row(p: dict, r: dict, seed: int, correct_audio: str, foil_audio: str, ref_audio: str) -> dict:
    """The `pairs.jsonl` row of a rendered pair (`render_pair` result `r`)."""
    cor, foi, rng = r["cor"], r["foi"], r["rng"]
    return {
        "pair_id": p["pair_id"], "suite": p["suite"], "pair_type": "audio", "uid": p["uid"],
        "source": p["source"], "lang": "en", "text": p["text"],
        "correct_audio": correct_audio, "foil_audio": foil_audio,
        "ref_audio": ref_audio, "voice": p["voice"], "contrast": p["contrast"],
        "correct_kokoro_input": r["c_txt"], "foil_kokoro_input": r["f_txt"],
        "correct_target": " ".join(t["text"] for t in cor["tokens"][rng[0][0]:rng[0][1]]),
        "foil_target": " ".join(t["text"] for t in foi["tokens"][rng[1][0]:rng[1][1]]),
        "correct_target_phonemes": " ".join(t["ps"] for t in cor["tokens"][rng[0][0]:rng[0][1]]),
        "foil_target_phonemes": " ".join(t["ps"] for t in foi["tokens"][rng[1][0]:rng[1][1]]),
        "correct_span_s": r["cs"], "foil_span_s": r["fs"], "span_widened": rng[2],
        "correct_dur_s": round(cor["dur"], 3), "foil_dur_s": round(foi["dur"], 3),
        "seed": seed,
    }
