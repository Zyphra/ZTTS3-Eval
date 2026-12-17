"""Fold PhoneticXeus narrow IPA to plain English phonemes before the item-bank span-PER.

Used by `scripts/score/score_pseudoword.py` and `scripts/score/score_phoneseq.py`. Both sides of the comparison
(the greedy CTC decode of the target word's window and the canonical target phones) are folded with the same rules,
then compared by Levenshtein PER over the folded phones. Every rule below is model-independent: it removes a
transcription convention of the recognizer, never a phoneme contrast of English.

Evidence: qualitative audit of stored item-bank decodes (pronunciation span analysis,
qwen3-tts 0.6b/1.7b, zonos3-mini; category "A — transcription-convention artifact"). There, at 22k, 68 of 136
pseudoword failures and 40 of 67 phoneseq failures were caused only by the conventions below, and the regular arm
(real words every strong system says correctly) failed strictly on them.

Rules (applied to each segment = base symbol + its diacritics/modifiers, tie-bar pairs kept together):

1. Diacritics and modifier letters are dropped. The canonical (gold) side never carries them, so in the strict PER
   each one costs a full substitution for a correctly produced phoneme:
   - aspiration `ʰ`: English voiceless stops are aspirated in stressed onsets (`t→tʰ` 22, `p→pʰ` 22, `k→kʰ` 16
     at 22k); `print`→`pʰɹɪ̃nt` alone scored PER 0.40;
   - nasalization `̃`: vowels before nasals are nasalized in English (`ɪ→ɪ̃` 20, `æ→æ̃` 18, `ɛ→ɛ̃` 10 in pseudoword,
     `ɪ→ɪ̃` 13 in phoneseq);
   - velarization `̴` (and `ɫ`): dark l in codas (`l→l̴` 13);
   - length `ː`, syllabicity `̩`, unreleased/dental/retraction/breathy marks and the rest of the recognizer's
     diacritic set (`ʲ ʷ ˠ ˤ ˀ ʼ`, combining marks): phonetic detail the broad gold never encodes.
2. Affricates are one phoneme. The recognizer emits `t`+`ʃ` / `d`+`ʒ` as two tokens where the gold has `t͡ʃ` / `d͡ʒ`,
   so a correct affricate cost 2 edits (`d͡ʒ→ʒ` + inserted `d`, 12 + 12 at 22k); the 25 phoneseq items with a gold
   affricate passed 8 of 200 item-runs over 8 systems (`bridged`, `flinch`, `matched`, `pinched` fail everywhere).
   Tie-bar forms (`t͡ʃ`, `d͡ʒ`), ligatures (`ʧ`, `ʤ`) and adjacent `t ʃ` / `d ʒ` all fold to `tʃ` / `dʒ`.
   Other tie-bar pairs (`t͡s`, `p͡f`) are English clusters, not phonemes, and are split into two phones.
3. Broad-transcription equivalences (same phoneme, different glyph):
   - `ɡ` (IPA script g) → `g`; `ɫ` → `l`;
   - rhotic variants `r ʀ ʁ ɻ` → `ɹ` (the English rhotic; the gold uses `ɹ`). `ɾ` is NOT folded: in English it is
     the flap allophone of /t d/, not of /ɹ/;
   - r-coloured schwa `ɜ˞` / `ə˞` / `ɝ` / `ɚ` → `ɚ` (`ə˞→ɜ˞` 8 at 22k: the stressed/unstressed split is not a
     phoneme contrast in American English); other vowel+`˞` keep the hook as one rhotic vowel.
   - diphthongs are one phoneme: `eɪ aɪ oʊ aʊ ɔɪ` (two recognizer tokens each) merge, and a bare `e` / `o` is the
     broad `eɪ` / `oʊ`. Counted as two tokens, one wrong vowel (`flokum` read `floʊkəm`, a spelling-legal
     reading, qual-itembank ALT: 33 of 80 ALT step-items) cost 2 edits, and words holding a diphthong got a
     longer denominator than their phoneme count.
4. Word-initial stops, decode side only. English carries the initial /p t k/ vs /b d ɡ/ contrast by aspiration:
   /b d ɡ/ are voiceless unaspirated there, and the recognizer writes exactly that. Over all stored decodes of
   both families (11 systems), a gold-initial /b/ was decoded `p` 396 times, /d/ → `t` 218, /ɡ/ → `k` 162,
   /d͡ʒ/ → `t ʃ` 20, while a gold-initial /p t k/ was decoded aspirated (`pʰ tʰ kʰ`) 1,065 times and plain only 6.
   Rule 1 drops `ʰ`, which would erase that cue, so on the decode the first segment maps unaspirated
   `p t k` (`t ʃ`) to `b d ɡ` (`dʒ`) before aspiration is dropped. The gold never carries aspiration and is
   not touched. This makes `basket`→`pæskət`-type initial "devoicing" (qual-itembank category B, `b→p` 15,
   `ɡ→k` 9, `d→t` 8 at 22k) correct, without forgiving voicing anywhere else in the word.

Not folded (would hide real errors; qual-itembank category B): non-initial obstruent voicing, vowel reduction
(ɪ/ʌ/ə), flap ɾ/t, gold vowel ambiguities.
"""
from __future__ import annotations

import unicodedata

from utils.pron_span import edit_distance

# Bump when any rule changes; written into the scorers' #CONFIG line and per-item jsonl.
PHONE_FOLD_VERSION = 1
PHONE_FOLD_TAG = f"phone_fold=v{PHONE_FOLD_VERSION}"

_TIES = {"\u0361", "\u035c"}
_RHOTIC_HOOK = "\u02de"
# Spacing modifiers that attach to the preceding symbol (category Lm/Sk), dropped by rule 1 (the hook is kept).
_ATTACH = {"ʰ", "ʲ", "ʷ", "ˠ", "ˤ", "ː", "ˑ", "ˀ", "ʼ", "ⁿ", "ˡ", _RHOTIC_HOOK}
_CHAR_MAP = {"ɡ": "g", "ɫ": "l", "r": "ɹ", "ʀ": "ɹ", "ʁ": "ɹ", "ɻ": "ɹ", "ɝ": "ɚ",
             "ʧ": "tʃ", "ʤ": "dʒ"}
_AFFRICATES = {("t", "ʃ"): "tʃ", ("d", "ʒ"): "dʒ"}


def _segments(ipa: str) -> list[str]:
    """Split an IPA string into base symbols with their diacritics; a tie bar binds the next base symbol."""
    segs: list[str] = []
    join_next = False
    for ch in unicodedata.normalize("NFD", ipa):
        if ch.isspace():
            join_next = False
            continue
        if ch in _TIES:
            if segs:
                segs[-1] += ch
                join_next = True
            continue
        if segs and (unicodedata.category(ch) == "Mn" or ch in _ATTACH):
            segs[-1] += ch
            continue
        if join_next and segs:
            segs[-1] += ch
            join_next = False
            continue
        segs.append(ch)
    return segs


def _fold_segment(seg: str) -> list[str]:
    hook = _RHOTIC_HOOK in seg
    tied = any(t in seg for t in _TIES)
    bases = [c for c in seg if unicodedata.category(c) != "Mn" and c not in _ATTACH]
    bases = [_CHAR_MAP.get(c, c) for c in bases]
    if tied:
        pair = tuple(bases)
        if pair in _AFFRICATES:
            return [_AFFRICATES[pair]]
        return bases  # t͡s, p͡f: an English cluster, two phones
    if len(bases) != 1:
        return bases
    b = bases[0]
    if hook:
        return ["ɚ" if b in ("ə", "ɜ", "ɚ") else b + _RHOTIC_HOOK]
    return [b]


_DIPHTHONGS = {("e", "ɪ"), ("a", "ɪ"), ("o", "ʊ"), ("a", "ʊ"), ("ɔ", "ɪ")}
_MONO_TO_DIPHTHONG = {"e": "eɪ", "o": "oʊ"}
_LENIS = {"p": "b", "t": "d", "k": "g"}


def _initial_lenis(segs: list[str]) -> list[str]:
    """Rule 4: a decode's unaspirated word-initial voiceless stop/affricate is the English voiced one."""
    if not segs or "ʰ" in segs[0]:
        return segs
    s = segs[0]
    if s == "t" and len(segs) > 1 and segs[1].startswith("ʃ") and "ʰ" not in segs[1]:
        return ["d\u0361ʒ" + segs[1][1:]] + segs[2:]
    if s.startswith("t\u0361ʃ") or s.startswith("ʧ"):
        return ["d\u0361ʒ" + s[3 if s[0] == "t" else 1:]] + segs[1:]
    if s[0] in _LENIS:
        return [_LENIS[s[0]] + s[1:]] + segs[1:]
    return segs


def fold_phones(ipa: str, decoded: bool = False) -> list[str]:
    """Plain-phoneme sequence of an IPA string (rules in the module docstring).

    `decoded=True` marks the recognizer side, which also gets the word-initial stop rule (rule 4).
    """
    segs = _segments(ipa)
    if decoded:
        segs = _initial_lenis(segs)
    out: list[str] = []
    for seg in segs:
        for p in _fold_segment(seg):
            if out and (out[-1], p) in _AFFRICATES:
                out[-1] = _AFFRICATES[(out[-1], p)]
            elif out and (out[-1], p) in _DIPHTHONGS:
                out[-1] = out[-1] + p
            else:
                out.append(p)
    return [_MONO_TO_DIPHTHONG.get(p, p) for p in out]


def fold_per(decoded_ipa: str, target_ipa: str) -> float:
    """Levenshtein PER of the folded decode against the folded target, capped at 1.0 (empty target -> 1.0)."""
    tgt = fold_phones(target_ipa)
    if not tgt:
        return 1.0
    return min(1.0, edit_distance(tgt, fold_phones(decoded_ipa, decoded=True)) / len(tgt))


def apply_fold(m: dict) -> dict:
    """Make `span_per` the folded PER of a `span_ctc_metrics` row (in place; also returns it).

    The recognizer's strict token PER is kept as `span_per_strict` (preserved when a row is folded again) and the
    rule version as `phone_fold`.
    """
    m["span_per_strict"] = m.get("span_per_strict", m["span_per"])
    m["span_per"] = round(fold_per(m["decoded_ipa"], m["target_ipa"]), 4)
    m["phone_fold"] = PHONE_FOLD_VERSION
    return m
