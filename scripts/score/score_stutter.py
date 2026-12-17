"""Stutter evidence per clip: does the audio support a version of the reference with a repeat?

For every clip of a leaf, each span of 1..3 words (1..6 characters for zh) of the WER-normalised
reference is doubled in place, and two recognisers score every candidate against the audio:
    q   Qwen3-ASR-1.7B, language named in the prompt
    w   Whisper large-v3, forced language, primed with a disfluent example sentence in that language
gain = log p(candidate | audio) - log p(reference | audio); standout = max gain - median gain over
the clip's candidates, and the span is the one with the max gain. A real repeat in the audio makes
one candidate stand out; transcripts usually hide it (both recognisers, and fluid, clean
stutters out of what they write, so WER under-counts real TTS restarts).

Validation (2026-12-07/08; scripts/analysis/cwer_score.py, dup_standout_ml.py):
  real higgs restarts (en, 162 vs 169 clean clips): AUC Qwen3 0.90, prompted Whisper 0.87; the
    named span is right ~90% of the time
  spliced stutters: AUC de 0.85 / 0.91, zh 0.95 / 0.95, en 0.91 / 0.90 (Qwen3 / prompted
    Whisper); deleted words barely move it (AUC ~0.5, Whisper zh ~0.7)
The audit flag (utils/audit_flags.py `stutter`) compares these scores with cutoffs set on the
human clean recordings (--calibrate). This script never changes a score.

Writes <leaf>/stutter.jsonl (one record per clip: uttid, q_stand, q_span, w_stand, w_span, n_cand;
clips over 29.5 s or with an empty reference carry nulls) and stutter.jsonl.meta (models, lang).
Resumable: a leaf whose stutter.jsonl covers every clip of its .wer.raw is skipped.

    ~/.venvs/omnivoice/bin/python scripts/score/score_stutter.py results/<sys>/<set>/<lang> ...
    ~/.venvs/omnivoice/bin/python scripts/score/score_stutter.py --calibrate   # cutoffs from gt_clean
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
# The model venv (~/.venvs/omnivoice) lacks the normaliser's deps (num2words, ...): texts are
# normalised by the repo venv in a subprocess (--norm), so both sides match run_wer.py.
REPO_PY = os.environ.get("PYTHON") or str(REPO / ".venv" / "bin" / "python")

LANGS = ("en", "de", "zh")          # validated; others need a splice test + a prompt + GT cutoffs
CHAR = {"zh"}
QNAME = {"en": "English", "de": "German", "zh": "Chinese"}
VERB = {
    "en": "Um, so, I I I was, uh, going to to the store, and and then, uh, you know, we we just, like, left.",
    "de": "Ähm, also, ich ich ich wollte, äh, zum zum Laden gehen, und und dann, äh, weißt du, sind wir wir einfach, so, gegangen.",
    "zh": "嗯，那个，我我我就是，呃，想去去商店，然后然后，呃，你知道，我们我们就，就走了。",
}
QM, WM = "Qwen/Qwen3-ASR-1.7B-hf", "openai/whisper-large-v3"
MAX_S = 29.5                        # Whisper's window
CUTOFF_PCT = 97.5                   # per recogniser; either over -> flag (~5% of human clips)
THRESHOLDS = REPO / "assets" / "audit" / "stutter_thresholds.json"
SR = 16000


def candidates(norm, lang):
    u = list(norm.replace(" ", "")) if lang in CHAR else norm.split()
    sep = "" if lang in CHAR else " "
    m = 6 if lang in CHAR else 3
    return sep.join(u), [(sep.join(u[:i + k] + u[i:i + k] + u[i + k:]), sep.join(u[i:i + k]))
                         for i in range(len(u)) for k in range(1, m + 1) if i + k <= len(u)]


def norm_leaf(leaf):
    from utils.per_uid import parse_wer
    from utils.text_norm import base_lang, prepare
    lang = base_lang(leaf.name)
    raw = leaf / "wav_res_ref_text.wer.raw"
    wavs = {}
    for line in open(raw, encoding="utf-8"):
        p = line.split("\t", 1)[0]
        if p:
            wavs[os.path.splitext(os.path.basename(p))[0]] = p if p.startswith("/") else str(REPO / p)
    out = {u: [lang, prepare(r.get("ref_text") or "", lang), wavs.get(u),
               (r.get("hyp_text") or "").startswith("<UNSCOREABLE")]
           for u, r in parse_wer(str(raw)).items()}
    json.dump(out, sys.stdout, ensure_ascii=False)


def calibrate():
    """Cutoffs per language: the CUTOFF_PCT percentile of each standout on results/gt_clean/<lang>.
    Human clean read speech, not In-The-Wild (real disfluencies would raise the cutoff)."""
    import numpy as np
    out = {}
    for lang in LANGS:
        p = REPO / "results" / "gt_clean" / lang / "stutter.jsonl"
        if not p.is_file():
            print(f"[stutter] {lang}: no {p}, skipped")
            continue
        recs = [json.loads(l) for l in open(p, encoding="utf-8")]
        q = [r["q_stand"] for r in recs if r["q_stand"] is not None]
        w = [r["w_stand"] for r in recs if r["w_stand"] is not None]
        out[lang] = {"dtype": json.loads((p.parent / "stutter.jsonl.meta").read_text()).get("dtype", "fp32"),
                     "q": round(float(np.percentile(q, CUTOFF_PCT)), 3),
                     "w": round(float(np.percentile(w, CUTOFF_PCT)), 3),
                     "pct": CUTOFF_PCT, "n_gt": len(q), "source": f"results/gt_clean/{lang}/stutter.jsonl"}
        print(f"[stutter] {lang}: Qwen3 > {out[lang]['q']}, Whisper > {out[lang]['w']} (n={len(q)})")
    THRESHOLDS.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLDS.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[stutter] wrote {THRESHOLDS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("leaves", nargs="*")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--norm", help=argparse.SUPPRESS)  # repo venv: print {uid: [lang, norm_ref, wav, unscoreable]}
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
    args = ap.parse_args()
    if args.calibrate:
        return calibrate()
    if args.norm:
        return norm_leaf(Path(args.norm))

    import numpy as np
    import soundfile as sf
    import torch
    from transformers import (AutoProcessor, Qwen3ASRForConditionalGeneration,
                              WhisperForConditionalGeneration, WhisperProcessor)
    dev = "cuda"
    # bf16 (default; user decision 2026-12-14): 1.5-1.8x faster than fp32 on H100, standouts within
    # ~0.1-0.2 nats (max ~1) of fp32 against cutoffs of 10-38, named span unchanged on 90-97% of
    # clips; the cutoffs are calibrated in the same precision. --dtype fp32 = the validated setup
    # (TF32 matmuls, within ~0.03 of strict fp32).
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    qproc = AutoProcessor.from_pretrained(QM)
    DT = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    qmodel = Qwen3ASRForConditionalGeneration.from_pretrained(QM, dtype=DT).to(dev).eval()
    qtok = qproc.tokenizer
    IM_END = qtok.convert_tokens_to_ids("<|im_end|>")
    wproc = WhisperProcessor.from_pretrained(WM)
    wmodel = WhisperForConditionalGeneration.from_pretrained(WM, dtype=DT).to(dev).eval()
    wtok = wproc.tokenizer
    PREV, EOT = wtok.convert_tokens_to_ids("<|startofprev|>"), wtok.convert_tokens_to_ids("<|endoftext|>")

    def load(p):
        a, sr = sf.read(p, dtype="float32", always_2d=True)
        a = a.mean(1)
        if sr != SR:
            import soxr
            a = soxr.resample(a, sr, SR, quality="HQ")
        return a

    @torch.inference_mode()
    def q_lp(a, lang, texts):
        """[log p(text | audio)] under the Qwen3 transcription prompt. The audio and prompt are encoded
        once (prefix cache); candidates are scored in batches on copies of it."""
        inp = qproc.apply_transcription_request(a, language=QNAME[lang], return_tensors="pt").to(dev)
        inp["input_features"] = inp["input_features"].to(qmodel.dtype)
        base = qmodel.model
        emb = base.get_input_embeddings()(inp["input_ids"])
        aud = base.get_audio_features(inp["input_features"], inp["input_features_mask"], return_dict=True).pooler_output
        mask = base.get_placeholder_mask(inp["input_ids"], inputs_embeds=emb, audio_features=aud)
        emb = emb.masked_scatter(mask, aud.to(emb.dtype))
        P = emb.shape[1]
        pre = base.language_model(inputs_embeds=emb, use_cache=True)
        first = torch.log_softmax(qmodel.lm_head(pre.last_hidden_state[:, -1]).float(), -1)[0]  # predicts token 0
        res = []
        B = min(args.batch, len(texts))
        cache = pre.cache
        cache.batch_repeat_interleave(B)  # once per clip; cropped back to the prompt after each batch
        for b in range(0, len(texts), B):
            chunk = texts[b:b + B]
            n_real = len(chunk)
            chunk = chunk + [texts[0]] * (B - n_real)  # pad the last batch to the cache's batch size
            tt = [qtok(t, add_special_tokens=False)["input_ids"] + [IM_END] for t in chunk]
            L = max(len(t) for t in tt)
            pad = torch.full((B, L), IM_END, device=dev)
            m = torch.zeros((B, L), device=dev, dtype=torch.long)
            for i, t in enumerate(tt):
                pad[i, :len(t)] = torch.tensor(t, device=dev)
                m[i, :len(t)] = 1
            out = base.language_model(inputs_embeds=base.get_input_embeddings()(pad),
                                      attention_mask=torch.cat([torch.ones((B, P), device=dev, dtype=torch.long), m], 1),
                                      position_ids=torch.arange(P, P + L, device=dev)[None].expand(B, -1),
                                      cache=cache, use_cache=True)
            cache.crop(-L)  # drop this batch's tokens, keep the prompt
            lps = torch.log_softmax(qmodel.lm_head(out.last_hidden_state[:, :-1]).float(), -1)
            lps = lps.gather(2, pad[:, 1:, None])[..., 0]
            res += [float(first[t[0]] + lps[i, :len(t) - 2].sum()) for i, t in enumerate(tt[:n_real])]
        return res

    @torch.inference_mode()
    def w_lp(a, lang, texts):
        """[log p(text | audio)] under Whisper with the disfluent prompt. Encoder, prompt and the
        cross-attention keys/values are computed once (cache); candidates reuse copies of it."""
        f = wproc.feature_extractor(a, sampling_rate=SR, return_tensors="pt").input_features.to(dev, wmodel.dtype)
        enc = wmodel.model.encoder(f).last_hidden_state
        task = [wtok.convert_tokens_to_ids(t) for t in ("<|startoftranscript|>", f"<|{lang}|>", "<|transcribe|>",
                                                         "<|notimestamps|>")]
        pre = [PREV] + wtok(" " + VERB[lang], add_special_tokens=False)["input_ids"] + task
        P = len(pre)
        po = wmodel.model.decoder(input_ids=torch.tensor([pre], device=dev), encoder_hidden_states=enc, use_cache=True)
        pkv = po.past_key_values
        first = torch.log_softmax(wmodel.proj_out(po.last_hidden_state[:, -1]).float(), -1)[0]  # predicts token 0
        lead = "" if lang in CHAR else " "
        res = []
        B = min(args.batch, len(texts))
        cache = pkv
        cache.self_attention_cache.batch_repeat_interleave(B)  # the prompt, cropped back after each batch
        for layer in cache.cross_attention_cache.layers:       # the audio: one copy shared by the batch
            layer.keys = layer.keys.expand(B, -1, -1, -1)
            layer.values = layer.values.expand(B, -1, -1, -1)
        encB = enc.expand(B, -1, -1)
        for b in range(0, len(texts), B):
            chunk = texts[b:b + B]
            n_real = len(chunk)
            chunk = chunk + [texts[0]] * (B - n_real)
            tt = [wtok(lead + t.strip(), add_special_tokens=False)["input_ids"] for t in chunk]
            L = max(len(t) for t in tt)
            inp = torch.full((B, L), EOT, device=dev)
            msk = torch.zeros((B, L), device=dev, dtype=torch.long)
            for i, t in enumerate(tt):
                inp[i, :len(t)] = torch.tensor(t, device=dev)
                msk[i, :len(t)] = 1
            out = wmodel.model.decoder(input_ids=inp,
                                       attention_mask=torch.cat([torch.ones((B, P), device=dev, dtype=torch.long), msk], 1),
                                       encoder_hidden_states=encB, past_key_values=cache,
                                       position_ids=torch.arange(P, P + L, device=dev)[None].expand(B, -1),
                                       use_cache=True)
            lps = torch.log_softmax(wmodel.proj_out(out.last_hidden_state[:, :-1]).float(), -1)
            cache.crop(-L)  # drop this batch's tokens, keep the prompt
            lps = lps.gather(2, inp[:, 1:, None])[..., 0]
            # The text tokens only (no end-of-text), token 0 from the prompt
            res += [float(first[t[0]] + lps[i, :len(t) - 1].sum()) for i, t in enumerate(tt[:n_real])]
        return res

    def standout(lps, cands):
        g = np.array(lps[1:]) - lps[0]
        return round(float(g.max() - np.median(g)), 3), cands[int(g.argmax())][1]

    for leaf in args.leaves:
        leaf = Path(os.path.abspath(leaf))
        raw = leaf / "wav_res_ref_text.wer.raw"
        if not raw.is_file():
            print(f"[stutter] {leaf}: no .wer.raw, skipped")
            continue
        import subprocess
        rows = json.loads(subprocess.run([REPO_PY, __file__, "--norm", str(leaf)], check=True, cwd=REPO,
                                         capture_output=True, text=True).stdout)
        lang = next(iter(rows.values()))[0] if rows else leaf.name
        if lang not in LANGS:
            print(f"[stutter] {leaf}: language {lang} not validated, skipped")
            continue
        out_p = leaf / "stutter.jsonl"
        done = {}
        for src in (out_p, leaf / "stutter.jsonl.part"):
            if src.is_file():
                for l in open(src, encoding="utf-8"):
                    try:
                        r = json.loads(l)
                        done[r["uttid"]] = r
                    except ValueError:
                        pass
        if out_p.is_file() and set(rows) <= set(done):
            print(f"[stutter] {leaf}: current ({len(done)} clips)")
            continue
        t0, n_new = time.time(), 0
        part = open(leaf / "stutter.jsonl.part", "a", encoding="utf-8")
        for u, r in rows.items():
            if u in done:
                continue
            rec = dict(uttid=u, q_stand=None, q_span=None, w_stand=None, w_span=None, n_cand=0)
            _, norm, wav, unscoreable = r
            ref, cands = candidates(norm, lang)
            try:
                a = load(wav) if cands and wav and not unscoreable else None
            except Exception as e:  # noqa: BLE001 -- unreadable audio: no evidence, not a crash
                print(f"[stutter] {u}: {type(e).__name__}: {e}", file=sys.stderr)
                a = None
            if a is not None and 0 < len(a) / SR <= MAX_S:
                texts = [ref] + [c[0] for c in cands]
                qs, qspan = standout(q_lp(a, lang, texts), cands)
                ws, wspan = standout(w_lp(a, lang, texts), cands)
                rec.update(q_stand=qs, q_span=qspan, w_stand=ws, w_span=wspan, n_cand=len(cands))
            done[u] = rec
            part.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_new += 1
            if n_new % 200 == 0:
                part.flush()
                print(f"[stutter] {leaf.relative_to(REPO)}: {len(done)}/{len(rows)} "
                      f"({n_new / (time.time() - t0):.2f} clips/s)", flush=True)
        part.close()
        tmp = out_p.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for u in rows:
                f.write(json.dumps(done[u], ensure_ascii=False) + "\n")
        os.replace(tmp, out_p)
        os.remove(leaf / "stutter.jsonl.part")
        (leaf / "stutter.jsonl.meta").write_text(json.dumps(
            {"qwen": QM, "whisper": WM, "dtype": args.dtype, "whisper_prompt": VERB[lang], "lang": lang, "max_s": MAX_S,
             "n": len(rows), "written": time.strftime("%Y-%m-%d %H:%M")}, ensure_ascii=False) + "\n")
        print(f"[stutter] {leaf.relative_to(REPO)}: done {len(rows)} clips "
              f"({n_new} new, {n_new / max(time.time() - t0, 1e-9):.2f} clips/s)", flush=True)


if __name__ == "__main__":
    main()
